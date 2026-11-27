//! Hardware `/dev/watchdog` driver with software-timer fallback and Magic Close (`'V'`).
//!
//! Opens `/dev/watchdog` (`O_WRONLY | O_CLOEXEC`) when available on the target kernel
//! (`i6300esb` on x86_64 QEMU, `sp805` on ARM64 QEMU, `TPS3851` on Stage-2 hardware),
//! or operates in software-timer mode when `/dev/watchdog` is absent (e.g., host unit tests).

use rustix::fd::{AsRawFd, OwnedFd};
use rustix::fs::{open, Mode, OFlags};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

/// Linux `WDIOC_SETTIMEOUT` (`_IOWR('W', 6, int)`).
pub const WDIOC_SETTIMEOUT: u32 = 0xc004_5706;
/// Linux `WDIOC_KEEPALIVE` (`_IOR('W', 5, int)`).
pub const WDIOC_KEEPALIVE: u32 = 0x8004_5705;
/// Default hardware watchdog timeout in seconds.
pub const DEFAULT_WATCHDOG_TIMEOUT_SECS: u32 = 10;

#[derive(Debug)]
struct WatchdogState {
    fd: Option<OwnedFd>,
    timeout_secs: u32,
    last_pet: Instant,
    pet_count: u64,
    disarmed: bool,
}

/// Thread-safe `/dev/watchdog` driver with transparent software fallback.
///
/// Dropping this handle WITHOUT calling [`WatchdogDriver::disarm_magic_close`]
/// closes `/dev/watchdog` without sending `'V'`, intentionally preserving the
/// hardware dead-man's-switch reset if PID 1 aborts unexpectedly.
#[derive(Debug)]
pub struct WatchdogDriver {
    state: Mutex<WatchdogState>,
    allow_hardware: AtomicBool,
    probe_pause_depth: AtomicUsize,
}

/// RAII guard that pauses background monitor watchdog petting while a
/// `Reversible` `health_probe` is executing.
#[derive(Debug)]
pub struct ProbePetPauseGuard<'a> {
    driver: &'a WatchdogDriver,
}

impl Drop for ProbePetPauseGuard<'_> {
    fn drop(&mut self) {
        self.driver.probe_pause_depth.fetch_sub(1, Ordering::Release);
    }
}

impl Default for WatchdogDriver {
    fn default() -> Self {
        Self::open_or_software(DEFAULT_WATCHDOG_TIMEOUT_SECS)
    }
}

impl WatchdogDriver {
    /// Attempt to open `/dev/watchdog` (`O_WRONLY | O_CLOEXEC`) and configure its timeout.
    /// Falls back gracefully to software-timer mode if `/dev/watchdog` is absent or inaccessible.
    pub fn open_or_software(timeout_secs: u32) -> Self {
        let driver = Self::lazy(timeout_secs);
        let _ = driver.ensure_opened();
        driver
    }

    /// Construct a handle that stays in software mode until [`WatchdogDriver::ensure_opened`]
    /// is invoked (e.g., when background monitors are started).
    pub fn lazy(timeout_secs: u32) -> Self {
        Self {
            state: Mutex::new(WatchdogState {
                fd: None,
                timeout_secs,
                last_pet: Instant::now(),
                pet_count: 0,
                disarmed: false,
            }),
            allow_hardware: AtomicBool::new(true),
            probe_pause_depth: AtomicUsize::new(0),
        }
    }

    /// Construct a software-only watchdog handle (never touches `/dev/watchdog`).
    pub fn software_only(timeout_secs: u32) -> Self {
        Self {
            state: Mutex::new(WatchdogState {
                fd: None,
                timeout_secs,
                last_pet: Instant::now(),
                pet_count: 0,
                disarmed: false,
            }),
            allow_hardware: AtomicBool::new(false),
            probe_pause_depth: AtomicUsize::new(0),
        }
    }

    #[cfg(test)]
    pub(crate) fn from_fd(fd: OwnedFd, timeout_secs: u32) -> Self {
        Self {
            state: Mutex::new(WatchdogState {
                fd: Some(fd),
                timeout_secs,
                last_pet: Instant::now(),
                pet_count: 0,
                disarmed: false,
            }),
            allow_hardware: AtomicBool::new(true),
            probe_pause_depth: AtomicUsize::new(0),
        }
    }

    /// Lazily open `/dev/watchdog` (`O_WRONLY | O_CLOEXEC`) if hardware access is allowed
    /// and the device has not yet been opened or disarmed.
    pub fn ensure_opened(&self) -> Result<(), String> {
        if !self.allow_hardware.load(Ordering::Acquire) {
            return Ok(());
        }
        let configured_timeout = {
            let mut guard = self
                .state
                .lock()
                .map_err(|_| "watchdog mutex poisoned".to_string())?;
            if guard.disarmed || guard.fd.is_some() {
                return Ok(());
            }
            guard.fd = open(
                "/dev/watchdog",
                OFlags::WRONLY | OFlags::CLOEXEC,
                Mode::empty(),
            )
            .ok();
            if guard.fd.is_none() {
                return Ok(());
            }
            guard.timeout_secs
        };
        let _ = self.set_timeout(configured_timeout);
        Ok(())
    }

    /// Pause background monitor watchdog petting for the lifetime of the returned guard.
    pub fn pause_background_petting(&self) -> ProbePetPauseGuard<'_> {
        self.probe_pause_depth.fetch_add(1, Ordering::AcqRel);
        ProbePetPauseGuard { driver: self }
    }

    /// Returns `true` while a `Reversible` `health_probe` has paused background petting.
    pub fn is_background_petting_paused(&self) -> bool {
        self.probe_pause_depth.load(Ordering::Acquire) > 0
    }

    /// Returns `true` if backed by an open `/dev/watchdog` file descriptor.
    pub fn is_hardware(&self) -> bool {
        self.state
            .lock()
            .map(|s| s.fd.is_some() && !s.disarmed)
            .unwrap_or(false)
    }

    /// Returns `true` if [`WatchdogDriver::disarm_magic_close`] has been executed.
    pub fn is_disarmed(&self) -> bool {
        self.state.lock().map(|s| s.disarmed).unwrap_or(false)
    }

    /// Returns the configured watchdog timeout in seconds.
    pub fn timeout_secs(&self) -> u32 {
        self.state
            .lock()
            .map(|s| s.timeout_secs)
            .unwrap_or(DEFAULT_WATCHDOG_TIMEOUT_SECS)
    }

    /// Returns how many times [`WatchdogDriver::pet`] succeeded.
    pub fn pet_count(&self) -> u64 {
        self.state.lock().map(|s| s.pet_count).unwrap_or(0)
    }

    /// Returns the timestamp of the most recent pet (or initialization).
    pub fn last_pet(&self) -> Instant {
        self.state
            .lock()
            .map(|s| s.last_pet)
            .unwrap_or_else(|_| Instant::now())
    }

    /// Configure the hardware watchdog timeout via `WDIOC_SETTIMEOUT` (`0xc0045706`).
    pub fn set_timeout(&self, secs: u32) -> Result<u32, String> {
        let mut guard = self
            .state
            .lock()
            .map_err(|_| "watchdog mutex poisoned".to_string())?;
        if guard.disarmed {
            return Err("watchdog already disarmed".to_string());
        }

        let mut timeout_val: libc::c_int =
            i32::try_from(secs).map_err(|_| format!("watchdog timeout {secs} out of range"))?;

        if let Some(fd) = guard.fd.as_ref() {
            // SAFETY: `fd` is an open `/dev/watchdog` descriptor and `timeout_val` is a valid
            // stack-allocated `c_int` matching Linux `WDIOC_SETTIMEOUT` (`_IOWR('W', 6, int)`).
            let rc = unsafe {
                libc::ioctl(
                    fd.as_raw_fd(),
                    WDIOC_SETTIMEOUT as _,
                    &mut timeout_val as *mut libc::c_int,
                )
            };
            if rc < 0 {
                let err = std::io::Error::last_os_error();
                return Err(format!("WDIOC_SETTIMEOUT failed: {err}"));
            }
        }

        let applied = u32::try_from(timeout_val.max(0)).unwrap_or(secs);
        guard.timeout_secs = applied;
        Ok(applied)
    }

    /// Pet the watchdog (`WDIOC_KEEPALIVE` with `write(b"1")` fallback) and update software timer.
    pub fn pet(&self) -> Result<(), String> {
        let mut guard = self
            .state
            .lock()
            .map_err(|_| "watchdog mutex poisoned".to_string())?;
        if guard.disarmed {
            return Err("watchdog already disarmed".to_string());
        }

        if let Some(fd) = guard.fd.as_ref() {
            let mut dummy: libc::c_int = 0;
            // SAFETY: `fd` is an open `/dev/watchdog` descriptor and `dummy` is a valid
            // stack-allocated `c_int` for Linux `WDIOC_KEEPALIVE` (`_IOR('W', 5, int)`).
            let rc = unsafe {
                libc::ioctl(
                    fd.as_raw_fd(),
                    WDIOC_KEEPALIVE as _,
                    &mut dummy as *mut libc::c_int,
                )
            };
            if rc < 0 {
                rustix::io::write(fd, b"1")
                    .map_err(|e| format!("watchdog keepalive write failed: {e}"))?;
            }
        }

        guard.last_pet = Instant::now();
        guard.pet_count = guard.pet_count.saturating_add(1);
        Ok(())
    }

    /// Write the Linux Magic Close byte `'V'` to `/dev/watchdog` before closing the FD
    /// so clean `!poweroff` / `!reboot` does not trip a hardware reset.
    pub fn disarm_magic_close(&self) -> Result<(), String> {
        let mut guard = self
            .state
            .lock()
            .map_err(|_| "watchdog mutex poisoned".to_string())?;
        if guard.disarmed {
            return Ok(());
        }

        if let Some(fd) = guard.fd.take() {
            let write_res = rustix::io::write(&fd, b"V");
            drop(fd);
            write_res.map_err(|e| format!("watchdog magic close write('V') failed: {e}"))?;
        }
        guard.disarmed = true;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn software_watchdog_pet_timeout_and_magic_close() {
        let wd = WatchdogDriver::software_only(10);
        assert!(!wd.is_hardware());
        assert!(!wd.is_disarmed());
        assert_eq!(wd.timeout_secs(), 10);
        assert_eq!(wd.pet_count(), 0);

        wd.pet().expect("pet succeeds in software mode");
        assert_eq!(wd.pet_count(), 1);

        let applied = wd.set_timeout(15).expect("set_timeout succeeds");
        assert_eq!(applied, 15);
        assert_eq!(wd.timeout_secs(), 15);

        wd.disarm_magic_close().expect("magic close succeeds");
        assert!(wd.is_disarmed());
        assert!(wd.pet().is_err());
        assert!(wd.set_timeout(20).is_err());
        // Idempotent second call
        wd.disarm_magic_close().expect("second magic close is ok");
    }

    #[test]
    fn fd_watchdog_writes_keepalive_and_magic_v_before_closing() {
        let (rx, tx) = std::os::unix::net::UnixStream::pair().expect("unix socket pair");
        let write_fd = OwnedFd::from(tx);
        let wd = WatchdogDriver::from_fd(write_fd, 10);
        assert!(wd.is_hardware());

        wd.pet().expect("pet writes keepalive byte");
        let mut buf = [0u8; 8];
        let n = rustix::io::read(&rx, &mut buf).expect("read keepalive");
        assert_eq!(&buf[..n], b"1");

        wd.disarm_magic_close()
            .expect("magic close writes 'V' and closes fd");
        assert!(!wd.is_hardware());
        assert!(wd.is_disarmed());

        let n = rustix::io::read(&rx, &mut buf).expect("read magic close");
        assert_eq!(&buf[..n], b"V");

        // Write end is now closed, so subsequent read observes EOF (0 bytes).
        let eof = rustix::io::read(&rx, &mut buf).expect("read eof");
        assert_eq!(eof, 0);
    }

    #[test]
    fn probe_pause_guard_toggles_and_restores_on_drop() {
        let wd = WatchdogDriver::lazy(10);
        assert!(!wd.is_hardware());
        assert!(!wd.is_background_petting_paused());
        {
            let _g1 = wd.pause_background_petting();
            assert!(wd.is_background_petting_paused());
            {
                let _g2 = wd.pause_background_petting();
                assert!(wd.is_background_petting_paused());
            }
            assert!(wd.is_background_petting_paused());
        }
        assert!(!wd.is_background_petting_paused());
    }
}
