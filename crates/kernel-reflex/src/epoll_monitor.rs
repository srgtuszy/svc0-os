//! Non-blocking `epoll` kernel event monitor (`/dev/kmsg`, `NETLINK_KOBJECT_UEVENT`,
//! and cgroup v2 PSI `/proc/pressure/{memory,cpu,io}`) with a bounded 64-event ring
//! buffer and live `tokio::sync::broadcast` fan-out.

use crate::watchdog::WatchdogDriver;
use abi_contract::{KernelEvent, PsiResource};
use rustix::event::{epoll, eventfd, EventfdFlags};
use rustix::fd::{AsFd, FromRawFd, OwnedFd};
use rustix::fs::{open, seek, Mode, OFlags, SeekFrom};
use rustix::io::Errno;
use rustix::time::{
    timerfd_create, timerfd_settime, Itimerspec, Timespec, TimerfdClockId, TimerfdFlags,
    TimerfdTimerFlags,
};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use tokio::sync::broadcast;

/// Maximum number of recent [`KernelEvent`] items retained in memory.
pub const EVENT_RING_CAPACITY: usize = 64;
/// Default `tokio::sync::broadcast` channel capacity for live event streaming.
pub const BROADCAST_CAPACITY: usize = 64;
/// Periodic PSI fallback poll interval (ensures `< 1s` detection of `!chaos memhog`).
pub const PSI_POLL_INTERVAL_MS: u64 = 500;
/// Minimum PSI `some avg10` percentage required to raise a Memory/IO spike alert.
pub const PSI_SOME_AVG10_THRESHOLD: f32 = 0.5;
/// Minimum 500ms `some total` microsecond jump required to raise a Memory/IO spike alert.
pub const PSI_SOME_TOTAL_DELTA_US: u64 = 25_000;
/// Minimum PSI `some avg10` percentage required to raise a CPU spike alert
/// (raised above Memory/IO so 2-core `SCHED_IDLE` LLM inference does not spam `[reflex]`).
pub const CPU_PSI_SOME_AVG10_THRESHOLD: f32 = 5.0;
/// Minimum 500ms `some total` microsecond jump required to raise a CPU spike alert.
pub const CPU_PSI_SOME_TOTAL_DELTA_US: u64 = 250_000;
/// Default deduplication cooldown for Memory/IO PSI resources.
pub const PSI_ALERT_COOLDOWN: Duration = Duration::from_secs(2);
/// Default deduplication cooldown for CPU PSI alerts in the background monitor.
pub const CPU_PSI_ALERT_COOLDOWN: Duration = Duration::from_secs(10);
/// Read buffer size for `/dev/kmsg` (matches Linux `CONSOLE_EXT_LOG_MAX` = 8192).
pub const KMSG_READ_BUF_SIZE: usize = 8192;

const TOKEN_STOP: u64 = 1;
const TOKEN_KMSG: u64 = 2;
const TOKEN_UEVENT: u64 = 3;
const TOKEN_TIMER: u64 = 4;
const TOKEN_PSI_CPU: u64 = 5;
const TOKEN_PSI_MEM: u64 = 6;
const TOKEN_PSI_IO: u64 = 7;

const PSI_TRIGGER_BYTES: &[u8] = b"some 50000 1000000\0";
const CPU_PSI_TRIGGER_BYTES: &[u8] = b"some 250000 1000000\0";

/// Thread-safe bounded ring buffer + live broadcast hub for [`KernelEvent`].
#[derive(Debug)]
pub struct EventHub {
    ring: Mutex<VecDeque<KernelEvent>>,
    tx: broadcast::Sender<KernelEvent>,
}

impl Default for EventHub {
    fn default() -> Self {
        Self::new()
    }
}

impl EventHub {
    pub fn new() -> Self {
        let (tx, _) = broadcast::channel(BROADCAST_CAPACITY);
        Self {
            ring: Mutex::new(VecDeque::with_capacity(EVENT_RING_CAPACITY)),
            tx,
        }
    }

    /// Record an event into the bounded ring buffer (evicting oldest if > 64) and broadcast it.
    pub fn push(&self, ev: KernelEvent) {
        if let Ok(mut guard) = self.ring.lock() {
            while guard.len() >= EVENT_RING_CAPACITY {
                guard.pop_front();
            }
            guard.push_back(ev.clone());
        }
        let _ = self.tx.send(ev);
    }

    /// Return up to `limit` most recent events in chronological order.
    pub fn recent(&self, limit: usize) -> Vec<KernelEvent> {
        if limit == 0 {
            return Vec::new();
        }
        let Ok(guard) = self.ring.lock() else {
            return Vec::new();
        };
        let skip = guard.len().saturating_sub(limit);
        guard.iter().skip(skip).cloned().collect()
    }

    /// Subscribe to live [`KernelEvent`] broadcasts.
    pub fn subscribe(&self) -> broadcast::Receiver<KernelEvent> {
        self.tx.subscribe()
    }
}

/// Parse a single `/dev/kmsg` record (`<prio>,<seq>,<ts>,<flags>;<message>`).
///
/// Emits `KernelEvent::KernelLogAlert` when syslog severity `level <= 4` (warning or worse)
/// or when the message contains critical OOM/watchdog markers or critical Bluetooth firmware/HCI/SMP
/// error signatures (while suppressing routine `Bluetooth:` / `SMP:` info chatter).
pub fn parse_kmsg_line(raw: &str) -> Option<KernelEvent> {
    let trimmed = raw.trim_end_matches(&['\r', '\n'][..]);
    let (header, msg_part) = trimmed.split_once(';')?;
    let mut fields = header.split(',');
    let prio: u32 = fields.next()?.trim().parse().ok()?;
    let seq: u64 = fields.next()?.trim().parse().ok()?;
    let level = (prio & 0x7) as u8;

    let message = msg_part
        .lines()
        .next()
        .unwrap_or("")
        .trim_end_matches(&['\r', '\n'][..])
        .to_string();
    if message.is_empty() {
        return None;
    }

    let is_bt_critical = message.contains("BCM: firmware Patch file not found")
        || (message.contains("Bluetooth: hci")
            && (message.contains("tx timeout")
                || message.contains("hardware error")
                || message.contains("failed")))
        || (message.contains("Bluetooth:")
            && message.contains("SMP")
            && (message.contains("fail")
                || message.contains("error")
                || message.contains("timeout")
                || message.contains("reject")));

    let is_critical_keyword = message.contains("Out of memory")
        || message.contains("Killed process")
        || message.to_ascii_lowercase().contains("watchdog")
        || is_bt_critical;

    if level <= 4 || is_critical_keyword {
        Some(KernelEvent::KernelLogAlert {
            level,
            seq,
            message,
        })
    } else {
        None
    }
}

/// Parse a NUL-separated `NETLINK_KOBJECT_UEVENT` datagram into `KernelEvent::Uevent`.
pub fn parse_uevent_payload(buf: &[u8]) -> Option<KernelEvent> {
    let mut action = None;
    let mut subsystem = None;
    let mut devpath = None;

    for token in buf.split(|&b| b == 0) {
        if token.is_empty() {
            continue;
        }
        let field = String::from_utf8_lossy(token);
        if let Some(val) = field.strip_prefix("ACTION=") {
            action = Some(val.to_string());
        } else if let Some(val) = field.strip_prefix("SUBSYSTEM=") {
            subsystem = Some(val.to_string());
        } else if let Some(val) = field.strip_prefix("DEVPATH=") {
            devpath = Some(val.to_string());
        }
    }

    let action = action?;
    let subsystem = subsystem.unwrap_or_else(|| "unknown".to_string());
    let devpath = devpath?;
    Some(KernelEvent::Uevent {
        action,
        subsystem,
        devpath,
    })
}

/// Parsed subset of `/proc/pressure/{cpu,memory,io}` metrics:
/// `(some_avg10, full_avg10, some_total_us)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PsiSample {
    pub some_avg10: f32,
    pub full_avg10: f32,
    pub some_total_us: u64,
}

/// Parse `/proc/pressure/{cpu,memory,io}` text into [`PsiSample`].
pub fn parse_psi_metrics(content: &str) -> Option<PsiSample> {
    let mut some_avg10 = None;
    let mut some_total_us = None;
    let mut full_avg10 = 0.0_f32;

    for line in content.lines() {
        let mut parts = line.split_whitespace();
        match parts.next() {
            Some("some") => {
                for kv in parts {
                    if let Some(v) = kv.strip_prefix("avg10=") {
                        some_avg10 = v.parse::<f32>().ok();
                    } else if let Some(v) = kv.strip_prefix("total=") {
                        some_total_us = v.parse::<u64>().ok();
                    }
                }
            }
            Some("full") => {
                for kv in parts {
                    if let Some(v) = kv.strip_prefix("avg10=") {
                        if let Ok(parsed) = v.parse::<f32>() {
                            full_avg10 = parsed;
                        }
                    }
                }
            }
            _ => {}
        }
    }

    Some(PsiSample {
        some_avg10: some_avg10?,
        full_avg10,
        some_total_us: some_total_us?,
    })
}

#[derive(Debug, Default)]
struct PsiResourceState {
    prev_some_total_us: Option<u64>,
    last_alert: Option<Instant>,
}

/// Stateful PSI spike detector with per-resource cooldown deduplication.
#[derive(Debug)]
pub struct PsiTracker {
    cooldown: Duration,
    cpu_cooldown: Duration,
    cpu: PsiResourceState,
    memory: PsiResourceState,
    io: PsiResourceState,
}

impl Default for PsiTracker {
    fn default() -> Self {
        Self {
            cooldown: PSI_ALERT_COOLDOWN,
            cpu_cooldown: CPU_PSI_ALERT_COOLDOWN,
            cpu: PsiResourceState::default(),
            memory: PsiResourceState::default(),
            io: PsiResourceState::default(),
        }
    }
}

impl PsiTracker {
    pub fn new(cooldown: Duration) -> Self {
        Self {
            cooldown,
            cpu_cooldown: cooldown,
            cpu: PsiResourceState::default(),
            memory: PsiResourceState::default(),
            io: PsiResourceState::default(),
        }
    }

    /// Evaluate a fresh [`PsiSample`] for `resource` at `now`, returning a
    /// [`KernelEvent::PsiSpike`] if thresholds are exceeded and cooldown elapsed.
    pub fn observe_sample(
        &mut self,
        resource: PsiResource,
        sample: PsiSample,
        now: Instant,
    ) -> Option<KernelEvent> {
        let (state, avg_thresh, delta_thresh, res_cooldown) = match resource {
            PsiResource::Cpu => (
                &mut self.cpu,
                CPU_PSI_SOME_AVG10_THRESHOLD,
                CPU_PSI_SOME_TOTAL_DELTA_US,
                self.cpu_cooldown,
            ),
            PsiResource::Memory => (
                &mut self.memory,
                PSI_SOME_AVG10_THRESHOLD,
                PSI_SOME_TOTAL_DELTA_US,
                self.cooldown,
            ),
            PsiResource::Io => (
                &mut self.io,
                PSI_SOME_AVG10_THRESHOLD,
                PSI_SOME_TOTAL_DELTA_US,
                self.cooldown,
            ),
        };

        let delta_us = state
            .prev_some_total_us
            .map(|prev| sample.some_total_us.saturating_sub(prev))
            .unwrap_or(0);
        state.prev_some_total_us = Some(sample.some_total_us);

        let is_spike = sample.some_avg10 >= avg_thresh || delta_us >= delta_thresh;
        if !is_spike {
            return None;
        }

        let cooldown_ok = state
            .last_alert
            .map(|last| now.duration_since(last) >= res_cooldown)
            .unwrap_or(true);
        if !cooldown_ok {
            return None;
        }

        state.last_alert = Some(now);
        Some(KernelEvent::PsiSpike {
            resource,
            some_avg10: sample.some_avg10,
            full_avg10: sample.full_avg10,
        })
    }
}

/// Handle to the background `epoll` monitor thread; signals clean stop on [`Drop`].
#[derive(Debug)]
pub struct EpollMonitorHandle {
    stop_fd: OwnedFd,
    thread: Option<JoinHandle<()>>,
}

impl Drop for EpollMonitorHandle {
    fn drop(&mut self) {
        let one: [u8; 8] = 1_u64.to_ne_bytes();
        let _ = rustix::io::write(&self.stop_fd, &one);
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

/// Spawn the non-blocking `epoll` monitor thread feeding `hub` and optionally
/// keeping `watchdog` alive periodically on the 500ms timer tick.
pub fn spawn_epoll_monitor(
    hub: Arc<EventHub>,
    watchdog: Option<Arc<WatchdogDriver>>,
) -> Result<EpollMonitorHandle, String> {
    let stop_fd = eventfd(0, EventfdFlags::NONBLOCK | EventfdFlags::CLOEXEC)
        .map_err(|e| format!("eventfd failed: {e}"))?;
    let stop_fd_thread = stop_fd
        .as_fd()
        .try_clone_to_owned()
        .map_err(|e| format!("clone stop_fd failed: {e}"))?;

    let epoll_fd = epoll::create(epoll::CreateFlags::CLOEXEC)
        .map_err(|e| format!("epoll_create1 failed: {e}"))?;

    epoll::add(
        &epoll_fd,
        &stop_fd_thread,
        epoll::EventData::new_u64(TOKEN_STOP),
        epoll::EventFlags::IN,
    )
    .map_err(|e| format!("epoll_add stop_fd failed: {e}"))?;

    let kmsg_fd = open_kmsg_at_end();
    if let Some(ref fd) = kmsg_fd {
        let _ = epoll::add(
            &epoll_fd,
            fd,
            epoll::EventData::new_u64(TOKEN_KMSG),
            epoll::EventFlags::IN,
        );
    }

    let uevent_fd = open_uevent_netlink();
    if let Some(ref fd) = uevent_fd {
        let _ = epoll::add(
            &epoll_fd,
            fd,
            epoll::EventData::new_u64(TOKEN_UEVENT),
            epoll::EventFlags::IN,
        );
    }

    let psi_cpu_fd = open_psi_trigger("/proc/pressure/cpu", CPU_PSI_TRIGGER_BYTES);
    if let Some(ref fd) = psi_cpu_fd {
        let _ = epoll::add(
            &epoll_fd,
            fd,
            epoll::EventData::new_u64(TOKEN_PSI_CPU),
            epoll::EventFlags::PRI,
        );
    }

    let psi_mem_fd = open_psi_trigger("/proc/pressure/memory", PSI_TRIGGER_BYTES);
    if let Some(ref fd) = psi_mem_fd {
        let _ = epoll::add(
            &epoll_fd,
            fd,
            epoll::EventData::new_u64(TOKEN_PSI_MEM),
            epoll::EventFlags::PRI,
        );
    }

    let psi_io_fd = open_psi_trigger("/proc/pressure/io", PSI_TRIGGER_BYTES);
    if let Some(ref fd) = psi_io_fd {
        let _ = epoll::add(
            &epoll_fd,
            fd,
            epoll::EventData::new_u64(TOKEN_PSI_IO),
            epoll::EventFlags::PRI,
        );
    }

    let timer_fd = create_psi_timerfd()?;
    epoll::add(
        &epoll_fd,
        &timer_fd,
        epoll::EventData::new_u64(TOKEN_TIMER),
        epoll::EventFlags::IN,
    )
    .map_err(|e| format!("epoll_add timer_fd failed: {e}"))?;

    let thread = std::thread::Builder::new()
        .name("kernel-reflex-epoll".to_string())
        .spawn(move || {
            run_epoll_loop(
                hub,
                watchdog,
                epoll_fd,
                stop_fd_thread,
                kmsg_fd,
                uevent_fd,
                psi_cpu_fd,
                psi_mem_fd,
                psi_io_fd,
                timer_fd,
            );
        })
        .map_err(|e| format!("failed to spawn epoll monitor thread: {e}"))?;

    Ok(EpollMonitorHandle {
        stop_fd,
        thread: Some(thread),
    })
}

fn open_kmsg_at_end() -> Option<OwnedFd> {
    let fd = open(
        "/dev/kmsg",
        OFlags::RDONLY | OFlags::NONBLOCK | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .ok()?;
    let _ = seek(&fd, SeekFrom::End(0));
    Some(fd)
}

fn open_uevent_netlink() -> Option<OwnedFd> {
    // SAFETY: `libc::socket` with `AF_NETLINK`, `SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC`,
    // and protocol `NETLINK_KOBJECT_UEVENT` (15) creates a new kernel-managed socket FD.
    // On success (>= 0), ownership is immediately wrapped in `OwnedFd`.
    let raw_fd = unsafe {
        libc::socket(
            libc::AF_NETLINK,
            libc::SOCK_DGRAM | libc::SOCK_NONBLOCK | libc::SOCK_CLOEXEC,
            libc::NETLINK_KOBJECT_UEVENT,
        )
    };
    if raw_fd < 0 {
        return None;
    }
    // SAFETY: `raw_fd` was just returned by `libc::socket` and is uniquely owned.
    let owned_fd = unsafe { OwnedFd::from_raw_fd(raw_fd) };

    // SAFETY: `sockaddr_nl` is a plain C struct with no invariants; zeroing initializes
    // padding and fields cleanly before setting `nl_family` and `nl_groups`.
    let mut addr: libc::sockaddr_nl = unsafe { std::mem::zeroed() };
    addr.nl_family = libc::AF_NETLINK as libc::sa_family_t;
    addr.nl_pid = 0;
    addr.nl_groups = 1;

    // SAFETY: `owned_fd` is valid and `addr` points to a properly sized `sockaddr_nl`.
    let rc = unsafe {
        libc::bind(
            raw_fd,
            (&addr as *const libc::sockaddr_nl).cast::<libc::sockaddr>(),
            std::mem::size_of::<libc::sockaddr_nl>() as libc::socklen_t,
        )
    };
    if rc < 0 {
        return None;
    }
    Some(owned_fd)
}

fn open_psi_trigger(path: &str, trigger_bytes: &[u8]) -> Option<OwnedFd> {
    let fd = open(
        path,
        OFlags::RDWR | OFlags::NONBLOCK | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .ok()?;
    if rustix::io::write(&fd, trigger_bytes).is_err() {
        return None;
    }
    Some(fd)
}

fn create_psi_timerfd() -> Result<OwnedFd, String> {
    let fd = timerfd_create(
        TimerfdClockId::Monotonic,
        TimerfdFlags::NONBLOCK | TimerfdFlags::CLOEXEC,
    )
    .map_err(|e| format!("timerfd_create failed: {e}"))?;
    let interval_ns = (PSI_POLL_INTERVAL_MS * 1_000_000) as _;
    let spec = Itimerspec {
        it_interval: Timespec {
            tv_sec: 0,
            tv_nsec: interval_ns,
        },
        it_value: Timespec {
            tv_sec: 0,
            tv_nsec: interval_ns,
        },
    };
    timerfd_settime(&fd, TimerfdTimerFlags::empty(), &spec)
        .map_err(|e| format!("timerfd_settime failed: {e}"))?;
    Ok(fd)
}

#[allow(clippy::too_many_arguments)]
fn run_epoll_loop(
    hub: Arc<EventHub>,
    watchdog: Option<Arc<WatchdogDriver>>,
    epoll_fd: OwnedFd,
    _stop_fd: OwnedFd,
    kmsg_fd: Option<OwnedFd>,
    uevent_fd: Option<OwnedFd>,
    psi_cpu_fd: Option<OwnedFd>,
    psi_mem_fd: Option<OwnedFd>,
    psi_io_fd: Option<OwnedFd>,
    timer_fd: OwnedFd,
) {
    let mut events = epoll::EventVec::with_capacity(16);
    let mut psi_tracker = PsiTracker::default();
    let mut read_buf = [0u8; KMSG_READ_BUF_SIZE];
    let mut timer_ticks: u64 = 0;

    loop {
        match epoll::wait(&epoll_fd, &mut events, -1) {
            Ok(()) => {}
            Err(Errno::INTR) => continue,
            Err(_) => break,
        }

        for ev in &events {
            match ev.data.u64() {
                TOKEN_STOP => return,
                TOKEN_KMSG => {
                    if let Some(ref fd) = kmsg_fd {
                        drain_kmsg(fd, &hub, &mut read_buf);
                    }
                }
                TOKEN_UEVENT => {
                    if let Some(ref fd) = uevent_fd {
                        drain_uevent(fd, &hub, &mut read_buf);
                    }
                }
                TOKEN_PSI_CPU => {
                    check_psi_resource(PsiResource::Cpu, &mut psi_tracker, &hub);
                }
                TOKEN_PSI_MEM => {
                    check_psi_resource(PsiResource::Memory, &mut psi_tracker, &hub);
                }
                TOKEN_PSI_IO => {
                    check_psi_resource(PsiResource::Io, &mut psi_tracker, &hub);
                }
                TOKEN_TIMER => {
                    let mut tick_buf = [0u8; 8];
                    let _ = rustix::io::read(&timer_fd, &mut tick_buf);
                    check_psi_resource(PsiResource::Memory, &mut psi_tracker, &hub);
                    check_psi_resource(PsiResource::Cpu, &mut psi_tracker, &hub);
                    check_psi_resource(PsiResource::Io, &mut psi_tracker, &hub);
                    timer_ticks = timer_ticks.wrapping_add(1);
                    if timer_ticks % 4 == 0 {
                        if let Some(ref wd) = watchdog {
                            if !wd.is_disarmed() && !wd.is_background_petting_paused() {
                                let _ = wd.pet();
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    drop((psi_cpu_fd, psi_mem_fd, psi_io_fd));
}

fn drain_kmsg(fd: &OwnedFd, hub: &EventHub, buf: &mut [u8]) {
    for _ in 0..256 {
        match rustix::io::read(fd, buf) {
            Ok(0) => break,
            Ok(n) => {
                let text = String::from_utf8_lossy(&buf[..n]);
                if let Some(ev) = parse_kmsg_line(&text) {
                    hub.push(ev);
                }
            }
            Err(Errno::AGAIN) => break,
            Err(Errno::PIPE) => continue,
            Err(Errno::INVAL) => {
                let _ = seek(fd, SeekFrom::End(0));
                break;
            }
            Err(_) => break,
        }
    }
}

fn drain_uevent(fd: &OwnedFd, hub: &EventHub, buf: &mut [u8]) {
    for _ in 0..256 {
        match rustix::io::read(fd, buf) {
            Ok(0) => break,
            Ok(n) => {
                if let Some(ev) = parse_uevent_payload(&buf[..n]) {
                    hub.push(ev);
                }
            }
            Err(Errno::AGAIN) => break,
            Err(Errno::NOBUFS) => continue,
            Err(_) => break,
        }
    }
}

fn check_psi_resource(resource: PsiResource, tracker: &mut PsiTracker, hub: &EventHub) {
    let path = match resource {
        PsiResource::Cpu => "/proc/pressure/cpu",
        PsiResource::Memory => "/proc/pressure/memory",
        PsiResource::Io => "/proc/pressure/io",
    };
    let Ok(content) = std::fs::read_to_string(path) else {
        return;
    };
    let Some(sample) = parse_psi_metrics(&content) else {
        return;
    };
    if let Some(ev) = tracker.observe_sample(resource, sample, Instant::now()) {
        hub.push(ev);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kmsg_parser_filters_warn_err_and_critical_keywords() {
        // Level 4 (warn) emits alert
        let warn = parse_kmsg_line("4,102,551234,-;ext4: filesystem mounted read-only\n")
            .expect("warn level <= 4");
        assert_eq!(
            warn,
            KernelEvent::KernelLogAlert {
                level: 4,
                seq: 102,
                message: "ext4: filesystem mounted read-only".into(),
            }
        );

        // Facility + level (11 = 1*8 + 3 = err) emits alert with level 3
        let err = parse_kmsg_line("11,200,900000,-;blk_update_request: I/O error\n")
            .expect("err level 3");
        assert_eq!(
            err,
            KernelEvent::KernelLogAlert {
                level: 3,
                seq: 200,
                message: "blk_update_request: I/O error".into(),
            }
        );

        // Info (level 6) with critical keywords emits alert
        assert!(parse_kmsg_line("6,300,100,-;Out of memory: Killed process 42 (chaos)\n").is_some());
        assert!(parse_kmsg_line("6,301,100,-;Killed process 42 (chaos) total-vm:512000kB\n").is_some());
        assert!(parse_kmsg_line("6,302,100,-;i6300esb: watchdog timer expired\n").is_some());

        // Routine info (level 6) without critical keywords is ignored
        assert!(parse_kmsg_line("6,303,100,-;virtio_net virtio1 eth0: link up\n").is_none());
        // Malformed line is ignored
        assert!(parse_kmsg_line("not-a-kmsg-record").is_none());
    }

    #[test]
    fn kmsg_parser_surfaces_ble_errors_without_info_noise() {
        // Critical Bluetooth errors at warn/err levels surface cleanly
        assert!(parse_kmsg_line("3,400,100,-;Bluetooth: hci0: command 0x2001 tx timeout\n").is_some());
        assert!(parse_kmsg_line("4,401,100,-;Bluetooth: hci0: SMP pairing failed (-5)\n").is_some());
        assert!(parse_kmsg_line("4,402,100,-;SMP: pairing key rejection\n").is_some());

        // Broadcom firmware missing is often emitted at info level (6) in Linux btbcm.c
        let fw_missing = parse_kmsg_line(
            "6,403,100,-;Bluetooth: hci0: BCM: firmware Patch file not found, tried:\n",
        )
        .expect("BCM firmware missing must surface");
        assert_eq!(
            fw_missing,
            KernelEvent::KernelLogAlert {
                level: 6,
                seq: 403,
                message: "Bluetooth: hci0: BCM: firmware Patch file not found, tried:".into(),
            }
        );

        // Critical HCI hardware error at info level surfaces
        assert!(parse_kmsg_line("6,404,100,-;Bluetooth: hci0: hardware error 0x10\n").is_some());

        // Routine Bluetooth & CPU SMP info chatter at level 6 does NOT create noise
        assert!(parse_kmsg_line("6,405,100,-;Bluetooth: Core ver 2.22\n").is_none());
        assert!(parse_kmsg_line("6,406,100,-;Bluetooth: hci0: BCM: chip id 107\n").is_none());
        assert!(parse_kmsg_line("6,407,100,-;SMP: Total of 4 processors activated\n").is_none());
    }

    #[test]
    fn uevent_parser_extracts_action_subsystem_devpath() {
        let payload = b"add@/devices/pci0000:00/virtio0/block/vda\0ACTION=add\0DEVPATH=/devices/pci0000:00/virtio0/block/vda\0SUBSYSTEM=block\0SEQNUM=17\0";
        let ev = parse_uevent_payload(payload).expect("valid uevent");
        assert_eq!(
            ev,
            KernelEvent::Uevent {
                action: "add".into(),
                subsystem: "block".into(),
                devpath: "/devices/pci0000:00/virtio0/block/vda".into(),
            }
        );

        let missing_devpath = b"ACTION=remove\0SUBSYSTEM=net\0";
        assert!(parse_uevent_payload(missing_devpath).is_none());
    }

    #[test]
    fn psi_parser_and_tracker_detect_spikes_with_cooldown() {
        let mem_txt = "some avg10=0.00 avg60=0.00 avg300=0.00 total=100000\nfull avg10=0.00 avg60=0.00 avg300=0.00 total=20000\n";
        let s0 = parse_psi_metrics(mem_txt).expect("parse mem psi");
        assert_eq!(s0.some_avg10, 0.0);
        assert_eq!(s0.full_avg10, 0.0);
        assert_eq!(s0.some_total_us, 100_000);

        let cpu_txt = "some avg10=0.75 avg60=0.20 avg300=0.05 total=500000\n";
        let cpu = parse_psi_metrics(cpu_txt).expect("parse cpu psi without full line");
        assert!((cpu.some_avg10 - 0.75).abs() < f32::EPSILON);
        assert_eq!(cpu.full_avg10, 0.0);

        let mut tracker = PsiTracker::new(Duration::from_secs(2));
        let t0 = Instant::now();

        // Baseline sample with high cumulative total does not trigger a spike
        assert!(tracker
            .observe_sample(PsiResource::Memory, s0, t0)
            .is_none());

        // Small delta (< 25_000 us) and low avg10 does not trigger
        let quiet = PsiSample {
            some_avg10: 0.10,
            full_avg10: 0.0,
            some_total_us: 110_000,
        };
        assert!(tracker
            .observe_sample(PsiResource::Memory, quiet, t0 + Duration::from_millis(500))
            .is_none());

        // Total jump >= 25_000 us triggers PsiSpike even if avg10 is still < 0.5
        let jump = PsiSample {
            some_avg10: 0.25,
            full_avg10: 0.05,
            some_total_us: 140_000,
        };
        let spike = tracker
            .observe_sample(PsiResource::Memory, jump, t0 + Duration::from_millis(1000))
            .expect("delta >= 25_000 us triggers spike");
        assert_eq!(
            spike,
            KernelEvent::PsiSpike {
                resource: PsiResource::Memory,
                some_avg10: 0.25,
                full_avg10: 0.05,
            }
        );

        // Another spike within cooldown (2s) is deduplicated
        let high_avg = PsiSample {
            some_avg10: 3.50,
            full_avg10: 1.20,
            some_total_us: 200_000,
        };
        assert!(tracker
            .observe_sample(PsiResource::Memory, high_avg, t0 + Duration::from_millis(1500))
            .is_none());

        // After cooldown elapses, spike fires again
        assert!(tracker
            .observe_sample(PsiResource::Memory, high_avg, t0 + Duration::from_millis(3100))
            .is_some());

        // Moderate CPU PSI (e.g. 2-core SCHED_IDLE LLM inference at 0.75%) is suppressed
        assert!(tracker
            .observe_sample(PsiResource::Cpu, cpu, t0 + Duration::from_millis(1100))
            .is_none());

        // High CPU PSI (>= CPU_PSI_SOME_AVG10_THRESHOLD) still fires independently of Memory cooldown
        let cpu_heavy = PsiSample {
            some_avg10: CPU_PSI_SOME_AVG10_THRESHOLD,
            full_avg10: 0.0,
            some_total_us: 600_000,
        };
        assert!(tracker
            .observe_sample(PsiResource::Cpu, cpu_heavy, t0 + Duration::from_millis(1200))
            .is_some());
        assert!(KMSG_READ_BUF_SIZE >= 8192);
    }

    #[test]
    fn event_hub_caps_ring_buffer_at_64_and_broadcasts() {
        let hub = EventHub::new();
        let mut rx = hub.subscribe();

        for seq in 0..80_u64 {
            hub.push(KernelEvent::KernelLogAlert {
                level: 4,
                seq,
                message: format!("msg-{seq}"),
            });
        }

        let all = hub.recent(100);
        assert_eq!(all.len(), EVENT_RING_CAPACITY);
        assert_eq!(
            all.first(),
            Some(&KernelEvent::KernelLogAlert {
                level: 4,
                seq: 16,
                message: "msg-16".into(),
            })
        );
        assert_eq!(
            all.last(),
            Some(&KernelEvent::KernelLogAlert {
                level: 4,
                seq: 79,
                message: "msg-79".into(),
            })
        );

        let tail5 = hub.recent(5);
        assert_eq!(tail5.len(), 5);
        assert_eq!(
            tail5.first(),
            Some(&KernelEvent::KernelLogAlert {
                level: 4,
                seq: 75,
                message: "msg-75".into(),
            })
        );
        assert!(hub.recent(0).is_empty());

        // Broadcast channel received the events pushed while subscribed (lagged or live)
        let first_recv = rx.try_recv();
        assert!(first_recv.is_ok() || matches!(first_recv, Err(broadcast::error::TryRecvError::Lagged(_))));
    }
}
