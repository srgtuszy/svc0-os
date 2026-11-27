//! Bare-kernel `PID 1` (`/init`) entrypoint for `svc0-os`.
//! Phase-0 bootstrap verified across `x86_64` KVM and `aarch64` TCG;
//! full subsystem wiring owned by `worker-init` during Phase 1 sprints.

use abi_contract::NoShellProof;
use rustix::fs::{mkdir, Mode};
use rustix::mount::{mount, MountFlags};
use rustix::system::{reboot, RebootCommand};
use std::ffi::CStr;
use std::io::{self, BufRead, Write};
use std::path::Path;

fn ensure_dir(path: &str, mode: u32) {
    let _ = mkdir(path, Mode::from_raw_mode(mode));
}

fn mount_vfs() -> Vec<&'static str> {
    let mut mounted = Vec::new();
    let specs: &[(&str, &str, &str, MountFlags, u32)] = &[
        ("proc", "/proc", "proc", MountFlags::NOSUID | MountFlags::NOEXEC | MountFlags::NODEV, 0o555),
        ("sysfs", "/sys", "sysfs", MountFlags::NOSUID | MountFlags::NOEXEC | MountFlags::NODEV, 0o555),
        ("devtmpfs", "/dev", "devtmpfs", MountFlags::NOSUID, 0o755),
        ("tmpfs", "/tmp", "tmpfs", MountFlags::NOSUID | MountFlags::NODEV, 0o1777),
    ];

    for &(src, target, fstype, flags, mode) in specs {
        ensure_dir(target, mode);
        if mount(src, target, fstype, flags, CStr::from_bytes_with_nul(b"\0").unwrap()).is_ok()
            || Path::new(target).exists()
        {
            mounted.push(target);
        }
    }

    ensure_dir("/sys/fs/cgroup", 0o555);
    if mount(
        "cgroup2",
        "/sys/fs/cgroup",
        "cgroup2",
        MountFlags::NOSUID | MountFlags::NOEXEC | MountFlags::NODEV,
        CStr::from_bytes_with_nul(b"\0").unwrap(),
    )
    .is_ok()
    {
        mounted.push("/sys/fs/cgroup");
    }

    if Path::new("/dev/vda").exists() {
        ensure_dir("/models", 0o555);
        if mount(
            "/dev/vda",
            "/models",
            "ext4",
            MountFlags::RDONLY | MountFlags::NODEV | MountFlags::NOEXEC,
            CStr::from_bytes_with_nul(b"\0").unwrap(),
        )
        .is_ok()
        {
            mounted.push("/models");
        }
    }

    mounted
}

/// Install a strict 8-instruction classic BPF `seccomp` filter permanently denying
/// `SYS_execve` and `SYS_execveat` with `EPERM` (`1`), while allowing all other syscalls.
fn install_execve_seccomp_lock() -> Result<(), i32> {
    #[repr(C)]
    struct SockFilter {
        code: u16,
        jt: u8,
        jf: u8,
        k: u32,
    }

    #[repr(C)]
    struct SockFprog {
        len: u16,
        filter: *const SockFilter,
    }

    const BPF_LD_W_ABS: u16 = 0x20;
    const BPF_JMP_JEQ_K: u16 = 0x15;
    const BPF_RET_K: u16 = 0x06;
    const SECCOMP_RET_ALLOW: u32 = 0x7fff_0000;
    const SECCOMP_RET_ERRNO_EPERM: u32 = 0x0005_0001; // SECCOMP_RET_ERRNO | EPERM(1)
    const SECCOMP_SET_MODE_FILTER: libc::c_ulong = 1;

    #[cfg(target_arch = "x86_64")]
    const EXPECTED_AUDIT_ARCH: u32 = 0xc000_003e; // AUDIT_ARCH_X86_64
    #[cfg(target_arch = "x86_64")]
    const NR_EXECVE: u32 = 59;
    #[cfg(target_arch = "x86_64")]
    const NR_EXECVEAT: u32 = 322;

    #[cfg(target_arch = "aarch64")]
    const EXPECTED_AUDIT_ARCH: u32 = 0xc000_00b7; // AUDIT_ARCH_AARCH64
    #[cfg(target_arch = "aarch64")]
    const NR_EXECVE: u32 = 221;
    #[cfg(target_arch = "aarch64")]
    const NR_EXECVEAT: u32 = 281;

    let filter = [
        // [0] Load seccomp_data.arch (offset 4)
        SockFilter { code: BPF_LD_W_ABS, jt: 0, jf: 0, k: 4 },
        // [1] If arch != EXPECTED_AUDIT_ARCH -> jump to [6] (PC+1=2, 2+4=6)
        SockFilter { code: BPF_JMP_JEQ_K, jt: 0, jf: 4, k: EXPECTED_AUDIT_ARCH },
        // [2] Load seccomp_data.nr (offset 0)
        SockFilter { code: BPF_LD_W_ABS, jt: 0, jf: 0, k: 0 },
        // [3] If nr == SYS_execve -> jump to [6] (EPERM)
        SockFilter { code: BPF_JMP_JEQ_K, jt: 2, jf: 0, k: NR_EXECVE },
        // [4] If nr == SYS_execveat -> jump to [6] (EPERM)
        SockFilter { code: BPF_JMP_JEQ_K, jt: 1, jf: 0, k: NR_EXECVEAT },
        // [5] Allow
        SockFilter { code: BPF_RET_K, jt: 0, jf: 0, k: SECCOMP_RET_ALLOW },
        // [6] Deny with EPERM
        SockFilter { code: BPF_RET_K, jt: 0, jf: 0, k: SECCOMP_RET_ERRNO_EPERM },
    ];

    let prog = SockFprog {
        len: filter.len() as u16,
        filter: filter.as_ptr(),
    };

    // SAFETY: `PR_SET_NO_NEW_PRIVS` takes integer constants only; `seccomp(SECCOMP_SET_MODE_FILTER)`
    // reads `prog` synchronously during the syscall while `filter` is live on the stack.
    unsafe {
        if libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0 {
            return Err(*libc::__errno_location());
        }
        if libc::syscall(libc::SYS_seccomp, SECCOMP_SET_MODE_FILTER, 0usize, &prog as *const SockFprog) != 0 {
            return Err(*libc::__errno_location());
        }
    }
    Ok(())
}

fn verify_no_shell() -> NoShellProof {
    let sh_exists = Path::new("/bin/sh").exists();
    let argv: [*const libc::c_char; 2] = [c"/bin/sh".as_ptr(), core::ptr::null()];
    let envp: [*const libc::c_char; 1] = [core::ptr::null()];
    // SAFETY: Under our `seccomp` filter `execve` immediately returns `-1` (`EPERM`) without
    // replacing the process image; even without `seccomp`, `/bin/sh` does not exist (`ENOENT`).
    let errno = unsafe {
        let rc = libc::execve(c"/bin/sh".as_ptr(), argv.as_ptr(), envp.as_ptr());
        if rc == 0 { 0 } else { *libc::__errno_location() }
    };
    let name = match errno {
        libc::EPERM => "EPERM (blocked by kernel BPF seccomp)",
        libc::ENOENT => "ENOENT (/bin/sh absent)",
        other => {
            return NoShellProof {
                sh_exists_in_vfs: sh_exists,
                execve_errno: other,
                execve_error_name: format!("errno={other}"),
                summary: format!("sh_exists={sh_exists}, execve(/bin/sh) -> errno={other}"),
            };
        }
    };
    NoShellProof {
        sh_exists_in_vfs: sh_exists,
        execve_errno: errno,
        execve_error_name: name.to_string(),
        summary: format!("sh_exists={sh_exists}, execve(\"/bin/sh\") -> {name}"),
    }
}

fn read_uptime_ms() -> u64 {
    std::fs::read_to_string("/proc/uptime")
        .ok()
        .and_then(|s| s.split_whitespace().next()?.parse::<f64>().ok())
        .map(|secs| (secs * 1000.0) as u64)
        .unwrap_or(0)
}

fn main() {
    let pid = std::process::id();
    let mounted = mount_vfs();
    let seccomp_status = match install_execve_seccomp_lock() {
        Ok(()) => "LOCKED (execve/execveat -> EPERM)".to_string(),
        Err(e) => format!("WARN (errno={e})"),
    };
    let uptime_ms = read_uptime_ms();
    let model_present = Path::new("/models/model.gguf").exists();

    println!();
    println!("================================================================");
    println!(" svc0-os v0.1.0 | Pure-Rust Bare-Kernel Syscall Agent OS");
    println!(" arch={} | pid={} | boot_uptime={}ms", std::env::consts::ARCH, pid, uptime_ms);
    println!(" vfs={:?}", mounted);
    println!(" seccomp={} | model_mounted={}", seccomp_status, model_present);
    println!("================================================================");
    println!("SVC0_READY");

    let stdin = io::stdin();
    let mut stdout = io::stdout();
    loop {
        print!("svc0# ");
        let _ = stdout.flush();
        let mut line = String::new();
        match stdin.lock().read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {
                let cmd = line.trim();
                if cmd.is_empty() {
                    continue;
                }
                match cmd {
                    "!ping" => println!("PONG pid={pid} uptime={}ms", read_uptime_ms()),
                    "!prove-noshell" => {
                        let proof = verify_no_shell();
                        println!("[noshell] {}", proof.summary);
                    }
                    "!reboot" | "!poweroff" => {
                        println!("[svc0] syncing filesystems and powering off...");
                        rustix::fs::sync();
                        if pid == 1 {
                            let _ = reboot(RebootCommand::PowerOff);
                        }
                        break;
                    }
                    other => {
                        if let Some(tool) = console_io::parse_tier0_shortcut(other) {
                            println!("[tier0] parsed {:?}", tool);
                        } else {
                            println!("[phase0] unknown input '{other}' (Phase-1 console/Gemma wiring pending)");
                        }
                    }
                }
            }
            Err(_) => break,
        }
    }
}
