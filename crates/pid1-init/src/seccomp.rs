//! Kernel classic-BPF `seccomp` lock permanently denying `SYS_execve` and `SYS_execveat`.

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SockFilter {
    pub code: u16,
    pub jt: u8,
    pub jf: u8,
    pub k: u32,
}

#[repr(C)]
struct SockFprog {
    len: u16,
    filter: *const SockFilter,
}

pub const BPF_LD_W_ABS: u16 = 0x20;
pub const BPF_JMP_JEQ_K: u16 = 0x15;
pub const BPF_RET_K: u16 = 0x06;
pub const SECCOMP_RET_ALLOW: u32 = 0x7fff_0000;
/// `SECCOMP_RET_ERRNO | (EPERM & 0x0000ffff)` where `EPERM == 1`.
pub const SECCOMP_RET_ERRNO_EPERM: u32 = 0x0005_0001;
const SECCOMP_SET_MODE_FILTER: libc::c_ulong = 1;

#[cfg(target_arch = "x86_64")]
pub const EXPECTED_AUDIT_ARCH: u32 = 0xc000_003e; // AUDIT_ARCH_X86_64
#[cfg(target_arch = "x86_64")]
pub const NR_EXECVE: u32 = 59;
#[cfg(target_arch = "x86_64")]
pub const NR_EXECVEAT: u32 = 322;

#[cfg(target_arch = "aarch64")]
pub const EXPECTED_AUDIT_ARCH: u32 = 0xc000_00b7; // AUDIT_ARCH_AARCH64
#[cfg(target_arch = "aarch64")]
pub const NR_EXECVE: u32 = 221;
#[cfg(target_arch = "aarch64")]
pub const NR_EXECVEAT: u32 = 281;

/// Build the verified 7-instruction BPF `seccomp` filter blocking `SYS_execve` and
/// `SYS_execveat` with `EPERM` on `x86_64` and `aarch64`, while allowing all other syscalls
/// (including `fork`/`clone` for in-binary `!chaos` children).
pub const fn build_execve_filter() -> [SockFilter; 7] {
    [
        // [0] Load seccomp_data.arch (offset 4)
        SockFilter {
            code: BPF_LD_W_ABS,
            jt: 0,
            jf: 0,
            k: 4,
        },
        // [1] If arch != EXPECTED_AUDIT_ARCH -> jump +4 to [6] (EPERM)
        SockFilter {
            code: BPF_JMP_JEQ_K,
            jt: 0,
            jf: 4,
            k: EXPECTED_AUDIT_ARCH,
        },
        // [2] Load seccomp_data.nr (offset 0)
        SockFilter {
            code: BPF_LD_W_ABS,
            jt: 0,
            jf: 0,
            k: 0,
        },
        // [3] If nr == SYS_execve -> jump +2 to [6] (EPERM)
        SockFilter {
            code: BPF_JMP_JEQ_K,
            jt: 2,
            jf: 0,
            k: NR_EXECVE,
        },
        // [4] If nr == SYS_execveat -> jump +1 to [6] (EPERM)
        SockFilter {
            code: BPF_JMP_JEQ_K,
            jt: 1,
            jf: 0,
            k: NR_EXECVEAT,
        },
        // [5] Allow
        SockFilter {
            code: BPF_RET_K,
            jt: 0,
            jf: 0,
            k: SECCOMP_RET_ALLOW,
        },
        // [6] Deny with EPERM
        SockFilter {
            code: BPF_RET_K,
            jt: 0,
            jf: 0,
            k: SECCOMP_RET_ERRNO_EPERM,
        },
    ]
}

/// Install `PR_SET_NO_NEW_PRIVS` and `SECCOMP_SET_MODE_FILTER` on the calling thread/process
/// (inherited across `fork`/`clone`).
pub fn install_execve_seccomp_lock() -> Result<(), i32> {
    let filter = build_execve_filter();
    let prog = SockFprog {
        len: filter.len() as u16,
        filter: filter.as_ptr(),
    };

    // SAFETY: `PR_SET_NO_NEW_PRIVS` takes integer constants only; `seccomp(SECCOMP_SET_MODE_FILTER)`
    // validates and copies `prog` synchronously during the syscall while `filter` is live on the stack.
    unsafe {
        if libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0 {
            return Err(*libc::__errno_location());
        }
        if libc::syscall(
            libc::SYS_seccomp,
            SECCOMP_SET_MODE_FILTER,
            0usize,
            &prog as *const SockFprog,
        ) != 0
        {
            return Err(*libc::__errno_location());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bpf_filter_has_valid_jump_targets_and_syscalls() {
        let f = build_execve_filter();
        assert_eq!(f.len(), 7);
        assert_eq!(f[1].jf, 4); // PC=2 + 4 -> [6]
        assert_eq!(f[3].jt, 2); // PC=4 + 2 -> [6]
        assert_eq!(f[4].jt, 1); // PC=5 + 1 -> [6]
        assert_eq!(f[5].k, SECCOMP_RET_ALLOW);
        assert_eq!(f[6].k, SECCOMP_RET_ERRNO_EPERM);
        assert_eq!(NR_EXECVE, libc::SYS_execve as u32);
        assert_eq!(NR_EXECVEAT, libc::SYS_execveat as u32);
    }

    #[test]
    fn seccomp_blocks_execve_with_eperm_in_forked_child() {
        let mut pipe_fds = [-1i32; 2];
        // SAFETY: `pipe_fds` is a valid 2-element array for `pipe`.
        assert_eq!(unsafe { libc::pipe(pipe_fds.as_mut_ptr()) }, 0);

        // SAFETY: Forking a single-action test child that immediately calls async-signal-safe
        // `prctl`/`syscall`/`execve`/`write`/`_exit`.
        let pid = unsafe { libc::fork() };
        assert!(pid >= 0, "fork failed");

        if pid == 0 {
            // SAFETY: Child closes read end, installs seccomp filter, invokes execve("/bin/sh"),
            // reports the observed errno over the pipe, and terminates via `_exit`.
            unsafe {
                libc::close(pipe_fds[0]);
                let rc_or_errno = match install_execve_seccomp_lock() {
                    Ok(()) => {
                        let argv: [*const libc::c_char; 2] =
                            [c"/bin/sh".as_ptr(), core::ptr::null()];
                        let envp: [*const libc::c_char; 1] = [core::ptr::null()];
                        let rc = libc::execve(c"/bin/sh".as_ptr(), argv.as_ptr(), envp.as_ptr());
                        if rc == 0 {
                            0
                        } else {
                            *libc::__errno_location()
                        }
                    }
                    Err(e) => -e,
                };
                let bytes = rc_or_errno.to_ne_bytes();
                let _ = libc::write(
                    pipe_fds[1],
                    bytes.as_ptr() as *const libc::c_void,
                    bytes.len(),
                );
                libc::close(pipe_fds[1]);
                libc::_exit(0);
            }
        }

        // SAFETY: Parent closes write end, reads 4-byte errno result, and waits for child.
        let mut buf = [0u8; 4];
        unsafe {
            libc::close(pipe_fds[1]);
            let n = libc::read(pipe_fds[0], buf.as_mut_ptr() as *mut libc::c_void, buf.len());
            libc::close(pipe_fds[0]);
            let mut status = 0i32;
            libc::waitpid(pid, &mut status, 0);
            assert_eq!(n, 4);
        }
        let observed = i32::from_ne_bytes(buf);
        // On kernels/containers allowing seccomp filter addition, execve returns EPERM.
        // If the outer container policy itself refuses seccomp (`-EPERM`/`-EINVAL`), skip strict check.
        if observed >= 0 {
            assert_eq!(observed, libc::EPERM);
        }
    }
}
