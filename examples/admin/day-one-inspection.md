# Day-One Inspection and Security Audit

Use these commands after your first UART or SSH login to check OS health and `seccomp` isolation.

## 1. Check `PID 1`, Memory, Storage, and Hardware (Tier-0)

```svc0-tier0
!ping
!mem
!df
!df /data
!ps 10
!psi
!hw
!kmsg 15
!events 10
```

## 2. Ask the Same Questions in Plain English (Tier-1)

```text
svc0# how much free memory and disk space do I have?
[gemma] get_memory_stats()
[ok] get_memory_stats (ReadOnly)
[gemma] get_disk_usage()
[ok] get_disk_usage (ReadOnly)
[reply] Available RAM and free /data storage appear in one grounded summary.

svc0# which processes use the most memory right now?
svc0# show CPU temperature and active scaling governor
```

## 3. Prove Zero-Shell Kernel Isolation

Run `!prove-noshell` to check that `/bin/sh` does not exist and that the kernel blocks `execve` inside `gemma-worker`:

```svc0-tier0
!prove-noshell
```

Expected output:

```text
[noshell] sh_exists=false, execve("/bin/sh") -> EPERM (blocked by kernel BPF seccomp)
```

## 4. Check Safety Approval Modes

Inspect or change destructive confirmation mode for the current session:

```svc0-tier0
!auto off
!history
!clear
```
