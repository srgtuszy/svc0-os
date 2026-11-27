#!/usr/bin/env python3
"""Verifier QEMU functional harness (owned by @verifier), driven by scripts/qemu-smoke.sh.

usage: qemu_functional.py <arch> <max_boot_ms> <qemu> [args...]
  - any argv element containing __SSH_PORT__ is rewritten to a free 127.0.0.1 port.

Base mode (always): SVC0_READY banner, seccomp LOCKED, 5 VFS mounts, x86 boot budget,
!prove-noshell -> EPERM, !ping -> PONG pid=1, !poweroff -> QEMU rc=0, no fatal markers.

Full mode (auto when the banner advertises `ssh=`, or forced with SVC0_SMOKE_FULL=1):
every Tier-0 telemetry command, pid 0/1 rejection, destructive [y/N] gate on a live
chaos child, live Reversible rollback (`!link lo down`), sysctl allow/deny, hostile
oversized UART line, embedded SSH exec over hostfwd, Tier-1 Gemma inference (x86_64 with
model disk, or SVC0_SMOKE_TIER1=1), and /dev/watchdog survival past its 10 s timeout.
"""
import codecs
import os
import re
import select
import socket
import subprocess
import sys
import time

FATAL = ("Kernel panic", "panicked at", "Attempted to kill init", "RUST_BACKTRACE", "Oops:",
         "watchdog: BUG", "segfault")


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class Vm:
    def __init__(self, arch, cmd):
        self.arch = arch
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT)
        self.fd = self.proc.stdout.fileno()
        self.dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.text = ""

    def fail(self, msg):
        sys.stdout.write("\n----- console tail -----\n" + self.text[-3000:] + "\n")
        try:
            self.proc.kill()
        except Exception:
            pass
        print(f"FAIL ({self.arch}): {msg}", file=sys.stderr)
        sys.exit(1)

    def pump(self, timeout):
        ready, _, _ = select.select([self.fd], [], [], timeout)
        if not ready:
            return True
        chunk = os.read(self.fd, 65536)
        if not chunk:
            return False
        s = self.dec.decode(chunk)
        sys.stdout.write(s)
        sys.stdout.flush()
        self.text += s
        return True

    def wait_for(self, pattern, timeout, start=0, what=None):
        rx = re.compile(pattern)
        deadline = time.monotonic() + timeout
        while True:
            m = rx.search(self.text, start)
            if m:
                return m
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.fail(f"timed out after {timeout}s waiting for {what or pattern!r}")
            if not self.pump(min(remaining, 0.25)) and self.proc.poll() is not None:
                self.fail(f"QEMU exited (rc={self.proc.returncode}) while waiting for {what or pattern!r}")

    def send(self, line):
        self.proc.stdin.write(line.encode() + b"\n")
        self.proc.stdin.flush()

    def expect(self, line, pattern, timeout=15, what=None):
        mark = len(self.text)
        self.send(line)
        m = self.wait_for(pattern, timeout, mark, what or f"{line!r} -> {pattern!r}")
        return self.text[mark:m.end()], m

    def idle(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if not self.pump(0.25) and self.proc.poll() is not None:
                self.fail(f"QEMU exited (rc={self.proc.returncode}) during idle wait")


def main():
    arch = sys.argv[1]
    max_boot_ms = int(sys.argv[2])
    ssh_port = free_port()
    cmd = [a.replace("__SSH_PORT__", str(ssh_port)) for a in sys.argv[3:]]
    has_nic = any("hostfwd=" in a for a in cmd)
    has_model = any("model-" in a and "readonly=on" in a for a in cmd)
    vm = Vm(arch, cmd)

    boot_timeout = 60 if arch == "x86_64" else 180
    ready = vm.wait_for(r"SVC0_READY", boot_timeout, what="SVC0_READY")
    t_ready = time.monotonic()
    banner = vm.text[:ready.end()]

    if "seccomp=LOCKED" not in banner:
        vm.fail("banner lacks seccomp=LOCKED")
    m = re.search(r"vfs=\[([^\]]*)\]", banner)
    if not m:
        vm.fail("missing vfs=[...] mount list in banner")
    mounted = set(re.findall(r'"([^"]+)"', m.group(1)))
    for mp in ("/proc", "/sys", "/sys/fs/cgroup", "/dev", "/tmp"):
        if mp not in mounted:
            vm.fail(f"VFS mount {mp} missing from banner {sorted(mounted)}")
    m = re.search(r"boot_uptime=(\d+)ms", banner)
    if not m:
        vm.fail("missing boot_uptime=<n>ms in banner")
    boot_ms = int(m.group(1))
    if max_boot_ms > 0 and boot_ms >= max_boot_ms:
        vm.fail(f"boot_uptime={boot_ms}ms exceeds {max_boot_ms}ms budget")

    vm.expect("!prove-noshell", r"EPERM \(blocked by kernel BPF seccomp\)", what="seccomp execve=EPERM")
    vm.expect("!ping", r"PONG pid=1\b", what="PONG pid=1")

    force = os.environ.get("SVC0_SMOKE_FULL") == "1"
    full = force or "ssh=" in banner
    if force and "ssh=" not in banner:
        vm.fail("SVC0_SMOKE_FULL=1 but banner does not advertise ssh= (Stage-B wiring missing)")
    checks = ["base"]

    if full:
        for cmd_line, pat in [
            ("!mem", r"MemTotal:"), ("!ps", r"\[ok\] list_processes"),
            ("!df", r"\[ok\] get_disk_usage"), ("!psi", r"\[ok\] get_psi_pressure"),
            ("!kmsg 5", r"\[ok\] read_kernel_logs"), ("!hw", r"\[ok\] get_hardware_telemetry"),
            ("!net", r"\[ok\] list_net_interfaces"), ("!model", r"\[model\]"),
            ("!events", r"\[reflex\]|\[rollback\]"), ("!help", r"Tier-0"),
        ]:
            vm.expect(cmd_line, pat)
        out, _ = vm.expect("!mem", r"\[tier0\] (\d+) us")
        checks.append("tier0-telemetry")

        for bad in ("!kill 1 SIGKILL", "!kill 0", "!kill 1 TERM"):
            vm.expect(bad, r"\[rejected\]", what=f"{bad} rejected")
        checks.append("pid1-guard")

        out, m = vm.expect("!chaos memhog 32", r"\[chaos\][^\n]*pid=(\d+)", 20, "chaos memhog child pid")
        child = m.group(1)
        vm.expect("!ps", r"chaos-memhog", what="chaos-memhog visible in !ps")
        vm.expect(f"!kill {child} SIGKILL", r"\[y/N\]", what="destructive confirmation prompt")
        vm.expect("n", r"cancelled", what="confirmation cancelled")
        vm.expect("!ps", r"chaos-memhog", what="chaos child survived cancelled kill")
        vm.expect("!chaos stop", r"\[chaos\]")
        vm.idle(1.0)
        out, _ = vm.expect("!ps", r"\[ok\] list_processes[\s\S]*?(?=svc0)")
        if "chaos-memhog" in out:
            vm.fail("chaos-memhog still listed after !chaos stop")
        checks.append("destructive-gate+chaos")

        vm.expect("!link lo down", r"\[rollback\] set_link_state", 20, "live Reversible auto-rollback")
        vm.expect("!net", r"\blo: <UP", what="lo restored UP after rollback")
        checks.append("reversible-rollback")

        vm.expect("!sysctl vm.swappiness=10", r"\[ok\] write_sysctl")
        vm.expect("!sysctl kernel.core_pattern=|/x", r"\[err\]|\[rejected\]|\[tier0\] [^\n]*(invalid|disallowed)",
                  what="kernel.core_pattern denied")
        checks.append("sysctl-allow/deny")

        vm.send("A" * 10000)
        vm.expect("!ping", r"PONG pid=1\b", 20, "PONG after hostile oversized line")
        checks.append("hostile-line")

        if has_nic:
            deadline = time.monotonic() + 40
            last = ""
            while True:
                try:
                    r = subprocess.run(
                        ["ssh", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                         "-o", "BatchMode=yes", "-o", "LogLevel=ERROR", "-o", "ConnectTimeout=8",
                         "-p", str(ssh_port), "admin@127.0.0.1", "!ping"],
                        capture_output=True, text=True, timeout=30)
                    last = (r.stdout + r.stderr).strip()
                except subprocess.TimeoutExpired:
                    last = "<ssh timeout>"
                vm.pump(0)
                if "PONG pid=1" in last:
                    break
                if time.monotonic() > deadline:
                    vm.fail(f"embedded SSH exec over hostfwd failed: {last!r}")
                vm.idle(2.0)
            checks.append("ssh-exec")

        want_tier1 = os.environ.get("SVC0_SMOKE_TIER1") == "1" or (arch == "x86_64" and has_model)
        if want_tier1:
            mark = len(vm.text)
            vm.send("how much memory is free?")
            vm.wait_for(r"\[gemma\] (?!error)", 240, mark, "Tier-1 [gemma] JSON")
            if "[gemma] error" in vm.text[mark:]:
                vm.fail("Tier-1 inference error: " + vm.text[mark:][-400:])
            vm.wait_for(r"\[ok\] |\[safety\] |\[rejected\] |\[err\] ", 30, mark, "Tier-1 guarded execution result")
            if "[safety]" in vm.text[mark:]:
                vm.expect("n", r"cancelled")
            checks.append("tier1-gemma")

        # Survive past the 10 s hardware watchdog timeout: the epoll monitor must keep it petted.
        remaining = 16.0 - (time.monotonic() - t_ready)
        if remaining > 0:
            vm.idle(remaining)
        vm.expect("!ping", r"PONG pid=1\b", 15, "PONG after >16 s uptime (watchdog kept alive)")
        if vm.text.count("SVC0_READY") != 1:
            vm.fail("system rebooted (SVC0_READY seen more than once)")
        checks.append("watchdog-alive")

    vm.send("!poweroff")
    try:
        rc = vm.proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        vm.fail("QEMU did not exit after !poweroff")
    while vm.pump(0.1):
        if vm.proc.poll() is not None and not select.select([vm.fd], [], [], 0)[0]:
            break
    for needle in FATAL:
        if needle in vm.text:
            vm.fail(f"fatal marker {needle!r} in console output")
    if rc != 0:
        vm.fail(f"QEMU exited with status {rc} (expected clean poweroff 0)")
    budget = f"< {max_boot_ms} ms" if max_boot_ms > 0 else "no budget"
    print(f"PASS ({arch}): ready in {boot_ms} ms ({budget}), mode={'full' if full else 'base'}, "
          f"checks={checks}, VFS {sorted(mounted)}, clean poweroff rc=0.")


if __name__ == "__main__":
    main()
