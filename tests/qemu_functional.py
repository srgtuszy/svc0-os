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
import atexit
import codecs
import json
import os
import pathlib
import re
import select
import shutil
import socket
import subprocess
import sys
import tempfile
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
    ssh_tmp = None
    admin_key_path = None
    wrong_key_path = None
    if has_nic:
        ssh_tmp = tempfile.mkdtemp(prefix="svc0-smoke-ssh-")
        atexit.register(shutil.rmtree, ssh_tmp, True)
        admin_key_path = os.path.join(ssh_tmp, "id_admin")
        wrong_key_path = os.path.join(ssh_tmp, "id_wrong")
        for kp in (admin_key_path, wrong_key_path):
            subprocess.run(
                ["ssh-keygen", "-t", "ed25519", "-N", "", "-f", kp, "-q"],
                check=True,
            )
        admin_blob = pathlib.Path(admin_key_path + ".pub").read_text(encoding="utf-8").split()[1]
        if "-append" in cmd:
            ap_idx = cmd.index("-append") + 1
            cmd[ap_idx] = f"{cmd[ap_idx]} svc0.ssh_key={admin_blob}"
    vm = Vm(arch, cmd)
    metrics = {"arch": arch}
    expect_arch = os.environ.get("SVC0_SMOKE_EXPECT_ARCH")
    tier1_timeout = int(os.environ.get("SVC0_SMOKE_TIER1_TIMEOUT", "240"))
    max_anon_kib = int(os.environ.get("SVC0_SMOKE_MAX_ANON_KIB", "0"))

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
    metrics["boot_uptime_ms"] = boot_ms
    if max_boot_ms > 0 and boot_ms >= max_boot_ms:
        vm.fail(f"boot_uptime={boot_ms}ms exceeds {max_boot_ms}ms budget")

    vm.expect("!prove-noshell", r"EPERM \(blocked by kernel BPF seccomp\)", what="seccomp execve=EPERM")
    vm.expect("!ping", r"PONG pid=1\b", what="PONG pid=1")

    # Plugin registry (both base and full modes): 44 core plugins listed, info renders signature.
    mark = len(vm.text)
    vm.expect("!plugin list", r"\[ok\] plugin_list \(ReadOnly, \d+ us\)", 20, "!plugin list [ok]")
    # `run_script` is the last core spec row; wait for its full row over serial before checking rows.
    vm.wait_for(r"\brun_script\s+core/scripts\s+ReadOnly\s+yes\b", 20, mark, "!plugin list table complete")
    listed = vm.text[mark:]
    core_rows = re.findall(r"^\s+([a-z][a-z0-9_]*)\s+core/[a-z]+\s+(?:ReadOnly|Reversible|Destructive)\s+yes\b",
                           listed, re.M)
    if len(set(core_rows)) != 44:
        vm.fail(f"!plugin list shows {len(set(core_rows))} enabled core plugin rows (expected 44)")
    for core in ("list_processes", "kill_process", "get_memory_stats", "gpio_read", "ble_status", "write_managed_file"):
        if not re.search(rf"\b{core}\s+core/", listed):
            vm.fail(f"!plugin list missing core plugin row {core}")
    vm.expect("!plugin info get_memory_stats",
              r"\[plugin\] get_memory_stats\(\)[^\r\n]*\r?\n\s+source=core/[^\r\n]*safety=ReadOnly enabled=true",
              20, "!plugin info get_memory_stats")
    vm.expect("!plugin info no_such_plugin", r"\[err\] plugin info", 20, "!plugin info unknown")
    vm.expect("!plugin call kill_process pid=1 signal=SIGKILL", r"\[err\]|\[rejected\]", 20,
              "!plugin call kill_process pid=1 rejected")
    vm.expect("!ping", r"PONG pid=1\b", what="PONG after !plugin commands")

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
            ("!net", r"\[ok\] list_net_interfaces"), ("!model", r"\[model\][^\r\n]*\r?\n"),
            ("!events", r"\[reflex\]|\[rollback\]"), ("!help", r"Tier-0"),
        ]:
            vm.expect(cmd_line, pat)
        lat = []
        for _ in range(5):
            _, m = vm.expect("!mem", r"\[tier0\] (\d+) us")
            lat.append(int(m.group(1)))
        metrics["tier0_mem_us_median"] = sorted(lat)[len(lat) // 2]
        _, m = vm.expect("!ping", r"PONG pid=1\b")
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

        # Starts with "!" so the (tty-truncated) line is a Tier-0 parse error, not a 4 KB Tier-1 prompt.
        vm.send("!" + "A" * 10000)
        vm.expect("!ping", r"PONG pid=1\b", 20, "PONG after hostile oversized line")
        checks.append("hostile-line")

        if has_nic:
            # Strict by default: non-interactive `ssh host cmd` (stdin=/dev/null, as in scripts/cron)
            # must print the reply AND exit 0 with an authorized `ssh-ed25519` key for `admin`, while
            # rejecting keyless, wrong-key, and `root@...` login attempts.
            relaxed = os.environ.get("SVC0_SMOKE_SSH_RELAXED") == "1"
            deadline = time.monotonic() + 40
            last = ""
            while True:
                t_ssh = time.monotonic()
                try:
                    pr = subprocess.Popen(
                        ["ssh", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                         "-o", "BatchMode=yes", "-o", "LogLevel=ERROR", "-o", "ConnectTimeout=8",
                         "-o", "IdentitiesOnly=yes", "-i", admin_key_path,
                         "-p", str(ssh_port), "admin@127.0.0.1", "!ping"],
                        stdin=subprocess.PIPE if relaxed else subprocess.DEVNULL,
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                    if relaxed:
                        time.sleep(2)
                        pr.stdin.close()
                    so, se = pr.stdout.read(), pr.stderr.read()
                    rc = pr.wait(timeout=30)
                    last = f"rc={rc} out={(so + se).strip()!r}"
                except subprocess.TimeoutExpired:
                    pr.kill()
                    rc, so, last = -1, "", "<ssh timeout>"
                vm.pump(0)
                if "PONG pid=1" in so and (relaxed or rc == 0):
                    metrics["ssh_exec_ms"] = int((time.monotonic() - t_ssh) * 1000)
                    break
                if time.monotonic() > deadline:
                    vm.fail(f"embedded SSH exec (`ssh host '!ping'` with stdin=/dev/null) failed: {last}")
                vm.idle(2.0)

            for neg_label, neg_args in [
                ("keyless", ["-o", "PubkeyAuthentication=no", "admin@127.0.0.1"]),
                ("wrong-key", ["-o", "IdentitiesOnly=yes", "-i", wrong_key_path, "admin@127.0.0.1"]),
                ("root-user", ["-o", "IdentitiesOnly=yes", "-i", admin_key_path, "root@127.0.0.1"]),
            ]:
                neg = subprocess.run(
                    ["ssh", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                     "-o", "BatchMode=yes", "-o", "LogLevel=ERROR", "-o", "ConnectTimeout=8",
                     "-p", str(ssh_port), *neg_args, "!ping"],
                    stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=20,
                )
                vm.pump(0)
                if neg.returncode == 0 or "PONG" in neg.stdout:
                    vm.fail(f"SSH security gate failed: {neg_label} unexpectedly succeeded: out={neg.stdout!r}")
            checks.append("ssh-exec+pubkey-gate")

        want_tier1 = os.environ.get("SVC0_SMOKE_TIER1") == "1" or (arch == "x86_64" and has_model)
        if want_tier1:
            for prompt in ("how much memory is free?", "show the network interfaces"):
                mark = len(vm.text)
                t1 = time.monotonic()
                vm.send(prompt)
                vm.wait_for(r"\[gemma\] (?!error)", tier1_timeout, mark, "Tier-1 [gemma] call")
                seg = vm.text[mark:]
                if "[gemma] error" in seg:
                    vm.fail("Tier-1 inference error: " + seg[-400:])
                # Pythonic tool call `<tool>(k=v, ...)` (plugin architecture); legacy JSON still accepted.
                m = vm.wait_for(r"\[gemma\] ([a-z][a-z0-9_]*\([^\r\n]*\)|\{.*?\}) \((\d+) tok, (\d+) ms, ([\d.]+) tok/s\)",
                                30, mark, "Tier-1 [gemma] stats")
                call = m.group(1)
                if call.startswith("{"):
                    json.loads(call)  # must be valid JSON
                elif not re.fullmatch(r"[a-z][a-z0-9_]*\((|[a-z_][a-z0-9_]*=[^\r\n]*)\)", call):
                    vm.fail(f"Tier-1 [gemma] emitted a malformed Pythonic call: {call!r}")
                vm.wait_for(r"\[ok\] |\[safety\] |\[rejected\] |\[err\] |\[rollback\] ", 60, mark,
                            "Tier-1 guarded execution result")
                metrics.setdefault("tier1", []).append({
                    "prompt": prompt, "call": call, "tokens": int(m.group(2)),
                    "ms": int(m.group(3)), "tok_s": float(m.group(4)),
                    "wall_ms_incl_warmup": int((time.monotonic() - t1) * 1000)})
                if "[safety]" in vm.text[mark:]:
                    vm.expect("n", r"cancelled")
            out, _ = vm.expect("!model", r"\[model\][^\r\n]*\r?\n")
            metrics["model"] = re.search(r"\[model\][^\r\n]*", out).group(0)
            if expect_arch and f"arch={expect_arch}" not in metrics["model"]:
                vm.fail(f"expected loaded arch={expect_arch}, got {metrics['model']!r}")
            if "state=loaded" not in metrics["model"]:
                vm.fail(f"model not loaded after Tier-1: {metrics['model']!r}")
            checks.append("tier1-gemma")

        out, _ = vm.expect("!mem", r"Slab:\s*\d+ KiB")
        mm = re.search(r"MemTotal:\s*(\d+) KiB \| MemAvail:\s*(\d+) KiB \| MemFree:\s*(\d+) KiB", out)
        am = re.search(r"AnonRSS:\s*(\d+) KiB \| Cached:\s*(\d+) KiB \| Slab:\s*(\d+) KiB", out)
        if mm and am:
            total, avail, free = map(int, mm.groups())
            anon, cached, slab = map(int, am.groups())
            metrics["mem_kib"] = {"total": total, "used": total - avail, "free": free,
                                  "anon": anon, "cached": cached, "slab": slab}
            if max_anon_kib and anon >= max_anon_kib:
                vm.fail(f"AnonPages {anon} KiB >= {max_anon_kib} KiB: weights heap-copied instead of mmap-backed")
        elif max_anon_kib:
            vm.fail("could not parse !mem output for AnonPages check")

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
    if ssh_tmp is not None:
        shutil.rmtree(ssh_tmp, ignore_errors=True)
    print("METRICS " + json.dumps(metrics, sort_keys=True))
    budget = f"< {max_boot_ms} ms" if max_boot_ms > 0 else "no budget"
    print(f"PASS ({arch}): ready in {boot_ms} ms ({budget}), mode={'full' if full else 'base'}, "
          f"checks={checks}, VFS {sorted(mounted)}, clean poweroff rc=0.")


if __name__ == "__main__":
    main()
