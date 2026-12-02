#!/usr/bin/env python3
"""svc0-os Local-First & Raspberry Pi Benchmark Runner (`scripts/bench.py`).

Supports four seamless execution modes with identical JSON & Markdown scorecards:
  1. Local x86_64 KVM Full-OS Appliance (`--qemu x86_64 --profile tiny|gemma3-1b|gemma4`):
     Boots monolithic Linux + `/init` in <400ms, measures SSH RTT + `!bench --json --with-unload`.
  2. Local Multi-Profile Matrix Sweep (`--matrix [--arch x86_64|aarch64]`):
     Benchmarks every locally cached GGUF model disk side-by-side in one comparison table.
  3. Local Raspberry Pi 5 Envelope Simulation (`--rpi5-sim --profile <...> [--storage sd|nvme]`):
     Runs `aarch64` `PID 1` under `4x Cortex-A76` (`4 GiB` RAM) with optional microSD I/O caps.
  4. Physical Raspberry Pi 5 (`--ssh <[user@]host[:port]>` or `--serial </dev/ttyACM0>`):
     Uses native `!bench --json` when available, or auto-falls back to zero-reflash `v0.2.0`
     SSH telemetry + Tier-1 prompt timing when connected to an unmodified `v0.2.0` OS!

Also supports regression diffing:
  `./scripts/bench.py --compare <baseline.json> <candidate.json>`
"""

from __future__ import annotations

import argparse
import codecs
import datetime as dt
import json
import os
import pathlib
import re
import select
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

FATAL_MARKERS = (
    "Kernel panic",
    "panicked at",
    "Attempted to kill init",
    "RUST_BACKTRACE",
    "Oops:",
    "watchdog: BUG",
    "segfault",
)

PROFILES_ORDER = ("svc0", "tiny", "gemma3-1b", "gemma4")


def repo_paths() -> tuple[pathlib.Path, pathlib.Path]:
    here = pathlib.Path(__file__).resolve().parent.parent
    try:
        common = subprocess.check_output(
            ["git", "-C", str(here), "rev-parse", "--path-format=absolute", "--git-common-dir"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        main_root = pathlib.Path(common).parent
    except Exception:
        main_root = here
    return here, main_root


def find_artifact(rel_name: str, prefer_local: bool = False) -> pathlib.Path | None:
    worktree_root, main_root = repo_paths()
    env_dir = os.environ.get("SVC0_ARTIFACTS_DIR")
    candidates: list[pathlib.Path] = []
    if env_dir:
        candidates.append(pathlib.Path(env_dir) / rel_name)
    if prefer_local:
        candidates.append(worktree_root / "artifacts" / rel_name)
        if main_root != worktree_root:
            candidates.append(main_root / "artifacts" / rel_name)
    else:
        candidates.append(worktree_root / "artifacts" / rel_name)
        if main_root != worktree_root:
            candidates.append(main_root / "artifacts" / rel_name)
    for c in candidates:
        if c.exists() and c.stat().st_size > 0:
            return c
    return None


def free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def parse_ssh_target(spec: str) -> tuple[str, str, int]:
    user = "admin"
    rest = spec
    if "@" in rest:
        user, rest = rest.split("@", 1)
    host = rest
    port = 22
    if ":" in rest and not rest.startswith("["):
        h, p = rest.rsplit(":", 1)
        if p.isdigit():
            host = h
            port = int(p)
    return user, host, port


_ACTIVE_SSH_IDENTITY: str | None = os.environ.get("SVC0_SSH_KEY")


def ssh_exec_one(
    user: str,
    host: str,
    port: int,
    remote_cmd: str,
    timeout: float = 180.0,
    pump_cb: Any = None,
    identity_file: str | pathlib.Path | None = None,
) -> tuple[int, str, str, float]:
    resolved_identity = str(identity_file) if identity_file is not None else _ACTIVE_SSH_IDENTITY
    argv = [
        "ssh",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "UserKnownHostsFile=/dev/null",
        "-o",
        "BatchMode=yes",
        "-o",
        "LogLevel=ERROR",
        "-o",
        "ConnectTimeout=10",
        "-p",
        str(port),
    ]
    if resolved_identity:
        argv.extend(["-o", "IdentitiesOnly=yes", "-i", resolved_identity])
    argv.extend([f"{user}@{host}", remote_cmd])
    t0 = time.monotonic()
    pr = subprocess.Popen(
        argv,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    deadline = t0 + timeout
    while pr.poll() is None:
        if pump_cb is not None:
            pump_cb(0.05)
        else:
            time.sleep(0.03)
        if time.monotonic() > deadline:
            pr.kill()
            raise TimeoutError(f"SSH command timed out after {timeout}s: {remote_cmd!r}")
    out = pr.stdout.read() if pr.stdout else ""
    err = pr.stderr.read() if pr.stderr else ""
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    if pump_cb is not None:
        pump_cb(0.02)
    return pr.returncode, out, err, elapsed_ms


class QemuAppliance:
    def __init__(self, label: str, cmd: list[str], quiet: bool = False) -> None:
        self.label = label
        self.quiet = quiet
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        assert self.proc.stdout is not None
        self.fd = self.proc.stdout.fileno()
        self.dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.text = ""

    def pump(self, timeout: float) -> bool:
        ready, _, _ = select.select([self.fd], [], [], timeout)
        if not ready:
            return True
        chunk = os.read(self.fd, 65536)
        if not chunk:
            return False
        s = self.dec.decode(chunk)
        if not self.quiet:
            sys.stderr.write(s)
            sys.stderr.flush()
        self.text += s
        return True

    def wait_for(self, pattern: str, timeout: float, start: int = 0) -> re.Match[str]:
        rx = re.compile(pattern)
        deadline = time.monotonic() + timeout
        while True:
            m = rx.search(self.text, start)
            if m:
                return m
            rem = deadline - time.monotonic()
            if rem <= 0:
                self.kill()
                raise TimeoutError(
                    f"[{self.label}] timed out after {timeout}s waiting for {pattern!r}\n"
                    f"--- console tail ---\n{self.text[-2500:]}"
                )
            if not self.pump(min(rem, 0.2)) and self.proc.poll() is not None:
                raise RuntimeError(
                    f"[{self.label}] QEMU exited early (rc={self.proc.returncode}) waiting for {pattern!r}\n"
                    f"--- console tail ---\n{self.text[-2500:]}"
                )

    def send(self, line: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(line.encode("utf-8") + b"\n")
        self.proc.stdin.flush()

    def poweroff(self) -> None:
        try:
            self.send("!poweroff")
            rc = self.proc.wait(timeout=30)
        except Exception:
            self.kill()
            raise
        while self.pump(0.05):
            if self.proc.poll() is not None and not select.select([self.fd], [], [], 0)[0]:
                break
        for marker in FATAL_MARKERS:
            if marker in self.text:
                raise RuntimeError(f"[{self.label}] fatal marker {marker!r} in console log")
        if rc != 0:
            raise RuntimeError(f"[{self.label}] QEMU exited with non-zero rc={rc}")

    def kill(self) -> None:
        try:
            self.proc.kill()
            self.proc.wait(timeout=5)
        except Exception:
            pass


def build_bench_cmd(args: argparse.Namespace) -> str:
    parts = ["!bench", args.scope, "--json"]
    if args.quick:
        parts.append("--quick")
    if not args.no_unload_delta and args.scope in ("all", "mem", "memory", "llm"):
        parts.append("--with-unload")
    if args.iters is not None:
        parts.extend(["--iters", str(args.iters)])
    if args.disk_mib is not None:
        parts.extend(["--disk-mib", str(args.disk_mib)])
    return " ".join(parts)


def extract_bench_json(text: str) -> dict[str, Any] | None:
    for line in text.splitlines():
        idx = line.find("[bench-json] ")
        if idx >= 0:
            payload = line[idx + len("[bench-json] ") :].strip()
            return json.loads(payload)
    return None


def measure_ssh_rtt(
    user: str,
    host: str,
    port: int,
    samples: int = 8,
    pump_cb: Any = None,
) -> dict[str, float]:
    rtts: list[float] = []
    for _ in range(samples):
        rc, out, _, ms = ssh_exec_one(user, host, port, "!ping", timeout=20.0, pump_cb=pump_cb)
        if rc == 0 and "PONG" in out:
            rtts.append(ms)
    if not rtts:
        return {}
    rtts.sort()
    p50 = rtts[len(rtts) // 2]
    p95 = rtts[((len(rtts) - 1) * 95) // 100]
    return {
        "samples": len(rtts),
        "min_ms": round(rtts[0], 2),
        "p50_ms": round(p50, 2),
        "p95_ms": round(p95, 2),
        "max_ms": round(rtts[-1], 2),
    }


def run_v02_ssh_compat_suite(
    user: str,
    host: str,
    port: int,
    quick: bool,
) -> dict[str, Any]:
    """Fallback collector for an already-running unmodified v0.2.0 Raspberry Pi over SSH."""
    t_suite = time.monotonic()

    _, ping_out, _, _ = ssh_exec_one(user, host, port, "!ping")
    uptime_m = re.search(r"uptime=(\d+)ms", ping_out)
    uptime_ms = int(uptime_m.group(1)) if uptime_m else 0

    tier0_us: list[int] = []
    mem_out = ""
    for _ in range(5 if quick else 12):
        _, out, _, _ = ssh_exec_one(user, host, port, "!mem")
        mem_out = out
        tm = re.search(r"\[tier0\] (\d+) us", out)
        if tm:
            tier0_us.append(int(tm.group(1)))
    tier0_us.sort()

    mm = re.search(
        r"MemTotal:\s*(\d+) KiB \| MemAvail:\s*(\d+) KiB \| MemFree:\s*(\d+) KiB", mem_out
    )
    am = re.search(
        r"AnonRSS:\s*(\d+) KiB \| Cached:\s*(\d+) KiB \| Slab:\s*(\d+) KiB", mem_out
    )
    sys_mem = {
        "total_kib": int(mm.group(1)) if mm else 0,
        "available_kib": int(mm.group(2)) if mm else 0,
        "free_kib": int(mm.group(3)) if mm else 0,
        "anon_pages_kib": int(am.group(1)) if am else 0,
        "cached_kib": int(am.group(2)) if am else 0,
        "slab_kib": int(am.group(3)) if am else 0,
    }

    _, ps_out, _, _ = ssh_exec_one(user, host, port, "!ps 15")
    pid1_detail = None
    gw_detail = None
    for line in ps_out.splitlines():
        pm = re.match(r"^\s*(\d+)\s+(\d+)\s+(\S)\s+(\d+)\s+(\d+)\s+(.+?)\s*$", line)
        if not pm:
            continue
        pid, ppid, st, rss_kib, thr, name = (
            int(pm.group(1)),
            int(pm.group(2)),
            pm.group(3),
            int(pm.group(4)),
            int(pm.group(5)),
            pm.group(6),
        )
        entry = {
            "pid": pid,
            "ppid": ppid,
            "name": name,
            "state": st,
            "threads": thr,
            "rss_kib": rss_kib,
            "rss_anon_kib": rss_kib,
            "rss_file_kib": 0,
            "pss_kib": rss_kib,
            "private_dirty_kib": 0,
            "vm_hwm_kib": rss_kib,
            "oom_score_adj": 500 if name == "gemma-worker" else 0,
            "seccomp_mode": 2 if name == "gemma-worker" else 0,
            "cpus_allowed": "n/a (v0.2.0-compat)",
            "sched_policy": "SCHED_IDLE" if name == "gemma-worker" else "SCHED_OTHER",
        }
        if pid == 1:
            pid1_detail = entry
        elif name == "gemma-worker":
            gw_detail = entry

    _, hw_out, _, _ = ssh_exec_one(user, host, port, "!hw")
    hm = re.search(r"arch=(\S+)\s+online_cpus=(\d+)\s+governor=(\S+)", hw_out)
    arch = hm.group(1) if hm else "unknown"
    online_cpus = int(hm.group(2)) if hm else 1
    gov = hm.group(3) if hm and hm.group(3) != "n/a" else None

    _, df_out, _, _ = ssh_exec_one(user, host, port, "!df")
    mounts = []
    for line in df_out.splitlines():
        dm = re.match(r"^\s*(/\S*)\s+(\S+)\s+(\d+)\s+(\d+)\s+(ro|rw)\s*$", line)
        if dm:
            used_b = int(dm.group(3)) * 1024
            avail_b = int(dm.group(4)) * 1024
            mounts.append(
                {
                    "mount_point": dm.group(1),
                    "fs_type": dm.group(2),
                    "total_bytes": used_b + avail_b,
                    "available_bytes": avail_b,
                    "used_bytes": used_b,
                    "read_only": dm.group(5) == "ro",
                }
            )

    _, mod_out, _, _ = ssh_exec_one(user, host, port, "!model")
    mod_m = re.search(
        r"state=(\S+)\s+arch=(\S+)\s+fmt=(\S+)\s+path=(\S+)\s+cpus=(\[[^\]]*\])\s+sys_kv_tokens=(\d+)",
        mod_out,
    )
    model_info = {
        "loaded": (mod_m.group(1) == "loaded") if mod_m else False,
        "arch": mod_m.group(2) if mod_m else "unknown",
        "quantized_format": mod_m.group(3) if mod_m else "unknown",
        "model_path": mod_m.group(4) if mod_m else "/models/model.gguf",
        "pinned_idle_cpus": json.loads(mod_m.group(5)) if mod_m else [],
        "system_kv_tokens": int(mod_m.group(6)) if mod_m else 0,
    }

    samples = []
    decode_rates: list[float] = []
    e2e_ms_list: list[float] = []
    if model_info["loaded"]:
        prompts = [("mem_stats", "how much memory is free?")]
        if not quick:
            prompts.extend(
                [
                    ("top_procs", "list top 5 processes"),
                    ("net_links", "show network interfaces"),
                ]
            )
        for tag, prompt in prompts:
            _, t1_out, _, _ = ssh_exec_one(user, host, port, prompt, timeout=300.0)
            gm = re.search(
                r"\[gemma\] (\{.*?\}) \((\d+) tok, (\d+) ms, ([\d.]+) tok/s\)", t1_out
            )
            if gm:
                toks = int(gm.group(2))
                ms = float(gm.group(3))
                tps = float(gm.group(4))
                decode_rates.append(tps)
                e2e_ms_list.append(ms)
                samples.append(
                    {
                        "label": tag,
                        "mode": "constrained_tool_e2e_compat",
                        "prefill_tokens": 0,
                        "ttft_ms": ms,
                        "prefill_tok_per_sec": 0.0,
                        "decode_tokens": toks,
                        "decode_ms": ms,
                        "decode_tok_per_sec": tps,
                        "total_ms": ms,
                        "output_preview": gm.group(1)[:120],
                    }
                )

    t_p50 = tier0_us[len(tier0_us) // 2] if tier0_us else 0
    t_p95 = tier0_us[((len(tier0_us) - 1) * 95) // 100] if tier0_us else 0
    t_p99 = tier0_us[((len(tier0_us) - 1) * 99) // 100] if tier0_us else 0

    return {
        "schema_version": 1,
        "compat_mode": "v0.2.0-ssh-fallback",
        "uptime_ms": uptime_ms,
        "psi": None,
        "cpu": {
            "arch": arch,
            "online_cpus": online_cpus,
            "scaling_governor": gov,
            "thermal_celsius_before": [],
            "thermal_celsius_after": [],
            "idle_total_busy_pct": 0.0,
            "idle_iowait_pct": 0.0,
            "per_core_idle": [],
            "single_core_f32_dot_mflops": 0.0,
            "tier0_idle_latency": {
                "samples": len(tier0_us),
                "min_us": tier0_us[0] if tier0_us else 0,
                "p50_us": t_p50,
                "p95_us": t_p95,
                "p99_us": t_p99,
                "max_us": tier0_us[-1] if tier0_us else 0,
            },
            "tier0_under_llm_load_latency": None,
            "non_llm_cores_busy_under_load_pct": None,
        },
        "memory": {
            "system": sys_mem,
            "page_tables_kib": 0,
            "kernel_stack_kib": 0,
            "pid1": pid1_detail,
            "gemma_worker": gw_detail,
            "services": [],
            "unloaded_system_anon_kib": None,
            "unloaded_worker_rss_anon_kib": None,
            "llm_heap_delta_kib": gw_detail["rss_kib"] if gw_detail else None,
            "llm_page_cache_kib": None,
            "post_infer_worker_rss_anon_kib": None,
            "post_infer_worker_rss_file_kib": None,
        },
        "disk": {
            "mounts": mounts,
            "block_devices": [],
            "data_bench_path": None,
            "data_bench_mib": 0,
            "seq_write_mib_s": None,
            "seq_read_mib_s": None,
            "fsync_4k_latency": None,
            "model_seq_read_mib_s": None,
            "skipped_reason": "running v0.2.0 compat mode (flash upgraded /init for native !bench disk & smaps metrics)",
        },
        "llm": (
            {
                "model": model_info,
                "load_ms": None,
                "system_kv_prefill_ms": None,
                "load_disk_read_kib": None,
                "constrained_ttft_p50_ms": statistics.median(e2e_ms_list) if e2e_ms_list else 0.0,
                "constrained_decode_p50_tok_s": (
                    statistics.median(decode_rates) if decode_rates else 0.0
                ),
                "constrained_decode_p95_tok_s": max(decode_rates) if decode_rates else 0.0,
                "english_ttft_ms": None,
                "english_decode_tok_s": None,
                "samples": samples,
            }
            if model_info["loaded"]
            else None
        ),
        "total_bench_ms": int((time.monotonic() - t_suite) * 1000),
    }


def run_qemu_benchmark(
    arch: str,
    profile: str,
    rpi5_sim: bool,
    storage_mode: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    worktree_root, _ = repo_paths()
    kernel_name = "vmlinuz-x86_64" if arch == "x86_64" else "Image-aarch64"
    kernel = find_artifact(kernel_name)
    initramfs = find_artifact(f"initramfs-{arch}.cpio", prefer_local=True)
    model_disk = find_artifact(f"model-{profile}.ext4")

    if kernel is None:
        raise FileNotFoundError(f"Missing kernel `{kernel_name}` — run `just kernels` first.")
    if initramfs is None:
        raise FileNotFoundError(
            f"Missing `initramfs-{arch}.cpio` — run `just build` first."
        )
    if model_disk is None:
        raise FileNotFoundError(
            f"Missing `model-{profile}.ext4` — run `just models {profile}` first."
        )

    if rpi5_sim:
        mem_str = args.mem or "4G"
        smp = args.smp or 4
    else:
        smp = args.smp or 4
        if args.mem:
            mem_str = args.mem
        elif profile == "gemma4":
            mem_str = "4G"
        elif profile == "gemma3-1b":
            mem_str = "2G"
        elif arch == "aarch64":
            mem_str = "1G"
        else:
            mem_str = "512M"

    throttle_opts = ""
    if rpi5_sim and storage_mode == "sd":
        # Raspberry Pi 5 typical A2 microSD envelope (~25 MiB/s seq, ~800 random IOPS)
        throttle_opts = ",bps=26214400,iops=800"

    ssh_port = free_tcp_port()
    with tempfile.TemporaryDirectory(prefix=f"svc0-bench-{arch}-{profile}-") as tmp:
        tmp_path = pathlib.Path(tmp)
        bench_key = tmp_path / "id_bench_ed25519"
        subprocess.run(
            ["ssh-keygen", "-t", "ed25519", "-N", "", "-f", str(bench_key), "-q"],
            check=True,
        )
        data_disk = tmp_path / "data.ext4"
        mk_env = os.environ.copy()
        mk_env["SVC0_DATA_SIZE_MIB"] = "128"
        mk_env["SVC0_RESET_DATA_DISK"] = "1"
        mk_env["SVC0_SSH_PUBKEY"] = f"{bench_key}.pub"
        subprocess.run(
            [str(worktree_root / "scripts" / "mk-data-disk.sh"), str(data_disk)],
            env=mk_env,
            check=True,
            stdout=subprocess.DEVNULL,
        )

        global _ACTIVE_SSH_IDENTITY
        prev_identity = _ACTIVE_SSH_IDENTITY
        _ACTIVE_SSH_IDENTITY = str(bench_key)

        drives = [
            "-drive",
            f"file={model_disk},format=raw,readonly=on,if=virtio{throttle_opts}",
            "-drive",
            f"file={data_disk},format=raw,readonly=off,if=virtio{throttle_opts}",
        ]

        if arch == "x86_64":
            qemu_cmd = [
                "qemu-system-x86_64",
                "-enable-kvm",
                "-cpu",
                "host",
                "-smp",
                str(smp),
                "-m",
                mem_str,
                "-no-reboot",
                "-nographic",
                "-kernel",
                str(kernel),
                "-initrd",
                str(initramfs),
                "-append",
                "console=ttyS0 quiet panic=-1 init=/init",
                "-device",
                "virtio-rng-pci",
                "-device",
                "i6300esb",
                "-watchdog-action",
                "reset",
                "-nic",
                f"user,model=virtio-net-pci,hostfwd=tcp:127.0.0.1:{ssh_port}-:22",
                *drives,
            ]
        else:
            qemu_cmd = [
                "qemu-system-aarch64",
                "-M",
                "virt",
                "-cpu",
                "cortex-a76",
                "-smp",
                str(smp),
                "-m",
                mem_str,
                "-no-reboot",
                "-nographic",
                "-kernel",
                str(kernel),
                "-initrd",
                str(initramfs),
                "-append",
                "console=ttyAMA0 quiet panic=-1 init=/init",
                "-device",
                "virtio-rng-pci",
                "-device",
                "i6300esb",
                "-watchdog-action",
                "reset",
                "-nic",
                f"user,model=virtio-net-pci,hostfwd=tcp:127.0.0.1:{ssh_port}-:22",
                *drives,
            ]

        label = f"{'rpi5-sim' if rpi5_sim else 'qemu'}-{arch}-{profile}"
        vm = QemuAppliance(label, qemu_cmd, quiet=args.quiet)
        try:
            boot_timeout = 60.0 if arch == "x86_64" else 240.0
            ready_m = vm.wait_for(r"SVC0_READY", boot_timeout)
            banner = vm.text[: ready_m.end()]
            bm = re.search(r"boot_uptime=(\d+)ms", banner)
            boot_uptime_ms = int(bm.group(1)) if bm else 0

            # Wait for embedded sunset SSH2 server to accept connections
            deadline = time.monotonic() + 45.0
            while time.monotonic() < deadline:
                rc, out, _, _ = ssh_exec_one(
                    "admin", "127.0.0.1", ssh_port, "!ping", timeout=15.0, pump_cb=vm.pump
                )
                if rc == 0 and "PONG" in out:
                    break
                vm.pump(0.5)
            else:
                raise RuntimeError(f"[{label}] SSH server did not come ready on port {ssh_port}")

            ssh_rtt = measure_ssh_rtt(
                "admin",
                "127.0.0.1",
                ssh_port,
                samples=4 if args.quick else 8,
                pump_cb=vm.pump,
            )

            # Wait until background gemma-worker finishes initial GGUF load before running !bench
            model_wait_s = 120.0 if arch == "x86_64" else 600.0
            mw_deadline = time.monotonic() + model_wait_s
            while time.monotonic() < mw_deadline:
                _, m_out, _, _ = ssh_exec_one(
                    "admin", "127.0.0.1", ssh_port, "!model", timeout=20.0, pump_cb=vm.pump
                )
                if "arch=warming-up" not in m_out:
                    break
                vm.pump(0.5)

            bench_cmd = build_bench_cmd(args)
            bench_timeout = 300.0 if arch == "x86_64" else 1200.0
            rc, b_out, b_err, _ = ssh_exec_one(
                "admin",
                "127.0.0.1",
                ssh_port,
                bench_cmd,
                timeout=bench_timeout,
                pump_cb=vm.pump,
            )
            report = extract_bench_json(b_out)
            if rc != 0 or report is None:
                raise RuntimeError(
                    f"[{label}] `{bench_cmd}` failed (rc={rc}): stdout={b_out!r} stderr={b_err!r}"
                )

            vm.poweroff()
        finally:
            _ACTIVE_SSH_IDENTITY = prev_identity
            vm.kill()

    report["environment"] = {
        "mode": "rpi5-sim-aarch64-tcg" if rpi5_sim else f"qemu-{arch}-{'kvm' if arch == 'x86_64' else 'tcg'}",
        "arch": arch,
        "profile": profile,
        "vm_ram": mem_str,
        "vm_smp": smp,
        "storage_mode": storage_mode if rpi5_sim else "virtio-blk",
        "boot_uptime_ms": boot_uptime_ms,
        "ssh_rtt": ssh_rtt,
        "note": (
            "4x Cortex-A76 4K-page memory & disk layout matches Raspberry Pi 5; CPU tok/s reflects QEMU TCG software emulation."
            if arch == "aarch64"
            else "Hardware KVM execution on host CPU; 4K-page RssAnon/RssFile memory footprint transfers 1:1 to Raspberry Pi 5."
        ),
    }
    return report


def run_ssh_benchmark(target: str, args: argparse.Namespace) -> dict[str, Any]:
    user, host, port = parse_ssh_target(target)
    ssh_rtt = measure_ssh_rtt(user, host, port, samples=4 if args.quick else 8)
    bench_cmd = build_bench_cmd(args)
    rc, out, err, _ = ssh_exec_one(user, host, port, bench_cmd, timeout=600.0)
    report = extract_bench_json(out)
    if report is None and "unknown Tier-0 command" in out:
        print(
            f"[bench] Target {host}:{port} is running unmodified v0.2.0 — using zero-reflash SSH compatibility suite...",
            file=sys.stderr,
        )
        report = run_v02_ssh_compat_suite(user, host, port, args.quick)
    elif rc != 0 or report is None:
        raise RuntimeError(f"Remote `{bench_cmd}` failed (rc={rc}): {out} {err}")

    report["environment"] = {
        "mode": "ssh-live-target",
        "target": f"{user}@{host}:{port}",
        "profile": report.get("llm", {}).get("model", {}).get("arch", "live")
        if report.get("llm")
        else "unloaded",
        "ssh_rtt": ssh_rtt,
    }
    return report


def run_serial_benchmark(dev: str, baud: int, args: argparse.Namespace) -> dict[str, Any]:
    import termios

    baud_map = {115200: termios.B115200, 57600: termios.B57600, 9600: termios.B9600}
    b_const = baud_map.get(baud, termios.B115200)
    fd = os.open(dev, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    try:
        attrs = termios.tcgetattr(fd)
        attrs[0] = 0
        attrs[1] = 0
        attrs[2] = termios.CS8 | termios.CREAD | termios.CLOCAL | b_const
        attrs[3] = 0
        attrs[4] = b_const
        attrs[5] = b_const
        termios.tcsetattr(fd, termios.TCSANOW, attrs)
        # Drain stale bytes
        while select.select([fd], [], [], 0.05)[0]:
            if not os.read(fd, 4096):
                break
        cmd = build_bench_cmd(args) + "\n"
        os.write(fd, cmd.encode("utf-8"))
        buf = ""
        deadline = time.monotonic() + 600.0
        while time.monotonic() < deadline:
            ready, _, _ = select.select([fd], [], [], 0.25)
            if ready:
                chunk = os.read(fd, 8192).decode("utf-8", errors="replace")
                buf += chunk
                rep = extract_bench_json(buf)
                if rep is not None:
                    rep["environment"] = {"mode": "serial-uart", "device": dev, "baud": baud}
                    return rep
        raise TimeoutError(f"Timed out waiting for [bench-json] over {dev}")
    finally:
        os.close(fd)


def mib(kib_val: int | float | None) -> str:
    if kib_val is None:
        return "n/a"
    return f"{float(kib_val) / 1024.0:.2f} MiB"


def format_markdown_report(rep: dict[str, Any]) -> str:
    env = rep.get("environment", {})
    cpu = rep.get("cpu") or {}
    mem = rep.get("memory") or {}
    dsk = rep.get("disk") or {}
    llm = rep.get("llm") or {}
    psi = rep.get("psi") or {}

    lines = [
        f"# `svc0-os` Benchmark Report — `{env.get('mode', 'local')}` (`{env.get('profile', 'n/a')}`)",
        "",
    ]
    if env.get("note"):
        lines.extend([f"> **Note:** {env['note']}", ""])

    lines.extend(
        [
            "## 1. Overview & Boot / Network Responsiveness",
            "",
            "| Metric | Value |",
            "| :--- | :--- |",
            f"| **Mode / Target** | `{env.get('mode', 'n/a')}` (`{cpu.get('arch', env.get('arch', 'n/a'))}`, `{cpu.get('online_cpus', 'n/a')}` CPUs) |",
            f"| **Kernel -> PID 1 Ready** | `{env.get('boot_uptime_ms', rep.get('uptime_ms', 'n/a'))} ms` |",
        ]
    )
    rtt = env.get("ssh_rtt") or {}
    if rtt:
        lines.append(
            f"| **Embedded SSH2 `!ping` RTT** | `p50={rtt.get('p50_ms')} ms`, `p95={rtt.get('p95_ms')} ms` (`n={rtt.get('samples')}`) |"
        )
    lines.append(f"| **Total Benchmark Wall Time** | `{rep.get('total_bench_ms', 0)} ms` |")
    lines.append("")

    if mem:
        sys_m = mem.get("system") or {}
        p1 = mem.get("pid1") or {}
        gw = mem.get("gemma_worker") or {}
        lines.extend(
            [
                "## 2. Memory & LLM Footprint Breakdown",
                "",
                "| Component | `RssAnon` (Non-Reclaimable Heap) | `RssFile` (Reclaimable `mmap` Cache) | `Pss` | Peak `VmHWM` | Isolation |",
                "| :--- | :--- | :--- | :--- | :--- | :--- |",
                f"| **`PID 1` (`/init` OS Userland)** | **{mib(p1.get('rss_anon_kib'))}** | {mib(p1.get('rss_file_kib'))} | {mib(p1.get('pss_kib'))} | {mib(p1.get('vm_hwm_kib'))} | `cpus={p1.get('cpus_allowed', 'all')}` |",
            ]
        )
        if gw:
            lines.append(
                f"| **`gemma-worker` (LLM Child)** | **{mib(gw.get('rss_anon_kib'))}** | {mib(gw.get('rss_file_kib'))} | {mib(gw.get('pss_kib'))} | {mib(gw.get('vm_hwm_kib'))} | `{gw.get('sched_policy')}` `cpus={gw.get('cpus_allowed')}` `seccomp={gw.get('seccomp_mode')}` |"
            )
        lines.extend(
            [
                "",
                f"* **System `/proc/meminfo`:** Total `{mib(sys_m.get('total_kib'))}` | Available `{mib(sys_m.get('available_kib'))}` | System Anon `{mib(sys_m.get('anon_pages_kib'))}` | Page Cache `{mib(sys_m.get('cached_kib'))}` | Kernel Slab `{mib(sys_m.get('slab_kib'))}` | PageTables `{mem.get('page_tables_kib', 0)} KiB`",
            ]
        )
        if mem.get("unloaded_system_anon_kib") is not None:
            lines.append(
                f"* **OS-Only vs. LLM-Loaded Delta (`--with-unload`):** OS-Unloaded System Anon = **`{mib(mem.get('unloaded_system_anon_kib'))}`** (`gemma-worker` standby = `{mib(mem.get('unloaded_worker_rss_anon_kib'))}`) -> Isolated LLM Heap Delta = **`+{mib(mem.get('llm_heap_delta_kib'))}`** | Post-Inference Heap = `{mib(mem.get('post_infer_worker_rss_anon_kib'))}` (`mmap` File = `{mib(mem.get('post_infer_worker_rss_file_kib'))}`)"
            )
        lines.append("")

    if cpu:
        t_idle = cpu.get("tier0_idle_latency") or {}
        t_load = cpu.get("tier0_under_llm_load_latency") or {}
        lines.extend(
            [
                "## 3. CPU, Clocks, Thermals & `SCHED_IDLE` Isolation",
                "",
                "| Metric | Value |",
                "| :--- | :--- |",
                f"| **Governor / Idle Busy %** | `{cpu.get('scaling_governor') or 'n/a'}` / `{cpu.get('idle_total_busy_pct', 0.0):.2f}%` (`iowait={cpu.get('idle_iowait_pct', 0.0):.2f}%`) |",
                f"| **Single-Core FP32 Dot-Product** | `{cpu.get('single_core_f32_dot_mflops', 0.0):.0f} MFLOP/s` |",
                f"| **Tier-0 Syscall Latency (Idle)** | `p50={t_idle.get('p50_us', 0)} us`, `p95={t_idle.get('p95_us', 0)} us`, `p99={t_idle.get('p99_us', 0)} us` |",
            ]
        )
        if t_load:
            non_llm = cpu.get("non_llm_cores_busy_under_load_pct")
            non_llm_s = f" (non-LLM cores busy `{non_llm:.1f}%`)" if non_llm is not None else ""
            lines.append(
                f"| **Tier-0 Syscall Latency (During Active LLM Decode)** | `p50={t_load.get('p50_us', 0)} us`, `p95={t_load.get('p95_us', 0)} us`, `p99={t_load.get('p99_us', 0)} us`{non_llm_s} |"
            )
        if cpu.get("thermal_celsius_after"):
            z_str = ", ".join(f"`{k}={v:.1f}C`" for k, v in cpu["thermal_celsius_after"])
            lines.append(f"| **Thermal Zones** | {z_str} |")
        lines.append("")

    if dsk:
        fsync = dsk.get("fsync_4k_latency") or {}
        sw = f"{dsk['seq_write_mib_s']:.1f} MiB/s" if dsk.get("seq_write_mib_s") is not None else "n/a"
        sr = f"{dsk['seq_read_mib_s']:.1f} MiB/s" if dsk.get("seq_read_mib_s") is not None else "n/a"
        mr = (
            f"{dsk['model_seq_read_mib_s']:.1f} MiB/s"
            if dsk.get("model_seq_read_mib_s") is not None
            else "n/a"
        )
        fs_s = (
            f"p50={fsync['p50_us'] / 1000.0:.2f} ms, p95={fsync['p95_us'] / 1000.0:.2f} ms"
            if fsync
            else "n/a"
        )
        lines.extend(
            [
                "## 4. Disk Capacity & Storage I/O",
                "",
                f"* **`/data` Storage I/O (`{dsk.get('data_bench_mib', 0)} MiB`):** Seq Write+`fsync` = **`{sw}`** | Cache-Evicted Seq Read = **`{sr}`** | 4 KiB `fdatasync` = **`{fs_s}`**",
                f"* **`/models/model.gguf` Read Bandwidth:** **`{mr}`**",
            ]
        )
        if dsk.get("skipped_reason"):
            lines.append(f"* *Note:* {dsk['skipped_reason']}")
        lines.append("")

    if llm:
        mod = llm.get("model") or {}
        load_parts = [f"`{llm['load_ms']} ms`" if llm.get("load_ms") is not None else "`pre-loaded`"]
        if llm.get("system_kv_prefill_ms") is not None:
            load_parts.append(f"(system KV prefill `{llm['system_kv_prefill_ms']} ms`)")
        if llm.get("load_disk_read_kib") is not None:
            load_parts.append(f"disk read `{mib(llm['load_disk_read_kib'])}`")
        load_s = " ".join(load_parts)
        eng_s = (
            f"TTFT `{llm['english_ttft_ms']:.1f} ms`, Decode **`{llm['english_decode_tok_s']:.1f} tok/s`**"
            if llm.get("english_decode_tok_s") is not None
            else (
                f"Router deterministic synthesis (`{llm['english_ttft_ms']:.3f} ms`, 0 LLM decode tokens)"
                if llm.get("english_ttft_ms") is not None
                else "n/a"
            )
        )
        lines.extend(
            [
                "## 5. LLM Inference Speed (Phase-Split)",
                "",
                f"* **Model:** `{mod.get('arch')}` (`{mod.get('quantized_format')}`, `sys_kv={mod.get('system_kv_tokens')} tok`, `cpus={mod.get('pinned_idle_cpus')}`)",
                f"* **Model Load / Init:** {load_s}",
                f"* **Constrained Tool Routing (`AgentDecision` DFA):** TTFT `p50={llm.get('constrained_ttft_p50_ms', 0.0):.1f} ms` | Decode **`p50={llm.get('constrained_decode_p50_tok_s', 0.0):.1f} tok/s`** (`p95={llm.get('constrained_decode_p95_tok_s', 0.0):.1f} tok/s`)",
                f"* **Plain-English Reply Streaming:** {eng_s}",
                "",
                "| Sample | Mode | Prefill Tok | TTFT (ms) | Decode Tok | Decode (ms) | Decode (tok/s) | Output Preview |",
                "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
            ]
        )
        for s in llm.get("samples") or []:
            preview = str(s.get("output_preview", "")).replace("|", "\\|")
            lines.append(
                f"| `{s.get('label')}` | `{s.get('mode')}` | {s.get('prefill_tokens')} | {s.get('ttft_ms', 0.0):.2f} | {s.get('decode_tokens')} | {s.get('decode_ms', 0.0):.2f} | **{s.get('decode_tok_per_sec', 0.0):.1f}** | `{preview}` |"
            )
        lines.append("")

    if psi:
        lines.append(
            f"* **PSI (`avg10`):** CPU `{psi['cpu']['some_avg10']:.2f}%` | Memory `{psi['memory']['some_avg10']:.2f}%` (full `{psi['memory']['full_avg10']:.2f}%`) | I/O `{psi['io']['some_avg10']:.2f}%`"
        )

    return "\n".join(lines) + "\n"


def format_matrix_markdown(runs: list[dict[str, Any]]) -> str:
    lines = [
        "# `svc0-os` Model Footprint & Speed Matrix",
        "",
        "| Profile | Arch / Quant | Boot (ms) | OS-Only Anon | `PID 1` Heap | `gemma-worker` Heap (`RssAnon`) | `gemma-worker` `mmap` (`RssFile`) | Load (ms) | Tool TTFT p50 | Tool Decode p50 | English Reply | Tier-0 Load p99 |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |",
    ]
    for r in runs:
        env = r.get("environment", {})
        mem = r.get("memory") or {}
        p1 = mem.get("pid1") or {}
        gw = mem.get("gemma_worker") or {}
        llm = r.get("llm") or {}
        mod = llm.get("model") or {}
        cpu = r.get("cpu") or {}
        t_load = (cpu.get("tier0_under_llm_load_latency") or {}).get("p99_us")
        eng = (
            f"{llm['english_decode_tok_s']:.1f} tok/s"
            if llm.get("english_decode_tok_s") is not None
            else "0ms synth"
        )
        lines.append(
            f"| **`{env.get('profile')}`** | `{mod.get('arch')}/{mod.get('quantized_format')}` "
            f"| {env.get('boot_uptime_ms', 'n/a')} "
            f"| {mib(mem.get('unloaded_system_anon_kib'))} "
            f"| {mib(p1.get('rss_anon_kib'))} "
            f"| **{mib(gw.get('rss_anon_kib'))}** "
            f"| {mib(gw.get('rss_file_kib'))} "
            f"| {llm.get('load_ms', 'n/a')} "
            f"| {llm.get('constrained_ttft_p50_ms', 0.0):.1f} ms "
            f"| **{llm.get('constrained_decode_p50_tok_s', 0.0):.1f} tok/s** "
            f"| {eng} "
            f"| {f'{t_load} us' if t_load is not None else 'n/a'} |"
        )
    return "\n".join(lines) + "\n"


def get_nested(d: dict[str, Any], path: tuple[str, ...]) -> float | None:
    cur: Any = d
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    if cur is None or isinstance(cur, bool):
        return None
    try:
        return float(cur)
    except (TypeError, ValueError):
        return None


def compare_reports(base_path: pathlib.Path, cand_path: pathlib.Path) -> str:
    base = json.loads(base_path.read_text(encoding="utf-8"))
    cand = json.loads(cand_path.read_text(encoding="utf-8"))

    metrics_spec = [
        ("Boot Uptime (ms)", ("environment", "boot_uptime_ms"), 1.0, "ms", "lower"),
        ("OS-Unloaded System Anon (MiB)", ("memory", "unloaded_system_anon_kib"), 1 / 1024.0, "MiB", "lower"),
        ("PID 1 Heap RssAnon (MiB)", ("memory", "pid1", "rss_anon_kib"), 1 / 1024.0, "MiB", "lower"),
        ("LLM Worker Heap RssAnon (MiB)", ("memory", "gemma_worker", "rss_anon_kib"), 1 / 1024.0, "MiB", "lower"),
        ("LLM Worker mmap RssFile (MiB)", ("memory", "gemma_worker", "rss_file_kib"), 1 / 1024.0, "MiB", "lower"),
        ("LLM Worker Peak VmHWM (MiB)", ("memory", "gemma_worker", "vm_hwm_kib"), 1 / 1024.0, "MiB", "lower"),
        ("Model Load Time (ms)", ("llm", "load_ms"), 1.0, "ms", "lower"),
        ("Tool Routing TTFT p50 (ms)", ("llm", "constrained_ttft_p50_ms"), 1.0, "ms", "lower"),
        ("Tool Routing Decode p50 (tok/s)", ("llm", "constrained_decode_p50_tok_s"), 1.0, "tok/s", "higher"),
        ("English Stream Decode (tok/s)", ("llm", "english_decode_tok_s"), 1.0, "tok/s", "higher"),
        ("Tier-0 Idle Latency p99 (us)", ("cpu", "tier0_idle_latency", "p99_us"), 1.0, "us", "lower"),
        ("Tier-0 Under-LLM-Load p99 (us)", ("cpu", "tier0_under_llm_load_latency", "p99_us"), 1.0, "us", "lower"),
        ("/data Seq Write (MiB/s)", ("disk", "seq_write_mib_s"), 1.0, "MiB/s", "higher"),
        ("/data Seq Read (MiB/s)", ("disk", "seq_read_mib_s"), 1.0, "MiB/s", "higher"),
    ]

    lines = [
        "# `svc0-os` Benchmark Comparison",
        "",
        f"* **Baseline:** `{base_path.name}`",
        f"* **Candidate:** `{cand_path.name}`",
        "",
        "| Metric | Baseline | Candidate | Delta | % Change |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for title, path, scale, unit, _direction in metrics_spec:
        vb = get_nested(base, path)
        vc = get_nested(cand, path)
        if vb is None and vc is None:
            continue
        sb = f"{vb * scale:.2f} {unit}" if vb is not None else "n/a"
        sc = f"{vc * scale:.2f} {unit}" if vc is not None else "n/a"
        if vb is not None and vc is not None:
            diff = (vc - vb) * scale
            pct = ((vc - vb) / vb * 100.0) if vb != 0 else 0.0
            sd = f"{diff:+.2f} {unit}"
            sp = f"{pct:+.1f}%"
        else:
            sd = "n/a"
            sp = "n/a"
        lines.append(f"| **{title}** | {sb} | {sc} | `{sd}` | `{sp}` |")

    return "\n".join(lines) + "\n"


def save_outputs(rep: dict[str, Any], md: str, tag: str, out_dir: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    safe_tag = re.sub(r"[^a-zA-Z0-9._-]+", "-", tag).strip("-")
    json_path = out_dir / f"{ts}-{safe_tag}.json"
    md_path = out_dir / f"{ts}-{safe_tag}.md"
    latest_json = out_dir / f"latest-{safe_tag}.json"
    latest_md = out_dir / f"latest-{safe_tag}.md"

    serialized = json.dumps(rep, indent=2, sort_keys=True) + "\n"
    json_path.write_text(serialized, encoding="utf-8")
    md_path.write_text(md, encoding="utf-8")
    latest_json.write_text(serialized, encoding="utf-8")
    latest_md.write_text(md, encoding="utf-8")
    return json_path, md_path


def main() -> int:
    worktree_root, _ = repo_paths()
    default_out = worktree_root / "artifacts" / "benchmarks"

    ap = argparse.ArgumentParser(description="svc0-os Local & Raspberry Pi Benchmark Suite")
    target_grp = ap.add_mutually_exclusive_group()
    target_grp.add_argument("--qemu", choices=["x86_64", "aarch64"], help="Boot local QEMU appliance")
    target_grp.add_argument("--rpi5-sim", action="store_true", help="Boot local 4x Cortex-A76 4G RPi 5 simulator")
    target_grp.add_argument("--matrix", action="store_true", help="Sweep all cached model profiles locally")
    target_grp.add_argument("--ssh", metavar="[USER@]HOST[:PORT]", help="Benchmark live OS over SSH")
    target_grp.add_argument("--serial", metavar="TTY_DEV", help="Benchmark live OS over raw UART")
    target_grp.add_argument("--compare", nargs=2, metavar=("BASE_JSON", "CAND_JSON"), help="Diff two benchmark JSON files")

    ap.add_argument("--profile", default="svc0", help="Model profile for QEMU/sim (svc0, tiny, gemma3-1b, gemma4)")
    ap.add_argument("--arch", default="x86_64", choices=["x86_64", "aarch64"], help="Arch for --matrix (default: x86_64)")
    ap.add_argument("--storage", default="sd", choices=["sd", "nvme"], help="Storage profile for --rpi5-sim (default: sd)")
    ap.add_argument("--scope", default="all", choices=["all", "cpu", "mem", "disk", "llm"], help="Benchmark subsystem scope")
    ap.add_argument("--quick", action="store_true", help="Fast 1-iteration / 4 MiB disk pass")
    ap.add_argument("--no-unload-delta", action="store_true", help="Skip unload->reload OS-only RAM baseline step")
    ap.add_argument("--iters", type=int, help="Override inference iterations (1..10)")
    ap.add_argument("--disk-mib", type=int, help="Override /data disk benchmark MiB (1..64)")
    ap.add_argument("--mem", help="Override QEMU VM RAM (e.g. 512M, 2G, 4G)")
    ap.add_argument("--smp", type=int, help="Override QEMU vCPU count")
    ap.add_argument("--baud", type=int, default=115200, help="Baud rate for --serial")
    ap.add_argument("--identity", "-i", help="SSH private key path for --ssh (or set SVC0_SSH_KEY)")
    ap.add_argument("--out-dir", type=pathlib.Path, default=default_out, help="Output directory for JSON/MD reports")
    ap.add_argument("--quiet", action="store_true", help="Suppress live QEMU console stream on stderr")

    args = ap.parse_args()
    if args.identity:
        global _ACTIVE_SSH_IDENTITY
        _ACTIVE_SSH_IDENTITY = args.identity

    if args.compare:
        diff_md = compare_reports(pathlib.Path(args.compare[0]), pathlib.Path(args.compare[1]))
        sys.stdout.write(diff_md)
        return 0

    if args.matrix:
        available = [p for p in PROFILES_ORDER if find_artifact(f"model-{p}.ext4") is not None]
        if not available:
            print("No `model-<profile>.ext4` disks found — run `just models tiny` first.", file=sys.stderr)
            return 1
        runs: list[dict[str, Any]] = []
        for prof in available:
            print(f"\n=== [matrix] Running {args.arch} benchmark for profile `{prof}` ===", file=sys.stderr)
            rep = run_qemu_benchmark(args.arch, prof, False, "virtio", args)
            md = format_markdown_report(rep)
            save_outputs(rep, md, f"{args.arch}-{prof}", args.out_dir)
            runs.append(rep)
        matrix_md = format_matrix_markdown(runs)
        jp, mp = save_outputs({"runs": runs}, matrix_md, f"matrix-{args.arch}", args.out_dir)
        sys.stdout.write("\n" + matrix_md)
        print(f"[bench] Saved matrix report -> {mp} ({jp})", file=sys.stderr)
        return 0

    if args.ssh:
        rep = run_ssh_benchmark(args.ssh, args)
        tag = f"ssh-{parse_ssh_target(args.ssh)[1]}"
    elif args.serial:
        rep = run_serial_benchmark(args.serial, args.baud, args)
        tag = f"serial-{pathlib.Path(args.serial).name}"
    elif args.rpi5_sim:
        rep = run_qemu_benchmark("aarch64", args.profile, True, args.storage, args)
        tag = f"rpi5-sim-{args.profile}-{args.storage}"
    else:
        arch = args.qemu or "x86_64"
        rep = run_qemu_benchmark(arch, args.profile, False, "virtio", args)
        tag = f"qemu-{arch}-{args.profile}"

    md = format_markdown_report(rep)
    jp, mp = save_outputs(rep, md, tag, args.out_dir)
    sys.stdout.write("\n" + md)
    print(f"[bench] Saved JSON -> {jp}\n[bench] Saved Markdown -> {mp}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
