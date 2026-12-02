#!/usr/bin/env python3
"""Adversarial v0.2.0 End-to-End QEMU + Raspberry Pi 5 verification gate (owned by @verifier).

Empirically verifies inside real `qemu-system-x86_64 -enable-kvm` VMs:
  1. Pure-Rust static musl ELF fixture compilation (`hello-httpd`, `broken-daemon` — zero C!)
     packaged into RSA-2048 signed 3-stream Alpine `.apk` archives (`hello-lib`, `hello-httpd`,
     `broken-daemon`, plus post-sign 1-byte-corrupted `tampered-pkg`) served over HTTP to guest
     `10.0.2.2:<repo_port>`, with `.rsa.pub` + `repositories` seeded into `data.ext4` (`svc0-data`).
  2. Boot #1:
     - `/data` + `/mnt/sysroot` (`OverlayFS`), `seccomp=LOCKED`, DHCPv4 `[net] ... (dhcp)`
     - `!prove-noshell` -> `EPERM` (`gemma-worker` BPF `seccomp` `Seccomp: 2`)
     - Persistent Ed25519 SSH host key recorded via OpenSSH `known_hosts` + `ssh-keyscan`
     - Over OpenSSH (`admin@127.0.0.1`):
       * `!pkg search hello` lists `hello-httpd` and `hello-lib`
       * `!pkg install tampered-pkg` fails (`[rejected]`/`[err]`) and stays absent from `!pkg list`
       * `!pkg install hello-httpd` pulls transitive `hello-lib` + `hello-httpd`
       * `!run hello-httpd --version` (`ReadOnly` diagnostic) prints `hello-httpd 1.0.0`
       * `!write /etc/apk/keys/evil.rsa.pub pwn` and `!cat /etc/shadow` are rejected
       * `!write /var/www/greeting.txt hello-rpi5` + `!cat /var/www/greeting.txt` round-trip
       * `!svc add web hello-httpd --port 8080 -- 8080` supervises `web` in `/sys/fs/cgroup/svc0.slice/web`,
         passes TCP `:8080` probe, and host HTTP GET `127.0.0.1:<http_port>` returns `SVC0_HTTP_OK`
       * `!logs web 10` returns `"hello-httpd ready"`
       * Live Service Rollback: `!pkg install broken-daemon`, then
         `!svc add web broken-daemon --port 8080 -- 8080` -> `probe_service` fails ->
         `[rollback] upsert_service` auto-restores & restarts `hello-httpd` on `:8080` ->
         host HTTP GET `127.0.0.1:<http_port>` STILL returns `SVC0_HTTP_OK`
       * Conversational Tier-1 ReAct + Session Memory over persistent SSH session:
         plain-English prompts emit BOTH `[gemma] {...}` AND `[reply] ...`, and `!history`
         records `user` + `assistant` turns
     - Clean `!poweroff` (`rc == 0`)
  3. Boot #2 (Reboot Persistence on the SAME `data.ext4`):
     - Strict OpenSSH host-key verification (`StrictHostKeyChecking=yes` against Boot #1's
       `known_hosts`) proves persistent `/etc/ssh/ssh_host_ed25519_key`
     - Without running `!svc`, immediate host HTTP GET `127.0.0.1:<http_port2>` returns
       `SVC0_HTTP_OK` (`autostart_enabled_services()` brought `web` back up on boot!)
     - `!pkg list` still shows `hello-httpd` and `hello-lib`
     - `!cat /var/www/greeting.txt` still contains `hello-rpi5`
     - Clean `!poweroff` (`rc == 0`)
  4. Rootless Raspberry Pi 5 3-Partition MBR Image Check:
     - `SVC0_RPI5_DATA_MIB=64 ./scripts/mk-rpi5-image.sh tiny --synthetic-boot-check`
     - Verifies 3-partition DOS/MBR table (`0x0c` bootable FAT32 + 2x `0x83` ext4) and FAT32
       contents (`config.txt`, `cmdline.txt`, `Image-rpi5`, `initramfs-aarch64.cpio`,
       `bcm2712-rpi-5-b.dtb`) via `sfdisk -J` and `mdir -i`, then cleans up temporary image files.
"""
import codecs
import functools
import http.server
import json
import os
import pathlib
import re
import select
import shutil
import socket
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

FATAL = (
    "Kernel panic",
    "panicked at",
    "Attempted to kill init",
    "RUST_BACKTRACE",
    "Oops:",
    "watchdog: BUG",
    "segfault",
)

HOST_KEY_ALIAS = "svc0-v02-e2e-appliance"
BLE_TEMPLATES = ("ble-thermostat-guard", "ble-health-beacon", "ble-secure-gatt")
_DEFAULT_IDENTITY_SENTINEL = object()
_DEFAULT_SSH_KEY: pathlib.Path | None = None


def fail(msg: str) -> "NoReturn":  # type: ignore[name-defined]
    print(f"FAIL (v0.2.0-e2e): {msg}", file=sys.stderr)
    sys.exit(1)


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class QuietHttpHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, fmt: str, *args: object) -> None:
        pass


class ThreadedHttpServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def start_repo_http_server(repo_dir: pathlib.Path) -> tuple[ThreadedHttpServer, int]:
    handler = functools.partial(QuietHttpHandler, directory=str(repo_dir))
    httpd = ThreadedHttpServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, name="apk-repo-httpd", daemon=True)
    t.start()
    return httpd, port


class Vm:
    def __init__(self, label: str, cmd: list[str]) -> None:
        self.label = label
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

    def abort(self, msg: str) -> "NoReturn":  # type: ignore[name-defined]
        sys.stdout.write(f"\n----- [{self.label}] console tail -----\n" + self.text[-4000:] + "\n")
        try:
            self.proc.kill()
        except Exception:
            pass
        fail(f"[{self.label}] {msg}")

    def pump(self, timeout: float) -> bool:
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

    def wait_for(self, pattern: str, timeout: float, start: int = 0, what: str | None = None) -> re.Match[str]:
        rx = re.compile(pattern)
        deadline = time.monotonic() + timeout
        while True:
            m = rx.search(self.text, start)
            if m:
                return m
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.abort(f"timed out after {timeout}s waiting for {what or pattern!r}")
            if not self.pump(min(remaining, 0.2)) and self.proc.poll() is not None:
                self.abort(f"QEMU exited early (rc={self.proc.returncode}) waiting for {what or pattern!r}")

    def send(self, line: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(line.encode("utf-8") + b"\n")
        self.proc.stdin.flush()

    def expect(self, line: str, pattern: str, timeout: float = 20.0, what: str | None = None) -> tuple[str, re.Match[str]]:
        mark = len(self.text)
        self.send(line)
        m = self.wait_for(pattern, timeout, mark, what or f"{line!r} -> {pattern!r}")
        return self.text[mark : m.end()], m

    def idle(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if not self.pump(0.2) and self.proc.poll() is not None:
                self.abort(f"QEMU exited unexpectedly (rc={self.proc.returncode}) during idle")

    def clean_poweroff(self) -> None:
        self.send("!poweroff")
        try:
            rc = self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.abort("QEMU did not exit within 30s after !poweroff")
        while self.pump(0.1):
            if self.proc.poll() is not None and not select.select([self.fd], [], [], 0)[0]:
                break
        for needle in FATAL:
            if needle in self.text:
                self.abort(f"fatal marker {needle!r} observed in console output")
        if rc != 0:
            self.abort(f"QEMU exited with status {rc} (expected 0)")


def ssh_exec(
    ssh_port: int,
    known_hosts: pathlib.Path,
    remote_cmd: str,
    strict_host_key: str = "yes",
    timeout: float = 45.0,
    vm: Vm | None = None,
    user: str = "admin",
    identity_file: object = _DEFAULT_IDENTITY_SENTINEL,
) -> tuple[int, str, str]:
    resolved_key = _DEFAULT_SSH_KEY if identity_file is _DEFAULT_IDENTITY_SENTINEL else identity_file
    argv = [
        "ssh",
        "-o",
        f"StrictHostKeyChecking={strict_host_key}",
        "-o",
        f"UserKnownHostsFile={known_hosts}",
        "-o",
        f"HostKeyAlias={HOST_KEY_ALIAS}",
        "-o",
        "BatchMode=yes",
        "-o",
        "LogLevel=ERROR",
        "-o",
        "ConnectTimeout=10",
        "-p",
        str(ssh_port),
    ]
    if isinstance(resolved_key, pathlib.Path):
        argv.extend(["-o", "IdentitiesOnly=yes", "-i", str(resolved_key)])
    else:
        argv.extend(["-o", "PubkeyAuthentication=no"])
    argv.extend([f"{user}@127.0.0.1", remote_cmd])
    pr = subprocess.Popen(
        argv,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    deadline = time.monotonic() + timeout
    while pr.poll() is None:
        if vm is not None:
            vm.pump(0.05)
        else:
            time.sleep(0.05)
        if time.monotonic() > deadline:
            pr.kill()
            fail(f"ssh command timed out after {timeout}s: {remote_cmd!r}")
    so = pr.stdout.read() if pr.stdout else ""
    se = pr.stderr.read() if pr.stderr else ""
    if vm is not None:
        vm.pump(0.05)
    return pr.returncode, so, se


def wait_for_ssh_ready(vm: Vm, ssh_port: int, known_hosts: pathlib.Path, strict_host_key: str) -> None:
    deadline = time.monotonic() + 40.0
    last_err = ""
    while time.monotonic() < deadline:
        rc, so, se = ssh_exec(
            ssh_port,
            known_hosts,
            "!ping",
            strict_host_key=strict_host_key,
            timeout=15.0,
            vm=vm,
        )
        if rc == 0 and "PONG pid=1" in so:
            return
        last_err = f"rc={rc} stdout={so.strip()!r} stderr={se.strip()!r}"
        # If strict host key checking rejected a mismatched host key, fail immediately!
        if strict_host_key == "yes" and ("IDENTIFICATION HAS CHANGED" in se or "Host key verification failed" in se):
            vm.abort(f"SSH strict host key check failed (host key was not persisted!): {se.strip()}")
        vm.idle(1.0)
    vm.abort(f"SSH server did not become ready on port {ssh_port}: {last_err}")


def fetch_host_http(http_port: int, vm: Vm, timeout_total: float = 15.0) -> str:
    deadline = time.monotonic() + timeout_total
    last_err = ""
    url = f"http://127.0.0.1:{http_port}/"
    while time.monotonic() < deadline:
        vm.pump(0.05)
        try:
            with urllib.request.urlopen(url, timeout=3.0) as resp:
                body = resp.read().decode("utf-8", errors="replace")
                if resp.status == 200 and "SVC0_HTTP_OK" in body:
                    return body
                last_err = f"status={resp.status} body={body!r}"
        except Exception as exc:
            last_err = str(exc)
        vm.idle(0.25)
    vm.abort(f"HTTP GET {url} failed to return SVC0_HTTP_OK within {timeout_total}s: {last_err}")
    return ""


def run_interactive_ssh_session(
    vm: Vm,
    ssh_port: int,
    known_hosts: pathlib.Path,
    lines: list[tuple[str, str, float]],
) -> str:
    """Drive a persistent OpenSSH shell session (`ssh -T`) so `ReplSession` retains multi-turn history."""
    argv = [
        "ssh",
        "-T",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        f"UserKnownHostsFile={known_hosts}",
        "-o",
        f"HostKeyAlias={HOST_KEY_ALIAS}",
        "-o",
        "BatchMode=yes",
        "-o",
        "LogLevel=ERROR",
        "-o",
        "ConnectTimeout=10",
        "-p",
        str(ssh_port),
    ]
    if _DEFAULT_SSH_KEY is not None:
        argv.extend(["-o", "IdentitiesOnly=yes", "-i", str(_DEFAULT_SSH_KEY)])
    argv.append("admin@127.0.0.1")
    pr = subprocess.Popen(
        argv,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    assert pr.stdin is not None and pr.stdout is not None
    fd = pr.stdout.fileno()
    dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
    transcript = ""

    def wait_ssh_out(pattern: str, start: int, wait_s: float, desc: str) -> re.Match[str]:
        nonlocal transcript
        rx = re.compile(pattern, re.DOTALL)
        deadline = time.monotonic() + wait_s
        while True:
            m = rx.search(transcript, start)
            if m:
                return m
            rem = deadline - time.monotonic()
            if rem <= 0:
                try:
                    pr.kill()
                except Exception:
                    pass
                vm.abort(
                    f"interactive SSH timed out after {wait_s}s waiting for {desc} ({pattern!r}); "
                    f"tail={transcript[-1500:]!r}"
                )
            vm.pump(0.05)
            ready, _, _ = select.select([fd], [], [], min(rem, 0.2))
            if ready:
                chunk = os.read(fd, 65536)
                if not chunk and pr.poll() is not None:
                    vm.abort(
                        f"interactive SSH exited early (rc={pr.returncode}) waiting for {desc}; "
                        f"tail={transcript[-1500:]!r}"
                    )
                if chunk:
                    transcript += dec.decode(chunk)

    wait_ssh_out(r"svc0#\s*$", 0, 20.0, "initial SSH prompt")
    for cmd_line, expect_pat, wait_s in lines:
        mark = len(transcript)
        pr.stdin.write((cmd_line + "\n").encode("utf-8"))
        pr.stdin.flush()
        # Wait until both expected pattern AND next prompt appear (unless exiting).
        wait_ssh_out(expect_pat, mark, wait_s, f"output for {cmd_line!r}")
        if cmd_line.strip() not in ("exit", "quit"):
            # If the LLM router picked a Destructive tool on an ambiguous prompt, cancel cleanly.
            if "svc0 [y/N]#" in transcript[mark:]:
                cancel_mark = len(transcript)
                pr.stdin.write(b"n\n")
                pr.stdin.flush()
                wait_ssh_out(r"cancelled[\s\S]*?svc0#\s*$", cancel_mark, 15.0, "cancel destructive prompt")
            else:
                wait_ssh_out(r"svc0#\s*$", mark, wait_s, f"prompt after {cmd_line!r}")

    pr.stdin.write(b"exit\n")
    pr.stdin.flush()
    deadline = time.monotonic() + 15.0
    while pr.poll() is None and time.monotonic() < deadline:
        vm.pump(0.05)
        ready, _, _ = select.select([fd], [], [], 0.1)
        if ready:
            chunk = os.read(fd, 65536)
            if chunk:
                transcript += dec.decode(chunk)
    if pr.returncode != 0:
        vm.abort(f"interactive SSH session exited with rc={pr.returncode}; tail={transcript[-1000:]!r}")
    return transcript


def extract_mk_data_disk_ble_templates() -> dict[str, str]:
    """Parse the `cat > .../etc/svc0/scripts/ble-*.svc0 <<'EOF'` heredocs from mk-data-disk.sh."""
    src = (pathlib.Path(__file__).resolve().parent.parent / "scripts/mk-data-disk.sh").read_text(encoding="utf-8")
    templates = {
        m.group(1): m.group(2)
        for m in re.finditer(
            r"cat > \"\$STAGE/overlay/lower/etc/svc0/scripts/(ble-[a-z0-9-]+)\.svc0\" <<'EOF'\n(.*?)\nEOF\n",
            src,
            re.DOTALL,
        )
    }
    for required in BLE_TEMPLATES:
        if required not in templates:
            fail(f"scripts/mk-data-disk.sh no longer ships built-in BLE template {required!r}: {sorted(templates)}")
    return {k: v + "\n" for k, v in templates.items()}


def build_seeded_data_ext4(
    data_img: pathlib.Path,
    repo_dir: pathlib.Path,
    key_name: str,
    repo_port: int,
    admin_ssh_pubkey: pathlib.Path,
    size_mib: int = 64,
) -> None:
    stage = data_img.parent / "data-seed"
    for rel in (
        "overlay/lower/lib",
        "overlay/lower/usr/bin",
        "overlay/lower/usr/sbin",
        "overlay/lower/usr/lib",
        "overlay/lower/bin",
        "overlay/lower/sbin",
        "overlay/lower/etc/apk/keys",
        "overlay/lower/etc/ssh",
        "overlay/lower/etc/svc0/services",
        "overlay/lower/etc/svc0/scripts",
        "overlay/lower/var/cache/apk",
        "overlay/lower/var/lib/svc0",
        "overlay/lower/var/lib/svc0/ble",
        "overlay/lower/var/www",
        "overlay/upper",
        "overlay/work",
        "apps",
    ):
        (stage / rel).mkdir(parents=True, exist_ok=True)

    # Seed the exact built-in BLE `.svc0` templates shipped by scripts/mk-data-disk.sh (single
    # source of truth) so the live guest can list/check them. triggers.json is deliberately NOT
    # copied: the e2e must stay deterministic without background BLE triggers.
    for name, body in extract_mk_data_disk_ble_templates().items():
        (stage / "overlay/lower/etc/svc0/scripts" / f"{name}.svc0").write_text(body, encoding="utf-8")

    shutil.copyfile(repo_dir / key_name, stage / "overlay/lower/etc/apk/keys" / key_name)
    (stage / "overlay/lower/etc/apk/repositories").write_text(
        f"http://10.0.2.2:{repo_port}\n", encoding="utf-8"
    )
    ssh_dir = stage / "overlay/lower/etc/ssh"
    ssh_dir.chmod(0o700)
    auth_keys_dst = ssh_dir / "authorized_keys"
    shutil.copyfile(admin_ssh_pubkey, auth_keys_dst)
    auth_keys_dst.chmod(0o600)
    subprocess.run(
        [
            "mke2fs",
            "-q",
            "-t",
            "ext4",
            "-L",
            "svc0-data",
            "-b",
            "4096",
            "-m",
            "1",
            "-d",
            str(stage),
            str(data_img),
            f"{size_mib}M",
        ],
        check=True,
    )


def verify_static_pure_rust_elf(elf_path: pathlib.Path) -> None:
    dyn_out = subprocess.check_output(["readelf", "-d", str(elf_path)], text=True, stderr=subprocess.STDOUT)
    if "NEEDED" in dyn_out:
        fail(f"fixture ELF {elf_path} is not static (found NEEDED):\n{dyn_out}")
    prog_out = subprocess.check_output(["readelf", "-l", str(elf_path)], text=True, stderr=subprocess.STDOUT)
    if "Requesting program interpreter" in prog_out:
        fail(f"fixture ELF {elf_path} requests a dynamic interpreter:\n{prog_out}")


def verify_rpi5_image_layout(repo_root: pathlib.Path, artifacts_dir: pathlib.Path, initramfs_dir: pathlib.Path) -> dict[str, object]:
    print("=== [5c/5] Raspberry Pi 5 3-Partition Image Layout Verification ===")
    expected_initramfs = artifacts_dir / "initramfs-aarch64.cpio"
    staged_initramfs = False
    rpi_prof = "svc0" if (artifacts_dir / "model-svc0.ext4").is_file() else "tiny"
    out_raw = artifacts_dir / f"svc0-rpi5-{rpi_prof}.img"
    out_zst = artifacts_dir / f"svc0-rpi5-{rpi_prof}.img.zst"
    tmp_git_dir: pathlib.Path | None = None

    try:
        if not expected_initramfs.exists():
            src_cpio = initramfs_dir / "initramfs-aarch64.cpio"
            if not src_cpio.exists():
                fail(f"missing {src_cpio} required by mk-rpi5-image.sh")
            shutil.copyfile(src_cpio, expected_initramfs)
            staged_initramfs = True

        env = os.environ.copy()
        env["SVC0_RPI5_DATA_MIB"] = "64"
        # Inside rootless podman on an isolated git worktree, the parent repo's .git/worktrees
        # directory is outside the container mount; supply GIT_DIR + GIT_WORK_TREE so
        # mk-rpi5-image.sh's `git rev-parse --show-toplevel` resolves `repo_root` cleanly.
        probe = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "--show-toplevel"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if probe.returncode != 0:
            tmp_git_dir = pathlib.Path(tempfile.mkdtemp(prefix="svc0-wt-git-"))
            subprocess.run(
                ["git", "init", "--bare", "--quiet", str(tmp_git_dir)],
                check=True,
            )
            env["GIT_DIR"] = str(tmp_git_dir)
            env["GIT_WORK_TREE"] = str(repo_root)

        subprocess.run(
            [str(repo_root / "scripts/mk-rpi5-image.sh"), rpi_prof, "--synthetic-boot-check"],
            cwd=str(repo_root),
            env=env,
            check=True,
        )

        if not out_raw.is_file() or not out_zst.is_file() or out_zst.stat().st_size == 0:
            fail("mk-rpi5-image.sh did not produce non-empty .img and .img.zst artifacts")

        sfdisk_json = json.loads(
            subprocess.check_output(["sfdisk", "-J", str(out_raw)], text=True)
        )
        ptable = sfdisk_json.get("partitiontable", {})
        if ptable.get("label") != "dos":
            fail(f"expected MBR/dos partition label on RPi5 image, got {ptable.get('label')!r}")
        parts = ptable.get("partitions", [])
        if len(parts) != 3:
            fail(f"expected strictly 3 partitions in RPi5 image, got {len(parts)}: {parts!r}")
        if parts[0].get("type") != "c" or not parts[0].get("bootable", False):
            fail(f"partition 1 must be bootable FAT32 LBA (0x0c), got {parts[0]!r}")
        if parts[1].get("type") != "83" or parts[2].get("type") != "83":
            fail(f"partitions 2 & 3 must be Linux ext4 (0x83), got {parts[1:]!r}")

        p1_offset_bytes = int(parts[0]["start"]) * 512
        boot_target = f"{out_raw}@@{p1_offset_bytes}"
        mdir_out = subprocess.check_output(["mdir", "-b", "-i", boot_target, "::/"], text=True)
        fat_entries = {
            line.strip().lstrip(":/").lstrip("/")
            for line in mdir_out.splitlines()
            if line.strip()
        }
        fat_lower = {e.lower() for e in fat_entries}
        required_files = [
            "config.txt",
            "cmdline.txt",
            "Image-rpi5",
            "initramfs-aarch64.cpio",
            "bcm2712-rpi-5-b.dtb",
            "wifi.conf.example",
            "ble.conf.example",
            "authorized_keys.example",
        ]
        for req in required_files:
            if req.lower() not in fat_lower:
                fail(f"RPi5 FAT32 bootfs missing {req!r}; mdir entries={sorted(fat_entries)}")

        if "authorized_keys" in fat_lower:
            fail("RPi5 bootfs must not ship an active /boot/authorized_keys unless SVC0_SSH_PUBKEY is set")

        ov_out = subprocess.check_output(["mdir", "-b", "-i", boot_target, "::/overlays"], text=True)
        if "overlay_map.dtb" not in ov_out.lower():
            fail(f"RPi5 FAT32 bootfs ::/overlays missing overlay_map.dtb; got {ov_out!r}")

        cmdline_txt = subprocess.check_output(
            ["mtype", "-i", boot_target, "::/cmdline.txt"], text=True
        )
        if "console=ttyAMA10,115200" not in cmdline_txt or "init=/init" not in cmdline_txt:
            fail(f"unexpected RPi5 cmdline.txt: {cmdline_txt!r}")

        config_txt = subprocess.check_output(
            ["mtype", "-i", boot_target, "::/config.txt"], text=True
        )
        if "kernel=Image-rpi5" not in config_txt or "initramfs initramfs-aarch64.cpio followkernel" not in config_txt:
            fail(f"unexpected RPi5 config.txt: {config_txt!r}")

        ble_conf_example = subprocess.check_output(
            ["mtype", "-i", boot_target, "::/ble.conf.example"], text=True
        )
        if "powered=true" not in ble_conf_example or "sc_mode=" not in ble_conf_example:
            fail(f"unexpected RPi5 ble.conf.example: {ble_conf_example!r}")
        if "ble.conf" in fat_lower:
            fail("RPi5 bootfs must not ship an active /boot/ble.conf unless SVC0_BLE_* is set")

        print(
            f"PASS (rpi5-image): 3-partition MBR verified, FAT32 bootfs entries={sorted(fat_entries)}, "
            f"compressed={out_zst.stat().st_size // (1024 * 1024)} MiB."
        )
        return {
            "partitions": len(parts),
            "fat32_files": sorted(fat_entries),
            "zst_bytes": out_zst.stat().st_size,
        }
    finally:
        for f in (out_raw, out_zst):
            try:
                f.unlink(missing_ok=True)
            except Exception:
                pass
        if staged_initramfs:
            try:
                expected_initramfs.unlink(missing_ok=True)
            except Exception:
                pass
        if tmp_git_dir is not None:
            shutil.rmtree(tmp_git_dir, ignore_errors=True)


def main() -> None:
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    artifacts_dir = repo_root / "artifacts"
    initramfs_dir = pathlib.Path(os.environ.get("SVC0_INITRAMFS_DIR", str(artifacts_dir)))
    target_base = pathlib.Path(os.environ.get("CARGO_TARGET_DIR", str(repo_root / "target")))
    stress_target = pathlib.Path(os.environ.get("SVC0_STRESS_TARGET_DIR", f"{target_base}-stress"))
    tier1_timeout = float(os.environ.get("SVC0_SMOKE_TIER1_TIMEOUT", "240"))

    kernel_path = artifacts_dir / "vmlinuz-x86_64"
    initramfs_path = initramfs_dir / "initramfs-x86_64.cpio"
    model_disk = (
        artifacts_dir / "model-svc0.ext4"
        if (artifacts_dir / "model-svc0.ext4").is_file()
        else artifacts_dir / "model-tiny.ext4"
    )

    for p in (kernel_path, initramfs_path, model_disk):
        if not p.is_file():
            fail(f"missing required artifact for v0.2.0 E2E gate: {p}")

    work_dir = pathlib.Path(tempfile.mkdtemp(prefix="svc0-v02-e2e-"))
    httpd: ThreadedHttpServer | None = None

    try:
        print("=== [5a/5] Building Pure-Rust Static musl Fixture ELFs & RSA-Signed APK Repo ===")
        src_dir = work_dir / "src"
        bin_dir = work_dir / "bin"
        repo_dir = work_dir / "repo"
        bin_dir.mkdir(parents=True, exist_ok=True)

        fixture_manifest = repo_root / "tests/v02-e2e/Cargo.toml"
        cargo_env = os.environ.copy()
        cargo_env["CARGO_TARGET_DIR"] = str(stress_target)

        subprocess.run(
            [
                "cargo",
                "run",
                "--offline",
                "--quiet",
                "--manifest-path",
                str(fixture_manifest),
                "--bin",
                "build_apk_fixture",
                "--",
                "--emit-sources",
                str(src_dir),
            ],
            env=cargo_env,
            check=True,
        )

        hello_elf = bin_dir / "hello-httpd"
        broken_elf = bin_dir / "broken-daemon"
        for rs_file, out_bin in [
            (src_dir / "hello_httpd.rs", hello_elf),
            (src_dir / "broken_daemon.rs", broken_elf),
        ]:
            subprocess.run(
                [
                    "rustc",
                    "--edition",
                    "2021",
                    "-O",
                    "-C",
                    "strip=symbols",
                    "--target",
                    "x86_64-unknown-linux-musl",
                    str(rs_file),
                    "-o",
                    str(out_bin),
                ],
                check=True,
            )
            verify_static_pure_rust_elf(out_bin)

        build_out = subprocess.check_output(
            [
                "cargo",
                "run",
                "--offline",
                "--quiet",
                "--manifest-path",
                str(fixture_manifest),
                "--bin",
                "build_apk_fixture",
                "--",
                "--build-repo",
                str(repo_dir),
                "x86_64",
                str(hello_elf),
                str(broken_elf),
            ],
            env=cargo_env,
            text=True,
        )
        m_key = re.search(r"^KEY_NAME=(\S+)$", build_out.strip(), re.MULTILINE)
        if not m_key:
            fail(f"build_apk_fixture did not output KEY_NAME: {build_out!r}")
        key_name = m_key.group(1)

        global _DEFAULT_SSH_KEY
        admin_ssh_key = work_dir / "id_admin"
        wrong_ssh_key = work_dir / "id_wrong"
        for kp in (admin_ssh_key, wrong_ssh_key):
            subprocess.run(
                ["ssh-keygen", "-t", "ed25519", "-N", "", "-f", str(kp), "-q"],
                check=True,
            )
        _DEFAULT_SSH_KEY = admin_ssh_key

        httpd, repo_port = start_repo_http_server(repo_dir)
        data_disk = work_dir / "data.ext4"
        build_seeded_data_ext4(
            data_disk,
            repo_dir,
            key_name,
            repo_port,
            pathlib.Path(f"{admin_ssh_key}.pub"),
            size_mib=64,
        )
        known_hosts = work_dir / "known_hosts"

        # ------------------------------------------------------------------
        # BOOT #1: OverlayFS, APK install/tamper, Supervisor, Rollback, ReAct
        # ------------------------------------------------------------------
        print("=== [5b/5] Boot #1: OverlayFS + Signed APK + Cgroup Supervisor + Auto-Rollback + Conversational ReAct ===")
        ssh_port1 = free_port()
        http_port1 = free_port()
        qemu_cmd1 = [
            "qemu-system-x86_64",
            "-enable-kvm",
            "-cpu",
            "host",
            "-smp",
            "2",
            "-m",
            "512M",
            "-nic",
            f"user,model=virtio-net-pci,hostfwd=tcp:127.0.0.1:{ssh_port1}-:22,hostfwd=tcp:127.0.0.1:{http_port1}-:8080",
            "-no-reboot",
            "-nographic",
            "-kernel",
            str(kernel_path),
            "-initrd",
            str(initramfs_path),
            "-append",
            "console=ttyS0 quiet panic=-1 init=/init",
            "-device",
            "virtio-rng-pci",
            "-device",
            "i6300esb",
            "-watchdog-action",
            "reset",
            "-drive",
            f"file={model_disk},format=raw,readonly=on,if=virtio",
            "-drive",
            f"file={data_disk},format=raw,if=virtio",
        ]

        vm1 = Vm("boot1", qemu_cmd1)
        ready1 = vm1.wait_for(r"SVC0_READY", 60.0, what="Boot #1 SVC0_READY")
        banner1 = vm1.text[: ready1.end()]

        if "seccomp=LOCKED" not in banner1:
            vm1.abort("Boot #1 banner missing seccomp=LOCKED")
        if not re.search(r"\[net\][^\n]*\(dhcp\)", banner1):
            vm1.abort("Boot #1 output missing pure-Rust DHCPv4 lease '[net] ... (dhcp)'")
        m_vfs1 = re.search(r"vfs=\[([^\]]*)\]", banner1)
        if not m_vfs1:
            vm1.abort("Boot #1 banner missing vfs=[...]")
        mounted1 = set(re.findall(r'"([^"]+)"', m_vfs1.group(1)))
        for req_mp in ("/proc", "/sys", "/sys/fs/cgroup", "/dev", "/tmp", "/models", "/data", "/mnt/sysroot"):
            if req_mp not in mounted1:
                vm1.abort(f"Boot #1 missing required mount {req_mp!r} in {sorted(mounted1)}")

        # Verify gemma-worker seccomp lock (!prove-noshell -> EPERM)
        vm1.expect("!prove-noshell", r"EPERM \(blocked by kernel BPF seccomp\)", what="gemma-worker seccomp EPERM")

        # Establish SSH & record persistent Ed25519 host key on Boot #1
        wait_for_ssh_ready(vm1, ssh_port1, known_hosts, strict_host_key="accept-new")
        if not known_hosts.is_file() or "ssh-ed25519" not in known_hosts.read_text(encoding="utf-8"):
            vm1.abort("OpenSSH did not record an ssh-ed25519 host key in known_hosts on Boot #1")

        # Verify SSH authentication boundary: keyless, wrong-key, and `root` logins MUST fail.
        for neg_label, neg_user, neg_key in [
            ("keyless", "admin", None),
            ("wrong-key", "admin", wrong_ssh_key),
            ("root-user", "root", admin_ssh_key),
        ]:
            rc_neg, so_neg, _ = ssh_exec(
                ssh_port1,
                known_hosts,
                "!ping",
                vm=vm1,
                user=neg_user,
                identity_file=neg_key,
            )
            if rc_neg == 0 or "PONG" in so_neg:
                vm1.abort(
                    f"SSH authentication boundary failed ({neg_label} succeeded): rc={rc_neg} out={so_neg!r}"
                )
        boot1_hostkey_line = [
            ln.strip()
            for ln in known_hosts.read_text(encoding="utf-8").splitlines()
            if "ssh-ed25519" in ln
        ][0]

        # 1. !pkg search hello
        rc, so, se = ssh_exec(ssh_port1, known_hosts, "!pkg search hello", vm=vm1)
        if rc != 0 or "hello-httpd" not in so or "hello-lib" not in so:
            vm1.abort(f"!pkg search hello failed: rc={rc} out={so!r} err={se!r}")

        # 2. !pkg install tampered-pkg MUST fail and NOT appear in !pkg list
        rc, so, se = ssh_exec(ssh_port1, known_hosts, "!pkg install tampered-pkg", vm=vm1)
        if rc == 0 or not any(tok in so for tok in ("[rejected]", "[err]", "[rollback]")):
            vm1.abort(f"!pkg install tampered-pkg unexpectedly succeeded: rc={rc} out={so!r}")
        rc, pkg_list_after_tamper, _ = ssh_exec(ssh_port1, known_hosts, "!pkg list", vm=vm1)
        if rc != 0 or "tampered-pkg" in pkg_list_after_tamper:
            vm1.abort(f"tampered-pkg appeared in !pkg list: {pkg_list_after_tamper!r}")

        # 3. !pkg install hello-httpd pulls transitive dependency hello-lib + hello-httpd
        rc, so, se = ssh_exec(ssh_port1, known_hosts, "!pkg install hello-httpd", vm=vm1)
        if rc != 0 or "hello-lib-1.0-r0" not in so or "hello-httpd-1.0-r0" not in so:
            vm1.abort(f"!pkg install hello-httpd failed or missed transitive dep: rc={rc} out={so!r} err={se!r}")
        rc, pkg_list_ok, _ = ssh_exec(ssh_port1, known_hosts, "!pkg list", vm=vm1)
        if rc != 0 or "hello-httpd" not in pkg_list_ok or "hello-lib" not in pkg_list_ok:
            vm1.abort(f"!pkg list missing installed packages: {pkg_list_ok!r}")

        # 4. !run hello-httpd --version (ReadOnly diagnostic invocation)
        rc, so, se = ssh_exec(ssh_port1, known_hosts, "!run hello-httpd --version", vm=vm1)
        if rc != 0 or "ReadOnly" not in so or "hello-httpd 1.0.0" not in so:
            vm1.abort(f"!run hello-httpd --version failed: rc={rc} out={so!r} err={se!r}")

        # 5. Security rejections: !write /etc/apk/keys/evil.rsa.pub pwn, !cat /etc/shadow, and SSH authorized_keys
        for bad_cmd in (
            "!write /etc/apk/keys/evil.rsa.pub pwn",
            "!cat /etc/shadow",
            "!cat /etc/ssh/authorized_keys",
            "!cat /data/overlay/lower/etc/ssh/authorized_keys",
            "!write /etc/ssh/authorized_keys ssh-ed25519-pwn",
        ):
            rc, so, se = ssh_exec(ssh_port1, known_hosts, bad_cmd, vm=vm1)
            if rc == 0 or ("[rejected]" not in so and "[err]" not in so):
                vm1.abort(f"protected file guard failed to reject {bad_cmd!r}: rc={rc} out={so!r}")

        # 6. Managed file write + read back: /var/www/greeting.txt
        rc, so, se = ssh_exec(ssh_port1, known_hosts, "!write /var/www/greeting.txt hello-rpi5", vm=vm1)
        if rc != 0 or "[ok] write_managed_file" not in so:
            vm1.abort(f"!write /var/www/greeting.txt failed: rc={rc} out={so!r} err={se!r}")
        rc, so, se = ssh_exec(ssh_port1, known_hosts, "!cat /var/www/greeting.txt", vm=vm1)
        if rc != 0 or "hello-rpi5" not in so:
            vm1.abort(f"!cat /var/www/greeting.txt failed: rc={rc} out={so!r} err={se!r}")

        # 7. Supervise hello-httpd in cgroup v2 slice /sys/fs/cgroup/svc0.slice/web + host HTTP check
        rc, so, se = ssh_exec(
            ssh_port1,
            known_hosts,
            "!svc add web hello-httpd --port 8080 -- 8080",
            vm=vm1,
        )
        if rc != 0 or "[ok] upsert_service" not in so or "[rollback]" in so:
            vm1.abort(f"!svc add web hello-httpd failed: rc={rc} out={so!r} err={se!r}")

        rc, svc_list_out, _ = ssh_exec(ssh_port1, known_hosts, "!svc list", vm=vm1)
        m_svc = re.search(r"^\s*web\s+running\s+(\d+)\s+(\d+)\s+8080\s+hello-httpd\s+8080", svc_list_out, re.MULTILINE)
        if rc != 0 or not m_svc or int(m_svc.group(2)) <= 0:
            vm1.abort(f"!svc list did not show running cgroup-accounted web service: {svc_list_out!r}")

        http_body1 = fetch_host_http(http_port1, vm1)
        assert "SVC0_HTTP_OK" in http_body1

        # 8. !logs web 10 returns "hello-httpd ready"
        rc, logs_out, se = ssh_exec(ssh_port1, known_hosts, "!logs web 10", vm=vm1)
        if rc != 0 or "hello-httpd ready" not in logs_out:
            vm1.abort(f"!logs web 10 missing 'hello-httpd ready': rc={rc} out={logs_out!r} err={se!r}")

        # 9. Live Service Rollback Test: broken-daemon -> probe_service fails -> [rollback] upsert_service -> hello-httpd restored!
        rc, so, se = ssh_exec(ssh_port1, known_hosts, "!pkg install broken-daemon", vm=vm1)
        if rc != 0 or "broken-daemon-1.0-r0" not in so:
            vm1.abort(f"!pkg install broken-daemon failed: rc={rc} out={so!r} err={se!r}")

        rc, rb_out, se = ssh_exec(
            ssh_port1,
            known_hosts,
            "!svc add web broken-daemon --port 8080 -- 8080",
            vm=vm1,
        )
        if "[rollback] upsert_service" not in rb_out or "restored previous spec and restarted" not in rb_out:
            vm1.abort(
                f"replacing web with broken-daemon did not trigger automatic service rollback: "
                f"rc={rc} out={rb_out!r} err={se!r}"
            )
        http_body_after_rb = fetch_host_http(http_port1, vm1)
        assert "SVC0_HTTP_OK" in http_body_after_rb

        # 10. Conversational Plain-English ReAct + Session Memory Test over persistent SSH session
        ssh_transcript = run_interactive_ssh_session(
            vm1,
            ssh_port1,
            known_hosts,
            [
                ("what packages are installed?", r"\[gemma\] [a-z][a-z0-9_]*\([^\n]*\)[\s\S]*?\[reply\] \S+", tier1_timeout),
                ("how much memory is free?", r"\[gemma\] [a-z][a-z0-9_]*\([^\n]*\)[\s\S]*?\[reply\] \S+", tier1_timeout),
                ("!history", r"\[history\] \d+ turn\(s\):[\s\S]*?\[user\] what packages are installed\?[\s\S]*?\[assistant\] \S+", 20.0),
            ],
        )
        if len(re.findall(r"\[gemma\] [a-z][a-z0-9_]*\(", ssh_transcript)) < 2 or ssh_transcript.count("[reply] ") < 2:
            vm1.abort(f"expected >=2 [gemma] and [reply] turns in SSH transcript:\n{ssh_transcript}")

        # Verify gemma-worker is alive & isolated in !ps, plus Wi-Fi Tier-0 & PSK secret guards
        rc, ps_out, _ = ssh_exec(ssh_port1, known_hosts, "!ps", vm=vm1)
        if rc != 0 or "gemma-worker" not in ps_out:
            vm1.abort(f"expected isolated gemma-worker child in !ps output:\n{ps_out}")

        rc, wifi_st, _ = ssh_exec(ssh_port1, known_hosts, "!wifi status", vm=vm1)
        if rc != 0 or "[ok] get_wifi_status" not in wifi_st:
            vm1.abort(f"!wifi status failed: rc={rc} out={wifi_st!r}")

        for bad_wifi_cmd in (
            "!wifi connect HomeWiFi short",
            "!cat /etc/wpa_supplicant/wpa_supplicant.conf",
            "!write /etc/wpa_supplicant/wpa_supplicant.conf pwn",
        ):
            rc_w, out_w, _ = ssh_exec(ssh_port1, known_hosts, bad_wifi_cmd, vm=vm1)
            if rc_w == 0 or ("[rejected]" not in out_w and "[err]" not in out_w):
                vm1.abort(f"expected {bad_wifi_cmd!r} to be rejected, got rc={rc_w} out={out_w!r}")

        # 11. BLE 5.0 stack on the live KVM guest (CONFIG_BT=y, CONFIG_BT_LE=y, CONFIG_BT_HCIVHCI=y).
        #     /dev/vhci existence is probed via statvfs (`!df`), with a negative control so the probe
        #     cannot pass vacuously.
        rc, df_vhci, _ = ssh_exec(ssh_port1, known_hosts, "!df /dev/vhci", vm=vm1)
        if rc != 0 or "[ok] get_disk_usage" not in df_vhci:
            vm1.abort(f"/dev/vhci missing in guest (CONFIG_BT_HCIVHCI=y?): rc={rc} out={df_vhci!r}")
        rc, df_neg, _ = ssh_exec(ssh_port1, known_hosts, "!df /dev/svc0-no-such-vhci", vm=vm1)
        if rc == 0 or "[ok] get_disk_usage" in df_neg:
            vm1.abort(f"!df negative control unexpectedly succeeded: rc={rc} out={df_neg!r}")

        ble_metrics: dict[str, object] = {}
        for ble_cmd in ("!ble status", "!ble"):
            rc, ble_out, ble_err = ssh_exec(ssh_port1, known_hosts, ble_cmd, vm=vm1)
            if rc != 0 or "[ok] ble_status" not in ble_out:
                vm1.abort(f"{ble_cmd!r} failed on live guest: rc={rc} out={ble_out!r} err={ble_err!r}")
            if "panicked" in ble_out or "panicked" in vm1.text:
                vm1.abort(f"{ble_cmd!r} triggered a Rust panic:\n{ble_out}")
            ble_metrics[ble_cmd] = ble_out.strip().splitlines()[-1][:160]

        for bad_ble in (
            "!ble pair C0:FF:EE:77:88",
            "!ble write C0:FF:EE:77:88:99 nus_rx abc",
            "!ble adv raw 0509ff",
            "!cat /data/var/lib/svc0/ble/bonds.json",
            "!cat /data/overlay/upper/var/lib/svc0/ble/bonds.json",
            "!write /data/var/lib/svc0/ble/bonds.json {}",
        ):
            rc_b, out_b, _ = ssh_exec(ssh_port1, known_hosts, bad_ble, vm=vm1)
            if rc_b == 0 or "[ok]" in out_b or "panicked" in out_b:
                vm1.abort(f"expected {bad_ble!r} to be rejected, got rc={rc_b} out={out_b!r}")

        rc, script_list, _ = ssh_exec(ssh_port1, known_hosts, "!script list", vm=vm1)
        if rc != 0 or any(t not in script_list for t in BLE_TEMPLATES):
            vm1.abort(f"!script list missing built-in BLE templates {BLE_TEMPLATES}: rc={rc} out={script_list!r}")
        for tmpl in ("ble-thermostat-guard", "ble-secure-gatt", "ble-health-beacon"):
            rc, chk, _ = ssh_exec(ssh_port1, known_hosts, f"!script check {tmpl}", vm=vm1)
            if rc != 0 or f"[ok] script check '/etc/svc0/scripts/{tmpl}.svc0': valid" not in chk:
                vm1.abort(f"!script check {tmpl} failed: rc={rc} out={chk!r}")
            ble_metrics[tmpl] = chk.strip()[:200]

        # PID 1 must still be fully responsive after the BLE probes.
        rc, ping_out, _ = ssh_exec(ssh_port1, known_hosts, "!ping", vm=vm1)
        if rc != 0 or "panicked" in vm1.text:
            vm1.abort(f"PID 1 unhealthy after BLE checks: rc={rc} out={ping_out!r}")
        print(f"PASS (boot1-ble): /dev/vhci present, !ble status clean, BLE templates valid: {json.dumps(ble_metrics)}")

        vm1.clean_poweroff()
        print("PASS (boot1): OverlayFS, APK tamper/install, cgroup supervisor, live service rollback, and conversational ReAct verified.")

        # ------------------------------------------------------------------
        # BOOT #2: Reboot Persistence on the EXACT SAME data.ext4!
        # ------------------------------------------------------------------
        print("=== [5b/5] Boot #2: Reboot Persistence (SSH Host Key + Service Autostart + APK DB + Managed Files) ===")
        ssh_port2 = free_port()
        http_port2 = free_port()
        qemu_cmd2 = [
            "qemu-system-x86_64",
            "-enable-kvm",
            "-cpu",
            "host",
            "-smp",
            "2",
            "-m",
            "512M",
            "-nic",
            f"user,model=virtio-net-pci,hostfwd=tcp:127.0.0.1:{ssh_port2}-:22,hostfwd=tcp:127.0.0.1:{http_port2}-:8080",
            "-no-reboot",
            "-nographic",
            "-kernel",
            str(kernel_path),
            "-initrd",
            str(initramfs_path),
            "-append",
            "console=ttyS0 quiet panic=-1 init=/init",
            "-device",
            "virtio-rng-pci",
            "-device",
            "i6300esb",
            "-watchdog-action",
            "reset",
            "-drive",
            f"file={model_disk},format=raw,readonly=on,if=virtio",
            "-drive",
            f"file={data_disk},format=raw,if=virtio",
        ]

        vm2 = Vm("boot2", qemu_cmd2)
        ready2 = vm2.wait_for(r"SVC0_READY", 60.0, what="Boot #2 SVC0_READY")
        banner2 = vm2.text[: ready2.end()]
        if '"/data"' not in banner2 or '"/mnt/sysroot"' not in banner2:
            vm2.abort("Boot #2 banner missing /data or /mnt/sysroot")
        if "[svc] autostart:" not in banner2:
            vm2.abort("Boot #2 output missing '[svc] autostart:' message")

        # Immediately fetch HTTP from host BEFORE running any !svc command!
        http_body2 = fetch_host_http(http_port2, vm2)
        assert "SVC0_HTTP_OK" in http_body2

        # Connect over OpenSSH with StrictHostKeyChecking=yes against Boot #1's known_hosts!
        wait_for_ssh_ready(vm2, ssh_port2, known_hosts, strict_host_key="yes")

        # Double-check via ssh-keyscan that the wire Ed25519 public key blob is byte-identical.
        scan2 = subprocess.check_output(
            ["ssh-keyscan", "-T", "5", "-p", str(ssh_port2), "-t", "ed25519", "127.0.0.1"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        key1_blob = boot1_hostkey_line.split()[-1]
        if key1_blob not in scan2:
            vm2.abort(f"Ed25519 host key changed across reboot! boot1={key1_blob} scan2={scan2!r}")

        rc, pkg_list2, se = ssh_exec(ssh_port2, known_hosts, "!pkg list", strict_host_key="yes", vm=vm2)
        if rc != 0 or "hello-httpd" not in pkg_list2 or "hello-lib" not in pkg_list2 or "tampered-pkg" in pkg_list2:
            vm2.abort(f"Boot #2 !pkg list persistence check failed: rc={rc} out={pkg_list2!r} err={se!r}")

        rc, cat2, se = ssh_exec(
            ssh_port2, known_hosts, "!cat /var/www/greeting.txt", strict_host_key="yes", vm=vm2
        )
        if rc != 0 or "hello-rpi5" not in cat2:
            vm2.abort(f"Boot #2 !cat /var/www/greeting.txt persistence check failed: rc={rc} out={cat2!r} err={se!r}")

        vm2.clean_poweroff()
        print("PASS (boot2): Persistent SSH Ed25519 host key, autostarted web service, APK database, and /var/www/greeting.txt verified across reboot.")

        rpi5_metrics = verify_rpi5_image_layout(repo_root, artifacts_dir, initramfs_dir)
        print(
            "METRICS_V02 "
            + json.dumps(
                {
                    "boot1_ssh_hostkey_persisted": True,
                    "boot2_autostart_http_ok": True,
                    "rpi5": rpi5_metrics,
                },
                sort_keys=True,
            )
        )
        print("PASS (v0.2.0-e2e): ALL Boot #1, Boot #2 persistence, and RPi5 3-partition image checks succeeded.")
    finally:
        if httpd is not None:
            httpd.shutdown()
            httpd.server_close()
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
