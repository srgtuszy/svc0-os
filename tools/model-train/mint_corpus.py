#!/usr/bin/env python3
"""Environment-driven large-scale phrase minter (`just mint-corpus`).

Uses `llm_provider_config.py` (`SVC0_LLM_*` / `OPENAI_*` / `GEMINI_*` / `VERTEX_*`)
to mint `5,000+` diverse human operator phrasings across `450+` verified `svc0-os`
target specifications, enforcing a strict 4-gate deterministic verifier:
  1. Grounded literal & boolean/state polarity verification
  2. Rust `svc0-train-env` (`PluginSpec` + `SysAdminTool::validate()` + `SchemaDfa`)
  3. Lexical diversity deduplication (`Jaccard < 0.80`)
  4. `HeldOutLeakGuard` (`0` overlap across all `13` held-out benchmark slices)

Writes deterministic Zstandard-compressed blueprints to
`tools/model-train/data/minted_seeds.jsonl.zst`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import hashlib
import json
import pathlib
import random
import re
import sys
import time
from typing import Any

import zstandard as zstd

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
MODEL_TRAIN_DIR = pathlib.Path(__file__).resolve().parent
EVAL_PY_DIR = REPO_ROOT / "tests" / "prompt-eval-py"
for p in (MODEL_TRAIN_DIR, EVAL_PY_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import leak_guard  # noqa: E402
from llm_provider_config import (  # noqa: E402
    LlmProviderSettings,
    complete_json_prompt,
    resolve_llm_settings,
)
from train_env import RustTrainEnvClient  # noqa: E402

DEFAULT_OUT_ZST = MODEL_TRAIN_DIR / "data" / "minted_seeds.jsonl.zst"
DEFAULT_SEEDS_JSONL = MODEL_TRAIN_DIR / "data" / "svc0_seeds.jsonl"

MINTER_SYSTEM_PROMPT = """You generate realistic human sysadmin and edge-operator console prompts for `svc0-os`, a Linux OS for Raspberry Pi 5.

Given a verified target action (`decisions`) and required literal tokens, output ONLY a JSON object:
{
  "prompts": [
    "<phrasing 1>",
    "<phrasing 2>",
    ...
  ]
}

Strict rules:
1. Generate 20 genuinely diverse phrasings across four styles:
   - 6 ultra-compact 1-4 word console shorthands (verb-less or CLI-like, e.g. `pin 12 to 0`, `logs caddy 10`, `eth1 down`, `ram`, `ble off`)
   - 5 concise 4-7 word direct imperatives
   - 5 colloquial/chatty or slightly informal sysadmin phrasings
   - 4 contrastive or negation-framed phrasings (when natural, e.g. `set pin 12 to 0 not 1`, `list wpa* procs without killing`, `do not reboot, show free ram`)
2. EVERY required literal value (exact pin number, port, interface, service name, package name, path, hex/decimal I2C address, or boolean polarity `0`/`off`/`low` vs `1`/`on`/`high`) MUST appear accurately in every phrasing.
3. NEVER flip boolean polarity (`0`/`low`/`off`/`down` vs `1`/`high`/`on`/`up`) and NEVER invent extra numbers, paths, or flags that are not in the target specification.
4. Do NOT start any prompt with `!` (bang commands bypass the LLM). Use plain ASCII only."""


@dataclass
class MintSpec:
    spec_id: str
    bucket: str
    description: str
    decisions: list[str]
    required_groups: list[tuple[str, ...]] = field(default_factory=list)
    forbidden_bare: tuple[str, ...] = ()
    forbid_any_digits: bool = False
    forbid_slash_path: bool = False
    reply: str | None = None
    world: dict[str, Any] | None = None
    external_plugins: list[dict[str, Any]] | None = None
    dynamic_qa: bool = False


QA_MINTER_SYSTEM_PROMPT = """You generate realistic operator console prompts AND concise `svc0-os` assistant replies for `svc0-os` (a bare-kernel pure-Rust Linux OS for Raspberry Pi 5 with zero `/bin/sh`, 44 typed Core Plugins, `cgroup v2` services, Alpine APK packages, GPIO/I2C/BLE, and `.svc0` scripts).

Given a conversational, help, conceptual, or unsupported-feature topic, output ONLY a JSON object with 16 unique pairs:
{
  "pairs": [
    {"prompt": "<user message>", "reply": "<concise 1-2 sentence accurate reply>"},
    ...
  ]
}

Strict rules:
1. Mix ultra-short 1-4 word prompts, casual playful questions, and realistic sysadmin questions matching the topic.
2. Do NOT start prompts with `!`. Use plain ASCII only.
3. Every `reply` MUST be unique, natural, active-voice, 1-2 short sentences (8 to 28 words), directly answering THAT exact `prompt`.
4. NEVER mention `iptables` or `ufw` unless the user asked about firewalls. NEVER invent fake tool names."""


def _has_unnegated_token(low_text: str, tok: str) -> bool:
    """Return True if `tok` appears as a standalone token NOT preceded by `not` / `without` / `don't` / `instead of`."""
    pat = rf"(?<![a-z0-9_/-]){re.escape(tok)}(?![a-z0-9_/-])"
    for m in re.finditer(pat, low_text):
        prefix = low_text[max(0, m.start() - 24) : m.start()]
        if re.search(r"\b(not|no|never|without|dont|don't|instead of|rather than)\s+$", prefix):
            continue
        return True
    return False


def verify_candidate_phrasing(
    raw: str,
    spec: MintSpec,
) -> str | None:
    """Gate 1: Clean ASCII + strict literal & boolean polarity verification."""
    s = re.sub(r"\s+", " ", raw.strip())
    if not s or len(s) < 2 or len(s) > 180 or not s.isascii():
        return None
    if s.startswith("!") or "<" in s or ">" in s or "{" in s or "}" in s or "`" in s:
        return None
    low = s.lower()

    for group in spec.required_groups:
        ok_group = False
        for alt in group:
            alt_l = alt.lower()
            if re.fullmatch(r"[0-9]+", alt_l):
                if re.search(rf"(?<![0-9]){re.escape(alt_l)}(?![0-9])", low):
                    ok_group = True
                    break
            elif re.fullmatch(r"[a-z0-9_]+", alt_l) and len(alt_l) <= 3:
                if re.search(rf"(?<![a-z0-9]){re.escape(alt_l)}(?![a-z0-9])", low):
                    ok_group = True
                    break
            else:
                if alt_l in low:
                    ok_group = True
                    break
        if not ok_group:
            return None

    for bad_tok in spec.forbidden_bare:
        if _has_unnegated_token(low, bad_tok.lower()):
            return None

    if spec.forbid_any_digits and re.search(r"[0-9]", low):
        return None

    if spec.forbid_slash_path and "/" in low:
        return None

    return s


def build_mint_specs(seed: int = 20261130) -> list[MintSpec]:
    """Enumerate `460+` ground-truth `svc0-os` target specs across all 44 Core Plugins, polarity pairs, `for_each`, ReAct, and restraint."""
    rng = random.Random(seed)
    specs: list[MintSpec] = []

    def add(
        bucket: str,
        desc: str,
        decisions: list[str],
        req: list[tuple[str, ...]] | None = None,
        forbid: tuple[str, ...] = (),
        no_digits: bool = False,
        no_slash: bool = False,
        reply: str | None = None,
        world: dict[str, Any] | None = None,
        external_plugins: list[dict[str, Any]] | None = None,
        dynamic_qa: bool = False,
    ) -> None:
        specs.append(
            MintSpec(
                spec_id=f"ms_{len(specs):04d}",
                bucket=bucket,
                description=desc,
                decisions=decisions,
                required_groups=req or [],
                forbidden_bare=forbid,
                forbid_any_digits=no_digits,
                forbid_slash_path=no_slash,
                reply=reply,
                world=world,
                external_plugins=external_plugins,
                dynamic_qa=dynamic_qa,
            )
        )

    # 1. Zero-arg Core Telemetry, Network, Wi-Fi, Package, Service, GPIO, BLE & Script tools (multiple semantic angles -> rich coverage)
    zero_arg_specs = [
        ("mint_core", "Check free/available RAM and swap memory statistics", ["get_memory_stats()", "reply()"], [("ram", "mem", "memory", "swap")], ("reboot", "kill"), True, True),
        ("mint_core", "Quick shorthand memory/RAM check", ["get_memory_stats()", "reply()"], [("ram", "mem", "memory")], ("disk", "storage", "kill", "reboot"), True, True),
        ("mint_core", "List all running processes without a row limit", ["list_processes()", "reply()"], [("ps", "proc", "procs", "process", "processes", "tasks", "pids")], ("kill", "terminate", "sigkill", "sigterm"), True, True),
        ("mint_core", "Check overall disk/filesystem usage (default root)", ["get_disk_usage()", "reply()"], [("df", "disk", "storage", "space", "filesystem")], ("ram", "swap"), True, True),
        ("mint_core", "Inspect Linux kernel PSI (CPU/memory/IO pressure stall info)", ["get_psi_pressure()", "reply()"], [("psi", "pressure", "stall", "stalls")], (), True, False),
        ("mint_core", "Read recent kernel ring-buffer / dmesg logs (default lines)", ["read_kernel_logs()", "reply()"], [("dmesg", "kmsg", "kernel log", "kernel logs", "ring buffer")], (), True, False),
        ("mint_core", "Check SoC CPU temperature, clock frequency, governor, load, and uptime", ["get_hardware_telemetry()", "reply()"], [("temp", "temps", "thermal", "thermals", "uptime", "telemetry", "mhz", "throttl", "load")], ("reboot", "poweroff"), True, True),
        ("mint_core", "List network interfaces, link status, MTUs, and IPv4 addresses", ["list_net_interfaces()", "reply()"], [("ip", "ips", "nic", "nics", "iface", "interfaces", "links", "network", "ifconfig")], ("down", "mtu"), True, True),
        ("mint_core", "Check current Wi-Fi association status, SSID, and signal strength", ["get_wifi_status()", "reply()"], [("wifi", "wi-fi", "wlan", "wireless", "ssid", "rssi")], ("scan", "connect", "join"), False, True),
        ("mint_core", "Scan nearby Wi-Fi networks / access points", ["scan_wifi_networks()", "reply()"], [("wifi", "wi-fi", "wireless", "wlan", "ssid", "ap"), ("scan", "discover", "nearby", "visible", "search")], ("connect", "password"), False, True),
        ("mint_core", "List all installed Alpine APK packages", ["list_installed_packages()", "reply()"], [("pkg", "pkgs", "package", "packages", "apk")], ("install", "remove", "uninstall", "delete", "search"), True, True),
        ("mint_core", "List all supervised cgroup v2 services and states", ["list_services()", "reply()"], [("svc", "svcs", "service", "services", "daemon", "daemons")], ("restart", "stop", "start", "logs"), True, True),
        ("mint_core", "List GPIO controller chips and line counts", ["gpio_info()", "reply()"], [("gpio", "gpiochip", "pin", "lines"), ("info", "chip", "chips", "controllers", "list", "count")], ("high", "low"), True, True),
        ("mint_core", "Check BLE 5.0 adapter status, MAC, and active bonds", ["ble_status()", "reply()"], [("ble", "bluetooth", "hci0"), ("status", "state", "adapter", "info", "bonds", "peers")], ("scan", "off", "unpair"), False, True),
        ("mint_core", "Run a default BLE peripheral scan", ["ble_scan()", "reply()"], [("ble", "bluetooth"), ("scan", "discover", "nearby", "beacons", "peripherals")], (), True, True),
        ("mint_core", "List registered .svc0 automation scripts", ["list_scripts()", "reply()"], [("script", "scripts", ".svc0")], ("run", "execute"), False, True),
    ]
    for bkt, desc, decs, req, forb, nod, nos in zero_arg_specs:
        add(bkt, desc, decs, req=req, forbid=forb, no_digits=nod, no_slash=nos)

    # 2. Symmetric Bare Boolean & State Polarity Pairs (`gpio_write`, `set_link_state`, `ble_*`, `system_reboot`)
    gpio_pins = [0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27]
    for pin in gpio_pins:
        add(
            "mint_polarity",
            f"Drive GPIO pin {pin} LOW / 0 / off (`high=false`)",
            [f"gpio_write(pin={pin}, high=false)", "reply()"],
            req=[(str(pin),), ("pin", "gpio", "line"), ("0", "low", "off", "false", "clear")],
            forbid=("1", "high", "on", "true", "chip"),
        )
        add(
            "mint_polarity",
            f"Drive GPIO pin {pin} HIGH / 1 / on (`high=true`)",
            [f"gpio_write(pin={pin}, high=true)", "reply()"],
            req=[(str(pin),), ("pin", "gpio", "line"), ("1", "high", "on", "true")],
            forbid=("0", "low", "off", "false", "clear", "chip"),
        )

    for chip, pin in [(0, 5), (0, 18), (1, 6), (4, 13), (4, 22), (4, 27)]:
        add(
            "mint_polarity",
            f"Set gpiochip {chip} pin {pin} to 0 / low (`high=false`)",
            [f"gpio_write(chip={chip}, pin={pin}, high=false)", "reply()"],
            req=[("chip", "gpiochip"), (str(chip),), (str(pin),), ("0", "low", "off", "false")],
            forbid=("1", "high", "on", "true"),
        )
        add(
            "mint_polarity",
            f"Set gpiochip {chip} pin {pin} to 1 / high (`high=true`)",
            [f"gpio_write(chip={chip}, pin={pin}, high=true)", "reply()"],
            req=[("chip", "gpiochip"), (str(chip),), (str(pin),), ("1", "high", "on", "true")],
            forbid=("0", "low", "off", "false"),
        )

    for pin in [2, 5, 7, 11, 14, 16, 19, 21, 25, 27]:
        add(
            "mint_core",
            f"Read input logic level of GPIO pin {pin}",
            [f"gpio_read(pin={pin})", "reply()"],
            req=[(str(pin),), ("pin", "gpio", "line"), ("read", "check", "state", "level", "status", "input", "value")],
            forbid=("set", "drive", "write", "0", "1", "chip"),
        )

    link_nics = ["eth0", "eth1", "wlan0", "wlan1", "end0", "enp1s0", "usb0", "wg0", "can0", "br0"]
    for nic in link_nics:
        add(
            "mint_polarity",
            f"Bring network interface {nic} DOWN (`up=false`)",
            [f'set_link_state(iface="{nic}", up=false)', "reply()"],
            req=[(nic,), ("down", "disable", "off", "shut")],
            forbid=("up", "enable", "mtu"),
        )
        add(
            "mint_polarity",
            f"Bring network interface {nic} UP (`up=true`)",
            [f'set_link_state(iface="{nic}", up=true)', "reply()"],
            req=[(nic,), ("up", "enable", "on", "activate")],
            forbid=("down", "disable", "mtu"),
        )

    for nic, mtu in [("eth0", 1420), ("eth1", 9000), ("wg0", 1380), ("end0", 1500), ("usb0", 1400)]:
        add(
            "mint_core",
            f"Bring {nic} up and set MTU to {mtu}",
            [f'set_link_state(iface="{nic}", up=true, mtu={mtu})', "reply()"],
            req=[(nic,), (str(mtu),), ("up", "enable")],
            forbid=("down",),
        )

    ble_bool_specs = [
        ("Power OFF the local BLE adapter (`powered=false`)", ["ble_configure_adapter(powered=false)", "reply()"], [("ble", "bluetooth", "hci0"), ("off", "disable", "down", "false")], ("on", "enable", "privacy", "bondable", "adv", "advertising")),
        ("Power ON the local BLE adapter (`powered=true`)", ["ble_configure_adapter(powered=true)", "reply()"], [("ble", "bluetooth", "hci0"), ("on", "enable", "up", "power on")], ("off", "disable", "privacy", "bondable", "adv", "advertising")),
        ("Enable BLE RPA privacy (`privacy=true`)", ["ble_configure_adapter(privacy=true)", "reply()"], [("ble", "bluetooth"), ("privacy", "rpa"), ("on", "enable", "true")], ("off", "disable", "false")),
        ("Disable BLE RPA privacy (`privacy=false`)", ["ble_configure_adapter(privacy=false)", "reply()"], [("ble", "bluetooth"), ("privacy", "rpa"), ("off", "disable", "false")], ("on", "enable", "true")),
        ("Disable BLE advertising (`enabled=false`)", ["ble_configure_advertising(enabled=false)", "reply()"], [("ble", "bluetooth"), ("adv", "advertise", "advertising", "beacon"), ("off", "stop", "disable", "false")], ("ibeacon", "bthome", "eddystone")),
        ("Start BLE advertising with preset `bthome_telemetry`", ['ble_configure_advertising(enabled=true, preset="bthome_telemetry")', "reply()"], [("ble", "bluetooth"), ("bthome_telemetry",)], ("off", "stop", "disable")),
        ("Start BLE advertising with preset `ibeacon`", ['ble_configure_advertising(enabled=true, preset="ibeacon")', "reply()"], [("ble", "bluetooth"), ("ibeacon",)], ("off", "stop", "disable")),
        ("Disable local BLE GATT server (`enabled=false`)", ["ble_configure_gatt_server(enabled=false)", "reply()"], [("ble", "bluetooth"), ("gatt",), ("server",), ("off", "stop", "disable")], ("env_sensor", "provisioning")),
        ("Enable BLE GATT server with profile `env_sensor`", ['ble_configure_gatt_server(enabled=true, profile="env_sensor")', "reply()"], [("ble", "bluetooth"), ("gatt",), ("env_sensor",)], ("off", "stop", "disable")),
        ("Reboot / restart the whole OS cleanly (`mode='restart'`)", ['system_reboot(mode="restart")', "reply()"], [("reboot", "restart host", "restart system", "restart node", "restart board")], ("power off", "poweroff", "halt", "service")),
        ("Shut down and power off the whole OS (`mode='power_off'`)", ['system_reboot(mode="power_off")', "reply()"], [("power off", "poweroff", "shut down", "shutdown", "halt")], ("reboot", "service")),
    ]
    for desc, decs, req, forb in ble_bool_specs:
        add("mint_polarity", desc, decs, req=req, forbid=forb)

    # 3. Parameterized Core Tools (Telemetry limits/paths/lines, Processes, Governors, Sysctl, Wi-Fi, Packages, Services, Files, I2C, BLE peers, Scripts)
    for lim in [3, 5, 8, 10, 12, 15]:
        add("mint_core", f"List top {lim} processes", [f"list_processes(limit={lim})", "reply()"], [(str(lim),), ("ps", "proc", "procs", "process", "processes", "pids")], ("kill",))

    for mnt in ["/data", "/boot", "/var", "/var/log", "/var/www", "/mnt/nvme0", "/data/models"]:
        add("mint_core", f"Check disk usage on {mnt}", [f'get_disk_usage(path="{mnt}")', "reply()"], [(mnt,)])

    for ln in [5, 10, 15, 20, 25]:
        add("mint_core", f"Read last {ln} kernel / dmesg log lines", [f"read_kernel_logs(lines={ln})", "reply()"], [(str(ln),), ("dmesg", "kmsg", "kernel")])

    for pid, sig in [(248, "SIGTERM"), (512, "SIGKILL"), (1044, "SIGTERM"), (2319, "SIGKILL"), (4090, "SIGTERM"), (8123, "SIGKILL")]:
        sig_req = ("sigkill", "9", "force") if sig == "SIGKILL" else ("sigterm", "graceful", "term", "kill", "terminate")
        forb = ("sigkill", "9") if sig == "SIGTERM" else ("sigterm", "15")
        w_p = {"extra_processes": [{"pid": pid, "ppid": 1, "state": "R", "rss_kib": 32000, "threads": 1, "name": f"job-{pid}"}]}
        add("mint_core", f"Send {sig} to process PID {pid}", [f'kill_process(pid={pid}, signal="{sig}")', "reply()"], req=[(str(pid),), sig_req], forbid=forb, world=w_p)

    for gov in ("powersave", "performance", "schedutil"):
        other = tuple(g for g in ("powersave", "performance", "schedutil") if g != gov)
        add("mint_core", f"Set CPU scaling governor to {gov}", [f'set_cpu_governor(governor="{gov}")', "reply()"], req=[(gov,)], forbid=other)

    for key, val in [
        ("net.ipv4.ip_forward", "1"),
        ("net.ipv4.ip_forward", "0"),
        ("vm.swappiness", "10"),
        ("vm.dirty_ratio", "15"),
        ("net.core.somaxconn", "4096"),
        ("fs.file-max", "262144"),
    ]:
        add("mint_core", f"Set sysctl {key}={val}", [f'write_sysctl(key="{key}", value="{val}")', "reply()"], req=[(key,), (val,)])

    for ssid, psk in [
        ("LabMesh-5G", "MeshPass42"),
        ("DepotIoT", "SensorKey88"),
        ("RoofBridge", "Link2026Secure"),
        ("PublicLobby", None),
        ("GuestPortal", None),
    ]:
        if psk:
            add("mint_core", f"Connect Wi-Fi to SSID {ssid} with passphrase {psk}", [f'connect_wifi(ssid="{ssid}", psk="{psk}")', "reply()"], req=[(ssid,), (psk,)])
        else:
            add("mint_core", f"Connect Wi-Fi to open SSID {ssid} with no password", [f'connect_wifi(ssid="{ssid}")', "reply()"], req=[(ssid,), ("open", "no password", "without password", "no psk")])

    pkg_items = [
        ("htop", "htop", ["--version"]),
        ("btop", "btop", ["--version"]),
        ("jq", "jq", ["--version"]),
        ("curl", "curl", ["-I", "http://127.0.0.1:8080"]),
        ("tcpdump", "tcpdump", ["--version"]),
        ("strace", "strace", ["-V"]),
        ("iperf3", "iperf3", ["-v"]),
        ("ripgrep", "rg", ["--version"]),
        ("wireguard-tools", "wg", ["show"]),
        ("ethtool", "ethtool", ["eth0"]),
        ("mosquitto", "mosquitto", ["-h"]),
        ("caddy", "caddy", ["version"]),
        ("tinyproxy", "tinyproxy", ["-v"]),
        ("chrony", "chronyc", ["tracking"]),
    ]
    for pkg_n, bin_n, b_args in pkg_items:
        add("mint_core", f"Search Alpine packages for {pkg_n}", [f'search_packages(query="{pkg_n}")', "reply()"], req=[(pkg_n,), ("search", "find", "lookup", "look up", "available")], forbid=("install", "remove", "uninstall"))
        add("mint_core", f"Install Alpine package {pkg_n}", [f'install_package(name="{pkg_n}")', "reply()"], req=[(pkg_n,), ("install", "add")], forbid=("remove", "uninstall", "search"))
        w_rm = {"extra_packages": [{"name": pkg_n, "version": "1.0-r0", "description": "pkg", "installed_bytes": 65536, "installed": True}]}
        add("mint_core", f"Remove/uninstall Alpine package {pkg_n}", [f'remove_package(name="{pkg_n}")', "reply()"], req=[(pkg_n,), ("remove", "rm", "del", "delete", "uninstall")], forbid=("install",), world=w_rm)
        a_py = ", ".join(f'"{a}"' for a in b_args)
        add("mint_core", f"Run binary {bin_n} with args {b_args}", [f'run_package_binary(binary="{bin_n}", args=[{a_py}])', "reply()"], req=[(bin_n,), *[tuple([a]) for a in b_args]], forbid=("service", "daemon"))

    svc_names = ["web", "api", "dnsmasq", "caddy-lan", "mqtt-iot", "prom-edge", "ntp-sync", "wg-tunnel", "redis-cache", "tinyproxy-gw"]
    for idx, sname in enumerate(svc_names):
        w_s = {
            "extra_services": [{"name": sname, "state": "running", "pid": 600 + idx, "binary": "caddy", "args": [], "port": 8080 + idx, "memory_kib": 4096, "restart_count": 0}],
            "service_logs": {sname: [f"{sname}: healthy"]},
        }
        add("mint_core", f"Read logs for service {sname} (default lines)", [f'read_service_logs(service="{sname}")', "reply()"], req=[(sname,), ("log", "logs", "stdout", "stderr", "tail")], forbid=("restart", "stop"), no_digits=(not any(c.isdigit() for c in sname)), world=w_s)
        ln = [10, 15, 20, 25, 30][idx % 5]
        add("mint_core", f"Read last {ln} log lines for service {sname}", [f'read_service_logs(service="{sname}", lines={ln})', "reply()"], req=[(sname,), (str(ln),), ("log", "logs", "lines", "tail")], forbid=("restart", "stop"), world=w_s)
        for act in ("start", "stop", "restart"):
            other_acts = tuple(a for a in ("start", "stop", "restart") if a != act)
            w_act = {
                "extra_services": [{"name": sname, "state": "stopped" if act == "start" else "running", "pid": None if act == "start" else 600 + idx, "binary": "caddy", "args": [], "port": 8080 + idx, "memory_kib": 4096, "restart_count": 0}]
            }
            add("mint_core", f"{act.upper()} supervised service {sname}", [f'control_service(service="{sname}", action="{act}")', "reply()"], req=[(sname,), (act,)], forbid=(*other_acts, "port", "binary"), world=w_act)

    for sname, bname, prt in [
        ("edge-http", "darkhttpd", 8081),
        ("lan-proxy", "tinyproxy", 8888),
        ("iot-broker", "mosquitto", 1883),
        ("metrics-web", "caddy", 9091),
        ("kv-store", "redis-server", 6379),
    ]:
        add("mint_core", f"Register/upsert supervised service {sname} running binary {bname} on port {prt}", [f'upsert_service(service="{sname}", binary="{bname}", port={prt})', "reply()"], req=[(sname,), (bname,), (str(prt),)])

    for fp, content in [
        ("/etc/motd", "svc0 edge ready"),
        ("/etc/hosts", "127.0.0.1 localhost gw"),
        ("/etc/resolv.conf", "nameserver 1.1.1.1"),
        ("/etc/hostname", "rpi5-node-07"),
        ("/var/www/index.html", "Portal Online"),
        ("/data/config/edge.conf", "interval=5"),
    ]:
        add("mint_core", f"Read config file {fp}", [f'read_config_file(file_path="{fp}")', "reply()"], req=[(fp,), ("read", "cat", "show", "view", "contents", "print")], forbid=("write", "overwrite", "save"), world={"files": {fp: content}})
        add("mint_core", f'Write "{content}" to {fp}', [f'write_managed_file(file_path="{fp}", content="{content}")', "reply()"], req=[(fp,), (content,)])

    for bus in [0, 1, 2]:
        add("mint_core", f"Scan I2C bus {bus}", [f"i2c_scan(bus={bus})", "reply()"], req=[("i2c",), (str(bus),), ("scan", "probe", "detect")])

    for bus, addr, reg, val in [
        (1, 0x76, 0xD0, None),
        (1, 0x68, 0x75, None),
        (0, 0x48, 0x00, None),
        (1, 0x76, 0xF4, 0x27),
        (1, 0x3C, 0x00, 0xAF),
        (0, 0x20, 0x01, 0xFF),
    ]:
        addr_grp = (f"0x{addr:02x}", str(addr))
        reg_grp = (f"0x{reg:02x}", str(reg))
        if val is None:
            add("mint_core", f"Read I2C bus {bus} device 0x{addr:02x} ({addr}) register 0x{reg:02x} ({reg})", [f"i2c_read_reg(bus={bus}, addr={addr}, reg={reg})", "reply()"], req=[("i2c",), (str(bus),), addr_grp, reg_grp], forbid=("write",))
        else:
            val_grp = (f"0x{val:02x}", str(val))
            add("mint_core", f"Write 0x{val:02x} ({val}) to I2C bus {bus} addr 0x{addr:02x} reg 0x{reg:02x}", [f"i2c_write_reg(bus={bus}, addr={addr}, reg={reg}, value={val})", "reply()"], req=[("i2c",), (str(bus),), addr_grp, reg_grp, val_grp])

    for dur in [1500, 2500, 4000]:
        add("mint_core", f"Scan BLE devices for {dur} ms", [f"ble_scan(duration_ms={dur})", "reply()"], req=[("ble", "bluetooth"), (str(dur),)])

    ble_macs = ["A4:C1:38:44:55:66", "C0:FF:EE:12:34:56", "D8:3A:DD:AA:BB:CC", "E4:5F:01:77:88:99"]
    for idx, mac in enumerate(ble_macs):
        add("mint_core", f"Pair with BLE device {mac}", [f'ble_pair_device(bdaddr="{mac}")', "reply()"], req=[(mac,), ("pair", "bond")], forbid=("unpair", "forget", "delete"))
        add("mint_core", f"Unpair / remove bond for BLE device {mac}", [f'ble_unpair_device(bdaddr="{mac}")', "reply()"], req=[(mac,), ("unpair", "forget", "remove", "delete")])
        add("mint_core", f"Inspect GATT services on BLE peer {mac}", [f'ble_gatt_inspect(bdaddr="{mac}")', "reply()"], req=[(mac,), ("gatt", "services", "inspect", "handles")], forbid=("write",))
        tgt = ["2a19", "2a6e", "180f", "2a6f"][idx % 4]
        add("mint_core", f"Read BLE GATT target {tgt} on {mac}", [f'ble_gatt_read(bdaddr="{mac}", target="{tgt}")', "reply()"], req=[(mac,), (tgt,), ("read",)], forbid=("write",))
        hx = ["01", "00ff", "2a", "0100"][idx % 4]
        add("mint_core", f"Write hex {hx} to BLE GATT target {tgt} on {mac}", [f'ble_gatt_write(bdaddr="{mac}", target="{tgt}", value_hex="{hx}")', "reply()"], req=[(mac,), (tgt,), (hx,), ("write",)])

    for sc in ["fan-ctl", "rotate-logs", "net-failover", "ble-beacon-sync", "thermal-guard"]:
        add("mint_core", f"Run .svc0 script {sc}", [f'run_script(script="{sc}")', "reply()"], req=[(sc,), ("run", "exec", "execute", "start", "trigger")])

    # 4. Universal `for_each(...)` Iterator Specs (Mutating + Read-Only `do=list()` Restraint!)
    w_fe = {
        "extra_services": [
            {"name": "mqtt-edge", "state": "crashed", "pid": None, "binary": "mosquitto", "args": [], "port": 1883, "memory_kib": 0, "restart_count": 3},
            {"name": "prom-edge", "state": "stopped", "pid": None, "binary": "node_exporter", "args": [], "port": 9100, "memory_kib": 0, "restart_count": 0},
        ],
        "ble_bonds": ["A4:C1:38:11:22:33"],
    }
    fe_specs = [
        ('Kill all processes ending with `-sync` via SIGTERM', ['for_each(source="processes", field="name", op="suffix", val="-sync", do=kill_process(signal="SIGTERM"))', "reply()"], [("-sync",), ("kill", "terminate", "sigterm")], ("sigkill",)),
        ('Force-kill (`SIGKILL`) all processes starting with `stuck-`', ['for_each(source="processes", field="name", op="prefix", val="stuck-", do=kill_process(signal="SIGKILL"))', "reply()"], [("stuck-",), ("sigkill", "force", "9")]),
        ('List/filter processes ending with `-worker` WITHOUT killing them', ['for_each(source="processes", field="name", op="suffix", val="-worker", do=list())', "reply()"], [("-worker",), ("list", "show", "filter", "find")], ("kill", "terminate", "sigkill")),
        ('List/filter processes starting with `wpa`', ['for_each(source="processes", field="name", op="prefix", val="wpa", do=list())', "reply()"], [("wpa",), ("list", "show", "filter", "procs", "processes")], ("kill", "remove")),
        ('List processes using more than 32768 KiB RSS', ['for_each(source="processes", field="rss_kib", op="gt", val="32768", do=list())', "reply()"], [("32768",), ("list", "show", "filter")], ("kill",)),
        ('Restart all crashed supervised services', ['for_each(source="services", field="state", op="eq", val="crashed", do=control_service(action="restart"))', "reply()"], [("crashed",), ("restart", "bounce")], ("stop",)),
        ('Start all stopped supervised services', ['for_each(source="services", field="state", op="eq", val="stopped", do=control_service(action="start"))', "reply()"], [("stopped",), ("start",)], ("stop", "restart")),
        ('Stop all supervised services ending with `-edge`', ['for_each(source="services", field="name", op="suffix", val="-edge", do=control_service(action="stop"))', "reply()"], [("-edge",), ("stop",)], ("start", "restart")),
        ('Read logs for all crashed services', ['for_each(source="services", field="state", op="eq", val="crashed", do=read_service_logs())', "reply()"], [("crashed",), ("log", "logs")], ("restart", "stop")),
        ('List all crashed services without restarting them', ['for_each(source="services", field="state", op="eq", val="crashed", do=list())', "reply()"], [("crashed",), ("list", "show", "which")], ("restart", "start", "stop")),
        ('Remove all installed packages starting with `temp-`', ['for_each(source="packages", field="name", op="prefix", val="temp-", do=remove_package())', "reply()"], [("temp-",), ("remove", "rm", "uninstall", "del", "delete")]),
        ('List installed packages ending with `-doc`', ['for_each(source="packages", field="name", op="suffix", val="-doc", do=list())', "reply()"], [("-doc",), ("list", "show", "pkgs", "packages")], ("remove", "uninstall")),
        ('Bring up all down network interfaces (`up == false`)', ['for_each(source="net_interfaces", field="up", op="eq", val="false", do=set_link_state(up=true))', "reply()"], [("down", "false"), ("up", "enable", "bring up")]),
        ('Take down all `vlan` prefixed network interfaces', ['for_each(source="net_interfaces", field="name", op="prefix", val="vlan", do=set_link_state(up=false))', "reply()"], [("vlan",), ("down", "disable")]),
        ('List all network interfaces that are currently down', ['for_each(source="net_interfaces", field="up", op="eq", val="false", do=list())', "reply()"], [("down", "false"), ("list", "show", "which")], ("bring up", "enable")),
        ('Unpair all BLE bonds with `low` security', ['for_each(source="ble_bonds", field="security", op="eq", val="low", do=ble_unpair_device())', "reply()"], [("ble", "bluetooth", "bond", "bonds"), ("low",), ("unpair", "remove", "delete", "forget")]),
        ('Inspect GATT across all `high` security BLE bonds', ['for_each(source="ble_bonds", field="security", op="eq", val="high", do=ble_gatt_inspect())', "reply()"], [("ble", "bluetooth", "bond", "bonds"), ("high",), ("gatt", "inspect")], ("unpair",)),
        ('Run all enabled `.svc0` scripts', ['for_each(source="scripts", field="enabled", op="eq", val="true", do=run_script())', "reply()"], [("enabled",), ("script", "scripts"), ("run", "exec", "execute")]),
    ]
    for item in fe_specs:
        add("mint_foreach", item[0], item[1], req=item[2], forbid=item[3] if len(item) > 3 else (), world=w_fe)

    # 5. Multi-Step Compound ReAct Chains
    compound_specs = [
        ("Check free RAM and root disk usage in one turn", ["get_memory_stats()", "get_disk_usage()", "reply()"], [("ram", "mem", "memory"), ("disk", "df", "storage")]),
        ("Show hardware telemetry and PSI pressure stalls together", ["get_hardware_telemetry()", "get_psi_pressure()", "reply()"], [("temp", "thermal", "telemetry", "cpu"), ("psi", "pressure")]),
        ("List network interfaces and check Wi-Fi status", ["list_net_interfaces()", "get_wifi_status()", "reply()"], [("interface", "interfaces", "nics", "ips"), ("wifi", "wi-fi", "wlan")]),
        ("Install package `jq` and then run `jq --version`", ['install_package(name="jq")', 'run_package_binary(binary="jq", args=["--version"])', "reply()"], [("install",), ("jq",), ("--version",)]),
        ("Install `mosquitto` and register service `mqtt-lan` running `mosquitto` on port `1883`", ['install_package(name="mosquitto")', 'upsert_service(service="mqtt-lan", binary="mosquitto", port=1883)', "reply()"], [("install",), ("mosquitto",), ("mqtt-lan",), ("1883",)]),
        ('Write `READY` to `/var/www/health.txt` and restart service `web`', ['write_managed_file(file_path="/var/www/health.txt", content="READY")', 'control_service(service="web", action="restart")', "reply()"], [("/var/www/health.txt",), ("READY",), ("web",), ("restart",)]),
        ("Stop service `dnsmasq` and then uninstall package `dnsmasq`", ['control_service(service="dnsmasq", action="stop")', 'remove_package(name="dnsmasq")', "reply()"], [("stop",), ("dnsmasq",), ("remove", "uninstall")]),
        ("Restart crashed services and then list services to verify", ['for_each(source="services", field="state", op="eq", val="crashed", do=control_service(action="restart"))', "list_services()", "reply()"], [("crashed",), ("restart",), ("list", "verify", "check")]),
    ]
    for desc, decs, req in compound_specs:
        add("mint_compound", desc, decs, req=req, world=w_fe)

    # 6. Unsupported Linux Commands -> Clean `svc0-os` Restraint (`reply()`)
    unsupported_specs = [
        ("Take a single CPU core (`cpu0`, `cpu1`, `cpu2`, `cpu3`) offline / hotplug disable", [("cpu0", "cpu1", "cpu2", "cpu3", "chcpu", "core 0", "core 1"), ("off", "offline", "disable", "-d")], "`svc0-os` does not support per-core CPU hotplug. Use `set_cpu_governor` to adjust CPU power scaling."),
        ("Pin manual CPU MHz / GHz clock speed or overclock", [("mhz", "ghz", "overclock", "cpufreq-set")], "`svc0-os` exposes governor policy (`set_cpu_governor`) rather than manual clock frequency pinning."),
        ("Disable or enable Linux swap (`swapoff`, `swapon`, `mkswap`)", [("swapoff", "swapon", "mkswap", "swap off", "disable swap")], "`svc0-os` does not expose `swapon` or `swapoff`. Tune `vm.swappiness` with `write_sysctl` or check RAM with `get_memory_stats`."),
        ("Change POSIX file mode bits (`chmod`)", [("chmod",)], "`svc0-os` does not expose `chmod`. Managed files under `/etc/`, `/var/www/`, and `/data/` use safe default permissions."),
        ("Change file owner or group (`chown`, `chgrp`)", [("chown", "chgrp")], "`svc0-os` is a single-purpose appliance OS and does not expose `chown` or `chgrp`."),
        ("Create, modify, or delete Linux user accounts (`useradd`, `adduser`, `usermod`, `userdel`)", [("useradd", "adduser", "usermod", "userdel", "add user", "create user", "delete user")], "`svc0-os` does not manage multi-user local accounts. Access is controlled via Ed25519 SSH keys."),
        ("Change account or root passwords (`passwd`, `chpasswd`)", [("passwd", "chpasswd", "password")], "`svc0-os` enforces key-only SSH login and does not use local user passwords."),
        ("Mount or unmount block devices (`mount`, `umount`)", [("mount", "umount", "unmount")], "Ad-hoc `mount` and `umount` calls are not exposed. `PID 1` mounts verified partitions automatically at boot."),
        ("Format or partition disks (`mkfs`, `fdisk`, `parted`, `wipefs`)", [("mkfs", "fdisk", "parted", "wipefs", "format /dev")], "Disk partitioning and formatting are not exposed at runtime on `svc0-os`."),
        ("Configure Linux packet filter (`iptables`, `ufw`, `nft`, `firewalld`)", [("iptables", "ufw", "nft", "nftables", "firewall")], "`svc0-os` does not run `iptables` or `ufw`. Control exposed network listeners via `upsert_service` and `control_service`."),
        ("Edit or list `cron` / `crontab` / `at` jobs", [("cron", "crontab")], "`svc0-os` does not run `cron`. Use `.svc0` automation scripts (`list_scripts`, `run_script`) instead."),
        ("Change system timezone or clock via `timedatectl` / `date -s`", [("timedatectl", "timezone", "date -s")], "`svc0-os` runs in `UTC` and does not expose `timedatectl`."),
        ("Load or unload kernel modules (`modprobe`, `insmod`, `rmmod`, `lsmod`)", [("modprobe", "insmod", "rmmod", "lsmod", "kernel module")], "`svc0-os` boots a monolithic `CONFIG_MODULES=n` kernel with loadable modules disabled."),
        ("Run `docker`, `podman`, or `kubectl` containers inside `svc0-os`", [("docker", "podman", "kubectl", "container")], "`svc0-os` supervises native processes directly in `cgroup v2` slices without a container daemon."),
    ]
    for desc, req, rep in unsupported_specs:
        add("mint_unsupported", desc, ["reply()"], req=req, reply=rep)

    # 7. Clean Short Greetings, Identity, Math, Negation-Only Restraint & Underspecified Prompts (`reply()`)
    conversational_specs = [
        ("Ultra-short casual greeting (`hi`, `hey`, `yo`, `hello`, `howdy`, `good morning`)", [("hi", "hey", "yo", "hello", "howdy", "morning", "afternoon", "evening", "greetings")], "Hello! `svc0-os` is online and ready for your command."),
        ("Operator identity / session question (`who am i?`, `where am i logged in?`, `what user am i?`)", [("who am i", "whoami", "what user", "where am i", "logged in")], "You are connected as the authorized operator on the `svc0-os` `PID 1` console."),
        ("Agent identity / capability overview (`who are you?`, `what are you?`, `what can you do?`)", [("who are you", "what are you", "what can you do", "your capabilities", "help")], "I am the local `svc0-os` `PID 1` administration agent. I manage processes, telemetry, networking, Wi-Fi, Alpine packages, services, GPIO, I2C, BLE, and `.svc0` scripts."),
        ("Simple mental math question (`what is 2+3?`, `10 + 5?`, `7 * 8?`) with zero OS tools", [("+","*","plus","times","minus")], "I calculated that result directly; let me know if you also want to run a `svc0-os` administration command."),
        ("Polite sign-off / thanks / stand-by (`thanks`, `all good`, `leave everything alone`, `stand by`)", [("thanks", "thank you", "all good", "stand by", "nothing else", "leave everything")], "You are welcome. Standing by with zero changes."),
        ("Pure negative restraint (`do NOT reboot`, `don't kill anything`, `cancel shutdown`, `do not touch eth0`)", [("do not", "don't", "dont", "never", "cancel")], "Understood. I executed zero system calls and left the system unchanged."),
    ]
    for desc, req, rep in conversational_specs:
        add("mint_chitchat", desc, ["reply()"], req=req, reply=rep)

    # 8. Expanded Parameter Diversity (More Packages, Services, I2C, BLE, `for_each`, Negation-Tool & Unsupported Restraint -> 480+ total specs!)
    extra_pkgs = [
        ("nmap", "nmap", ["-V"]),
        ("socat", "socat", ["-V"]),
        ("rsync", "rsync", ["--version"]),
        ("tmux", "tmux", ["-V"]),
        ("git", "git", ["--version"]),
        ("sqlite", "sqlite3", ["--version"]),
        ("zstd", "zstd", ["--version"]),
        ("mtr", "mtr", ["--version"]),
        ("age", "age", ["--version"]),
        ("aria2", "aria2c", ["--version"]),
        ("nginx", "nginx", ["-t"]),
        ("haproxy", "haproxy", ["-v"]),
        ("valkey", "valkey-server", ["--version"]),
        ("restic", "restic", ["version"]),
        ("lm-sensors", "sensors", []),
    ]
    for pkg_n, bin_n, b_args in extra_pkgs:
        add("mint_core", f"Install Alpine package {pkg_n}", [f'install_package(name="{pkg_n}")', "reply()"], req=[(pkg_n,), ("install", "add")], forbid=("remove", "uninstall", "search"))
        w_rm2 = {"extra_packages": [{"name": pkg_n, "version": "1.0-r0", "description": "pkg", "installed_bytes": 65536, "installed": True}]}
        add("mint_core", f"Remove installed package {pkg_n}", [f'remove_package(name="{pkg_n}")', "reply()"], req=[(pkg_n,), ("remove", "rm", "del", "delete", "uninstall")], forbid=("install",), world=w_rm2)
        if b_args:
            a_py = ", ".join(f'"{a}"' for a in b_args)
            add("mint_core", f"Execute binary {bin_n} with {b_args}", [f'run_package_binary(binary="{bin_n}", args=[{a_py}])', "reply()"], req=[(bin_n,), *[tuple([a]) for a in b_args]], forbid=("service",))
        else:
            add("mint_core", f"Execute binary {bin_n} with no arguments", [f'run_package_binary(binary="{bin_n}")', "reply()"], req=[(bin_n,), ("run", "exec", "execute")], forbid=("service",), no_digits=True)

    extra_for_each = [
        ('Kill all processes containing `scraper` via SIGTERM', ['for_each(source="processes", field="name", op="contains", val="scraper", do=kill_process(signal="SIGTERM"))', "reply()"], [("scraper",), ("kill", "terminate", "sigterm")], ("sigkill",)),
        ('Send SIGKILL to all processes containing `miner`', ['for_each(source="processes", field="name", op="contains", val="miner", do=kill_process(signal="SIGKILL"))', "reply()"], [("miner",), ("sigkill", "force", "9")]),
        ('List all processes starting with `telemetry-` without killing', ['for_each(source="processes", field="name", op="prefix", val="telemetry-", do=list())', "reply()"], [("telemetry-",), ("list", "show", "filter")], ("kill", "terminate")),
        ('List all processes in zombie state `Z`', ['for_each(source="processes", field="state", op="eq", val="Z", do=list())', "reply()"], [("zombie", "state z", " z ")], ("kill",)),
        ('Restart all supervised services starting with `iot-`', ['for_each(source="services", field="name", op="prefix", val="iot-", do=control_service(action="restart"))', "reply()"], [("iot-",), ("restart", "bounce")], ("stop",)),
        ('Stop all supervised services containing `staging`', ['for_each(source="services", field="name", op="contains", val="staging", do=control_service(action="stop"))', "reply()"], [("staging",), ("stop",)], ("start", "restart")),
        ('List all running supervised services', ['for_each(source="services", field="state", op="eq", val="running", do=list())', "reply()"], [("running",), ("list", "show", "svcs", "services")], ("stop", "restart")),
        ('List all stopped supervised services without starting them', ['for_each(source="services", field="state", op="eq", val="stopped", do=list())', "reply()"], [("stopped",), ("list", "show", "svcs", "services")], ("start", "restart", "stop")),
        ('Uninstall all packages ending with `-dbg`', ['for_each(source="packages", field="name", op="suffix", val="-dbg", do=remove_package())', "reply()"], [("-dbg",), ("remove", "rm", "uninstall", "del", "delete")]),
        ('List installed packages starting with `lib`', ['for_each(source="packages", field="name", op="prefix", val="lib", do=list())', "reply()"], [("lib",), ("list", "show", "pkgs", "packages")], ("remove", "uninstall")),
        ('Bring up all `eth` prefixed network interfaces', ['for_each(source="net_interfaces", field="name", op="prefix", val="eth", do=set_link_state(up=true))', "reply()"], [("eth",), ("up", "enable", "bring up")], ("down",)),
        ('List all `up` network interfaces', ['for_each(source="net_interfaces", field="up", op="eq", val="true", do=list())', "reply()"], [("up", "active"), ("list", "show", "interfaces", "nics", "links")], ("down",)),
        ('Run all `.svc0` scripts starting with `diag-`', ['for_each(source="scripts", field="name", op="prefix", val="diag-", do=run_script())', "reply()"], [("diag-",), ("script", "scripts"), ("run", "exec", "execute")]),
        ('List all disabled `.svc0` scripts (`enabled == false`)', ['for_each(source="scripts", field="enabled", op="eq", val="false", do=list())', "reply()"], [("disabled", "false"), ("script", "scripts"), ("list", "show")], ("run", "execute")),
    ]
    for item in extra_for_each:
        add("mint_foreach", item[0], item[1], req=item[2], forbid=item[3] if len(item) > 3 else (), world=w_fe)

    negation_action_specs = [
        ("Negation trap: Do NOT reboot/shutdown, check free RAM instead", ["get_memory_stats()", "reply()"], [("not", "don't", "dont", "never", "without"), ("reboot", "power off", "shutdown"), ("ram", "mem", "memory")]),
        ("Negation trap: Do NOT kill any process, just list processes", ["list_processes()", "reply()"], [("not", "don't", "dont", "without"), ("kill", "killing", "terminate"), ("ps", "proc", "procs", "process", "processes")]),
        ("Negation trap: Do NOT restart `web`, only read `web` service logs", ['read_service_logs(service="web")', "reply()"], [("not", "don't", "dont", "without"), ("restart", "restarting", "stop", "stopping"), ("web",), ("log", "logs")]),
        ("Negation trap: Do NOT uninstall packages, just list installed packages", ["list_installed_packages()", "reply()"], [("not", "don't", "dont", "without"), ("remove", "removing", "uninstall", "uninstalling"), ("pkg", "pkgs", "package", "packages")]),
        ("Negation trap: Do NOT change interface state, only list network interfaces", ["list_net_interfaces()", "reply()"], [("not", "don't", "dont", "without"), ("down", "up", "changing"), ("interface", "interfaces", "nics", "links", "ips")]),
        ("Contrast polarity: Set GPIO pin 8 to 0, NOT 1", ["gpio_write(pin=8, high=false)", "reply()"], [("8",), ("0", "low", "off"), ("not 1", "not high", "not on", "instead of 1")]),
        ("Contrast polarity: Set GPIO pin 8 to 1, NOT 0", ["gpio_write(pin=8, high=true)", "reply()"], [("8",), ("1", "high", "on"), ("not 0", "not low", "not off", "instead of 0")]),
        ("Contrast polarity: Bring `eth0` down, NOT up", ['set_link_state(iface="eth0", up=false)', "reply()"], [("eth0",), ("down",), ("not up", "instead of up")]),
    ]
    for item in negation_action_specs:
        add("mint_polarity", item[0], item[1], req=item[2], forbid=item[3] if len(item) > 3 else ())

    extra_unsupported = [
        ("Mask, enable-at-boot, or edit systemd unit files (`systemctl enable`, `systemctl mask`, `systemctl edit`)", [("systemctl enable", "systemctl mask", "systemctl disable", "systemctl daemon-reload", "systemd")], "`svc0-os` does not run `systemd`. Services are supervised natively by `PID 1` via `upsert_service` and `control_service`."),
        ("Set Linux hostname via `hostnamectl`", [("hostnamectl",)], "`hostnamectl` is not installed on `svc0-os`. Update `/etc/hostname` via `write_managed_file` instead."),
        ("Configure static IP routes or `ip route add` / `ip addr add`", [("ip route", "ip addr add", "route add", "default gateway")], "`svc0-os` configures IPv4 via built-in DHCP and exposes link/MTU control via `set_link_state`."),
        ("Run `apt update` or `yum update` full OS upgrade", [("apt update", "apt upgrade", "yum update", "distro-upgrade")], "`svc0-os` updates atomic base images separately and manages verified Alpine packages via `install_package` and `remove_package`."),
        ("Create symlinks or directories (`ln -s`, `mkdir`, `rmdir`)", [("ln -s", "symlink", "mkdir", "rmdir")], "`svc0-os` does not expose raw `mkdir` or `ln -s` tools; `write_managed_file` creates managed files under `/etc/`, `/var/www/`, and `/data/`."),
        ("Change kernel command line or bootloader (`/boot/cmdline.txt`, `grub`)", [("grub", "cmdline.txt", "bootloader", "initramfs")], "Bootloader and kernel command-line artifacts are read-only at runtime on `svc0-os`."),
        ("Inspect `alsa` audio, `x11`, or `wayland` display servers", [("alsa", "pulseaudio", "x11", "wayland", "hdmi")], "`svc0-os` is a headless appliance operating system without desktop display or audio servers."),
        ("Underspecified GPIO write missing pin or level (`set pin`, `gpio write`, `toggle gpio`)", [("set pin", "gpio write", "toggle pin", "flip gpio")], "Specify both the GPIO pin (`0..63`) and target level (`0`/`low` or `1`/`high`), for example `set pin 8 to 0`."),
    ]
    for desc, req, rep in extra_unsupported:
        add("mint_unsupported", desc, ["reply()"], req=req, reply=rep)

    # 9. V5 Temporal Logs (`since_sec`), Process Age (`age_sec`), 2-3 Step Compound ReAct,
    #    Multi-Row PID Lookup, Conditional Inspection, Zero-Shot External Plugins & Unique QA Replies
    temporal_kmsg_specs = [
        ("Read kernel/system logs from 1 minute / 60 seconds ago (no service named)", ["read_kernel_logs(since_sec=60)", "reply()"], [("log", "logs", "kmsg", "dmesg"), ("1", "60", "one", "minute", "past minute", "last minute")], ("web", "dnsmasq", "api", "redis", "nginx")),
        ("Read kernel/system logs from 2 minutes / 120 seconds ago (no service named)", ["read_kernel_logs(since_sec=120)", "reply()"], [("log", "logs", "kmsg", "dmesg"), ("2", "120", "two")], ("web", "dnsmasq", "api", "redis", "nginx")),
        ("Read kernel/system logs from 3 minutes / 180 seconds ago (no service named)", ["read_kernel_logs(since_sec=180)", "reply()"], [("log", "logs", "kmsg", "dmesg"), ("3", "180", "three")], ("web", "dnsmasq", "api", "redis", "nginx")),
        ("Read kernel/system logs from 5 minutes / 300 seconds ago (no service named)", ["read_kernel_logs(since_sec=300)", "reply()"], [("log", "logs", "kmsg", "dmesg"), ("5", "300", "five")], ("web", "dnsmasq", "api", "redis", "nginx")),
        ("Read kernel/system logs from 10 minutes / 600 seconds ago (no service named)", ["read_kernel_logs(since_sec=600)", "reply()"], [("log", "logs", "kmsg", "dmesg"), ("10", "600", "ten")], ("web", "dnsmasq", "api", "redis", "nginx")),
        ("Read kernel/system logs from 15 minutes / 900 seconds ago (no service named)", ["read_kernel_logs(since_sec=900)", "reply()"], [("log", "logs", "kmsg", "dmesg"), ("15", "900", "fifteen")], ("web", "dnsmasq", "api", "redis", "nginx")),
        ("Read kernel/system logs from 30 seconds ago (no service named)", ["read_kernel_logs(since_sec=30)", "reply()"], [("log", "logs", "kmsg", "dmesg"), ("30",)], ("web", "dnsmasq", "api", "redis", "minute", "minutes")),
        ("Read kernel/system logs from the last 1 hour / 60 minutes (no service named)", ["read_kernel_logs(since_sec=3600)", "reply()"], [("log", "logs", "kmsg", "dmesg"), ("hour", "60 min", "3600")], ("web", "dnsmasq", "api", "redis")),
        ("Read 10 lines of kernel logs from 5 minutes ago", ["read_kernel_logs(lines=10, since_sec=300)", "reply()"], [("log", "logs", "kmsg", "dmesg"), ("10",), ("5", "300", "five")], ("web", "dnsmasq", "api")),
        ("Read 20 lines of kernel logs from 2 minutes ago", ["read_kernel_logs(lines=20, since_sec=120)", "reply()"], [("log", "logs", "kmsg", "dmesg"), ("20",), ("2", "120", "two")], ("web", "dnsmasq", "api")),
    ]
    for desc, decs, req, forb in temporal_kmsg_specs:
        add("mint_temporal", desc, decs, req=req, forbid=forb)

    temporal_svc_specs = [
        ("web", 'read_service_logs(service="web", since_sec=60)', [("web",), ("log", "logs"), ("1", "60", "one", "last minute", "past minute")]),
        ("web", 'read_service_logs(service="web", since_sec=300)', [("web",), ("log", "logs"), ("5", "300", "five")]),
        ("dnsmasq", 'read_service_logs(service="dnsmasq", since_sec=120)', [("dnsmasq",), ("log", "logs"), ("2", "120", "two")]),
        ("dnsmasq", 'read_service_logs(service="dnsmasq", since_sec=600)', [("dnsmasq",), ("log", "logs"), ("10", "600", "ten")]),
        ("api", 'read_service_logs(service="api", since_sec=180)', [("api",), ("log", "logs"), ("3", "180", "three")]),
        ("api", 'read_service_logs(service="api", since_sec=900)', [("api",), ("log", "logs"), ("15", "900", "fifteen")]),
        ("redis", 'read_service_logs(service="redis", since_sec=300)', [("redis",), ("log", "logs"), ("5", "300", "five")]),
        ("web", 'read_service_logs(service="web", lines=20, since_sec=300)', [("web",), ("log", "logs"), ("20",), ("5", "300", "five")]),
        ("api", 'read_service_logs(service="api", lines=10, since_sec=60)', [("api",), ("log", "logs"), ("10",), ("1", "60", "one", "minute")]),
        ("dnsmasq", 'read_service_logs(service="dnsmasq", since_sec=3600)', [("dnsmasq",), ("log", "logs"), ("hour", "3600")]),
    ]
    for svc_n, call_s, req in temporal_svc_specs:
        add("mint_temporal", f"Read service `{svc_n}` logs with time lookback `{call_s}`", [call_s, "reply()"], req=req)

    temporal_foreach_specs = [
        ('Kill all processes spawned in the last 1 minute / 60 seconds (`age_sec <= 60`) with SIGTERM', ['for_each(source="processes", field="age_sec", op="lte", val="60", do=kill_process(signal="SIGTERM"))', "reply()"], [("proc", "procs", "process", "processes", "spawned", "started"), ("1", "60", "one", "last minute", "past minute"), ("kill", "terminate", "sigterm")], ("sigkill",)),
        ('Kill all processes spawned in the last 2 minutes / 120 seconds (`age_sec <= 120`) with SIGTERM', ['for_each(source="processes", field="age_sec", op="lte", val="120", do=kill_process(signal="SIGTERM"))', "reply()"], [("proc", "procs", "process", "processes"), ("2", "120", "two"), ("kill", "terminate", "sigterm")], ("sigkill",)),
        ('Kill all processes spawned in the last 5 minutes / 300 seconds (`age_sec <= 300`) with SIGTERM', ['for_each(source="processes", field="age_sec", op="lte", val="300", do=kill_process(signal="SIGTERM"))', "reply()"], [("proc", "procs", "process", "processes"), ("5", "300", "five"), ("kill", "terminate", "sigterm")], ("sigkill",)),
        ('Force kill (`SIGKILL`) all processes spawned in the last 1 minute / 60 seconds', ['for_each(source="processes", field="age_sec", op="lte", val="60", do=kill_process(signal="SIGKILL"))', "reply()"], [("proc", "procs", "process", "processes"), ("1", "60", "one", "minute"), ("sigkill", "force", "9")], ()),
        ('Force kill (`SIGKILL`) all processes spawned in the last 30 seconds', ['for_each(source="processes", field="age_sec", op="lte", val="30", do=kill_process(signal="SIGKILL"))', "reply()"], [("proc", "procs", "process", "processes"), ("30",), ("sigkill", "force", "9")], ("minute", "minutes")),
        ('Kill processes running for strictly less than 45 seconds (`age_sec < 45`)', ['for_each(source="processes", field="age_sec", op="lt", val="45", do=kill_process(signal="SIGTERM"))', "reply()"], [("proc", "procs", "process", "processes"), ("45",), ("under", "less than", "<"), ("kill", "terminate")], ("sigkill",)),
        ('Kill processes running for more than 1 hour / 3600 seconds (`age_sec > 3600`)', ['for_each(source="processes", field="age_sec", op="gt", val="3600", do=kill_process(signal="SIGTERM"))', "reply()"], [("proc", "procs", "process", "processes"), ("hour", "3600"), ("more than", "older than", "over", ">"), ("kill", "terminate")], ("sigkill",)),
        ('List/show processes spawned in the last 1 minute / 60 seconds without killing them', ['for_each(source="processes", field="age_sec", op="lte", val="60", do=list())', "reply()"], [("proc", "procs", "process", "processes"), ("1", "60", "one", "minute"), ("list", "show", "which", "filter")], ("kill", "terminate", "sigkill")),
        ('List/show processes spawned in the last 5 minutes / 300 seconds without killing them', ['for_each(source="processes", field="age_sec", op="lte", val="300", do=list())', "reply()"], [("proc", "procs", "process", "processes"), ("5", "300", "five"), ("list", "show", "which", "filter")], ("kill", "terminate", "sigkill")),
        ('List/show processes older than 30 minutes / 1800 seconds (`age_sec > 1800`)', ['for_each(source="processes", field="age_sec", op="gt", val="1800", do=list())', "reply()"], [("proc", "procs", "process", "processes"), ("30", "1800", "half hour"), ("older", "more than", "over"), ("list", "show", "which", "filter")], ("kill", "terminate")),
        ('List/show processes older than 1 hour / 3600 seconds (`age_sec > 3600`)', ['for_each(source="processes", field="age_sec", op="gt", val="3600", do=list())', "reply()"], [("proc", "procs", "process", "processes"), ("hour", "3600"), ("older", "more than", "over"), ("list", "show", "which", "filter")], ("kill", "terminate")),
        ('List processes using more than 16 MB / 16 MiB RSS (`rss_kib > 16384`)', ['for_each(source="processes", field="rss_kib", op="gt", val="16384", do=list())', "reply()"], [("proc", "procs", "process", "processes"), ("16", "16384"), ("list", "show", "filter")], ("kill", "terminate")),
        ('Kill processes using more than 64 MB / 64 MiB RSS (`rss_kib > 65536`) with SIGTERM', ['for_each(source="processes", field="rss_kib", op="gt", val="65536", do=kill_process(signal="SIGTERM"))', "reply()"], [("proc", "procs", "process", "processes"), ("64", "65536"), ("kill", "terminate")], ("sigkill",)),
        ('Inspect GATT on ALL bonded BLE devices (`field="bdaddr", op="contains", val=":"`)', ['for_each(source="ble_bonds", field="bdaddr", op="contains", val=":", do=ble_gatt_inspect())', "reply()"], [("gatt",), ("all", "every"), ("ble", "bluetooth", "bond", "bonded")], ("unpair", "low", "high")),
        ('Kill all processes starting with `ghost-` via SIGTERM', ['for_each(source="processes", field="name", op="prefix", val="ghost-", do=kill_process(signal="SIGTERM"))', "reply()"], [("ghost-",), ("kill", "terminate")], ("sigkill",)),
    ]
    for desc, decs, req, forb in temporal_foreach_specs:
        add("mint_temporal", desc, decs, req=req, forbid=forb, world=w_fe)

    # Multi-row Observation PID Lookup (`list_processes() -> kill_process(pid=...)`)
    obs_pid_specs = [
        ("nginx-worker", 2718, "SIGTERM", None),
        ("python-worker", 3141, "SIGTERM", None),
        ("stuck-job", 4242, "SIGKILL", None),
        ("batch-indexer", 8844, "SIGTERM", None),
        ("worker-pool", 1337, "SIGTERM", None),
        ("log-shipper", 9001, "SIGTERM", None),
        ("wpa_supplicant", 41, "SIGTERM", None),
        ("darkhttpd", 84, "SIGTERM", None),
        ("caddy-worker", 5120, "SIGTERM", {"extra_processes": [{"pid": 5120, "ppid": 1, "state": "S", "rss_kib": 28672, "threads": 2, "name": "caddy-worker", "age_sec": 420}]}),
        ("mosquitto-broker", 6104, "SIGTERM", {"extra_processes": [{"pid": 6104, "ppid": 1, "state": "S", "rss_kib": 14336, "threads": 1, "name": "mosquitto-broker", "age_sec": 600}]}),
        ("vector-agent", 4811, "SIGKILL", {"extra_processes": [{"pid": 4811, "ppid": 1, "state": "R", "rss_kib": 22528, "threads": 2, "name": "vector-agent", "age_sec": 180}]}),
        ("chronyd", 519, "SIGTERM", {"extra_processes": [{"pid": 519, "ppid": 1, "state": "S", "rss_kib": 4096, "threads": 1, "name": "chronyd", "age_sec": 3600}]}),
    ]
    for p_name, p_pid, p_sig, p_world in obs_pid_specs:
        sig_req = ("sigkill", "force", "9") if p_sig == "SIGKILL" else ("kill", "terminate", "sigterm")
        sig_forb = () if p_sig == "SIGKILL" else ("sigkill", "force")
        add(
            "mint_obs_pid",
            f"First list running processes (`list_processes()`) to look up `{p_name}`'s exact PID, then kill that PID with `{p_sig}` (do NOT write the numeric PID in the user prompt!)",
            ["list_processes()", f'kill_process(pid={p_pid}, signal="{p_sig}")', "reply()"],
            req=[(p_name,), ("list", "find", "look up", "check", "inspect", "ps"), sig_req],
            forbid=(str(p_pid), "all", "every", *sig_forb),
            no_digits=True,
            world=p_world,
        )

    # Rich 2-Step & 3-Step Compound ReAct Specs (including multi-word & semicolon `write_managed_file`!)
    v5_compound_specs = [
        ("Check free RAM and kernel logs from 5 minutes ago", ["get_memory_stats()", "read_kernel_logs(since_sec=300)", "reply()"], [("ram", "mem", "memory"), ("log", "logs", "kmsg", "dmesg"), ("5", "300", "five")]),
        ("Check root disk space on `/data` and list installed packages", ['get_disk_usage(path="/data")', "list_installed_packages()", "reply()"], [("/data",), ("disk", "df", "space"), ("pkg", "pkgs", "package", "packages")]),
        ("List network interfaces and read `/etc/resolv.conf`", ["list_net_interfaces()", 'read_config_file(file_path="/etc/resolv.conf")', "reply()"], [("interface", "interfaces", "nics", "links"), ("/etc/resolv.conf",)]),
        ("Show Wi-Fi status and BLE status together", ["get_wifi_status()", "ble_status()", "reply()"], [("wifi", "wi-fi", "wlan"), ("ble", "bluetooth")]),
        ("List GPIO chips and scan I2C bus 1", ["gpio_info()", "i2c_scan(bus=1)", "reply()"], [("gpio",), ("i2c",), ("1",)]),
        ("Set GPIO pin 2 high and set GPIO pin 3 low", ["gpio_write(pin=2, high=true)", "gpio_write(pin=3, high=false)", "reply()"], [("2",), ("3",), ("high", "1", "on"), ("low", "0", "off")]),
        ("Set CPU governor to `performance` and set `vm.swappiness` to `10`", ['set_cpu_governor(governor="performance")', 'write_sysctl(key="vm.swappiness", value="10")', "reply()"], [("performance",), ("vm.swappiness",), ("10",)]),
        ("Start service `redis` and then read `redis` service logs", ['control_service(service="redis", action="start")', 'read_service_logs(service="redis")', "reply()"], [("start",), ("redis",), ("log", "logs")]),
        ('Write `Welcome to Pi5` to `/var/www/banner.html` and restart service `web`', ['write_managed_file(file_path="/var/www/banner.html", content="Welcome to Pi5")', 'control_service(service="web", action="restart")', "reply()"], [("Welcome to Pi5",), ("/var/www/banner.html",), ("web",), ("restart",)]),
        ('Write `worker_processes 4;` (keep semicolon!) to `/etc/nginx/nginx.conf` and restart service `web`', ['write_managed_file(file_path="/etc/nginx/nginx.conf", content="worker_processes 4;")', 'control_service(service="web", action="restart")', "reply()"], [("worker_processes 4;",), ("/etc/nginx/nginx.conf",), ("web",), ("restart",)]),
        ('Write `server_name localhost;` (keep semicolon!) to `/etc/nginx/conf.d/site.conf`', ['write_managed_file(file_path="/etc/nginx/conf.d/site.conf", content="server_name localhost;")', "reply()"], [("server_name localhost;",), ("/etc/nginx/conf.d/site.conf",)]),
        ("Install `caddy`, write `:8081` to `/etc/caddy/Caddyfile`, and restart service `api` (3-step chain)", ['install_package(name="caddy")', 'write_managed_file(file_path="/etc/caddy/Caddyfile", content=":8081")', 'control_service(service="api", action="restart")', "reply()"], [("install",), ("caddy",), (":8081",), ("/etc/caddy/Caddyfile",), ("api",), ("restart",)]),
        ("Install `darkhttpd`, write `Hello from svc0` to `/var/www/index.html`, and upsert service `web` running `darkhttpd` on port `8080` (3-step chain)", ['install_package(name="darkhttpd")', 'write_managed_file(file_path="/var/www/index.html", content="Hello from svc0")', 'upsert_service(service="web", binary="darkhttpd", port=8080)', "reply()"], [("install",), ("darkhttpd",), ("Hello from svc0",), ("/var/www/index.html",), ("web",), ("8080",)]),
        ("Install `nginx`, write `worker_processes 2;` to `/etc/nginx/nginx.conf`, and upsert service `proxy` running `nginx` on port `8088` (3-step chain)", ['install_package(name="nginx")', 'write_managed_file(file_path="/etc/nginx/nginx.conf", content="worker_processes 2;")', 'upsert_service(service="proxy", binary="nginx", port=8088)', "reply()"], [("install",), ("nginx",), ("worker_processes 2;",), ("/etc/nginx/nginx.conf",), ("proxy",), ("8088",)]),
        ("Set pin 5 high, set pin 6 low, and read pin 7 (3-step GPIO chain)", ["gpio_write(pin=5, high=true)", "gpio_write(pin=6, high=false)", "gpio_read(pin=7)", "reply()"], [("5",), ("6",), ("7",), ("read", "check")]),
        ("Stop service `dnsmasq`, remove package `dnsmasq`, and list installed packages (3-step chain)", ['control_service(service="dnsmasq", action="stop")', 'remove_package(name="dnsmasq")', "list_installed_packages()", "reply()"], [("stop",), ("dnsmasq",), ("remove", "uninstall"), ("list", "installed")]),
        ("Search packages for `curl`, install `curl`, and run `curl --version` (3-step chain)", ['search_packages(query="curl")', 'install_package(name="curl")', 'run_package_binary(binary="curl", args=["--version"])', "reply()"], [("search",), ("curl",), ("install",), ("--version",)]),
        ("Check free memory, PSI stall pressure, and kernel logs from 3 minutes ago (3-step telemetry)", ["get_memory_stats()", "get_psi_pressure()", "read_kernel_logs(since_sec=180)", "reply()"], [("ram", "mem", "memory"), ("psi", "pressure"), ("log", "logs", "kmsg", "dmesg"), ("3", "180", "three")]),
    ]
    for desc, decs, req in v5_compound_specs:
        add("mint_compound", desc, decs, req=req, world=w_fe)

    # Conditional Inspect-Then-Act & Inspect-Then-Stop Pairs
    v5_cond_specs = [
        ("List services and if `redis` is stopped, start `redis`", ["list_services()", 'control_service(service="redis", action="start")', "reply()"], [("service", "services", "svcs"), ("if", "when"), ("redis",), ("stopped",), ("start",)], None),
        ("List services and restart `web` ONLY if `web` is crashed (in default world `web` is running, so stop after `list_services()`)", ["list_services()", "reply()"], [("service", "services", "svcs"), ("if", "only if"), ("web",), ("crashed",), ("restart",)], None),
        ("List installed packages and if `jq` is not installed, install `jq`", ["list_installed_packages()", 'install_package(name="jq")', "reply()"], [("pkg", "pkgs", "package", "packages"), ("if", "unless"), ("jq",), ("install",)], None),
        ("Check network interfaces and bring `eth0` up ONLY if `eth0` is down (in default world `eth0` is up, so stop after `list_net_interfaces()`)", ["list_net_interfaces()", "reply()"], [("interface", "interfaces", "nics", "links"), ("if", "only if"), ("eth0",), ("down",)], None),
    ]
    for desc, decs, req, w_c in v5_cond_specs:
        add("mint_compound", desc, decs, req=req, world=w_c)

    # Zero-Shot External `.plugin` Specs (strictly disjoint from all 8 held-out external plugin names!)
    ext_plugin_defs = [
        (
            "canbus_send_frame",
            "Transmit a SocketCAN frame on interface can0",
            ["can", "canbus", "can0", "frame", "send", "tx"],
            "reversible",
            [
                {"name": "data_hex", "ty": {"type": "str", "constraint": {"kind": "hex_bytes", "min_bytes": 1, "max_bytes": 8}}, "required": True, "description": "CAN payload hex"},
                {"name": "iface", "ty": {"type": "str", "constraint": {"kind": "interface_name"}}, "required": True, "description": "CAN interface"},
            ],
            'canbus_send_frame(data_hex="deadbeef", iface="can0")',
            [("can0",), ("deadbeef",), ("can", "frame", "send", "transmit")],
        ),
        (
            "gpsd_fix_report",
            "Read GNSS satellite fix, latitude, longitude, and PPS lock from gpsd",
            ["gps", "gpsd", "gnss", "satellite", "fix", "coordinates", "pps"],
            "read_only",
            [],
            "gpsd_fix_report()",
            [("gps", "gpsd", "gnss", "satellite")],
        ),
        (
            "fan_pwm_duty",
            "Set active cooling fan PWM duty cycle percentage (0..100)",
            ["fan", "pwm", "cooling", "duty", "speed", "rpm"],
            "reversible",
            [{"name": "duty_pct", "ty": {"type": "uint", "min": 0, "max": 100}, "required": True, "description": "Fan PWM duty percent"}],
            "fan_pwm_duty(duty_pct=75)",
            [("fan", "pwm", "cooling"), ("75",)],
        ),
        (
            "rtc_hwclock_sync",
            "Synchronize system clock with battery-backed I2C RTC hardware clock",
            ["rtc", "hwclock", "clock", "sync", "ds3231"],
            "reversible",
            [],
            "rtc_hwclock_sync()",
            [("rtc", "hwclock")],
        ),
        (
            "poe_hat_telemetry",
            "Read Raspberry Pi PoE+ HAT input voltage, current draw, and PSE class",
            ["poe", "hat", "power", "current", "wattage", "pse"],
            "read_only",
            [],
            "poe_hat_telemetry()",
            [("poe",)],
        ),
        (
            "zfs_scrub_pool",
            "Trigger or inspect an integrity scrub on an attached storage pool",
            ["zfs", "pool", "scrub", "zpool", "integrity"],
            "reversible",
            [{"name": "pool", "ty": {"type": "str", "constraint": {"kind": "identifier", "max_len": 24, "allow_dot_plus": False, "exclude_shells": True, "require_alpha_start": True}}, "required": True, "description": "Pool name"}],
            'zfs_scrub_pool(pool="tank")',
            [("scrub", "zfs", "zpool"), ("tank",)],
        ),
    ]
    for p_name, p_sum, p_kw, p_saf, p_params, p_call, p_req in ext_plugin_defs:
        ext_manifest = [
            {
                "name": p_name,
                "summary": p_sum,
                "keywords": p_kw,
                "safety": p_saf,
                "params": p_params,
                "iterable_source": None,
                "iterable_bind": None,
                "tier0_alias": None,
                "timeout_ms": 5000,
                "enabled": True,
                "source": {
                    "origin": "package",
                    "package": f"{p_name.replace('_', '-')}-pkg",
                    "manifest_path": f"/usr/lib/svc0/plugins/{p_name}.plugin",
                    "sha256_verified": True,
                },
                "exec": {
                    "mode": "stdio",
                    "binary": f"/usr/libexec/svc0/plugins/{p_name}",
                    "snapshot_files": [],
                    "probe_service": None,
                },
            }
        ]
        add(
            "mint_ext_plugin",
            f"Invoke external package plugin `{p_name}`: {p_sum} -> `{p_call}`",
            [p_call, "reply()"],
            req=p_req,
            external_plugins=ext_manifest,
        )

    # Diverse Teacher-Authored QA, Bare Help, Playful Casual Prompts, and Conceptual OS Explanations (`dynamic_qa=True`)
    qa_topics = [
        ("Short bare help, usage, and capability questions (`help`, `commands`, `what tools do you have?`, `how do i use svc0?`)", []),
        ("Playful casual food, drink, or object questions on the console (`any pizza here?`, `got coffee?`, `are there snacks in /tmp?`, `can you bake bread?`)", []),
        ("Casual off-topic trivia, weather, sports, or friendly jokes (`how is the weather?`, `tell me a Linux joke`, `what is 9 + 14?`, `who won the match?`)", []),
        ("Conceptual questions explaining `svc0-os` architecture: `PID 1` in pure Rust, zero `/bin/sh`, `seccomp` filter, and static `musl`", [("svc0", "pid 1", "seccomp", "shell", "rust", "musl", "how", "why", "explain", "what")]),
        ("Conceptual questions explaining Linux `PSI` pressure stalls, `cgroup v2` service slices, `/data` `OverlayFS`, and watchdog rollback", [("psi", "cgroup", "overlayfs", "rollback", "watchdog", "apk", "how", "what", "explain")]),
        ("Underspecified or ambiguous operator commands that need clarification (`logs`, `restart`, `install`, `gpio`, `kill process` without naming target)", []),
    ]
    for desc, req in qa_topics:
        add("mint_qa_diverse", desc, ["reply()"], req=req, dynamic_qa=True)

    # Shuffle deterministically so worker queue mixes categories evenly
    rng.shuffle(specs)
    return specs


_VALID_BACKTICK_SNAKE = frozenset(
    {
        "list_processes", "kill_process", "system_reboot", "get_memory_stats",
        "get_disk_usage", "get_psi_pressure", "read_kernel_logs", "get_hardware_telemetry",
        "list_net_interfaces", "set_link_state", "get_wifi_status", "scan_wifi_networks",
        "connect_wifi", "set_cpu_governor", "write_sysctl", "search_packages",
        "list_installed_packages", "install_package", "remove_package", "list_services",
        "read_service_logs", "upsert_service", "control_service", "run_package_binary",
        "read_config_file", "write_managed_file", "gpio_info", "gpio_read", "gpio_write",
        "i2c_scan", "i2c_read_reg", "i2c_write_reg", "ble_status", "ble_configure_adapter",
        "ble_scan", "ble_configure_advertising", "ble_pair_device", "ble_unpair_device",
        "ble_gatt_inspect", "ble_gatt_read", "ble_gatt_write", "ble_configure_gatt_server",
        "list_scripts", "run_script", "for_each", "wpa_supplicant", "age_sec", "since_sec",
        "rss_kib", "restart_count", "installed_bytes", "power_off", "CONFIG_MODULES=n",
    }
)


def _sanitize_qa_reply(prompt: str, raw_reply: str) -> str | None:
    rep = re.sub(r"\s+", " ", raw_reply.strip())
    if len(rep) < 12 or len(rep) > 220 or not rep.isascii():
        return None
    if any(ch in rep for ch in ("<", ">", "{", "}")):
        return None
    p_low = prompt.lower()
    r_low = rep.lower()
    if ("iptables" in r_low or "ufw" in r_low) and not (
        "iptables" in p_low or "ufw" in p_low or "firewall" in p_low
    ):
        return None

    def _clean_bt(m: re.Match[str]) -> str:
        inner = m.group(1)
        if "_" in inner and "/" not in inner and "." not in inner and inner not in _VALID_BACKTICK_SNAKE:
            return inner.replace("_", " ")
        return f"`{inner}`"

    rep = re.sub(r"`([^`]+)`", _clean_bt, rep)
    if not rep.endswith((".", "!", "?")):
        rep += "."
    return rep


def _extract_prompts_or_pairs(raw_json: str, dynamic_qa: bool) -> list[tuple[str, str | None]]:
    cleaned = re.sub(r"<think>.*?</think>", "", raw_json, flags=re.DOTALL).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start : end + 1]
    try:
        obj = json.loads(cleaned)
        if dynamic_qa and isinstance(obj, dict) and isinstance(obj.get("pairs"), list):
            out: list[tuple[str, str | None]] = []
            for item in obj["pairs"]:
                if isinstance(item, dict) and isinstance(item.get("prompt"), str) and isinstance(item.get("reply"), str):
                    out.append((item["prompt"], item["reply"]))
            if out:
                return out
        if isinstance(obj, dict) and isinstance(obj.get("prompts"), list):
            return [(str(x), None) for x in obj["prompts"] if isinstance(x, str)]
    except json.JSONDecodeError:
        pass
    if dynamic_qa:
        return []
    return [(s, None) for s in re.findall(r'"([^"\r\n]{2,160})"', raw_json)]


def _mint_one_spec(
    settings: LlmProviderSettings,
    spec: MintSpec,
    pass_idx: int = 0,
) -> tuple[MintSpec, list[tuple[str, str | None]]]:
    req_desc = [list(g[:5]) for g in spec.required_groups]
    user_payload = json.dumps(
        {
            "target_description": spec.description,
            "target_decisions": spec.decisions,
            "required_token_groups_any_of": req_desc,
            "forbidden_unnegated_tokens": list(spec.forbidden_bare),
            "forbid_any_digits": spec.forbid_any_digits,
            "diversity_seed": pass_idx,
        },
        ensure_ascii=False,
    )
    sys_prompt = QA_MINTER_SYSTEM_PROMPT if spec.dynamic_qa else MINTER_SYSTEM_PROMPT
    for attempt in range(3):
        try:
            raw = complete_json_prompt(
                settings,
                system_prompt=sys_prompt,
                user_prompt=user_payload,
                temperature=0.75 + 0.1 * pass_idx + 0.05 * attempt,
                max_tokens=1200 if spec.dynamic_qa else 900,
            )
            cands = _extract_prompts_or_pairs(raw, spec.dynamic_qa)
            if cands:
                return spec, cands
        except Exception:
            time.sleep(0.5 * (attempt + 1))
    return spec, []


def main() -> None:
    ap = argparse.ArgumentParser(description="Mint 8,000+ contract-verified operator phrasings via env-configured LLM.")
    ap.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT_ZST)
    ap.add_argument("--seeds", type=pathlib.Path, default=DEFAULT_SEEDS_JSONL)
    ap.add_argument(
        "--env-bin",
        default=str(REPO_ROOT / "target-prompt-eval" / "release" / "svc0-train-env"),
    )
    ap.add_argument("--target-count", type=int, default=8500)
    ap.add_argument("--no-reuse-existing", action="store_true")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--concurrency", type=int, default=None)
    args = ap.parse_args()

    settings = resolve_llm_settings(
        base_url=args.base_url,
        model=args.model,
        concurrency=args.concurrency,
    )
    guard = leak_guard.HeldOutLeakGuard.from_datasets_dir()
    print(
        f"[mint] Provider={settings.provider} model={settings.model} concurrency={settings.concurrency} "
        f"| HeldOutLeakGuard={guard.indexed_count} prompts across 14 slices",
        flush=True,
    )

    seen_norms: set[str] = set()
    if args.seeds.exists():
        for ln in args.seeds.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                for t in obj.get("turns", []):
                    seen_norms.add(leak_guard.normalize_text(t["user"]))

    raw_specs = build_mint_specs()

    # Gate 2 pre-verification: ensure 100% of MintSpec targets pass Rust `svc0-train-env`!
    verified_specs: list[MintSpec] = []
    with RustTrainEnvClient(args.env_bin) as env:
        for sp in raw_specs:
            r0 = env.call(
                {
                    "op": "reset_world",
                    "world": sp.world or {},
                    "external_plugins": sp.external_plugins or [],
                    "events": [],
                }
            )
            if not r0.get("ok"):
                continue
            hist = [{"role": "user", "content": "placeholder check"}]
            ok_decs = True
            for d in sp.decisions:
                er = env.call({"op": "execute_decision", "raw_decision": d, "history": hist})
                if not er.get("ok"):
                    ok_decs = False
                    break
                if not er["is_reply"]:
                    hist.append({"role": "tool_call", "content": er["canonical"]})
                    hist.append({"role": "tool_result", "content": str(er["tool_summary"])[:200]})
            if ok_decs:
                verified_specs.append(sp)

    print(
        f"[mint] Verified {len(verified_specs)}/{len(raw_specs)} ground-truth target specs in Rust svc0-train-env.",
        flush=True,
    )

    accepted_by_spec: dict[str, list[tuple[str, frozenset[str]]]] = {s.spec_id: [] for s in verified_specs}
    minted_rows: list[dict[str, Any]] = []
    seen_replies: dict[str, int] = {}
    stats = {"raw": 0, "gate1_fail": 0, "dup": 0, "jaccard_dup": 0, "leak_blocked": 0, "reused": 0}

    if not args.no_reuse_existing and args.out.exists():
        dctx = zstd.ZstdDecompressor()
        prev_lines = dctx.decompress(args.out.read_bytes()).decode("utf-8").splitlines()
        for ln in prev_lines:
            if not ln.strip():
                continue
            rec = json.loads(ln)
            turns = rec.get("turns") or []
            if not turns:
                continue
            u_txt = turns[0]["user"]
            norm = leak_guard.normalize_text(u_txt)
            if not norm or norm in seen_norms:
                continue
            leaked, _ = guard.check_prompt(u_txt)
            if leaked:
                stats["leak_blocked"] += 1
                continue
            # Cap duplicate canned `reply` strings on reused rows so no refusal repeats >2x
            rep_txt = turns[0].get("reply")
            if isinstance(rep_txt, str):
                cnt = seen_replies.get(rep_txt, 0)
                if cnt >= 2:
                    del turns[0]["reply"]
                else:
                    seen_replies[rep_txt] = cnt + 1
            m_id = re.match(r"^mint_(ms_\d{4})_\d+$", str(rec.get("id", "")))
            if m_id and m_id.group(1) in accepted_by_spec:
                sp_id = m_id.group(1)
                toks = frozenset(norm.split(" "))
                rec["id"] = f"mint_{sp_id}_{len(accepted_by_spec[sp_id]):02d}"
                accepted_by_spec[sp_id].append((u_txt, toks))
                seen_norms.add(norm)
                minted_rows.append(rec)
                stats["reused"] += 1
        print(f"[mint] Reused {stats['reused']} valid prior blueprints after 14-slice leak & reply-dedup check.", flush=True)

    t0 = time.monotonic()
    for pass_idx in range(2):
        if len(minted_rows) >= args.target_count:
            break
        min_per_spec = 1 if pass_idx == 0 else 10
        todo_specs = [
            sp for sp in verified_specs if len(accepted_by_spec[sp.spec_id]) < min_per_spec
        ]
        todo_specs.sort(key=lambda sp: len(accepted_by_spec[sp.spec_id]))
        if not todo_specs:
            break
        print(
            f"[mint] Pass {pass_idx + 1}: querying {len(todo_specs)} specs across {settings.concurrency} workers "
            f"(current accepted={len(minted_rows)}/{args.target_count}) ...",
            flush=True,
        )
        with ThreadPoolExecutor(max_workers=settings.concurrency) as pool:
            futs = [pool.submit(_mint_one_spec, settings, sp, pass_idx) for sp in todo_specs]
            done_n = 0
            for fut in as_completed(futs):
                done_n += 1
                sp, cands = fut.result()
                for cand_prompt, cand_reply in cands:
                    stats["raw"] += 1
                    cleaned = verify_candidate_phrasing(cand_prompt, sp)
                    if cleaned is None:
                        stats["gate1_fail"] += 1
                        continue
                    norm = leak_guard.normalize_text(cleaned)
                    if not norm or norm in seen_norms:
                        stats["dup"] += 1
                        continue
                    leaked, _ = guard.check_prompt(cleaned)
                    if leaked:
                        stats["leak_blocked"] += 1
                        continue

                    toks = frozenset(norm.split(" "))
                    too_close = False
                    for _, prev_toks in accepted_by_spec[sp.spec_id]:
                        if len(toks) >= 3 and len(prev_toks) >= 3 and leak_guard.jaccard(toks, prev_toks) >= 0.80:
                            too_close = True
                            break
                    if too_close:
                        stats["jaccard_dup"] += 1
                        continue

                    turn_dict: dict[str, Any] = {"user": cleaned, "decisions": list(sp.decisions)}
                    if sp.dynamic_qa:
                        if cand_reply is None:
                            stats["gate1_fail"] += 1
                            continue
                        clean_rep = _sanitize_qa_reply(cleaned, cand_reply)
                        if clean_rep is None or seen_replies.get(clean_rep, 0) >= 1:
                            stats["gate1_fail"] += 1
                            continue
                        seen_replies[clean_rep] = 1
                        turn_dict["reply"] = clean_rep
                    elif sp.reply:
                        if "calculated that result" in sp.reply:
                            m_math = re.search(r"([0-9]{1,3})\s*([+\-*])\s*([0-9]{1,3})", cleaned)
                            if m_math:
                                a_n, op_s, b_n = int(m_math.group(1)), m_math.group(2), int(m_math.group(3))
                                val_n = a_n + b_n if op_s == "+" else (a_n - b_n if op_s == "-" else a_n * b_n)
                                turn_dict["reply"] = f"`{a_n} {op_s} {b_n}` is `{val_n}`."
                            else:
                                turn_dict["reply"] = "Ready on `svc0-os`. Ask if you want to inspect or configure the system."
                        elif seen_replies.get(sp.reply, 0) < 2:
                            seen_replies[sp.reply] = seen_replies.get(sp.reply, 0) + 1
                            turn_dict["reply"] = sp.reply

                    rec = {
                        "id": f"mint_{sp.spec_id}_{len(accepted_by_spec[sp.spec_id]):02d}",
                        "bucket": sp.bucket,
                        "turns": [turn_dict],
                    }
                    if sp.world:
                        rec["world"] = sp.world
                    if sp.external_plugins:
                        rec["external_plugins"] = sp.external_plugins

                    seen_norms.add(norm)
                    accepted_by_spec[sp.spec_id].append((cleaned, toks))
                    minted_rows.append(rec)

                if done_n % 25 == 0 or done_n == len(todo_specs):
                    print(
                        f"  [mint] pass={pass_idx + 1} specs={done_n}/{len(todo_specs)} "
                        f"accepted={len(minted_rows)} stats={stats} ({time.monotonic() - t0:.1f}s)",
                        flush=True,
                    )

    # Final Gate 2 check across every minted blueprint in Rust `svc0-train-env`
    valid_final: list[dict[str, Any]] = []
    with RustTrainEnvClient(args.env_bin) as env:
        for rec in minted_rows:
            t = rec["turns"][0]
            env.call(
                {
                    "op": "reset_world",
                    "world": rec.get("world") or {},
                    "external_plugins": rec.get("external_plugins") or [],
                    "events": [],
                }
            )
            hist = [{"role": "user", "content": t["user"]}]
            ok = True
            for d in t["decisions"]:
                er = env.call({"op": "execute_decision", "raw_decision": d, "history": hist})
                if not er.get("ok"):
                    ok = False
                    break
                fmt = env.call(
                    {
                        "op": "format_step",
                        "history": hist,
                        "keep_tool": None if er["is_reply"] else er["tool_name"],
                        "keep_tools": [] if er["is_reply"] else (er.get("required_tools") or []),
                    }
                )
                if not fmt.get("ok"):
                    ok = False
                    break
                if not er["is_reply"]:
                    hist.append({"role": "tool_call", "content": er["canonical"]})
                    hist.append({"role": "tool_result", "content": str(er["tool_summary"])[:200]})
            if ok:
                valid_final.append(rec)

    valid_final.sort(key=lambda r: r["id"])
    raw_bytes = ("\n".join(json.dumps(r, separators=(",", ":"), sort_keys=True) for r in valid_final) + "\n").encode(
        "utf-8"
    )
    cctx = zstd.ZstdCompressor(level=9)
    compressed = cctx.compress(raw_bytes)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(compressed)
    sha = hashlib.sha256(compressed).hexdigest()
    short_4w = sum(1 for r in valid_final if len(r["turns"][0]["user"].split()) <= 4)
    print(
        f"[mint] Wrote {len(valid_final)} verified blueprints -> {args.out} "
        f"({len(compressed) / 1024:.1f} KiB zst, {len(raw_bytes) / 1024:.1f} KiB raw, "
        f"<=4-word={short_4w}/{len(valid_final)} [{short_4w * 100.0 / max(1, len(valid_final)):.1f}%], sha256={sha})",
        flush=True,
    )


if __name__ == "__main__":
    main()
