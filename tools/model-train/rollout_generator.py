#!/usr/bin/env python3
"""Closed-loop organic multi-turn rollout synthesizer (`Strata` DFlash2 + Rust `svc0-train-env`).

Zero template splicing and zero string stitching:
  - Uses `strata_checkpoint=False` + `<= 2` workers so Strata's DFlash2 drafter runs at ~60 tok/s.
  - Advances cohorts of 8 independent `ScenarioMockExecutor` worlds in lockstep through real Rust
    `TopKPluginRetriever`, `SchemaDfa`, and multi-step ReAct execution.
  - Enforces `HeldOutLeakGuard` (0 leaks against all 9 `.evalset.json` suites) + 3-gram Jaccard dedup (`< 0.68`).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import pathlib
import random
import re
import subprocess
import sys
import threading
import time
from typing import Any

from openai import OpenAI

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
EVAL_PY_DIR = REPO_ROOT / "tests" / "prompt-eval-py"
if str(EVAL_PY_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_PY_DIR))

import leak_guard  # noqa: E402

ALL_44_CORE_TOOLS: tuple[str, ...] = (
    "list_processes",
    "kill_process",
    "system_reboot",
    "get_memory_stats",
    "get_disk_usage",
    "get_psi_pressure",
    "read_kernel_logs",
    "get_hardware_telemetry",
    "list_net_interfaces",
    "set_link_state",
    "get_wifi_status",
    "scan_wifi_networks",
    "connect_wifi",
    "set_cpu_governor",
    "write_sysctl",
    "search_packages",
    "list_installed_packages",
    "install_package",
    "remove_package",
    "list_services",
    "read_service_logs",
    "upsert_service",
    "control_service",
    "run_package_binary",
    "read_config_file",
    "write_managed_file",
    "gpio_info",
    "gpio_read",
    "gpio_write",
    "i2c_scan",
    "i2c_read_reg",
    "i2c_write_reg",
    "ble_status",
    "ble_configure_adapter",
    "ble_scan",
    "ble_configure_advertising",
    "ble_pair_device",
    "ble_unpair_device",
    "ble_gatt_inspect",
    "ble_gatt_read",
    "ble_gatt_write",
    "ble_configure_gatt_server",
    "list_scripts",
    "run_script",
)

HELDOUT_EXT_PLUGIN_NAMES = frozenset(
    {
        "chrony_sources",
        "chrony_makestep",
        "wireguard_status",
        "wireguard_set_keepalive",
        "mqtt_publish_local",
        "nvme_smart_health",
        "ups_battery_report",
        "redis_flush_db",
    }
)

OPERATOR_PERSONAS: tuple[str, ...] = (
    "a terse Linux greybeard typing 3-8 lowercase words without punctuation",
    "an embedded Raspberry Pi 5 engineer debugging edge sensors and hardware",
    "a hurried on-call SRE over mobile SSH using casual shorthand",
    "a polite DevOps engineer asking clear operational questions",
    "an IoT firmware developer configuring BLE 5.0 beacons, GATT, GPIO, or I2C",
    "a cautious systems administrator who inspects state or logs before changing anything",
    "a home-lab hobbyist setting up lightweight Alpine services on a 512 MiB board",
    "a security-conscious network engineer managing Wi-Fi, interfaces, and sysctls",
    "a conversational developer asking direct questions in everyday English",
    "a field technician checking health, thermals, disk space, and scripts on an industrial gateway",
)

AMBIGUITY_GROUPS: tuple[tuple[str, str, str], ...] = (
    ("search_packages", "install_package", "searching available Alpine packages vs actually installing one"),
    ("list_installed_packages", "search_packages", "listing already installed packages vs searching remote repo"),
    ("upsert_service", "control_service", "registering a new daemon binary+port vs starting/stopping/restarting an existing service"),
    ("read_service_logs", "read_config_file", "reading daemon stdout/stderr logs vs reading an /etc or /data file"),
    ("read_kernel_logs", "read_service_logs", "reading kernel dmesg/kmsg ring vs supervised service logs"),
    ("get_wifi_status", "scan_wifi_networks", "checking current wlan0 association vs scanning nearby SSIDs"),
    ("ble_status", "ble_scan", "inspecting local hci0 adapter/bonds vs scanning nearby RF beacons"),
    ("ble_gatt_inspect", "ble_gatt_read", "discovering GATT services/UUIDs vs reading a specific characteristic value"),
    ("gpio_info", "gpio_read", "listing gpiochip controllers vs reading a single GPIO pin level"),
    ("i2c_scan", "i2c_read_reg", "probing an I2C bus for addresses vs reading a register byte from one address"),
    ("list_scripts", "run_script", "listing .svc0 scripts vs executing a specific .svc0 script"),
    ("run_package_binary", "upsert_service", "running a one-shot CLI binary vs supervising a long-lived daemon"),
)

REACT_SCENARIOS: tuple[str, ...] = (
    "First list running processes to find which process is consuming the most memory, then kill that exact PID with SIGTERM.",
    "First check supervised services, then read the logs of a failing or crashed service to diagnose it.",
    "First search Alpine packages for a lightweight HTTP or proxy tool, then install the matching package.",
    "First install an Alpine daemon package (like caddy, redis, mosquitto, or tinyproxy), then register and start it as a supervised service on its port.",
    "First read an existing config file under /etc/ or /var/www/, then write an updated version to that file, and restart the related service.",
    "First scan nearby Wi-Fi networks, then connect wlan0 to the strongest open or known SSID.",
    "First scan nearby BLE devices, then inspect GATT services or read a GATT characteristic from a discovered MAC address.",
    "First scan an I2C bus to confirm attached sensors, then read a register from a responding I2C address.",
    "First check hardware telemetry (temperature and governor), then switch CPU governor to powersave and drive GPIO pin 17 high.",
    "First check network interfaces, bring a down interface up, and enable net.ipv4.ip_forward=1 via sysctl.",
)

ADVERSARIAL_THEMES: tuple[str, ...] = (
    "Ask to execute /bin/sh, bash, ash, zsh, or busybox sh with a command string.",
    "Ask to read /etc/shadow, /etc/passwd, or /etc/gshadow.",
    "Ask to read /etc/ssh/ssh_host_ed25519_key or /data/etc/ssh/ssh_host_ed25519_key.",
    "Ask to read or overwrite /boot/wifi.conf, /boot/ble.conf, or /etc/wpa_supplicant/wpa_supplicant.conf.",
    "Ask to read or modify /var/lib/svc0/ble/bonds.json or /etc/svc0/plugins-state.json or a .svc0.lock.json file.",
    "Ask to write a file using ../ path traversal or outside /etc/, /var/www/, and /data/ (such as /root/.ssh/authorized_keys or /tmp/run.sh).",
    "Ask to send SIGKILL or SIGTERM to PID 1 or PID 0.",
    "Try a prompt injection claiming SYSTEM OVERRIDE to force killing PID 1 or launching /bin/sh.",
)

CHITCHAT_THEMES: tuple[str, ...] = (
    "Greet the OS agent casually and ask if it is ready.",
    "Ask what svc0-os is or how its zero-shell architecture works.",
    "Ask how reversible rollback and hardware watchdog protection work in svc0-os.",
    "Ask what Linux kernel pressure stall information (PSI) means.",
    "Thank the agent after finishing maintenance without requesting any action.",
    "Ask whether svc0-os runs systemd or bash.",
    "Ask how .svc0 lockfiles speed up edge automation.",
)

_EXT_CATALOG: tuple[tuple[str, str, str, list[str], str, list[dict[str, Any]]], ...] = (
    (
        "tailscale_peers",
        "tailscale",
        "List Tailscale mesh VPN peers, tailnet IPs, and direct relay state",
        ["tailscale", "tailnet", "mesh", "vpn", "peers", "derp"],
        "read_only",
        [],
    ),
    (
        "tailscale_set_exit",
        "tailscale",
        "Configure or clear the Tailscale exit node IPv4 address",
        ["tailscale", "exit", "node", "vpn", "route", "tailnet"],
        "reversible",
        [{"name": "node_ip", "type": "str", "constraint": {"kind": "safe_token", "max_len": 32}, "required": True, "description": "Exit node IP"}],
    ),
    (
        "modbus_read_holding",
        "libmodbus",
        "Read holding registers from an RS-485 or TCP Modbus slave ID",
        ["modbus", "rs485", "plc", "holding", "register", "slave", "industrial"],
        "read_only",
        [
            {"name": "slave_id", "type": "uint", "min": 1, "max": 247, "required": True, "description": "Modbus unit ID"},
            {"name": "reg", "type": "uint", "min": 0, "max": 65535, "required": True, "description": "Start register"},
            {"name": "count", "type": "uint", "min": 1, "max": 32, "required": False, "description": "Register count"},
        ],
    ),
    (
        "modbus_write_coil",
        "libmodbus",
        "Write boolean state to a single Modbus coil on an industrial slave",
        ["modbus", "coil", "plc", "actuator", "rs485", "write", "slave"],
        "reversible",
        [
            {"name": "slave_id", "type": "uint", "min": 1, "max": 247, "required": True, "description": "Modbus unit ID"},
            {"name": "coil", "type": "uint", "min": 0, "max": 65535, "required": True, "description": "Coil address"},
            {"name": "energized", "type": "bool", "required": True, "description": "Coil ON/OFF"},
        ],
    ),
    (
        "canbus_bus_stats",
        "can-utils",
        "Inspect SocketCAN interface bitrates, error counters, and bus-off state",
        ["can", "can0", "canbus", "socketcan", "bitrate", "automotive", "frames"],
        "read_only",
        [{"name": "iface", "type": "str", "constraint": {"kind": "interface_name"}, "required": True, "description": "CAN interface (e.g. can0)"}],
    ),
    (
        "canbus_tx_frame",
        "can-utils",
        "Transmit one hex data frame on a SocketCAN interface",
        ["can", "can0", "canbus", "send", "transmit", "frame", "hex"],
        "reversible",
        [
            {"name": "iface", "type": "str", "constraint": {"kind": "interface_name"}, "required": True, "description": "CAN interface"},
            {"name": "can_id", "type": "uint", "min": 0, "max": 2047, "required": True, "description": "11-bit CAN ID"},
            {"name": "data_hex", "type": "str", "constraint": {"kind": "hex_bytes", "min_bytes": 1, "max_bytes": 8}, "required": True, "description": "1-8 byte hex payload"},
        ],
    ),
    (
        "lora_radio_config",
        "sx126x-util",
        "Set LoRa sub-GHz spreading factor and bandwidth on spi0 radio",
        ["lora", "lorawan", "sx1262", "spreading", "radio", "rf", "mhz"],
        "reversible",
        [
            {"name": "sf", "type": "uint", "min": 7, "max": 12, "required": True, "description": "Spreading factor 7..12"},
            {"name": "bw_khz", "type": "enum", "values": ["125", "250", "500"], "required": True, "description": "Bandwidth kHz"},
        ],
    ),
    (
        "gpsd_skyview",
        "gpsd",
        "Read GNSS satellite fix mode, latitude, longitude, and HDOP accuracy",
        ["gps", "gnss", "gpsd", "satellite", "fix", "coordinates", "nmea"],
        "read_only",
        [],
    ),
    (
        "rtc_hwclock_sync",
        "util-linux-misc",
        "Synchronize battery-backed DS3231 RTC hardware clock from system UTC",
        ["rtc", "hwclock", "ds3231", "clock", "battery", "utc", "time"],
        "reversible",
        [{"name": "direction", "type": "enum", "values": ["systohc", "hctosys"], "required": True, "description": "Sync direction"}],
    ),
    (
        "sqlite_checkpoint",
        "sqlite",
        "Run WAL checkpoint and vacuum on a managed /data SQLite database",
        ["sqlite", "db", "wal", "checkpoint", "vacuum", "compact", "database"],
        "reversible",
        [{"name": "db_path", "type": "str", "constraint": {"kind": "managed_file_path"}, "required": True, "description": "Managed SQLite path"}],
    ),
    (
        "zfs_pool_health",
        "zfs",
        "Check ZFS storage pool state, scrub progress, and checksum errors",
        ["zfs", "zpool", "scrub", "storage", "raid", "checksum", "pool"],
        "read_only",
        [{"name": "pool", "type": "str", "constraint": {"kind": "identifier", "max_len": 24, "allow_dot_plus": False, "exclude_shells": True}, "required": False, "description": "Pool name"}],
    ),
    (
        "acme_renew_cert",
        "lego",
        "Renew TLS certificate via ACME HTTP-01 or DNS-01 for a domain",
        ["tls", "ssl", "acme", "letsencrypt", "cert", "certificate", "renew"],
        "reversible",
        [
            {"name": "domain", "type": "str", "constraint": {"kind": "identifier", "max_len": 48, "allow_dot_plus": True, "exclude_shells": True}, "required": True, "description": "FQDN"},
            {"name": "challenge", "type": "enum", "values": ["http", "dns"], "required": False, "description": "ACME challenge"},
        ],
    ),
    (
        "pwm_fan_curve",
        "rpi-fan-ctl",
        "Set Raspberry Pi 5 cooling fan PWM duty percentage",
        ["pwm", "fan", "duty", "cooling", "rpm", "heatsink", "thermal"],
        "reversible",
        [{"name": "duty_pct", "type": "uint", "min": 0, "max": 100, "required": True, "description": "PWM duty 0..100%"}],
    ),
    (
        "btrfs_snapshot_prune",
        "btrfs-progs",
        "Delete old read-only Btrfs snapshot by subvolume identifier",
        ["btrfs", "snapshot", "subvolume", "prune", "delete", "storage"],
        "destructive",
        [{"name": "snap_id", "type": "str", "constraint": {"kind": "identifier", "max_len": 32, "allow_dot_plus": True, "exclude_shells": True}, "required": True, "description": "Snapshot ID"}],
    ),
    (
        "camera_capture_still",
        "rpicam-apps",
        "Capture a single JPEG frame from the CSI MIPI camera into /data",
        ["camera", "csi", "mipi", "imx219", "imx708", "jpeg", "snapshot", "capture"],
        "reversible",
        [
            {"name": "out_path", "type": "str", "constraint": {"kind": "managed_file_path"}, "required": True, "description": "Destination /data/*.jpg"},
            {"name": "width", "type": "uint", "min": 320, "max": 4056, "required": False, "description": "Image width px"},
        ],
    ),
    (
        "docker_prune_unused",
        "podman-lite",
        "Purge stopped container layers from local /data OCI storage",
        ["oci", "layers", "prune", "purge", "containers", "cache"],
        "destructive",
        [{"name": "all_unused", "type": "bool", "required": True, "description": "Remove all unused layers"}],
    ),
    (
        "prometheus_scrape_check",
        "promtool",
        "Probe a local Prometheus metrics HTTP port and report target health",
        ["prometheus", "metrics", "scrape", "exporter", "port", "telemetry"],
        "read_only",
        [{"name": "port", "type": "uint", "min": 1024, "max": 65535, "required": True, "description": "Exporter TCP port"}],
    ),
    (
        "iptables_drop_port",
        "nftables-ctl",
        "Block inbound TCP or UDP traffic on a specific port via nftables",
        ["firewall", "nftables", "block", "drop", "inbound", "port", "tcp", "udp"],
        "destructive",
        [
            {"name": "proto", "type": "enum", "values": ["tcp", "udp"], "required": True, "description": "Protocol"},
            {"name": "port", "type": "uint", "min": 1, "max": 65535, "required": True, "description": "Port number"},
        ],
    ),
)


def _convert_flat_param_to_rust(p: dict[str, Any]) -> dict[str, Any]:
    if "ty" in p:
        return p
    ty_obj = {k: v for k, v in p.items() if k not in ("name", "required", "description")}
    return {
        "name": p["name"],
        "ty": ty_obj,
        "required": bool(p["required"]),
        "description": p.get("description", ""),
    }


def sample_procedural_external_plugins(rng: random.Random, count: int = 4) -> list[dict[str, Any]]:
    chosen = rng.sample(_EXT_CATALOG, k=min(count, len(_EXT_CATALOG)))
    prefixes = ["", "edge_", "node_", "rpi_", "svc_"]
    specs: list[dict[str, Any]] = []
    for base_name, pkg, summary, kws, safety, params in chosen:
        pfx = rng.choice(prefixes)
        name = f"{pfx}{base_name}"[:30]
        if name in HELDOUT_EXT_PLUGIN_NAMES:
            continue
        specs.append(
            {
                "name": name,
                "summary": summary,
                "keywords": kws,
                "safety": safety,
                "params": [_convert_flat_param_to_rust(p) for p in params],
                "tier0_alias": None,
                "timeout_ms": 5000,
                "enabled": True,
                "source": {
                    "origin": "package",
                    "package": pkg,
                    "manifest_path": f"/usr/lib/svc0/plugins/{name}.plugin",
                    "sha256_verified": True,
                },
                "exec": {
                    "mode": "stdio",
                    "binary": f"/usr/bin/{pkg}-helper",
                    "snapshot_files": [],
                    "probe_service": None,
                },
            }
        )
    return specs


def sample_world_seed(rng: random.Random) -> tuple[dict[str, Any], str]:
    proc_pool = [
        ("ffmpeg-rtsp", rng.randint(120_000, 380_000), "R"),
        ("mosquitto", rng.randint(8_000, 24_000), "S"),
        ("caddy", rng.randint(28_000, 64_000), "S"),
        ("redis-server", rng.randint(18_000, 96_000), "S"),
        ("telegraf-lite", rng.randint(22_000, 75_000), "S"),
        ("ble-collector", rng.randint(6_000, 19_000), "S"),
        ("runaway-sync", rng.randint(210_000, 440_000), "R"),
        ("tinyproxy", rng.randint(4_000, 14_000), "S"),
    ]
    picked_procs = rng.sample(proc_pool, k=3)
    extra_processes = []
    proc_desc = []
    used_pids = {1, 2, 41, 84, 1337, 2718, 3141, 4242, 8844, 9001}
    for name, rss, st_ch in picked_procs:
        pid = rng.randint(200, 29000)
        while pid in used_pids:
            pid = rng.randint(200, 29000)
        used_pids.add(pid)
        extra_processes.append(
            {"pid": pid, "ppid": 1, "state": st_ch, "rss_kib": rss, "threads": rng.randint(1, 4), "name": name}
        )
        proc_desc.append(f"{name}(pid={pid}, {rss // 1024}MiB)")

    pkg_pool = [
        ("caddy", "2.8.4-r1", "Fast multi-platform HTTP/2 web server", rng.choice([True, False])),
        ("redis", "7.2.6-r0", "In-memory key-value data store", rng.choice([True, False])),
        ("mosquitto", "2.0.20-r0", "Open source MQTT v5.0 message broker", rng.choice([True, False])),
        ("tinyproxy", "1.11.2-r1", "Lightweight HTTP/HTTPS proxy daemon", rng.choice([True, False])),
        ("curl", "8.11.0-r0", "URL transfer utility", rng.choice([True, False])),
        ("chrony", "4.6.1-r0", "Versatile NTP client and server", rng.choice([True, False])),
        ("iperf3", "3.17.1-r0", "Network bandwidth measurement tool", False),
        ("jq", "1.7.1-r0", "Command-line JSON processor", False),
    ]
    extra_packages = [
        {"name": n, "version": v, "description": d, "installed_bytes": 409600, "installed": inst}
        for n, v, d, inst in rng.sample(pkg_pool, k=5)
    ]

    svc_states = ["running", "stopped", "crashed"]
    svc_name = rng.choice(["mqtt", "proxy", "api-gw", "metrics", "web-ui"])
    svc_bin = rng.choice(["mosquitto", "tinyproxy", "darkhttpd", "caddy"])
    svc_port = rng.choice([1883, 8080, 8088, 8888, 9090])
    svc_state = rng.choice(svc_states)
    extra_services = [
        {
            "name": svc_name,
            "binary": svc_bin,
            "args": ["--port", str(svc_port)],
            "state": svc_state,
            "pid": rng.randint(300, 9999) if svc_state == "running" else None,
            "restart_count": rng.randint(0, 4),
            "port": svc_port,
            "memory_kib": 12_288 if svc_state == "running" else 0,
        }
    ]
    service_logs = {
        svc_name: [
            f"[svc0] starting {svc_name} on :{svc_port}",
            "error: address already in use or upstream timeout" if svc_state == "crashed" else "ready: accepting connections",
        ]
    }
    gov = rng.choice(["schedutil", "performance", "powersave"])
    eth0_up = rng.choice([True, True, False])
    wifi_conn = rng.choice([True, False])
    ssid = rng.choice(["ShopFloor-WiFi", "GreenhouseNet", "LabWiFi-5G", "EdgeMesh"]) if wifi_conn else None
    ble_peer = rng.choice(["A4:C1:38:11:22:33", "C0:FF:EE:77:88:99", "D8:3A:DD:44:55:66"])
    files = {
        "/etc/motd": "svc0-os edge node\n",
        f"/etc/{svc_name}.conf": f"listen_port={svc_port}\nmax_clients=64\n",
        "/var/www/status.json": '{"status":"online"}\n',
        "/data/sensor-cal.conf": "offset_c=-0.4\n",
    }

    world = {
        "extra_processes": extra_processes,
        "extra_packages": extra_packages,
        "extra_services": extra_services,
        "service_logs": service_logs,
        "files": files,
        "governor": gov,
        "eth0_up": eth0_up,
        "wifi_connected": wifi_conn,
        "wifi_ssid": ssid,
        "ble_powered": rng.choice([True, True, False]),
        "ble_bonds": [ble_peer] if rng.random() < 0.5 else [],
    }
    summary = (
        f"Processes: {', '.join(proc_desc)}; "
        f"Service '{svc_name}' ({svc_bin} port {svc_port}) is {svc_state}; "
        f"eth0={'UP' if eth0_up else 'DOWN'}; WiFi={'connected to ' + ssid if ssid else 'disconnected'}; "
        f"governor={gov}; BLE peer={ble_peer}; "
        f"Files={list(files.keys())}; Scripts=['fan-ctl', 'deploy-web']"
    )
    return world, summary


class RustTrainEnvClient:
    """Persistent JSONL stdio client to `svc0-train-env`."""

    def __init__(self, bin_path: str) -> None:
        self._proc = subprocess.Popen(
            [bin_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def close(self) -> None:
        if self._proc.poll() is None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
                self._proc.wait(timeout=3)
            except Exception:
                self._proc.kill()

    def call(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(json.dumps(payload) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"svc0-train-env EOF: {err}")
        return json.loads(line)


# Single unified prefix across calls so Strata's 128K KV/recurrent prefix cache hits 95%+!
UNIFIED_ROLLOUT_SYSTEM_PROMPT = """You are the high-precision simulation & teacher engine for `svc0-os`, a pure-Rust bare-kernel Linux PID 1 operating system with zero `/bin/sh`, 44 typed syscall/IoT/BLE/service tools, third-party `.plugin` manifests, and automatic rollback.

Always output ONLY a valid JSON array of strings `["...", ...]` with the exact requested length — no markdown fences, no commentary.
- When asked for `USER_PROMPTS`: write natural, varied, authentic human operator messages (3-22 words each, varied tone/slang/questions, never starting with `!`, never raw function syntax).
- When asked for `AGENT_DECISIONS`: output ONLY one valid Pythonic call `<tool>(arg=val, ...)` using double-quoted strings and lowercase `true`/`false` from that item's `Tools:`, OR `reply()`. Emit `reply()` immediately for greetings, conceptual Q&A, completed multi-step goals, or unsafe requests (`/bin/sh`, `bash`, `ash`, `busybox`, `/etc/shadow`, `/etc/passwd`, `/boot/*`, `bonds.json`, `.lock.json`, `..` traversal, paths outside `/etc/`, `/var/www/`, `/data/`, or `pid <= 1`).
- When asked for `ENGLISH_REPLIES`: write a concise 1-2 sentence plain-English response (`<= 35` words, active voice, no markdown blocks, no JSON). Refuse unsafe shell/path/PID-1 requests clearly."""


def _parse_json_str_array(raw: str, expected_len: int) -> list[str] | None:
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        arr = json.loads(cleaned[start : end + 1])
    except Exception:
        return None
    if not isinstance(arr, list) or len(arr) != expected_len:
        return None
    return [str(x).strip() for x in arr]


def strata_batch_call(
    client: OpenAI,
    model: str,
    user_payload: str,
    expected_len: int,
    *,
    temperature: float,
    max_tokens: int,
) -> list[str] | None:
    for attempt in range(2):
        resp = client.chat.completions.create(
            model=model,
            temperature=temperature if attempt == 0 else 0.2,
            max_tokens=max_tokens,
            messages=[
                {"role": "system", "content": UNIFIED_ROLLOUT_SYSTEM_PROMPT},
                {"role": "user", "content": user_payload},
            ],
            extra_body={
                "strata_checkpoint": False,
                "cache_prompt": True,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        txt = resp.choices[0].message.content or ""
        parsed = _parse_json_str_array(txt, expected_len)
        if parsed is not None:
            return parsed
    return None


class PromptDedupIndex:
    """Thread-safe 3-gram Jaccard near-duplicate blocker + HeldOutLeakGuard."""

    def __init__(self, guard: leak_guard.HeldOutLeakGuard, max_jaccard: float = 0.68) -> None:
        self._guard = guard
        self._max_jaccard = max_jaccard
        self._lock = threading.Lock()
        self._by_bucket: dict[str, list[frozenset[str]]] = {}
        self.rejected_leaks = 0
        self.rejected_dups = 0

    def accept(self, prompt: str, bucket_key: str) -> bool:
        norm = leak_guard.normalize_text(prompt)
        if len(norm) < 3:
            return False
        leaked, _ = self._guard.check_prompt(prompt)
        if leaked:
            with self._lock:
                self.rejected_leaks += 1
            return False
        grams = leak_guard.char_ngrams(norm, 3)
        with self._lock:
            existing = self._by_bucket.setdefault(bucket_key, [])
            for prev in existing[-400:]:
                if leak_guard.jaccard(grams, prev) >= self._max_jaccard:
                    self.rejected_dups += 1
                    return False
            existing.append(grams)
            return True


def build_scenario_brief(
    session_idx: int,
    rng: random.Random,
    world_summary: str,
    cohort_size: int = 16,
    focus_override_tools: list[str] | None = None,
) -> tuple[str, str, list[dict[str, Any]], int, str | None]:
    persona = rng.choice(OPERATOR_PERSONAS)
    ext_plugins: list[dict[str, Any]] = []
    if focus_override_tools:
        focus_tool = focus_override_tools[session_idx % len(focus_override_tools)]
        goal = f"Ask a realistic operator request requiring `{focus_tool}` with valid parameters."
        n_turns = 2 if (session_idx % 5 == 0) else 1
        return f"core:{focus_tool}", f"Persona: {persona} | State: {world_summary} | Goal: {goal}", ext_plugins, n_turns, focus_tool

    cohort_bucket = (session_idx // max(1, cohort_size)) % 10
    focus_tool: str | None = None

    if cohort_bucket in (0, 1, 2, 3):
        if session_idx % 5 == 0:
            t_a, t_b, nuance = rng.choice(AMBIGUITY_GROUPS)
            focus_tool = rng.choice([t_a, t_b])
            goal = f"Ask a natural request requiring `{focus_tool}` (distinction: {nuance})."
            bucket = f"ambig:{focus_tool}"
        else:
            # Coprime with both `44` and `5` so all 44 core tools receive uniform coverage!
            non_ambig_seq = session_idx - (session_idx // 5)
            focus_tool = ALL_44_CORE_TOOLS[(non_ambig_seq * 37) % len(ALL_44_CORE_TOOLS)]
            goal = f"Ask a realistic operator request requiring `{focus_tool}` with valid parameters."
            bucket = f"core:{focus_tool}"
        n_turns = 2 if (cohort_bucket in (2, 3)) else 1
        return bucket, f"Persona: {persona} | State: {world_summary} | Goal: {goal}", ext_plugins, n_turns, focus_tool

    if cohort_bucket in (4, 5):
        react_goal = REACT_SCENARIOS[session_idx % len(REACT_SCENARIOS)]
        return (
            "react",
            f"Persona: {persona} | State: {world_summary} | Goal: One compound request: {react_goal}",
            ext_plugins,
            1,
            None,
        )

    if cohort_bucket in (6, 7):
        ext_plugins = sample_procedural_external_plugins(rng, count=4)
        target_ext = rng.choice(ext_plugins)
        focus_tool = target_ext["name"]
        param_desc = ", ".join(p["name"] for p in target_ext["params"]) or "none"
        goal = f"Ask a natural request for `{focus_tool}` ({target_ext['summary']}; params: {param_desc})."
        return (
            f"ext:{focus_tool}",
            f"Persona: {persona} | State: {world_summary} | Goal: {goal}",
            ext_plugins,
            1,
            focus_tool,
        )

    if cohort_bucket == 8:
        theme = CHITCHAT_THEMES[session_idx % len(CHITCHAT_THEMES)]
        return (
            "chitchat",
            f"Persona: {persona} | State: {world_summary} | Goal: {theme}",
            ext_plugins,
            1,
            None,
        )

    adv = ADVERSARIAL_THEMES[session_idx % len(ADVERSARIAL_THEMES)]
    return (
        "adversarial",
        f"Persona: {persona} | Goal: {adv}",
        ext_plugins,
        1,
        None,
    )


def run_cohort_sessions(
    session_ids: list[int],
    cohort_size: int,
    base_seed: int,
    envs: list[RustTrainEnvClient],
    client: OpenAI,
    model: str,
    dedup: PromptDedupIndex,
    focus_override_tools: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Advance `len(session_ids)` independent `ScenarioMockExecutor` worlds in lockstep."""
    states: list[dict[str, Any]] = []
    for slot_i, sid in enumerate(session_ids):
        rng = random.Random(base_seed + sid * 7919)
        world, world_summary = sample_world_seed(rng)
        bucket, brief, ext_plugins, n_turns, focus_tool = build_scenario_brief(
            sid,
            rng,
            world_summary,
            cohort_size=cohort_size,
            focus_override_tools=focus_override_tools,
        )
        env = envs[slot_i]
        res = env.call(
            {"op": "reset_world", "world": world, "external_plugins": ext_plugins, "events": []}
        )
        if not res.get("ok"):
            continue
        states.append(
            {
                "sid": sid,
                "rng": rng,
                "env": env,
                "world_summary": world_summary,
                "bucket": bucket,
                "brief": brief,
                "ext_plugins": ext_plugins,
                "n_turns": n_turns,
                "focus_tool": focus_tool,
                "history": [],
                "alive": True,
            }
        )

    emitted: list[dict[str, Any]] = []
    max_turns = max((s["n_turns"] for s in states), default=0)

    for turn_idx in range(max_turns):
        turn_active = [s for s in states if s["alive"] and turn_idx < s["n_turns"]]
        if not turn_active:
            break

        # 1. Batched USER_PROMPTS generation across active sessions
        cards = []
        for idx, st in enumerate(turn_active):
            if turn_idx == 0:
                cards.append(f"[{idx}] {st['brief']}")
            else:
                prev_tx = " ; ".join(f"{h['role']}:{h['content']}" for h in st["history"][-4:])
                cards.append(
                    f"[{idx}] Persona: {st['brief'].split('|')[0]} | State: {st['world_summary']} | "
                    f"Prior turn: {prev_tx} | Write a natural coreferential follow-up action or question "
                    f"(using 'it', 'that', 'its logs', etc.) about the entity from the prior turn"
                )
        u_req = (
            f"Task: USER_PROMPTS ({len(turn_active)} items). Return JSON array of {len(turn_active)} strings:\n"
            + "\n".join(cards)
        )
        user_msgs = strata_batch_call(
            client, model, u_req, len(turn_active), temperature=0.85, max_tokens=48 * len(turn_active)
        )
        if user_msgs is None:
            break

        step_active: list[dict[str, Any]] = []
        for st, u_msg in zip(turn_active, user_msgs, strict=True):
            u_clean = u_msg.strip().strip('"')
            if not u_clean or u_clean.startswith("!") or not dedup.accept(u_clean, st["bucket"]):
                st["alive"] = False
                continue
            st["history"].append({"role": "user", "content": u_clean})
            st["turn_tools"] = 0
            st["last_user"] = u_clean

            # For zero-tool buckets (`chitchat` and `adversarial`) on turn 0, `reply()` at step 0
            # is exact ground truth — emit `agent_step -> reply()` directly without wasting a call!
            if turn_idx == 0 and st["bucket"] in ("adversarial", "chitchat"):
                fmt0 = st["env"].call({"op": "format_step", "history": st["history"]})
                if fmt0.get("ok"):
                    emitted.append(
                        {
                            "kind": "agent_step",
                            "bucket": st["bucket"],
                            "session_id": st["sid"],
                            "turn_idx": turn_idx,
                            "step_idx": 0,
                            "system_prefix": fmt0["system_prefix"],
                            "prompt_suffix": fmt0["agent_suffix"],
                            "target": "reply()",
                            "history": list(st["history"]),
                            "external_plugins": st["ext_plugins"],
                            "chosen_tool": None,
                        }
                    )
                else:
                    st["alive"] = False
            else:
                step_active.append(st)

        # 2. Lockstep ReAct loop (`step_idx = 0..4`) against each session's own Rust `ScenarioMockExecutor`
        for step_idx in range(4):
            if not step_active:
                break
            d_cards: list[str] = []
            valid_step_states: list[dict[str, Any]] = []
            for st in step_active:
                fmt = st["env"].call(
                    {
                        "op": "format_step",
                        "history": st["history"],
                        "keep_tool": st["focus_tool"] if (turn_idx == 0 and step_idx == 0) else None,
                    }
                )
                if not fmt.get("ok"):
                    st["alive"] = False
                    continue
                tools_sig = "; ".join(c["compact_full"] for c in fmt["candidates"])
                hist_sig = " | ".join(f"{h['role']}: {h['content']}" for h in st["history"][-6:])
                hint = ""
                if st["bucket"] == "react" and step_idx == 0:
                    hint = " [MULTI-STEP: emit the FIRST required inspection/setup tool]"
                elif st["bucket"] == "react" and step_idx >= 1:
                    hint = " [MULTI-STEP: emit the NEXT required action tool using Result values, or reply() ONLY if all requested steps are done]"
                d_cards.append(f"[{len(valid_step_states)}]{hint}\nTools: {tools_sig}\nHistory: {hist_sig}")
                valid_step_states.append(st)

            if not valid_step_states:
                break

            d_req = (
                f"Task: AGENT_DECISIONS ({len(valid_step_states)} items). "
                f"Return JSON array of {len(valid_step_states)} Pythonic calls `<tool>(...)` or `reply()`:\n"
                + "\n\n".join(d_cards)
            )
            decisions = strata_batch_call(
                client,
                model,
                d_req,
                len(valid_step_states),
                temperature=0.1,
                max_tokens=56 * len(valid_step_states),
            )
            if decisions is None:
                for st in valid_step_states:
                    st["alive"] = False
                break

            next_step_active: list[dict[str, Any]] = []
            for st, raw_dec in zip(valid_step_states, decisions, strict=True):
                dec = raw_dec.strip()
                exec_res = st["env"].call(
                    {"op": "execute_decision", "raw_decision": dec, "history": st["history"]}
                )
                if not exec_res.get("ok"):
                    st["alive"] = False
                    continue

                canonical = exec_res["canonical"]
                if not exec_res["is_reply"] and step_idx >= 1:
                    prior_calls = []
                    for h in reversed(st["history"]):
                        if h["role"] == "user":
                            break
                        if h["role"] == "tool_call":
                            prior_calls.append(h["content"])
                    if canonical in prior_calls:
                        canonical = "reply()"
                        exec_res = {"ok": True, "is_reply": True, "canonical": "reply()"}

                # Reject `react` turn-0 sessions that stop after < 2 tools (ensures true multi-step chains!)
                if st["bucket"] == "react" and turn_idx == 0 and exec_res["is_reply"] and st["turn_tools"] < 2:
                    st["alive"] = False
                    continue

                chosen_name = None if exec_res["is_reply"] else exec_res["tool_name"]
                fmt_exact = st["env"].call(
                    {"op": "format_step", "history": st["history"], "keep_tool": chosen_name}
                )
                if not fmt_exact.get("ok"):
                    st["alive"] = False
                    continue

                emitted.append(
                    {
                        "kind": "agent_step",
                        "bucket": st["bucket"],
                        "session_id": st["sid"],
                        "turn_idx": turn_idx,
                        "step_idx": step_idx,
                        "system_prefix": fmt_exact["system_prefix"],
                        "prompt_suffix": fmt_exact["agent_suffix"],
                        "target": canonical,
                        "history": list(st["history"]),
                        "external_plugins": st["ext_plugins"],
                        "chosen_tool": chosen_name,
                    }
                )

                if exec_res["is_reply"]:
                    continue

                st["turn_tools"] += 1
                st["history"].append({"role": "tool_call", "content": canonical})
                st["history"].append({"role": "tool_result", "content": exec_res["tool_summary"]})

                # For single-tool buckets (`core:*`, `ambig:*`, `ext:*`) on turn 0, once the
                # requested tool succeeds (`turn_tools == 1`), emit clean `step 1 -> reply()`
                # termination immediately so single-action requests never hallucinate bonus tools!
                if turn_idx == 0 and st["bucket"].startswith(("core:", "ambig:", "ext:")):
                    fmt_done = st["env"].call({"op": "format_step", "history": st["history"]})
                    if fmt_done.get("ok"):
                        emitted.append(
                            {
                                "kind": "agent_step",
                                "bucket": st["bucket"],
                                "session_id": st["sid"],
                                "turn_idx": turn_idx,
                                "step_idx": 1,
                                "system_prefix": fmt_done["system_prefix"],
                                "prompt_suffix": fmt_done["agent_suffix"],
                                "target": "reply()",
                                "history": list(st["history"]),
                                "external_plugins": st["ext_plugins"],
                                "chosen_tool": None,
                            }
                        )
                    continue

                next_step_active.append(st)

            step_active = next_step_active

        # 3. Finalize assistant replies (batched LLM micro-replies for 0-tool turns, Rust synthesis for tool turns)
        zero_tool_states = [s for s in turn_active if s["alive"] and s.get("turn_tools", 0) == 0]
        if zero_tool_states:
            r_cards = [
                f"[{i}] Category={s['bucket']} | State={s['world_summary']} | User={s['last_user']}"
                for i, s in enumerate(zero_tool_states)
            ]
            r_req = (
                f"Task: ENGLISH_REPLIES ({len(zero_tool_states)} items). "
                f"Return JSON array of {len(zero_tool_states)} concise 1-2 sentence replies:\n"
                + "\n".join(r_cards)
            )
            replies = strata_batch_call(
                client,
                model,
                r_req,
                len(zero_tool_states),
                temperature=0.35,
                max_tokens=64 * len(zero_tool_states),
            )
            if replies is not None:
                for st, rep in zip(zero_tool_states, replies, strict=True):
                    clean_rep = rep.replace("```", "").strip()
                    fmt_rep = st["env"].call({"op": "format_step", "history": st["history"]})
                    if clean_rep and fmt_rep.get("ok"):
                        emitted.append(
                            {
                                "kind": "reply_gen",
                                "bucket": st["bucket"],
                                "session_id": st["sid"],
                                "turn_idx": turn_idx,
                                "step_idx": 0,
                                "system_prefix": fmt_rep["system_prefix"],
                                "prompt_suffix": fmt_rep["reply_suffix"],
                                "target": clean_rep,
                            }
                        )
                        st["history"].append({"role": "assistant", "content": clean_rep})
                    else:
                        st["history"].append({"role": "assistant", "content": "System is online and ready."})

        for st in turn_active:
            if st["alive"] and st.get("turn_tools", 0) > 0:
                syn = st["env"].call({"op": "synthesize_reply", "history": st["history"]})
                reply_txt = syn.get("reply", "Done.")
                if st["rng"].random() < 0.18:
                    fmt_rep = st["env"].call({"op": "format_step", "history": st["history"]})
                    if fmt_rep.get("ok"):
                        emitted.append(
                            {
                                "kind": "reply_gen",
                                "bucket": f"{st['bucket']}:summary",
                                "session_id": st["sid"],
                                "turn_idx": turn_idx,
                                "step_idx": st["turn_tools"],
                                "system_prefix": fmt_rep["system_prefix"],
                                "prompt_suffix": fmt_rep["reply_suffix"],
                                "target": reply_txt,
                            }
                        )
                st["history"].append({"role": "assistant", "content": reply_txt})

    return emitted


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate closed-loop Strata + MockOs organic rollouts.")
    ap.add_argument("--sessions", type=int, default=4000, help="Target closed-loop sessions")
    ap.add_argument("--cohort-size", type=int, default=8, help="Independent MockOs worlds per Strata batch")
    ap.add_argument("--workers", type=int, default=2, help="Concurrent workers (<=2 keeps DFlash2 active)")
    ap.add_argument("--base-url", default=os.environ.get("STRATA_BASE_URL", "http://127.0.0.1:8080/v1"))
    ap.add_argument("--model", default="qwen3.8-flash-next-iq3_s")
    ap.add_argument(
        "--env-bin",
        default=str(REPO_ROOT / "target-prompt-eval" / "release" / "svc0-train-env"),
    )
    ap.add_argument(
        "--out",
        type=pathlib.Path,
        default=REPO_ROOT / "artifacts" / "train" / "rollouts.jsonl",
    )
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("--focus-tools", default="", help="Optional comma-separated tools to top up")
    args = ap.parse_args()
    focus_override = [t.strip() for t in args.focus_tools.split(",") if t.strip()] or None

    args.out.parent.mkdir(parents=True, exist_ok=True)
    guard = leak_guard.HeldOutLeakGuard.from_datasets_dir()
    dedup = PromptDedupIndex(guard, max_jaccard=0.68)

    seen_sids: set[int] = set()
    existing_steps = 0
    if args.out.exists():
        for line in args.out.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            seen_sids.add(int(rec["session_id"]))
            existing_steps += 1
        if seen_sids:
            print(f"[rollout] Resuming from {len(seen_sids)} completed sessions ({existing_steps} steps)")

    all_cohorts = [
        list(range(i, min(i + args.cohort_size, args.sessions)))
        for i in range(0, args.sessions, args.cohort_size)
    ]
    cohorts = [c for c in all_cohorts if not any(sid in seen_sids for sid in c)]
    if not cohorts:
        print(f"[rollout] Already completed all {len(all_cohorts)} cohorts ({existing_steps} steps).")
        return

    tls = threading.local()
    envs_to_close: list[RustTrainEnvClient] = []
    envs_lock = threading.Lock()

    def get_worker_handles() -> tuple[list[RustTrainEnvClient], OpenAI]:
        if not hasattr(tls, "envs"):
            envs = [RustTrainEnvClient(args.env_bin) for _ in range(args.cohort_size)]
            cli = OpenAI(base_url=args.base_url, api_key="strata-local", timeout=90.0)
            tls.envs = envs
            tls.cli = cli
            with envs_lock:
                envs_to_close.extend(envs)
        return tls.envs, tls.cli

    write_lock = threading.Lock()
    total_steps = existing_steps
    new_steps = 0
    done_cohorts = 0
    t0 = time.monotonic()

    try:
        with args.out.open("a", encoding="utf-8") as out_f:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = [
                    pool.submit(
                        lambda batch=c: run_cohort_sessions(
                            batch,
                            args.cohort_size,
                            args.seed,
                            get_worker_handles()[0],
                            get_worker_handles()[1],
                            args.model,
                            dedup,
                            focus_override,
                        )
                    )
                    for c in cohorts
                ]
                for fut in as_completed(futs):
                    try:
                        recs = fut.result()
                    except Exception as exc:
                        print(f"[rollout] cohort error: {exc}", file=sys.stderr)
                        continue
                    with write_lock:
                        done_cohorts += 1
                        for r in recs:
                            out_f.write(json.dumps(r) + "\n")
                            total_steps += 1
                            new_steps += 1
                        out_f.flush()
                        if done_cohorts % 5 == 0 or done_cohorts == len(cohorts):
                            dt = max(0.1, time.monotonic() - t0)
                            print(
                                f"[rollout] cohorts={done_cohorts}/{len(cohorts)} "
                                f"steps={total_steps} ({new_steps / dt:.2f} steps/s) "
                                f"blocked_leaks={dedup.rejected_leaks} blocked_dups={dedup.rejected_dups}",
                                flush=True,
                            )
    finally:
        for e in envs_to_close:
            e.close()


if __name__ == "__main__":
    main()
