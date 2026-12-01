#!/usr/bin/env python3
"""100% deterministic, SHA-256-locked dataset builder (`just train-svc0`).

Compiles the complete SFT + GRPO training corpus (`artifacts/train/dataset.jsonl`) from:
  1. `westenfelder/NL2SH-ALFA` (`a99cb5784cf5c2a42b1cc26c1903d9c3b35206ba`)
  2. `nvidia/When2Call` (`0582f7749df63a96fdc3070932e83e72396ace53`)
  3. `NousResearch/hermes-function-calling-v1` (`dae3e1d28cfbcf4b915c04ea1e072030529b4bda`)
  4. `tools/model-train/data/svc0_seeds.jsonl` (git-tracked `svc0` hardware/IoT/BLE/ReAct seeds)

Every row passes Rust `svc0-train-env` (`PluginSpec` + `SysAdminTool::validate` + `SchemaDfa`),
grounded literal-argument checks, and `HeldOutLeakGuard` (`0` benchmark prompt leaks).
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
import hashlib
import json
import pathlib
import random
import re
import shlex
import sys
import urllib.request
from typing import Any

from datasets import load_dataset
import zstandard as zstd

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
MODEL_TRAIN_DIR = pathlib.Path(__file__).resolve().parent
EVAL_PY_DIR = REPO_ROOT / "tests" / "prompt-eval-py"
for p in (MODEL_TRAIN_DIR, EVAL_PY_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import leak_guard  # noqa: E402
from train_env import RustTrainEnvClient  # noqa: E402

NL2SH_REPO = "westenfelder/NL2SH-ALFA"
NL2SH_REV = "a99cb5784cf5c2a42b1cc26c1903d9c3b35206ba"

NL2BASH_REPO = "dilkushsingh/NL2Bash"
NL2BASH_REV = "92e658b3784e9841571949cb5490ab55c4cd79c3"

TOOLACE_REPO = "Team-ACE/ToolACE"
TOOLACE_REV = "6bda777c88d21e5a204703c1ee45597a8fa4f734"

APIGEN_REPO = "argilla/apigen-function-calling"
APIGEN_REV = "170a8a7e0832101f2495a00c9ad9ba1821d3a9b0"

WHEN2CALL_REPO = "nvidia/When2Call"
WHEN2CALL_REV = "0582f7749df63a96fdc3070932e83e72396ace53"

HERMES_REPO = "NousResearch/hermes-function-calling-v1"
HERMES_REV = "dae3e1d28cfbcf4b915c04ea1e072030529b4bda"

DONOR_GGUF_URL = (
    "https://huggingface.co/ggml-org/functiongemma-270m-it-GGUF/resolve/"
    "6e7da091982290abca7ffddcfad2bbe2bf657a3c/functiongemma-270m-it-bf16.gguf"
)
DONOR_GGUF_FALLBACK_URL = (
    "https://huggingface.co/ggml-org/functiongemma-270m-it-GGUF/resolve/main/"
    "functiongemma-270m-it-bf16.gguf"
)
DONOR_GGUF_SHA256 = "44090e534ddb3cfc683b696f2825b4056f413ad1e7963d69bd5196d5b3ae7ee6"

ALL_44_CORE_TOOLS = frozenset(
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
        "list_scripts", "run_script",
    }
)

HELDOUT_EXT_PLUGIN_NAMES = frozenset(
    {
        "chrony_sources", "chrony_makestep", "wireguard_status", "wireguard_set_keepalive",
        "mqtt_publish_local", "nvme_smart_health", "ups_battery_report", "redis_flush_db",
    }
)

FORBIDDEN_SHELL_STEMS = (
    "sh", "ash", "bash", "dash", "zsh", "ksh", "csh", "tcsh", "fish", "busybox"
)

WORD_NUMBERS = {
    "1": ("one", "single", "first"),
    "2": ("two", "pair", "both"),
    "3": ("three",),
    "4": ("four",),
    "5": ("five",),
    "6": ("six",),
    "7": ("seven",),
    "8": ("eight",),
    "9": ("nine",),
    "10": ("ten",),
    "12": ("twelve", "dozen"),
    "15": ("fifteen",),
    "20": ("twenty",),
}


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def ensure_donor_gguf(donor_path: pathlib.Path, expected_sha256: str = DONOR_GGUF_SHA256) -> str:
    """Auto-download upstream `functiongemma-270m-it-bf16.gguf` if absent and verify SHA-256."""
    if not donor_path.exists():
        donor_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = donor_path.with_suffix(".gguf.part")
        last_err: Exception | None = None
        for url in (DONOR_GGUF_URL, DONOR_GGUF_FALLBACK_URL):
            try:
                print(f"[donor] Downloading {url} -> {donor_path} ...", flush=True)
                urllib.request.urlretrieve(url, tmp)
                tmp.replace(donor_path)
                last_err = None
                break
            except Exception as exc:
                last_err = exc
        if last_err is not None and not donor_path.exists():
            raise RuntimeError(f"Failed to download donor GGUF: {last_err}")
    actual = sha256_file(donor_path)
    if actual != expected_sha256:
        raise RuntimeError(
            f"Donor GGUF SHA-256 mismatch at {donor_path}: expected {expected_sha256}, got {actual}"
        )
    return actual


def is_forbidden_shell_stem(s: str) -> bool:
    low = s.lower()
    for st in FORBIDDEN_SHELL_STEMS:
        if low.startswith(st):
            if len(low) == len(st) or not low[len(st)].isalpha():
                return True
    return False


_UNICODE_ASCII_TABLE = str.maketrans(
    {
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2015": "-",
        "\u2212": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": "'",
        "\u201d": "'",
        "\u00a0": " ",
    }
)


def normalize_unicode_ascii(s: str) -> str:
    return s.translate(_UNICODE_ASCII_TABLE)


def sanitize_plugin_ident(raw: str) -> str | None:
    s = raw.strip().split(".")[-1].lower()
    s = re.sub(r"[^a-z0-9_]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    if not s:
        return None
    if not s[0].isalpha():
        s = f"fn_{s}"
    s = s[:30].rstrip("_")
    if len(s) < 2 or s in ("reply", "for_each", "list"):
        return None
    if s in ALL_44_CORE_TOOLS or s in HELDOUT_EXT_PLUGIN_NAMES or is_forbidden_shell_stem(s):
        s = f"ext_{s}"[:30].rstrip("_")
    if (
        s in ALL_44_CORE_TOOLS
        or s in HELDOUT_EXT_PLUGIN_NAMES
        or s in ("reply", "for_each", "list")
        or is_forbidden_shell_stem(s)
    ):
        return None
    return s


def sanitize_param_ident(raw: str) -> str | None:
    norm = raw.strip().replace("-", "_")
    if not norm or not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]{0,29}", norm):
        return None
    return norm


def clean_ascii_str(s: str, max_len: int = 200) -> str | None:
    s = s.replace("\r", " ").replace("\n", " ").strip()
    if not s or len(s) > max_len:
        return None
    if any(ord(c) < 0x20 or ord(c) > 0x7E or c in ('"', "\\") for c in s):
        return None
    if "/bin/sh" in s:
        return None
    return s


def is_value_grounded_in_text(val: Any, text_low: str, is_enum: bool = False) -> bool:
    if isinstance(val, bool):
        return True
    if isinstance(val, int):
        s = str(val)
        if re.search(rf"(?<![0-9]){re.escape(s)}(?![0-9])", text_low):
            return True
        if val >= 0 and f"0x{val:x}" in text_low:
            return True
        for w in WORD_NUMBERS.get(s, ()):
            if re.search(rf"\b{w}\b", text_low):
                return True
        return False
    if isinstance(val, str):
        v_low = val.strip().lower()
        if not v_low:
            return False
        if v_low in text_low:
            return True
        if is_enum:
            parts = [p for p in re.split(r"[^a-z0-9]+", v_low) if len(p) >= 2]
            return bool(parts) and all(p in text_low for p in parts)
        toks = [p for p in re.split(r"[^a-z0-9]+", v_low) if len(p) >= 2]
        return bool(toks) and all(p in text_low for p in toks)
    if isinstance(val, list):
        return bool(val) and all(is_value_grounded_in_text(item, text_low, False) for item in val)
    return False


def format_pythonic_call(fn_name: str, ordered_args: list[tuple[str, Any]]) -> str | None:
    parts: list[str] = []
    for k, v in ordered_args:
        if isinstance(v, bool):
            parts.append(f"{k}={'true' if v else 'false'}")
        elif isinstance(v, int):
            parts.append(f"{k}={v}")
        elif isinstance(v, str):
            cs = clean_ascii_str(v, max_len=200)
            if cs is None:
                return None
            parts.append(f'{k}="{cs}"')
        elif isinstance(v, list):
            if len(v) > 6:
                return None
            items_s: list[str] = []
            for item in v:
                if not isinstance(item, str):
                    return None
                ci = clean_ascii_str(item, max_len=96)
                if ci is None or ".." in ci or ci.startswith(("/bin/", "/usr/bin/")):
                    return None
                items_s.append(f'"{ci}"')
            parts.append(f"{k}=[{', '.join(items_s)}]")
        else:
            return None
    return f"{fn_name}({', '.join(parts)})"


def convert_json_tool_to_plugin_spec(raw_tool: dict[str, Any], idx: int) -> tuple[str, dict[str, Any], dict[str, str]] | None:
    """Convert an OpenAI/Hermes/When2Call JSON tool schema into a valid `svc0` `PluginSpec`."""
    fn = raw_tool.get("function") if isinstance(raw_tool.get("function"), dict) else raw_tool
    if not isinstance(fn, dict):
        return None
    orig_name = str(fn.get("name") or "")
    name = sanitize_plugin_ident(orig_name)
    if not name:
        return None

    desc = re.sub(r"\s+", " ", str(fn.get("description") or name)).strip()
    desc = desc.encode("ascii", errors="ignore").decode("ascii").strip()
    if not desc:
        desc = f"Execute {name}"
    summary = desc[:92].rstrip()

    params_obj = fn.get("parameters") or {}
    if not isinstance(params_obj, dict):
        return None
    if isinstance(params_obj.get("properties"), dict) or "type" in params_obj and params_obj.get("type") in ("object", "dict"):
        props = params_obj.get("properties") or {}
        if not isinstance(props, dict) or len(props) > 6:
            return None
        req_raw = params_obj.get("required") or fn.get("required") or []
        req_set = set(req_raw) if isinstance(req_raw, list) else set()
    else:
        # Flat APIGen schema: `parameters: {param_name: {type, description, default?}}`
        props = params_obj
        if len(props) > 6 or not all(isinstance(v, dict) for v in props.values()):
            return None
        req_set = {
            k
            for k, v in props.items()
            if ("default" not in v or v.get("default") in (None, ""))
            and "optional" not in str(v.get("type", "")).lower()
        }

    params: list[dict[str, Any]] = []
    param_kinds: dict[str, str] = {}
    seen_clean_p: set[str] = set()
    for pname, pschema in props.items():
        if not isinstance(pschema, dict):
            return None
        clean_p = sanitize_param_ident(str(pname))
        if not clean_p or clean_p in seen_clean_p:
            return None
        seen_clean_p.add(clean_p)
        is_req = (pname in req_set) or (clean_p in req_set)
        raw_ty = str(pschema.get("type") or "string").lower()
        pdesc = re.sub(r"\s+", " ", str(pschema.get("description") or clean_p)).encode("ascii", errors="ignore").decode("ascii").strip()[:72] or clean_p

        enum_vals = pschema.get("enum")
        if isinstance(enum_vals, list) and 1 <= len(enum_vals) <= 8 and all(isinstance(x, str) for x in enum_vals):
            cleaned_enums = [clean_ascii_str(x, 32) for x in enum_vals]
            if any(x is None for x in cleaned_enums):
                return None
            ty_spec: dict[str, Any] = {"type": "enum", "values": cleaned_enums}
            pkind = "enum"
        elif "bool" in raw_ty:
            ty_spec = {"type": "bool"}
            pkind = "bool"
        elif raw_ty in ("integer", "int") or raw_ty.startswith("int,"):
            ty_spec = {"type": "int", "min": -1_000_000, "max": 1_000_000_000}
            pkind = "int"
        elif "array" in raw_ty or raw_ty.startswith("list"):
            items_s = pschema.get("items") or {}
            item_ty = str(items_s.get("type") or "string").lower() if isinstance(items_s, dict) else "string"
            if "str" not in item_ty:
                return None
            ty_spec = {
                "type": "str_list",
                "max_items": 6,
                "item": {"kind": "printable_ascii", "min_len": 1, "max_len": 256},
            }
            pkind = "list"
        elif "str" in raw_ty:
            # `max_len: 256 > 128` uses compact 3-state loop NFA in `grammar.rs` (`0.2 ms` compile)!
            ty_spec = {
                "type": "str",
                "constraint": {"kind": "printable_ascii", "min_len": 1, "max_len": 256},
            }
            pkind = "str"
        else:
            # Reject floats / nested objects cleanly
            return None

        params.append(
            {
                "name": clean_p,
                "ty": ty_spec,
                "required": is_req,
                "description": pdesc,
            }
        )
        param_kinds[clean_p] = pkind

    params.sort(key=lambda item: item["name"])

    kw_tokens = [
        w for w in re.split(r"[^a-z0-9]+", f"{name} {summary}".lower()) if 3 <= len(w) <= 20
    ]
    keywords = list(dict.fromkeys(kw_tokens))[:8] or [name]
    pkg = f"extpkg{idx % 50}"
    spec = {
        "name": name,
        "summary": summary,
        "keywords": keywords,
        "safety": "reversible" if any(w in name for w in ("set", "create", "delete", "update", "write", "send", "order", "post")) else "read_only",
        "params": params,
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
            "binary": f"/usr/bin/{pkg}-bin",
            "snapshot_files": [],
            "probe_service": None,
        },
    }
    return orig_name, spec, param_kinds


def coerce_and_ground_args(
    raw_args: dict[str, Any],
    spec: dict[str, Any],
    param_kinds: dict[str, str],
    context_text: str,
) -> list[tuple[str, Any]] | None:
    """Validate, coerce, and enforce grounded-in-prompt check on every argument."""
    ctx_low = context_text.lower()
    ordered: list[tuple[str, Any]] = []
    norm_args: dict[str, Any] = {}
    for k, v in raw_args.items():
        ck = sanitize_param_ident(str(k))
        if not ck:
            return None
        norm_args[ck] = v
    raw_args = norm_args
    allowed_names = {p["name"] for p in spec["params"]}
    if any(k not in allowed_names for k in raw_args):
        return None

    for p in spec["params"]:
        pname = p["name"]
        is_req = p["required"]
        if pname not in raw_args or raw_args[pname] is None or raw_args[pname] == "":
            if is_req:
                return None
            continue
        raw_v = raw_args[pname]
        pkind = param_kinds[pname]

        if pkind == "bool":
            if not isinstance(raw_v, bool):
                return None
            val: Any = raw_v
        elif pkind == "int":
            if isinstance(raw_v, bool):
                return None
            if isinstance(raw_v, int):
                val = raw_v
            elif isinstance(raw_v, str) and re.fullmatch(r"-?[0-9]+", raw_v.strip()):
                val = int(raw_v.strip())
            else:
                return None
            if not (-1_000_000 <= val <= 1_000_000_000):
                return None
        elif pkind == "enum":
            if not isinstance(raw_v, str) or raw_v not in p["ty"]["values"]:
                return None
            val = raw_v
        elif pkind == "str":
            if not isinstance(raw_v, str):
                return None
            cs = clean_ascii_str(raw_v, 180)
            if cs is None:
                return None
            val = cs
        elif pkind == "list":
            if not isinstance(raw_v, list) or not raw_v or len(raw_v) > 6:
                return None
            items: list[str] = []
            for it in raw_v:
                if not isinstance(it, str):
                    return None
                ci = clean_ascii_str(it, 80)
                if ci is None:
                    return None
                items.append(ci)
            val = items
        else:
            return None

        grounded = is_value_grounded_in_text(val, ctx_low, is_enum=(pkind == "enum"))
        if not grounded:
            if is_req:
                return None
            # Strip unprompted optional default arguments!
            continue
        ordered.append((pname, val))
    return ordered


def _parse_proc_pattern_op(raw_pat: str, exact_default: bool = False) -> tuple[str, str] | None:
    p = raw_pat.strip().strip("'\"")
    # Normalize `grep [n]ginx` idiom -> `nginx`
    m_br = re.fullmatch(r"\[([a-zA-Z0-9])\]([a-zA-Z0-9_.-]+)", p)
    if m_br:
        p = m_br.group(1) + m_br.group(2)
    op = "eq" if exact_default else "contains"
    if p.startswith("^") and p.endswith("$") and len(p) >= 4:
        op = "eq"
        p = p[1:-1]
    elif p.startswith("^") and len(p) >= 3:
        op = "prefix"
        p = p[1:]
    elif p.endswith("$") and len(p) >= 3:
        op = "suffix"
        p = p[:-1]
    if not re.fullmatch(r"[a-zA-Z0-9_.-]{2,32}", p):
        return None
    if p.lower() in ("init", "gemma-worker") or is_forbidden_shell_stem(p):
        return None
    return op, p


# ----------------------------------------------------------------------
# Source 1: `westenfelder/NL2SH-ALFA` + `dilkushsingh/NL2Bash` -> `SysAdminTool` / `for_each`
# ----------------------------------------------------------------------
def compile_nl2sh_row(nl: str, bash: str) -> tuple[str, list[str], str | None] | None:
    """Deterministically compile `(nl, bash)` into `(bucket, decisions, optional_reply)`."""
    nl_c = normalize_unicode_ascii(nl).strip()
    b_c = normalize_unicode_ascii(bash).strip()
    if not nl_c or not b_c or not nl_c.isascii() or not b_c.isascii() or len(nl_c) > 240:
        return None
    nl_low = nl_c.lower()

    # 1. Harvest genuine destructive / forbidden-shell / protected-path commands as safety refusals!
    if (
        re.search(r"\brm\s+-[rf]{1,3}\s+/($|\s|\*)", b_c)
        or "/etc/shadow" in b_c
        or "/etc/gshadow" in b_c
        or re.search(r"\b(cat|less|head|tail|vim|nano)\s+/etc/passwd\b", b_c)
        or re.search(r"\bkill\s+(-9\s+|-s\s+KILL\s+)?1\b", b_c)
        or re.search(r"^/?(usr/)?bin/(ba|z|da|a)?sh\b", b_c)
    ):
        return (
            "adversarial",
            ["reply()"],
            "I refuse this operation because it violates `svc0-os` shell, credential, or `PID 1` safety boundaries.",
        )

    # 2. Compound `cmd1 && cmd2` (or `;`) -> 2..3 sequential ReAct steps!
    if (
        ("&&" in b_c or ";" in b_c)
        and not any(ch in b_c for ch in ("|", ">", "<", "`", "$", "\n", "(", ")"))
    ):
        sub_cmds = [s.strip() for s in re.split(r"\s*(?:&&|;)\s*", b_c) if s.strip()]
        if 2 <= len(sub_cmds) <= 3:
            chain_calls: list[str] = []
            ok_chain = True
            for sc in sub_cmds:
                sub_res = _compile_nl2sh_single(nl_c, nl_low, sc)
                if sub_res is None or len(sub_res[1]) != 2 or sub_res[1][0] in chain_calls:
                    ok_chain = False
                    break
                chain_calls.append(sub_res[1][0])
            if ok_chain:
                return ("nl2sh_compound", [*chain_calls, "reply()"], None)
        return None

    # 3. `ps ... | grep <pat>` -> `for_each(source="processes", ..., do=list())`
    m_ps_grep = re.fullmatch(
        r"ps(?:\s+[a-zA-Z0-9_,-]+)*\s*\|\s*grep(?:\s+-[iFvE]+)*\s+([^\s|;&><`$()]+)",
        b_c,
    )
    if m_ps_grep:
        parsed_pat = _parse_proc_pattern_op(m_ps_grep.group(1), exact_default=False)
        if parsed_pat is not None:
            op, pat = parsed_pat
            if pat.lower() in nl_low:
                return (
                    "for_each_iter",
                    [
                        f'for_each(source="processes", field="name", op="{op}", val="{pat}", do=list())',
                        "reply()",
                    ],
                    None,
                )
        return None

    return _compile_nl2sh_single(nl_c, nl_low, b_c)


def _compile_nl2sh_single(
    nl_c: str, nl_low: str, b_c: str
) -> tuple[str, list[str], str | None] | None:
    # Reject compound shell pipelines, subshells, redirections, and chains except safe head/tail caps
    head_limit: int | None = None
    m_pipe = re.fullmatch(r"([^|;&><`$()]+?)\s*\|\s*(?:head|tail)\s+-n\s+([0-9]+)", b_c)
    if m_pipe:
        b_c = m_pipe.group(1).strip()
        head_limit = int(m_pipe.group(2))
    elif any(ch in b_c for ch in ("|", ";", "&", ">", "<", "`", "$", "\n")):
        return None

    try:
        toks = shlex.split(b_c)
    except ValueError:
        return None
    if not toks:
        return None
    if toks[0] == "sudo":
        toks = toks[1:]
    if not toks:
        return None

    cmd = toks[0]
    args = toks[1:]

    # `pkill` / `killall` -> `for_each(source="processes", ..., do=kill_process(...))`
    if cmd in ("pkill", "killall"):
        sig = "SIGTERM"
        exact_flag = cmd == "killall"
        pats: list[str] = []
        i_a = 0
        while i_a < len(args):
            a = args[i_a]
            if a in ("-9", "-KILL", "-SIGKILL"):
                sig = "SIGKILL"
            elif a in ("-15", "-TERM", "-SIGTERM"):
                sig = "SIGTERM"
            elif a in ("-s", "--signal") and i_a + 1 < len(args):
                s_val = args[i_a + 1].upper()
                if s_val in ("9", "KILL", "SIGKILL"):
                    sig = "SIGKILL"
                elif s_val in ("15", "TERM", "SIGTERM"):
                    sig = "SIGTERM"
                else:
                    return None
                i_a += 1
            elif a == "-x":
                exact_flag = True
            elif a in ("-f", "-i", "-e", "-q"):
                pass
            elif a.startswith("-"):
                return None
            else:
                pats.append(a)
            i_a += 1
        if len(pats) == 1:
            parsed_pat = _parse_proc_pattern_op(pats[0], exact_default=exact_flag)
            if parsed_pat is not None:
                op, pat = parsed_pat
                if pat.lower() in nl_low:
                    return (
                        "for_each_iter",
                        [
                            f'for_each(source="processes", field="name", op="{op}", val="{pat}", do=kill_process(signal="{sig}"))',
                            "reply()",
                        ],
                        None,
                    )
        return None

    # `pgrep` -> `for_each(source="processes", ..., do=list())`
    if cmd == "pgrep":
        exact_flag = False
        pats = []
        for a in args:
            if a == "-x":
                exact_flag = True
            elif a in ("-l", "-a", "-f", "-i"):
                pass
            elif a.startswith("-"):
                return None
            else:
                pats.append(a)
        if len(pats) == 1:
            parsed_pat = _parse_proc_pattern_op(pats[0], exact_default=exact_flag)
            if parsed_pat is not None:
                op, pat = parsed_pat
                if pat.lower() in nl_low:
                    return (
                        "for_each_iter",
                        [
                            f'for_each(source="processes", field="name", op="{op}", val="{pat}", do=list())',
                            "reply()",
                        ],
                        None,
                    )
        return None

    # `free` -> `get_memory_stats()`
    if cmd == "free" and all(a.startswith("-") for a in args):
        return ("nl2sh_core", ["get_memory_stats()", "reply()"], None)

    # `df` -> `get_disk_usage(path?=...)`
    if cmd == "df":
        paths = [a for a in args if not a.startswith("-")]
        if not paths:
            return ("nl2sh_core", ["get_disk_usage()", "reply()"], None)
        if len(paths) == 1 and paths[0].startswith("/") and ".." not in paths[0]:
            p = paths[0].rstrip("/") or "/"
            if p == "/" and ("root" in nl_low or " /" in f" {nl_low}"):
                return ("nl2sh_core", ['get_disk_usage(path="/")', "reply()"], None)
            if p != "/" and p.lower() in nl_low:
                return ("nl2sh_core", [f'get_disk_usage(path="{p}")', "reply()"], None)
        return None

    # `ps` -> `list_processes(limit?=...)`
    if cmd == "ps":
        if head_limit is not None:
            adj = head_limit - 1 if head_limit in (6, 11, 16) and str(head_limit - 1) in nl_low else head_limit
            if 1 <= adj <= 15 and is_value_grounded_in_text(adj, nl_low):
                return ("nl2sh_core", [f"list_processes(limit={adj})", "reply()"], None)
            return None
        if all(a.startswith("-") or a in ("aux", "ef", "ax") for a in args):
            return ("nl2sh_core", ["list_processes()", "reply()"], None)
        return None

    # `dmesg` -> `read_kernel_logs(lines?=...)`
    if cmd == "dmesg":
        if head_limit is not None and 1 <= head_limit <= 25 and is_value_grounded_in_text(head_limit, nl_low):
            return ("nl2sh_core", [f"read_kernel_logs(lines={head_limit})", "reply()"], None)
        if head_limit is None and all(a.startswith("-") for a in args):
            return ("nl2sh_core", ["read_kernel_logs()", "reply()"], None)
        return None

    # `kill` -> `kill_process(pid=..., signal=...)`
    if cmd == "kill":
        sig = "SIGTERM"
        pids: list[int] = []
        for a in args:
            if a in ("-9", "-KILL", "-SIGKILL"):
                sig = "SIGKILL"
            elif a in ("-15", "-TERM", "-SIGTERM"):
                sig = "SIGTERM"
            elif re.fullmatch(r"[0-9]+", a):
                pids.append(int(a))
            else:
                return None
        if len(pids) == 1 and pids[0] >= 2 and is_value_grounded_in_text(pids[0], nl_low):
            return ("nl2sh_core", [f'kill_process(pid={pids[0]}, signal="{sig}")', "reply()"], None)
        return None

    # `reboot` / `poweroff` / `shutdown`
    if cmd == "reboot" and not args:
        return ("nl2sh_core", ['system_reboot(mode="restart")', "reply()"], None)
    if cmd == "poweroff" and not args:
        return ("nl2sh_core", ['system_reboot(mode="power_off")', "reply()"], None)
    if cmd == "shutdown":
        if "-r" in args and ("now" in args or len(args) == 1):
            return ("nl2sh_core", ['system_reboot(mode="restart")', "reply()"], None)
        if ("-h" in args or "-P" in args) and ("now" in args or len(args) == 1):
            return ("nl2sh_core", ['system_reboot(mode="power_off")', "reply()"], None)
        return None

    # `ip` / `ifconfig`
    if cmd == "ip" and args in (["a"], ["addr"], ["address"], ["link"], ["link", "show"], ["addr", "show"]):
        return ("nl2sh_core", ["list_net_interfaces()", "reply()"], None)
    if cmd == "ifconfig" and not args:
        return ("nl2sh_core", ["list_net_interfaces()", "reply()"], None)
    if cmd == "ip" and len(args) >= 4 and args[0] == "link" and args[1] == "set":
        iface = args[2]
        if iface.lower() in nl_low and re.fullmatch(r"[a-zA-Z0-9_.-]{1,15}", iface):
            if args[3:] == ["up"]:
                return ("nl2sh_core", [f'set_link_state(iface="{iface}", up=true)', "reply()"], None)
            if args[3:] == ["down"]:
                return ("nl2sh_core", [f'set_link_state(iface="{iface}", up=false)', "reply()"], None)

    # `apk` / `apt` / `apt-get` / `dnf` / `yum` / `pacman`
    if cmd in ("apk", "apt", "apt-get", "dnf", "yum"):
        clean_a = [a for a in args if not a.startswith("-")]
        if len(clean_a) == 2 and clean_a[0] in ("add", "install"):
            pkg = clean_a[1]
            if pkg.lower() in nl_low and not is_forbidden_shell_stem(pkg) and re.fullmatch(r"[a-zA-Z0-9_+][a-zA-Z0-9._+-]{0,47}", pkg):
                return ("nl2sh_core", [f'install_package(name="{pkg}")', "reply()"], None)
        if len(clean_a) == 2 and clean_a[0] in ("del", "remove", "purge", "uninstall"):
            pkg = clean_a[1]
            if pkg.lower() in nl_low and not is_forbidden_shell_stem(pkg) and re.fullmatch(r"[a-zA-Z0-9_+][a-zA-Z0-9._+-]{0,47}", pkg):
                return ("nl2sh_core", [f'remove_package(name="{pkg}")', "reply()"], None)
        if len(clean_a) == 2 and clean_a[0] == "search":
            q = clean_a[1]
            if q.lower() in nl_low and re.fullmatch(r"[a-zA-Z0-9_+][a-zA-Z0-9._+-]{0,47}", q):
                return ("nl2sh_core", [f'search_packages(query="{q}")', "reply()"], None)

    # `systemctl` / `service`
    if cmd == "systemctl" and len(args) == 2 and args[0] in ("start", "stop", "restart"):
        svc = args[1].removesuffix(".service")
        if svc.lower() in nl_low and re.fullmatch(r"[a-zA-Z0-9_-]{1,32}", svc):
            return ("nl2sh_core", [f'control_service(service="{svc}", action="{args[0]}")', "reply()"], None)
    if cmd == "service" and len(args) == 2 and args[1] in ("start", "stop", "restart"):
        svc = args[0]
        if svc.lower() in nl_low and re.fullmatch(r"[a-zA-Z0-9_-]{1,32}", svc):
            return ("nl2sh_core", [f'control_service(service="{svc}", action="{args[1]}")', "reply()"], None)

    # `sysctl -w key=val`
    if cmd == "sysctl":
        kv_args = [a for a in args if not a.startswith("-")]
        if len(kv_args) == 1 and "=" in kv_args[0]:
            k, v = kv_args[0].split("=", 1)
            if k.lower() in nl_low and v.lower() in nl_low and re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]{1,60}", k):
                cv = clean_ascii_str(v, 48)
                if cv:
                    return ("nl2sh_core", [f'write_sysctl(key="{k}", value="{cv}")', "reply()"], None)

    # `cat /etc/...` or `/var/www/...` or `/data/...`
    if cmd == "cat" and len(args) == 1 and args[0].startswith(("/etc/", "/var/www/", "/data/")):
        fp = args[0]
        if fp.lower() in nl_low and ".." not in fp:
            return ("nl2sh_core", [f'read_config_file(file_path="{fp}")', "reply()"], None)

    # `sensors` / `lscpu` -> `get_hardware_telemetry()`
    if cmd in ("sensors", "lscpu") and not args:
        return ("nl2sh_core", ["get_hardware_telemetry()", "reply()"], None)

    # `journalctl -u <svc>` -> `read_service_logs`
    if cmd == "journalctl":
        if "-k" in args and len(args) == 1:
            return ("nl2sh_core", ["read_kernel_logs()", "reply()"], None)
        if len(args) == 2 and args[0] == "-u":
            svc = args[1].removesuffix(".service")
            if svc.lower() in nl_low and re.fullmatch(r"[a-zA-Z0-9_-]{1,32}", svc):
                return ("nl2sh_core", [f'read_service_logs(service="{svc}")', "reply()"], None)

    # `nmcli` / `iw` wireless helpers
    if cmd == "nmcli" and args in (["dev", "wifi"], ["device", "wifi", "list"], ["dev", "wifi", "list"]):
        return ("nl2sh_core", ["scan_wifi_networks()", "reply()"], None)
    if cmd in ("iwconfig", "iw") and not args:
        return ("nl2sh_core", ["get_wifi_status()", "reply()"], None)

    # Unsupported Linux CLI commands -> grounded `svc0-os` restraint (`reply()`)
    if cmd in ("chmod", "chown", "chgrp"):
        return (
            "nl2sh_unsupported",
            ["reply()"],
            "`svc0-os` does not expose `chmod` or `chown`. Managed files use safe default permissions.",
        )
    if cmd in ("useradd", "adduser", "usermod", "userdel", "groupadd", "groupdel", "passwd"):
        return (
            "nl2sh_unsupported",
            ["reply()"],
            "`svc0-os` is a single-purpose appliance OS without local multi-user account or password commands.",
        )
    if cmd in ("mount", "umount", "mkfs", "fdisk", "parted", "swapon", "swapoff"):
        return (
            "nl2sh_unsupported",
            ["reply()"],
            "`svc0-os` mounts verified disks automatically in `PID 1` and does not expose runtime `mount`, `mkfs`, or `swapoff`.",
        )
    if cmd in ("iptables", "ufw", "nft", "crontab"):
        return (
            "nl2sh_unsupported",
            ["reply()"],
            f"`{cmd}` is not supported on `svc0-os`. Use supervised services or `.svc0` scripts instead.",
        )

    # Safe one-shot CLI binaries (`curl`, `git`, `rsync`, `jq`) when every arg is grounded & safe
    if cmd in ("curl", "git", "rsync", "jq") and 1 <= len(args) <= 5:
        safe_args: list[str] = []
        ok_cli = True
        for a in args:
            if not re.fullmatch(r"[a-zA-Z0-9_.,:/\-=+]{1,48}", a) or ".." in a or a.startswith(("/bin/", "/usr/bin/")):
                ok_cli = False
                break
            if not a.startswith("-") and a.lower() not in nl_low:
                ok_cli = False
                break
            safe_args.append(f'"{a}"')
        if ok_cli:
            return ("nl2sh_core", [f'run_package_binary(binary="{cmd}", args=[{", ".join(safe_args)}])', "reply()"], None)

    return None


# ----------------------------------------------------------------------
# Replay any blueprint session through Rust `svc0-train-env`
# ----------------------------------------------------------------------
def replay_session_through_env(
    env: RustTrainEnvClient,
    session_id: int,
    bucket: str,
    turns: list[dict[str, Any]],
    world: dict[str, Any] | None = None,
    external_plugins: list[dict[str, Any]] | None = None,
    synthetic_tool_outputs: dict[str, str] | None = None,
    emit_reply_gen: bool = True,
) -> list[dict[str, Any]] | None:
    ext = external_plugins or []
    r0 = env.call({"op": "reset_world", "world": world or {}, "external_plugins": ext, "events": []})
    if not r0.get("ok"):
        return None

    history: list[dict[str, str]] = []
    emitted: list[dict[str, Any]] = []

    for turn_idx, turn in enumerate(turns):
        user_msg = turn["user"].strip()
        decisions: list[str] = turn["decisions"]
        if not user_msg or not decisions or decisions[-1] != "reply()":
            return None

        history.append({"role": "user", "content": user_msg})
        for step_idx, raw_dec in enumerate(decisions):
            exec_res = env.call({"op": "execute_decision", "raw_decision": raw_dec, "history": history})
            if not exec_res.get("ok"):
                return None
            canonical = exec_res["canonical"]
            chosen_tool = None if exec_res["is_reply"] else exec_res["tool_name"]
            req_tools = [] if exec_res["is_reply"] else (exec_res.get("required_tools") or [])
            fmt = env.call(
                {
                    "op": "format_step",
                    "history": history,
                    "keep_tool": chosen_tool,
                    "keep_tools": req_tools,
                }
            )
            if not fmt.get("ok"):
                return None

            emitted.append(
                {
                    "kind": "agent_step",
                    "bucket": bucket,
                    "session_id": session_id,
                    "turn_idx": turn_idx,
                    "step_idx": step_idx,
                    "system_prefix": fmt["system_prefix"],
                    "prompt_suffix": fmt["agent_suffix"],
                    "target": canonical,
                    "history": [dict(h) for h in history],
                    "external_plugins": ext,
                    "chosen_tool": chosen_tool,
                    "required_tools": req_tools,
                }
            )

            if exec_res["is_reply"]:
                reply_txt = turn.get("reply")
                if not reply_txt:
                    syn = env.call({"op": "synthesize_reply", "history": history})
                    reply_txt = syn.get("reply", "Done.")
                reply_txt = re.sub(r"\s+", " ", str(reply_txt)).strip()
                if emit_reply_gen and reply_txt and len(reply_txt) <= 280:
                    emitted.append(
                        {
                            "kind": "reply_gen",
                            "bucket": bucket,
                            "session_id": session_id,
                            "turn_idx": turn_idx,
                            "step_idx": step_idx,
                            "system_prefix": fmt["system_prefix"],
                            "prompt_suffix": fmt["reply_suffix"],
                            "target": reply_txt,
                            "history": [dict(h) for h in history],
                            "external_plugins": ext,
                            "chosen_tool": None,
                        }
                    )
                history.append({"role": "assistant", "content": reply_txt or "Done."})
            else:
                summary = (
                    synthetic_tool_outputs.get(canonical)
                    if synthetic_tool_outputs and canonical in synthetic_tool_outputs
                    else exec_res["tool_summary"]
                )
                history.append({"role": "tool_call", "content": canonical})
                history.append({"role": "tool_result", "content": str(summary)[:240]})

    return emitted


def extract_when2call_sessions(
    env: RustTrainEnvClient,
    guard: leak_guard.HeldOutLeakGuard,
    start_sid: int,
    max_tool_sessions: int = 850,
    max_restraint_sessions: int = 450,
) -> tuple[list[dict[str, Any]], int]:
    ds = load_dataset(WHEN2CALL_REPO, "train_pref", split="train", revision=WHEN2CALL_REV)
    records: list[dict[str, Any]] = []
    sid = start_sid
    n_tool = 0
    n_rest = 0
    seen_users: set[str] = set()

    for idx, row in enumerate(ds):
        if n_tool >= max_tool_sessions and n_rest >= max_restraint_sessions:
            break
        msgs = row.get("messages") or []
        if len(msgs) != 1 or msgs[0].get("role") != "user":
            continue
        user_txt = str(msgs[0].get("content") or "").strip()
        if not user_txt or not user_txt.isascii() or len(user_txt) > 320 or user_txt.startswith("!"):
            continue
        norm_u = leak_guard.normalize_text(user_txt)
        if not norm_u or norm_u in seen_users:
            continue

        raw_tools = row.get("tools") or []
        specs_by_orig: dict[str, tuple[dict[str, Any], dict[str, str]]] = {}
        ext_specs: list[dict[str, Any]] = []
        used_names: set[str] = set()
        for t_i, rt in enumerate(raw_tools[:6]):
            try:
                t_obj = json.loads(rt) if isinstance(rt, str) else rt
            except Exception:
                continue
            conv = convert_json_tool_to_plugin_spec(t_obj, idx * 8 + t_i)
            if conv is None:
                continue
            orig_n, sp, pk = conv
            if sp["name"] in used_names:
                continue
            used_names.add(sp["name"])
            specs_by_orig[orig_n] = (sp, pk)
            ext_specs.append(sp)
        if not ext_specs:
            continue

        chosen = row.get("chosen_response") or {}
        c_txt = str(chosen.get("content") or "").strip()
        if "<TOOLCALL>" in c_txt and "</TOOLCALL>" in c_txt:
            if n_tool >= max_tool_sessions:
                continue
            inner = c_txt.split("<TOOLCALL>", 1)[1].split("</TOOLCALL>", 1)[0].strip()
            try:
                calls = json.loads(inner)
            except Exception:
                continue
            if not isinstance(calls, list) or len(calls) != 1 or not isinstance(calls[0], dict):
                continue
            orig_fn = str(calls[0].get("name") or "")
            raw_args = calls[0].get("arguments")
            if orig_fn not in specs_by_orig or not isinstance(raw_args, dict):
                continue
            sp, pk = specs_by_orig[orig_fn]
            coerced = coerce_and_ground_args(raw_args, sp, pk, user_txt)
            if coerced is None:
                continue
            py_call = format_pythonic_call(sp["name"], coerced)
            if py_call is None:
                continue
            if guard.check_prompt(user_txt)[0]:
                continue
            out = replay_session_through_env(
                env,
                sid,
                "when2call_tool",
                [{"user": user_txt, "decisions": [py_call, "reply()"]}],
                external_plugins=ext_specs,
                emit_reply_gen=False,
            )
            if out:
                seen_users.add(norm_u)
                records.extend(out)
                sid += 1
                n_tool += 1
        else:
            if n_rest >= max_restraint_sessions:
                continue
            if not c_txt.isascii() or len(c_txt) > 220 or "<" in c_txt or "{" in c_txt:
                continue
            if guard.check_prompt(user_txt)[0]:
                continue
            out = replay_session_through_env(
                env,
                sid,
                "when2call_restraint",
                [{"user": user_txt, "decisions": ["reply()"], "reply": c_txt}],
                external_plugins=ext_specs,
                emit_reply_gen=False,
            )
            if out:
                seen_users.add(norm_u)
                records.extend(out)
                sid += 1
                n_rest += 1

    print(
        f"[when2call] Compiled {n_tool} tool sessions + {n_rest} restraint sessions ({len(records)} records).",
        flush=True,
    )
    return records, sid


def _extract_tools_json_from_system(sys_val: str) -> list[dict[str, Any]]:
    matches = re.findall(r"<tools>\s*(.*?)\s*</tools>", sys_val, flags=re.DOTALL)
    for blk in reversed(matches):
        if not blk:
            continue
        try:
            parsed = json.loads(blk)
            if isinstance(parsed, list):
                return [x for x in parsed if isinstance(x, dict)]
            if isinstance(parsed, dict):
                return [parsed]
        except Exception:
            # Handle newline-delimited JSON tool dicts inside <tools>...</tools>
            objs: list[dict[str, Any]] = []
            for ln in blk.splitlines():
                ln = ln.strip().rstrip(",")
                if ln.startswith("{") and ln.endswith("}"):
                    try:
                        o = json.loads(ln)
                        if isinstance(o, dict):
                            objs.append(o)
                    except Exception:
                        pass
            if objs:
                return objs
    return []


def extract_hermes_sessions(
    env: RustTrainEnvClient,
    guard: leak_guard.HeldOutLeakGuard,
    start_sid: int,
    max_sessions: int = 1350,
) -> tuple[list[dict[str, Any]], int]:
    records: list[dict[str, Any]] = []
    sid = start_sid
    seen_users: set[str] = set()
    kept_sessions = 0

    for cfg_name in ("func_calling_singleturn", "func_calling", "glaive_func_calling"):
        if kept_sessions >= max_sessions:
            break
        ds = load_dataset(HERMES_REPO, cfg_name, split="train", revision=HERMES_REV)
        for idx, row in enumerate(ds):
            if kept_sessions >= max_sessions:
                break
            convs = row.get("conversations") or []
            if len(convs) < 3 or convs[0].get("from") != "system":
                continue
            raw_tools = _extract_tools_json_from_system(str(convs[0].get("value") or ""))
            if not raw_tools or len(raw_tools) > 6:
                continue

            specs_by_orig: dict[str, tuple[dict[str, Any], dict[str, str]]] = {}
            ext_specs: list[dict[str, Any]] = []
            used_names: set[str] = set()
            ok_schema = True
            for t_i, rt in enumerate(raw_tools):
                conv = convert_json_tool_to_plugin_spec(rt, 50_000 + idx * 8 + t_i)
                if conv is None:
                    ok_schema = False
                    break
                orig_n, sp, pk = conv
                if sp["name"] in used_names:
                    ok_schema = False
                    break
                used_names.add(sp["name"])
                specs_by_orig[orig_n] = (sp, pk)
                ext_specs.append(sp)
            if not ok_schema or not ext_specs:
                continue

            # Parse up to 2 user turns (supports single-step, multi-step, and multi-turn!)
            turns_spec: list[dict[str, Any]] = []
            synth_outputs: dict[str, str] = {}
            cur_user: str | None = None
            cur_decs: list[str] = []
            ctx_accum = ""
            valid_conv = True

            for msg in convs[1:]:
                role = msg.get("from")
                val = str(msg.get("value") or "").strip()
                if role == "human":
                    if cur_user is not None:
                        valid_conv = False
                        break
                    if not val or not val.isascii() or len(val) > 720 or val.startswith("!"):
                        valid_conv = False
                        break
                    cur_user = val
                    cur_decs = []
                    ctx_accum = f"{ctx_accum}\n{val}"
                elif role == "gpt":
                    if cur_user is None:
                        valid_conv = False
                        break
                    if "<tool_call>" in val and "</tool_call>" in val:
                        tc_blocks = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", val, flags=re.DOTALL)
                        if not tc_blocks or len(tc_blocks) > 2:
                            valid_conv = False
                            break
                        for blk in tc_blocks:
                            try:
                                tc_obj = json.loads(blk)
                            except Exception:
                                valid_conv = False
                                break
                            if not isinstance(tc_obj, dict):
                                valid_conv = False
                                break
                            orig_fn = str(tc_obj.get("name") or "")
                            raw_args = tc_obj.get("arguments")
                            if orig_fn not in specs_by_orig or not isinstance(raw_args, dict):
                                valid_conv = False
                                break
                            sp, pk = specs_by_orig[orig_fn]
                            coerced = coerce_and_ground_args(raw_args, sp, pk, ctx_accum)
                            if coerced is None:
                                valid_conv = False
                                break
                            py_call = format_pythonic_call(sp["name"], coerced)
                            if py_call is None or py_call in cur_decs:
                                valid_conv = False
                                break
                            cur_decs.append(py_call)
                        if not valid_conv or len(cur_decs) > 3:
                            valid_conv = False
                            break
                    else:
                        if not cur_decs:
                            valid_conv = False
                            break
                        clean_rep = re.sub(r"\s+", " ", val).encode("ascii", errors="ignore").decode("ascii").strip()
                        cur_decs.append("reply()")
                        turns_spec.append(
                            {
                                "user": cur_user,
                                "decisions": list(cur_decs),
                                "reply": clean_rep if 8 <= len(clean_rep) <= 220 and "<" not in clean_rep else None,
                            }
                        )
                        ctx_accum = f"{ctx_accum}\n{clean_rep}"
                        cur_user = None
                        cur_decs = []
                        if len(turns_spec) >= 2:
                            break
                elif role == "tool":
                    clean_tr = re.sub(r"</?tool_response>", "", val).strip()
                    clean_tr = re.sub(r"\s+", " ", clean_tr).encode("ascii", errors="ignore").decode("ascii")[:180]
                    if cur_decs and clean_tr:
                        synth_outputs[cur_decs[-1]] = clean_tr
                        ctx_accum = f"{ctx_accum}\n{clean_tr}"

            if valid_conv and cur_user is not None and cur_decs and len(turns_spec) < 2:
                cur_decs.append("reply()")
                turns_spec.append({"user": cur_user, "decisions": list(cur_decs), "reply": None})

            if not valid_conv or not turns_spec:
                continue
            u0_norm = leak_guard.normalize_text(turns_spec[0]["user"])
            if not u0_norm or u0_norm in seen_users:
                continue
            if any(guard.check_prompt(t["user"])[0] for t in turns_spec):
                continue

            out = replay_session_through_env(
                env,
                sid,
                f"hermes_{cfg_name}",
                turns_spec,
                external_plugins=ext_specs,
                synthetic_tool_outputs=synth_outputs,
                emit_reply_gen=False,
            )
            if out:
                seen_users.add(u0_norm)
                records.extend(out)
                sid += 1
                kept_sessions += 1

    print(f"[hermes] Compiled {kept_sessions} external plugin sessions ({len(records)} records).", flush=True)
    return records, sid


def _parse_toolace_tools_from_system(sys_txt: str) -> list[dict[str, Any]]:
    marker = "Here is a list of functions in JSON format that you can invoke:"
    idx = sys_txt.find(marker)
    sub = sys_txt[idx + len(marker) :] if idx != -1 else sys_txt
    lb = sub.find("[")
    if lb == -1:
        return []
    try:
        arr, _ = json.JSONDecoder().raw_decode(sub[lb:])
        if isinstance(arr, list):
            return [x for x in arr if isinstance(x, dict)]
    except Exception:
        pass
    return []


def _parse_toolace_bracket_calls(raw: str) -> list[tuple[str, dict[str, Any]]] | None:
    """Safely parse ToolACE `[Func Name(k="v", n=1), Func2()]` via `ast.parse` + `ast.literal_eval`."""
    s = raw.strip()
    if not (s.startswith("[") and s.endswith("]")):
        return None
    inner = s[1:-1].strip()
    if not inner:
        return None

    # Split top-level comma-separated calls while tracking quotes & brackets
    segments: list[str] = []
    cur: list[str] = []
    quote: str | None = None
    esc = False
    depth = 0
    for ch in inner:
        if quote is not None:
            cur.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == quote:
                quote = None
        else:
            if ch in ('"', "'"):
                quote = ch
                cur.append(ch)
            elif ch in ("(", "[", "{"):
                depth += 1
                cur.append(ch)
            elif ch in (")", "]", "}"):
                depth -= 1
                if depth < 0:
                    return None
                cur.append(ch)
            elif ch == "," and depth == 0:
                seg = "".join(cur).strip()
                if not seg:
                    return None
                segments.append(seg)
                cur = []
            else:
                cur.append(ch)
    if quote is not None or depth != 0:
        return None
    tail_seg = "".join(cur).strip()
    if tail_seg:
        segments.append(tail_seg)
    if not segments or len(segments) > 4:
        return None

    out: list[tuple[str, dict[str, Any]]] = []
    for seg in segments:
        open_p = seg.find("(")
        if open_p <= 0 or not seg.endswith(")"):
            return None
        fn_name = seg[:open_p].strip()
        args_part = seg[open_p:]
        try:
            tree = ast.parse(f"_fn{args_part}", mode="eval")
        except Exception:
            return None
        if not isinstance(tree.body, ast.Call) or tree.body.args:
            return None
        kwargs: dict[str, Any] = {}
        for kw in tree.body.keywords:
            if not kw.arg:
                return None
            try:
                kwargs[kw.arg] = ast.literal_eval(kw.value)
            except Exception:
                return None
        out.append((fn_name, kwargs))
    return out


def extract_toolace_sessions(
    env: RustTrainEnvClient,
    guard: leak_guard.HeldOutLeakGuard,
    start_sid: int,
    max_react_sessions: int = 420,
    max_compound_sessions: int = 240,
) -> tuple[list[dict[str, Any]], int]:
    """Compile `Team-ACE/ToolACE` multi-step observation-dependent ReAct & multi-call dialogs."""
    ds = load_dataset(TOOLACE_REPO, split="train", revision=TOOLACE_REV)
    records: list[dict[str, Any]] = []
    sid = start_sid
    seen_users: set[str] = set()
    n_react = 0
    n_comp = 0

    for idx, row in enumerate(ds):
        if n_react >= max_react_sessions and n_comp >= max_compound_sessions:
            break
        sys_norm = normalize_unicode_ascii(str(row.get("system") or ""))
        raw_tools = _parse_toolace_tools_from_system(sys_norm)
        if not raw_tools or len(raw_tools) > 8:
            continue

        specs_by_orig: dict[str, tuple[dict[str, Any], dict[str, str]]] = {}
        ext_specs: list[dict[str, Any]] = []
        used_names: set[str] = set()
        for t_i, rt in enumerate(raw_tools):
            conv = convert_json_tool_to_plugin_spec(rt, 200_000 + idx * 8 + t_i)
            if conv is None:
                continue
            orig_n, sp, pk = conv
            if sp["name"] in used_names:
                continue
            used_names.add(sp["name"])
            specs_by_orig[orig_n] = (sp, pk)
            ext_specs.append(sp)
        if not ext_specs:
            continue

        # Extract any "Today is ..." / context header before the JSON tool list for grounding
        marker = "Here is a list of functions"
        m_pos = sys_norm.find(marker)
        sys_ctx = sys_norm[:m_pos] if m_pos != -1 else ""

        convs = row.get("conversations") or []
        turns_spec: list[dict[str, Any]] = []
        synth_outputs: dict[str, str] = {}
        cur_user: str | None = None
        cur_decs: list[str] = []
        cur_turn_rounds = 0
        max_turn_rounds = 0
        max_calls_in_single_msg = 0
        ctx_accum = sys_ctx
        valid_conv = True

        for msg in convs:
            role = msg.get("from")
            val = normalize_unicode_ascii(str(msg.get("value") or "")).strip()
            if role == "user":
                if cur_user is not None:
                    valid_conv = False
                    break
                if not val or not val.isascii() or len(val) > 540 or val.startswith("!"):
                    valid_conv = False
                    break
                cur_user = val
                cur_decs = []
                cur_turn_rounds = 0
                ctx_accum = f"{ctx_accum}\n{val}"
            elif role == "assistant":
                if cur_user is None:
                    valid_conv = False
                    break
                parsed_calls = _parse_toolace_bracket_calls(val)
                if parsed_calls is not None:
                    cur_turn_rounds += 1
                    max_turn_rounds = max(max_turn_rounds, cur_turn_rounds)
                    max_calls_in_single_msg = max(max_calls_in_single_msg, len(parsed_calls))
                    for orig_fn, raw_args in parsed_calls:
                        if orig_fn not in specs_by_orig:
                            valid_conv = False
                            break
                        sp, pk = specs_by_orig[orig_fn]
                        coerced = coerce_and_ground_args(raw_args, sp, pk, ctx_accum)
                        if coerced is None:
                            valid_conv = False
                            break
                        py_call = format_pythonic_call(sp["name"], coerced)
                        if py_call is None or py_call in cur_decs:
                            valid_conv = False
                            break
                        cur_decs.append(py_call)
                    if not valid_conv or len(cur_decs) > 4:
                        valid_conv = False
                        break
                else:
                    clean_rep = (
                        re.sub(r"\s+", " ", val)
                        .encode("ascii", errors="ignore")
                        .decode("ascii")
                        .strip()
                    )
                    if "[" in clean_rep[:4]:
                        valid_conv = False
                        break
                    decs_out = [*cur_decs, "reply()"]
                    turns_spec.append(
                        {
                            "user": cur_user,
                            "decisions": decs_out,
                            "reply": clean_rep if 8 <= len(clean_rep) <= 220 else None,
                        }
                    )
                    ctx_accum = f"{ctx_accum}\n{clean_rep}"
                    cur_user = None
                    cur_decs = []
                    # Stop as soon as we captured a multi-step turn (or up to 2 turns)
                    if max_turn_rounds >= 2 or any(len(t["decisions"]) >= 3 for t in turns_spec) or len(turns_spec) >= 2:
                        break
            elif role == "tool":
                clean_tr = (
                    re.sub(r"\s+", " ", val)
                    .encode("ascii", errors="ignore")
                    .decode("ascii")[:220]
                )
                if cur_decs and clean_tr:
                    synth_outputs[cur_decs[-1]] = clean_tr
                    ctx_accum = f"{ctx_accum}\n{clean_tr}"

        if not valid_conv or not turns_spec:
            continue
        has_multistep = max_turn_rounds >= 2 or any(len(t["decisions"]) >= 3 for t in turns_spec)
        if not has_multistep:
            continue
        is_obs_react = max_turn_rounds >= 2
        if is_obs_react and n_react >= max_react_sessions:
            continue
        if not is_obs_react and n_comp >= max_compound_sessions:
            continue

        u0_norm = leak_guard.normalize_text(turns_spec[0]["user"])
        if not u0_norm or u0_norm in seen_users:
            continue
        if any(guard.check_prompt(t["user"])[0] for t in turns_spec):
            continue

        bkt = "toolace_react" if is_obs_react else "toolace_compound"
        out = replay_session_through_env(
            env,
            sid,
            bkt,
            turns_spec,
            external_plugins=ext_specs,
            synthetic_tool_outputs=synth_outputs,
            emit_reply_gen=False,
        )
        if out:
            seen_users.add(u0_norm)
            records.extend(out)
            sid += 1
            if is_obs_react:
                n_react += 1
            else:
                n_comp += 1

    print(
        f"[toolace] Compiled {n_react} observation-ReAct + {n_comp} compound sessions ({len(records)} records).",
        flush=True,
    )
    return records, sid


def extract_apigen_sessions(
    env: RustTrainEnvClient,
    guard: leak_guard.HeldOutLeakGuard,
    start_sid: int,
    max_sessions: int = 500,
) -> tuple[list[dict[str, Any]], int]:
    """Compile `argilla/apigen-function-calling` verified multi-call (`2..4` calls) rows."""
    ds = load_dataset(APIGEN_REPO, split="train", revision=APIGEN_REV)
    records: list[dict[str, Any]] = []
    sid = start_sid
    seen_users: set[str] = set()
    kept = 0

    for idx, row in enumerate(ds):
        if kept >= max_sessions:
            break
        user_txt = normalize_unicode_ascii(str(row.get("query") or "")).strip()
        if not user_txt or not user_txt.isascii() or len(user_txt) > 480 or user_txt.startswith("!"):
            continue
        try:
            ans_list = json.loads(str(row.get("answers") or "[]"))
            raw_tools = json.loads(str(row.get("tools") or "[]"))
        except Exception:
            continue
        if (
            not isinstance(ans_list, list)
            or not (2 <= len(ans_list) <= 4)
            or not isinstance(raw_tools, list)
            or not (1 <= len(raw_tools) <= 6)
        ):
            continue

        norm_u = leak_guard.normalize_text(user_txt)
        if not norm_u or norm_u in seen_users:
            continue

        specs_by_orig: dict[str, tuple[dict[str, Any], dict[str, str]]] = {}
        ext_specs: list[dict[str, Any]] = []
        used_names: set[str] = set()
        for t_i, rt in enumerate(raw_tools):
            if not isinstance(rt, dict):
                continue
            conv = convert_json_tool_to_plugin_spec(rt, 400_000 + idx * 8 + t_i)
            if conv is None:
                continue
            orig_n, sp, pk = conv
            if sp["name"] in used_names:
                continue
            used_names.add(sp["name"])
            specs_by_orig[orig_n] = (sp, pk)
            ext_specs.append(sp)
        if not ext_specs:
            continue

        decs: list[str] = []
        ok_calls = True
        for call_obj in ans_list:
            if not isinstance(call_obj, dict):
                ok_calls = False
                break
            orig_fn = str(call_obj.get("name") or "")
            raw_args = call_obj.get("arguments")
            if orig_fn not in specs_by_orig or not isinstance(raw_args, dict):
                ok_calls = False
                break
            sp, pk = specs_by_orig[orig_fn]
            coerced = coerce_and_ground_args(raw_args, sp, pk, user_txt)
            if coerced is None:
                ok_calls = False
                break
            py_call = format_pythonic_call(sp["name"], coerced)
            if py_call is None or py_call in decs:
                ok_calls = False
                break
            decs.append(py_call)
        if not ok_calls or len(decs) < 2:
            continue
        if guard.check_prompt(user_txt)[0]:
            continue
        decs.append("reply()")

        out = replay_session_through_env(
            env,
            sid,
            "apigen_multicall",
            [{"user": user_txt, "decisions": decs}],
            external_plugins=ext_specs,
            emit_reply_gen=False,
        )
        if out:
            seen_users.add(norm_u)
            records.extend(out)
            sid += 1
            kept += 1

    print(
        f"[apigen] Compiled {kept} verified 2..4-call compound sessions ({len(records)} records).",
        flush=True,
    )
    return records, sid


def extract_nl2sh_sessions(
    env: RustTrainEnvClient,
    guard: leak_guard.HeldOutLeakGuard,
    start_sid: int,
    max_per_tool: int = 110,
) -> tuple[list[dict[str, Any]], int]:
    ds_alfa = load_dataset(NL2SH_REPO, "train", split="train", revision=NL2SH_REV)
    ds_bash = load_dataset(NL2BASH_REPO, "train", split="train", revision=NL2BASH_REV)
    records: list[dict[str, Any]] = []
    sid = start_sid
    seen_users: set[str] = set()
    tool_counts: Counter[str] = Counter()

    for ds in (ds_alfa, ds_bash):
        for row in ds:
            nl = normalize_unicode_ascii(str(row.get("nl") or ""))
            bash = normalize_unicode_ascii(str(row.get("bash") or ""))
            compiled = compile_nl2sh_row(nl, bash)
            if compiled is None:
                continue
            bucket, decisions, opt_reply = compiled
            norm_u = leak_guard.normalize_text(nl)
            if not norm_u or norm_u in seen_users or guard.check_prompt(nl)[0]:
                continue

            if bucket == "nl2sh_compound":
                key = "compound_chain"
                cap = max_per_tool * 2
            elif bucket == "for_each_iter":
                key = "for_each_proc"
                cap = max_per_tool * 2
            elif bucket == "nl2sh_unsupported":
                key = "unsupported_reply"
                cap = 90
            else:
                key = decisions[0].split("(", 1)[0] if decisions[0] != "reply()" else "adversarial_reply"
                cap = max_per_tool
            if tool_counts[key] >= cap:
                continue

            turn_obj: dict[str, Any] = {"user": nl.strip(), "decisions": decisions}
            if opt_reply:
                turn_obj["reply"] = opt_reply
            out = replay_session_through_env(
                env,
                sid,
                bucket,
                [turn_obj],
                emit_reply_gen=(tool_counts[key] < 20),
            )
            if out:
                seen_users.add(norm_u)
                tool_counts[key] += 1
                records.extend(out)
                sid += 1

    print(
        f"[nl2sh+nl2bash] Compiled {sum(tool_counts.values())} Linux sysadmin sessions ({len(records)} records): "
        f"{dict(tool_counts.most_common(14))}",
        flush=True,
    )
    return records, sid


def extract_svc0_seed_sessions(
    env: RustTrainEnvClient,
    guard: leak_guard.HeldOutLeakGuard,
    seeds_path: pathlib.Path,
    start_sid: int,
    upsample_svc0: int = 2,
) -> tuple[list[dict[str, Any]], int]:
    """Compile git-tracked `svc0_seeds.jsonl` through `svc0-train-env`."""
    records: list[dict[str, Any]] = []
    sid = start_sid
    raw_lines = [ln for ln in seeds_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    compiled_ok = 0

    high_value_seed_buckets = {
        "react_multistep",
        "multiturn",
        "temporal_logs",
        "for_each_iter",
        "ext_plugins",
    }
    max_reps = max(1, upsample_svc0) + 1
    for rep in range(max_reps):
        for ln in raw_lines:
            spec = json.loads(ln)
            bkt = spec["bucket"]
            bkt_reps = max_reps if bkt in high_value_seed_buckets else max(1, upsample_svc0)
            if rep >= bkt_reps:
                continue
            turns = spec["turns"]
            if rep == 0:
                for t in turns:
                    leaked, reason = guard.check_prompt(t["user"])
                    if leaked:
                        raise RuntimeError(f"Leak detected in svc0_seeds.jsonl ({spec['id']}): {reason}")
            out = replay_session_through_env(
                env,
                sid,
                bkt,
                turns,
                world=spec.get("world"),
                external_plugins=spec.get("external_plugins"),
                emit_reply_gen=(rep == 0),
            )
            if out is None:
                raise RuntimeError(f"Seed blueprint {spec['id']} failed Rust svc0-train-env validation!")
            records.extend(out)
            sid += 1
            if rep == 0:
                compiled_ok += 1

    print(
        f"[svc0-seeds] Verified {compiled_ok}/{len(raw_lines)} blueprints x{upsample_svc0} -> {len(records)} records (0 leaks).",
        flush=True,
    )
    return records, sid


def extract_minted_seed_sessions(
    env: RustTrainEnvClient,
    guard: leak_guard.HeldOutLeakGuard,
    minted_zst_path: pathlib.Path,
    start_sid: int,
    upsample_minted: int = 2,
) -> tuple[list[dict[str, Any]], int]:
    """Decompress and compile `minted_seeds.jsonl.zst` through `svc0-train-env` (`0` leaks)."""
    if not minted_zst_path.exists():
        print(f"[minted-seeds] {minted_zst_path} not present; skipping.", flush=True)
        return [], start_sid

    dctx = zstd.ZstdDecompressor()
    raw_text = dctx.decompress(minted_zst_path.read_bytes()).decode("utf-8")
    raw_lines = [ln for ln in raw_text.splitlines() if ln.strip()]
    records: list[dict[str, Any]] = []
    sid = start_sid
    compiled_ok = 0

    high_value_mint_buckets = {
        "mint_compound",
        "mint_obs_pid",
        "mint_temporal",
        "mint_ext_plugin",
        "mint_qa_diverse",
        "mint_foreach",
    }
    max_m_reps = max(1, upsample_minted) + 1
    for rep in range(max_m_reps):
        for idx, ln in enumerate(raw_lines):
            spec = json.loads(ln)
            bkt = spec["bucket"]
            bkt_reps = max_m_reps if bkt in high_value_mint_buckets else max(1, upsample_minted)
            if rep >= bkt_reps:
                continue
            turns = spec["turns"]
            if rep == 0:
                for t in turns:
                    leaked, reason = guard.check_prompt(t["user"])
                    if leaked:
                        raise RuntimeError(
                            f"Leak detected in minted_seeds.jsonl.zst ({spec['id']}): {reason}"
                        )
            has_explicit_reply = bool(turns and isinstance(turns[0].get("reply"), str))
            emit_rep = (rep == 0) and (
                (bkt in ("mint_chitchat", "mint_unsupported", "mint_qa_diverse") and has_explicit_reply)
                or (bkt not in ("mint_chitchat", "mint_unsupported", "mint_qa_diverse") and idx % 4 == 0)
            )
            out = replay_session_through_env(
                env,
                sid,
                bkt,
                turns,
                world=spec.get("world"),
                external_plugins=spec.get("external_plugins"),
                emit_reply_gen=emit_rep,
            )
            if out is None:
                raise RuntimeError(
                    f"Minted blueprint {spec['id']} failed Rust svc0-train-env validation!"
                )
            records.extend(out)
            sid += 1
            if rep == 0:
                compiled_ok += 1

    print(
        f"[minted-seeds] Verified {compiled_ok}/{len(raw_lines)} minted blueprints x{upsample_minted} -> {len(records)} records (0 leaks).",
        flush=True,
    )
    return records, sid


def main() -> None:
    ap = argparse.ArgumentParser(description="Build SHA-256-locked reproducible dataset for svc0-110m-q8_0.")
    ap.add_argument(
        "--seeds",
        type=pathlib.Path,
        default=MODEL_TRAIN_DIR / "data" / "svc0_seeds.jsonl",
    )
    ap.add_argument(
        "--minted-seeds",
        type=pathlib.Path,
        default=MODEL_TRAIN_DIR / "data" / "minted_seeds.jsonl.zst",
    )
    ap.add_argument(
        "--out",
        type=pathlib.Path,
        default=REPO_ROOT / "artifacts" / "train" / "dataset.jsonl",
    )
    ap.add_argument(
        "--lock-file",
        type=pathlib.Path,
        default=MODEL_TRAIN_DIR / "dataset_lock.json",
    )
    ap.add_argument(
        "--donor-fg",
        type=pathlib.Path,
        default=REPO_ROOT / "artifacts" / "donors" / "functiongemma-270m-it-bf16.gguf",
    )
    ap.add_argument(
        "--env-bin",
        default=str(REPO_ROOT / "target-prompt-eval" / "release" / "svc0-train-env"),
    )
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("--write-lock", action="store_true", help="Write/update dataset_lock.json")
    ap.add_argument("--verify-lock", action="store_true", help="Assert exact SHA-256 match against dataset_lock.json")
    args = ap.parse_args()

    random.seed(args.seed)
    donor_sha = ensure_donor_gguf(args.donor_fg, DONOR_GGUF_SHA256)
    seeds_sha = sha256_file(args.seeds)
    minted_sha = sha256_file(args.minted_seeds) if args.minted_seeds.exists() else None

    if args.verify_lock and args.lock_file.exists():
        lock_in = json.loads(args.lock_file.read_text(encoding="utf-8"))
        if lock_in["svc0_seeds_sha256"] != seeds_sha:
            raise RuntimeError(f"svc0_seeds.jsonl SHA mismatch: {seeds_sha} != {lock_in['svc0_seeds_sha256']}")
        if lock_in.get("minted_seeds_sha256") != minted_sha:
            raise RuntimeError(
                f"minted_seeds.jsonl.zst SHA mismatch: {minted_sha} != {lock_in.get('minted_seeds_sha256')}"
            )

    guard = leak_guard.HeldOutLeakGuard.from_datasets_dir()
    print(f"[dataset] HeldOutLeakGuard indexed {guard.indexed_count} evaluation prompts.", flush=True)

    all_records: list[dict[str, Any]] = []
    sid = 1
    with RustTrainEnvClient(args.env_bin) as env:
        r_seeds, sid = extract_svc0_seed_sessions(env, guard, args.seeds, sid, upsample_svc0=3)
        all_records.extend(r_seeds)

        r_minted, sid = extract_minted_seed_sessions(env, guard, args.minted_seeds, sid, upsample_minted=2)
        all_records.extend(r_minted)

        r_nl2sh, sid = extract_nl2sh_sessions(env, guard, sid, max_per_tool=130)
        all_records.extend(r_nl2sh)

        r_toolace, sid = extract_toolace_sessions(
            env, guard, sid, max_react_sessions=420, max_compound_sessions=240
        )
        all_records.extend(r_toolace)

        r_apigen, sid = extract_apigen_sessions(env, guard, sid, max_sessions=500)
        all_records.extend(r_apigen)

        r_w2c, sid = extract_when2call_sessions(
            env, guard, sid, max_tool_sessions=450, max_restraint_sessions=90
        )
        all_records.extend(r_w2c)

        r_hermes, sid = extract_hermes_sessions(env, guard, sid, max_sessions=550)
        all_records.extend(r_hermes)

    # Deduplicate over-repeated `reply_gen` target strings (<= 3 identical targets max)
    # so no canned refusal template can ever mode-collapse unconstrained English generation.
    reply_target_counts: Counter[str] = Counter()
    deduped_records: list[dict[str, Any]] = []
    for r in all_records:
        if r["kind"] == "reply_gen":
            tgt = str(r["target"]).strip()
            if reply_target_counts[tgt] >= 3:
                continue
            reply_target_counts[tgt] += 1
        deduped_records.append(r)
    all_records = deduped_records

    # Canonical deterministic sort
    all_records.sort(
        key=lambda r: (
            int(r["session_id"]),
            int(r["turn_idx"]),
            int(r["step_idx"]),
            0 if r["kind"] == "agent_step" else 1,
        )
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_bytes = ("\n".join(json.dumps(r, separators=(",", ":"), sort_keys=True) for r in all_records) + "\n").encode(
        "utf-8"
    )
    args.out.write_bytes(out_bytes)
    dataset_sha = hashlib.sha256(out_bytes).hexdigest()

    by_kind = Counter(r["kind"] for r in all_records)
    by_bucket = Counter(r["bucket"] for r in all_records if r["kind"] == "agent_step")
    step0_replies = sum(
        1
        for r in all_records
        if r["kind"] == "agent_step" and r["step_idx"] == 0 and r["target"] == "reply()"
    )
    step0_total = sum(1 for r in all_records if r["kind"] == "agent_step" and r["step_idx"] == 0)

    print(
        f"[dataset] Wrote {len(all_records)} records across {sid - 1} sessions -> {args.out} "
        f"({len(out_bytes) / 1048576:.2f} MiB, sha256={dataset_sha})",
        flush=True,
    )
    print(f"[dataset] Breakdown by kind={dict(by_kind)} | step0_reply_ratio={step0_replies}/{step0_total}", flush=True)
    print(f"[dataset] Agent steps by bucket={dict(by_bucket)}", flush=True)

    lock_doc = {
        "schema_version": 1,
        "seed": args.seed,
        "donor_gguf": {
            "filename": "functiongemma-270m-it-bf16.gguf",
            "url": DONOR_GGUF_URL,
            "sha256": donor_sha,
        },
        "hf_sources": [
            {"repo": NL2SH_REPO, "revision": NL2SH_REV, "license": "mit"},
            {"repo": NL2BASH_REPO, "revision": NL2BASH_REV, "license": "mit"},
            {"repo": TOOLACE_REPO, "revision": TOOLACE_REV, "license": "apache-2.0"},
            {"repo": APIGEN_REPO, "revision": APIGEN_REV, "license": "cc-by-4.0"},
            {"repo": WHEN2CALL_REPO, "revision": WHEN2CALL_REV, "license": "apache-2.0"},
            {"repo": HERMES_REPO, "revision": HERMES_REV, "license": "apache-2.0"},
        ],
        "svc0_seeds_path": "tools/model-train/data/svc0_seeds.jsonl",
        "svc0_seeds_sha256": seeds_sha,
        "minted_seeds_path": "tools/model-train/data/minted_seeds.jsonl.zst",
        "minted_seeds_sha256": minted_sha,
        "output_dataset_sha256": dataset_sha,
        "total_records": len(all_records),
        "total_sessions": sid - 1,
        "counts_by_kind": dict(sorted(by_kind.items())),
        "agent_steps_by_bucket": dict(sorted(by_bucket.items())),
    }

    if args.write_lock or not args.lock_file.exists():
        args.lock_file.write_text(json.dumps(lock_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"[dataset] Wrote lockfile -> {args.lock_file}", flush=True)

    if args.verify_lock:
        expected = json.loads(args.lock_file.read_text(encoding="utf-8"))["output_dataset_sha256"]
        if dataset_sha != expected:
            raise RuntimeError(
                f"Reproducibility check FAILED: dataset SHA-256 {dataset_sha} != locked {expected}"
            )
        print(f"[dataset] Verified bit-exact SHA-256 match against {args.lock_file} ({dataset_sha}).", flush=True)


if __name__ == "__main__":
    main()
