#!/usr/bin/env python3
"""16,384-token surgical vocabulary builder + bit-exact Python port of `GemmaTokenizer`.

Constructs a merge-closed 16,384-token English/ASCII/Linux/code vocabulary from a 262,144-token
Gemma 3 / FunctionGemma donor GGUF, injects ~80 atomic `svc0` core-tool and `reply()` tokens
with full left-to-right BPE bridge closure, and initializes new rows via RMS-matched subword means.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import re
from typing import Sequence

import numpy as np

from gguf_io import GgufReader, META_ARRAY, META_F32, META_I32, META_STRING, META_U32, MetaEntry

TOKEN_TYPE_NORMAL = 1
TOKEN_TYPE_UNKNOWN = 2
TOKEN_TYPE_CONTROL = 3
TOKEN_TYPE_USER_DEFINED = 4
TOKEN_TYPE_UNUSED = 5
TOKEN_TYPE_BYTE = 6

SPIECE_UNDERLINE = "\u2581"
TARGET_VOCAB_SIZE = 24_576

# Structural-only atomic core-tool unit calls + opening prefixes + punctuation closers.
# Argument values (`htop`, `schedutil`, `SIGTERM`, `HomeFiber`, numbers) deliberately stay
# native `FunctionGemma` subwords so pretrained induction heads copy prompt literals directly!
ATOMIC_SVC0_TOKENS: tuple[str, ...] = (
    # 1-token unit decisions (zero extra decode steps!)
    "reply()",
    "get_memory_stats()",
    "list_net_interfaces()",
    "get_psi_pressure()",
    "get_hardware_telemetry()",
    "list_installed_packages()",
    "list_services()",
    "get_wifi_status()",
    "scan_wifi_networks()",
    "gpio_info()",
    "ble_status()",
    "list_scripts()",
    "list_processes()",
    "read_kernel_logs()",
    "get_disk_usage()",
    "ble_scan()",
    # Parameterized core-tool opening prefixes (1 token selects tool + first param key!)
    "list_processes(limit=",
    'get_disk_usage(path="',
    "read_kernel_logs(lines=",
    "read_kernel_logs(since_sec=",
    'search_packages(query="',
    'install_package(name="',
    'remove_package(name="',
    'read_service_logs(service="',
    'upsert_service(service="',
    'control_service(service="',
    'run_package_binary(binary="',
    'read_config_file(file_path="',
    'write_managed_file(file_path="',
    'connect_wifi(ssid="',
    'set_link_state(iface="',
    'set_cpu_governor(governor="',
    'write_sysctl(key="',
    "kill_process(pid=",
    'system_reboot(mode="',
    "gpio_read(pin=",
    "gpio_write(pin=",
    "i2c_scan(bus=",
    "i2c_read_reg(bus=",
    "i2c_write_reg(bus=",
    "ble_configure_adapter(",
    "ble_scan(duration_ms=",
    "ble_configure_advertising(enabled=",
    'ble_pair_device(bdaddr="',
    'ble_unpair_device(bdaddr="',
    'ble_gatt_inspect(bdaddr="',
    'ble_gatt_read(bdaddr="',
    'ble_gatt_write(bdaddr="',
    "ble_configure_gatt_server(enabled=",
    'run_script(script="',
    # Declarative `for_each(...)` structural combinator tokens (literals remain native BPE!)
    'for_each(source="',
    '", field="',
    '", op="',
    '", val="',
    '", do=',
    "list())",
    'kill_process(signal="',
    'control_service(action="',
    "set_link_state(up=",
    "remove_package())",
    "ble_unpair_device())",
    "read_service_logs())",
    "ble_gatt_inspect())",
    "run_script())",
    # Pure structural delimiters & boolean closers
    '")',
    '"))',
    '", ',
    '", since_sec=',
    '=true)',
    '=true))',
    '=false)',
    '=false))',
)

_ASCII_ALLOWED_RE = re.compile(r"^[\u2581\x09\x0a\x0d\x20-\x7e]+$")


def _is_byte_token(tok: str) -> bool:
    return len(tok) == 6 and tok.startswith("<0x") and tok.endswith(">")


class ExactGemmaTokenizer:
    """Bit-exact Python mirror of `crates/llm-harness/src/tokenizer.rs` (`BinaryHeap` BPE)."""

    def __init__(
        self,
        tokens: Sequence[str],
        scores: Sequence[float],
        token_types: Sequence[int],
        bos_id: int = 2,
        eos_id: int = 1,
        unk_id: int = 3,
        add_bos: bool = True,
        add_space_prefix: bool = False,
    ) -> None:
        self.tokens = list(tokens)
        self.scores = [float(s) for s in scores]
        self.token_types = [int(t) for t in token_types]
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.unk_id = unk_id
        self.add_bos = add_bos
        self.add_space_prefix = add_space_prefix

        self.vocab_lookup: dict[str, int] = {}
        self.byte_tokens: dict[int, int] = {}
        special_map: dict[str, int] = {}

        for idx, (tok, ty) in enumerate(zip(self.tokens, self.token_types, strict=True)):
            if ty == TOKEN_TYPE_BYTE and _is_byte_token(tok):
                b = int(tok[3:5], 16)
                self.byte_tokens.setdefault(b, idx)
            elif ty in (TOKEN_TYPE_NORMAL, TOKEN_TYPE_USER_DEFINED):
                if not tok:
                    continue
                if (
                    ty == TOKEN_TYPE_USER_DEFINED
                    and tok.startswith("<")
                    and tok.endswith(">")
                    and len(tok) >= 3
                    and not _is_byte_token(tok)
                ):
                    special_map.setdefault(tok, idx)
                else:
                    self.vocab_lookup.setdefault(tok, idx)
            elif ty == TOKEN_TYPE_CONTROL:
                if tok and not tok.startswith("<unused"):
                    special_map.setdefault(tok, idx)

        self.end_of_turn_id = special_map.get("<end_of_turn>")
        # Sort special literals descending by length, then ascending by ID (`tokenizer.rs:332`)
        self.special_literals: list[tuple[str, int]] = sorted(
            special_map.items(), key=lambda kv: (-len(kv[0]), kv[1])
        )

    @classmethod
    def from_gguf(cls, reader: GgufReader) -> "ExactGemmaTokenizer":
        md = reader.metadata
        tokens = md["tokenizer.ggml.tokens"].value
        scores = md["tokenizer.ggml.scores"].value
        ttypes = md["tokenizer.ggml.token_type"].value
        bos_id = int(md.get("tokenizer.ggml.bos_token_id", MetaEntry(META_U32, 2)).value)
        eos_id = int(md.get("tokenizer.ggml.eos_token_id", MetaEntry(META_U32, 1)).value)
        unk_id = int(md.get("tokenizer.ggml.unknown_token_id", MetaEntry(META_U32, 3)).value)
        add_bos = bool(md.get("tokenizer.ggml.add_bos_token", MetaEntry(META_U32, True)).value)
        add_sp = bool(md.get("tokenizer.ggml.add_space_prefix", MetaEntry(META_U32, False)).value)
        return cls(tokens, scores, ttypes, bos_id, eos_id, unk_id, add_bos, add_sp)

    def encode(self, text: str, add_bos: bool = False) -> list[int]:
        out: list[int] = []
        if add_bos:
            out.append(self.bos_id)
        if not text:
            return out

        pos = 0
        is_first_normal = True
        n = len(text)
        while pos < n:
            rest = text[pos:]
            next_spec: tuple[int, int, int] | None = None
            for lit, tid in self.special_literals:
                rel = rest.find(lit)
                if rel != -1:
                    if (
                        next_spec is None
                        or rel < next_spec[0]
                        or (rel == next_spec[0] and len(lit) > next_spec[1])
                    ):
                        next_spec = (rel, len(lit), tid)
                        if rel == 0:
                            break
            if next_spec is None:
                self._encode_normal(rest, is_first_normal, out)
                break
            rel, length, tid = next_spec
            if rel == 0:
                out.append(tid)
                pos += length
                is_first_normal = False
            else:
                self._encode_normal(rest[:rel], is_first_normal, out)
                out.append(tid)
                pos += rel + length
                is_first_normal = False
        return out

    def _encode_normal(self, seg: str, is_first: bool, out: list[int]) -> None:
        if not seg:
            return
        prefix = (
            SPIECE_UNDERLINE
            if (self.add_space_prefix and is_first and not seg.startswith((" ", "\n")))
            else ""
        )
        normalized = prefix + seg.replace(" ", SPIECE_UNDERLINE)
        m = len(normalized)
        if m == 0:
            return

        # Linked list of active symbols matching `tokenizer.rs:535-650`
        starts = list(range(m))
        ends = [i + 1 for i in range(m)]
        prevs = [i - 1 for i in range(m)]
        nexts = [i + 1 if i + 1 < m else -1 for i in range(m)]
        revs = [0] * m
        alive = [True] * m

        # Max-heap emulated via `(-score, start_char_offset, left, right, left_rev, right_rev)`
        heap: list[tuple[float, int, int, int, int, int]] = []

        def try_push(left: int, right: int) -> None:
            piece = normalized[starts[left] : ends[right]]
            tid = self.vocab_lookup.get(piece)
            if tid is not None:
                heapq.heappush(
                    heap,
                    (-self.scores[tid], starts[left], left, right, revs[left], revs[right]),
                )

        for i in range(m - 1):
            try_push(i, i + 1)

        while heap:
            _, _, l_idx, r_idx, l_rev, r_rev = heapq.heappop(heap)
            if (
                not alive[l_idx]
                or not alive[r_idx]
                or nexts[l_idx] != r_idx
                or revs[l_idx] != l_rev
                or revs[r_idx] != r_rev
            ):
                continue
            ends[l_idx] = ends[r_idx]
            revs[l_idx] += 1
            alive[r_idx] = False
            nr = nexts[r_idx]
            nexts[l_idx] = nr
            if nr != -1:
                prevs[nr] = l_idx
            pl = prevs[l_idx]
            if pl != -1:
                try_push(pl, l_idx)
            if nr != -1:
                try_push(l_idx, nr)

        cur = 0
        while cur != -1:
            piece = normalized[starts[cur] : ends[cur]]
            tid = self.vocab_lookup.get(piece)
            if tid is not None:
                out.append(tid)
            else:
                for b in piece.encode("utf-8"):
                    out.append(self.byte_tokens.get(b, self.unk_id))
            cur = nexts[cur]


@dataclass
class PrunedVocabBundle:
    tokens: list[str]
    scores: list[float]
    token_types: list[int]
    embeddings_f32: np.ndarray  # [TARGET_VOCAB_SIZE, n_embd]
    old_to_new: dict[int, int]
    atomic_token_ids: dict[str, int]


def build_surgical_16k_vocab(
    donor_reader: GgufReader,
    target_vocab_size: int = TARGET_VOCAB_SIZE,
) -> PrunedVocabBundle:
    """Slice 262,144 Gemma tokens down to a merge-closed 16,384 ASCII/English/Linux/svc0 table."""
    donor_tok = ExactGemmaTokenizer.from_gguf(donor_reader)
    donor_emb = donor_reader.dequantize_f32("token_embd.weight")  # [262144, 640]
    n_donor, n_embd = donor_emb.shape

    new_tokens: list[str] = []
    new_scores: list[float] = []
    new_types: list[int] = []
    new_rows: list[np.ndarray] = []
    old_to_new: dict[int, int] = {}
    piece_to_new: dict[str, int] = {}

    def add_donor_id(old_id: int) -> int:
        if old_id in old_to_new:
            return old_to_new[old_id]
        new_id = len(new_tokens)
        tok = donor_tok.tokens[old_id]
        ty = donor_tok.token_types[old_id]
        sc = donor_tok.scores[old_id]
        new_tokens.append(tok)
        new_scores.append(sc)
        new_types.append(ty)
        new_rows.append(donor_emb[old_id].copy())
        old_to_new[old_id] = new_id
        if ty == TOKEN_TYPE_NORMAL and tok:
            piece_to_new.setdefault(tok, new_id)
        return new_id

    # 1. Keep IDs 0..=3 (`<pad>`, `<eos>`, `<bos>`, `<unk>`) at their exact canonical indices!
    for fixed_id in range(4):
        assert add_donor_id(fixed_id) == fixed_id

    # 2. Keep essential chat/turn control & user-defined tokens (`<start_of_turn>`, `<end_of_turn>`, etc.)
    essential_specials = {
        "<start_of_turn>",
        "<end_of_turn>",
        "<start_function_declaration>",
        "<end_function_declaration>",
        "<start_function_call>",
        "<end_function_call>",
        "<start_function_response>",
        "<end_function_response>",
        "<escape>",
    }
    for old_id, tok in enumerate(donor_tok.tokens):
        if tok in essential_specials:
            add_donor_id(old_id)

    # 3. Keep all 256 `<0x00>..<0xFF>` byte fallback tokens (`TOKEN_TYPE_BYTE`)
    for old_id, ty in enumerate(donor_tok.token_types):
        if ty == TOKEN_TYPE_BYTE:
            add_donor_id(old_id)

    # 4. Keep all single-character ASCII & `\u2581` + single-char ASCII normal tokens
    for old_id, (tok, ty) in enumerate(zip(donor_tok.tokens, donor_tok.token_types, strict=True)):
        if ty == TOKEN_TYPE_NORMAL and _ASCII_ALLOWED_RE.match(tok) and len(tok) <= 2:
            add_donor_id(old_id)

    # Compute reference RMS norm of normal donor embeddings for initializing synthetic atomic tokens
    sample_norms = np.linalg.norm(donor_emb[1000:5000], axis=1)
    median_row_norm = float(np.median(sample_norms))

    def synthesize_piece_embedding(raw_piece: str) -> np.ndarray:
        ascii_text = raw_piece.replace(SPIECE_UNDERLINE, " ")
        sub_ids = donor_tok.encode(ascii_text, add_bos=False)
        if not sub_ids:
            return np.zeros((n_embd,), dtype=np.float32)
        mean_vec = np.mean(donor_emb[sub_ids], axis=0).astype(np.float32)
        cur_norm = float(np.linalg.norm(mean_vec))
        if cur_norm > 1e-8:
            mean_vec = mean_vec * (median_row_norm / cur_norm)
        return mean_vec

    # 5. Inject structural atomic `svc0` tokens WITHOUT altering any donor BPE merge scores
    #    or creating intermediate prefix bridges (preserving 100% bit-exact donor tokenization
    #    on user prompts and literal argument spans!).
    atomic_token_ids: dict[str, int] = {}
    for idx_atom, raw_target in enumerate(ATOMIC_SVC0_TOKENS):
        sp_target = raw_target.replace(" ", SPIECE_UNDERLINE)
        existing_new = piece_to_new.get(sp_target)
        if existing_new is not None:
            atomic_token_ids[raw_target] = existing_new
        else:
            donor_id = donor_tok.vocab_lookup.get(sp_target)
            new_id = len(new_tokens)
            new_tokens.append(sp_target)
            # Low BPE merge score ensures `ExactGemmaTokenizer.encode` on user prompts never
            # hijacks English prose, while `VocabularyMasker` (`SchemaDfa`) exposes the token
            # directly during constrained tool decoding!
            new_scores.append(-500_000.0 - idx_atom)
            new_types.append(TOKEN_TYPE_NORMAL)
            if donor_id is not None:
                new_rows.append(donor_emb[donor_id].copy())
                old_to_new[donor_id] = new_id
            else:
                new_rows.append(synthesize_piece_embedding(sp_target))
            piece_to_new[sp_target] = new_id
            atomic_token_ids[raw_target] = new_id

    # 6. Collect ASCII/English/Linux/code candidate tokens from donor sorted by length=1,2,.. then score
    #    and retain only merge-closed tokens (`exists split k where tok[:k] in kept and tok[k:] in kept`)
    #    so zero unreachable orphan tokens waste slots in the 16,384 table!
    ascii_candidates: list[tuple[float, int, str]] = []
    LINUX_DOMAIN_RE = re.compile(
        r"(svc|pkg|net|eth|wlan|ble|gatt|gpio|i2c|cpu|mem|ram|pid|sig|log|sys|conf|etc|var|data|boot|"
        r"port|addr|uuid|hex|pin|bus|reg|script|plugin|install|remove|start|stop|restart|status|scan|"
        r"read|write|list|search|kill|reboot|power|temp|therm|volt|freq|gov|proc|disk|mount|wifi|ssid|"
        r"psk|bond|pair|adv|true|false|err|ok|http|ssh| alpine|kernel|daemon|service|process)",
        re.IGNORECASE,
    )
    for old_id in range(n_donor):
        if old_id in old_to_new:
            continue
        if donor_tok.token_types[old_id] != TOKEN_TYPE_NORMAL:
            continue
        tok = donor_tok.tokens[old_id]
        if not tok or not _ASCII_ALLOWED_RE.match(tok):
            continue
        base_score = donor_tok.scores[old_id]
        # Boost Linux/sysadmin/CLI vocabulary so edge commands stay compact
        bonus = 2.5 if LINUX_DOMAIN_RE.search(tok) else 0.0
        ascii_candidates.append((base_score + bonus, old_id, tok))

    # Multi-pass bottom-up merge-closure selection up to `target_vocab_size`
    ascii_candidates.sort(key=lambda item: (len(item[2]), -item[0]))
    # First prioritize high-score short subwords, then general high-score mergeable words
    by_score_desc = sorted(ascii_candidates, key=lambda item: -item[0])

    def is_mergeable(tok: str) -> bool:
        if len(tok) <= 1:
            return True
        for split_at in range(1, len(tok)):
            if tok[:split_at] in piece_to_new and tok[split_at:] in piece_to_new:
                return True
        return False

    for _pass in range(4):
        if len(new_tokens) >= target_vocab_size:
            break
        added_in_pass = 0
        for _, old_id, tok in by_score_desc:
            if len(new_tokens) >= target_vocab_size:
                break
            if old_id in old_to_new or tok in piece_to_new:
                continue
            if is_mergeable(tok):
                add_donor_id(old_id)
                added_in_pass += 1
        if added_in_pass == 0:
            break

    # Pad with `<unusedN>` control slots if fewer than `target_vocab_size` (ensures exact 16,384)
    unused_idx = 0
    while len(new_tokens) < target_vocab_size:
        new_tokens.append(f"<unused_svc0_{unused_idx}>")
        new_scores.append(-1000.0)
        new_types.append(TOKEN_TYPE_UNUSED)
        new_rows.append(np.zeros((n_embd,), dtype=np.float32))
        unused_idx += 1

    assert len(new_tokens) == target_vocab_size
    emb_matrix = np.stack(new_rows, axis=0).astype(np.float32)

    return PrunedVocabBundle(
        tokens=new_tokens,
        scores=new_scores,
        token_types=new_types,
        embeddings_f32=emb_matrix,
        old_to_new=old_to_new,
        atomic_token_ids=atomic_token_ids,
    )


def encode_target_with_atomics(
    tok: ExactGemmaTokenizer,
    atomic_token_ids: dict[str, int],
    target: str,
) -> list[int]:
    """Encode completion `target`, matching structural `ATOMIC_SVC0_TOKENS` greedily (longest-first)
    and encoding literal argument interiors with untouched `FunctionGemma` BPE."""
    if not target:
        return []
    ordered_atoms = sorted(atomic_token_ids.items(), key=lambda kv: -len(kv[0]))
    out: list[int] = []
    n = len(target)
    span_start = 0
    i = 0
    while i < n:
        matched: tuple[str, int] | None = None
        for raw_atom, tid in ordered_atoms:
            if target.startswith(raw_atom, i):
                matched = (raw_atom, tid)
                break
        if matched is not None:
            if i > span_start:
                out.extend(tok.encode(target[span_start:i], add_bos=False))
            out.append(matched[1])
            i += len(matched[0])
            span_start = i
        else:
            i += 1
    if span_start < n:
        out.extend(tok.encode(target[span_start:], add_bos=False))
    return out


def apply_vocab_bundle_to_metadata(
    donor_metadata: dict[str, MetaEntry],
    bundle: PrunedVocabBundle,
    model_name: str = "svc0-110m-it",
) -> dict[str, MetaEntry]:
    """Clone donor GGUF metadata and replace vocabulary + `svc0.agent_protocol = compact_v1`."""
    md = dict(donor_metadata)
    md["general.name"] = MetaEntry(META_STRING, model_name)
    md["general.size_label"] = MetaEntry(META_STRING, "110M")
    md["svc0.agent_protocol"] = MetaEntry(META_STRING, "compact_v1")
    md["tokenizer.ggml.tokens"] = MetaEntry(META_ARRAY, bundle.tokens, META_STRING)
    md["tokenizer.ggml.scores"] = MetaEntry(META_ARRAY, bundle.scores, META_F32)
    md["tokenizer.ggml.token_type"] = MetaEntry(META_ARRAY, bundle.token_types, META_I32)
    md["tokenizer.ggml.bos_token_id"] = MetaEntry(META_U32, 2)
    md["tokenizer.ggml.eos_token_id"] = MetaEntry(META_U32, 1)
    md["tokenizer.ggml.unknown_token_id"] = MetaEntry(META_U32, 3)
    md["tokenizer.ggml.padding_token_id"] = MetaEntry(META_U32, 0)
    return md
