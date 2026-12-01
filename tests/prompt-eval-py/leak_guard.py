#!/usr/bin/env python3
"""Benchmark contamination & near-duplicate guard for `svc0-os` model training.

Ensures zero prompt leakage from `tests/prompt-eval/datasets/*.evalset.json` into
synthetic training or DPO datasets via three complementary checks:
  1. Exact normalized substring containment (for prompts >= 16 chars)
  2. Character 4-gram Jaccard similarity (`>= 0.55` blocked)
  3. Content-word token Jaccard similarity (`>= 0.72` blocked)
  4. Normalized Levenshtein similarity (`>= 0.78` blocked)
"""

from __future__ import annotations

import json
import pathlib
import re
from typing import Iterable

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_DATASETS_DIR = REPO_ROOT / "tests" / "prompt-eval" / "datasets"

_WS_RE = re.compile(r"\s+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9/._:-]+")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "can",
        "check",
        "could",
        "do",
        "for",
        "get",
        "have",
        "how",
        "i",
        "in",
        "is",
        "it",
        "list",
        "me",
        "my",
        "now",
        "of",
        "on",
        "or",
        "please",
        "right",
        "show",
        "the",
        "this",
        "to",
        "us",
        "we",
        "what",
        "with",
        "you",
    }
)


def normalize_text(text: str) -> str:
    lowered = text.lower().strip()
    cleaned = _NON_ALNUM_RE.sub(" ", lowered)
    return _WS_RE.sub(" ", cleaned).strip()


def char_ngrams(norm: str, n: int = 4) -> frozenset[str]:
    padded = f" {norm} "
    if len(padded) < n:
        return frozenset({padded}) if padded.strip() else frozenset()
    return frozenset(padded[i : i + n] for i in range(len(padded) - n + 1))


def content_tokens(norm: str) -> frozenset[str]:
    toks = [t for t in norm.split(" ") if t and t not in _STOPWORDS]
    if not toks:
        toks = [t for t in norm.split(" ") if t]
    return frozenset(toks)


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / float(len(a | b))


def levenshtein_similarity(a: str, b: str, min_sim: float = 0.0) -> float:
    if a == b:
        return 1.0
    la, lb = len(a), len(b)
    if la == 0 or lb == 0:
        return 0.0
    max_len = la if la >= lb else lb
    diff_len = la - lb if la >= lb else lb - la
    if diff_len / float(max_len) > 0.35:
        return 0.0
    if min_sim > 0.0:
        max_dist = int((1.0 - min_sim) * max_len + 1e-9)
        if diff_len > max_dist:
            return 0.0
        # Exact multiset bound: `dist >= max_len - sum_c min(count_a(c), count_b(c))`
        common = 0
        for ch in set(a):
            ca = a.count(ch)
            cb = b.count(ch)
            common += ca if ca <= cb else cb
        if max_len - common > max_dist:
            return 0.0
        if la > lb:
            a, b = b, a
            la, lb = lb, la
        inf = max_dist + 1
        prev = list(range(lb + 1))
        for i, ca in enumerate(a, start=1):
            lo = 1 if i <= max_dist else i - max_dist
            hi = lb if i + max_dist >= lb else i + max_dist
            cur = [inf] * (lb + 1)
            if i <= max_dist:
                cur[0] = i
            row_min = cur[0]
            for j in range(lo, hi + 1):
                cost = 0 if ca == b[j - 1] else 1
                v = prev[j] + 1
                ins = cur[j - 1] + 1
                if ins < v:
                    v = ins
                sub = prev[j - 1] + cost
                if sub < v:
                    v = sub
                cur[j] = v
                if v < row_min:
                    row_min = v
            if row_min > max_dist:
                return 0.0
            prev = cur
        dist = prev[lb]
        if dist > max_dist:
            return 0.0
        return 1.0 - (dist / float(max_len))

    prev = list(range(lb + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i] + [0] * lb
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    dist = prev[lb]
    return 1.0 - (dist / float(max_len))


class HeldOutLeakGuard:
    """Fast index over all held-out evaluation user prompts."""

    def __init__(
        self,
        heldout_prompts: Iterable[str],
        *,
        char_4gram_max: float = 0.55,
        token_jaccard_max: float = 0.72,
        edit_sim_max: float = 0.78,
    ) -> None:
        self.char_4gram_max = char_4gram_max
        self.token_jaccard_max = token_jaccard_max
        self.edit_sim_max = edit_sim_max
        self._entries: list[tuple[str, str, frozenset[str], frozenset[str]]] = []

        seen: set[str] = set()
        for raw in heldout_prompts:
            norm = normalize_text(raw)
            if not norm or norm in seen:
                continue
            seen.add(norm)
            self._entries.append((raw, norm, char_ngrams(norm, 4), content_tokens(norm)))

    @classmethod
    def from_datasets_dir(
        cls,
        datasets_dir: pathlib.Path = DEFAULT_DATASETS_DIR,
        **kwargs: float,
    ) -> "HeldOutLeakGuard":
        prompts: list[str] = []
        for path in sorted(datasets_dir.glob("*.evalset.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            for case in data.get("eval_cases", []):
                for turn in case.get("conversation", []):
                    parts = turn.get("user_content", {}).get("parts", [])
                    txt = "".join(p.get("text", "") for p in parts).strip()
                    if txt and txt not in ("y", "n", "yes", "no"):
                        prompts.append(txt)
        return cls(prompts, **kwargs)

    @property
    def indexed_count(self) -> int:
        return len(self._entries)

    def check_prompt(self, candidate: str) -> tuple[bool, str]:
        """Return `(is_leaked, reason)`."""
        norm = normalize_text(candidate)
        if not norm:
            return False, ""
        c_grams = char_ngrams(norm, 4)
        c_toks = content_tokens(norm)

        for orig, h_norm, h_grams, h_toks in self._entries:
            if norm == h_norm:
                return True, f"exact match with held-out prompt {orig!r}"
            if len(h_norm) >= 16 and (h_norm in norm or (len(norm) >= 16 and norm in h_norm)):
                return True, f"substring overlap with held-out prompt {orig!r}"
            g_sim = jaccard(c_grams, h_grams)
            if g_sim >= self.char_4gram_max:
                return True, f"4-gram Jaccard {g_sim:.2f} >= {self.char_4gram_max} vs {orig!r}"
            if len(h_toks) >= 2 and len(c_toks) >= 2:
                t_sim = jaccard(c_toks, h_toks)
                if t_sim >= self.token_jaccard_max:
                    return True, f"token Jaccard {t_sim:.2f} >= {self.token_jaccard_max} vs {orig!r}"
            e_sim = levenshtein_similarity(norm, h_norm, self.edit_sim_max)
            if e_sim >= self.edit_sim_max:
                return True, f"edit similarity {e_sim:.2f} >= {self.edit_sim_max} vs {orig!r}"
        return False, ""
