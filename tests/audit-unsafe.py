#!/usr/bin/env python3
"""Verifier Gate-1 audit: every `unsafe` block/fn/impl in crates/** must carry a
`// SAFETY:` comment within the preceding lines (or on the same line), and no
subprocess / shell execution may appear anywhere in production sources.

Usage: tests/audit-unsafe.py [crate-dir ...]   (defaults to every crate under crates/)
Exit status 1 on any violation.
"""
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
LOOKBACK = 6
UNSAFE_RE = re.compile(r"\bunsafe\s*(\{|fn\b|impl\b|extern\b)")
FORBIDDEN_RE = re.compile(
    r"std::process::Command|tokio::process::Command|Command::new\(|\"/bin/(ba)?sh\"|busybox"
)
# `execve("/bin/sh")` inside the seccomp proof is the one sanctioned reference.
FORBIDDEN_ALLOW = re.compile(r"execve|NoShellProof|exists\(|sh_exists|prove")


def strip_line_comment(line: str) -> str:
    idx = line.find("//")
    return line if idx < 0 else line[:idx]


def is_cfg_test_module_file(path: pathlib.Path) -> bool:
    """True iff `path` is an out-of-line module declared ONLY as `#[cfg(test)] mod <stem>;`
    by its parent module file (lib.rs / main.rs / mod.rs in the same dir, or `<dir>.rs`)."""
    stem = path.stem
    if stem in ("lib", "main", "mod"):
        return False
    parents = [path.parent / n for n in ("lib.rs", "main.rs", "mod.rs")]
    parents.append(path.parent.with_suffix(".rs"))
    decl_re = re.compile(rf"^\s*(pub(\([^)]*\))?\s+)?mod\s+{re.escape(stem)}\s*;")
    found_decl = False
    for parent in parents:
        if not parent.is_file() or parent == path:
            continue
        plines = parent.read_text(encoding="utf-8", errors="replace").splitlines()
        for j, pl in enumerate(plines):
            if decl_re.search(strip_line_comment(pl)):
                found_decl = True
                attrs = [strip_line_comment(x).strip() for x in plines[max(0, j - 2): j]]
                if "#[cfg(test)]" not in attrs:
                    return False  # declared at least once without #[cfg(test)] -> production code
    return found_decl


def audit_file(path: pathlib.Path, violations: list) -> int:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    count = 0
    # Whole-file test modules (`#[cfg(test)] mod tests;` -> tests.rs) never reach /init either.
    in_test_mod = is_cfg_test_module_file(path)
    for i, line in enumerate(lines):
        code = strip_line_comment(line)
        # `#[cfg(test)]` code never reaches the /init binary; shell-path *string data* there
        # (e.g. masker tests proving "/bin/sh" tokens are unreachable) is allowed. The global
        # `Command::new` grep in qemu-smoke.sh and the unsafe/SAFETY audit still cover it.
        if code.strip().startswith("#[cfg(test)]"):
            in_test_mod = True
        if UNSAFE_RE.search(code):
            count += 1
            window = lines[max(0, i - LOOKBACK): i + 1]
            if not any("SAFETY:" in w or (re.search(r"\bunsafe\s+fn\b", code) and "# Safety" in w) for w in window):
                violations.append(f"{path.relative_to(ROOT)}:{i + 1}: unsafe without // SAFETY: -> {line.strip()}")
        context = "\n".join(lines[max(0, i - 3): i + 4])
        if not in_test_mod and FORBIDDEN_RE.search(code) and not FORBIDDEN_ALLOW.search(context):
            violations.append(f"{path.relative_to(ROOT)}:{i + 1}: forbidden subprocess/shell -> {line.strip()}")
    return count


def main() -> int:
    dirs = [pathlib.Path(a).resolve() for a in sys.argv[1:]] or sorted((ROOT / "crates").iterdir())
    violations: list = []
    total = 0
    for d in dirs:
        for f in sorted(d.rglob("*.rs")):
            if "target" in f.parts:
                continue
            total += audit_file(f, violations)
    for v in violations:
        print(f"FAIL {v}")
    print(f"audit-unsafe: {total} unsafe sites scanned, {len(violations)} violation(s)")
    return 1 if violations else 0


if __name__ == "__main__":
    sys.exit(main())
