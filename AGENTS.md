# Agent Rules for `svc0-os`

Follow these rules in Antigravity, OpenCode, and Pi when you work in this repository.

## 1. Read the Technical Design First

Read [DESIGN.md](./DESIGN.md) before you change any Rust crate, ABI type, or security boundary. That file lists the crate graph, safety invariants, file maps, and verification commands.

## 2. Use ASD-STE100 Simplified Technical English

Apply the `asd-ste100` skill (`~/.agents/skills/asd-ste100/SKILL.md`) to every reply and every documentation file (`README.md`, `DESIGN.md`, `docs/*.md`, and `examples/**/*.md`):

- Use active voice.
- Use simple tenses (present, past, or future).
- Keep instruction sentences to 20 words or fewer.
- Keep description sentences to 25 words or fewer.
- Put one instruction in each sentence.
- Keep noun clusters to 3 words or fewer.
- Use one verb for one action across the document.
- Keep exact code identifiers, paths, and technical terms in backticks.

## 3. Respect Hard System Invariants

Never break these system rules:

- Zero C or C++ code in `/init`.
- Zero `glibc` in `/init` (static `musl` target only).
- Zero `/bin/sh` execution or `Command::new` calls in production code.
- Keep `#![forbid(unsafe_code)]` in `pkg-manager`, `plugin-registry`, and `script-engine`.
- Add a `// SAFETY:` comment above every `unsafe` block in crates that allow `unsafe`.
- Keep `#[serde(deny_unknown_fields)]` on `SysAdminTool` and `AgentDecision`.

## 4. Build and Check Inside Rootless Podman

Run Rust builds, QEMU tests, and OS benchmarks through `./scripts/podman-run.sh`. Use `uv` for Python scripts under `tests/prompt-eval-py/`.

```bash
./scripts/podman-run.sh cargo check --workspace --target x86_64-unknown-linux-musl
./scripts/podman-run.sh cargo test --workspace --lib
python3 tests/audit-unsafe.py
```

Run `./scripts/podman-run.sh just smoke` after changes that touch `PID 1`, `seccomp`, `pkg-manager`, `svc-supervisor`, or `llm-harness`.
