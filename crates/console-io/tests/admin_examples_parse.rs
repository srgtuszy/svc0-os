//! Validates that every Tier-0 command inside ```svc0-tier0 blocks in `examples/admin/*.md`
//! parses cleanly via `console_io::tier0::parse_tier0_command`.

use std::fs;
use std::path::PathBuf;

use console_io::tier0::{parse_tier0_command, Tier0Command};

#[test]
fn all_admin_example_tier0_commands_parse_cleanly() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let admin_dir = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .join("examples")
        .join("admin");

    assert!(
        admin_dir.is_dir(),
        "missing examples/admin directory at {}",
        admin_dir.display()
    );

    let mut entries: Vec<PathBuf> = fs::read_dir(&admin_dir)
        .expect("read examples/admin")
        .filter_map(|e| e.ok().map(|entry| entry.path()))
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("md"))
        .collect();
    entries.sort();

    let mut checked_commands = 0usize;

    for path in entries {
        let raw = fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
        let mut in_tier0_fence = false;

        for (idx, line) in raw.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed == "```svc0-tier0" {
                in_tier0_fence = true;
                continue;
            }
            if in_tier0_fence && trimmed == "```" {
                in_tier0_fence = false;
                continue;
            }
            if !in_tier0_fence || trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }

            let parsed = parse_tier0_command(trimmed).unwrap_or_else(|| {
                panic!(
                    "{}:{}: expected Tier-0 '!' command, got {:?}",
                    path.display(),
                    idx + 1,
                    trimmed
                )
            });

            let cmd = parsed.unwrap_or_else(|err| {
                panic!(
                    "{}:{}: Tier-0 parse error for {:?}: {err}",
                    path.display(),
                    idx + 1,
                    trimmed
                )
            });

            assert!(
                !matches!(cmd, Tier0Command::DynamicAlias { .. }),
                "{}:{}: built-in admin example {:?} fell back to DynamicAlias",
                path.display(),
                idx + 1,
                trimmed
            );
            checked_commands += 1;
        }

        assert!(
            !in_tier0_fence,
            "{}: unclosed ```svc0-tier0 code block",
            path.display()
        );
    }

    assert!(
        checked_commands >= 40,
        "expected at least 40 Tier-0 commands across examples/admin/*.md, found {checked_commands}"
    );
}
