//! Validates that every `.svc0` sample under `examples/scripts/` parses cleanly.

use std::fs;
use std::path::PathBuf;

#[test]
fn all_example_svc0_scripts_parse_cleanly() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let scripts_dir = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .join("examples")
        .join("scripts");

    assert!(
        scripts_dir.is_dir(),
        "missing examples/scripts directory at {}",
        scripts_dir.display()
    );

    let mut checked = 0usize;
    let mut entries: Vec<PathBuf> = fs::read_dir(&scripts_dir)
        .expect("read examples/scripts")
        .filter_map(|e| e.ok().map(|entry| entry.path()))
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("svc0"))
        .collect();
    entries.sort();

    for path in entries {
        let raw = fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
        let parsed = script_engine::parse_script(&raw)
            .unwrap_or_else(|e| panic!("failed to parse {}: {e}", path.display()));
        assert!(
            !parsed.statements.is_empty(),
            "example script {} contains zero executable statements",
            path.display()
        );
        checked += 1;
    }

    assert!(
        checked >= 7,
        "expected at least 7 .svc0 script samples, found {checked}"
    );
}
