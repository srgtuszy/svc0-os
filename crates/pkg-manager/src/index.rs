//! `APKINDEX` parser, search ranker, and deterministic topological dependency solver.

use abi_contract::{PackageSummary, MAX_PACKAGE_ROWS};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Single parsed package stanza from an Alpine `APKINDEX` catalog.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApkIndexEntry {
    /// `C:` base64 SHA-1 control stream checksum (`Q1...`).
    pub checksum: String,
    /// `P:` package name.
    pub name: String,
    /// `V:` package version (`1.2.3-r0`).
    pub version: String,
    /// `A:` architecture (`x86_64`, `aarch64`, `noarch`).
    pub arch: String,
    /// `S:` compressed `.apk` size in bytes.
    pub apk_size_bytes: u64,
    /// `I:` installed size in bytes.
    pub installed_bytes: u64,
    /// `T:` human-readable description.
    pub description: String,
    /// `D:` raw dependency tokens (`pkgname`, `so:libfoo.so.1`, `cmd:bar`, `>=1.0`, `!conflict`).
    pub dependencies: Vec<String>,
    /// `p:` provided capabilities (`so:libfoo.so.1=1.0`, `cmd:bar=1.0`, virtual names).
    pub provides: Vec<String>,
    /// Source repository base URL where `{name}-{version}.apk` resides.
    pub repo_url: String,
}

impl ApkIndexEntry {
    fn empty(repo_url: &str) -> Self {
        Self {
            checksum: String::new(),
            name: String::new(),
            version: String::new(),
            arch: String::new(),
            apk_size_bytes: 0,
            installed_bytes: 0,
            description: String::new(),
            dependencies: Vec::new(),
            provides: Vec::new(),
            repo_url: repo_url.to_string(),
        }
    }

    pub fn apk_filename(&self) -> String {
        format!("{}-{}.apk", self.name, self.version)
    }
}

/// Strip Alpine version comparison suffixes (`=1.0`, `>=1.2`, `<=2.0`, `>1`, `<2`, `~3.0`)
/// from a `D:` dependency or `p:` provide token.
pub fn strip_version_constraint(token: &str) -> &str {
    match token.find(['=', '<', '>', '~']) {
        Some(idx) => &token[..idx],
        None => token,
    }
}

/// Parse raw `APKINDEX` text into structured [`ApkIndexEntry`] records tagged with `repo_url`.
pub fn parse_apkindex(text: &str, repo_url: &str) -> Vec<ApkIndexEntry> {
    let mut entries = Vec::new();
    let mut current = ApkIndexEntry::empty(repo_url);
    let mut has_fields = false;

    for raw_line in text.lines() {
        let line = raw_line.trim_end_matches('\r');
        if line.is_empty() {
            if has_fields && !current.name.is_empty() && !current.version.is_empty() {
                entries.push(current);
            }
            current = ApkIndexEntry::empty(repo_url);
            has_fields = false;
            continue;
        }

        let bytes = line.as_bytes();
        if bytes.len() < 2 || bytes[1] != b':' {
            continue;
        }
        has_fields = true;
        let key = bytes[0] as char;
        let val = line[2..].trim();

        match key {
            'C' => current.checksum = val.to_string(),
            'P' => current.name = val.to_string(),
            'V' => current.version = val.to_string(),
            'A' => current.arch = val.to_string(),
            'S' => {
                if let Ok(v) = val.parse::<u64>() {
                    current.apk_size_bytes = v;
                }
            }
            'I' => {
                if let Ok(v) = val.parse::<u64>() {
                    current.installed_bytes = v;
                }
            }
            'T' => current.description = val.to_string(),
            'D' => {
                for tok in val.split_whitespace() {
                    current.dependencies.push(tok.to_string());
                }
            }
            'p' => {
                for tok in val.split_whitespace() {
                    current.provides.push(tok.to_string());
                }
            }
            _ => {}
        }
    }

    if has_fields && !current.name.is_empty() && !current.version.is_empty() {
        entries.push(current);
    }

    entries
}

/// Search indexed packages by case-insensitive `name` and `description`, ranking exact and prefix
/// matches first and capping results at [`MAX_PACKAGE_ROWS`].
pub fn search_entries(
    entries: &[ApkIndexEntry],
    query: &str,
    installed_names: &BTreeSet<String>,
) -> Vec<PackageSummary> {
    let q = query.trim().to_ascii_lowercase();
    let mut seen = BTreeSet::new();
    let mut ranked: Vec<(u8, String, &ApkIndexEntry)> = Vec::new();

    for entry in entries {
        if !seen.insert(entry.name.clone()) {
            continue;
        }
        let name_lower = entry.name.to_ascii_lowercase();
        let desc_lower = entry.description.to_ascii_lowercase();

        let rank = if q.is_empty() {
            3u8
        } else if name_lower == q {
            0u8
        } else if name_lower.starts_with(&q) {
            1u8
        } else if name_lower.contains(&q) {
            2u8
        } else if desc_lower.contains(&q) {
            3u8
        } else {
            continue;
        };

        ranked.push((rank, entry.name.clone(), entry));
    }

    ranked.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    ranked
        .into_iter()
        .take(MAX_PACKAGE_ROWS)
        .map(|(_, _, entry)| PackageSummary {
            name: entry.name.clone(),
            version: entry.version.clone(),
            description: entry.description.clone(),
            installed_bytes: entry.installed_bytes,
            installed: installed_names.contains(&entry.name),
        })
        .collect()
}

/// Installed package names and provided virtual/shared-object/command capabilities already present.
#[derive(Debug, Clone, Default)]
pub struct InstalledCapabilities {
    pub names: BTreeSet<String>,
    pub provides: BTreeSet<String>,
}

impl InstalledCapabilities {
    pub fn satisfies(&self, capability: &str) -> bool {
        self.names.contains(capability) || self.provides.contains(capability)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VisitState {
    Visiting,
    Visited,
}

/// Resolve deterministic topological installation order (dependencies before dependents)
/// for `target_name`, skipping packages already satisfied in `installed`.
pub fn resolve_install_plan(
    entries: &[ApkIndexEntry],
    target_name: &str,
    installed: &InstalledCapabilities,
) -> Result<Vec<ApkIndexEntry>, String> {
    let clean_target = strip_version_constraint(target_name.trim());
    if clean_target.is_empty() {
        return Err("empty target package name".to_string());
    }

    let mut by_name: BTreeMap<String, ApkIndexEntry> = BTreeMap::new();
    let mut by_provide: BTreeMap<String, Vec<String>> = BTreeMap::new();

    for entry in entries {
        if by_name.contains_key(&entry.name) {
            continue;
        }
        by_name.insert(entry.name.clone(), entry.clone());
        for raw_prov in &entry.provides {
            let cap = strip_version_constraint(raw_prov.trim());
            if !cap.is_empty() {
                by_provide
                    .entry(cap.to_string())
                    .or_default()
                    .push(entry.name.clone());
            }
        }
    }

    for providers in by_provide.values_mut() {
        providers.sort();
        providers.dedup();
    }

    let root_pkg_name = resolve_capability_name(clean_target, &by_name, &by_provide)
        .ok_or_else(|| format!("package '{clean_target}' not found in synced APKINDEX"))?;

    if installed.names.contains(&root_pkg_name) {
        return Ok(Vec::new());
    }

    let mut visit_state: BTreeMap<String, VisitState> = BTreeMap::new();
    let mut order: Vec<ApkIndexEntry> = Vec::new();

    dfs_visit(
        &root_pkg_name,
        &by_name,
        &by_provide,
        installed,
        &mut visit_state,
        &mut order,
    )?;

    Ok(order)
}

fn resolve_capability_name(
    capability: &str,
    by_name: &BTreeMap<String, ApkIndexEntry>,
    by_provide: &BTreeMap<String, Vec<String>>,
) -> Option<String> {
    if by_name.contains_key(capability) {
        return Some(capability.to_string());
    }
    by_provide
        .get(capability)
        .and_then(|providers| providers.first().cloned())
}

fn dfs_visit(
    pkg_name: &str,
    by_name: &BTreeMap<String, ApkIndexEntry>,
    by_provide: &BTreeMap<String, Vec<String>>,
    installed: &InstalledCapabilities,
    visit_state: &mut BTreeMap<String, VisitState>,
    order: &mut Vec<ApkIndexEntry>,
) -> Result<(), String> {
    let pkg = by_name
        .get(pkg_name)
        .ok_or_else(|| format!("internal solver error: missing index entry '{pkg_name}'"))?;

    visit_state.insert(pkg_name.to_string(), VisitState::Visiting);

    for raw_dep in &pkg.dependencies {
        let trimmed = raw_dep.trim();
        if trimmed.is_empty() || trimmed.starts_with('!') {
            continue;
        }
        let cap = strip_version_constraint(trimmed);
        if cap.is_empty() {
            continue;
        }

        // Self-satisfaction check (`P:` or own `p:`)
        if cap == pkg.name
            || pkg
                .provides
                .iter()
                .any(|p| strip_version_constraint(p.trim()) == cap)
        {
            continue;
        }

        if installed.satisfies(cap) {
            continue;
        }

        let dep_pkg_name = resolve_capability_name(cap, by_name, by_provide).ok_or_else(|| {
            format!(
                "unsatisfied dependency '{cap}' (from '{trimmed}') required by '{}'",
                pkg.name
            )
        })?;

        if installed.names.contains(&dep_pkg_name) {
            continue;
        }

        match visit_state.get(&dep_pkg_name).copied() {
            None => {
                dfs_visit(
                    &dep_pkg_name,
                    by_name,
                    by_provide,
                    installed,
                    visit_state,
                    order,
                )?;
            }
            Some(VisitState::Visiting) | Some(VisitState::Visited) => {}
        }
    }

    visit_state.insert(pkg_name.to_string(), VisitState::Visited);
    order.push(pkg.clone());
    Ok(())
}
