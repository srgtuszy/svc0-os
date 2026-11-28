//! Extensible Core & Alpine (`.apk`) Plugin Registry and Top-K Retriever (`crates/plugin-registry`).

#![forbid(unsafe_code)]

pub mod core_plugins;
pub mod manifest;
pub mod retriever;

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

use abi_contract::{
    ConversationTurn, KernelEvent, PluginCall, PluginFilter, PluginHost, PluginSource, PluginSpec,
    SysAdminTool,
};

pub use core_plugins::core_plugin_specs;
pub use manifest::parse_plugin_manifest;
pub use retriever::TopKPluginRetriever;

/// Callback verifying that an on-disk `.plugin` manifest path belongs to an installed
/// Alpine package in `pkgdb.json` whose live SHA-256 digest matches the recorded hash,
/// returning `Some(owning_package_name)` when verified.
pub type ManifestVerifier = Arc<dyn Fn(&Path) -> Option<String> + Send + Sync>;

/// Single-read TOCTOU-free callback verifying already-read `raw_bytes` for `path` against `pkgdb.json`.
pub type ManifestBytesVerifier = Arc<dyn Fn(&Path, &[u8]) -> Option<String> + Send + Sync>;

/// Configuration for [`PluginRegistry`].
#[derive(Clone)]
pub struct PluginRegistryConfig {
    pub root_dir: PathBuf,
    pub plugin_dirs: Vec<PathBuf>,
    pub state_file: PathBuf,
    pub manifest_verifier: Option<ManifestVerifier>,
    pub manifest_bytes_verifier: Option<ManifestBytesVerifier>,
}

impl std::fmt::Debug for PluginRegistryConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PluginRegistryConfig")
            .field("root_dir", &self.root_dir)
            .field("plugin_dirs", &self.plugin_dirs)
            .field("state_file", &self.state_file)
            .field(
                "has_verifier",
                &(self.manifest_verifier.is_some() || self.manifest_bytes_verifier.is_some()),
            )
            .finish()
    }
}

impl Default for PluginRegistryConfig {
    fn default() -> Self {
        Self {
            root_dir: PathBuf::from("/"),
            plugin_dirs: vec![
                PathBuf::from("/usr/lib/svc0/plugins"),
                PathBuf::from("/etc/svc0/plugins"),
            ],
            state_file: PathBuf::from("/etc/svc0/plugins-state.json"),
            manifest_verifier: None,
            manifest_bytes_verifier: None,
        }
    }
}

/// Thread-safe registry of compiled-in Core Plugins and cryptographically verified
/// Alpine `.apk` plugins implementing [`PluginHost`].
#[derive(Debug)]
pub struct PluginRegistry {
    config: PluginRegistryConfig,
    specs: RwLock<Vec<PluginSpec>>,
}

impl Default for PluginRegistry {
    fn default() -> Self {
        Self::with_core_plugins()
    }
}

impl PluginRegistry {
    /// Create an empty registry (primarily for unit tests).
    pub fn new_empty() -> Self {
        Self {
            config: PluginRegistryConfig::default(),
            specs: RwLock::new(Vec::new()),
        }
    }

    /// Create an in-memory registry seeded with all 34 compiled-in Core Plugins.
    pub fn with_core_plugins() -> Self {
        Self {
            config: PluginRegistryConfig::default(),
            specs: RwLock::new(core_plugin_specs()),
        }
    }

    /// Create a registry from `config`, loading all 34 Core Plugins, persisted enable/disable
    /// overrides from `config.state_file`, and verified external `.plugin` manifests.
    pub fn new(config: PluginRegistryConfig) -> Self {
        let reg = Self {
            config,
            specs: RwLock::new(core_plugin_specs()),
        };
        let _ = reg.reload_external_plugins();
        reg
    }

    pub fn config(&self) -> &PluginRegistryConfig {
        &self.config
    }

    /// Insert or replace an external [`PluginSpec`] in memory for unit testing.
    pub fn register_external_for_test(&self, spec: PluginSpec) -> Result<(), String> {
        if !matches!(spec.source, PluginSource::Package { .. }) {
            return Err("register_external_for_test requires PluginSource::Package".to_string());
        }
        manifest::validate_external_spec(&spec)?;
        let mut guard = self
            .specs
            .write()
            .map_err(|_| "plugin registry lock poisoned".to_string())?;
        if let Some(existing) = guard.iter_mut().find(|s| s.name == spec.name) {
            *existing = spec;
        } else {
            guard.push(spec);
        }
        Ok(())
    }

    fn resolved_plugin_dirs(&self) -> Vec<PathBuf> {
        self.config
            .plugin_dirs
            .iter()
            .map(|d| resolve_under_root(&self.config.root_dir, d))
            .collect()
    }

    fn resolved_state_file(&self) -> PathBuf {
        resolve_under_root(&self.config.root_dir, &self.config.state_file)
    }

    fn load_enabled_overrides(&self) -> Result<BTreeMap<String, bool>, String> {
        let path = self.resolved_state_file();
        match fs::read_to_string(&path) {
            Ok(raw) => {
                if raw.trim().is_empty() {
                    return Ok(BTreeMap::new());
                }
                serde_json::from_str::<BTreeMap<String, bool>>(&raw).map_err(|e| {
                    format!(
                        "failed to parse plugin state file '{}': {e}",
                        path.display()
                    )
                })
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(BTreeMap::new()),
            Err(e) => Err(format!(
                "failed to read plugin state file '{}': {e}",
                path.display()
            )),
        }
    }

    fn persist_enabled_overrides_best_effort(&self, specs: &[PluginSpec]) {
        let state_path = self.resolved_state_file();
        let mut state: BTreeMap<String, bool> = BTreeMap::new();
        for s in specs {
            if !s.enabled {
                state.insert(s.name.clone(), false);
            }
        }
        let Ok(json) = serde_json::to_string_pretty(&state) else {
            return;
        };
        if let Some(parent) = state_path.parent() {
            if fs::create_dir_all(parent).is_err() {
                return;
            }
        }
        let tmp_name = format!(
            ".{}.tmp",
            state_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("plugins-state.json")
        );
        let tmp_path = state_path.with_file_name(tmp_name);
        if fs::write(&tmp_path, json).is_ok() {
            let _ = fs::rename(&tmp_path, &state_path);
        }
    }
}

impl PluginHost for PluginRegistry {
    fn list_plugins(&self, filter: PluginFilter) -> Vec<PluginSpec> {
        let Ok(guard) = self.specs.read() else {
            return Vec::new();
        };
        guard
            .iter()
            .filter(|s| match filter {
                PluginFilter::All => true,
                PluginFilter::Core => matches!(s.source, PluginSource::Core { .. }),
                PluginFilter::Package => matches!(s.source, PluginSource::Package { .. }),
            })
            .cloned()
            .collect()
    }

    fn get_plugin(&self, name: &str) -> Option<PluginSpec> {
        self.specs
            .read()
            .ok()?
            .iter()
            .find(|s| s.name == name)
            .cloned()
    }

    fn resolve_tier0_alias(&self, bang_cmd: &str) -> Option<PluginSpec> {
        self.specs
            .read()
            .ok()?
            .iter()
            .find(|s| s.enabled && s.tier0_alias.as_deref() == Some(bang_cmd))
            .cloned()
    }

    fn set_plugin_enabled(&self, name: &str, enabled: bool) -> Result<PluginSpec, String> {
        let mut guard = self
            .specs
            .write()
            .map_err(|_| "plugin registry lock poisoned".to_string())?;
        let updated = {
            let spec = guard
                .iter_mut()
                .find(|s| s.name == name)
                .ok_or_else(|| format!("plugin '{name}' not found"))?;
            spec.enabled = enabled;
            spec.clone()
        };
        self.persist_enabled_overrides_best_effort(&guard);
        Ok(updated)
    }

    fn reload_external_plugins(&self) -> Result<usize, String> {
        let overrides = self.load_enabled_overrides()?;
        let mut next_specs = core_plugin_specs();
        let mut seen_names: HashSet<String> = next_specs.iter().map(|s| s.name.clone()).collect();
        let mut seen_aliases: HashSet<String> = next_specs
            .iter()
            .filter_map(|s| s.tier0_alias.clone())
            .collect();
        let mut external_count = 0usize;

        for dir in self.resolved_plugin_dirs() {
            let Ok(entries) = fs::read_dir(&dir) else {
                continue;
            };
            let mut paths: Vec<PathBuf> = entries
                .filter_map(|res| res.ok().map(|e| e.path()))
                .filter(|p| {
                    p.extension().and_then(|e| e.to_str()) == Some("plugin")
                        && fs::metadata(p).map(|m| m.is_file()).unwrap_or(false)
                })
                .collect();
            paths.sort();

            for disk_path in paths {
                let Ok(meta) = fs::symlink_metadata(&disk_path) else {
                    continue;
                };
                if meta.len() > 65_536 {
                    continue;
                }
                let Ok(raw_bytes) = fs::read(&disk_path) else {
                    continue;
                };
                if raw_bytes.len() > 65_536 {
                    continue;
                }

                let (pkg_name, sha256_verified) =
                    if let Some(ref verify_bytes) = self.config.manifest_bytes_verifier {
                        let Some(pkg) = verify_bytes(&disk_path, &raw_bytes) else {
                            continue;
                        };
                        (pkg, true)
                    } else if let Some(ref verify) = self.config.manifest_verifier {
                        use sha2::Digest as _;
                        let digest_before = sha2::Sha256::digest(&raw_bytes);
                        let Some(pkg) = verify(&disk_path) else {
                            continue;
                        };
                        let Ok(recheck) = fs::read(&disk_path) else {
                            continue;
                        };
                        if sha2::Sha256::digest(&recheck) != digest_before {
                            continue;
                        }
                        (pkg, true)
                    } else {
                        let fallback_pkg = disk_path
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .unwrap_or("local")
                            .to_string();
                        (fallback_pkg, false)
                    };

                let Ok(raw) = String::from_utf8(raw_bytes) else {
                    continue;
                };
                let manifest_path_str = disk_path.to_string_lossy().into_owned();
                let Ok(spec) =
                    parse_plugin_manifest(&raw, &pkg_name, &manifest_path_str, sha256_verified)
                else {
                    continue;
                };

                if !seen_names.insert(spec.name.clone()) {
                    continue;
                }
                if let Some(ref alias) = spec.tier0_alias {
                    if !seen_aliases.insert(alias.clone()) {
                        continue;
                    }
                }

                next_specs.push(spec);
                external_count += 1;
            }
        }

        for spec in &mut next_specs {
            if let Some(&enabled) = overrides.get(&spec.name) {
                spec.enabled = enabled;
            }
        }

        let mut guard = self
            .specs
            .write()
            .map_err(|_| "plugin registry lock poisoned".to_string())?;
        *guard = next_specs;
        Ok(external_count)
    }

    fn retrieve_top_k(
        &self,
        query: &str,
        history: &[ConversationTurn],
        recent_events: &[KernelEvent],
        k: usize,
    ) -> Vec<PluginSpec> {
        let Ok(guard) = self.specs.read() else {
            return Vec::new();
        };
        TopKPluginRetriever::retrieve(&guard, query, history, recent_events, k)
    }

    fn resolve_call(&self, call: &PluginCall) -> Result<SysAdminTool, String> {
        let guard = self
            .specs
            .read()
            .map_err(|_| "plugin registry lock poisoned".to_string())?;
        let spec = guard
            .iter()
            .find(|s| s.name == call.name)
            .ok_or_else(|| format!("unknown plugin '{}'", call.name))?;
        if !spec.enabled {
            return Err(format!("plugin '{}' is currently disabled", call.name));
        }
        spec.validate_call(call)?;
        let ext_safety = matches!(spec.source, PluginSource::Package { .. }).then_some(spec.safety);
        SysAdminTool::from_plugin_call(call, ext_safety)
    }
}

fn resolve_under_root(root_dir: &Path, path: &Path) -> PathBuf {
    if root_dir == Path::new("/") || path.starts_with(root_dir) {
        path.to_path_buf()
    } else {
        root_dir.join(path.strip_prefix("/").unwrap_or(path))
    }
}

#[cfg(test)]
mod tests;
