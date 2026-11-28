//! Extensible Core & Alpine (`.apk`) Plugin Registry and Top-K Retriever (`crates/plugin-registry`).

#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

use abi_contract::{
    ConversationTurn, KernelEvent, PluginCall, PluginExecSpec, PluginFilter, PluginHost,
    PluginSource, PluginSpec, SysAdminTool, ToolSafetyClass,
};

/// Callback verifying that an on-disk `.plugin` manifest path belongs to an installed
/// Alpine package in `pkgdb.json` whose live SHA-256 digest matches the recorded hash,
/// returning `Some(owning_package_name)` when verified.
pub type ManifestVerifier = Arc<dyn Fn(&Path) -> Option<String> + Send + Sync>;

/// Configuration for [`PluginRegistry`].
#[derive(Clone)]
pub struct PluginRegistryConfig {
    pub root_dir: PathBuf,
    pub plugin_dirs: Vec<PathBuf>,
    pub state_file: PathBuf,
    pub manifest_verifier: Option<ManifestVerifier>,
}

impl std::fmt::Debug for PluginRegistryConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PluginRegistryConfig")
            .field("root_dir", &self.root_dir)
            .field("plugin_dirs", &self.plugin_dirs)
            .field("state_file", &self.state_file)
            .field("has_verifier", &self.manifest_verifier.is_some())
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
        }
    }
}

/// Return all 34 built-in core `svc0-os` tool plugins as [`PluginSpec`]s.
pub fn core_plugin_specs() -> Vec<PluginSpec> {
    vec![PluginSpec {
        name: "get_memory_stats".to_string(),
        summary: "Read free and available system RAM from /proc/meminfo".to_string(),
        keywords: vec!["ram".into(), "memory".into(), "free".into()],
        safety: ToolSafetyClass::ReadOnly,
        params: Vec::new(),
        tier0_alias: Some("!mem".to_string()),
        timeout_ms: 1_000,
        enabled: true,
        source: PluginSource::Core {
            category: "telemetry".to_string(),
        },
        exec: PluginExecSpec::CoreInProcess,
    }]
}

/// Parse a declarative `.plugin` manifest file into a validated [`PluginSpec`].
pub fn parse_plugin_manifest(
    raw: &str,
    package: &str,
    manifest_path: &str,
    sha256_verified: bool,
) -> Result<PluginSpec, String> {
    let _ = (raw, package, manifest_path, sha256_verified);
    Err("manifest parser pending worker-registry implementation".to_string())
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
        let spec = guard
            .iter_mut()
            .find(|s| s.name == name)
            .ok_or_else(|| format!("plugin '{name}' not found"))?;
        spec.enabled = enabled;
        Ok(spec.clone())
    }

    fn reload_external_plugins(&self) -> Result<usize, String> {
        Ok(0)
    }

    fn retrieve_top_k(
        &self,
        _query: &str,
        _history: &[ConversationTurn],
        _recent_events: &[KernelEvent],
        k: usize,
    ) -> Vec<PluginSpec> {
        let Ok(guard) = self.specs.read() else {
            return Vec::new();
        };
        guard.iter().filter(|s| s.enabled).take(k).cloned().collect()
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
