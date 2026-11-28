//! Extensible Core & Alpine (`.apk`) Plugin Registry and Top-K Retriever (`crates/plugin-registry`).

#![forbid(unsafe_code)]

use abi_contract::{
    ConversationTurn, KernelEvent, PluginCall, PluginFilter, PluginHost, PluginSpec, SysAdminTool,
};

/// Thread-safe registry of compiled-in Core Plugins and cryptographically verified
/// Alpine `.apk` plugins.
#[derive(Debug, Default)]
pub struct PluginRegistry {
    specs: Vec<PluginSpec>,
}

impl PluginRegistry {
    pub fn new_empty() -> Self {
        Self { specs: Vec::new() }
    }
}

impl PluginHost for PluginRegistry {
    fn list_plugins(&self, _filter: PluginFilter) -> Vec<PluginSpec> {
        self.specs.clone()
    }

    fn get_plugin(&self, name: &str) -> Option<PluginSpec> {
        self.specs.iter().find(|s| s.name == name).cloned()
    }

    fn resolve_tier0_alias(&self, bang_cmd: &str) -> Option<PluginSpec> {
        self.specs
            .iter()
            .find(|s| s.enabled && s.tier0_alias.as_deref() == Some(bang_cmd))
            .cloned()
    }

    fn set_plugin_enabled(&self, name: &str, _enabled: bool) -> Result<PluginSpec, String> {
        Err(format!("plugin '{name}' not found"))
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
        self.specs.iter().filter(|s| s.enabled).take(k).cloned().collect()
    }

    fn resolve_call(&self, call: &PluginCall) -> Result<SysAdminTool, String> {
        let ext_safety = self
            .specs
            .iter()
            .find(|s| s.enabled && s.name == call.name)
            .map(|s| s.safety);
        SysAdminTool::from_plugin_call(call, ext_safety)
    }
}
