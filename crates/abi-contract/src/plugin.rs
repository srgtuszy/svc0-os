//! Extensible Plugin System ABI contracts, declarative parameter constraints,
//! Pythonic keyword tool-call parser/formatter (`<tool>(k=v)` | `reply()`),
//! and `PluginHost` trait shared across `svc0-os` crates.

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{
    builtin_core_bind, decode_valid_hex, is_valid_bdaddr, is_valid_ble_gatt_target,
    is_valid_ble_uuid, is_valid_managed_file_path, validate_binary_and_args, validate_ble_ad_ltv,
    validate_script_invocation, AgentDecision, BleAddrType, BleAdvPreset, BleGattPermission,
    BleIoCapability, BleScMode, BleSecurityLevel, ContractValidationError, ConversationTurn,
    CpuGovernor, FilterOp, ForEachAction, ForEachSpec, IterableBindSpec, IterableSourceSpec,
    KernelEvent, RebootMode, ServiceAction, SignalKind, SysAdminTool, ToolSafetyClass,
    MAX_BINARY_ARGS, MAX_BLE_ADV_HEX_CHARS,
};

/// Default Top-K plugin candidates retrieved per conversational turn.
pub const DEFAULT_TOP_K_PLUGINS: usize = 8;

/// Maximum state blob size (bytes) persisted by an external `Reversible` plugin snapshot.
pub const MAX_PLUGIN_STATE_BYTES: usize = 64 * 1024;

/// String validation and byte-DFA generation constraint for plugin parameters.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum StringConstraint {
    /// Identifier `[a-zA-Z0-9_+][a-zA-Z0-9._+-]*` up to `max_len`, optionally allowing `.`/`+`,
    /// optionally excluding `FORBIDDEN_SHELL_BINARIES`, and optionally requiring `[a-zA-Z]` at byte 0.
    Identifier {
        max_len: u8,
        #[serde(default)]
        allow_dot_plus: bool,
        #[serde(default)]
        exclude_shells: bool,
        #[serde(default)]
        require_alpha_start: bool,
    },
    /// Network interface name (`1..=15` chars, no `/` or `..`).
    InterfaceName,
    /// `/proc/sys` sysctl key (`[a-zA-Z0-9_][a-zA-Z0-9_.-]*`, no leading `/` or `..`).
    SysctlKey,
    /// Canonical filesystem mount path (`/` or `/seg1/seg2`, no `..` or `\0`).
    MountPath,
    /// Managed file path under `/etc/`, `/var/www/`, or `/data/` excluding `PROTECTED_FILE_PATHS`.
    ManagedFilePath,
    /// `.svc0` script identifier or managed script path.
    ScriptTarget,
    /// Printable ASCII (`0x20..=0x7E` without `"` or `\`) within `min_len..=max_len`.
    PrintableAscii { min_len: u8, max_len: u16 },
    /// Safe CLI/value token (`[a-zA-Z0-9_.,:/ -=+]`, `1..=max_len`, no `/bin/*` or `..`).
    SafeToken { max_len: u16 },
    /// `.svc0` script `key=value` argument binding (`[a-zA-Z_][a-zA-Z0-9_]*=<val>`).
    KeyValueArg,
    /// Canonical 6-octet BLE MAC address (`"AA:BB:CC:DD:EE:FF"`).
    BleAddress,
    /// 16-bit short (`"181a"`) or 128-bit (`"8-4-4-4-12"`) BLE UUID.
    BleUuid,
    /// BLE GATT target selector (UUID, `handle:0xNNNN` / `0xNNNN`, or IoT alias).
    BleGattTarget,
    /// Even-length ASCII hex byte payload within `min_bytes..=max_bytes`.
    HexBytes { min_bytes: u8, max_bytes: u16 },
    /// Bluetooth Core Spec Advertising Data LTV hex (`[len, ad_type, value...]`).
    BleAdLtvHex {
        #[serde(default)]
        allow_empty: bool,
    },
}

impl StringConstraint {
    pub fn compact_label(&self) -> String {
        match self {
            Self::Identifier { max_len, .. } => format!("ident[..{max_len}]"),
            Self::InterfaceName => "iface".to_string(),
            Self::SysctlKey => "sysctl_key".to_string(),
            Self::MountPath => "mount_path".to_string(),
            Self::ManagedFilePath => "managed_path".to_string(),
            Self::ScriptTarget => "script".to_string(),
            Self::PrintableAscii { min_len, max_len } => {
                if *min_len <= 1 {
                    format!("str[..{max_len}]")
                } else {
                    format!("str[{min_len}..{max_len}]")
                }
            }
            Self::SafeToken { max_len } => format!("token[..{max_len}]"),
            Self::KeyValueArg => "key=val".to_string(),
            Self::BleAddress => "bdaddr".to_string(),
            Self::BleUuid => "ble_uuid".to_string(),
            Self::BleGattTarget => "gatt_target".to_string(),
            Self::HexBytes {
                min_bytes,
                max_bytes,
            } => format!("hex[{min_bytes}..{max_bytes}B]"),
            Self::BleAdLtvHex { allow_empty } => {
                if *allow_empty {
                    "ad_ltv_hex?".to_string()
                } else {
                    "ad_ltv_hex".to_string()
                }
            }
        }
    }

    pub fn validate_str(&self, s: &str) -> Result<(), String> {
        match self {
            Self::Identifier {
                max_len,
                allow_dot_plus,
                exclude_shells,
                require_alpha_start,
            } => {
                if s.is_empty() || s.len() > (*max_len as usize) {
                    return Err(format!(
                        "identifier '{s}' must be 1..={max_len} characters"
                    ));
                }
                if *require_alpha_start && !s.as_bytes()[0].is_ascii_alphabetic() {
                    return Err(format!(
                        "identifier '{s}' must start with an ASCII letter"
                    ));
                }
                if *exclude_shells && (s.starts_with('.') || s.starts_with('-')) {
                    return Err(format!("identifier '{s}' cannot start with '.' or '-'"));
                }
                let chars_ok = s.bytes().all(|b| {
                    b.is_ascii_alphanumeric()
                        || b == b'_'
                        || b == b'-'
                        || (*allow_dot_plus && (b == b'.' || b == b'+'))
                });
                if !chars_ok {
                    return Err(format!("identifier '{s}' contains disallowed characters"));
                }
                if *exclude_shells && crate::is_forbidden_shell_binary(s) {
                    return Err(format!("forbidden shell identifier '{s}'"));
                }
                Ok(())
            }
            Self::InterfaceName => {
                if s.is_empty() || s.len() > 15 || s.contains('/') || s.contains("..") {
                    return Err(format!("invalid network interface '{s}'"));
                }
                if !s
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
                {
                    return Err(format!("invalid network interface '{s}'"));
                }
                Ok(())
            }
            Self::SysctlKey => {
                if s.is_empty() || s.contains("..") || s.starts_with('/') {
                    return Err(format!("disallowed sysctl key '{s}'"));
                }
                if !s
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
                {
                    return Err(format!("disallowed sysctl key '{s}'"));
                }
                Ok(())
            }
            Self::MountPath => {
                if !s.starts_with('/') || s.contains("..") || s.contains('\0') {
                    return Err(format!("invalid mount path '{s}'"));
                }
                Ok(())
            }
            Self::ManagedFilePath => {
                if !is_valid_managed_file_path(s) {
                    return Err(format!("disallowed managed file path '{s}'"));
                }
                Ok(())
            }
            Self::ScriptTarget => validate_script_invocation(s, &[]).map_err(|e| e.to_string()),
            Self::PrintableAscii { min_len, max_len } => {
                if s.len() < (*min_len as usize) || s.len() > (*max_len as usize) {
                    return Err(format!(
                        "value length {} outside {min_len}..={max_len}",
                        s.len()
                    ));
                }
                if s.bytes()
                    .any(|b| !(0x20..=0x7E).contains(&b) || b == b'"' || b == b'\\')
                {
                    return Err("value must contain printable ASCII without quotes or backslashes".to_string());
                }
                Ok(())
            }
            Self::SafeToken { max_len } => {
                if s.is_empty()
                    || s.len() > (*max_len as usize)
                    || s.contains('\0')
                    || s.contains("..")
                {
                    return Err(format!("invalid or unsafe token '{s}'"));
                }
                let stripped_bin = s
                    .strip_prefix("/bin/")
                    .or_else(|| s.strip_prefix("/usr/bin/"));
                if stripped_bin.is_some_and(crate::is_forbidden_shell_binary) {
                    return Err(format!("forbidden shell path '{s}'"));
                }
                Ok(())
            }
            Self::KeyValueArg => validate_script_invocation("ok", &[s.to_string()])
                .map_err(|e| e.to_string()),
            Self::BleAddress => {
                if is_valid_bdaddr(s) {
                    Ok(())
                } else {
                    Err(format!(
                        "invalid BLE MAC address '{s}' (expected XX:XX:XX:XX:XX:XX)"
                    ))
                }
            }
            Self::BleUuid => {
                if is_valid_ble_uuid(s) {
                    Ok(())
                } else {
                    Err(format!("invalid BLE UUID '{s}'"))
                }
            }
            Self::BleGattTarget => {
                if is_valid_ble_gatt_target(s) {
                    Ok(())
                } else {
                    Err(format!("invalid BLE GATT target '{s}'"))
                }
            }
            Self::HexBytes {
                min_bytes,
                max_bytes,
            } => {
                let bytes = decode_valid_hex(s, (*max_bytes as usize) * 2)?;
                if bytes.len() < (*min_bytes as usize) || bytes.len() > (*max_bytes as usize) {
                    return Err(format!(
                        "hex payload byte length {} outside {min_bytes}..={max_bytes}",
                        bytes.len()
                    ));
                }
                Ok(())
            }
            Self::BleAdLtvHex { allow_empty } => {
                let bytes = decode_valid_hex(s, MAX_BLE_ADV_HEX_CHARS)?;
                if bytes.is_empty() {
                    if *allow_empty {
                        return Ok(());
                    }
                    return Err("BLE AD LTV hex payload must not be empty".to_string());
                }
                validate_ble_ad_ltv(&bytes)
            }
        }
    }
}

/// Typed parameter domain for a [`PluginParamSpec`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ParamType {
    /// Bounded unsigned integer `[min..=max]`.
    Uint { min: u64, max: u64 },
    /// Bounded signed integer `[min..=max]`.
    Int { min: i64, max: i64 },
    /// Boolean (`true` | `false`).
    Bool,
    /// Closed string enumeration (`values` non-empty).
    Enum { values: Vec<String> },
    /// Constrained string.
    Str { constraint: StringConstraint },
    /// Bounded list of constrained strings (`0..=max_items`).
    StrList {
        max_items: u8,
        item: StringConstraint,
    },
}

impl ParamType {
    pub fn compact_label(&self) -> String {
        match self {
            Self::Uint { min: 0, max } if *max >= 999_999_999 => "u32".to_string(),
            Self::Uint { min: 2, max } if *max >= 999_999_999 => "u32[>=2]".to_string(),
            Self::Uint { min, max } => format!("u64[{min}..{max}]"),
            Self::Int { min, max } => format!("i64[{min}..{max}]"),
            Self::Bool => "bool".to_string(),
            Self::Enum { values } => values.join("|"),
            Self::Str { constraint } => constraint.compact_label(),
            Self::StrList { max_items, .. } => format!("list[str, ..{max_items}]"),
        }
    }

    pub fn validate_value(&self, val: &PluginValue) -> Result<(), String> {
        match (self, val) {
            (Self::Uint { min, max }, v) if v.as_u64().is_some() => {
                let n = v.as_u64().unwrap();
                if n < *min || n > *max {
                    Err(format!("integer {n} out of bounds ({min}..={max})"))
                } else {
                    Ok(())
                }
            }
            (Self::Int { min, max }, v) if v.as_i64().is_some() => {
                let n = v.as_i64().unwrap();
                if n < *min || n > *max {
                    Err(format!("signed integer {n} out of bounds ({min}..={max})"))
                } else {
                    Ok(())
                }
            }
            (Self::Bool, PluginValue::Bool(_)) => Ok(()),
            (Self::Enum { values }, PluginValue::Str(s)) => {
                if values.iter().any(|v| v == s) {
                    Ok(())
                } else {
                    Err(format!(
                        "invalid enum variant '{s}' (expected one of {values:?})"
                    ))
                }
            }
            (Self::Str { constraint }, PluginValue::Str(s)) => constraint.validate_str(s),
            (Self::StrList { max_items, item }, PluginValue::StrList(items)) => {
                if items.len() > (*max_items as usize) {
                    return Err(format!(
                        "list length {} exceeds max_items {max_items}",
                        items.len()
                    ));
                }
                for entry in items {
                    item.validate_str(entry)?;
                }
                Ok(())
            }
            _ => Err(format!(
                "type mismatch: expected {}, got {val:?}",
                self.compact_label()
            )),
        }
    }
}

/// Single parameter specification in a [`PluginSpec`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct PluginParamSpec {
    pub name: String,
    pub ty: ParamType,
    pub required: bool,
    #[serde(default)]
    pub description: String,
}

/// Runtime argument value carried by [`PluginCall`] and `SysAdminTool::InvokePlugin`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum PluginValue {
    Bool(bool),
    Uint(u64),
    Int(i64),
    Str(String),
    StrList(Vec<String>),
}

impl PluginValue {
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Uint(v) => Some(*v),
            Self::Int(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(v) => Some(*v),
            Self::Uint(v) => i64::try_from(*v).ok(),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_str_list(&self) -> Option<&[String]> {
        match self {
            Self::StrList(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn format_pythonic(&self) -> String {
        match self {
            Self::Uint(n) => n.to_string(),
            Self::Int(n) => n.to_string(),
            Self::Bool(b) => if *b { "true" } else { "false" }.to_string(),
            Self::Str(s) => format_quoted_pythonic_str(s),
            Self::StrList(items) => {
                let parts: Vec<String> =
                    items.iter().map(|i| format_quoted_pythonic_str(i)).collect();
                format!("[{}]", parts.join(", "))
            }
        }
    }
}

fn format_quoted_pythonic_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Filter selector for listing registered plugins (`!plugin list`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PluginFilter {
    All,
    Core,
    Package,
}

/// Provenance of a registered tool plugin.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "origin", rename_all = "snake_case")]
pub enum PluginSource {
    /// Compiled directly into `/init` (`PID 1`).
    Core { category: String },
    /// Installed from an RSA + SHA-256 verified Alpine `.apk` package.
    Package {
        package: String,
        manifest_path: String,
        sha256_verified: bool,
    },
}

impl PluginSource {
    pub fn short_label(&self) -> String {
        match self {
            Self::Core { category } => format!("core/{category}"),
            Self::Package { package, .. } => format!("apk/{package}"),
        }
    }
}

/// Zero-shell execution backend for a registered plugin.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum PluginExecSpec {
    /// Dispatched in-process inside `PID 1`.
    CoreInProcess,
    /// Verified installed ELF binary invoked with templated `argv` (`${param}` placeholders, never `/bin/sh`).
    Argv {
        binary: String,
        #[serde(default)]
        args_template: Vec<String>,
        #[serde(default)]
        snapshot_files: Vec<String>,
        #[serde(default)]
        probe_service: Option<String>,
    },
    /// Verified installed static/musl ELF speaking single-line `StdioPluginRequest`/`StdioPluginResponse` JSON
    /// over `stdin`/`stdout` with `<execute|snapshot|probe|restore>` subcommand in `argv[1]`.
    Stdio {
        binary: String,
        #[serde(default)]
        snapshot_files: Vec<String>,
        #[serde(default)]
        probe_service: Option<String>,
    },
    /// Parameterized `.svc0` script executed in-process by `script-engine`.
    Script { script_path: String },
}

fn default_plugin_timeout_ms() -> u64 {
    5_000
}

fn default_plugin_enabled() -> bool {
    true
}

/// Self-contained specification of a core or Alpine-packaged tool plugin.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct PluginSpec {
    pub name: String,
    pub summary: String,
    #[serde(default)]
    pub keywords: Vec<String>,
    pub safety: ToolSafetyClass,
    #[serde(default)]
    pub params: Vec<PluginParamSpec>,
    #[serde(default)]
    pub tier0_alias: Option<String>,
    #[serde(default = "default_plugin_timeout_ms")]
    pub timeout_ms: u64,
    #[serde(default = "default_plugin_enabled")]
    pub enabled: bool,
    pub source: PluginSource,
    pub exec: PluginExecSpec,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub iterable_source: Option<IterableSourceSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub iterable_bind: Option<IterableBindSpec>,
}

impl PluginSpec {
    pub fn to_summary(&self) -> PluginSummary {
        PluginSummary {
            name: self.name.clone(),
            source: self.source.short_label(),
            safety: self.safety,
            enabled: self.enabled,
            tier0_alias: self.tier0_alias.clone(),
            summary: self.summary.clone(),
        }
    }

    /// Compact 1-line code signature (~18-25 tokens) for `Gemma 3` / `Gemma 4` Top-K prompt injection.
    pub fn format_compact_signature(&self) -> String {
        let params_str: Vec<String> = self
            .params
            .iter()
            .map(|p| {
                let opt = if p.required { "" } else { "?" };
                format!("{}{opt}: {}", p.name, p.ty.compact_label())
            })
            .collect();
        let mut iter_tags = String::new();
        if let Some(ref src) = self.iterable_source {
            let fields: Vec<String> = src
                .fields
                .iter()
                .map(|(k, v)| format!("{k}:{}", v.as_str()))
                .collect();
            iter_tags.push_str(&format!(" [source:{}({})]", src.source_id, fields.join(",")));
        }
        if let Some(ref bind) = self.iterable_bind {
            iter_tags.push_str(&format!(" [iter:{}->{}]", bind.source, bind.param));
        }
        format!(
            "{}({}){} # {}",
            self.name,
            params_str.join(", "),
            iter_tags,
            self.summary
        )
    }

    /// Ultra-compact signature (~4-8 tokens) for fine-tuned `svc0` `compact_v1` models.
    ///
    /// Compiled-in core plugins omit `# summary` and verbose non-enum type labels because the
    /// custom edge weights already encode core semantics; external `.apk` plugins retain full
    /// [`Self::format_compact_signature`] so unseen third-party tools generalize zero-shot.
    pub fn format_ultra_compact_signature(&self) -> String {
        if matches!(self.source, PluginSource::Package { .. }) {
            return self.format_compact_signature();
        }
        let params_str: Vec<String> = self
            .params
            .iter()
            .map(|p| {
                let opt = if p.required { "" } else { "?" };
                match &p.ty {
                    ParamType::Enum { values } => format!("{}{opt}:{}", p.name, values.join("|")),
                    _ => format!("{}{opt}", p.name),
                }
            })
            .collect();
        format!("{}({})", self.name, params_str.join(", "))
    }

    /// Native `FunctionGemma-270M` `<start_function_declaration>` control-token representation.
    pub fn format_function_gemma_decl(&self) -> String {
        let mut props = Vec::new();
        let mut reqs = Vec::new();
        for p in &self.params {
            let prop_body = match &p.ty {
                ParamType::Uint { .. } | ParamType::Int { .. } => {
                    "type:<escape>INTEGER<escape>".to_string()
                }
                ParamType::Bool => "type:<escape>BOOLEAN<escape>".to_string(),
                ParamType::Enum { values } => {
                    let ev: Vec<String> = values
                        .iter()
                        .map(|v| format!("<escape>{v}<escape>"))
                        .collect();
                    format!("enum:[{}],type:<escape>STRING<escape>", ev.join(","))
                }
                ParamType::Str { .. } => "type:<escape>STRING<escape>".to_string(),
                ParamType::StrList { .. } => {
                    "items:{type:<escape>STRING<escape>},type:<escape>ARRAY<escape>".to_string()
                }
            };
            props.push(format!("{}:{{{prop_body}}}", p.name));
            if p.required {
                reqs.push(format!("<escape>{}<escape>", p.name));
            }
        }
        let mut params_block = String::new();
        if !props.is_empty() {
            params_block.push_str(&format!("properties:{{{}}},", props.join(",")));
        }
        if !reqs.is_empty() {
            params_block.push_str(&format!("required:[{}],", reqs.join(",")));
        }
        params_block.push_str("type:<escape>OBJECT<escape>");
        format!(
            "<start_function_declaration>declaration:{}{{description:<escape>{}<escape>,parameters:{{{params_block}}}}}<end_function_declaration>",
            self.name, self.summary
        )
    }

    /// Validate a [`PluginCall`] against this plugin's required/optional parameters and constraints.
    pub fn validate_call(&self, call: &PluginCall) -> Result<(), String> {
        if call.name != self.name {
            return Err(format!(
                "plugin name mismatch: expected '{}', got '{}'",
                self.name, call.name
            ));
        }
        for p in &self.params {
            match call.args.get(&p.name) {
                Some(val) => p
                    .ty
                    .validate_value(val)
                    .map_err(|e| format!("parameter '{}.{}': {e}", self.name, p.name))?,
                None if p.required => {
                    return Err(format!(
                        "missing required parameter '{}' for plugin '{}'",
                        p.name, self.name
                    ));
                }
                None => {}
            }
        }
        for k in call.args.keys() {
            if !self.params.iter().any(|p| &p.name == k) {
                return Err(format!(
                    "unknown parameter '{}' for plugin '{}'",
                    k, self.name
                ));
            }
        }
        if matches!(self.exec, PluginExecSpec::CoreInProcess) {
            let _ = SysAdminTool::from_plugin_call(call, None)?;
        }
        Ok(())
    }

    /// Validate unbound arguments inside `for_each(..., do=<plugin>(...))` where `bound_param`
    /// is supplied dynamically per matched item.
    pub fn validate_unbound_call(
        &self,
        unbound_args: &BTreeMap<String, PluginValue>,
        bound_param: &str,
    ) -> Result<(), String> {
        if unbound_args.contains_key(bound_param) {
            return Err(format!(
                "bound parameter '{bound_param}' must be omitted inside for_each do={}(...)",
                self.name
            ));
        }
        for p in &self.params {
            if p.name == bound_param {
                continue;
            }
            match unbound_args.get(&p.name) {
                Some(val) => p
                    .ty
                    .validate_value(val)
                    .map_err(|e| format!("invalid argument '{}' for '{}': {e}", p.name, self.name))?,
                None if p.required => {
                    return Err(format!(
                        "missing required parameter '{}' for '{}'",
                        p.name, self.name
                    ));
                }
                None => {}
            }
        }
        for key in unbound_args.keys() {
            if !self.params.iter().any(|p| p.name == *key) {
                return Err(format!(
                    "unknown parameter '{key}' for '{}'",
                    self.name
                ));
            }
        }
        Ok(())
    }
}

/// Compact row entry rendered by `ToolOutput::PluginList` (`!plugin list`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PluginSummary {
    pub name: String,
    pub source: String,
    pub safety: ToolSafetyClass,
    pub enabled: bool,
    pub tier0_alias: Option<String>,
    pub summary: String,
}

/// Lifecycle subcommand passed to `PluginExecSpec::Stdio` plugin binaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PluginLifecycleOp {
    Execute,
    Snapshot,
    Probe,
    Restore,
}

impl PluginLifecycleOp {
    pub fn as_arg(self) -> &'static str {
        match self {
            Self::Execute => "execute",
            Self::Snapshot => "snapshot",
            Self::Probe => "probe",
            Self::Restore => "restore",
        }
    }
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StdioPluginRequest {
    pub op: PluginLifecycleOp,
    pub plugin: String,
    #[serde(default)]
    pub args: BTreeMap<String, PluginValue>,
    #[serde(default)]
    pub state_hex: Option<String>,
}

/// Single-line `stdout` IPC response returned by a verified `Stdio` plugin ELF.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StdioPluginResponse {
    pub ok: bool,
    #[serde(default)]
    pub summary: String,
    #[serde(default)]
    pub body: String,
    #[serde(default)]
    pub state_hex: Option<String>,
    #[serde(default)]
    pub error: Option<String>,
}

/// Parsed tool invocation (`<name>(<k>=<v>, ...)`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct PluginCall {
    pub name: String,
    #[serde(default)]
    pub args: BTreeMap<String, PluginValue>,
}

impl PluginCall {
    /// Format in canonical Pythonic call syntax (`name(k1=v1, k2="v2")`).
    pub fn format_pythonic(&self) -> String {
        if self.args.is_empty() {
            return format!("{}()", self.name);
        }
        let ordered = canonical_arg_keys_for(&self.name, &self.args);
        let parts: Vec<String> = ordered
            .into_iter()
            .filter_map(|k| {
                self.args
                    .get(k)
                    .map(|v| format!("{k}={}", v.format_pythonic()))
            })
            .collect();
        format!("{}({})", self.name, parts.join(", "))
    }
}

fn canonical_arg_keys_for<'a>(
    tool_name: &str,
    args: &'a BTreeMap<String, PluginValue>,
) -> Vec<&'a str> {
    let preferred: &[&str] = match tool_name {
        "list_processes" => &["limit"],
        "get_disk_usage" => &["path"],
        "read_kernel_logs" => &["lines", "since_sec"],
        "set_link_state" => &["iface", "up", "mtu"],
        "set_cpu_governor" => &["governor"],
        "write_sysctl" => &["key", "value"],
        "kill_process" => &["pid", "signal"],
        "system_reboot" => &["mode"],
        "search_packages" => &["query"],
        "install_package" | "remove_package" => &["name"],
        "read_service_logs" => &["service", "lines", "since_sec"],
        "upsert_service" => &["service", "binary", "args", "port"],
        "control_service" => &["service", "action"],
        "run_package_binary" => &["binary", "args"],
        "read_config_file" => &["file_path"],
        "write_managed_file" => &["file_path", "content"],
        "connect_wifi" => &["ssid", "psk"],
        "gpio_read" => &["chip", "pin"],
        "gpio_write" => &["chip", "pin", "high"],
        "i2c_scan" => &["bus"],
        "i2c_read_reg" => &["bus", "addr", "reg", "len"],
        "i2c_write_reg" => &["bus", "addr", "reg", "value"],
        "run_script" => &["script", "args"],
        "ble_configure_adapter" => &[
            "powered",
            "name",
            "connectable",
            "bondable",
            "sc_mode",
            "io_cap",
            "privacy",
            "passkey",
        ],
        "ble_scan" => &["duration_ms", "filter", "decode_iot"],
        "ble_configure_advertising" => &[
            "enabled",
            "instance",
            "preset",
            "raw_adv_hex",
            "raw_scan_rsp_hex",
            "beacon_target",
            "interval_ms",
            "tx_power_dbm",
            "connectable",
            "raw_unchecked",
        ],
        "ble_pair_device" => &["bdaddr", "addr_type", "security", "passkey"],
        "ble_unpair_device" => &["bdaddr"],
        "ble_gatt_inspect" => &["bdaddr", "addr_type", "security"],
        "ble_gatt_read" => &["bdaddr", "target", "addr_type", "security"],
        "ble_gatt_write" => &[
            "bdaddr",
            "target",
            "value_hex",
            "with_response",
            "addr_type",
            "security",
        ],
        "ble_configure_gatt_server" => &[
            "enabled",
            "profile",
            "service_uuid",
            "char_uuid",
            "value_hex",
            "permissions",
            "security",
        ],
        _ => &[],
    };
    let mut out = Vec::with_capacity(args.len());
    for &p in preferred {
        if let Some((k, _)) = args.get_key_value(p) {
            out.push(k.as_str());
        }
    }
    for k in args.keys() {
        if !preferred.contains(&k.as_str()) {
            out.push(k.as_str());
        }
    }
    out
}

/// Shared registry & Top-K retrieval interface exposed to `console-io`, `script-engine`, and `pid1-init`.
pub trait PluginHost: Send + Sync {
    /// List registered plugins matching `filter`.
    fn list_plugins(&self, filter: PluginFilter) -> Vec<PluginSpec>;

    /// Look up a registered plugin by exact name.
    fn get_plugin(&self, name: &str) -> Option<PluginSpec>;

    /// Resolve a dynamic Tier-0 `!alias` (e.g. `"!ntp"`) to an enabled external/core plugin.
    fn resolve_tier0_alias(&self, bang_cmd: &str) -> Option<PluginSpec>;

    /// Enable or disable a registered plugin and persist the override.
    fn set_plugin_enabled(&self, name: &str, enabled: bool) -> Result<PluginSpec, String>;

    /// Re-scan external `.plugin` manifests against `pkgdb.json` SHA-256 records.
    fn reload_external_plugins(&self) -> Result<usize, String>;

    /// Retrieve Top-K (`k`, typically `8`) enabled plugins scored against `query`, `history`, and `recent_events`.
    fn retrieve_top_k(
        &self,
        query: &str,
        history: &[ConversationTurn],
        recent_events: &[KernelEvent],
        k: usize,
    ) -> Vec<PluginSpec>;

    /// Validate `call` against its enabled `PluginSpec` and resolve it to a [`SysAdminTool`].
    fn resolve_call(&self, call: &PluginCall) -> Result<SysAdminTool, String>;
}

// ---------------------------------------------------------------------------
// Bidirectional Conversion: `SysAdminTool` <-> `PluginCall` & Pythonic Parser
// ---------------------------------------------------------------------------

impl SysAdminTool {
    /// Convert any `SysAdminTool` (core or `InvokePlugin`) into a uniform [`PluginCall`].
    pub fn to_plugin_call(&self) -> PluginCall {
        let mut args = BTreeMap::new();
        match self {
            Self::ListProcesses { limit } => {
                if let Some(n) = limit {
                    args.insert("limit".into(), PluginValue::Uint(*n as u64));
                }
                PluginCall {
                    name: "list_processes".into(),
                    args,
                }
            }
            Self::GetMemoryStats => PluginCall {
                name: "get_memory_stats".into(),
                args,
            },
            Self::GetDiskUsage { path } => {
                if let Some(p) = path {
                    args.insert("path".into(), PluginValue::Str(p.clone()));
                }
                PluginCall {
                    name: "get_disk_usage".into(),
                    args,
                }
            }
            Self::ListNetInterfaces => PluginCall {
                name: "list_net_interfaces".into(),
                args,
            },
            Self::GetPsiPressure => PluginCall {
                name: "get_psi_pressure".into(),
                args,
            },
            Self::ReadKernelLogs { lines, since_sec } => {
                if let Some(n) = lines {
                    args.insert("lines".into(), PluginValue::Uint(*n as u64));
                }
                if let Some(s) = since_sec {
                    args.insert("since_sec".into(), PluginValue::Uint(u64::from(*s)));
                }
                PluginCall {
                    name: "read_kernel_logs".into(),
                    args,
                }
            }
            Self::GetHardwareTelemetry => PluginCall {
                name: "get_hardware_telemetry".into(),
                args,
            },
            Self::SetLinkState { iface, up, mtu } => {
                args.insert("iface".into(), PluginValue::Str(iface.clone()));
                args.insert("up".into(), PluginValue::Bool(*up));
                if let Some(m) = mtu {
                    args.insert("mtu".into(), PluginValue::Uint(*m as u64));
                }
                PluginCall {
                    name: "set_link_state".into(),
                    args,
                }
            }
            Self::SetCpuGovernor { governor } => {
                args.insert(
                    "governor".into(),
                    PluginValue::Str(governor.as_sysfs_str().into()),
                );
                PluginCall {
                    name: "set_cpu_governor".into(),
                    args,
                }
            }
            Self::WriteSysctl { key, value } => {
                args.insert("key".into(), PluginValue::Str(key.clone()));
                args.insert("value".into(), PluginValue::Str(value.clone()));
                PluginCall {
                    name: "write_sysctl".into(),
                    args,
                }
            }
            Self::KillProcess { pid, signal } => {
                args.insert("pid".into(), PluginValue::Uint(*pid as u64));
                let sig = match signal {
                    SignalKind::SIGTERM => "SIGTERM",
                    SignalKind::SIGKILL => "SIGKILL",
                };
                args.insert("signal".into(), PluginValue::Str(sig.into()));
                PluginCall {
                    name: "kill_process".into(),
                    args,
                }
            }
            Self::SystemReboot { mode } => {
                let m = match mode {
                    RebootMode::PowerOff => "power_off",
                    RebootMode::Restart => "restart",
                };
                args.insert("mode".into(), PluginValue::Str(m.into()));
                PluginCall {
                    name: "system_reboot".into(),
                    args,
                }
            }
            Self::SearchPackages { query } => {
                args.insert("query".into(), PluginValue::Str(query.clone()));
                PluginCall {
                    name: "search_packages".into(),
                    args,
                }
            }
            Self::ListInstalledPackages => PluginCall {
                name: "list_installed_packages".into(),
                args,
            },
            Self::InstallPackage { name } => {
                args.insert("name".into(), PluginValue::Str(name.clone()));
                PluginCall {
                    name: "install_package".into(),
                    args,
                }
            }
            Self::RemovePackage { name } => {
                args.insert("name".into(), PluginValue::Str(name.clone()));
                PluginCall {
                    name: "remove_package".into(),
                    args,
                }
            }
            Self::ListServices => PluginCall {
                name: "list_services".into(),
                args,
            },
            Self::ReadServiceLogs {
                service,
                lines,
                since_sec,
            } => {
                args.insert("service".into(), PluginValue::Str(service.clone()));
                if let Some(n) = lines {
                    args.insert("lines".into(), PluginValue::Uint(*n as u64));
                }
                if let Some(s) = since_sec {
                    args.insert("since_sec".into(), PluginValue::Uint(u64::from(*s)));
                }
                PluginCall {
                    name: "read_service_logs".into(),
                    args,
                }
            }
            Self::UpsertService {
                service,
                binary,
                args: bargs,
                port,
            } => {
                args.insert("service".into(), PluginValue::Str(service.clone()));
                args.insert("binary".into(), PluginValue::Str(binary.clone()));
                if !bargs.is_empty() {
                    args.insert("args".into(), PluginValue::StrList(bargs.clone()));
                }
                if let Some(p) = port {
                    args.insert("port".into(), PluginValue::Uint(*p as u64));
                }
                PluginCall {
                    name: "upsert_service".into(),
                    args,
                }
            }
            Self::ControlService { service, action } => {
                args.insert("service".into(), PluginValue::Str(service.clone()));
                let act = match action {
                    ServiceAction::Start => "start",
                    ServiceAction::Stop => "stop",
                    ServiceAction::Restart => "restart",
                };
                args.insert("action".into(), PluginValue::Str(act.into()));
                PluginCall {
                    name: "control_service".into(),
                    args,
                }
            }
            Self::RunPackageBinary {
                binary,
                args: bargs,
            } => {
                args.insert("binary".into(), PluginValue::Str(binary.clone()));
                if !bargs.is_empty() {
                    args.insert("args".into(), PluginValue::StrList(bargs.clone()));
                }
                PluginCall {
                    name: "run_package_binary".into(),
                    args,
                }
            }
            Self::ReadConfigFile { file_path } => {
                args.insert("file_path".into(), PluginValue::Str(file_path.clone()));
                PluginCall {
                    name: "read_config_file".into(),
                    args,
                }
            }
            Self::WriteManagedFile { file_path, content } => {
                args.insert("file_path".into(), PluginValue::Str(file_path.clone()));
                args.insert("content".into(), PluginValue::Str(content.clone()));
                PluginCall {
                    name: "write_managed_file".into(),
                    args,
                }
            }
            Self::GetWifiStatus => PluginCall {
                name: "get_wifi_status".into(),
                args,
            },
            Self::ScanWifiNetworks => PluginCall {
                name: "scan_wifi_networks".into(),
                args,
            },
            Self::ConnectWifi { ssid, psk } => {
                args.insert("ssid".into(), PluginValue::Str(ssid.clone()));
                if let Some(p) = psk {
                    args.insert("psk".into(), PluginValue::Str(p.clone()));
                }
                PluginCall {
                    name: "connect_wifi".into(),
                    args,
                }
            }
            Self::GpioInfo => PluginCall {
                name: "gpio_info".into(),
                args,
            },
            Self::GpioRead { chip, pin } => {
                if let Some(c) = chip {
                    args.insert("chip".into(), PluginValue::Uint(*c as u64));
                }
                args.insert("pin".into(), PluginValue::Uint(*pin as u64));
                PluginCall {
                    name: "gpio_read".into(),
                    args,
                }
            }
            Self::GpioWrite { chip, pin, high } => {
                if let Some(c) = chip {
                    args.insert("chip".into(), PluginValue::Uint(*c as u64));
                }
                args.insert("pin".into(), PluginValue::Uint(*pin as u64));
                args.insert("high".into(), PluginValue::Bool(*high));
                PluginCall {
                    name: "gpio_write".into(),
                    args,
                }
            }
            Self::I2cScan { bus } => {
                args.insert("bus".into(), PluginValue::Uint(*bus as u64));
                PluginCall {
                    name: "i2c_scan".into(),
                    args,
                }
            }
            Self::I2cReadReg {
                bus,
                addr,
                reg,
                len,
            } => {
                args.insert("bus".into(), PluginValue::Uint(*bus as u64));
                args.insert("addr".into(), PluginValue::Uint(*addr as u64));
                args.insert("reg".into(), PluginValue::Uint(*reg as u64));
                if let Some(l) = len {
                    args.insert("len".into(), PluginValue::Uint(*l as u64));
                }
                PluginCall {
                    name: "i2c_read_reg".into(),
                    args,
                }
            }
            Self::I2cWriteReg {
                bus,
                addr,
                reg,
                value,
            } => {
                args.insert("bus".into(), PluginValue::Uint(*bus as u64));
                args.insert("addr".into(), PluginValue::Uint(*addr as u64));
                args.insert("reg".into(), PluginValue::Uint(*reg as u64));
                args.insert("value".into(), PluginValue::Uint(*value as u64));
                PluginCall {
                    name: "i2c_write_reg".into(),
                    args,
                }
            }
            Self::ListScripts => PluginCall {
                name: "list_scripts".into(),
                args,
            },
            Self::RunScript {
                script,
                args: sargs,
            } => {
                args.insert("script".into(), PluginValue::Str(script.clone()));
                if !sargs.is_empty() {
                    args.insert("args".into(), PluginValue::StrList(sargs.clone()));
                }
                PluginCall {
                    name: "run_script".into(),
                    args,
                }
            }
            Self::BleStatus => PluginCall {
                name: "ble_status".into(),
                args,
            },
            Self::BleConfigureAdapter {
                powered,
                name,
                connectable,
                bondable,
                sc_mode,
                io_cap,
                privacy,
                passkey,
            } => {
                if let Some(v) = powered {
                    args.insert("powered".into(), PluginValue::Bool(*v));
                }
                if let Some(v) = name {
                    args.insert("name".into(), PluginValue::Str(v.clone()));
                }
                if let Some(v) = connectable {
                    args.insert("connectable".into(), PluginValue::Bool(*v));
                }
                if let Some(v) = bondable {
                    args.insert("bondable".into(), PluginValue::Bool(*v));
                }
                if let Some(v) = sc_mode {
                    args.insert("sc_mode".into(), PluginValue::Str(ble_sc_mode_str(*v).into()));
                }
                if let Some(v) = io_cap {
                    args.insert("io_cap".into(), PluginValue::Str(ble_io_cap_str(*v).into()));
                }
                if let Some(v) = privacy {
                    args.insert("privacy".into(), PluginValue::Bool(*v));
                }
                if let Some(v) = passkey {
                    args.insert("passkey".into(), PluginValue::Uint(*v as u64));
                }
                PluginCall {
                    name: "ble_configure_adapter".into(),
                    args,
                }
            }
            Self::BleScan {
                duration_ms,
                filter,
                decode_iot,
            } => {
                if let Some(v) = duration_ms {
                    args.insert("duration_ms".into(), PluginValue::Uint(*v as u64));
                }
                if let Some(v) = filter {
                    args.insert("filter".into(), PluginValue::Str(v.clone()));
                }
                if let Some(v) = decode_iot {
                    args.insert("decode_iot".into(), PluginValue::Bool(*v));
                }
                PluginCall {
                    name: "ble_scan".into(),
                    args,
                }
            }
            Self::BleConfigureAdvertising {
                enabled,
                instance,
                preset,
                raw_adv_hex,
                raw_scan_rsp_hex,
                beacon_target,
                interval_ms,
                tx_power_dbm,
                connectable,
                raw_unchecked,
            } => {
                args.insert("enabled".into(), PluginValue::Bool(*enabled));
                if let Some(v) = instance {
                    args.insert("instance".into(), PluginValue::Uint(*v as u64));
                }
                if let Some(v) = preset {
                    args.insert("preset".into(), PluginValue::Str(ble_adv_preset_str(*v).into()));
                }
                if let Some(v) = raw_adv_hex {
                    args.insert("raw_adv_hex".into(), PluginValue::Str(v.clone()));
                }
                if let Some(v) = raw_scan_rsp_hex {
                    args.insert("raw_scan_rsp_hex".into(), PluginValue::Str(v.clone()));
                }
                if let Some(v) = beacon_target {
                    args.insert("beacon_target".into(), PluginValue::Str(v.clone()));
                }
                if let Some(v) = interval_ms {
                    args.insert("interval_ms".into(), PluginValue::Uint(*v as u64));
                }
                if let Some(v) = tx_power_dbm {
                    let pv = if *v >= 0 {
                        PluginValue::Uint(*v as u64)
                    } else {
                        PluginValue::Int(*v as i64)
                    };
                    args.insert("tx_power_dbm".into(), pv);
                }
                if let Some(v) = connectable {
                    args.insert("connectable".into(), PluginValue::Bool(*v));
                }
                if let Some(v) = raw_unchecked {
                    args.insert("raw_unchecked".into(), PluginValue::Bool(*v));
                }
                PluginCall {
                    name: "ble_configure_advertising".into(),
                    args,
                }
            }
            Self::BlePairDevice {
                bdaddr,
                addr_type,
                security,
                passkey,
            } => {
                args.insert("bdaddr".into(), PluginValue::Str(bdaddr.clone()));
                if let Some(v) = addr_type {
                    args.insert("addr_type".into(), PluginValue::Str(ble_addr_type_str(*v).into()));
                }
                if let Some(v) = security {
                    args.insert("security".into(), PluginValue::Str(ble_security_str(*v).into()));
                }
                if let Some(v) = passkey {
                    args.insert("passkey".into(), PluginValue::Uint(*v as u64));
                }
                PluginCall {
                    name: "ble_pair_device".into(),
                    args,
                }
            }
            Self::BleUnpairDevice { bdaddr } => {
                args.insert("bdaddr".into(), PluginValue::Str(bdaddr.clone()));
                PluginCall {
                    name: "ble_unpair_device".into(),
                    args,
                }
            }
            Self::BleGattInspect {
                bdaddr,
                addr_type,
                security,
            } => {
                args.insert("bdaddr".into(), PluginValue::Str(bdaddr.clone()));
                if let Some(v) = addr_type {
                    args.insert("addr_type".into(), PluginValue::Str(ble_addr_type_str(*v).into()));
                }
                if let Some(v) = security {
                    args.insert("security".into(), PluginValue::Str(ble_security_str(*v).into()));
                }
                PluginCall {
                    name: "ble_gatt_inspect".into(),
                    args,
                }
            }
            Self::BleGattRead {
                bdaddr,
                target,
                addr_type,
                security,
            } => {
                args.insert("bdaddr".into(), PluginValue::Str(bdaddr.clone()));
                args.insert("target".into(), PluginValue::Str(target.clone()));
                if let Some(v) = addr_type {
                    args.insert("addr_type".into(), PluginValue::Str(ble_addr_type_str(*v).into()));
                }
                if let Some(v) = security {
                    args.insert("security".into(), PluginValue::Str(ble_security_str(*v).into()));
                }
                PluginCall {
                    name: "ble_gatt_read".into(),
                    args,
                }
            }
            Self::BleGattWrite {
                bdaddr,
                target,
                value_hex,
                with_response,
                addr_type,
                security,
            } => {
                args.insert("bdaddr".into(), PluginValue::Str(bdaddr.clone()));
                args.insert("target".into(), PluginValue::Str(target.clone()));
                args.insert("value_hex".into(), PluginValue::Str(value_hex.clone()));
                if let Some(v) = with_response {
                    args.insert("with_response".into(), PluginValue::Bool(*v));
                }
                if let Some(v) = addr_type {
                    args.insert("addr_type".into(), PluginValue::Str(ble_addr_type_str(*v).into()));
                }
                if let Some(v) = security {
                    args.insert("security".into(), PluginValue::Str(ble_security_str(*v).into()));
                }
                PluginCall {
                    name: "ble_gatt_write".into(),
                    args,
                }
            }
            Self::BleConfigureGattServer {
                enabled,
                profile,
                service_uuid,
                char_uuid,
                value_hex,
                permissions,
                security,
            } => {
                args.insert("enabled".into(), PluginValue::Bool(*enabled));
                if let Some(v) = profile {
                    args.insert("profile".into(), PluginValue::Str(v.clone()));
                }
                if let Some(v) = service_uuid {
                    args.insert("service_uuid".into(), PluginValue::Str(v.clone()));
                }
                if let Some(v) = char_uuid {
                    args.insert("char_uuid".into(), PluginValue::Str(v.clone()));
                }
                if let Some(v) = value_hex {
                    args.insert("value_hex".into(), PluginValue::Str(v.clone()));
                }
                if let Some(v) = permissions {
                    args.insert(
                        "permissions".into(),
                        PluginValue::Str(ble_gatt_perm_str(*v).into()),
                    );
                }
                if let Some(v) = security {
                    args.insert("security".into(), PluginValue::Str(ble_security_str(*v).into()));
                }
                PluginCall {
                    name: "ble_configure_gatt_server".into(),
                    args,
                }
            }
            Self::InvokePlugin { plugin, args, .. } => PluginCall {
                name: plugin.clone(),
                args: args.clone(),
            },
            Self::ForEach(spec) => PluginCall {
                name: "for_each".into(),
                args: BTreeMap::from([
                    ("source".into(), PluginValue::Str(spec.source.clone())),
                    ("field".into(), PluginValue::Str(spec.field.clone())),
                    ("op".into(), PluginValue::Str(spec.op.as_str().into())),
                    ("val".into(), PluginValue::Str(spec.val.clone())),
                    ("do".into(), PluginValue::Str(spec.format_do_pythonic())),
                ]),
            },
        }
    }

    /// Format this tool call in compact Pythonic syntax (`kill_process(pid=4242, signal="SIGTERM")`).
    pub fn format_pythonic(&self) -> String {
        if let Self::ForEach(spec) = self {
            return spec.format_pythonic();
        }
        self.to_plugin_call().format_pythonic()
    }

    /// Convert a [`PluginCall`] into a validated [`SysAdminTool`], mapping the 44 core tool names
    /// to their native variants and any external plugin name (when `external_safety` is `Some`) to
    /// `SysAdminTool::InvokePlugin`.
    pub fn from_plugin_call(
        call: &PluginCall,
        external_safety: Option<ToolSafetyClass>,
    ) -> Result<Self, String> {
        let req_str = |key: &str| -> Result<String, String> {
            call.args
                .get(key)
                .and_then(PluginValue::as_str)
                .map(str::to_string)
                .ok_or_else(|| format!("missing or non-string parameter '{key}' for '{}'", call.name))
        };
        let opt_str = |key: &str| -> Result<Option<String>, String> {
            match call.args.get(key) {
                None => Ok(None),
                Some(v) => v
                    .as_str()
                    .map(|s| Some(s.to_string()))
                    .ok_or_else(|| format!("parameter '{key}' for '{}' must be a string", call.name)),
            }
        };
        let req_u64 = |key: &str| -> Result<u64, String> {
            call.args
                .get(key)
                .and_then(PluginValue::as_u64)
                .ok_or_else(|| format!("missing or non-integer parameter '{key}' for '{}'", call.name))
        };
        let opt_u64 = |key: &str| -> Result<Option<u64>, String> {
            match call.args.get(key) {
                None => Ok(None),
                Some(v) => v
                    .as_u64()
                    .map(Some)
                    .ok_or_else(|| format!("parameter '{key}' for '{}' must be an unsigned integer", call.name)),
            }
        };
        let opt_i64 = |key: &str| -> Result<Option<i64>, String> {
            match call.args.get(key) {
                None => Ok(None),
                Some(v) => v
                    .as_i64()
                    .map(Some)
                    .ok_or_else(|| format!("parameter '{key}' for '{}' must be an integer", call.name)),
            }
        };
        let req_bool = |key: &str| -> Result<bool, String> {
            call.args
                .get(key)
                .and_then(PluginValue::as_bool)
                .ok_or_else(|| format!("missing or non-boolean parameter '{key}' for '{}'", call.name))
        };
        let opt_bool = |key: &str| -> Result<Option<bool>, String> {
            match call.args.get(key) {
                None => Ok(None),
                Some(v) => v
                    .as_bool()
                    .map(Some)
                    .ok_or_else(|| format!("parameter '{key}' for '{}' must be a boolean", call.name)),
            }
        };
        let opt_list = |key: &str| -> Result<Vec<String>, String> {
            match call.args.get(key) {
                None => Ok(Vec::new()),
                Some(v) => v
                    .as_str_list()
                    .map(|s| s.to_vec())
                    .ok_or_else(|| format!("parameter '{key}' for '{}' must be a string list", call.name)),
            }
        };
        let check_only_keys = |allowed: &[&str]| -> Result<(), String> {
            for k in call.args.keys() {
                if !allowed.contains(&k.as_str()) {
                    return Err(format!("unknown parameter '{k}' for '{}'", call.name));
                }
            }
            Ok(())
        };

        let tool = match call.name.as_str() {
            "list_processes" => {
                check_only_keys(&["limit"])?;
                Self::ListProcesses {
                    limit: opt_u64("limit")?.map(|n| n as usize),
                }
            }
            "get_memory_stats" => {
                check_only_keys(&[])?;
                Self::GetMemoryStats
            }
            "get_disk_usage" => {
                check_only_keys(&["path"])?;
                Self::GetDiskUsage {
                    path: opt_str("path")?,
                }
            }
            "list_net_interfaces" => {
                check_only_keys(&[])?;
                Self::ListNetInterfaces
            }
            "get_psi_pressure" => {
                check_only_keys(&[])?;
                Self::GetPsiPressure
            }
            "read_kernel_logs" => {
                check_only_keys(&["lines", "since_sec"])?;
                let since_sec = match opt_u64("since_sec")? {
                    Some(s) => {
                        Some(u32::try_from(s).map_err(|_| format!("since_sec {s} overflows u32"))?)
                    }
                    None => None,
                };
                Self::ReadKernelLogs {
                    lines: opt_u64("lines")?.map(|n| n as usize),
                    since_sec,
                }
            }
            "get_hardware_telemetry" => {
                check_only_keys(&[])?;
                Self::GetHardwareTelemetry
            }
            "set_link_state" => {
                check_only_keys(&["iface", "up", "mtu"])?;
                let mtu_u64 = opt_u64("mtu")?;
                let mtu = match mtu_u64 {
                    Some(m) => Some(u32::try_from(m).map_err(|_| format!("mtu {m} overflows u32"))?),
                    None => None,
                };
                Self::SetLinkState {
                    iface: req_str("iface")?,
                    up: req_bool("up")?,
                    mtu,
                }
            }
            "set_cpu_governor" => {
                check_only_keys(&["governor"])?;
                let g = req_str("governor")?;
                let governor = match g.as_str() {
                    "performance" => CpuGovernor::Performance,
                    "schedutil" => CpuGovernor::Schedutil,
                    "powersave" => CpuGovernor::Powersave,
                    _ => return Err(format!("invalid governor '{g}'")),
                };
                Self::SetCpuGovernor { governor }
            }
            "write_sysctl" => {
                check_only_keys(&["key", "value"])?;
                Self::WriteSysctl {
                    key: req_str("key")?,
                    value: req_str("value")?,
                }
            }
            "kill_process" => {
                check_only_keys(&["pid", "signal"])?;
                let pid_u64 = req_u64("pid")?;
                let pid = u32::try_from(pid_u64).map_err(|_| format!("pid {pid_u64} overflows u32"))?;
                let sig = req_str("signal")?;
                let signal = match sig.as_str() {
                    "SIGTERM" => SignalKind::SIGTERM,
                    "SIGKILL" => SignalKind::SIGKILL,
                    _ => return Err(format!("invalid signal '{sig}'")),
                };
                Self::KillProcess { pid, signal }
            }
            "system_reboot" => {
                check_only_keys(&["mode"])?;
                let m = req_str("mode")?;
                let mode = match m.as_str() {
                    "power_off" => RebootMode::PowerOff,
                    "restart" => RebootMode::Restart,
                    _ => return Err(format!("invalid reboot mode '{m}'")),
                };
                Self::SystemReboot { mode }
            }
            "search_packages" => {
                check_only_keys(&["query"])?;
                Self::SearchPackages {
                    query: req_str("query")?,
                }
            }
            "list_installed_packages" => {
                check_only_keys(&[])?;
                Self::ListInstalledPackages
            }
            "install_package" => {
                check_only_keys(&["name"])?;
                Self::InstallPackage {
                    name: req_str("name")?,
                }
            }
            "remove_package" => {
                check_only_keys(&["name"])?;
                Self::RemovePackage {
                    name: req_str("name")?,
                }
            }
            "list_services" => {
                check_only_keys(&[])?;
                Self::ListServices
            }
            "read_service_logs" => {
                check_only_keys(&["service", "lines", "since_sec"])?;
                let since_sec = match opt_u64("since_sec")? {
                    Some(s) => {
                        Some(u32::try_from(s).map_err(|_| format!("since_sec {s} overflows u32"))?)
                    }
                    None => None,
                };
                Self::ReadServiceLogs {
                    service: req_str("service")?,
                    lines: opt_u64("lines")?.map(|n| n as usize),
                    since_sec,
                }
            }
            "upsert_service" => {
                check_only_keys(&["service", "binary", "args", "port"])?;
                let port = match opt_u64("port")? {
                    Some(p) => Some(u16::try_from(p).map_err(|_| format!("port {p} out of u16 bounds"))?),
                    None => None,
                };
                Self::UpsertService {
                    service: req_str("service")?,
                    binary: req_str("binary")?,
                    args: opt_list("args")?,
                    port,
                }
            }
            "control_service" => {
                check_only_keys(&["service", "action"])?;
                let a = req_str("action")?;
                let action = match a.as_str() {
                    "start" => ServiceAction::Start,
                    "stop" => ServiceAction::Stop,
                    "restart" => ServiceAction::Restart,
                    _ => return Err(format!("invalid service action '{a}'")),
                };
                Self::ControlService {
                    service: req_str("service")?,
                    action,
                }
            }
            "run_package_binary" => {
                check_only_keys(&["binary", "args"])?;
                Self::RunPackageBinary {
                    binary: req_str("binary")?,
                    args: opt_list("args")?,
                }
            }
            "read_config_file" => {
                check_only_keys(&["file_path"])?;
                Self::ReadConfigFile {
                    file_path: req_str("file_path")?,
                }
            }
            "write_managed_file" => {
                check_only_keys(&["file_path", "content"])?;
                Self::WriteManagedFile {
                    file_path: req_str("file_path")?,
                    content: req_str("content")?,
                }
            }
            "get_wifi_status" => {
                check_only_keys(&[])?;
                Self::GetWifiStatus
            }
            "scan_wifi_networks" => {
                check_only_keys(&[])?;
                Self::ScanWifiNetworks
            }
            "connect_wifi" => {
                check_only_keys(&["ssid", "psk"])?;
                Self::ConnectWifi {
                    ssid: req_str("ssid")?,
                    psk: opt_str("psk")?,
                }
            }
            "gpio_info" => {
                check_only_keys(&[])?;
                Self::GpioInfo
            }
            "gpio_read" => {
                check_only_keys(&["chip", "pin"])?;
                let chip = match opt_u64("chip")? {
                    Some(c) => Some(u8::try_from(c).map_err(|_| format!("chip {c} overflows u8"))?),
                    None => None,
                };
                let pin_u64 = req_u64("pin")?;
                let pin = u8::try_from(pin_u64).map_err(|_| format!("pin {pin_u64} overflows u8"))?;
                Self::GpioRead { chip, pin }
            }
            "gpio_write" => {
                check_only_keys(&["chip", "pin", "high"])?;
                let chip = match opt_u64("chip")? {
                    Some(c) => Some(u8::try_from(c).map_err(|_| format!("chip {c} overflows u8"))?),
                    None => None,
                };
                let pin_u64 = req_u64("pin")?;
                let pin = u8::try_from(pin_u64).map_err(|_| format!("pin {pin_u64} overflows u8"))?;
                Self::GpioWrite {
                    chip,
                    pin,
                    high: req_bool("high")?,
                }
            }
            "i2c_scan" => {
                check_only_keys(&["bus"])?;
                let bus_u64 = req_u64("bus")?;
                let bus = u8::try_from(bus_u64).map_err(|_| format!("bus {bus_u64} overflows u8"))?;
                Self::I2cScan { bus }
            }
            "i2c_read_reg" => {
                check_only_keys(&["bus", "addr", "reg", "len"])?;
                let bus = u8::try_from(req_u64("bus")?).map_err(|_| "bus overflows u8".to_string())?;
                let addr = u8::try_from(req_u64("addr")?).map_err(|_| "addr overflows u8".to_string())?;
                let reg = u8::try_from(req_u64("reg")?).map_err(|_| "reg overflows u8".to_string())?;
                let len = match opt_u64("len")? {
                    Some(l) => Some(u8::try_from(l).map_err(|_| "len overflows u8".to_string())?),
                    None => None,
                };
                Self::I2cReadReg {
                    bus,
                    addr,
                    reg,
                    len,
                }
            }
            "i2c_write_reg" => {
                check_only_keys(&["bus", "addr", "reg", "value"])?;
                let bus = u8::try_from(req_u64("bus")?).map_err(|_| "bus overflows u8".to_string())?;
                let addr = u8::try_from(req_u64("addr")?).map_err(|_| "addr overflows u8".to_string())?;
                let reg = u8::try_from(req_u64("reg")?).map_err(|_| "reg overflows u8".to_string())?;
                let value =
                    u8::try_from(req_u64("value")?).map_err(|_| "value overflows u8".to_string())?;
                Self::I2cWriteReg {
                    bus,
                    addr,
                    reg,
                    value,
                }
            }
            "list_scripts" => {
                check_only_keys(&[])?;
                Self::ListScripts
            }
            "run_script" => {
                check_only_keys(&["script", "args"])?;
                Self::RunScript {
                    script: req_str("script")?,
                    args: opt_list("args")?,
                }
            }
            "ble_status" => {
                check_only_keys(&[])?;
                Self::BleStatus
            }
            "ble_configure_adapter" => {
                check_only_keys(&[
                    "powered",
                    "name",
                    "connectable",
                    "bondable",
                    "sc_mode",
                    "io_cap",
                    "privacy",
                    "passkey",
                ])?;
                let sc_mode = match opt_str("sc_mode")? {
                    Some(s) => Some(parse_ble_sc_mode(&s)?),
                    None => None,
                };
                let io_cap = match opt_str("io_cap")? {
                    Some(s) => Some(parse_ble_io_cap(&s)?),
                    None => None,
                };
                let passkey = match opt_u64("passkey")? {
                    Some(pk) => {
                        Some(u32::try_from(pk).map_err(|_| format!("passkey {pk} overflows u32"))?)
                    }
                    None => None,
                };
                Self::BleConfigureAdapter {
                    powered: opt_bool("powered")?,
                    name: opt_str("name")?,
                    connectable: opt_bool("connectable")?,
                    bondable: opt_bool("bondable")?,
                    sc_mode,
                    io_cap,
                    privacy: opt_bool("privacy")?,
                    passkey,
                }
            }
            "ble_scan" => {
                check_only_keys(&["duration_ms", "filter", "decode_iot"])?;
                let duration_ms = match opt_u64("duration_ms")? {
                    Some(ms) => Some(
                        u32::try_from(ms)
                            .map_err(|_| format!("duration_ms {ms} overflows u32"))?,
                    ),
                    None => None,
                };
                Self::BleScan {
                    duration_ms,
                    filter: opt_str("filter")?,
                    decode_iot: opt_bool("decode_iot")?,
                }
            }
            "ble_configure_advertising" => {
                check_only_keys(&[
                    "enabled",
                    "instance",
                    "preset",
                    "raw_adv_hex",
                    "raw_scan_rsp_hex",
                    "beacon_target",
                    "interval_ms",
                    "tx_power_dbm",
                    "connectable",
                    "raw_unchecked",
                ])?;
                let instance = match opt_u64("instance")? {
                    Some(i) => {
                        Some(u8::try_from(i).map_err(|_| format!("instance {i} overflows u8"))?)
                    }
                    None => None,
                };
                let preset = match opt_str("preset")? {
                    Some(s) => Some(parse_ble_adv_preset(&s)?),
                    None => None,
                };
                let interval_ms = match opt_u64("interval_ms")? {
                    Some(ms) => Some(
                        u32::try_from(ms)
                            .map_err(|_| format!("interval_ms {ms} overflows u32"))?,
                    ),
                    None => None,
                };
                let tx_power_dbm = match opt_i64("tx_power_dbm")? {
                    Some(dbm) => Some(
                        i32::try_from(dbm)
                            .map_err(|_| format!("tx_power_dbm {dbm} overflows i32"))?,
                    ),
                    None => None,
                };
                Self::BleConfigureAdvertising {
                    enabled: req_bool("enabled")?,
                    instance,
                    preset,
                    raw_adv_hex: opt_str("raw_adv_hex")?,
                    raw_scan_rsp_hex: opt_str("raw_scan_rsp_hex")?,
                    beacon_target: opt_str("beacon_target")?,
                    interval_ms,
                    tx_power_dbm,
                    connectable: opt_bool("connectable")?,
                    raw_unchecked: opt_bool("raw_unchecked")?,
                }
            }
            "ble_pair_device" => {
                check_only_keys(&["bdaddr", "addr_type", "security", "passkey"])?;
                let addr_type = match opt_str("addr_type")? {
                    Some(s) => Some(parse_ble_addr_type(&s)?),
                    None => None,
                };
                let security = match opt_str("security")? {
                    Some(s) => Some(parse_ble_security(&s)?),
                    None => None,
                };
                let passkey = match opt_u64("passkey")? {
                    Some(pk) => {
                        Some(u32::try_from(pk).map_err(|_| format!("passkey {pk} overflows u32"))?)
                    }
                    None => None,
                };
                Self::BlePairDevice {
                    bdaddr: req_str("bdaddr")?,
                    addr_type,
                    security,
                    passkey,
                }
            }
            "ble_unpair_device" => {
                check_only_keys(&["bdaddr"])?;
                Self::BleUnpairDevice {
                    bdaddr: req_str("bdaddr")?,
                }
            }
            "ble_gatt_inspect" => {
                check_only_keys(&["bdaddr", "addr_type", "security"])?;
                let addr_type = match opt_str("addr_type")? {
                    Some(s) => Some(parse_ble_addr_type(&s)?),
                    None => None,
                };
                let security = match opt_str("security")? {
                    Some(s) => Some(parse_ble_security(&s)?),
                    None => None,
                };
                Self::BleGattInspect {
                    bdaddr: req_str("bdaddr")?,
                    addr_type,
                    security,
                }
            }
            "ble_gatt_read" => {
                check_only_keys(&["bdaddr", "target", "addr_type", "security"])?;
                let addr_type = match opt_str("addr_type")? {
                    Some(s) => Some(parse_ble_addr_type(&s)?),
                    None => None,
                };
                let security = match opt_str("security")? {
                    Some(s) => Some(parse_ble_security(&s)?),
                    None => None,
                };
                Self::BleGattRead {
                    bdaddr: req_str("bdaddr")?,
                    target: req_str("target")?,
                    addr_type,
                    security,
                }
            }
            "ble_gatt_write" => {
                check_only_keys(&[
                    "bdaddr",
                    "target",
                    "value_hex",
                    "with_response",
                    "addr_type",
                    "security",
                ])?;
                let addr_type = match opt_str("addr_type")? {
                    Some(s) => Some(parse_ble_addr_type(&s)?),
                    None => None,
                };
                let security = match opt_str("security")? {
                    Some(s) => Some(parse_ble_security(&s)?),
                    None => None,
                };
                Self::BleGattWrite {
                    bdaddr: req_str("bdaddr")?,
                    target: req_str("target")?,
                    value_hex: req_str("value_hex")?,
                    with_response: opt_bool("with_response")?,
                    addr_type,
                    security,
                }
            }
            "ble_configure_gatt_server" => {
                check_only_keys(&[
                    "enabled",
                    "profile",
                    "service_uuid",
                    "char_uuid",
                    "value_hex",
                    "permissions",
                    "security",
                ])?;
                let permissions = match opt_str("permissions")? {
                    Some(s) => Some(parse_ble_gatt_perm(&s)?),
                    None => None,
                };
                let security = match opt_str("security")? {
                    Some(s) => Some(parse_ble_security(&s)?),
                    None => None,
                };
                Self::BleConfigureGattServer {
                    enabled: req_bool("enabled")?,
                    profile: opt_str("profile")?,
                    service_uuid: opt_str("service_uuid")?,
                    char_uuid: opt_str("char_uuid")?,
                    value_hex: opt_str("value_hex")?,
                    permissions,
                    security,
                }
            }
            other => {
                let Some(safety) = external_safety else {
                    return Err(format!("unknown tool or unregistered plugin '{other}'"));
                };
                Self::InvokePlugin {
                    plugin: other.to_string(),
                    args: call.args.clone(),
                    safety,
                }
            }
        };

        tool.validate().map_err(|e| e.to_string())?;
        Ok(tool)
    }
}

impl AgentDecision {
    pub fn format_pythonic(&self) -> String {
        match self {
            Self::Reply => "reply()".to_string(),
            Self::Tool { tool } => tool.format_pythonic(),
        }
    }
}

/// Raw parsed Pythonic decision (`reply()`, `for_each(...)`, or `<plugin>(k=v, ...)`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParsedPythonicDecision {
    Reply,
    Call(PluginCall),
    ForEach {
        source: String,
        field: String,
        op: FilterOp,
        val: String,
        action: ForEachAction,
    },
}

fn parse_pythonic_foreach(inner: &str, full_expr: &str) -> Result<ParsedPythonicDecision, String> {
    let bytes = inner.as_bytes();
    let mut pos = 0usize;
    let mut kv: BTreeMap<String, String> = BTreeMap::new();

    loop {
        while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        let key_start = pos;
        while pos < bytes.len() && (bytes[pos].is_ascii_alphanumeric() || bytes[pos] == b'_') {
            pos += 1;
        }
        if pos == key_start {
            return Err(format!(
                "expected parameter name at byte {pos} in '{full_expr}'"
            ));
        }
        let key = &inner[key_start..pos];
        while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos >= bytes.len() || bytes[pos] != b'=' {
            return Err(format!(
                "expected '=' after parameter '{key}' in '{full_expr}'"
            ));
        }
        pos += 1;
        while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos >= bytes.len() {
            return Err(format!(
                "missing value for parameter '{key}' in '{full_expr}'"
            ));
        }

        if key == "do" {
            let do_raw = inner[pos..].trim();
            let action = if do_raw == "list()" {
                ForEachAction::List
            } else {
                match parse_pythonic_decision(do_raw)? {
                    ParsedPythonicDecision::Call(c) => {
                        if c.name == "for_each" || c.name == "list" {
                            return Err(format!(
                                "for_each do=... cannot invoke '{}' in '{full_expr}'",
                                c.name
                            ));
                        }
                        ForEachAction::Call {
                            plugin: c.name,
                            args: c.args,
                        }
                    }
                    _ => {
                        return Err(format!(
                            "for_each do=... must be list() or <plugin>(...) in '{full_expr}'"
                        ))
                    }
                }
            };

            let source = kv
                .remove("source")
                .ok_or_else(|| format!("missing 'source' in '{full_expr}'"))?;
            let field = kv
                .remove("field")
                .ok_or_else(|| format!("missing 'field' in '{full_expr}'"))?;
            let op_s = kv
                .remove("op")
                .ok_or_else(|| format!("missing 'op' in '{full_expr}'"))?;
            let val = kv
                .remove("val")
                .ok_or_else(|| format!("missing 'val' in '{full_expr}'"))?;
            if let Some((extra_k, _)) = kv.into_iter().next() {
                return Err(format!(
                    "unknown parameter '{extra_k}' in for_each '{full_expr}'"
                ));
            }
            let op = FilterOp::from_str_name(&op_s)?;
            return Ok(ParsedPythonicDecision::ForEach {
                source,
                field,
                op,
                val,
                action,
            });
        }

        if bytes[pos] != b'"' {
            return Err(format!(
                "expected quoted string for '{key}' in for_each '{full_expr}'"
            ));
        }
        let (s_val, next_pos) = parse_quoted_str(inner, pos)?;
        if kv.insert(key.to_string(), s_val).is_some() {
            return Err(format!("duplicate parameter '{key}' in '{full_expr}'"));
        }
        pos = next_pos;
        while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos < bytes.len() && bytes[pos] == b',' {
            pos += 1;
        } else {
            return Err(format!(
                "expected ',' and trailing 'do=...' after '{key}' in '{full_expr}'"
            ));
        }
    }
}

/// Parse a Pythonic keyword tool call (`kill_process(pid=4242, signal="SIGTERM")`), `for_each(...)`, or `reply()`.
pub fn parse_pythonic_decision(input: &str) -> Result<ParsedPythonicDecision, String> {
    let s = input.trim();
    if s.is_empty() {
        return Err("empty tool call expression".to_string());
    }
    let open = s
        .find('(')
        .ok_or_else(|| format!("expected '(' in call expression '{s}'"))?;
    if !s.ends_with(')') {
        return Err(format!("expected trailing ')' in call expression '{s}'"));
    }
    let name = s[..open].trim();
    if name.is_empty()
        || !name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
        || !name.as_bytes()[0].is_ascii_lowercase()
    {
        return Err(format!("invalid function identifier '{name}'"));
    }
    let inner = s[open + 1..s.len() - 1].trim();
    if name == "reply" {
        if !inner.is_empty() {
            return Err("reply() takes no arguments".to_string());
        }
        return Ok(ParsedPythonicDecision::Reply);
    }
    if name == "for_each" {
        return parse_pythonic_foreach(inner, s);
    }
    if inner.is_empty() {
        return Ok(ParsedPythonicDecision::Call(PluginCall {
            name: name.to_string(),
            args: BTreeMap::new(),
        }));
    }

    let mut args = BTreeMap::new();
    let bytes = inner.as_bytes();
    let mut pos = 0usize;

    while pos < bytes.len() {
        while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        let key_start = pos;
        while pos < bytes.len()
            && (bytes[pos].is_ascii_alphanumeric() || bytes[pos] == b'_')
        {
            pos += 1;
        }
        if pos == key_start {
            return Err(format!("expected parameter name at byte {pos} in '{s}'"));
        }
        let key = &inner[key_start..pos];
        while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos >= bytes.len() || bytes[pos] != b'=' {
            return Err(format!("expected '=' after parameter '{key}' in '{s}'"));
        }
        pos += 1;
        while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos >= bytes.len() {
            return Err(format!("missing value for parameter '{key}' in '{s}'"));
        }

        let (val, next_pos) = parse_pythonic_value(inner, pos)?;
        if args.insert(key.to_string(), val).is_some() {
            return Err(format!("duplicate parameter '{key}' in '{s}'"));
        }
        pos = next_pos;
        while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos < bytes.len() {
            if bytes[pos] == b',' {
                pos += 1;
            } else {
                return Err(format!(
                    "expected ',' or ')' at byte {pos} in '{s}'"
                ));
            }
        }
    }

    Ok(ParsedPythonicDecision::Call(PluginCall {
        name: name.to_string(),
        args,
    }))
}

fn parse_pythonic_value(src: &str, mut pos: usize) -> Result<(PluginValue, usize), String> {
    let bytes = src.as_bytes();
    match bytes[pos] {
        b'"' => {
            let (s, next) = parse_quoted_str(src, pos)?;
            Ok((PluginValue::Str(s), next))
        }
        b'[' => {
            pos += 1;
            let mut items = Vec::new();
            loop {
                while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
                    pos += 1;
                }
                if pos >= bytes.len() {
                    return Err("unterminated list '['".to_string());
                }
                if bytes[pos] == b']' {
                    pos += 1;
                    break;
                }
                if bytes[pos] != b'"' {
                    return Err(format!("expected quoted string inside list at byte {pos}"));
                }
                let (item, next) = parse_quoted_str(src, pos)?;
                items.push(item);
                pos = next;
                while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
                    pos += 1;
                }
                if pos < bytes.len() && bytes[pos] == b',' {
                    pos += 1;
                } else if pos < bytes.len() && bytes[pos] == b']' {
                    pos += 1;
                    break;
                } else {
                    return Err(format!("expected ',' or ']' inside list at byte {pos}"));
                }
            }
            if items.len() > MAX_BINARY_ARGS {
                return Err(format!(
                    "list length {} exceeds maximum {MAX_BINARY_ARGS}",
                    items.len()
                ));
            }
            Ok((PluginValue::StrList(items), pos))
        }
        b'0'..=b'9' => {
            let start = pos;
            while pos < bytes.len() && bytes[pos].is_ascii_digit() {
                pos += 1;
            }
            let num_s = &src[start..pos];
            if num_s.len() > 1 && num_s.starts_with('0') {
                return Err(format!("leading zeros disallowed in integer '{num_s}'"));
            }
            let val = num_s
                .parse::<u64>()
                .map_err(|_| format!("integer '{num_s}' overflows u64"))?;
            Ok((PluginValue::Uint(val), pos))
        }
        b'-' if pos + 1 < bytes.len() && bytes[pos + 1].is_ascii_digit() => {
            let start = pos;
            pos += 1;
            let digits_start = pos;
            while pos < bytes.len() && bytes[pos].is_ascii_digit() {
                pos += 1;
            }
            let digits = &src[digits_start..pos];
            let num_s = &src[start..pos];
            if digits.starts_with('0') {
                return Err(format!("leading zero or '-0' disallowed in integer '{num_s}'"));
            }
            let val = num_s
                .parse::<i64>()
                .map_err(|_| format!("signed integer '{num_s}' overflows i64"))?;
            Ok((PluginValue::Int(val), pos))
        }
        _ => {
            let start = pos;
            while pos < bytes.len()
                && (bytes[pos].is_ascii_alphanumeric() || matches!(bytes[pos], b'_' | b'-'))
            {
                pos += 1;
            }
            if pos == start {
                return Err(format!("unexpected token at byte {pos} in '{src}'"));
            }
            let ident = &src[start..pos];
            match ident {
                "true" | "True" => Ok((PluginValue::Bool(true), pos)),
                "false" | "False" => Ok((PluginValue::Bool(false), pos)),
                other => Ok((PluginValue::Str(other.to_string()), pos)),
            }
        }
    }
}

fn parse_quoted_str(src: &str, start_quote: usize) -> Result<(String, usize), String> {
    let bytes = src.as_bytes();
    debug_assert_eq!(bytes[start_quote], b'"');
    let mut out = String::new();
    let mut i = start_quote + 1;
    while i < bytes.len() {
        let ch = src[i..].chars().next().unwrap();
        i += ch.len_utf8();
        if ch == '"' {
            return Ok((out, i));
        }
        if ch == '\\' {
            if i >= bytes.len() {
                return Err("unterminated escape sequence in string".to_string());
            }
            let esc = src[i..].chars().next().unwrap();
            i += esc.len_utf8();
            match esc {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                other => out.push(other),
            }
        } else {
            out.push(ch);
        }
    }
    Err("unterminated string literal".to_string())
}

/// Parse either Pythonic call syntax (`kill_process(pid=42, signal="SIGTERM")` | `reply()`)
/// or legacy JSON (`{"action":...}` | `{"tool":...}`) into an [`AgentDecision`].
pub fn parse_any_agent_decision<F>(
    raw: &str,
    external_safety: F,
) -> Result<AgentDecision, String>
where
    F: Fn(&str) -> Option<ToolSafetyClass>,
{
    let trimmed = raw.trim();
    if trimmed.starts_with('{') {
        if let Ok(dec) = serde_json::from_str::<AgentDecision>(trimmed) {
            if let AgentDecision::Tool { ref tool } = dec {
                tool.validate().map_err(|e| e.to_string())?;
            }
            return Ok(dec);
        }
        if let Ok(tool) = serde_json::from_str::<SysAdminTool>(trimmed) {
            tool.validate().map_err(|e| e.to_string())?;
            return Ok(AgentDecision::Tool { tool });
        }
        return Err(format!("failed to parse JSON agent decision: '{trimmed}'"));
    }

    match parse_pythonic_decision(trimmed)? {
        ParsedPythonicDecision::Reply => Ok(AgentDecision::Reply),
        ParsedPythonicDecision::Call(call) => {
            let ext = external_safety(&call.name);
            let tool = SysAdminTool::from_plugin_call(&call, ext)?;
            Ok(AgentDecision::Tool { tool })
        }
        ParsedPythonicDecision::ForEach {
            source,
            field,
            op,
            val,
            action,
        } => {
            let safety = match &action {
                ForEachAction::List => ToolSafetyClass::ReadOnly,
                ForEachAction::Call { plugin, args } => {
                    if let Some(bind) = builtin_core_bind(plugin) {
                        let sample_val = match bind.source.as_str() {
                            "processes" => PluginValue::Int(100),
                            "services" => PluginValue::Str("svc".to_string()),
                            "packages" => PluginValue::Str("curl".to_string()),
                            "net_interfaces" => PluginValue::Str("eth0".to_string()),
                            "ble_bonds" => PluginValue::Str("AA:BB:CC:11:22:33".to_string()),
                            "scripts" => PluginValue::Str("healthcheck".to_string()),
                            _ => PluginValue::Str("item".to_string()),
                        };
                        let mut full = args.clone();
                        full.insert(bind.param, sample_val);
                        SysAdminTool::from_plugin_call(
                            &PluginCall {
                                name: plugin.clone(),
                                args: full,
                            },
                            None,
                        )?
                        .safety_class()
                    } else {
                        external_safety(plugin).ok_or_else(|| {
                            format!("unknown or unregistered plugin '{plugin}' in for_each")
                        })?
                    }
                }
            };
            let spec = ForEachSpec {
                source,
                field,
                op,
                val,
                action,
                safety,
            };
            spec.validate().map_err(|e| e.to_string())?;
            Ok(AgentDecision::Tool {
                tool: SysAdminTool::ForEach(spec),
            })
        }
    }
}

/// Parse either Pythonic call syntax (`get_memory_stats()`) or legacy JSON (`{"tool":...}`)
/// into a validated [`SysAdminTool`].
pub fn parse_any_sysadmin_tool<F>(
    raw: &str,
    external_safety: F,
) -> Result<SysAdminTool, String>
where
    F: Fn(&str) -> Option<ToolSafetyClass>,
{
    match parse_any_agent_decision(raw, external_safety)? {
        AgentDecision::Tool { tool } => Ok(tool),
        AgentDecision::Reply => Err("expected tool call, got reply()".to_string()),
    }
}

/// Validate `InvokePlugin` invariants in `SysAdminTool::validate`.
pub(crate) fn validate_invoke_plugin_variant(
    plugin: &str,
    args: &BTreeMap<String, PluginValue>,
) -> Result<(), ContractValidationError> {
    if plugin.is_empty()
        || plugin.len() > 32
        || plugin == "reply"
        || plugin == "for_each"
        || plugin == "list"
        || !plugin.as_bytes()[0].is_ascii_lowercase()
        || !plugin
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
        || crate::is_forbidden_shell_binary(plugin)
    {
        return Err(ContractValidationError::InvalidPluginCall(format!(
            "invalid or forbidden plugin identifier '{plugin}'"
        )));
    }
    for (k, v) in args {
        if k.is_empty()
            || k.len() > 32
            || !k.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
        {
            return Err(ContractValidationError::InvalidPluginCall(format!(
                "invalid plugin argument key '{k}'"
            )));
        }
        match v {
            PluginValue::Str(s) => {
                if s.len() > 4096 || s.contains('\0') {
                    return Err(ContractValidationError::InvalidPluginCall(format!(
                        "plugin argument '{k}' exceeds 4096 bytes or contains NUL"
                    )));
                }
            }
            PluginValue::StrList(items) => {
                let _ = validate_binary_and_args("plugin_arg_check", items)?;
            }
            PluginValue::Uint(_) | PluginValue::Int(_) | PluginValue::Bool(_) => {}
        }
    }
    Ok(())
}

fn ble_sc_mode_str(v: BleScMode) -> &'static str {
    match v {
        BleScMode::Off => "off",
        BleScMode::On => "on",
        BleScMode::Only => "only",
    }
}

fn parse_ble_sc_mode(s: &str) -> Result<BleScMode, String> {
    match s {
        "off" => Ok(BleScMode::Off),
        "on" => Ok(BleScMode::On),
        "only" => Ok(BleScMode::Only),
        _ => Err(format!("invalid BLE sc_mode '{s}'")),
    }
}

fn ble_io_cap_str(v: BleIoCapability) -> &'static str {
    match v {
        BleIoCapability::NoInputNoOutput => "no_input_no_output",
        BleIoCapability::DisplayOnly => "display_only",
        BleIoCapability::DisplayYesNo => "display_yes_no",
        BleIoCapability::KeyboardOnly => "keyboard_only",
        BleIoCapability::KeyboardDisplay => "keyboard_display",
    }
}

fn parse_ble_io_cap(s: &str) -> Result<BleIoCapability, String> {
    match s {
        "no_input_no_output" => Ok(BleIoCapability::NoInputNoOutput),
        "display_only" => Ok(BleIoCapability::DisplayOnly),
        "display_yes_no" => Ok(BleIoCapability::DisplayYesNo),
        "keyboard_only" => Ok(BleIoCapability::KeyboardOnly),
        "keyboard_display" => Ok(BleIoCapability::KeyboardDisplay),
        _ => Err(format!("invalid BLE io_cap '{s}'")),
    }
}

fn ble_adv_preset_str(v: BleAdvPreset) -> &'static str {
    match v {
        BleAdvPreset::Custom => "custom",
        BleAdvPreset::BthomeTelemetry => "bthome_telemetry",
        BleAdvPreset::Ibeacon => "ibeacon",
        BleAdvPreset::EddystoneUrl => "eddystone_url",
        BleAdvPreset::GattPeripheral => "gatt_peripheral",
    }
}

fn parse_ble_adv_preset(s: &str) -> Result<BleAdvPreset, String> {
    match s {
        "custom" => Ok(BleAdvPreset::Custom),
        "bthome_telemetry" => Ok(BleAdvPreset::BthomeTelemetry),
        "ibeacon" => Ok(BleAdvPreset::Ibeacon),
        "eddystone_url" => Ok(BleAdvPreset::EddystoneUrl),
        "gatt_peripheral" => Ok(BleAdvPreset::GattPeripheral),
        _ => Err(format!("invalid BLE preset '{s}'")),
    }
}

fn ble_addr_type_str(v: BleAddrType) -> &'static str {
    match v {
        BleAddrType::Public => "public",
        BleAddrType::Random => "random",
    }
}

fn parse_ble_addr_type(s: &str) -> Result<BleAddrType, String> {
    match s {
        "public" => Ok(BleAddrType::Public),
        "random" => Ok(BleAddrType::Random),
        _ => Err(format!("invalid BLE addr_type '{s}'")),
    }
}

fn ble_security_str(v: BleSecurityLevel) -> &'static str {
    match v {
        BleSecurityLevel::Low => "low",
        BleSecurityLevel::Medium => "medium",
        BleSecurityLevel::High => "high",
        BleSecurityLevel::Fips => "fips",
    }
}

fn parse_ble_security(s: &str) -> Result<BleSecurityLevel, String> {
    match s {
        "low" => Ok(BleSecurityLevel::Low),
        "medium" => Ok(BleSecurityLevel::Medium),
        "high" => Ok(BleSecurityLevel::High),
        "fips" => Ok(BleSecurityLevel::Fips),
        _ => Err(format!("invalid BLE security level '{s}'")),
    }
}

fn ble_gatt_perm_str(v: BleGattPermission) -> &'static str {
    match v {
        BleGattPermission::Read => "read",
        BleGattPermission::ReadWrite => "read_write",
        BleGattPermission::ReadNotify => "read_notify",
        BleGattPermission::ReadWriteNotify => "read_write_notify",
    }
}

fn parse_ble_gatt_perm(s: &str) -> Result<BleGattPermission, String> {
    match s {
        "read" => Ok(BleGattPermission::Read),
        "read_write" => Ok(BleGattPermission::ReadWrite),
        "read_notify" => Ok(BleGattPermission::ReadNotify),
        "read_write_notify" => Ok(BleGattPermission::ReadWriteNotify),
        _ => Err(format!("invalid BLE GATT permissions '{s}'")),
    }
}
