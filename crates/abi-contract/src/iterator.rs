//! Universal declarative resource iterator (`for_each`) contract, typed filter predicates,
//! built-in core iterable schemas, and shared batch resolution helpers.

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::plugin::{PluginCall, PluginSpec, PluginValue};
use crate::{
    ContractValidationError, StateSnapshot, SysAdminTool, SyscallExecutor, ToolOutput,
    ToolSafetyClass,
};

/// Hard upper bound on items collected from any iterable source in a single `for_each` pass.
pub const MAX_ITERATOR_ITEMS: usize = 64;

/// Scalar field type exposed by an [`IterableSourceSpec`] for [`FilterOp`] evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum IterableFieldKind {
    Str,
    Int,
    Bool,
}

impl IterableFieldKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Str => "str",
            Self::Int => "int",
            Self::Bool => "bool",
        }
    }

    pub fn from_str_name(s: &str) -> Result<Self, String> {
        match s.trim() {
            "str" | "string" => Ok(Self::Str),
            "int" | "uint" | "integer" => Ok(Self::Int),
            "bool" | "boolean" => Ok(Self::Bool),
            other => Err(format!("unknown iterable field type '{other}' (expected str|int|bool)")),
        }
    }
}

/// Declarative collection schema advertised by an inventory plugin (`list_processes`, `list_services`, etc.).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct IterableSourceSpec {
    pub source_id: String,
    pub id_field: String,
    pub id_kind: IterableFieldKind,
    pub fields: BTreeMap<String, IterableFieldKind>,
}

/// Declarative consumer binding advertising that a plugin can run over items from `source`
/// by injecting each item's primary `id` into `param`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct IterableBindSpec {
    pub source: String,
    pub param: String,
}

/// Deterministic scalar comparison operator evaluated in pure Rust inside `for_each(...)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FilterOp {
    Eq,
    Neq,
    Prefix,
    Suffix,
    Contains,
    Gt,
    Gte,
    Lt,
    Lte,
}

impl FilterOp {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Eq => "eq",
            Self::Neq => "neq",
            Self::Prefix => "prefix",
            Self::Suffix => "suffix",
            Self::Contains => "contains",
            Self::Gt => "gt",
            Self::Gte => "gte",
            Self::Lt => "lt",
            Self::Lte => "lte",
        }
    }

    pub fn from_str_name(s: &str) -> Result<Self, String> {
        match s.trim() {
            "eq" | "exact" | "==" => Ok(Self::Eq),
            "neq" | "!=" => Ok(Self::Neq),
            "prefix" | "starts_with" => Ok(Self::Prefix),
            "suffix" | "ends_with" => Ok(Self::Suffix),
            "contains" | "substr" => Ok(Self::Contains),
            "gt" | ">" => Ok(Self::Gt),
            "gte" | ">=" => Ok(Self::Gte),
            "lt" | "<" => Ok(Self::Lt),
            "lte" | "<=" => Ok(Self::Lte),
            other => Err(format!(
                "invalid filter op '{other}' (expected eq|neq|prefix|suffix|contains|gt|gte|lt|lte)"
            )),
        }
    }

    pub fn valid_for_kind(&self, kind: IterableFieldKind) -> bool {
        match kind {
            IterableFieldKind::Str => matches!(
                self,
                Self::Eq | Self::Neq | Self::Prefix | Self::Suffix | Self::Contains
            ),
            IterableFieldKind::Int => matches!(
                self,
                Self::Eq | Self::Neq | Self::Gt | Self::Gte | Self::Lt | Self::Lte
            ),
            IterableFieldKind::Bool => matches!(self, Self::Eq | Self::Neq),
        }
    }

    pub fn ops_for_kind(kind: IterableFieldKind) -> &'static [FilterOp] {
        match kind {
            IterableFieldKind::Str => &[
                Self::Eq,
                Self::Neq,
                Self::Prefix,
                Self::Suffix,
                Self::Contains,
            ],
            IterableFieldKind::Int => &[
                Self::Eq,
                Self::Neq,
                Self::Gt,
                Self::Gte,
                Self::Lt,
                Self::Lte,
            ],
            IterableFieldKind::Bool => &[Self::Eq, Self::Neq],
        }
    }

    pub fn matches_value(&self, field_val: &PluginValue, query: &str) -> Result<bool, String> {
        match field_val {
            PluginValue::Str(s) => match self {
                Self::Eq => Ok(s == query),
                Self::Neq => Ok(s != query),
                Self::Prefix => Ok(s.starts_with(query)),
                Self::Suffix => Ok(s.ends_with(query)),
                Self::Contains => Ok(s.contains(query)),
                _ => Err(format!(
                    "numeric filter op '{}' cannot compare string field",
                    self.as_str()
                )),
            },
            PluginValue::Uint(u) => {
                let n = i128::from(*u);
                let target: i128 = query
                    .parse()
                    .map_err(|_| format!("filter value '{query}' is not a valid integer"))?;
                match self {
                    Self::Eq => Ok(n == target),
                    Self::Neq => Ok(n != target),
                    Self::Gt => Ok(n > target),
                    Self::Gte => Ok(n >= target),
                    Self::Lt => Ok(n < target),
                    Self::Lte => Ok(n <= target),
                    _ => Err(format!(
                        "string filter op '{}' cannot compare integer field",
                        self.as_str()
                    )),
                }
            }
            PluginValue::Int(n) => {
                let target: i64 = query
                    .parse()
                    .map_err(|_| format!("filter value '{query}' is not a valid integer"))?;
                match self {
                    Self::Eq => Ok(*n == target),
                    Self::Neq => Ok(*n != target),
                    Self::Gt => Ok(*n > target),
                    Self::Gte => Ok(*n >= target),
                    Self::Lt => Ok(*n < target),
                    Self::Lte => Ok(*n <= target),
                    _ => Err(format!(
                        "string filter op '{}' cannot compare integer field",
                        self.as_str()
                    )),
                }
            }
            PluginValue::Bool(b) => {
                let target = match query {
                    "true" => true,
                    "false" => false,
                    _ => return Err(format!("filter value '{query}' must be 'true' or 'false'")),
                };
                match self {
                    Self::Eq => Ok(*b == target),
                    Self::Neq => Ok(*b != target),
                    _ => Err(format!(
                        "filter op '{}' cannot compare boolean field",
                        self.as_str()
                    )),
                }
            }
            PluginValue::StrList(_) => Err("cannot filter directly on list field".to_string()),
        }
    }
}

/// Terminal operation inside `for_each(..., do=...)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ForEachAction {
    /// Read-only projection returning all matched items without mutating OS state.
    List,
    /// Bind each matched item's primary `id` into `plugin`'s `iterable_bind.param` alongside `args`.
    Call {
        plugin: String,
        #[serde(default)]
        args: BTreeMap<String, PluginValue>,
    },
}

/// Schema-validated iterator specification carried by [`SysAdminTool::ForEach`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ForEachSpec {
    pub source: String,
    pub field: String,
    pub op: FilterOp,
    pub val: String,
    pub action: ForEachAction,
    pub safety: ToolSafetyClass,
}

impl ForEachSpec {
    pub fn is_list(&self) -> bool {
        matches!(self.action, ForEachAction::List)
    }

    pub fn action_name(&self) -> &str {
        match &self.action {
            ForEachAction::List => "list",
            ForEachAction::Call { plugin, .. } => plugin.as_str(),
        }
    }

    pub fn format_do_pythonic(&self) -> String {
        match &self.action {
            ForEachAction::List => "list()".to_string(),
            ForEachAction::Call { plugin, args } => PluginCall {
                name: plugin.clone(),
                args: args.clone(),
            }
            .format_pythonic(),
        }
    }

    pub fn format_pythonic(&self) -> String {
        format!(
            "for_each(source=\"{}\", field=\"{}\", op=\"{}\", val=\"{}\", do={})",
            self.source,
            self.field,
            self.op.as_str(),
            self.val,
            self.format_do_pythonic()
        )
    }

    pub fn validate(&self) -> Result<(), ContractValidationError> {
        if !is_clean_ident(&self.source, 32) {
            return Err(ContractValidationError::InvalidPluginCall(format!(
                "invalid for_each source '{}'",
                self.source
            )));
        }
        if !is_clean_ident(&self.field, 32) {
            return Err(ContractValidationError::InvalidPluginCall(format!(
                "invalid for_each field '{}'",
                self.field
            )));
        }
        if self.val.is_empty()
            || self.val.len() > 64
            || self
                .val
                .bytes()
                .any(|b| !(0x20..=0x7E).contains(&b) || b == b'"' || b == b'\\')
        {
            return Err(ContractValidationError::InvalidPluginCall(format!(
                "for_each val '{}' must be 1..=64 printable ASCII characters without quotes or backslashes",
                self.val
            )));
        }

        if let Some(src_spec) = builtin_iterable_source(&self.source) {
            let Some(&fkind) = src_spec.fields.get(&self.field) else {
                return Err(ContractValidationError::InvalidPluginCall(format!(
                    "field '{}' does not exist on iterable source '{}'",
                    self.field, self.source
                )));
            };
            if !self.op.valid_for_kind(fkind) {
                return Err(ContractValidationError::InvalidPluginCall(format!(
                    "op '{}' is invalid for {:?} field '{}.{}'",
                    self.op.as_str(),
                    fkind,
                    self.source,
                    self.field
                )));
            }
            match fkind {
                IterableFieldKind::Int => {
                    if self.val.parse::<i64>().is_err() {
                        return Err(ContractValidationError::InvalidPluginCall(format!(
                            "for_each val '{}' must be an integer for '{}.{}'",
                            self.val, self.source, self.field
                        )));
                    }
                }
                IterableFieldKind::Bool => {
                    if !matches!(self.val.as_str(), "true" | "false") {
                        return Err(ContractValidationError::InvalidPluginCall(format!(
                            "for_each val '{}' must be 'true' or 'false' for '{}.{}'",
                            self.val, self.source, self.field
                        )));
                    }
                }
                IterableFieldKind::Str => {}
            }
        }

        match &self.action {
            ForEachAction::List => {
                if self.safety != ToolSafetyClass::ReadOnly {
                    return Err(ContractValidationError::InvalidPluginCall(
                        "for_each do=list() must carry ReadOnly safety".to_string(),
                    ));
                }
                Ok(())
            }
            ForEachAction::Call { plugin, args } => {
                if plugin == "for_each" || plugin == "list" {
                    return Err(ContractValidationError::InvalidPluginCall(format!(
                        "for_each do cannot recursively invoke '{plugin}'"
                    )));
                }
                crate::plugin::validate_invoke_plugin_variant(plugin, args)?;

                if let Some(core_bind) = builtin_core_bind(plugin) {
                    if core_bind.source != self.source {
                        return Err(ContractValidationError::InvalidPluginCall(format!(
                            "core tool '{plugin}' binds source '{}', not '{}'",
                            core_bind.source, self.source
                        )));
                    }
                    if args.contains_key(&core_bind.param) {
                        return Err(ContractValidationError::InvalidPluginCall(format!(
                            "bound parameter '{}' must be omitted inside for_each do={plugin}(...)",
                            core_bind.param
                        )));
                    }
                    let dummy_tool = synthesize_dummy_core_tool(plugin, &core_bind, args)
                        .map_err(ContractValidationError::InvalidPluginCall)?;
                    if dummy_tool.safety_class() != self.safety {
                        return Err(ContractValidationError::InvalidPluginCall(format!(
                            "for_each safety {:?} does not match '{plugin}' safety {:?}",
                            self.safety,
                            dummy_tool.safety_class()
                        )));
                    }
                }
                Ok(())
            }
        }
    }
}

fn is_clean_ident(s: &str, max_len: usize) -> bool {
    !s.is_empty()
        && s.len() <= max_len
        && s.as_bytes()[0].is_ascii_lowercase()
        && s.bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
}

fn synthesize_dummy_core_tool(
    plugin: &str,
    bind: &IterableBindSpec,
    unbound_args: &BTreeMap<String, PluginValue>,
) -> Result<SysAdminTool, String> {
    let mut full_args = unbound_args.clone();
    let sample_val = match bind.source.as_str() {
        "processes" => PluginValue::Uint(100),
        "services" => PluginValue::Str("svc".to_string()),
        "packages" => PluginValue::Str("curl".to_string()),
        "net_interfaces" => PluginValue::Str("eth0".to_string()),
        "ble_bonds" => PluginValue::Str("AA:BB:CC:11:22:33".to_string()),
        "scripts" => PluginValue::Str("healthcheck".to_string()),
        _ => PluginValue::Str("item".to_string()),
    };
    full_args.insert(bind.param.clone(), sample_val);
    SysAdminTool::from_plugin_call(
        &PluginCall {
            name: plugin.to_string(),
            args: full_args,
        },
        None,
    )
}

/// One materialized record yielded by an iterable OS or plugin collection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IterableItem {
    pub id: String,
    pub id_is_int: bool,
    pub label: String,
    pub fields: BTreeMap<String, PluginValue>,
    #[serde(default)]
    pub protected_from_mutation: bool,
}

/// Resolved execution plan for a [`ForEachSpec`] over a live or simulated [`SyscallExecutor`].
#[derive(Debug, Clone)]
pub struct ResolvedForEachPlan {
    pub matched_items: Vec<IterableItem>,
    pub skipped_protected: Vec<String>,
    pub bound_tools: Vec<(IterableItem, SysAdminTool)>,
}

/// Evaluate `spec` against `executor`, returning matched items and bound per-item tools.
pub fn resolve_foreach_plan(
    executor: &dyn SyscallExecutor,
    spec: &ForEachSpec,
) -> Result<ResolvedForEachPlan, String> {
    spec.validate().map_err(|e| e.to_string())?;
    let mut all_items = executor.collect_iterable_items(&spec.source)?;
    if all_items.len() > MAX_ITERATOR_ITEMS {
        all_items.truncate(MAX_ITERATOR_ITEMS);
    }

    let mut matched = Vec::new();
    for item in all_items {
        let Some(fval) = item.fields.get(&spec.field) else {
            return Err(format!(
                "field '{}' not present on items from '{}'",
                spec.field, spec.source
            ));
        };
        if spec.op.matches_value(fval, &spec.val)? {
            matched.push(item);
        }
    }

    match &spec.action {
        ForEachAction::List => Ok(ResolvedForEachPlan {
            matched_items: matched,
            skipped_protected: Vec::new(),
            bound_tools: Vec::new(),
        }),
        ForEachAction::Call { plugin, args } => {
            let mut skipped_protected = Vec::new();
            let mut bound_tools = Vec::new();
            let is_mutating = spec.safety != ToolSafetyClass::ReadOnly;

            for item in &matched {
                if is_mutating && item.protected_from_mutation {
                    skipped_protected.push(item.label.clone());
                    continue;
                }
                let id_val = if item.id_is_int {
                    if let Ok(u) = item.id.parse::<u64>() {
                        PluginValue::Uint(u)
                    } else {
                        let parsed = item.id.parse::<i64>().map_err(|_| {
                            format!("invalid integer id '{}' in '{}'", item.id, spec.source)
                        })?;
                        PluginValue::Int(parsed)
                    }
                } else {
                    PluginValue::Str(item.id.clone())
                };
                let tool = executor.bind_foreach_call(&spec.source, plugin, args, id_val)?;
                if is_mutating {
                    if let SysAdminTool::SetLinkState {
                        ref iface,
                        up: false,
                        ..
                    } = tool
                    {
                        if iface == "lo" {
                            skipped_protected.push(item.label.clone());
                            continue;
                        }
                    }
                }
                bound_tools.push((item.clone(), tool));
            }

            Ok(ResolvedForEachPlan {
                matched_items: matched,
                skipped_protected,
                bound_tools,
            })
        }
    }
}

/// Built-in core iterable source definitions (`processes`, `services`, `packages`, `net_interfaces`, `ble_bonds`, `scripts`).
pub fn builtin_iterable_sources() -> Vec<IterableSourceSpec> {
    vec![
        IterableSourceSpec {
            source_id: "processes".to_string(),
            id_field: "pid".to_string(),
            id_kind: IterableFieldKind::Int,
            fields: BTreeMap::from([
                ("age_sec".to_string(), IterableFieldKind::Int),
                ("name".to_string(), IterableFieldKind::Str),
                ("pid".to_string(), IterableFieldKind::Int),
                ("ppid".to_string(), IterableFieldKind::Int),
                ("rss_kib".to_string(), IterableFieldKind::Int),
                ("state".to_string(), IterableFieldKind::Str),
            ]),
        },
        IterableSourceSpec {
            source_id: "services".to_string(),
            id_field: "name".to_string(),
            id_kind: IterableFieldKind::Str,
            fields: BTreeMap::from([
                ("binary".to_string(), IterableFieldKind::Str),
                ("name".to_string(), IterableFieldKind::Str),
                ("port".to_string(), IterableFieldKind::Int),
                ("restart_count".to_string(), IterableFieldKind::Int),
                ("state".to_string(), IterableFieldKind::Str),
            ]),
        },
        IterableSourceSpec {
            source_id: "packages".to_string(),
            id_field: "name".to_string(),
            id_kind: IterableFieldKind::Str,
            fields: BTreeMap::from([
                ("installed_bytes".to_string(), IterableFieldKind::Int),
                ("name".to_string(), IterableFieldKind::Str),
                ("version".to_string(), IterableFieldKind::Str),
            ]),
        },
        IterableSourceSpec {
            source_id: "net_interfaces".to_string(),
            id_field: "name".to_string(),
            id_kind: IterableFieldKind::Str,
            fields: BTreeMap::from([
                ("mtu".to_string(), IterableFieldKind::Int),
                ("name".to_string(), IterableFieldKind::Str),
                ("up".to_string(), IterableFieldKind::Bool),
            ]),
        },
        IterableSourceSpec {
            source_id: "ble_bonds".to_string(),
            id_field: "bdaddr".to_string(),
            id_kind: IterableFieldKind::Str,
            fields: BTreeMap::from([
                ("addr_type".to_string(), IterableFieldKind::Str),
                ("bdaddr".to_string(), IterableFieldKind::Str),
                ("security".to_string(), IterableFieldKind::Str),
            ]),
        },
        IterableSourceSpec {
            source_id: "scripts".to_string(),
            id_field: "name".to_string(),
            id_kind: IterableFieldKind::Str,
            fields: BTreeMap::from([
                ("enabled".to_string(), IterableFieldKind::Bool),
                ("name".to_string(), IterableFieldKind::Str),
                ("trigger".to_string(), IterableFieldKind::Str),
            ]),
        },
    ]
}

pub fn builtin_iterable_source(source_id: &str) -> Option<IterableSourceSpec> {
    builtin_iterable_sources()
        .into_iter()
        .find(|s| s.source_id == source_id)
}

/// Built-in core consumer bindings mapping core tool names to `(source_id, param_name)`.
pub fn builtin_core_bind(plugin_name: &str) -> Option<IterableBindSpec> {
    let (source, param) = match plugin_name {
        "kill_process" => ("processes", "pid"),
        "control_service" | "read_service_logs" => ("services", "service"),
        "remove_package" => ("packages", "name"),
        "set_link_state" => ("net_interfaces", "iface"),
        "ble_unpair_device" | "ble_gatt_inspect" => ("ble_bonds", "bdaddr"),
        "run_script" => ("scripts", "script"),
        _ => return None,
    };
    Some(IterableBindSpec {
        source: source.to_string(),
        param: param.to_string(),
    })
}

/// Built-in safety class for a core `iterable_bind` consumer tool.
pub fn builtin_core_bind_safety(plugin_name: &str) -> Option<ToolSafetyClass> {
    match plugin_name {
        "read_service_logs" | "ble_gatt_inspect" => Some(ToolSafetyClass::ReadOnly),
        "control_service" | "set_link_state" | "run_script" => Some(ToolSafetyClass::Reversible),
        "kill_process" | "remove_package" | "ble_unpair_device" => {
            Some(ToolSafetyClass::Destructive)
        }
        _ => None,
    }
}

/// Resolve all active [`IterableSourceSpec`]s available for a candidate [`PluginSpec`] slice.
///
/// A source is active if either an inventory plugin in `candidates` advertises `iterable_source`,
/// or a consumer plugin in `candidates` advertises `iterable_bind` referencing a built-in or
/// candidate-provided source.
pub fn active_iterable_sources_for_candidates(candidates: &[PluginSpec]) -> Vec<IterableSourceSpec> {
    let mut map: BTreeMap<String, IterableSourceSpec> = BTreeMap::new();
    for spec in candidates {
        if let Some(ref src) = spec.iterable_source {
            map.insert(src.source_id.clone(), src.clone());
        }
    }
    for spec in candidates {
        if let Some(ref bind) = spec.iterable_bind {
            if !map.contains_key(&bind.source) {
                if let Some(builtin) = builtin_iterable_source(&bind.source) {
                    map.insert(builtin.source_id.clone(), builtin);
                }
            }
        }
    }
    map.into_values().collect()
}

/// Execute a validated [`ForEachSpec`] against any [`SyscallExecutor`].
pub fn execute_foreach_on_executor(
    executor: &dyn SyscallExecutor,
    spec: &ForEachSpec,
) -> Result<ToolOutput, String> {
    let plan = resolve_foreach_plan(executor, spec)?;
    let filter_desc = format!("{} {} '{}'", spec.field, spec.op.as_str(), spec.val);

    if spec.is_list() {
        let summary = if plan.matched_items.is_empty() {
            format!("0 item(s) in '{}' matched {filter_desc}", spec.source)
        } else {
            let labels: Vec<&str> = plan
                .matched_items
                .iter()
                .take(15)
                .map(|i| i.label.as_str())
                .collect();
            format!(
                "{} item(s) in '{}' matched {filter_desc}: {}",
                plan.matched_items.len(),
                spec.source,
                labels.join(", ")
            )
        };
        return Ok(ToolOutput::IterableItems {
            source: spec.source.clone(),
            summary,
            items: plan.matched_items,
        });
    }

    let skipped_note = if plan.skipped_protected.is_empty() {
        String::new()
    } else {
        format!(
            "; skipped {} protected [{}]",
            plan.skipped_protected.len(),
            plan.skipped_protected.join(", ")
        )
    };

    if plan.bound_tools.is_empty() {
        return Ok(ToolOutput::Mutated {
            summary: format!(
                "0 actionable item(s) in '{}' matched {filter_desc} (0 actions executed{skipped_note})",
                spec.source
            ),
        });
    }

    let mut applied_summaries = Vec::with_capacity(plan.bound_tools.len());
    for (item, bound_tool) in &plan.bound_tools {
        let res = executor.execute(bound_tool);
        if !res.ok {
            return Err(format!(
                "for_each {} failed on {}: {}",
                spec.action_name(),
                item.label,
                res.error.unwrap_or_else(|| "execution error".to_string())
            ));
        }
        applied_summaries.push(format!("{} -> {}", item.label, res.concise_summary()));
    }

    Ok(ToolOutput::Mutated {
        summary: format!(
            "executed {} on {} item(s) in '{}': {}{skipped_note}",
            spec.action_name(),
            applied_summaries.len(),
            spec.source,
            applied_summaries.join("; ")
        ),
    })
}

/// Capture a transactional [`StateSnapshot::Batch`] before executing a `Reversible` [`ForEachSpec`].
pub fn snapshot_foreach_on_executor(
    executor: &dyn SyscallExecutor,
    spec: &ForEachSpec,
) -> Result<Option<StateSnapshot>, String> {
    if spec.safety != ToolSafetyClass::Reversible || spec.is_list() {
        return Ok(None);
    }
    let plan = resolve_foreach_plan(executor, spec)?;
    let mut snapshots = Vec::new();
    for (_, bound_tool) in &plan.bound_tools {
        if let Some(snap) = executor.snapshot_before(bound_tool)? {
            snapshots.push(snap);
        }
    }
    if snapshots.is_empty() {
        Ok(None)
    } else {
        Ok(Some(StateSnapshot::Batch { snapshots }))
    }
}
