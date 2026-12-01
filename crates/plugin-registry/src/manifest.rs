//! Line-oriented `.plugin` manifest parser and hostile-input validator.

use std::collections::{BTreeMap, HashSet};

use abi_contract::{
    IterableBindSpec, IterableFieldKind, IterableSourceSpec, ParamType, PluginExecSpec,
    PluginParamSpec, PluginSource, PluginSpec, StringConstraint, ToolSafetyClass,
    FORBIDDEN_SHELL_BINARIES, MAX_BINARY_ARGS,
};

use crate::core_plugins::is_core_plugin_name;

/// Built-in Tier-0 `!` commands that external plugins MUST NOT shadow.
pub const RESERVED_TIER0_COMMANDS: &[&str] = &[
    "!help",
    "!?",
    "!ping",
    "!ps",
    "!mem",
    "!df",
    "!net",
    "!psi",
    "!kmsg",
    "!hw",
    "!gov",
    "!link",
    "!sysctl",
    "!kill",
    "!pkg",
    "!svc",
    "!logs",
    "!run",
    "!cat",
    "!write",
    "!wifi",
    "!gpio",
    "!i2c",
    "!ble",
    "!script",
    "!plugin",
    "!prove-noshell",
    "!chaos",
    "!auto",
    "!events",
    "!model",
    "!bench",
    "!history",
    "!clear",
    "!reboot",
    "!poweroff",
    "!each",
];

#[derive(Debug, Clone)]
enum ExecDirective {
    Argv {
        binary: String,
        args_template: Vec<String>,
    },
    Stdio {
        binary: String,
    },
    Script {
        script_path: String,
    },
}

/// Parse a declarative `.plugin` manifest (or JSON [`PluginSpec`]) into a validated [`PluginSpec`].
pub fn parse_plugin_manifest(
    raw: &str,
    package: &str,
    manifest_path: &str,
    sha256_verified: bool,
) -> Result<PluginSpec, String> {
    if package.trim().is_empty() || package.contains('\0') {
        return Err("owning package name must be non-empty".to_string());
    }
    if manifest_path.trim().is_empty() || manifest_path.contains('\0') {
        return Err("manifest path must be non-empty".to_string());
    }

    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("empty .plugin manifest".to_string());
    }

    if trimmed.starts_with('{') {
        let mut spec: PluginSpec = serde_json::from_str(trimmed)
            .map_err(|e| format!("invalid JSON plugin manifest: {e}"))?;
        spec.source = PluginSource::Package {
            package: package.to_string(),
            manifest_path: manifest_path.to_string(),
            sha256_verified,
        };
        validate_external_spec(&spec)?;
        return Ok(spec);
    }

    let mut name: Option<String> = None;
    let mut summary: Option<String> = None;
    let mut keywords: Vec<String> = Vec::new();
    let mut tier0_alias: Option<String> = None;
    let mut safety: Option<ToolSafetyClass> = None;
    let mut timeout_ms: Option<u64> = None;
    let mut params: Vec<PluginParamSpec> = Vec::new();
    let mut param_names: HashSet<String> = HashSet::new();
    let mut snapshot_files: Vec<String> = Vec::new();
    let mut probe_service: Option<String> = None;
    let mut exec_dir: Option<ExecDirective> = None;
    let mut iterable_source: Option<IterableSourceSpec> = None;
    let mut iterable_bind: Option<IterableBindSpec> = None;

    for (idx, raw_line) in raw.lines().enumerate() {
        let line_no = idx + 1;
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if !line.starts_with('@') {
            return Err(format!(
                "line {line_no}: expected '@' directive or '#' comment, got '{line}'"
            ));
        }

        let (directive, rest) = split_directive(line);
        match directive {
            "@plugin" => {
                if name.is_some() {
                    return Err(format!("line {line_no}: duplicate @plugin directive"));
                }
                validate_external_plugin_name(rest)
                    .map_err(|e| format!("line {line_no}: {e}"))?;
                name = Some(rest.to_string());
            }
            "@summary" => {
                if summary.is_some() {
                    return Err(format!("line {line_no}: duplicate @summary directive"));
                }
                validate_summary(rest).map_err(|e| format!("line {line_no}: {e}"))?;
                summary = Some(rest.to_string());
            }
            "@keywords" => {
                if rest.is_empty() {
                    return Err(format!("line {line_no}: @keywords requires at least one keyword"));
                }
                for tok in rest.split(|c: char| c == ',' || c.is_whitespace()) {
                    let kw = tok.trim().to_ascii_lowercase();
                    if !kw.is_empty() && !keywords.contains(&kw) {
                        keywords.push(kw);
                    }
                }
            }
            "@tier0" => {
                if tier0_alias.is_some() {
                    return Err(format!("line {line_no}: duplicate @tier0 directive"));
                }
                validate_tier0_alias(rest).map_err(|e| format!("line {line_no}: {e}"))?;
                tier0_alias = Some(rest.to_string());
            }
            "@safety" => {
                if safety.is_some() {
                    return Err(format!("line {line_no}: duplicate @safety directive"));
                }
                let parsed = match rest {
                    "read_only" => ToolSafetyClass::ReadOnly,
                    "reversible" => ToolSafetyClass::Reversible,
                    "destructive" => ToolSafetyClass::Destructive,
                    other => {
                        return Err(format!(
                            "line {line_no}: invalid @safety '{other}' (expected read_only, reversible, or destructive)"
                        ));
                    }
                };
                safety = Some(parsed);
            }
            "@timeout_ms" => {
                if timeout_ms.is_some() {
                    return Err(format!("line {line_no}: duplicate @timeout_ms directive"));
                }
                let ms: u64 = rest
                    .parse()
                    .map_err(|_| format!("line {line_no}: invalid @timeout_ms '{rest}'"))?;
                if !(500..=15_000).contains(&ms) {
                    return Err(format!(
                        "line {line_no}: @timeout_ms {ms} out of bounds (500..=15000)"
                    ));
                }
                timeout_ms = Some(ms);
            }
            "@param" => {
                let param_spec =
                    parse_param_directive(rest).map_err(|e| format!("line {line_no}: {e}"))?;
                if !param_names.insert(param_spec.name.clone()) {
                    return Err(format!(
                        "line {line_no}: duplicate @param '{}'",
                        param_spec.name
                    ));
                }
                params.push(param_spec);
            }
            "@snapshot_file" => {
                if snapshot_files.len() >= 8 {
                    return Err(format!(
                        "line {line_no}: too many @snapshot_file directives (max 8)"
                    ));
                }
                StringConstraint::ManagedFilePath
                    .validate_str(rest)
                    .map_err(|e| format!("line {line_no}: invalid @snapshot_file: {e}"))?;
                snapshot_files.push(rest.to_string());
            }
            "@probe_service" => {
                if probe_service.is_some() {
                    return Err(format!("line {line_no}: duplicate @probe_service directive"));
                }
                StringConstraint::Identifier {
                    max_len: 32,
                    allow_dot_plus: false,
                    exclude_shells: true,
                    require_alpha_start: true,
                }
                .validate_str(rest)
                .map_err(|e| format!("line {line_no}: invalid @probe_service: {e}"))?;
                probe_service = Some(rest.to_string());
            }
            "@exec" => {
                if exec_dir.is_some() {
                    return Err(format!("line {line_no}: duplicate @exec directive"));
                }
                exec_dir =
                    Some(parse_exec_directive(rest).map_err(|e| format!("line {line_no}: {e}"))?);
            }
            "@iterable_source" => {
                if iterable_source.is_some() {
                    return Err(format!(
                        "line {line_no}: duplicate @iterable_source directive"
                    ));
                }
                iterable_source = Some(
                    parse_iterable_source_directive(rest)
                        .map_err(|e| format!("line {line_no}: {e}"))?,
                );
            }
            "@iterable_bind" => {
                if iterable_bind.is_some() {
                    return Err(format!(
                        "line {line_no}: duplicate @iterable_bind directive"
                    ));
                }
                iterable_bind = Some(
                    parse_iterable_bind_directive(rest)
                        .map_err(|e| format!("line {line_no}: {e}"))?,
                );
            }
            other => {
                return Err(format!("line {line_no}: unknown directive '{other}'"));
            }
        }
    }

    let name = name.ok_or_else(|| "missing required @plugin directive".to_string())?;
    let summary = summary.ok_or_else(|| "missing required @summary directive".to_string())?;
    let safety = safety.ok_or_else(|| "missing required @safety directive".to_string())?;
    let exec_dir = exec_dir.ok_or_else(|| "missing required @exec directive".to_string())?;

    let exec = match exec_dir {
        ExecDirective::Argv {
            binary,
            args_template,
        } => PluginExecSpec::Argv {
            binary,
            args_template,
            snapshot_files,
            probe_service,
        },
        ExecDirective::Stdio { binary } => PluginExecSpec::Stdio {
            binary,
            snapshot_files,
            probe_service,
        },
        ExecDirective::Script { script_path } => {
            if !snapshot_files.is_empty() || probe_service.is_some() {
                return Err(
                    "@snapshot_file and @probe_service are only supported for argv/stdio plugins"
                        .to_string(),
                );
            }
            PluginExecSpec::Script { script_path }
        }
    };

    let spec = PluginSpec {
        name,
        summary,
        keywords,
        safety,
        params,
        tier0_alias,
        timeout_ms: timeout_ms.unwrap_or(5_000),
        enabled: true,
        source: PluginSource::Package {
            package: package.to_string(),
            manifest_path: manifest_path.to_string(),
            sha256_verified,
        },
        exec,
        iterable_source,
        iterable_bind,
    };

    validate_external_spec(&spec)?;
    Ok(spec)
}

/// Validate all security and structural invariants for an external [`PluginSpec`].
pub(crate) fn validate_external_spec(spec: &PluginSpec) -> Result<(), String> {
    validate_external_plugin_name(&spec.name)?;
    validate_summary(&spec.summary)?;
    if let Some(ref alias) = spec.tier0_alias {
        validate_tier0_alias(alias)?;
    }
    if !(500..=15_000).contains(&spec.timeout_ms) {
        return Err(format!(
            "timeout_ms {} out of bounds (500..=15000)",
            spec.timeout_ms
        ));
    }
    let mut seen = HashSet::new();
    for p in &spec.params {
        validate_param_name(&p.name)?;
        if !seen.insert(p.name.as_str()) {
            return Err(format!("duplicate parameter '{}'", p.name));
        }
        validate_param_type(&p.ty)?;
    }

    match &spec.exec {
        PluginExecSpec::CoreInProcess => {
            return Err("external plugin cannot use CoreInProcess execution mode".to_string());
        }
        PluginExecSpec::Argv {
            binary,
            args_template,
            snapshot_files,
            probe_service,
        } => {
            validate_exec_binary(binary)?;
            validate_snapshot_and_probe(snapshot_files, probe_service.as_deref())?;
            for arg in args_template {
                validate_exec_arg_template(arg, &seen)?;
            }
        }
        PluginExecSpec::Stdio {
            binary,
            snapshot_files,
            probe_service,
        } => {
            validate_exec_binary(binary)?;
            validate_snapshot_and_probe(snapshot_files, probe_service.as_deref())?;
        }
        PluginExecSpec::Script { script_path } => {
            validate_exec_script_path(script_path)?;
        }
    }
    if let Some(ref src) = spec.iterable_source {
        if spec.safety != ToolSafetyClass::ReadOnly {
            return Err("@iterable_source plugin must have read_only safety".to_string());
        }
        validate_param_name(&src.source_id)?;
        validate_param_name(&src.id_field)?;
        if src.fields.is_empty() || !src.fields.contains_key(&src.id_field) {
            return Err(format!(
                "@iterable_source '{}' must include id_field '{}' in fields",
                src.source_id, src.id_field
            ));
        }
        for fname in src.fields.keys() {
            validate_param_name(fname)?;
        }
    }
    if let Some(ref bind) = spec.iterable_bind {
        validate_param_name(&bind.source)?;
        if !seen.contains(bind.param.as_str()) {
            return Err(format!(
                "@iterable_bind parameter '{}' must exist in @param declarations",
                bind.param
            ));
        }
    }
    Ok(())
}

fn parse_iterable_source_directive(rest: &str) -> Result<IterableSourceSpec, String> {
    let toks: Vec<&str> = rest.split_whitespace().collect();
    if toks.len() < 2 {
        return Err(
            "@iterable_source expects: <source_id> <id_field>:<str|int|bool> [field:<str|int|bool> ...]"
                .to_string(),
        );
    }
    let source_id = toks[0].trim().to_string();
    validate_param_name(&source_id)?;
    let (id_field, id_kind) = parse_typed_field(toks[1])?;
    let mut fields = BTreeMap::new();
    fields.insert(id_field.clone(), id_kind);
    for raw_f in &toks[2..] {
        let (fname, fkind) = parse_typed_field(raw_f)?;
        fields.insert(fname, fkind);
    }
    Ok(IterableSourceSpec {
        source_id,
        id_field,
        id_kind,
        fields,
    })
}

fn parse_typed_field(tok: &str) -> Result<(String, IterableFieldKind), String> {
    let (fname, fty) = tok
        .split_once(':')
        .ok_or_else(|| format!("expected '<field>:<str|int|bool>', got '{tok}'"))?;
    validate_param_name(fname)?;
    let kind = IterableFieldKind::from_str_name(fty)?;
    Ok((fname.to_string(), kind))
}

fn parse_iterable_bind_directive(rest: &str) -> Result<IterableBindSpec, String> {
    let toks: Vec<&str> = rest.split_whitespace().collect();
    if toks.len() != 2 {
        return Err("@iterable_bind expects: <source_id> <param_name>".to_string());
    }
    validate_param_name(toks[0])?;
    validate_param_name(toks[1])?;
    Ok(IterableBindSpec {
        source: toks[0].to_string(),
        param: toks[1].to_string(),
    })
}

fn split_directive(line: &str) -> (&str, &str) {
    match line.split_once(char::is_whitespace) {
        Some((dir, rest)) => (dir, rest.trim()),
        None => (line, ""),
    }
}

fn validate_external_plugin_name(name: &str) -> Result<(), String> {
    if name.len() < 2 || name.len() > 32 {
        return Err(format!(
            "plugin name '{name}' must be 2..=32 characters matching [a-z][a-z0-9_]{{1,31}}"
        ));
    }
    let bytes = name.as_bytes();
    if !bytes[0].is_ascii_lowercase()
        || !bytes
            .iter()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'_')
    {
        return Err(format!(
            "plugin name '{name}' must match [a-z][a-z0-9_]{{1,31}}"
        ));
    }
    if matches!(name, "reply" | "for_each" | "list") {
        return Err(format!("plugin name '{name}' is reserved"));
    }
    if FORBIDDEN_SHELL_BINARIES
        .iter()
        .any(|sh| name.eq_ignore_ascii_case(sh))
    {
        return Err(format!("plugin name '{name}' uses a forbidden shell name"));
    }
    if is_core_plugin_name(name) {
        return Err(format!(
            "plugin name '{name}' cannot shadow a built-in core plugin"
        ));
    }
    Ok(())
}

fn validate_summary(summary: &str) -> Result<(), String> {
    if summary.is_empty() || summary.len() > 96 {
        return Err(format!(
            "@summary length {} must be 1..=96 characters",
            summary.len()
        ));
    }
    if summary.bytes().any(|b| !(0x20..=0x7E).contains(&b)) {
        return Err("@summary must contain printable ASCII characters only".to_string());
    }
    Ok(())
}

fn validate_tier0_alias(alias: &str) -> Result<(), String> {
    let Some(body) = alias.strip_prefix('!') else {
        return Err(format!("@tier0 alias '{alias}' must start with '!'"));
    };
    if body.is_empty() || body.len() > 24 {
        return Err(format!(
            "@tier0 alias '{alias}' must have 1..=24 characters after '!'"
        ));
    }
    if !body
        .bytes()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-')
    {
        return Err(format!(
            "@tier0 alias '{alias}' must match ![a-z0-9_-]{{1,24}}"
        ));
    }
    if RESERVED_TIER0_COMMANDS.contains(&alias) {
        return Err(format!(
            "@tier0 alias '{alias}' collides with built-in Tier-0 command"
        ));
    }
    Ok(())
}

fn validate_param_name(name: &str) -> Result<(), String> {
    if name.is_empty() || name.len() > 32 {
        return Err(format!("parameter name '{name}' must be 1..=32 chars"));
    }
    let bytes = name.as_bytes();
    if !bytes[0].is_ascii_lowercase()
        || !bytes
            .iter()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'_')
    {
        return Err(format!(
            "parameter name '{name}' must match [a-z][a-z0-9_]{{0,31}}"
        ));
    }
    Ok(())
}

fn validate_param_type(ty: &ParamType) -> Result<(), String> {
    match ty {
        ParamType::Uint { min, max } => {
            if min > max {
                return Err(format!("invalid uint bounds {min}..{max} (min > max)"));
            }
        }
        ParamType::Int { min, max } => {
            if min > max {
                return Err(format!("invalid int bounds {min}..{max} (min > max)"));
            }
        }
        ParamType::Bool => {}
        ParamType::Enum { values } => {
            if values.is_empty() {
                return Err("enum parameter must have at least one value".to_string());
            }
        }
        ParamType::Str { constraint } => validate_string_constraint(constraint)?,
        ParamType::StrList { max_items, item } => {
            if *max_items == 0 || (*max_items as usize) > MAX_BINARY_ARGS {
                return Err(format!(
                    "list max_items {max_items} out of bounds (1..={MAX_BINARY_ARGS})"
                ));
            }
            validate_string_constraint(item)?;
        }
    }
    Ok(())
}

fn validate_string_constraint(c: &StringConstraint) -> Result<(), String> {
    match c {
        StringConstraint::Identifier { max_len, .. } if *max_len == 0 => {
            Err("ident max_len must be >= 1".to_string())
        }
        StringConstraint::PrintableAscii { min_len, max_len }
            if (*min_len as u16) > *max_len || *max_len == 0 =>
        {
            Err(format!("invalid str bounds {min_len}..{max_len}"))
        }
        StringConstraint::SafeToken { max_len } if *max_len == 0 => {
            Err("token max_len must be >= 1".to_string())
        }
        StringConstraint::HexBytes {
            min_bytes,
            max_bytes,
        } if (*min_bytes as u16) > *max_bytes || *max_bytes == 0 => {
            Err(format!("invalid hex_bytes bounds {min_bytes}..{max_bytes}"))
        }
        _ => Ok(()),
    }
}

fn parse_param_directive(rest: &str) -> Result<PluginParamSpec, String> {
    let (lhs, rhs_raw) = rest
        .split_once(':')
        .ok_or_else(|| format!("expected '<name>[?]: <type>' in @param '{rest}'"))?;
    let lhs = lhs.trim();
    let (name, required) = match lhs.strip_suffix('?') {
        Some(n) => (n.trim(), false),
        None => (lhs, true),
    };
    validate_param_name(name)?;

    let rhs = rhs_raw.trim();
    if rhs.is_empty() {
        return Err(format!("missing type specification for @param '{name}'"));
    }

    let (type_str, after_type) = take_type_expr(rhs)?;
    let ty = parse_type_spec(type_str)?;
    validate_param_type(&ty)?;

    let mut rem = after_type.trim_start();
    if let Some(after_eq) = rem.strip_prefix('=') {
        let def_src = after_eq.trim_start();
        if def_src.is_empty() {
            return Err(format!("expected default value after '=' in @param '{name}'"));
        }
        let (_, after_def) = take_default_value(def_src)?;
        rem = after_def.trim_start();
    }

    let description = if rem.is_empty() {
        String::new()
    } else if rem.starts_with('"') {
        let (desc, trailing) = parse_quoted_description(rem)?;
        if !trailing.trim().is_empty() {
            return Err(format!(
                "unexpected trailing tokens after description in @param '{name}': '{trailing}'"
            ));
        }
        desc
    } else {
        return Err(format!(
            "expected quoted description or end of line in @param '{name}', got '{rem}'"
        ));
    };

    Ok(PluginParamSpec {
        name: name.to_string(),
        ty,
        required,
        description,
    })
}

fn take_type_expr(s: &str) -> Result<(&str, &str), String> {
    let mut depth = 0usize;
    let mut end = s.len();
    for (i, ch) in s.char_indices() {
        match ch {
            '[' => depth += 1,
            ']' => {
                if depth == 0 {
                    return Err(format!("unexpected ']' in type expression '{s}'"));
                }
                depth -= 1;
            }
            '=' if depth == 0 => {
                end = i;
                break;
            }
            c if c.is_whitespace() && depth == 0 => {
                end = i;
                break;
            }
            _ => {}
        }
    }
    if depth != 0 {
        return Err(format!("unclosed '[' in type expression '{s}'"));
    }
    Ok((&s[..end], &s[end..]))
}

fn take_default_value(s: &str) -> Result<(&str, &str), String> {
    if s.starts_with('"') {
        let mut escaped = false;
        for (i, ch) in s.char_indices().skip(1) {
            if escaped {
                escaped = false;
                continue;
            }
            if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                return Ok((&s[..=i], &s[i + 1..]));
            }
        }
        Err("unterminated quoted default value".to_string())
    } else {
        let end = s.find(char::is_whitespace).unwrap_or(s.len());
        Ok((&s[..end], &s[end..]))
    }
}

fn parse_quoted_description(s: &str) -> Result<(String, &str), String> {
    let mut out = String::new();
    let mut escaped = false;
    for (i, ch) in s.char_indices().skip(1) {
        if escaped {
            match ch {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                'n' => out.push('\n'),
                't' => out.push('\t'),
                other => out.push(other),
            }
            escaped = false;
            continue;
        }
        if ch == '\\' {
            escaped = true;
        } else if ch == '"' {
            return Ok((out, &s[i + 1..]));
        } else {
            out.push(ch);
        }
    }
    Err("unterminated description string".to_string())
}

fn parse_type_spec(spec: &str) -> Result<ParamType, String> {
    match spec {
        "u8" => return Ok(ParamType::Uint { min: 0, max: 255 }),
        "u16" => return Ok(ParamType::Uint { min: 0, max: 65_535 }),
        "u32" => {
            return Ok(ParamType::Uint {
                min: 0,
                max: u32::MAX as u64,
            })
        }
        "u64" => {
            return Ok(ParamType::Uint {
                min: 0,
                max: u64::MAX,
            })
        }
        "i8" => {
            return Ok(ParamType::Int {
                min: i8::MIN as i64,
                max: i8::MAX as i64,
            })
        }
        "i16" => {
            return Ok(ParamType::Int {
                min: i16::MIN as i64,
                max: i16::MAX as i64,
            })
        }
        "i32" => {
            return Ok(ParamType::Int {
                min: i32::MIN as i64,
                max: i32::MAX as i64,
            })
        }
        "i64" => {
            return Ok(ParamType::Int {
                min: i64::MIN,
                max: i64::MAX,
            })
        }
        "bool" => return Ok(ParamType::Bool),
        "bdaddr" => {
            return Ok(ParamType::Str {
                constraint: StringConstraint::BleAddress,
            })
        }
        "ble_uuid" => {
            return Ok(ParamType::Str {
                constraint: StringConstraint::BleUuid,
            })
        }
        "gatt_target" => {
            return Ok(ParamType::Str {
                constraint: StringConstraint::BleGattTarget,
            })
        }
        "ble_ad_ltv_hex" => {
            return Ok(ParamType::Str {
                constraint: StringConstraint::BleAdLtvHex { allow_empty: false },
            })
        }
        "ble_scan_rsp_hex" => {
            return Ok(ParamType::Str {
                constraint: StringConstraint::BleAdLtvHex { allow_empty: true },
            })
        }
        "ident" => {
            return Ok(ParamType::Str {
                constraint: StringConstraint::Identifier {
                    max_len: 32,
                    allow_dot_plus: false,
                    exclude_shells: false,
                    require_alpha_start: false,
                },
            })
        }
        "iface" => {
            return Ok(ParamType::Str {
                constraint: StringConstraint::InterfaceName,
            })
        }
        "sysctl_key" => {
            return Ok(ParamType::Str {
                constraint: StringConstraint::SysctlKey,
            })
        }
        "mount_path" => {
            return Ok(ParamType::Str {
                constraint: StringConstraint::MountPath,
            })
        }
        "managed_path" => {
            return Ok(ParamType::Str {
                constraint: StringConstraint::ManagedFilePath,
            })
        }
        "script" => {
            return Ok(ParamType::Str {
                constraint: StringConstraint::ScriptTarget,
            })
        }
        "str" | "ascii" => {
            return Ok(ParamType::Str {
                constraint: StringConstraint::PrintableAscii {
                    min_len: 1,
                    max_len: 256,
                },
            })
        }
        "token" => {
            return Ok(ParamType::Str {
                constraint: StringConstraint::SafeToken { max_len: 256 },
            })
        }
        _ => {}
    }

    let Some((base, inner)) = split_bracket_type(spec) else {
        return Err(format!("unknown parameter type '{spec}'"));
    };

    match base {
        "uint" | "u64" => {
            let (min, max) = parse_u64_range(inner)?;
            Ok(ParamType::Uint { min, max })
        }
        "int" | "i64" => {
            let (min, max) = parse_i64_range(inner)?;
            Ok(ParamType::Int { min, max })
        }
        "hex" | "hex_bytes" => {
            let (min, max) = parse_u64_range(inner)?;
            let min_bytes = u8::try_from(min)
                .map_err(|_| format!("hex min_bytes {min} exceeds u8::MAX in '{spec}'"))?;
            let max_bytes = u16::try_from(max)
                .map_err(|_| format!("hex max_bytes {max} exceeds u16::MAX in '{spec}'"))?;
            if (min_bytes as u16) > max_bytes || max_bytes == 0 {
                return Err(format!("invalid hex_bytes range {min}..{max} in '{spec}'"));
            }
            Ok(ParamType::Str {
                constraint: StringConstraint::HexBytes {
                    min_bytes,
                    max_bytes,
                },
            })
        }
        "enum" => {
            let mut values = Vec::new();
            for part in inner.split('|') {
                let v = part.trim();
                if v.is_empty() {
                    return Err(format!("empty variant in enum '{spec}'"));
                }
                if !values.iter().any(|existing| existing == v) {
                    values.push(v.to_string());
                }
            }
            if values.is_empty() {
                return Err(format!("enum '{spec}' requires at least one variant"));
            }
            Ok(ParamType::Enum { values })
        }
        "ident" => Ok(ParamType::Str {
            constraint: parse_ident_constraint(inner)?,
        }),
        "str" | "ascii" => {
            let (min, max) = parse_u64_range(inner)?;
            let min_len = u8::try_from(min)
                .map_err(|_| format!("string min_len {min} exceeds u8::MAX in '{spec}'"))?;
            let max_len = u16::try_from(max)
                .map_err(|_| format!("string max_len {max} exceeds u16::MAX in '{spec}'"))?;
            if (min_len as u16) > max_len || max_len == 0 {
                return Err(format!("invalid string length range {min}..{max} in '{spec}'"));
            }
            Ok(ParamType::Str {
                constraint: StringConstraint::PrintableAscii { min_len, max_len },
            })
        }
        "token" => {
            let max_len = parse_max_u16(inner, spec)?;
            if max_len == 0 {
                return Err(format!("token max_len must be >= 1 in '{spec}'"));
            }
            Ok(ParamType::Str {
                constraint: StringConstraint::SafeToken { max_len },
            })
        }
        "list" => parse_list_type(inner, spec),
        _ => Err(format!("unknown parameter type '{spec}'")),
    }
}

fn split_bracket_type(spec: &str) -> Option<(&str, &str)> {
    let open = spec.find('[')?;
    if !spec.ends_with(']') {
        return None;
    }
    Some((spec[..open].trim(), spec[open + 1..spec.len() - 1].trim()))
}

fn parse_u64_range(inner: &str) -> Result<(u64, u64), String> {
    let (a, b) = if let Some((l, r)) = inner.split_once("..=") {
        (l, r)
    } else if let Some((l, r)) = inner.split_once("..") {
        (l, r)
    } else {
        return Err(format!("expected 'min..max' range, got '{inner}'"));
    };
    let min: u64 = a
        .trim()
        .parse()
        .map_err(|_| format!("invalid range lower bound '{a}'"))?;
    let max: u64 = b
        .trim()
        .parse()
        .map_err(|_| format!("invalid range upper bound '{b}'"))?;
    if min > max {
        return Err(format!("range min {min} exceeds max {max}"));
    }
    Ok((min, max))
}

fn parse_i64_range(inner: &str) -> Result<(i64, i64), String> {
    let (a, b) = if let Some((l, r)) = inner.split_once("..=") {
        (l, r)
    } else if let Some((l, r)) = inner.split_once("..") {
        (l, r)
    } else {
        return Err(format!("expected 'min..max' range, got '{inner}'"));
    };
    let min: i64 = a
        .trim()
        .parse()
        .map_err(|_| format!("invalid signed range lower bound '{a}'"))?;
    let max: i64 = b
        .trim()
        .parse()
        .map_err(|_| format!("invalid signed range upper bound '{b}'"))?;
    if min > max {
        return Err(format!("signed range min {min} exceeds max {max}"));
    }
    Ok((min, max))
}

fn parse_ident_constraint(inner: &str) -> Result<StringConstraint, String> {
    let mut max_len: u8 = 32;
    let mut allow_dot_plus = false;
    let mut exclude_shells = false;
    for raw_opt in inner.split(',') {
        let opt = raw_opt.trim();
        if opt.is_empty() {
            continue;
        }
        if let Some(val) = opt.strip_prefix("max=") {
            let n: u8 = val
                .trim()
                .parse()
                .map_err(|_| format!("invalid ident max length '{val}'"))?;
            if n == 0 {
                return Err("ident max length must be >= 1".to_string());
            }
            max_len = n;
        } else if opt == "dot_plus" {
            allow_dot_plus = true;
        } else if opt == "no_shell" {
            exclude_shells = true;
        } else {
            return Err(format!("unknown ident option '{opt}'"));
        }
    }
    Ok(StringConstraint::Identifier {
        max_len,
        allow_dot_plus,
        exclude_shells,
        require_alpha_start: false,
    })
}

fn parse_max_u16(inner: &str, full: &str) -> Result<u16, String> {
    let num_s = inner.strip_prefix("max=").unwrap_or(inner).trim();
    num_s
        .parse::<u16>()
        .map_err(|_| format!("invalid max length in '{full}'"))
}

fn parse_list_type(inner: &str, full: &str) -> Result<ParamType, String> {
    // Split top-level commas (so nested ident[max=32,no_shell] works too).
    let mut parts = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (i, ch) in inner.char_indices() {
        match ch {
            '[' => depth += 1,
            ']' => {
                if depth == 0 {
                    return Err(format!("unexpected ']' in '{full}'"));
                }
                depth -= 1;
            }
            ',' if depth == 0 => {
                parts.push(inner[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    parts.push(inner[start..].trim());
    if parts.is_empty() || parts[0].is_empty() {
        return Err(format!("expected item type in '{full}'"));
    }

    let item_ty = parse_type_spec(parts[0])?;
    let item = match item_ty {
        ParamType::Str { constraint } => constraint,
        _ => return Err(format!("list item type must be a string type in '{full}'")),
    };

    let mut max_items: u8 = MAX_BINARY_ARGS as u8;
    for opt in &parts[1..] {
        if let Some(val) = opt.strip_prefix("max=") {
            let n: u8 = val
                .trim()
                .parse()
                .map_err(|_| format!("invalid list max '{val}' in '{full}'"))?;
            if n == 0 || (n as usize) > MAX_BINARY_ARGS {
                return Err(format!(
                    "list max={n} out of bounds (1..={MAX_BINARY_ARGS}) in '{full}'"
                ));
            }
            max_items = n;
        } else if !opt.is_empty() {
            return Err(format!("unknown list option '{opt}' in '{full}'"));
        }
    }

    Ok(ParamType::StrList { max_items, item })
}

fn parse_exec_directive(rest: &str) -> Result<ExecDirective, String> {
    let tokens: Vec<&str> = rest.split_whitespace().collect();
    let Some((&mode, args)) = tokens.split_first() else {
        return Err("missing @exec mode (argv, stdio, or script)".to_string());
    };
    match mode {
        "argv" => {
            let Some((&binary, arg_templates)) = args.split_first() else {
                return Err("@exec argv requires <binary>".to_string());
            };
            validate_exec_binary(binary)?;
            Ok(ExecDirective::Argv {
                binary: binary.to_string(),
                args_template: arg_templates.iter().map(|s| (*s).to_string()).collect(),
            })
        }
        "stdio" => {
            if args.len() != 1 {
                return Err("@exec stdio requires exactly <binary>".to_string());
            }
            validate_exec_binary(args[0])?;
            Ok(ExecDirective::Stdio {
                binary: args[0].to_string(),
            })
        }
        "script" => {
            if args.len() != 1 {
                return Err("@exec script requires exactly <script_path>".to_string());
            }
            validate_exec_script_path(args[0])?;
            Ok(ExecDirective::Script {
                script_path: args[0].to_string(),
            })
        }
        other => Err(format!(
            "invalid @exec mode '{other}' (expected argv, stdio, or script)"
        )),
    }
}

fn validate_exec_binary(binary: &str) -> Result<(), String> {
    if binary.is_empty()
        || binary.len() > 256
        || binary.contains('\0')
        || binary.contains("..")
        || !binary.bytes().all(|b| {
            b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b'+' | b'/')
        })
    {
        return Err(format!("invalid @exec binary '{binary}'"));
    }
    let basename = binary.rsplit('/').next().unwrap_or(binary);
    if basename.is_empty()
        || basename.starts_with('.')
        || basename.starts_with('-')
        || FORBIDDEN_SHELL_BINARIES
            .iter()
            .any(|sh| basename.eq_ignore_ascii_case(sh))
    {
        return Err(format!("forbidden shell or invalid binary '{binary}'"));
    }
    Ok(())
}

fn validate_exec_script_path(script_path: &str) -> Result<(), String> {
    if !script_path.ends_with(".svc0") || script_path.contains("..") || script_path.contains('\0') {
        return Err(format!(
            "invalid @exec script path '{script_path}' (must end with .svc0 without '..')"
        ));
    }
    StringConstraint::ScriptTarget
        .validate_str(script_path)
        .map_err(|e| format!("invalid @exec script path: {e}"))
}

fn validate_exec_arg_template(arg: &str, declared_params: &HashSet<&str>) -> Result<(), String> {
    if arg.is_empty() || arg.len() > 512 || arg.contains('\0') || arg.contains("..") {
        return Err(format!("invalid or unsafe @exec argument template '{arg}'"));
    }
    let stripped_bin = arg.strip_prefix("/bin/").or_else(|| arg.strip_prefix("/usr/bin/"));
    if stripped_bin.is_some_and(|name| {
        FORBIDDEN_SHELL_BINARIES
            .iter()
            .any(|sh| name.eq_ignore_ascii_case(sh))
    }) {
        return Err(format!("forbidden shell path in @exec argument '{arg}'"));
    }
    let mut search = arg;
    while let Some(idx) = search.find("${") {
        let after = &search[idx + 2..];
        let Some(end) = after.find('}') else {
            return Err(format!("unclosed '${{' placeholder in @exec argument '{arg}'"));
        };
        let param = &after[..end];
        if !declared_params.contains(param) {
            return Err(format!(
                "@exec argument '{arg}' references undeclared parameter '{param}'"
            ));
        }
        search = &after[end + 1..];
    }
    Ok(())
}

fn validate_snapshot_and_probe(
    snapshot_files: &[String],
    probe_service: Option<&str>,
) -> Result<(), String> {
    for f in snapshot_files {
        StringConstraint::ManagedFilePath
            .validate_str(f)
            .map_err(|e| format!("invalid snapshot_file '{f}': {e}"))?;
    }
    if let Some(svc) = probe_service {
        StringConstraint::Identifier {
            max_len: 32,
            allow_dot_plus: false,
            exclude_shells: true,
            require_alpha_start: true,
        }
        .validate_str(svc)
        .map_err(|e| format!("invalid probe_service '{svc}': {e}"))?;
    }
    Ok(())
}
