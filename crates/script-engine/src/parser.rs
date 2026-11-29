//! Pure-Rust `.svc0` lexer, heredoc block reader, `@` directive parser, and `${var}` expander.

use std::collections::BTreeMap;

use abi_contract::PsiResource;
use sha2::{Digest, Sha256};

use crate::ast::{
    BleSensorMetric, ConfirmPolicy, GpioEdge, OnErrorPolicy, ParamSpec, ParsedScript, ReplyPolicy,
    ScriptStmt, ThresholdOp, TriggerSpec, WhenPredicate, DEFAULT_COOLDOWN_MS, MAX_SCRIPT_BYTES,
    MAX_SLEEP_MS, MAX_WHEN_DEPTH, MIN_COOLDOWN_MS,
};

#[derive(Debug, Clone)]
struct LogicalLine {
    line_no: usize,
    text: String,
    heredoc: Option<String>,
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(out, "{b:02x}");
    }
    out
}

pub fn is_valid_var_name(name: &str) -> bool {
    if name.is_empty() || name.len() > 32 {
        return false;
    }
    let first = name.as_bytes()[0];
    if !(first.is_ascii_alphabetic() || first == b'_') {
        return false;
    }
    name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

/// Safely expand strict braced `${var}` placeholders, stripping `\r`, `\n`, and `\0` from
/// substituted values so parameter values can never inject extra script statements.
pub fn expand_vars(
    template: &str,
    vars: &BTreeMap<String, String>,
    line_no: usize,
) -> Result<String, String> {
    let mut out = String::with_capacity(template.len());
    let mut chars = template.char_indices().peekable();

    while let Some((idx, ch)) = chars.next() {
        if ch == '$' && chars.peek().is_some_and(|&(_, next_ch)| next_ch == '{') {
            let _ = chars.next(); // consume '{'
            let start = idx + 2;
            let mut end = None;
            for (j, c) in chars.by_ref() {
                if c == '}' {
                    end = Some(j);
                    break;
                }
            }
            let Some(close_idx) = end else {
                return Err(format!(
                    "line {line_no}: unclosed '${{...}}' variable interpolation"
                ));
            };
            let var_name = template[start..close_idx].trim();
            if !is_valid_var_name(var_name) {
                return Err(format!(
                    "line {line_no}: invalid variable identifier '${{{var_name}}}' (only ${{name}} is allowed; subshells are banned)"
                ));
            }
            let Some(val) = vars.get(var_name) else {
                return Err(format!(
                    "line {line_no}: unbound variable '${{{var_name}}}'"
                ));
            };
            for vc in val.chars() {
                if !matches!(vc, '\0' | '\r' | '\n') {
                    out.push(vc);
                }
            }
        } else if ch == '$' && chars.peek().is_some_and(|&(_, next_ch)| next_ch == '(') {
            return Err(format!(
                "line {line_no}: '$(...)' command substitution is forbidden in zero-shell .svc0 scripts"
            ));
        } else {
            out.push(ch);
        }
    }

    Ok(out)
}

/// Expand `${var}` inside a multi-line heredoc body while preserving the template's own newlines
/// (sanitizing injected newlines inside variable values to spaces).
pub fn expand_multiline_vars(
    template: &str,
    vars: &BTreeMap<String, String>,
    line_no: usize,
) -> Result<String, String> {
    let mut out = String::with_capacity(template.len());
    for (offset, raw_line) in template.split('\n').enumerate() {
        if offset > 0 {
            out.push('\n');
        }
        out.push_str(&expand_vars(raw_line, vars, line_no + offset)?);
    }
    Ok(out)
}

/// Parse a `.svc0` UTF-8 script into a validated [`ParsedScript`] AST.
pub fn parse_script(source: &str) -> Result<ParsedScript, String> {
    if source.len() > MAX_SCRIPT_BYTES {
        return Err(format!(
            "script size ({} bytes) exceeds 16 KiB limit",
            source.len()
        ));
    }
    if source.contains('\0') {
        return Err("script contains forbidden NUL bytes".to_string());
    }

    let source_sha256 = sha256_hex(source.as_bytes());
    let description = extract_leading_description(source);
    let logical_lines = lex_logical_lines(source)?;

    let mut params: Vec<ParamSpec> = Vec::new();
    let mut on_error = OnErrorPolicy::Abort;
    let mut confirm: Option<ConfirmPolicy> = None;
    let mut reply = ReplyPolicy::Auto;
    let mut trigger: Option<TriggerSpec> = None;
    let mut cooldown_ms: Option<u64> = None;

    struct WhenFrame {
        line: usize,
        predicate: WhenPredicate,
        in_else: bool,
        then_body: Vec<ScriptStmt>,
        else_body: Vec<ScriptStmt>,
    }

    let mut root_stmts: Vec<ScriptStmt> = Vec::new();
    let mut stack: Vec<WhenFrame> = Vec::new();

    let push_stmt = |stmt: ScriptStmt,
                     stack: &mut Vec<WhenFrame>,
                     root: &mut Vec<ScriptStmt>| {
        if let Some(top) = stack.last_mut() {
            if top.in_else {
                top.else_body.push(stmt);
            } else {
                top.then_body.push(stmt);
            }
        } else {
            root.push(stmt);
        }
    };

    for item in logical_lines {
        let line_no = item.line_no;
        let trimmed = item.text.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }

        if let Some(rest_at) = trimmed.strip_prefix('@') {
            let (kw, tail) = split_first_word(rest_at);
            match kw {
                "param" => {
                    if !stack.is_empty() {
                        return Err(format!(
                            "line {line_no}: @param must appear at top level"
                        ));
                    }
                    let spec = parse_param_directive(tail, line_no)?;
                    if params.iter().any(|p| p.name == spec.name) {
                        return Err(format!(
                            "line {line_no}: duplicate @param '{}'",
                            spec.name
                        ));
                    }
                    params.push(spec);
                }
                "let" => {
                    let (name, value) = parse_let_directive(tail, line_no)?;
                    push_stmt(
                        ScriptStmt::Let {
                            name,
                            value,
                            line: line_no,
                        },
                        &mut stack,
                        &mut root_stmts,
                    );
                }
                "on-error" => {
                    if !stack.is_empty() {
                        return Err(format!(
                            "line {line_no}: @on-error must appear at top level"
                        ));
                    }
                    on_error = match tail.to_ascii_lowercase().as_str() {
                        "abort" => OnErrorPolicy::Abort,
                        "continue" => OnErrorPolicy::Continue,
                        "rollback" => OnErrorPolicy::Rollback,
                        other => {
                            return Err(format!(
                                "line {line_no}: invalid @on-error '{other}' (expected abort, continue, or rollback)"
                            ));
                        }
                    };
                }
                "confirm" => {
                    if !stack.is_empty() {
                        return Err(format!(
                            "line {line_no}: @confirm must appear at top level"
                        ));
                    }
                    confirm = Some(match tail.to_ascii_lowercase().as_str() {
                        "interactive" => ConfirmPolicy::Interactive,
                        "auto" => ConfirmPolicy::Auto,
                        "deny" => ConfirmPolicy::Deny,
                        other => {
                            return Err(format!(
                                "line {line_no}: invalid @confirm '{other}' (expected interactive, auto, or deny)"
                            ));
                        }
                    });
                }
                "reply" => {
                    if !stack.is_empty() {
                        return Err(format!(
                            "line {line_no}: @reply must appear at top level"
                        ));
                    }
                    reply = match tail.to_ascii_lowercase().as_str() {
                        "auto" => ReplyPolicy::Auto,
                        "all" => ReplyPolicy::All,
                        "off" => ReplyPolicy::Off,
                        other => {
                            return Err(format!(
                                "line {line_no}: invalid @reply '{other}' (expected auto, all, or off)"
                            ));
                        }
                    };
                }
                "trigger" => {
                    if !stack.is_empty() {
                        return Err(format!(
                            "line {line_no}: @trigger must appear at top level"
                        ));
                    }
                    if trigger.is_some() {
                        return Err(format!(
                            "line {line_no}: duplicate @trigger directive (only one trigger per script)"
                        ));
                    }
                    trigger = Some(parse_trigger_directive(tail, line_no)?);
                }
                "cooldown" => {
                    if !stack.is_empty() {
                        return Err(format!(
                            "line {line_no}: @cooldown must appear at top level"
                        ));
                    }
                    let ms = parse_duration_ms(tail, line_no)?;
                    if ms < MIN_COOLDOWN_MS {
                        return Err(format!(
                            "line {line_no}: @cooldown must be >= 5s (got {ms} ms)"
                        ));
                    }
                    cooldown_ms = Some(ms);
                }
                "sleep" => {
                    let ms = parse_duration_ms(tail, line_no)?;
                    if !(10..=MAX_SLEEP_MS).contains(&ms) {
                        return Err(format!(
                            "line {line_no}: @sleep must be between 10ms and 60s (got {ms} ms)"
                        ));
                    }
                    push_stmt(
                        ScriptStmt::Sleep {
                            duration_ms: ms,
                            line: line_no,
                        },
                        &mut stack,
                        &mut root_stmts,
                    );
                }
                "include" => {
                    let target = unquote(tail.trim());
                    if target.is_empty() || target.contains("..") {
                        return Err(format!(
                            "line {line_no}: invalid @include target '{tail}'"
                        ));
                    }
                    push_stmt(
                        ScriptStmt::Include {
                            target: target.to_string(),
                            line: line_no,
                        },
                        &mut stack,
                        &mut root_stmts,
                    );
                }
                "ask" => {
                    let mut prompt = tail.trim().to_string();
                    if let Some(hd) = item.heredoc {
                        if !prompt.is_empty() {
                            prompt.push('\n');
                        }
                        prompt.push_str(&hd);
                    }
                    if prompt.trim().is_empty() {
                        return Err(format!("line {line_no}: @ask requires a prompt"));
                    }
                    push_stmt(
                        ScriptStmt::NaturalLanguage {
                            prompt,
                            force_live_ask: true,
                            line: line_no,
                        },
                        &mut stack,
                        &mut root_stmts,
                    );
                }
                "when" => {
                    if stack.len() >= MAX_WHEN_DEPTH {
                        return Err(format!(
                            "line {line_no}: @when nesting exceeds max depth ({MAX_WHEN_DEPTH})"
                        ));
                    }
                    let predicate = parse_when_predicate(tail, line_no)?;
                    stack.push(WhenFrame {
                        line: line_no,
                        predicate,
                        in_else: false,
                        then_body: Vec::new(),
                        else_body: Vec::new(),
                    });
                }
                "else" => {
                    if !tail.is_empty() {
                        return Err(format!("line {line_no}: @else takes no arguments"));
                    }
                    let Some(top) = stack.last_mut() else {
                        return Err(format!("line {line_no}: @else without matching @when"));
                    };
                    if top.in_else {
                        return Err(format!("line {line_no}: duplicate @else in @when block"));
                    }
                    top.in_else = true;
                }
                "end" => {
                    if !tail.is_empty() {
                        return Err(format!("line {line_no}: @end takes no arguments"));
                    }
                    let Some(done) = stack.pop() else {
                        return Err(format!("line {line_no}: @end without matching @when"));
                    };
                    push_stmt(
                        ScriptStmt::When {
                            predicate: done.predicate,
                            then_body: done.then_body,
                            else_body: done.else_body,
                            line: done.line,
                        },
                        &mut stack,
                        &mut root_stmts,
                    );
                }
                other => {
                    return Err(format!(
                        "line {line_no}: unknown script directive '@{other}'"
                    ));
                }
            }
            continue;
        }

        if trimmed.starts_with('!') {
            let mut raw = trimmed.to_string();
            if let Some(hd) = item.heredoc {
                raw.push(' ');
                raw.push_str(&hd);
            }
            push_stmt(
                ScriptStmt::Tier0 {
                    raw,
                    line: line_no,
                },
                &mut stack,
                &mut root_stmts,
            );
            continue;
        }

        let mut prompt = trimmed.to_string();
        if let Some(hd) = item.heredoc {
            prompt.push('\n');
            prompt.push_str(&hd);
        }
        push_stmt(
            ScriptStmt::NaturalLanguage {
                prompt,
                force_live_ask: false,
                line: line_no,
            },
            &mut stack,
            &mut root_stmts,
        );
    }

    if let Some(unclosed) = stack.last() {
        return Err(format!(
            "line {}: unclosed @when block (missing @end)",
            unclosed.line
        ));
    }

    Ok(ParsedScript {
        description,
        params,
        on_error,
        confirm,
        reply,
        trigger,
        cooldown_ms: cooldown_ms.unwrap_or(DEFAULT_COOLDOWN_MS),
        statements: root_stmts,
        source_sha256,
    })
}

fn extract_leading_description(source: &str) -> String {
    for raw in source.lines() {
        let t = raw.trim();
        if t.is_empty() {
            continue;
        }
        if t.starts_with("#!") {
            continue;
        }
        if let Some(comment) = t.strip_prefix('#') {
            let clean = comment.trim();
            if !clean.is_empty() {
                return clean.chars().take(100).collect();
            }
            continue;
        }
        break;
    }
    "svc0 script".to_string()
}

fn lex_logical_lines(source: &str) -> Result<Vec<LogicalLine>, String> {
    let raw_lines: Vec<&str> = source.lines().collect();
    let mut out = Vec::new();
    let mut idx = 0usize;

    while idx < raw_lines.len() {
        let start_line_no = idx + 1;
        let first = raw_lines[idx].trim_end_matches('\r');
        let first_trimmed = first.trim();

        if first_trimmed.is_empty() || first_trimmed.starts_with('#') {
            idx += 1;
            continue;
        }

        let mut combined = first_trimmed.to_string();
        idx += 1;

        while combined.ends_with('\\') && !detect_heredoc_marker(&combined).is_some() {
            combined.pop(); // remove trailing '\'
            combined = combined.trim_end().to_string();
            if idx >= raw_lines.len() {
                return Err(format!(
                    "line {start_line_no}: trailing '\\' continuation at end of file"
                ));
            }
            let next_part = raw_lines[idx].trim();
            if !next_part.starts_with('#') && !next_part.is_empty() {
                combined.push(' ');
                combined.push_str(next_part);
            }
            idx += 1;
        }

        if let Some((prefix_without_marker, delim)) = detect_heredoc_marker(&combined) {
            let mut body_lines = Vec::new();
            let mut closed = false;
            while idx < raw_lines.len() {
                let candidate = raw_lines[idx].trim_end_matches('\r');
                if candidate.trim() == delim {
                    closed = true;
                    idx += 1;
                    break;
                }
                body_lines.push(candidate);
                idx += 1;
            }
            if !closed {
                return Err(format!(
                    "line {start_line_no}: unclosed heredoc '<<{delim}' (expected line '{delim}')"
                ));
            }
            let mut body = body_lines.join("\n");
            if !body.is_empty() {
                body.push('\n');
            }
            out.push(LogicalLine {
                line_no: start_line_no,
                text: prefix_without_marker,
                heredoc: Some(body),
            });
        } else {
            out.push(LogicalLine {
                line_no: start_line_no,
                text: combined,
                heredoc: None,
            });
        }
    }

    Ok(out)
}

fn detect_heredoc_marker(line: &str) -> Option<(String, String)> {
    let pos = line.rfind("<<")?;
    let before = line[..pos].trim_end();
    if before.is_empty() {
        return None;
    }
    let raw_delim = line[pos + 2..].trim();
    let delim = raw_delim
        .strip_prefix('\'')
        .and_then(|s| s.strip_suffix('\''))
        .or_else(|| raw_delim.strip_prefix('"').and_then(|s| s.strip_suffix('"')))
        .unwrap_or(raw_delim);
    if delim.is_empty()
        || delim.len() > 16
        || !delim.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
    {
        return None;
    }
    Some((before.to_string(), delim.to_string()))
}

fn split_first_word(s: &str) -> (&str, &str) {
    let trimmed = s.trim();
    match trimmed.split_once(char::is_whitespace) {
        Some((w, r)) => (w, r.trim()),
        None => (trimmed, ""),
    }
}

fn unquote(s: &str) -> &str {
    let t = s.trim();
    if t.len() >= 2
        && ((t.starts_with('"') && t.ends_with('"')) || (t.starts_with('\'') && t.ends_with('\'')))
    {
        &t[1..t.len() - 1]
    } else {
        t
    }
}

fn split_leading_value_and_rest(s: &str) -> Result<(String, &str), String> {
    let t = s.trim_start();
    if t.is_empty() {
        return Ok((String::new(), ""));
    }
    if let Some(quote) = t.chars().next().filter(|&c| c == '"' || c == '\'') {
        let mut end = None;
        for (i, ch) in t[1..].char_indices() {
            if ch == quote {
                end = Some(i + 1);
                break;
            }
        }
        let Some(close) = end else {
            return Err("unclosed string literal".to_string());
        };
        return Ok((t[1..close].to_string(), t[close + 1..].trim()));
    }
    match t.split_once(char::is_whitespace) {
        Some((val, rest)) => Ok((val.to_string(), rest.trim())),
        None => Ok((t.to_string(), "")),
    }
}

fn parse_param_directive(tail: &str, line_no: usize) -> Result<ParamSpec, String> {
    if tail.is_empty() {
        return Err(format!(
            "line {line_no}: usage: @param <name> [= \"<default>\"] [\"<description>\"]"
        ));
    }
    let name_end = tail
        .find(|c: char| c.is_whitespace() || c == '=')
        .unwrap_or(tail.len());
    let name = &tail[..name_end];
    if !is_valid_var_name(name) {
        return Err(format!("line {line_no}: invalid @param identifier '{name}'"));
    }

    let mut rest = tail[name_end..].trim();
    let mut default = None;
    if let Some(after_eq) = rest.strip_prefix('=') {
        let (val, rem) = split_leading_value_and_rest(after_eq)
            .map_err(|e| format!("line {line_no}: invalid @param default: {e}"))?;
        default = Some(val);
        rest = rem;
    }

    let description = if rest.is_empty() {
        None
    } else {
        Some(unquote(rest).to_string())
    };

    Ok(ParamSpec {
        name: name.to_string(),
        default,
        description,
    })
}

fn parse_let_directive(tail: &str, line_no: usize) -> Result<(String, String), String> {
    let Some((raw_name, raw_val)) = tail.split_once('=') else {
        return Err(format!("line {line_no}: usage: @let <name> = <value>"));
    };
    let name = raw_name.trim();
    if !is_valid_var_name(name) {
        return Err(format!("line {line_no}: invalid @let identifier '{name}'"));
    }
    let val = unquote(raw_val.trim());
    Ok((name.to_string(), val.to_string()))
}

pub fn parse_duration_ms(raw: &str, line_no: usize) -> Result<u64, String> {
    let t = raw.trim();
    if t.is_empty() {
        return Err(format!("line {line_no}: missing duration"));
    }
    let (num_part, mul) = if let Some(n) = t.strip_suffix("ms") {
        (n.trim(), 1u64)
    } else if let Some(n) = t.strip_suffix('s') {
        (n.trim(), 1_000u64)
    } else if let Some(n) = t.strip_suffix('m') {
        (n.trim(), 60_000u64)
    } else if let Some(n) = t.strip_suffix('h') {
        (n.trim(), 3_600_000u64)
    } else {
        return Err(format!(
            "line {line_no}: duration '{t}' must end with ms, s, m, or h (e.g. 500ms, 30s, 5m)"
        ));
    };

    let n = num_part
        .parse::<u64>()
        .map_err(|_| format!("line {line_no}: invalid duration number in '{t}'"))?;
    n.checked_mul(mul)
        .ok_or_else(|| format!("line {line_no}: duration overflow in '{t}'"))
}

fn parse_temperature_millicelsius(raw: &str, line_no: usize) -> Result<i64, String> {
    let t = raw.trim();
    if let Some(mc) = t.strip_suffix("mC").or_else(|| t.strip_suffix("mc")) {
        return mc
            .trim()
            .parse::<i64>()
            .map_err(|_| format!("line {line_no}: invalid millicelsius '{t}'"));
    }
    if let Some(c) = t.strip_suffix('C').or_else(|| t.strip_suffix('c')) {
        let deg = c
            .trim()
            .parse::<f64>()
            .map_err(|_| format!("line {line_no}: invalid Celsius threshold '{t}'"))?;
        return Ok((deg * 1000.0) as i64);
    }
    let v = t
        .parse::<i64>()
        .map_err(|_| format!("line {line_no}: invalid thermal threshold '{t}'"))?;
    // Bare values <= 150 are interpreted as degrees Celsius (e.g. `75` -> `75000` mC); > 150 as mC.
    Ok(if v.abs() <= 150 { v * 1000 } else { v })
}

fn strip_cmp_prefix(s: &str) -> &str {
    let t = s.trim();
    t.strip_prefix(">=")
        .or_else(|| t.strip_prefix('>'))
        .unwrap_or(t)
        .trim()
}

fn parse_trigger_directive(tail: &str, line_no: usize) -> Result<TriggerSpec, String> {
    let (kind, rest) = split_first_word(tail);
    match kind.to_ascii_lowercase().as_str() {
        "boot" => {
            if !rest.is_empty() {
                return Err(format!("line {line_no}: '@trigger boot' takes no arguments"));
            }
            Ok(TriggerSpec::Boot)
        }
        "every" => {
            let interval_ms = parse_duration_ms(rest, line_no)?;
            if !(5_000..=86_400_000).contains(&interval_ms) {
                return Err(format!(
                    "line {line_no}: '@trigger every' interval must be between 5s and 24h"
                ));
            }
            Ok(TriggerSpec::Every { interval_ms })
        }
        "on" => {
            let (ev, ev_rest) = split_first_word(rest);
            match ev.to_ascii_lowercase().as_str() {
                "psi" => {
                    let (res_str, thr_raw) = split_first_word(ev_rest);
                    let resource = match res_str.to_ascii_lowercase().as_str() {
                        "cpu" => PsiResource::Cpu,
                        "memory" | "mem" => PsiResource::Memory,
                        "io" => PsiResource::Io,
                        other => {
                            return Err(format!(
                                "line {line_no}: unknown PSI resource '{other}' (expected cpu, memory, or io)"
                            ));
                        }
                    };
                    let num_str = strip_cmp_prefix(thr_raw).trim_end_matches('%').trim();
                    let min_avg10 = num_str.parse::<f32>().map_err(|_| {
                        format!("line {line_no}: invalid PSI threshold '{thr_raw}'")
                    })?;
                    if !(0.1..=100.0).contains(&min_avg10) {
                        return Err(format!(
                            "line {line_no}: PSI threshold must be in 0.1..=100.0"
                        ));
                    }
                    Ok(TriggerSpec::OnPsi {
                        resource,
                        min_avg10,
                    })
                }
                "uevent" => {
                    let parts: Vec<&str> = ev_rest.split_whitespace().collect();
                    if parts.len() > 2 {
                        return Err(format!(
                            "line {line_no}: usage: @trigger on uevent [action] [subsystem]"
                        ));
                    }
                    let norm = |s: &str| {
                        if s == "*" || s.eq_ignore_ascii_case("any") {
                            None
                        } else {
                            Some(s.to_string())
                        }
                    };
                    Ok(TriggerSpec::OnUevent {
                        action: parts.first().and_then(|s| norm(s)),
                        subsystem: parts.get(1).and_then(|s| norm(s)),
                    })
                }
                "kmsg" => {
                    let sub = ev_rest
                        .strip_prefix("contains")
                        .map(str::trim)
                        .unwrap_or(ev_rest);
                    let contains = unquote(sub).trim().to_string();
                    if contains.is_empty() {
                        return Err(format!(
                            "line {line_no}: usage: @trigger on kmsg contains \"<pattern>\""
                        ));
                    }
                    Ok(TriggerSpec::OnKmsg { contains })
                }
                "thermal" => {
                    let val_str = strip_cmp_prefix(ev_rest);
                    let min_millicelsius = parse_temperature_millicelsius(val_str, line_no)?;
                    Ok(TriggerSpec::OnThermal { min_millicelsius })
                }
                "gpio" => {
                    let parts: Vec<&str> = ev_rest.split_whitespace().collect();
                    if parts.len() != 2 {
                        return Err(format!(
                            "line {line_no}: usage: @trigger on gpio [<chip>:]<pin> <rising|falling|high|low>"
                        ));
                    }
                    let (chip, pin) = parse_gpio_target(parts[0], line_no)?;
                    let edge = match parts[1].to_ascii_lowercase().as_str() {
                        "rising" => GpioEdge::Rising,
                        "falling" => GpioEdge::Falling,
                        "high" | "1" => GpioEdge::High,
                        "low" | "0" => GpioEdge::Low,
                        other => {
                            return Err(format!(
                                "line {line_no}: unknown GPIO trigger mode '{other}' (expected rising, falling, high, or low)"
                            ));
                        }
                    };
                    Ok(TriggerSpec::OnGpio { chip, pin, edge })
                }
                "ble-adv" => parse_ble_adv_trigger(ev_rest, line_no),
                "ble-sensor" => parse_ble_sensor_trigger(ev_rest, line_no),
                "ble-notify" => parse_ble_notify_trigger(ev_rest, line_no),
                "ble-write" => parse_ble_write_trigger(ev_rest, line_no),
                other => Err(format!(
                    "line {line_no}: unknown @trigger on event '{other}' (expected psi, uevent, kmsg, thermal, gpio, ble-adv, ble-sensor, ble-notify, or ble-write)"
                )),
            }
        }
        other => Err(format!(
            "line {line_no}: unknown @trigger mode '{other}' (expected boot, every <dur>, or on <event>)"
        )),
    }
}

fn normalize_ble_filter(raw: &str) -> Option<String> {
    let clean = unquote(raw).trim();
    if clean.is_empty() || clean == "*" || clean.eq_ignore_ascii_case("any") {
        None
    } else {
        Some(clean.to_string())
    }
}

fn parse_optional_rssi_clause(raw: &str, line_no: usize) -> Result<Option<i8>, String> {
    let t = raw.trim();
    if t.is_empty() {
        return Ok(None);
    }
    let after_rssi = if t.get(..4).is_some_and(|p| p.eq_ignore_ascii_case("rssi")) {
        t.get(4..).unwrap_or("").trim()
    } else {
        return Err(format!(
            "line {line_no}: unexpected trailing token '{t}' (expected 'rssi >= <dBm>')"
        ));
    };
    let num_str = strip_cmp_prefix(after_rssi);
    let rssi = num_str.parse::<i8>().map_err(|_| {
        format!("line {line_no}: invalid BLE RSSI threshold '{t}' (expected rssi >= -70)")
    })?;
    Ok(Some(rssi))
}

fn parse_ble_adv_trigger(ev_rest: &str, line_no: usize) -> Result<TriggerSpec, String> {
    let trimmed = ev_rest.trim();
    if trimmed.is_empty() {
        return Ok(TriggerSpec::OnBleAdv {
            filter: None,
            min_rssi: None,
        });
    }
    let is_bare_rssi = trimmed
        .get(..4)
        .is_some_and(|p| p.eq_ignore_ascii_case("rssi"))
        && trimmed
            .get(4..)
            .and_then(|s| s.chars().next())
            .is_some_and(|c| c.is_whitespace() || c == '>' || c == '=');
    if is_bare_rssi {
        let min_rssi = parse_optional_rssi_clause(trimmed, line_no)?;
        return Ok(TriggerSpec::OnBleAdv {
            filter: None,
            min_rssi,
        });
    }
    let (target, rem) = split_leading_value_and_rest(trimmed)
        .map_err(|e| format!("line {line_no}: invalid ble-adv filter: {e}"))?;
    let filter = normalize_ble_filter(&target);
    let min_rssi = parse_optional_rssi_clause(rem, line_no)?;
    Ok(TriggerSpec::OnBleAdv { filter, min_rssi })
}

fn parse_ble_sensor_metric(raw: &str) -> Option<BleSensorMetric> {
    match raw.to_ascii_lowercase().as_str() {
        "temp" | "temperature" => Some(BleSensorMetric::Temperature),
        "humidity" | "hum" => Some(BleSensorMetric::Humidity),
        "pressure" => Some(BleSensorMetric::Pressure),
        "battery" | "bat" => Some(BleSensorMetric::Battery),
        "voltage" => Some(BleSensorMetric::Voltage),
        "lux" | "illuminance" => Some(BleSensorMetric::Illuminance),
        "motion" => Some(BleSensorMetric::Motion),
        "contact" => Some(BleSensorMetric::Contact),
        _ => None,
    }
}

fn parse_threshold_op(raw: &str) -> Option<ThresholdOp> {
    match raw {
        ">=" | "=>" => Some(ThresholdOp::Ge),
        "<=" => Some(ThresholdOp::Le),
        ">" => Some(ThresholdOp::Gt),
        "<" => Some(ThresholdOp::Lt),
        "==" => Some(ThresholdOp::Eq),
        _ => None,
    }
}

fn parse_ble_sensor_value(metric: BleSensorMetric, raw: &str, line_no: usize) -> Result<f32, String> {
    let t = raw.trim();
    if matches!(metric, BleSensorMetric::Motion | BleSensorMetric::Contact) {
        match t.to_ascii_lowercase().as_str() {
            "true" | "1" | "open" | "yes" | "on" => return Ok(1.0),
            "false" | "0" | "closed" | "close" | "no" | "off" => return Ok(0.0),
            _ => {}
        }
    }
    let stripped = t
        .strip_suffix("hPa")
        .or_else(|| t.strip_suffix("hpa"))
        .or_else(|| t.strip_suffix("mV"))
        .or_else(|| t.strip_suffix("mv"))
        .or_else(|| t.strip_suffix("lux"))
        .or_else(|| t.strip_suffix('C'))
        .or_else(|| t.strip_suffix('c'))
        .or_else(|| t.strip_suffix('%'))
        .unwrap_or(t)
        .trim();
    stripped.parse::<f32>().map_err(|_| {
        format!("line {line_no}: invalid BLE sensor threshold value '{raw}'")
    })
}

fn parse_ble_sensor_trigger(ev_rest: &str, line_no: usize) -> Result<TriggerSpec, String> {
    let tokens: Vec<&str> = ev_rest.split_whitespace().collect();
    if tokens.len() < 3 {
        return Err(format!(
            "line {line_no}: usage: @trigger on ble-sensor [<mac_or_name>|*] <metric> <>=|<=|>|<|==|=> <val>"
        ));
    }

    let (filter, rest_tokens) = if tokens[0] == "*" || tokens[0].eq_ignore_ascii_case("any") {
        (None, &tokens[1..])
    } else if parse_ble_sensor_metric(tokens[0]).is_some()
        && tokens.get(1).is_some_and(|t| parse_threshold_op(t).is_some())
    {
        (None, &tokens[..])
    } else {
        (normalize_ble_filter(tokens[0]), &tokens[1..])
    };

    if rest_tokens.len() != 3 {
        return Err(format!(
            "line {line_no}: usage: @trigger on ble-sensor [<mac_or_name>|*] <metric> <>=|<=|>|<|==|=> <val>"
        ));
    }
    let Some(metric) = parse_ble_sensor_metric(rest_tokens[0]) else {
        return Err(format!(
            "line {line_no}: unknown BLE sensor metric '{}' (expected temp, humidity, pressure, battery, voltage, lux, motion, or contact)",
            rest_tokens[0]
        ));
    };
    let Some(op) = parse_threshold_op(rest_tokens[1]) else {
        return Err(format!(
            "line {line_no}: unknown comparison operator '{}' (expected >=, <=, >, <, ==, or =>)",
            rest_tokens[1]
        ));
    };
    let threshold = parse_ble_sensor_value(metric, rest_tokens[2], line_no)?;

    Ok(TriggerSpec::OnBleSensor {
        filter,
        metric,
        op,
        threshold,
    })
}

fn parse_ble_notify_trigger(ev_rest: &str, line_no: usize) -> Result<TriggerSpec, String> {
    let parts: Vec<&str> = ev_rest.split_whitespace().collect();
    if parts.len() != 2 {
        return Err(format!(
            "line {line_no}: usage: @trigger on ble-notify <mac|*> <uuid_or_alias>"
        ));
    }
    let bdaddr = normalize_ble_filter(parts[0]);
    if let Some(ref mac) = bdaddr {
        if !abi_contract::is_valid_bdaddr(mac) {
            return Err(format!(
                "line {line_no}: invalid BLE MAC address '{mac}' in ble-notify trigger"
            ));
        }
    }
    let uuid = parts[1].trim();
    if !abi_contract::is_valid_ble_gatt_target(uuid) {
        return Err(format!(
            "line {line_no}: invalid BLE GATT UUID or alias '{uuid}' in ble-notify trigger"
        ));
    }
    Ok(TriggerSpec::OnBleNotify {
        bdaddr,
        uuid: uuid.to_string(),
    })
}

fn parse_ble_write_trigger(ev_rest: &str, line_no: usize) -> Result<TriggerSpec, String> {
    let parts: Vec<&str> = ev_rest.split_whitespace().collect();
    if parts.len() > 1 {
        return Err(format!(
            "line {line_no}: usage: @trigger on ble-write [<uuid_or_alias>|*]"
        ));
    }
    let uuid = parts.first().and_then(|s| normalize_ble_filter(s));
    if let Some(ref u) = uuid {
        if !abi_contract::is_valid_ble_gatt_target(u) {
            return Err(format!(
                "line {line_no}: invalid BLE GATT UUID or alias '{u}' in ble-write trigger"
            ));
        }
    }
    Ok(TriggerSpec::OnBleWrite { uuid })
}

pub fn parse_gpio_target(spec: &str, line_no: usize) -> Result<(Option<u8>, u8), String> {
    if let Some((c_str, p_str)) = spec.split_once(':') {
        let chip = c_str
            .parse::<u8>()
            .map_err(|_| format!("line {line_no}: invalid GPIO chip '{c_str}'"))?;
        let pin = p_str
            .parse::<u8>()
            .map_err(|_| format!("line {line_no}: invalid GPIO pin '{p_str}'"))?;
        if chip > 15 || pin > 63 {
            return Err(format!(
                "line {line_no}: GPIO '{spec}' out of bounds (chip 0..=15, pin 0..=63)"
            ));
        }
        Ok((Some(chip), pin))
    } else {
        let pin = spec
            .parse::<u8>()
            .map_err(|_| format!("line {line_no}: invalid GPIO pin '{spec}'"))?;
        if pin > 63 {
            return Err(format!("line {line_no}: GPIO pin {pin} out of bounds (0..=63)"));
        }
        Ok((None, pin))
    }
}

fn parse_when_predicate(raw: &str, line_no: usize) -> Result<WhenPredicate, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(format!("line {line_no}: @when requires a predicate"));
    }
    if let Some(inner) = trimmed.strip_prefix('!') {
        return Ok(WhenPredicate::Not(Box::new(parse_when_predicate(
            inner, line_no,
        )?)));
    }
    if let Some(inner) = trimmed.strip_prefix("not ") {
        return Ok(WhenPredicate::Not(Box::new(parse_when_predicate(
            inner, line_no,
        )?)));
    }

    let (pred, arg) = split_first_word(trimmed);
    match pred.to_ascii_lowercase().as_str() {
        "last.ok" | "last-ok" => {
            if !arg.is_empty() {
                return Err(format!("line {line_no}: 'last.ok' takes no arguments"));
            }
            Ok(WhenPredicate::LastOk)
        }
        "wifi-connected" => {
            if !arg.is_empty() {
                return Err(format!("line {line_no}: 'wifi-connected' takes no arguments"));
            }
            Ok(WhenPredicate::WifiConnected)
        }
        "svc-running" => {
            if arg.is_empty() {
                return Err(format!("line {line_no}: usage: @when svc-running <service>"));
            }
            Ok(WhenPredicate::SvcRunning(arg.to_string()))
        }
        "pkg-installed" => {
            if arg.is_empty() {
                return Err(format!("line {line_no}: usage: @when pkg-installed <pkg>"));
            }
            Ok(WhenPredicate::PkgInstalled(arg.to_string()))
        }
        "file-exists" => {
            if arg.is_empty() {
                return Err(format!("line {line_no}: usage: @when file-exists <path>"));
            }
            Ok(WhenPredicate::FileExists(arg.to_string()))
        }
        "net-up" => {
            if arg.is_empty() {
                return Err(format!("line {line_no}: usage: @when net-up <iface>"));
            }
            Ok(WhenPredicate::NetUp(arg.to_string()))
        }
        "gpio-high" => {
            let (chip, pin) = parse_gpio_target(arg, line_no)?;
            Ok(WhenPredicate::GpioHigh { chip, pin })
        }
        "thermal-above" => {
            let mc = parse_temperature_millicelsius(strip_cmp_prefix(arg), line_no)?;
            Ok(WhenPredicate::ThermalAbove(mc))
        }
        "ble-powered" => {
            if !arg.is_empty() {
                return Err(format!("line {line_no}: 'ble-powered' takes no arguments"));
            }
            Ok(WhenPredicate::BlePowered)
        }
        "ble-advertising" => {
            if !arg.is_empty() {
                return Err(format!("line {line_no}: 'ble-advertising' takes no arguments"));
            }
            Ok(WhenPredicate::BleAdvertising)
        }
        "ble-bonded" => {
            let mac = unquote(arg).trim();
            if mac.is_empty() || mac.split_whitespace().count() != 1 {
                return Err(format!(
                    "line {line_no}: usage: @when ble-bonded <mac_or_${{var}}>"
                ));
            }
            Ok(WhenPredicate::BleBonded(mac.to_string()))
        }
        "ble-present" => {
            let (target, rem) = split_leading_value_and_rest(arg)
                .map_err(|e| format!("line {line_no}: invalid ble-present target: {e}"))?;
            if target.is_empty() {
                return Err(format!(
                    "line {line_no}: usage: @when ble-present <mac_or_name> [rssi >= -70]"
                ));
            }
            let min_rssi = parse_optional_rssi_clause(rem, line_no)?;
            Ok(WhenPredicate::BlePresent { target, min_rssi })
        }
        other => Err(format!(
            "line {line_no}: unknown @when predicate '{other}' (expected last.ok, svc-running, pkg-installed, file-exists, net-up, wifi-connected, gpio-high, thermal-above, ble-powered, ble-advertising, ble-bonded, or ble-present)"
        )),
    }
}
