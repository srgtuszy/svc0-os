//! Fast deterministic lexical + BM25 + conversational-continuity Top-K plugin retriever.

use std::collections::{HashMap, HashSet};

use abi_contract::{
    parse_any_sysadmin_tool, ConversationTurn, KernelEvent, PluginSource, PluginSpec, PsiResource,
    SysAdminTool, ToolSafetyClass, TurnRole,
};

/// Stateless Top-K plugin retriever scoring enabled [`PluginSpec`] entries against
/// the user query, recent multi-turn tool history, and live kernel reflex events.
#[derive(Debug, Default, Clone, Copy)]
pub struct TopKPluginRetriever;

impl TopKPluginRetriever {
    /// Score and return up to `k` enabled plugins in deterministic descending relevance order.
    pub fn retrieve(
        specs: &[PluginSpec],
        query: &str,
        history: &[ConversationTurn],
        recent_events: &[KernelEvent],
        k: usize,
    ) -> Vec<PluginSpec> {
        if k == 0 {
            return Vec::new();
        }

        let enabled: Vec<(usize, &PluginSpec)> =
            specs.iter().enumerate().filter(|(_, s)| s.enabled).collect();
        if enabled.is_empty() {
            return Vec::new();
        }
        if enabled.len() <= k
            && query.trim().is_empty()
            && history.is_empty()
            && recent_events.is_empty()
        {
            return enabled.into_iter().map(|(_, s)| s.clone()).collect();
        }

        let query_tokens = tokenize_with_stems(query);
        let query_bigrams = make_bigrams(&query_tokens);
        let query_lower = query.trim().to_ascii_lowercase();
        let query_raw_words: Vec<&str> = query_lower
            .split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '!' && c != '-')
            .filter(|w| !w.is_empty())
            .collect();

        // Precompute document frequencies across enabled plugins for BM25 weighting.
        let n_docs = enabled.len() as f32;
        let doc_infos: Vec<DocTokens> = enabled
            .iter()
            .map(|(_, s)| DocTokens::from_spec(s))
            .collect();
        let avg_dl = (doc_infos.iter().map(|d| d.all_terms.len()).sum::<usize>() as f32 / n_docs)
            .max(1.0);

        let mut df: HashMap<&str, usize> = HashMap::new();
        for doc in &doc_infos {
            for term in &doc.unique_terms {
                *df.entry(term.as_str()).or_insert(0) += 1;
            }
        }

        let history_ctx = extract_history_context(specs, history);
        let event_ctx = extract_event_context(recent_events);
        let has_ble_signal = query_has_ble_signal(&query_lower, &query_tokens)
            || history_ctx.recent_categories.iter().any(|c| c == "ble")
            || event_ctx.tool_boosts.keys().any(|k| k.starts_with("ble_"));

        let mut scored: Vec<(f32, usize, &PluginSpec)> = enabled
            .iter()
            .zip(doc_infos.iter())
            .map(|((reg_idx, spec), doc)| {
                let is_ble_core = matches!(
                    &spec.source,
                    PluginSource::Core { category } if category == "ble"
                );
                let score = if is_ble_core && !has_ble_signal {
                    0.0
                } else {
                    score_plugin(
                        spec,
                        doc,
                        &query_lower,
                        &query_raw_words,
                        &query_tokens,
                        &query_bigrams,
                        &df,
                        n_docs,
                        avg_dl,
                        &history_ctx,
                        &event_ctx,
                    )
                };
                (score, *reg_idx, *spec)
            })
            .collect();

        scored.sort_by(|(sa, ia, _), (sb, ib, _)| sb.total_cmp(sa).then_with(|| ia.cmp(ib)));

        scored
            .into_iter()
            .take(k)
            .map(|(_, _, s)| s.clone())
            .collect()
    }
}

struct DocTokens {
    name_parts: Vec<String>,
    keyword_terms: HashSet<String>,
    keyword_bigrams: HashSet<String>,
    param_terms: HashSet<String>,
    summary_terms: Vec<String>,
    all_terms: Vec<String>,
    unique_terms: HashSet<String>,
}

impl DocTokens {
    fn from_spec(spec: &PluginSpec) -> Self {
        let name_parts = tokenize_with_stems(&spec.name);
        let mut keyword_terms = HashSet::new();
        let mut kw_seq = Vec::new();
        for kw in &spec.keywords {
            for t in tokenize_with_stems(kw) {
                keyword_terms.insert(t.clone());
                kw_seq.push(t);
            }
        }
        let mut keyword_bigrams = HashSet::new();
        for b in make_bigrams(&kw_seq) {
            keyword_bigrams.insert(b);
        }
        for b in make_bigrams(&name_parts) {
            keyword_bigrams.insert(b);
        }

        let mut param_terms = HashSet::new();
        for p in &spec.params {
            for t in tokenize_with_stems(&p.name) {
                param_terms.insert(t);
            }
            for t in tokenize_with_stems(&p.description) {
                param_terms.insert(t);
            }
        }

        let summary_terms = tokenize_with_stems(&spec.summary);
        for b in make_bigrams(&summary_terms) {
            keyword_bigrams.insert(b);
        }

        let mut all_terms = Vec::with_capacity(
            name_parts.len() + keyword_terms.len() + param_terms.len() + summary_terms.len(),
        );
        all_terms.extend(name_parts.iter().cloned());
        all_terms.extend(keyword_terms.iter().cloned());
        all_terms.extend(param_terms.iter().cloned());
        all_terms.extend(summary_terms.iter().cloned());

        let unique_terms: HashSet<String> = all_terms.iter().cloned().collect();

        Self {
            name_parts,
            keyword_terms,
            keyword_bigrams,
            param_terms,
            summary_terms,
            all_terms,
            unique_terms,
        }
    }
}

struct HistoryContext {
    recent_tools: Vec<String>,
    recent_categories: Vec<String>,
    recent_packages: Vec<String>,
    follow_up_boosts: HashMap<&'static str, f32>,
}

struct EventContext {
    tool_boosts: HashMap<&'static str, f32>,
    extra_tokens: Vec<String>,
}

fn score_plugin(
    spec: &PluginSpec,
    doc: &DocTokens,
    query_lower: &str,
    query_raw_words: &[&str],
    query_tokens: &[String],
    query_bigrams: &[String],
    df: &HashMap<&str, usize>,
    n_docs: f32,
    avg_dl: f32,
    history_ctx: &HistoryContext,
    event_ctx: &EventContext,
) -> f32 {
    let mut score = 0.0f32;
    let name_lower = spec.name.as_str();

    // 1. Exact/substring plugin name & Tier-0 !alias boosts.
    if !query_lower.is_empty() {
        if query_raw_words.contains(&name_lower) || query_lower.contains(name_lower) {
            score += 45.0;
        }
        if let Some(ref alias) = spec.tier0_alias {
            let alias_no_bang = alias.trim_start_matches('!');
            if query_raw_words.contains(&alias.as_str())
                || query_lower.contains(alias.as_str())
                || query_raw_words.contains(&alias_no_bang)
            {
                score += 28.0;
            }
        }
    }

    // 2. BM25 over combined document + field-weighted matches.
    let dl = doc.all_terms.len().max(1) as f32;
    let k1 = 1.2f32;
    let b = 0.75f32;
    let mut matched_query_tokens: HashSet<&str> = HashSet::new();

    for qt in query_tokens {
        let tf = doc.all_terms.iter().filter(|t| *t == qt).count() as f32;
        if tf > 0.0 {
            let doc_freq = *df.get(qt.as_str()).unwrap_or(&1) as f32;
            let idf = ((n_docs - doc_freq + 0.5) / (doc_freq + 0.5) + 1.0).ln().max(0.1);
            let bm25 = idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * (dl / avg_dl)));
            score += bm25 * 5.0;
        }

        if matched_query_tokens.insert(qt.as_str()) {
            if doc.name_parts.iter().any(|p| p == qt) {
                score += 14.0;
            }
            if doc.keyword_terms.contains(qt) {
                score += 9.5;
            }
            if doc.param_terms.contains(qt) {
                score += 5.5;
            }
            if doc.summary_terms.iter().any(|s| s == qt) {
                score += 3.5;
            }
        }
    }

    // 3. Bigram phrase matches.
    for bg in query_bigrams {
        if doc.keyword_bigrams.contains(bg) {
            score += 14.0;
        }
    }

    // 4. Multi-turn conversational continuity (last 2 tool turns + sibling category/package).
    for (idx, recent_tool) in history_ctx.recent_tools.iter().enumerate() {
        let decay = if idx == 0 { 1.0 } else { 0.55 };
        if spec.name == *recent_tool {
            score += 7.0 * decay;
        }
    }
    match &spec.source {
        PluginSource::Core { category } => {
            for (idx, cat) in history_ctx.recent_categories.iter().enumerate() {
                if category == cat {
                    let decay = if idx == 0 { 1.0 } else { 0.55 };
                    score += 10.0 * decay;
                }
            }
        }
        PluginSource::Package { package, .. } => {
            for (idx, pkg) in history_ctx.recent_packages.iter().enumerate() {
                if package == pkg {
                    let decay = if idx == 0 { 1.0 } else { 0.55 };
                    score += 12.0 * decay;
                }
            }
        }
    }
    if let Some(&boost) = history_ctx.follow_up_boosts.get(spec.name.as_str()) {
        score += boost;
    }

    // 5. Kernel reflex event boosts.
    if let Some(&boost) = event_ctx.tool_boosts.get(spec.name.as_str()) {
        score += boost;
    }
    for et in &event_ctx.extra_tokens {
        if doc.keyword_terms.contains(et) || doc.name_parts.iter().any(|p| p == et) {
            score += 4.5;
        }
    }

    score
}

fn extract_history_context(specs: &[PluginSpec], history: &[ConversationTurn]) -> HistoryContext {
    let safety_lookup = |name: &str| -> Option<ToolSafetyClass> {
        specs.iter().find(|s| s.name == name).map(|s| s.safety)
    };

    let mut recent_tools = Vec::new();
    // Examine recent turns (most recent first) for up to 2 tool invocations.
    for turn in history.iter().rev().take(6) {
        if turn.role != TurnRole::ToolCall {
            continue;
        }
        let tool_name = match parse_any_sysadmin_tool(&turn.content, safety_lookup) {
            Ok(SysAdminTool::ForEach(spec)) => {
                if !spec.is_list() {
                    Some(spec.action_name().to_string())
                } else {
                    match spec.source.as_str() {
                        "processes" => Some("list_processes".to_string()),
                        "services" => Some("list_services".to_string()),
                        "packages" => Some("list_installed_packages".to_string()),
                        "net_interfaces" => Some("list_net_interfaces".to_string()),
                        "ble_bonds" => Some("ble_status".to_string()),
                        "scripts" => Some("list_scripts".to_string()),
                        other => specs
                            .iter()
                            .find(|s| {
                                s.iterable_source
                                    .as_ref()
                                    .is_some_and(|src| src.source_id == other)
                            })
                            .map(|s| s.name.clone()),
                    }
                }
            }
            Ok(t) => Some(t.display_name().to_string()),
            Err(_) => extract_leading_call_name(&turn.content),
        };
        if let Some(name) = tool_name {
            if !recent_tools.contains(&name) {
                recent_tools.push(name);
                if recent_tools.len() >= 2 {
                    break;
                }
            }
        }
    }

    let mut recent_categories = Vec::new();
    let mut recent_packages = Vec::new();
    let mut follow_up_boosts: HashMap<&'static str, f32> = HashMap::new();

    for (idx, tool_name) in recent_tools.iter().enumerate() {
        let decay = if idx == 0 { 1.0 } else { 0.55 };
        if let Some(spec) = specs.iter().find(|s| s.name == *tool_name) {
            match &spec.source {
                PluginSource::Core { category } => {
                    if !recent_categories.contains(category) {
                        recent_categories.push(category.clone());
                    }
                }
                PluginSource::Package { package, .. } => {
                    if !recent_packages.contains(package) {
                        recent_packages.push(package.clone());
                    }
                }
            }
        }

        // Cross-category natural workflow follow-ups.
        let targets: &[(&str, f32)] = match tool_name.as_str() {
            "search_packages" => &[
                ("install_package", 14.0),
                ("list_installed_packages", 8.0),
                ("upsert_service", 6.0),
            ],
            "install_package" => &[
                ("upsert_service", 13.0),
                ("run_package_binary", 11.0),
                ("control_service", 9.0),
                ("write_managed_file", 8.0),
                ("read_config_file", 6.0),
            ],
            "list_installed_packages" => &[("remove_package", 10.0), ("run_package_binary", 8.0)],
            "read_config_file" => &[("write_managed_file", 14.0), ("control_service", 8.0)],
            "write_managed_file" => &[("control_service", 12.0), ("read_service_logs", 8.0)],
            "list_services" => &[
                ("control_service", 13.0),
                ("read_service_logs", 12.0),
                ("upsert_service", 10.0),
            ],
            "read_service_logs" => &[
                ("control_service", 13.0),
                ("write_managed_file", 10.0),
                ("read_config_file", 9.0),
            ],
            "list_processes" | "get_memory_stats" | "get_psi_pressure" => &[
                ("kill_process", 12.0),
                ("list_processes", 10.0),
                ("list_services", 7.0),
            ],
            "scan_wifi_networks" | "get_wifi_status" => &[
                ("connect_wifi", 14.0),
                ("list_net_interfaces", 8.0),
            ],
            "list_net_interfaces" => &[("set_link_state", 12.0), ("get_wifi_status", 8.0)],
            "list_scripts" => &[("run_script", 14.0)],
            "gpio_info" | "gpio_read" => &[("gpio_write", 12.0), ("gpio_read", 10.0)],
            "i2c_scan" => &[("i2c_read_reg", 13.0), ("i2c_write_reg", 10.0)],
            "i2c_read_reg" => &[("i2c_write_reg", 12.0)],
            "ble_status" => &[
                ("ble_configure_adapter", 12.0),
                ("ble_scan", 11.0),
                ("ble_configure_advertising", 10.0),
                ("ble_configure_gatt_server", 9.0),
            ],
            "ble_scan" => &[
                ("ble_gatt_inspect", 13.0),
                ("ble_gatt_read", 12.0),
                ("ble_pair_device", 12.0),
                ("ble_gatt_write", 9.0),
            ],
            "ble_pair_device" => &[
                ("ble_gatt_inspect", 12.0),
                ("ble_gatt_read", 11.0),
                ("ble_gatt_write", 10.0),
                ("ble_unpair_device", 8.0),
            ],
            "ble_gatt_inspect" => &[("ble_gatt_read", 14.0), ("ble_gatt_write", 12.0)],
            "ble_gatt_read" => &[("ble_gatt_write", 13.0), ("ble_gatt_read", 9.0)],
            _ => &[],
        };

        for &(target, w) in targets {
            let entry = follow_up_boosts.entry(target).or_insert(0.0);
            *entry = entry.max(w * decay);
        }
    }

    HistoryContext {
        recent_tools,
        recent_categories,
        recent_packages,
        follow_up_boosts,
    }
}

fn extract_leading_call_name(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    let open = trimmed.find('(')?;
    let name = trimmed[..open].trim();
    if !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
    {
        Some(name.to_string())
    } else {
        None
    }
}

fn extract_event_context(recent_events: &[KernelEvent]) -> EventContext {
    let mut tool_boosts: HashMap<&'static str, f32> = HashMap::new();
    let mut extra_tokens = Vec::new();

    for ev in recent_events.iter().rev().take(6) {
        match ev {
            KernelEvent::PsiSpike { resource, .. } => {
                *tool_boosts.entry("get_psi_pressure").or_insert(0.0) += 6.0;
                match resource {
                    PsiResource::Memory => {
                        *tool_boosts.entry("get_memory_stats").or_insert(0.0) += 7.0;
                        *tool_boosts.entry("list_processes").or_insert(0.0) += 6.5;
                        *tool_boosts.entry("kill_process").or_insert(0.0) += 4.5;
                    }
                    PsiResource::Cpu => {
                        *tool_boosts.entry("list_processes").or_insert(0.0) += 6.5;
                        *tool_boosts.entry("get_hardware_telemetry").or_insert(0.0) += 5.5;
                        *tool_boosts.entry("set_cpu_governor").or_insert(0.0) += 4.5;
                    }
                    PsiResource::Io => {
                        *tool_boosts.entry("get_disk_usage").or_insert(0.0) += 6.5;
                        *tool_boosts.entry("read_kernel_logs").or_insert(0.0) += 5.0;
                    }
                }
            }
            KernelEvent::KernelLogAlert { message, .. } => {
                *tool_boosts.entry("read_kernel_logs").or_insert(0.0) += 7.0;
                extra_tokens.extend(tokenize_with_stems(message));
            }
            KernelEvent::Uevent {
                subsystem, devpath, ..
            } => {
                extra_tokens.extend(tokenize_with_stems(subsystem));
                extra_tokens.extend(tokenize_with_stems(devpath));
                match subsystem.as_str() {
                    "net" | "ieee80211" => {
                        *tool_boosts.entry("list_net_interfaces").or_insert(0.0) += 6.5;
                        *tool_boosts.entry("get_wifi_status").or_insert(0.0) += 5.0;
                    }
                    "gpio" => {
                        *tool_boosts.entry("gpio_info").or_insert(0.0) += 6.5;
                    }
                    "i2c" => {
                        *tool_boosts.entry("i2c_scan").or_insert(0.0) += 6.5;
                    }
                    "block" => {
                        *tool_boosts.entry("get_disk_usage").or_insert(0.0) += 6.5;
                    }
                    "bluetooth" => {
                        *tool_boosts.entry("ble_status").or_insert(0.0) += 6.5;
                        *tool_boosts.entry("ble_configure_adapter").or_insert(0.0) += 5.0;
                    }
                    _ => {}
                }
            }
            KernelEvent::RollbackTriggered {
                tool_name, reason, ..
            } => {
                extra_tokens.extend(tokenize_with_stems(tool_name));
                extra_tokens.extend(tokenize_with_stems(reason));
                *tool_boosts.entry("read_kernel_logs").or_insert(0.0) += 4.0;
                *tool_boosts.entry("read_service_logs").or_insert(0.0) += 4.0;
            }
            KernelEvent::BleAdvertisement { name, sensor, .. } => {
                *tool_boosts.entry("ble_scan").or_insert(0.0) += 6.5;
                *tool_boosts.entry("ble_gatt_inspect").or_insert(0.0) += 5.5;
                *tool_boosts.entry("ble_gatt_read").or_insert(0.0) += 5.0;
                *tool_boosts.entry("ble_pair_device").or_insert(0.0) += 4.5;
                if let Some(n) = name {
                    extra_tokens.extend(tokenize_with_stems(n));
                }
                if let Some(s) = sensor {
                    extra_tokens.extend(tokenize_with_stems(&s.format));
                }
            }
            KernelEvent::BleGattNotification { .. } => {
                *tool_boosts.entry("ble_gatt_read").or_insert(0.0) += 6.5;
                *tool_boosts.entry("ble_gatt_write").or_insert(0.0) += 5.5;
                *tool_boosts.entry("ble_gatt_inspect").or_insert(0.0) += 4.5;
            }
            KernelEvent::BleGattWrite { .. } => {
                *tool_boosts.entry("ble_configure_gatt_server").or_insert(0.0) += 6.5;
                *tool_boosts.entry("ble_status").or_insert(0.0) += 5.0;
            }
            KernelEvent::BlePairingEvent { status, .. } => {
                *tool_boosts.entry("ble_status").or_insert(0.0) += 6.5;
                *tool_boosts.entry("ble_pair_device").or_insert(0.0) += 6.0;
                *tool_boosts.entry("ble_unpair_device").or_insert(0.0) += 4.5;
                extra_tokens.extend(tokenize_with_stems(status));
            }
        }
    }

    EventContext {
        tool_boosts,
        extra_tokens,
    }
}

fn tokenize_with_stems(input: &str) -> Vec<String> {
    let mut out = Vec::new();
    for seg in input.split(|c: char| !c.is_ascii_alphanumeric()) {
        if seg.is_empty() {
            continue;
        }
        let lower = seg.to_ascii_lowercase();
        let stemmed = light_stem(&lower);
        out.push(lower);
        if let Some(st) = stemmed {
            out.push(st);
        }
    }
    out
}

fn light_stem(word: &str) -> Option<String> {
    if word.len() <= 3 || word == "installed" {
        return None;
    }
    let explicit = match word {
        "processes" => Some("process"),
        "services" => Some("service"),
        "packages" => Some("package"),
        "interfaces" => Some("interface"),
        "networks" => Some("network"),
        "binaries" => Some("binary"),
        "memories" => Some("memory"),
        "addresses" => Some("address"),
        "running" => Some("run"),
        "stopping" => Some("stop"),
        "scanning" => Some("scan"),
        "setting" => Some("set"),
        "writing" => Some("write"),
        "configuring" => Some("config"),
        "configured" => Some("config"),
        "installing" => Some("install"),
        "restarting" => Some("restart"),
        "restarted" => Some("restart"),
        "connecting" => Some("connect"),
        "connected" => Some("connect"),
        "overwriting" => Some("overwrite"),
        "killing" => Some("kill"),
        "killed" => Some("kill"),
        "searching" => Some("search"),
        "reading" => Some("read"),
        "listing" => Some("list"),
        "checking" => Some("check"),
        "removing" => Some("remove"),
        "removed" => Some("remove"),
        "deleting" => Some("delete"),
        "deleted" => Some("delete"),
        "updating" => Some("update"),
        "updated" => Some("update"),
        "saving" => Some("save"),
        "saved" => Some("save"),
        "rebooting" => Some("reboot"),
        "therm" | "thermals" => Some("thermal"),
        "temperatures" => Some("temperature"),
        _ => None,
    };
    if let Some(s) = explicit {
        return Some(s.to_string());
    }

    if let Some(stem) = word.strip_suffix("ies") {
        if stem.len() >= 2 {
            return Some(format!("{stem}y"));
        }
    }
    if let Some(stem) = word.strip_suffix("ing") {
        if stem.len() >= 3 {
            return Some(stem.to_string());
        }
    }
    if let Some(stem) = word.strip_suffix("ed") {
        if stem.len() >= 3 {
            return Some(stem.to_string());
        }
    }
    if let Some(stem) = word.strip_suffix('s') {
        if stem.len() >= 3 && !word.ends_with("ss") {
            return Some(stem.to_string());
        }
    }
    None
}

fn query_has_ble_signal(query_lower: &str, query_tokens: &[String]) -> bool {
    if query_lower.contains("ble_") || query_lower.contains("handle:0x") {
        return true;
    }
    // Check for MAC octet pairs (`aa:bb:cc`) in query_lower.
    let bytes = query_lower.as_bytes();
    if bytes.len() >= 8 {
        for win in bytes.windows(8) {
            if win[0].is_ascii_hexdigit()
                && win[1].is_ascii_hexdigit()
                && win[2] == b':'
                && win[3].is_ascii_hexdigit()
                && win[4].is_ascii_hexdigit()
                && win[5] == b':'
                && win[6].is_ascii_hexdigit()
                && win[7].is_ascii_hexdigit()
            {
                return true;
            }
        }
    }
    query_tokens.iter().any(|t| {
        matches!(
            t.as_str(),
            "ble"
                | "bluetooth"
                | "hci"
                | "hci0"
                | "vhci"
                | "gatt"
                | "att"
                | "characteristic"
                | "characteristics"
                | "bthome"
                | "ruuvi"
                | "ruuvitag"
                | "mithermometer"
                | "ibeacon"
                | "eddystone"
                | "beacon"
                | "beacons"
                | "bdaddr"
                | "pair"
                | "pairing"
                | "unpair"
                | "unbond"
                | "bond"
                | "bonds"
                | "bonding"
                | "smp"
                | "ltk"
                | "irk"
                | "rpa"
                | "passkey"
                | "uuid"
                | "uuids"
                | "advertise"
                | "advertising"
                | "peripheral"
                | "nordic"
        )
    })
}

fn make_bigrams(tokens: &[String]) -> Vec<String> {
    if tokens.len() < 2 {
        return Vec::new();
    }
    let mut bigrams = Vec::with_capacity(tokens.len() - 1);
    for pair in tokens.windows(2) {
        if pair[0] != pair[1] {
            bigrams.push(format!("{}_{}", pair[0], pair[1]));
        }
    }
    bigrams
}
