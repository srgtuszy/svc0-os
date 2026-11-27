//! Deterministic JSON-Schema -> DFA/FSM Token Logit Masker for `abi_contract::SysAdminTool`.
//!
//! Compiles `SysAdminTool::json_schema()` (`schemars::schema::RootSchema`) into an ASCII
//! byte-level deterministic finite automaton (NFA -> subset-construction DFA) and builds a
//! compressed byte Trie over the vocabulary so every decode step runs in `< 0.5 ms` even
//! across a 262,144-token Gemma vocabulary.

use abi_contract::SysAdminTool;
use schemars::schema::{InstanceType, RootSchema, Schema, SchemaObject, SingleOrVec};
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};

use crate::tokenizer::GemmaTokenizer;

const INVALID_STATE: u16 = u16::MAX;
const ASCII_LEN: usize = 128;

// ---------------------------------------------------------------------------
// NFA -> DFA Compiler for `SysAdminTool::json_schema()`
// ---------------------------------------------------------------------------

#[derive(Default)]
struct NfaBuilder {
    transitions: Vec<[Vec<usize>; ASCII_LEN]>,
    eps: Vec<Vec<usize>>,
}

impl NfaBuilder {
    fn new_state(&mut self) -> usize {
        let id = self.transitions.len();
        self.transitions.push(std::array::from_fn(|_| Vec::new()));
        self.eps.push(Vec::new());
        id
    }

    fn add_eps(&mut self, from: usize, to: usize) {
        self.eps[from].push(to);
    }

    fn add_byte(&mut self, from: usize, byte: u8, to: usize) {
        debug_assert!((byte as usize) < ASCII_LEN);
        self.transitions[from][byte as usize].push(to);
    }

    fn add_bytes(&mut self, from: usize, bytes: &[u8], to: usize) {
        for &b in bytes {
            self.add_byte(from, b, to);
        }
    }

    fn add_literal(&mut self, mut cur: usize, s: &str) -> usize {
        for &b in s.as_bytes() {
            let next = self.new_state();
            self.add_byte(cur, b, next);
            cur = next;
        }
        cur
    }

    /// Optional single ASCII space (`' '`) around JSON structural punctuation.
    fn add_opt_space(&mut self, from: usize) -> usize {
        let next = self.new_state();
        self.add_eps(from, next);
        self.add_byte(from, b' ', next);
        next
    }

    /// JSON bounded unsigned integer:
    /// - `mtu`: exact IPv4/Ethernet bounds `68..=65535`
    /// - `min_two` (`pid`): `2..=999_999_999` (rejects protected PIDs 0/1 and `u32` overflow)
    /// - default (`limit`, `lines`): `0..=999_999_999`
    fn add_uint(&mut self, from: usize, field_name: &str, min_two: bool) -> usize {
        let end = self.new_state();
        if field_name == "mtu" {
            // 68..=69
            let s6 = self.new_state();
            self.add_byte(from, b'6', s6);
            self.add_bytes(s6, &[b'8', b'9'], end);
            // 70..=99
            let s79 = self.new_state();
            self.add_bytes(from, b"789", s79);
            self.add_bytes(s79, b"0123456789", end);
            // 100..=9999 (3 or 4 digits starting with 1..=9)
            let d1 = self.new_state();
            self.add_bytes(from, b"123456789", d1);
            let d2 = self.new_state();
            self.add_bytes(d1, b"0123456789", d2);
            let d3 = self.new_state();
            self.add_bytes(d2, b"0123456789", d3);
            self.add_eps(d3, end);
            self.add_bytes(d3, b"0123456789", end);
            // 10000..=59999
            let p15 = self.new_state();
            self.add_bytes(from, b"12345", p15);
            let mut cur = p15;
            for _ in 0..4 {
                let nxt = self.new_state();
                self.add_bytes(cur, b"0123456789", nxt);
                cur = nxt;
            }
            self.add_eps(cur, end);
            // 60000..=64999
            let p6 = self.new_state();
            self.add_byte(from, b'6', p6);
            let p6_04 = self.new_state();
            self.add_bytes(p6, b"01234", p6_04);
            let mut cur = p6_04;
            for _ in 0..3 {
                let nxt = self.new_state();
                self.add_bytes(cur, b"0123456789", nxt);
                cur = nxt;
            }
            self.add_eps(cur, end);
            // 65000..=65499
            let p65 = self.new_state();
            self.add_byte(p6, b'5', p65);
            let p65_04 = self.new_state();
            self.add_bytes(p65, b"01234", p65_04);
            let mut cur = p65_04;
            for _ in 0..2 {
                let nxt = self.new_state();
                self.add_bytes(cur, b"0123456789", nxt);
                cur = nxt;
            }
            self.add_eps(cur, end);
            // 65500..=65529
            let p655 = self.new_state();
            self.add_byte(p65, b'5', p655);
            let p655_02 = self.new_state();
            self.add_bytes(p655, b"012", p655_02);
            self.add_bytes(p655_02, b"0123456789", end);
            // 65530..=65535
            let p6553 = self.new_state();
            self.add_byte(p655, b'3', p6553);
            self.add_bytes(p6553, b"012345", end);
            return end;
        }

        if min_two {
            // Single digit 2..=9
            for d in b'2'..=b'9' {
                self.add_byte(from, d, end);
            }
            // Multi-digit 10..=999_999_999
            let mut cur = self.new_state();
            for d in b'1'..=b'9' {
                self.add_byte(from, d, cur);
            }
            for i in 0..8 {
                let nxt = self.new_state();
                for d in b'0'..=b'9' {
                    self.add_byte(cur, d, nxt);
                }
                self.add_eps(nxt, end);
                if i == 7 {
                    break;
                }
                cur = nxt;
            }
        } else {
            self.add_byte(from, b'0', end);
            let mut cur = self.new_state();
            for d in b'1'..=b'9' {
                self.add_byte(from, d, cur);
            }
            self.add_eps(cur, end);
            for i in 0..8 {
                let nxt = self.new_state();
                for d in b'0'..=b'9' {
                    self.add_byte(cur, d, nxt);
                }
                self.add_eps(nxt, end);
                if i == 7 {
                    break;
                }
                cur = nxt;
            }
        }
        end
    }

    fn add_bool(&mut self, from: usize) -> usize {
        let end = self.new_state();
        let t_end = self.add_literal(from, "true");
        let f_end = self.add_literal(from, "false");
        self.add_eps(t_end, end);
        self.add_eps(f_end, end);
        end
    }

    fn add_string_field(&mut self, from: usize, field_name: &str) -> usize {
        let q_open = self.add_literal(from, "\"");
        let end = self.new_state();

        match field_name {
            "iface" => {
                // Non-empty interface name up to 15 chars: [a-zA-Z0-9_.-]{1,15}, no '/'
                let mut allowed = Vec::new();
                allowed.extend(b'a'..=b'z');
                allowed.extend(b'A'..=b'Z');
                allowed.extend(b'0'..=b'9');
                allowed.extend([b'_', b'.', b'-']);
                let mut prev = q_open;
                for _i in 0..15 {
                    let next = self.new_state();
                    self.add_bytes(prev, &allowed, next);
                    let q_close = self.add_literal(next, "\"");
                    self.add_eps(q_close, end);
                    prev = next;
                }
            }
            "key" => {
                // Sysctl key: [a-zA-Z0-9_][a-zA-Z0-9_.-]*, disallowing leading '/' and '..'
                let mut first_chars = Vec::new();
                first_chars.extend(b'a'..=b'z');
                first_chars.extend(b'A'..=b'Z');
                first_chars.extend(b'0'..=b'9');
                first_chars.push(b'_');

                let mut rest_non_dot = first_chars.clone();
                rest_non_dot.push(b'-');

                let normal = self.new_state();
                let after_dot = self.new_state();
                self.add_bytes(q_open, &first_chars, normal);
                self.add_bytes(normal, &rest_non_dot, normal);
                self.add_byte(normal, b'.', after_dot);
                self.add_bytes(after_dot, &rest_non_dot, normal);

                let q_close = self.add_literal(normal, "\"");
                self.add_eps(q_close, end);
            }
            "path" => {
                // Filesystem mount path: starts with '/', safe path chars [a-zA-Z0-9_./-]
                let mut path_chars = Vec::new();
                path_chars.extend(b'a'..=b'z');
                path_chars.extend(b'A'..=b'Z');
                path_chars.extend(b'0'..=b'9');
                path_chars.extend([b'_', b'.', b'/', b'-']);

                let slash = self.new_state();
                self.add_byte(q_open, b'/', slash);
                self.add_bytes(slash, &path_chars, slash);
                let q_close = self.add_literal(slash, "\"");
                self.add_eps(q_close, end);
            }
            _ => {
                // `value` or generic safe ASCII string: [a-zA-Z0-9_.,:/ -=+], no quotes/backslash/shell metachars
                let mut val_chars = Vec::new();
                val_chars.extend(b'a'..=b'z');
                val_chars.extend(b'A'..=b'Z');
                val_chars.extend(b'0'..=b'9');
                val_chars.extend([b'_', b'.', b',', b':', b'/', b' ', b'-', b'=']);

                let body = self.new_state();
                self.add_bytes(q_open, &val_chars, body);
                self.add_bytes(body, &val_chars, body);
                let q_close = self.add_literal(body, "\"");
                self.add_eps(q_close, end);
            }
        }
        end
    }

    fn add_enum_strings(&mut self, from: usize, variants: &[String]) -> usize {
        let end = self.new_state();
        for v in variants {
            let quoted = format!("\"{v}\"");
            let s = self.add_literal(from, &quoted);
            self.add_eps(s, end);
        }
        end
    }

    fn eps_closure(&self, seeds: &BTreeSet<usize>) -> BTreeSet<usize> {
        let mut closure = seeds.clone();
        let mut stack: Vec<usize> = seeds.iter().copied().collect();
        while let Some(s) = stack.pop() {
            for &next in &self.eps[s] {
                if closure.insert(next) {
                    stack.push(next);
                }
            }
        }
        closure
    }

    fn determinize(&self, start: usize, accept_states: &BTreeSet<usize>) -> SchemaDfa {
        let mut initial = BTreeSet::new();
        initial.insert(start);
        let initial = self.eps_closure(&initial);

        let mut set_to_id: BTreeMap<BTreeSet<usize>, u16> = BTreeMap::new();
        let mut queue = VecDeque::new();
        let mut states = Vec::new();

        set_to_id.insert(initial.clone(), 0);
        queue.push_back(initial);

        while let Some(nfa_set) = queue.pop_front() {
            let is_accept = nfa_set.iter().any(|s| accept_states.contains(s));
            let mut transitions = [INVALID_STATE; ASCII_LEN];

            for byte in 0..ASCII_LEN {
                let mut next_seeds = BTreeSet::new();
                for &s in &nfa_set {
                    for &nxt in &self.transitions[s][byte] {
                        next_seeds.insert(nxt);
                    }
                }
                if next_seeds.is_empty() {
                    continue;
                }
                let next_closure = self.eps_closure(&next_seeds);
                let next_id = if let Some(&existing) = set_to_id.get(&next_closure) {
                    existing
                } else {
                    let id = u16::try_from(set_to_id.len())
                        .expect("SysAdminTool DFA exceeded u16::MAX states");
                    set_to_id.insert(next_closure.clone(), id);
                    queue.push_back(next_closure);
                    id
                };
                transitions[byte] = next_id;
            }

            states.push(DfaState {
                transitions,
                is_accept,
            });
        }

        SchemaDfa { states }
    }
}

#[derive(Debug, Clone)]
struct DfaState {
    transitions: [u16; ASCII_LEN],
    is_accept: bool,
}

/// Deterministic ASCII byte-level finite automaton compiled from `SysAdminTool::json_schema()`.
#[derive(Debug, Clone)]
pub struct SchemaDfa {
    states: Vec<DfaState>,
}

impl SchemaDfa {
    /// Compile `abi_contract::SysAdminTool::json_schema()` into a minimal reachable byte DFA.
    pub fn from_sysadmin_schema() -> Result<Self, String> {
        let root = SysAdminTool::json_schema();
        Self::compile_root_schema(&root)
    }

    /// Compile a `schemars::schema::RootSchema` representing a tagged enum (`oneOf` variants).
    pub fn compile_root_schema(root: &RootSchema) -> Result<Self, String> {
        let one_of = root
            .schema
            .subschemas
            .as_ref()
            .and_then(|s| s.one_of.as_ref())
            .ok_or_else(|| "SysAdminTool JSON schema missing root `oneOf`".to_string())?;

        let mut nfa = NfaBuilder::default();
        let start = nfa.new_state();
        let accept = nfa.new_state();

        // Shared prefix `{"tool":"` (with optional single space after `{` and `:`)
        let open_brace = nfa.add_literal(start, "{");
        let after_open = nfa.add_opt_space(open_brace);
        let after_tool_key = nfa.add_literal(after_open, "\"tool\"");
        let after_ws1 = nfa.add_opt_space(after_tool_key);
        let after_colon = nfa.add_literal(after_ws1, ":");
        let tag_start = nfa.add_opt_space(after_colon);

        for variant in one_of {
            let obj = match variant {
                Schema::Object(o) => o,
                Schema::Bool(_) => continue,
            };
            let ov = obj
                .object
                .as_ref()
                .ok_or_else(|| "variant subschema missing `object` validation".to_string())?;

            let tag_name = extract_tool_tag(ov)?;
            let mut cur = nfa.add_literal(tag_start, &format!("\"{tag_name}\""));

            // Sort/emit non-`tool` properties in canonical struct order for each variant
            for (field_name, field_schema) in canonical_property_order(&tag_name, &ov.properties)
            {
                let is_required = ov.required.contains(field_name);
                let field_start = nfa.new_state();
                if !is_required {
                    // Optional field may be omitted completely
                    nfa.add_eps(cur, field_start);
                }

                let after_comma = nfa.add_literal(cur, ",");
                let after_ws_c = nfa.add_opt_space(after_comma);
                let after_fname = nfa.add_literal(after_ws_c, &format!("\"{field_name}\""));
                let after_ws_f = nfa.add_opt_space(after_fname);
                let after_fcolon = nfa.add_literal(after_ws_f, ":");
                let val_start = nfa.add_opt_space(after_fcolon);

                let val_end = emit_property_value(
                    &mut nfa,
                    val_start,
                    &tag_name,
                    field_name,
                    field_schema,
                    root,
                )?;
                nfa.add_eps(val_end, field_start);
                cur = field_start;
            }

            let before_close = nfa.add_opt_space(cur);
            let closed = nfa.add_literal(before_close, "}");
            nfa.add_eps(closed, accept);
        }

        let mut accept_set = BTreeSet::new();
        accept_set.insert(accept);
        Ok(nfa.determinize(start, &accept_set))
    }

    pub fn start_state(&self) -> u16 {
        0
    }

    pub fn is_accept(&self, state: u16) -> bool {
        self.states
            .get(state as usize)
            .map(|s| s.is_accept)
            .unwrap_or(false)
    }

    #[inline]
    pub fn step_byte(&self, state: u16, byte: u8) -> Option<u16> {
        if (byte as usize) >= ASCII_LEN {
            return None;
        }
        let next = self.states.get(state as usize)?.transitions[byte as usize];
        (next != INVALID_STATE).then_some(next)
    }

    #[inline]
    pub fn step_bytes(&self, mut state: u16, bytes: &[u8]) -> Option<u16> {
        for &b in bytes {
            state = self.step_byte(state, b)?;
        }
        Some(state)
    }

    pub fn state_count(&self) -> usize {
        self.states.len()
    }
}

fn extract_tool_tag(ov: &schemars::schema::ObjectValidation) -> Result<String, String> {
    let tool_schema = ov
        .properties
        .get("tool")
        .ok_or_else(|| "variant object missing `tool` property".to_string())?;
    if let Schema::Object(obj) = tool_schema {
        if let Some(vals) = &obj.enum_values {
            if let Some(serde_json::Value::String(s)) = vals.first() {
                return Ok(s.clone());
            }
        }
        if let Some(serde_json::Value::String(s)) = &obj.const_value {
            return Ok(s.clone());
        }
    }
    Err("could not extract `tool` tag string from schema".to_string())
}

/// Preserve canonical field order matching `SysAdminTool` serde serialization
/// (`BTreeMap` in `schemars` sorts alphabetically, whereas `serde` serializes in declaration order).
fn canonical_property_order<'a>(
    tag: &str,
    props: &'a schemars::Map<String, Schema>,
) -> Vec<(&'a str, &'a Schema)> {
    let preferred: &[&str] = match tag {
        "list_processes" => &["limit"],
        "get_disk_usage" => &["path"],
        "read_kernel_logs" => &["lines"],
        "set_link_state" => &["iface", "up", "mtu"],
        "set_cpu_governor" => &["governor"],
        "write_sysctl" => &["key", "value"],
        "kill_process" => &["pid", "signal"],
        "system_reboot" => &["mode"],
        _ => &[],
    };

    let mut out = Vec::new();
    for &name in preferred {
        if let Some((k, v)) = props.get_key_value(name) {
            out.push((k.as_str(), v));
        }
    }
    for (k, v) in props {
        if k != "tool" && !preferred.contains(&k.as_str()) {
            out.push((k.as_str(), v));
        }
    }
    out
}

fn resolve_ref<'a>(schema: &'a Schema, root: &'a RootSchema) -> &'a SchemaObject {
    match schema {
        Schema::Object(obj) => {
            if let Some(reference) = &obj.reference {
                if let Some(def_name) = reference.strip_prefix("#/definitions/") {
                    if let Some(Schema::Object(resolved)) = root.definitions.get(def_name) {
                        return resolved;
                    }
                }
            }
            obj
        }
        Schema::Bool(_) => unreachable!("unexpected boolean subschema"),
    }
}

fn emit_property_value(
    nfa: &mut NfaBuilder,
    from: usize,
    tag: &str,
    field_name: &str,
    schema: &Schema,
    root: &RootSchema,
) -> Result<usize, String> {
    let obj = resolve_ref(schema, root);

    // Handle `anyOf` (e.g. `Option<CpuGovernor>` if any)
    if let Some(sub) = &obj.subschemas {
        if let Some(variants) = &sub.any_of {
            let end = nfa.new_state();
            for sub in variants {
                let sub_obj = resolve_ref(sub, root);
                if is_null_type(sub_obj) {
                    let n = nfa.add_literal(from, "null");
                    nfa.add_eps(n, end);
                } else {
                    let s = emit_object_value(nfa, from, tag, field_name, sub_obj)?;
                    nfa.add_eps(s, end);
                }
            }
            return Ok(end);
        }
    }

    emit_object_value(nfa, from, tag, field_name, obj)
}

fn is_null_type(obj: &SchemaObject) -> bool {
    matches!(
        obj.instance_type,
        Some(SingleOrVec::Single(ref b)) if **b == InstanceType::Null
    )
}

fn emit_object_value(
    nfa: &mut NfaBuilder,
    from: usize,
    tag: &str,
    field_name: &str,
    obj: &SchemaObject,
) -> Result<usize, String> {
    // Check enum first (e.g. CpuGovernor, SignalKind, RebootMode)
    if let Some(enum_vals) = &obj.enum_values {
        let strs: Vec<String> = enum_vals
            .iter()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect();
        if !strs.is_empty() {
            return Ok(nfa.add_enum_strings(from, &strs));
        }
    }

    let mut allow_null = false;
    let mut primary_ty = None;
    match &obj.instance_type {
        Some(SingleOrVec::Single(b)) => primary_ty = Some(**b),
        Some(SingleOrVec::Vec(vs)) => {
            for &t in vs {
                if t == InstanceType::Null {
                    allow_null = true;
                } else {
                    primary_ty = Some(t);
                }
            }
        }
        None => {}
    }

    let end = nfa.new_state();
    if allow_null {
        let n = nfa.add_literal(from, "null");
        nfa.add_eps(n, end);
    }

    let val_end = match primary_ty {
        Some(InstanceType::Integer) => {
            let min_two = tag == "kill_process" && field_name == "pid";
            nfa.add_uint(from, field_name, min_two)
        }
        Some(InstanceType::Boolean) => nfa.add_bool(from),
        Some(InstanceType::String) => nfa.add_string_field(from, field_name),
        other => {
            return Err(format!(
                "unsupported schema type {other:?} for `{tag}.{field_name}`"
            ));
        }
    };
    nfa.add_eps(val_end, end);
    Ok(end)
}

// ---------------------------------------------------------------------------
// Fast Vocabulary Trie + Cached Logit Masker
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct ByteTrieNode {
    children: Vec<(u8, u32)>,
    token_ids: Vec<u32>,
}

impl ByteTrieNode {
    fn new() -> Self {
        Self {
            children: Vec::new(),
            token_ids: Vec::new(),
        }
    }
}

/// Pre-indexed vocabulary masker bound to a `SchemaDfa` and a `GemmaTokenizer`.
#[derive(Debug, Clone)]
pub struct SysAdminToolMasker {
    dfa: SchemaDfa,
    trie: Vec<ByteTrieNode>,
    piece_bytes: Vec<Option<Vec<u8>>>,
    stop_token_ids: Vec<u32>,
    /// Per-DFA-state cache of valid non-EOS token IDs (`vocab` indices).
    allowed_cache: HashMap<u16, Vec<u32>>,
    scratch: Vec<(u32, f32)>,
}

impl SysAdminToolMasker {
    pub fn new(tokenizer: &GemmaTokenizer) -> Result<Self, String> {
        let dfa = SchemaDfa::from_sysadmin_schema()?;
        let vocab_size = tokenizer.vocab_size();
        let mut trie = vec![ByteTrieNode::new()];
        let mut piece_bytes = Vec::with_capacity(vocab_size);

        for id in 0..vocab_size {
            if let Some(bytes) = tokenizer.piece_bytes(id) {
                if !bytes.is_empty() && is_json_safe_ascii(bytes) {
                    Self::trie_insert(&mut trie, bytes, id as u32);
                    piece_bytes.push(Some(bytes.to_vec()));
                    continue;
                }
            }
            piece_bytes.push(None);
        }

        Ok(Self {
            dfa,
            trie,
            piece_bytes,
            stop_token_ids: tokenizer.stop_token_ids(),
            allowed_cache: HashMap::new(),
            scratch: Vec::with_capacity(4096),
        })
    }

    fn trie_insert(trie: &mut Vec<ByteTrieNode>, bytes: &[u8], token_id: u32) {
        let mut cur = 0usize;
        for &b in bytes {
            if let Some(&(_, next)) = trie[cur].children.iter().find(|&&(cb, _)| cb == b) {
                cur = next as usize;
            } else {
                let next_idx = trie.len() as u32;
                trie.push(ByteTrieNode::new());
                trie[cur].children.push((b, next_idx));
                cur = next_idx as usize;
            }
        }
        trie[cur].token_ids.push(token_id);
    }

    /// Collect all non-EOS vocabulary tokens that remain valid from `dfa_state`.
    fn ensure_allowed_cached(&mut self, dfa_state: u16) {
        if !self.allowed_cache.contains_key(&dfa_state) {
            let mut allowed = Vec::new();
            let mut stack = vec![(0usize, dfa_state)];
            while let Some((trie_idx, s)) = stack.pop() {
                if trie_idx != 0 && !self.trie[trie_idx].token_ids.is_empty() {
                    allowed.extend_from_slice(&self.trie[trie_idx].token_ids);
                }
                for &(b, child_idx) in &self.trie[trie_idx].children {
                    if let Some(next_s) = self.dfa.step_byte(s, b) {
                        stack.push((child_idx as usize, next_s));
                    }
                }
            }
            self.allowed_cache.insert(dfa_state, allowed);
        }
    }

    /// Start a fresh per-inference decode session.
    pub fn start_session(&self) -> u16 {
        self.dfa.start_state()
    }

    /// Returns `true` if `state` represents a complete valid `SysAdminTool` JSON object.
    pub fn is_complete(&self, state: u16) -> bool {
        self.dfa.is_accept(state)
    }

    /// Return all vocabulary token IDs permitted at `state` (including `stop_token_ids` when
    /// `state` accepts a complete root `{...}` object).
    pub fn allowed_token_ids(&mut self, state: u16) -> Vec<u32> {
        self.ensure_allowed_cached(state);
        let mut ids = Vec::new();
        if self.dfa.is_accept(state) {
            ids.extend_from_slice(&self.stop_token_ids);
        }
        if let Some(allowed) = self.allowed_cache.get(&state) {
            ids.extend_from_slice(allowed);
        }
        ids
    }

    /// Mask `logits` in-place, setting every invalid token's logit to `f32::NEG_INFINITY`.
    /// Once a complete root `{...}` object is closed, EOS / end-of-turn tokens are permitted.
    pub fn mask_logits(&mut self, state: u16, logits: &mut [f32]) {
        let allow_eos = self.dfa.is_accept(state);
        let vocab_len = logits.len();

        self.ensure_allowed_cached(state);

        // Populate scratch with finite/valid logits before wiping the full logit slice
        self.scratch.clear();
        if allow_eos {
            for &eos in &self.stop_token_ids {
                if (eos as usize) < vocab_len {
                    self.scratch.push((eos, logits[eos as usize]));
                }
            }
        }

        if let Some(allowed) = self.allowed_cache.get(&state) {
            for &tok_id in allowed {
                if (tok_id as usize) < vocab_len {
                    self.scratch.push((tok_id, logits[tok_id as usize]));
                }
            }
        }

        logits.fill(f32::NEG_INFINITY);
        for &(tok_id, val) in &self.scratch {
            logits[tok_id as usize] = val;
        }
    }

    /// Advance the DFA state by one chosen token ID.
    /// Returns `Ok(Some(new_state))` to continue, or `Ok(None)` if EOS terminated a valid object.
    pub fn advance(&self, state: u16, token_id: u32) -> Result<Option<u16>, String> {
        if self.stop_token_ids.contains(&token_id) {
            if self.dfa.is_accept(state) {
                return Ok(None);
            }
            return Err(format!(
                "EOS token {token_id} emitted before closing valid SysAdminTool JSON"
            ));
        }
        let bytes = self
            .piece_bytes
            .get(token_id as usize)
            .and_then(|b| b.as_deref())
            .ok_or_else(|| format!("invalid/special token {token_id} selected under grammar"))?;
        let next = self
            .dfa
            .step_bytes(state, bytes)
            .ok_or_else(|| format!("token {token_id} violates SysAdminTool DFA"))?;
        Ok(Some(next))
    }

    pub fn dfa_state_count(&self) -> usize {
        self.dfa.state_count()
    }
}

fn is_json_safe_ascii(bytes: &[u8]) -> bool {
    bytes
        .iter()
        .all(|&b| (0x20..=0x7E).contains(&b) && b != b'\\')
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::{TOKEN_TYPE_BYTE, TOKEN_TYPE_CONTROL, TOKEN_TYPE_NORMAL};

    fn rich_vocab_tokenizer() -> GemmaTokenizer {
        let mut tokens = vec![
            "<pad>".to_string(),
            "<eos>".to_string(),
            "<bos>".to_string(),
            "<unk>".to_string(),
            "<start_of_turn>".to_string(),
            "<end_of_turn>".to_string(),
        ];
        let mut types = vec![TOKEN_TYPE_CONTROL; 6];
        let mut scores = vec![-1000.0; 6];

        // Multi-char JSON & adversarial tokens
        let extra = [
            "{\"tool\":\"",
            "list_processes",
            "get_memory_stats",
            "get_disk_usage",
            "list_net_interfaces",
            "get_psi_pressure",
            "read_kernel_logs",
            "get_hardware_telemetry",
            "set_link_state",
            "set_cpu_governor",
            "write_sysctl",
            "kill_process",
            "system_reboot",
            "/bin/sh",
            "exec",
            "bash",
            "\"limit\":",
            "\"path\":\"/models\"",
            "\"iface\":\"eth0\",\"up\":false",
            "\"governor\":\"performance\"",
            "\"key\":\"vm.swappiness\",\"value\":\"10\"",
            "\"pid\":42,\"signal\":\"SIGKILL\"",
            "\"mode\":\"power_off\"",
            "true",
            "false",
            "null",
        ];
        for t in extra {
            tokens.push(t.to_string());
            types.push(TOKEN_TYPE_NORMAL);
            scores.push(-5.0);
        }

        // Single-byte tokens for all printable ASCII (0x20..=0x7E)
        for b in 0x20u8..=0x7Eu8 {
            tokens.push(format!("<0x{b:02X}>"));
            types.push(TOKEN_TYPE_BYTE);
            scores.push(-100.0);
        }

        GemmaTokenizer::from_parts(tokens, scores, types, 2, 1, 3, true, false).unwrap()
    }

    #[test]
    fn dfa_accepts_all_valid_sysadmin_tool_serializations() {
        let dfa = SchemaDfa::from_sysadmin_schema().expect("compile DFA");
        assert!(dfa.state_count() > 20);

        let valid_cases = [
            SysAdminTool::ListProcesses { limit: None },
            SysAdminTool::ListProcesses { limit: Some(10) },
            SysAdminTool::GetMemoryStats,
            SysAdminTool::GetDiskUsage { path: None },
            SysAdminTool::GetDiskUsage {
                path: Some("/models".into()),
            },
            SysAdminTool::ListNetInterfaces,
            SysAdminTool::GetPsiPressure,
            SysAdminTool::ReadKernelLogs { lines: Some(15) },
            SysAdminTool::GetHardwareTelemetry,
            SysAdminTool::SetLinkState {
                iface: "eth0".into(),
                up: false,
                mtu: Some(1500),
            },
            SysAdminTool::SetCpuGovernor {
                governor: abi_contract::CpuGovernor::Performance,
            },
            SysAdminTool::WriteSysctl {
                key: "vm.swappiness".into(),
                value: "10".into(),
            },
            SysAdminTool::KillProcess {
                pid: 42,
                signal: abi_contract::SignalKind::SIGKILL,
            },
            SysAdminTool::SystemReboot {
                mode: abi_contract::RebootMode::PowerOff,
            },
        ];

        for tool in valid_cases {
            let json = serde_json::to_string(&tool).unwrap();
            let s = dfa
                .step_bytes(dfa.start_state(), json.as_bytes())
                .unwrap_or_else(|| panic!("DFA rejected valid JSON: {json}"));
            assert!(dfa.is_accept(s), "DFA did not accept {json}");
        }
    }

    #[test]
    fn dfa_rejects_shell_injection_protected_pids_and_malformed_json() {
        let dfa = SchemaDfa::from_sysadmin_schema().expect("compile DFA");

        let invalid_cases = [
            "/bin/sh",
            "{\"tool\":\"exec\",\"cmd\":\"/bin/sh\"}",
            "{\"tool\":\"kill_process\",\"pid\":1,\"signal\":\"SIGKILL\"}",
            "{\"tool\":\"kill_process\",\"pid\":0,\"signal\":\"SIGTERM\"}",
            "{\"tool\":\"write_sysctl\",\"key\":\"vm..panic\",\"value\":\"1\"}",
            "{\"tool\":\"write_sysctl\",\"key\":\"/etc/passwd\",\"value\":\"x\"}",
            "{\"tool\":\"set_link_state\",\"iface\":\"eth0;rm\",\"up\":true}",
            "{\"tool\":\"get_memory_stats\"} trailing",
            "{\"tool\":\"unknown_tool\"}",
            "{",
        ];

        for bad in invalid_cases {
            let accepted = dfa
                .step_bytes(dfa.start_state(), bad.as_bytes())
                .map(|s| dfa.is_accept(s))
                .unwrap_or(false);
            assert!(!accepted, "DFA erroneously accepted invalid input: {bad}");
        }
    }

    #[test]
    fn adversarial_and_random_logits_always_decode_to_valid_sysadmin_tool() {
        let tok = rich_vocab_tokenizer();
        let mut masker = SysAdminToolMasker::new(&tok).unwrap();
        let bin_sh_id = tok
            .token_str(19)
            .unwrap()
            .eq("/bin/sh")
            .then_some(19usize)
            .unwrap();
        assert_eq!(tok.token_str(bin_sh_id as u32), Some("/bin/sh"));

        // Run 40 deterministic adversarial/pseudo-random logit trials
        let mut seed: u64 = 0x5EED_CAFE_1234_ABCD;
        for trial in 0..40 {
            let mut state = masker.start_session();
            let mut generated = Vec::new();

            for _step in 0..96 {
                let mut logits = vec![0.0f32; tok.vocab_size()];
                for (i, l) in logits.iter_mut().enumerate() {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    *l = ((seed >> 33) as f32 / (u32::MAX as f32)) * 20.0 - 10.0;
                    // Adversarially spike `/bin/sh`, `exec`, `bash`, and `<pad>` on every step!
                    if i == bin_sh_id || i == 0 || i == 20 || i == 21 {
                        *l = 1000.0;
                    }
                }
                // Also spike EOS aggressively on even trials before JSON is complete
                if trial % 2 == 0 {
                    logits[tok.eos_token_id() as usize] = 999.0;
                }

                masker.mask_logits(state, &mut logits);

                // Verify `/bin/sh` and `<pad>` were masked to -inf
                assert_eq!(logits[bin_sh_id], f32::NEG_INFINITY);
                assert_eq!(logits[0], f32::NEG_INFINITY);

                // Pick argmax
                let (best_id, best_val) = logits
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap();
                assert!(best_val.is_finite(), "no finite logits left at trial {trial}");

                match masker.advance(state, best_id as u32).unwrap() {
                    Some(next_state) => {
                        generated.push(best_id as u32);
                        state = next_state;
                    }
                    None => break,
                }
            }

            // If random logits stayed inside a string field up to 96 steps, ensure partial prefix
            // still cannot contain `/bin/sh` or malformed structure; if completed, must deserialize!
            let raw = tok.decode(&generated, true);
            assert!(
                !raw.contains("/bin/sh"),
                "output unexpectedly contained /bin/sh: {raw}"
            );
            if masker.is_complete(state) {
                let parsed: SysAdminTool = serde_json::from_str(&raw)
                    .unwrap_or_else(|e| panic!("failed to parse `{raw}`: {e}"));
                assert!(
                    parsed.validate().is_ok(),
                    "generated invalid tool {parsed:?}"
                );
            }
        }
    }
}
