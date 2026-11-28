//! Pure-Rust SentencePiece/GGUF tokenizer extracted directly from `gguf_file::Content` metadata.
//!
//! Zero external `tokenizer.json`, zero C/C++ FFI (`esaxx-rs` / `onig_sys`).

use candle_core::quantized::gguf_file;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

/// GGUF `tokenizer.ggml.token_type` constants (matching `llama_token_type`).
pub const TOKEN_TYPE_NORMAL: u32 = 1;
pub const TOKEN_TYPE_UNKNOWN: u32 = 2;
pub const TOKEN_TYPE_CONTROL: u32 = 3;
pub const TOKEN_TYPE_USER_DEFINED: u32 = 4;
pub const TOKEN_TYPE_UNUSED: u32 = 5;
pub const TOKEN_TYPE_BYTE: u32 = 6;

const SPIECE_UNDERLINE: char = '\u{2581}'; // '▁'

/// Pure-Rust SentencePiece BPE tokenizer loaded from GGUF metadata.
#[derive(Debug, Clone)]
pub struct GemmaTokenizer {
    token_data: String,
    token_spans: Vec<(u32, u16)>,
    scores: Vec<f32>,
    token_types: Vec<u32>,
    /// Contiguous arena of decoded raw bytes for non-special tokens (`len == 0` for Control/Unknown/Unused).
    piece_data: Vec<u8>,
    piece_spans: Vec<(u32, u16)>,
    bos_token_id: u32,
    eos_token_id: u32,
    unk_token_id: u32,
    start_of_turn_token: String,
    end_of_turn_token: String,
    end_of_turn_id: Option<u32>,
    add_bos_token: bool,
    add_space_prefix: bool,
    /// Flat open-addressed hash table (`u32::MAX` = empty) indexing `token_spans` into `token_data`
    /// with zero per-token heap `String` allocations.
    vocab_slots: Vec<u32>,
    vocab_mask: usize,
    byte_tokens: [Option<u32>; 256],
    /// Special/control token literals sorted descending by length for exact matching during encode.
    special_literals: Vec<(String, u32)>,
}

#[inline]
fn hash_token_bytes(bytes: &[u8]) -> usize {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    (h ^ (h >> 32)) as usize
}

fn value_to_u32(v: &gguf_file::Value) -> Option<u32> {
    use gguf_file::Value::*;
    match v {
        U8(x) => Some(*x as u32),
        I8(x) => (*x >= 0).then_some(*x as u32),
        U16(x) => Some(*x as u32),
        I16(x) => (*x >= 0).then_some(*x as u32),
        U32(x) => Some(*x),
        I32(x) => (*x >= 0).then_some(*x as u32),
        U64(x) => u32::try_from(*x).ok(),
        I64(x) => u32::try_from(*x).ok(),
        _ => None,
    }
}

fn parse_byte_token(tok: &str) -> Option<u8> {
    if tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>') {
        u8::from_str_radix(&tok[3..5], 16).ok()
    } else {
        None
    }
}

impl GemmaTokenizer {
    /// Construct a `GemmaTokenizer` from GGUF metadata (`tokenizer.ggml.*`).
    pub fn from_gguf(ct: &gguf_file::Content) -> Result<Self, String> {
        let tokens_val = ct
            .metadata
            .get("tokenizer.ggml.tokens")
            .ok_or_else(|| "missing GGUF key `tokenizer.ggml.tokens`".to_string())?;
        let tokens_arr = tokens_val
            .to_vec()
            .map_err(|e| format!("invalid `tokenizer.ggml.tokens`: {e}"))?;

        let vocab_size = tokens_arr.len();
        if vocab_size == 0 {
            return Err("GGUF vocabulary is empty".to_string());
        }
        let mut token_refs: Vec<&str> = Vec::with_capacity(vocab_size);
        for (idx, val) in tokens_arr.iter().enumerate() {
            let s = val
                .to_string()
                .map_err(|e| format!("token {idx} is not a string: {e}"))?;
            token_refs.push(s.as_str());
        }

        let scores: Vec<f32> = match ct.metadata.get("tokenizer.ggml.scores") {
            Some(v) => {
                let arr = v
                    .to_vec()
                    .map_err(|e| format!("invalid `tokenizer.ggml.scores`: {e}"))?;
                arr.iter()
                    .enumerate()
                    .map(|(i, x)| match x {
                        gguf_file::Value::F32(f) => *f,
                        gguf_file::Value::F64(f) => *f as f32,
                        _ => -(i as f32),
                    })
                    .collect()
            }
            None => (0..vocab_size).map(|i| -(i as f32)).collect(),
        };
        if scores.len() != vocab_size {
            return Err(format!(
                "tokenizer.ggml.scores length {} != vocab size {}",
                scores.len(),
                vocab_size
            ));
        }

        let token_types: Vec<u32> = match ct.metadata.get("tokenizer.ggml.token_type") {
            Some(v) => {
                let arr = v
                    .to_vec()
                    .map_err(|e| format!("invalid `tokenizer.ggml.token_type`: {e}"))?;
                arr.iter()
                    .enumerate()
                    .map(|(i, x)| {
                        value_to_u32(x).unwrap_or_else(|| infer_token_type(token_refs[i]))
                    })
                    .collect()
            }
            None => token_refs.iter().map(|t| infer_token_type(t)).collect(),
        };
        if token_types.len() != vocab_size {
            return Err(format!(
                "tokenizer.ggml.token_type length {} != vocab size {}",
                token_types.len(),
                vocab_size
            ));
        }

        let bos_token_id = ct
            .metadata
            .get("tokenizer.ggml.bos_token_id")
            .and_then(value_to_u32)
            .unwrap_or(2);
        let eos_token_id = ct
            .metadata
            .get("tokenizer.ggml.eos_token_id")
            .and_then(value_to_u32)
            .unwrap_or(1);
        let unk_token_id = ct
            .metadata
            .get("tokenizer.ggml.unknown_token_id")
            .and_then(value_to_u32)
            .unwrap_or(3);
        let add_bos_token = ct
            .metadata
            .get("tokenizer.ggml.add_bos_token")
            .and_then(|v| v.to_bool().ok())
            .unwrap_or(true);
        let add_space_prefix = ct
            .metadata
            .get("tokenizer.ggml.add_space_prefix")
            .and_then(|v| v.to_bool().ok())
            .unwrap_or(false);

        Self::from_str_slices(
            &token_refs,
            scores,
            token_types,
            bos_token_id,
            eos_token_id,
            unk_token_id,
            add_bos_token,
            add_space_prefix,
        )
    }

    /// Construct directly from raw vocabulary vectors (used by unit tests).
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        tokens: Vec<String>,
        scores: Vec<f32>,
        token_types: Vec<u32>,
        bos_token_id: u32,
        eos_token_id: u32,
        unk_token_id: u32,
        add_bos_token: bool,
        add_space_prefix: bool,
    ) -> Result<Self, String> {
        let refs: Vec<&str> = tokens.iter().map(String::as_str).collect();
        Self::from_str_slices(
            &refs,
            scores,
            token_types,
            bos_token_id,
            eos_token_id,
            unk_token_id,
            add_bos_token,
            add_space_prefix,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_str_slices(
        tokens: &[&str],
        scores: Vec<f32>,
        token_types: Vec<u32>,
        bos_token_id: u32,
        eos_token_id: u32,
        unk_token_id: u32,
        add_bos_token: bool,
        add_space_prefix: bool,
    ) -> Result<Self, String> {
        let vocab_size = tokens.len();
        let mut token_data = String::with_capacity(vocab_size * 6);
        let mut token_spans = Vec::with_capacity(vocab_size);
        let mut piece_data = Vec::with_capacity(vocab_size * 6);
        let mut piece_spans = Vec::with_capacity(vocab_size);
        let mut byte_tokens = [None; 256];
        let cap = (vocab_size.saturating_mul(2)).next_power_of_two().max(16);
        let vocab_mask = cap - 1;
        let mut vocab_slots = vec![u32::MAX; cap];
        let mut special_map: HashMap<String, u32> = HashMap::new();
        let mut decoded_buf = String::with_capacity(64);

        for (id, &tok) in tokens.iter().enumerate() {
            let ty = token_types[id];
            let id_u32 = id as u32;

            let t_start = token_data.len() as u32;
            let t_len = tok.len().min(u16::MAX as usize);
            let tok_slice = &tok[..t_len];
            token_data.push_str(tok_slice);
            token_spans.push((t_start, t_len as u16));

            let mut p_span = (0u32, 0u16);
            match ty {
                TOKEN_TYPE_BYTE => {
                    if let Some(b) = parse_byte_token(tok) {
                        byte_tokens[b as usize].get_or_insert(id_u32);
                        let p_start = piece_data.len() as u32;
                        piece_data.push(b);
                        p_span = (p_start, 1);
                    }
                }
                TOKEN_TYPE_NORMAL | TOKEN_TYPE_USER_DEFINED => {
                    if !tok.is_empty() {
                        if ty == TOKEN_TYPE_USER_DEFINED
                            && tok.starts_with('<')
                            && tok.ends_with('>')
                            && tok.len() >= 3
                            && parse_byte_token(tok).is_none()
                        {
                            special_map.entry(tok.to_string()).or_insert(id_u32);
                        } else {
                            decoded_buf.clear();
                            for ch in tok.chars() {
                                decoded_buf.push(if ch == SPIECE_UNDERLINE { ' ' } else { ch });
                            }
                            let d_bytes = decoded_buf.as_bytes();
                            if d_bytes.len() <= u16::MAX as usize {
                                let p_start = piece_data.len() as u32;
                                piece_data.extend_from_slice(d_bytes);
                                p_span = (p_start, d_bytes.len() as u16);
                            }

                            let mut slot_idx = hash_token_bytes(tok_slice.as_bytes()) & vocab_mask;
                            loop {
                                let existing = vocab_slots[slot_idx];
                                if existing == u32::MAX {
                                    vocab_slots[slot_idx] = id_u32;
                                    break;
                                }
                                let (es, el) = token_spans[existing as usize];
                                if &token_data[es as usize..es as usize + el as usize] == tok_slice {
                                    break;
                                }
                                slot_idx = (slot_idx + 1) & vocab_mask;
                            }
                        }
                    }
                }
                TOKEN_TYPE_CONTROL => {
                    if !tok.is_empty() && !tok.starts_with("<unused") {
                        special_map.entry(tok.to_string()).or_insert(id_u32);
                    }
                }
                _ => {
                    // TOKEN_TYPE_UNKNOWN | TOKEN_TYPE_UNUSED -> excluded from piece_bytes and vocab_slots
                }
            }
            piece_spans.push(p_span);
        }
        token_data.shrink_to_fit();
        piece_data.shrink_to_fit();

        // Detect Gemma 4 (`<|turn>`/`<turn|>`) vs Gemma 2/3 (`<start_of_turn>`/`<end_of_turn>`)
        let (start_of_turn_token, end_of_turn_token, end_of_turn_id) =
            if let (Some(&s), Some(&e)) = (special_map.get("<|turn>"), special_map.get("<turn|>"))
            {
                let _ = s;
                ("<|turn>".to_string(), "<turn|>".to_string(), Some(e))
            } else if let Some(&e) = special_map.get("<end_of_turn>") {
                (
                    "<start_of_turn>".to_string(),
                    "<end_of_turn>".to_string(),
                    Some(e),
                )
            } else {
                let e = (0..token_spans.len())
                    .find(|&i| {
                        let (st, ln) = token_spans[i];
                        &token_data[st as usize..st as usize + ln as usize] == "<end_of_turn>"
                    })
                    .map(|i| i as u32);
                (
                    "<start_of_turn>".to_string(),
                    "<end_of_turn>".to_string(),
                    e,
                )
            };

        let mut special_literals: Vec<(String, u32)> = special_map.into_iter().collect();
        special_literals.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));

        Ok(Self {
            token_data,
            token_spans,
            scores,
            token_types,
            piece_data,
            piece_spans,
            bos_token_id,
            eos_token_id,
            unk_token_id,
            start_of_turn_token,
            end_of_turn_token,
            end_of_turn_id,
            add_bos_token,
            add_space_prefix,
            vocab_slots,
            vocab_mask,
            byte_tokens,
            special_literals,
        })
    }

    #[inline]
    fn lookup_vocab_id(&self, piece: &str) -> Option<u32> {
        let mut idx = hash_token_bytes(piece.as_bytes()) & self.vocab_mask;
        loop {
            let slot = self.vocab_slots[idx];
            if slot == u32::MAX {
                return None;
            }
            if self.token_str(slot) == Some(piece) {
                return Some(slot);
            }
            idx = (idx + 1) & self.vocab_mask;
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.token_spans.len()
    }

    pub fn bos_token_id(&self) -> u32 {
        self.bos_token_id
    }

    pub fn eos_token_id(&self) -> u32 {
        self.eos_token_id
    }

    pub fn end_of_turn_id(&self) -> Option<u32> {
        self.end_of_turn_id
    }

    pub fn add_bos_token(&self) -> bool {
        self.add_bos_token
    }

    pub fn start_of_turn_token(&self) -> &str {
        &self.start_of_turn_token
    }

    pub fn end_of_turn_token(&self) -> &str {
        &self.end_of_turn_token
    }

    /// All token IDs that terminate generation cleanly.
    pub fn stop_token_ids(&self) -> Vec<u32> {
        let mut ids = vec![self.eos_token_id];
        if let Some(eot) = self.end_of_turn_id {
            if !ids.contains(&eot) {
                ids.push(eot);
            }
        }
        ids
    }

    pub fn token_str(&self, id: u32) -> Option<&str> {
        let &(st, ln) = self.token_spans.get(id as usize)?;
        let s = st as usize;
        Some(&self.token_data[s..s + ln as usize])
    }

    pub fn token_type(&self, id: u32) -> Option<u32> {
        self.token_types.get(id as usize).copied()
    }

    /// Raw UTF-8/byte piece emitted by `id` for normal/user-defined/byte tokens.
    /// Returns `None` for control, unknown, pad, and unused tokens.
    pub fn piece_bytes(&self, id: usize) -> Option<&[u8]> {
        let &(st, ln) = self.piece_spans.get(id)?;
        if ln == 0 {
            None
        } else {
            let s = st as usize;
            Some(&self.piece_data[s..s + ln as usize])
        }
    }

    /// Format a Gemma chat prompt (`user` turn + open `model` turn).
    pub fn format_chat_turn(&self, user_content: &str) -> String {
        format!(
            "{s}user\n{user_content}{e}\n{s}model\n",
            s = self.start_of_turn_token,
            e = self.end_of_turn_token,
        )
    }

    /// Format only the `user` turn opening prefix (for splitting system prefix vs dynamic turn).
    pub fn format_user_prefix(&self, system_prompt: &str) -> String {
        if system_prompt.starts_with("<start_of_turn>") || system_prompt.starts_with("<|turn>") {
            format!("{system_prompt}\n")
        } else {
            format!(
                "{s}user\n{system_prompt}\n",
                s = self.start_of_turn_token
            )
        }
    }

    /// Format the dynamic user message + turn close + `model` start.
    pub fn format_user_suffix(&self, dynamic_prompt: &str) -> String {
        format!(
            "{dynamic_prompt}{e}\n{s}model\n",
            s = self.start_of_turn_token,
            e = self.end_of_turn_token,
        )
    }

    /// Encode text into token IDs, matching special/control tokens first and running
    /// score-maximizing SentencePiece Viterbi DP over normal segments.
    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if add_bos {
            out.push(self.bos_token_id);
        }
        if text.is_empty() {
            return out;
        }

        let mut pos = 0usize;
        let mut is_first_normal = true;
        while pos < text.len() {
            let rest = &text[pos..];
            // Find earliest matching special token literal
            let mut next_special: Option<(usize, usize, u32)> = None;
            for (lit, id) in &self.special_literals {
                if let Some(rel) = rest.find(lit.as_str()) {
                    let cand = (rel, lit.len(), *id);
                    let replace = match next_special {
                        None => true,
                        Some((best_rel, best_len, _)) => {
                            rel < best_rel || (rel == best_rel && lit.len() > best_len)
                        }
                    };
                    if replace {
                        next_special = Some(cand);
                        if rel == 0 {
                            break;
                        }
                    }
                }
            }

            match next_special {
                Some((0, len, id)) => {
                    out.push(id);
                    pos += len;
                    is_first_normal = false;
                }
                Some((rel, len, id)) => {
                    self.encode_normal_segment(&rest[..rel], is_first_normal, &mut out);
                    out.push(id);
                    pos += rel + len;
                    is_first_normal = false;
                }
                None => {
                    self.encode_normal_segment(rest, is_first_normal, &mut out);
                    break;
                }
            }
        }
        out
    }

    fn encode_normal_segment(&self, seg: &str, is_first: bool, out: &mut Vec<u32>) {
        if seg.is_empty() {
            return;
        }
        let mut normalized = String::with_capacity(seg.len() + 4);
        if self.add_space_prefix && is_first && !seg.starts_with(' ') && !seg.starts_with('\n') {
            normalized.push(SPIECE_UNDERLINE);
        }
        for ch in seg.chars() {
            if ch == ' ' {
                normalized.push(SPIECE_UNDERLINE);
            } else {
                normalized.push(ch);
            }
        }

        #[derive(Clone, Copy)]
        struct Symbol {
            start: usize,
            end: usize,
            prev: Option<usize>,
            next: Option<usize>,
            rev: u32,
            alive: bool,
        }

        #[derive(Clone, Copy, PartialEq)]
        struct BpeCandidate {
            score: f32,
            start: usize,
            left: usize,
            right: usize,
            left_rev: u32,
            right_rev: u32,
        }

        impl Eq for BpeCandidate {}
        impl Ord for BpeCandidate {
            fn cmp(&self, other: &Self) -> Ordering {
                self.score
                    .total_cmp(&other.score)
                    .then_with(|| other.start.cmp(&self.start))
            }
        }
        impl PartialOrd for BpeCandidate {
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                Some(self.cmp(other))
            }
        }

        let mut symbols: Vec<Symbol> = normalized
            .char_indices()
            .map(|(start, ch)| Symbol {
                start,
                end: start + ch.len_utf8(),
                prev: None,
                next: None,
                rev: 0,
                alive: true,
            })
            .collect();
        if symbols.is_empty() {
            return;
        }
        for i in 0..symbols.len() {
            symbols[i].prev = i.checked_sub(1);
            if i + 1 < symbols.len() {
                symbols[i].next = Some(i + 1);
            }
        }

        let mut heap = BinaryHeap::new();
        let try_push = |left: usize,
                        right: usize,
                        symbols: &[Symbol],
                        heap: &mut BinaryHeap<BpeCandidate>| {
            let s = &normalized[symbols[left].start..symbols[right].end];
            if let Some(id) = self.lookup_vocab_id(s) {
                heap.push(BpeCandidate {
                    score: self.scores[id as usize],
                    start: symbols[left].start,
                    left,
                    right,
                    left_rev: symbols[left].rev,
                    right_rev: symbols[right].rev,
                });
            }
        };

        for i in 0..symbols.len().saturating_sub(1) {
            try_push(i, i + 1, &symbols, &mut heap);
        }

        while let Some(cand) = heap.pop() {
            let l = cand.left;
            let r = cand.right;
            if !symbols[l].alive
                || !symbols[r].alive
                || symbols[l].next != Some(r)
                || symbols[l].rev != cand.left_rev
                || symbols[r].rev != cand.right_rev
            {
                continue;
            }
            symbols[l].end = symbols[r].end;
            symbols[l].rev = symbols[l].rev.wrapping_add(1);
            let next_after = symbols[r].next;
            symbols[l].next = next_after;
            symbols[r].alive = false;
            if let Some(nn) = next_after {
                symbols[nn].prev = Some(l);
            }

            if let Some(prev) = symbols[l].prev {
                try_push(prev, l, &symbols, &mut heap);
            }
            if let Some(next) = symbols[l].next {
                try_push(l, next, &symbols, &mut heap);
            }
        }

        let mut cur = Some(0usize);
        while let Some(idx) = cur {
            let sym = symbols[idx];
            if sym.alive {
                let piece = &normalized[sym.start..sym.end];
                if let Some(id) = self.lookup_vocab_id(piece) {
                    out.push(id);
                } else {
                    for &b in piece.as_bytes() {
                        out.push(self.byte_tokens[b as usize].unwrap_or(self.unk_token_id));
                    }
                }
            }
            cur = sym.next;
        }
    }

    /// Decode token IDs back to UTF-8 text.
    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            let idx = id as usize;
            if let Some(piece) = self.piece_bytes(idx) {
                bytes.extend_from_slice(piece);
            } else if !skip_special {
                if let Some(tok) = self.token_str(id) {
                    bytes.extend_from_slice(tok.as_bytes());
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

fn infer_token_type(tok: &str) -> u32 {
    if parse_byte_token(tok).is_some() {
        TOKEN_TYPE_BYTE
    } else if matches!(
        tok,
        "<pad>" | "<eos>" | "<bos>" | "<unk>" | "<mask>" | "<start_of_turn>" | "<end_of_turn>" | "<|turn>" | "<turn|>"
    ) {
        TOKEN_TYPE_CONTROL
    } else {
        TOKEN_TYPE_NORMAL
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_tokenizer() -> GemmaTokenizer {
        let mut tokens = vec![
            "<pad>".to_string(),           // 0
            "<eos>".to_string(),           // 1
            "<bos>".to_string(),           // 2
            "<unk>".to_string(),           // 3
            "<start_of_turn>".to_string(), // 4
            "<end_of_turn>".to_string(),   // 5
            "\n".to_string(),              // 6
            "▁memory".to_string(),         // 7
            "▁is".to_string(),             // 8
            "what".to_string(),            // 9
            "▁what".to_string(),           // 10
            "{".to_string(),               // 11
            "}".to_string(),               // 12
            "\"".to_string(),              // 13
            "tool".to_string(),            // 14
            ":".to_string(),               // 15
            "get_memory_stats".to_string(),// 16
        ];
        let mut types = vec![
            TOKEN_TYPE_CONTROL,
            TOKEN_TYPE_CONTROL,
            TOKEN_TYPE_CONTROL,
            TOKEN_TYPE_CONTROL,
            TOKEN_TYPE_CONTROL,
            TOKEN_TYPE_CONTROL,
            TOKEN_TYPE_USER_DEFINED,
            TOKEN_TYPE_NORMAL,
            TOKEN_TYPE_NORMAL,
            TOKEN_TYPE_NORMAL,
            TOKEN_TYPE_NORMAL,
            TOKEN_TYPE_NORMAL,
            TOKEN_TYPE_NORMAL,
            TOKEN_TYPE_NORMAL,
            TOKEN_TYPE_NORMAL,
            TOKEN_TYPE_NORMAL,
            TOKEN_TYPE_NORMAL,
        ];
        let mut scores = vec![-1000.0; tokens.len()];
        scores[7] = -10.0;
        scores[8] = -10.0;
        scores[9] = -10.0;
        scores[10] = -10.0;
        scores[16] = -5.0;

        // Add single-character pieces and BPE intermediates so SentencePiece BPE can merge
        // `"what"`, `"▁is"`, `"▁memory"` cleanly in unit tests.
        let bpe_pieces = [
            ("w", -500.0), ("h", -500.0), ("a", -500.0), ("t", -500.0),
            ("wh", -50.0), ("at", -50.0),
            ("▁", -500.0), ("i", -500.0), ("s", -500.0),
            ("m", -500.0), ("e", -500.0), ("o", -500.0), ("r", -500.0), ("y", -500.0),
            ("▁m", -50.0), ("me", -50.0), ("mo", -50.0), ("ry", -50.0),
            ("▁me", -40.0), ("▁mem", -30.0), ("▁memo", -25.0), ("▁memor", -20.0),
            ("?", -500.0),
        ];
        for (p, sc) in bpe_pieces {
            tokens.push(p.to_string());
            types.push(TOKEN_TYPE_NORMAL);
            scores.push(sc);
        }

        for b in 0u8..=255 {
            tokens.push(format!("<0x{b:02X}>"));
            types.push(TOKEN_TYPE_BYTE);
            scores.push(-2000.0);
        }

        GemmaTokenizer::from_parts(tokens, scores, types, 2, 1, 3, true, false).unwrap()
    }

    #[test]
    fn roundtrip_encode_decode_with_special_and_byte_fallback() {
        let tok = test_tokenizer();
        let prompt = tok.format_chat_turn("what is memory?");
        let ids = tok.encode(&prompt, true);
        assert_eq!(ids[0], 2); // <bos>
        assert_eq!(ids[1], 4); // <start_of_turn>
        let decoded_plain = tok.decode(&ids, true);
        assert_eq!(decoded_plain, "user\nwhat is memory?\nmodel\n");
        let decoded_full = tok.decode(&ids, false);
        assert!(decoded_full.contains("<start_of_turn>user\nwhat is memory?<end_of_turn>"));
    }

    #[test]
    fn piece_bytes_distinguishes_normal_byte_and_control() {
        let tok = test_tokenizer();
        assert_eq!(tok.piece_bytes(0), None); // <pad>
        assert_eq!(tok.piece_bytes(1), None); // <eos>
        assert_eq!(tok.piece_bytes(4), None); // <start_of_turn>
        assert_eq!(tok.piece_bytes(7), Some(b" memory".as_slice()));
        assert_eq!(tok.piece_bytes(16), Some(b"get_memory_stats".as_slice()));
        // Byte token for '{' (0x7B)
        let brace_byte_id = (0..tok.vocab_size())
            .find(|&i| tok.token_str(i as u32) == Some("<0x7B>"))
            .unwrap();
        assert_eq!(tok.piece_bytes(brace_byte_id), Some(b"{".as_slice()));
    }
}
