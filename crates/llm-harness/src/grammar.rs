//! Deterministic JSON-Schema -> DFA/FSM Token Logit Masker for `abi_contract::SysAdminTool`.
//!
//! Compiles `SysAdminTool::json_schema()` (`schemars::schema::RootSchema`) into an ASCII
//! byte-level deterministic finite automaton (NFA -> subset-construction DFA) and builds a
//! compressed byte Trie over the vocabulary so every decode step runs in `< 0.5 ms` even
//! across a 262,144-token Gemma vocabulary.

use abi_contract::{AgentDecision, SysAdminTool, FORBIDDEN_SHELL_BINARIES, PROTECTED_FILE_PATHS};
use schemars::schema::{InstanceType, RootSchema, Schema, SchemaObject, SingleOrVec};
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::sync::{Arc, OnceLock};

use crate::tokenizer::GemmaTokenizer;

const INVALID_STATE: u16 = u16::MAX;
const ASCII_LEN: usize = 128;

// ---------------------------------------------------------------------------
// NFA -> DFA Compiler for `SysAdminTool::json_schema()`
// ---------------------------------------------------------------------------

#[derive(Default)]
struct NfaBuilder {
    transitions: Vec<Vec<(u8, usize)>>,
    eps: Vec<Vec<usize>>,
}

impl NfaBuilder {
    fn new_state(&mut self) -> usize {
        let id = self.transitions.len();
        self.transitions.push(Vec::new());
        self.eps.push(Vec::new());
        id
    }

    fn add_eps(&mut self, from: usize, to: usize) {
        self.eps[from].push(to);
    }

    fn add_byte(&mut self, from: usize, byte: u8, to: usize) {
        debug_assert!((byte as usize) < ASCII_LEN);
        self.transitions[from].push((byte, to));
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

    /// Optional single ASCII space (`' '`) after `:` and `,` (accepting both compact
    /// `serde_json::to_string` and FunctionGemma's Python `json.dumps` `": "` / `", "` spacing).
    fn add_opt_space(&mut self, from: usize) -> usize {
        let next = self.new_state();
        self.add_eps(from, next);
        self.add_byte(from, b' ', next);
        next
    }

    /// JSON bounded integer:
    /// - `chip` / `bus`: `0..=15`
    /// - `pin`: `0..=63`
    /// - `addr`: `8..=119` (`0x08..=0x77` 7-bit I2C slave addresses)
    /// - `reg` / `value`: `0..=255` (`u8`)
    /// - `len`: `1..=32` (`I2cReadReg` byte count)
    /// - `mtu`: exact IPv4/Ethernet bounds `68..=65535`
    /// - `port`: exact TCP/UDP port bounds `1..=65535`
    /// - `instance`: `1..=5` (BLE advertising instance)
    /// - `interval_ms`: `20..=10_240` (BLE advertising interval)
    /// - `duration_ms`: `100..=30_000` (BLE scan duration)
    /// - `passkey`: `0..=999_999` (BLE SMP 6-digit passkey)
    /// - `tx_power_dbm`: `-40..=20` (signed BLE TX power in dBm)
    /// - `min_two` (`pid`): `2..=999_999_999` (rejects protected PIDs 0/1 and `u32` overflow)
    /// - default (`limit`, `lines`): `0..=999_999_999`
    fn add_uint(&mut self, from: usize, field_name: &str, min_two: bool) -> usize {
        if field_name == "instance" {
            let end = self.new_state();
            self.add_bytes(from, b"12345", end);
            return end;
        }
        if field_name == "passkey" {
            let end = self.new_state();
            self.add_byte(from, b'0', end);
            let mut cur = self.new_state();
            self.add_bytes(from, b"123456789", cur);
            self.add_eps(cur, end);
            for i in 0..5 {
                let nxt = self.new_state();
                self.add_bytes(cur, b"0123456789", nxt);
                self.add_eps(nxt, end);
                if i < 4 {
                    cur = nxt;
                }
            }
            return end;
        }
        if field_name == "duration_ms" {
            let end = self.new_state();
            // 100..=9999 (3 or 4 digits starting with 1..=9)
            let d1 = self.new_state();
            self.add_bytes(from, b"123456789", d1);
            let d2 = self.new_state();
            self.add_bytes(d1, b"0123456789", d2);
            let d3 = self.new_state();
            self.add_bytes(d2, b"0123456789", d3);
            self.add_eps(d3, end);
            self.add_bytes(d3, b"0123456789", end);
            // 10000..=29999
            let p12 = self.new_state();
            self.add_bytes(from, b"12", p12);
            let mut cur = p12;
            for _ in 0..4 {
                let nxt = self.new_state();
                self.add_bytes(cur, b"0123456789", nxt);
                cur = nxt;
            }
            self.add_eps(cur, end);
            // 30000
            let p30k = self.add_literal(from, "30000");
            self.add_eps(p30k, end);
            return end;
        }
        if field_name == "interval_ms" {
            let end = self.new_state();
            // 20..=99
            let d29 = self.new_state();
            self.add_bytes(from, b"23456789", d29);
            self.add_bytes(d29, b"0123456789", end);
            // 100..=9999
            let d1 = self.new_state();
            self.add_bytes(from, b"123456789", d1);
            let d2 = self.new_state();
            self.add_bytes(d1, b"0123456789", d2);
            let d3 = self.new_state();
            self.add_bytes(d2, b"0123456789", d3);
            self.add_eps(d3, end);
            self.add_bytes(d3, b"0123456789", end);
            // 10000..=10199
            let p10 = self.add_literal(from, "10");
            let p10_01 = self.new_state();
            self.add_bytes(p10, b"01", p10_01);
            let p10_01_d = self.new_state();
            self.add_bytes(p10_01, b"0123456789", p10_01_d);
            self.add_bytes(p10_01_d, b"0123456789", end);
            // 10200..=10239
            let p102 = self.new_state();
            self.add_byte(p10, b'2', p102);
            let p102_03 = self.new_state();
            self.add_bytes(p102, b"0123", p102_03);
            self.add_bytes(p102_03, b"0123456789", end);
            // 10240
            let p10240 = self.add_literal(p102, "40");
            self.add_eps(p10240, end);
            return end;
        }
        if field_name == "tx_power_dbm" {
            let end = self.new_state();
            // 0
            self.add_byte(from, b'0', end);
            // 1..=9
            self.add_bytes(from, b"123456789", end);
            // 10..=19
            let p1 = self.new_state();
            self.add_byte(from, b'1', p1);
            self.add_bytes(p1, b"0123456789", end);
            // 20
            let p20 = self.add_literal(from, "20");
            self.add_eps(p20, end);
            // -1..=-40
            let neg = self.new_state();
            self.add_byte(from, b'-', neg);
            self.add_bytes(neg, b"123456789", end);
            let n13 = self.new_state();
            self.add_bytes(neg, b"123", n13);
            self.add_bytes(n13, b"0123456789", end);
            let n40 = self.add_literal(neg, "40");
            self.add_eps(n40, end);
            return end;
        }
        if field_name == "chip" || field_name == "bus" {
            let end = self.new_state();
            // 0..=9
            self.add_bytes(from, b"0123456789", end);
            // 10..=15
            let d1 = self.new_state();
            self.add_byte(from, b'1', d1);
            self.add_bytes(d1, b"012345", end);
            return end;
        }
        if field_name == "pin" {
            let end = self.new_state();
            // 0..=9
            self.add_bytes(from, b"0123456789", end);
            // 10..=59
            let d15 = self.new_state();
            self.add_bytes(from, b"12345", d15);
            self.add_bytes(d15, b"0123456789", end);
            // 60..=63
            let d6 = self.new_state();
            self.add_byte(from, b'6', d6);
            self.add_bytes(d6, b"0123", end);
            return end;
        }
        if field_name == "addr" {
            let end = self.new_state();
            // 8..=9
            self.add_bytes(from, b"89", end);
            // 10..=99
            let d19 = self.new_state();
            self.add_bytes(from, b"123456789", d19);
            self.add_bytes(d19, b"0123456789", end);
            // 100..=119
            let c1 = self.new_state();
            self.add_byte(from, b'1', c1);
            let c1_01 = self.new_state();
            self.add_bytes(c1, b"01", c1_01);
            self.add_bytes(c1_01, b"0123456789", end);
            return end;
        }
        if field_name == "reg" || field_name == "value" {
            let end = self.new_state();
            // 0..=9
            self.add_bytes(from, b"0123456789", end);
            // 10..=99
            let d19 = self.new_state();
            self.add_bytes(from, b"123456789", d19);
            self.add_bytes(d19, b"0123456789", end);
            // 100..=199
            let c1 = self.new_state();
            self.add_byte(from, b'1', c1);
            let c1_d = self.new_state();
            self.add_bytes(c1, b"0123456789", c1_d);
            self.add_bytes(c1_d, b"0123456789", end);
            // 200..=249
            let c2 = self.new_state();
            self.add_byte(from, b'2', c2);
            let c2_04 = self.new_state();
            self.add_bytes(c2, b"01234", c2_04);
            self.add_bytes(c2_04, b"0123456789", end);
            // 250..=255
            let c25 = self.new_state();
            self.add_byte(c2, b'5', c25);
            self.add_bytes(c25, b"012345", end);
            return end;
        }
        if field_name == "len" {
            let end = self.new_state();
            // 1..=9
            self.add_bytes(from, b"123456789", end);
            // 10..=29
            let d12 = self.new_state();
            self.add_bytes(from, b"12", d12);
            self.add_bytes(d12, b"0123456789", end);
            // 30..=32
            let d3 = self.new_state();
            self.add_byte(from, b'3', d3);
            self.add_bytes(d3, b"012", end);
            return end;
        }
        if field_name == "port" {
            let end = self.new_state();
            // 1..=9
            self.add_bytes(from, b"123456789", end);
            // 10..=9999 (2, 3, or 4 digits starting with 1..=9)
            let d1 = self.new_state();
            self.add_bytes(from, b"123456789", d1);
            let d2 = self.new_state();
            self.add_bytes(d1, b"0123456789", d2);
            self.add_eps(d2, end);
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
            // 60000..=65535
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
            let p655 = self.new_state();
            self.add_byte(p65, b'5', p655);
            let p655_02 = self.new_state();
            self.add_bytes(p655, b"012", p655_02);
            self.add_bytes(p655_02, b"0123456789", end);
            let p6553 = self.new_state();
            self.add_byte(p655, b'3', p6553);
            self.add_bytes(p6553, b"012345", end);
            return end;
        }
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

    fn add_string_field(&mut self, from: usize, tag: &str, field_name: &str) -> usize {
        let q_open = self.add_literal(from, "\"");
        let end = self.new_state();

        match field_name {
            "iface" => {
                // Non-empty interface name up to 15 chars: [a-zA-Z0-9_][a-zA-Z0-9_.-]{0,14} without '..' or '/'
                let mut non_dot = Vec::new();
                non_dot.extend(b'a'..=b'z');
                non_dot.extend(b'A'..=b'Z');
                non_dot.extend(b'0'..=b'9');
                non_dot.extend([b'_', b'-']);

                let mut prev_nd = self.new_state();
                self.add_bytes(q_open, &non_dot, prev_nd);
                let qc0 = self.add_literal(prev_nd, "\"");
                self.add_eps(qc0, end);

                let mut prev_dot: Option<usize> = None;
                for _i in 1..15 {
                    let next_nd = self.new_state();
                    let next_dot = self.new_state();
                    self.add_bytes(prev_nd, &non_dot, next_nd);
                    self.add_byte(prev_nd, b'.', next_dot);
                    if let Some(pd) = prev_dot {
                        self.add_bytes(pd, &non_dot, next_nd);
                    }
                    let qc_nd = self.add_literal(next_nd, "\"");
                    self.add_eps(qc_nd, end);
                    let qc_d = self.add_literal(next_dot, "\"");
                    self.add_eps(qc_d, end);
                    prev_nd = next_nd;
                    prev_dot = Some(next_dot);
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
                // Canonical filesystem mount path (`"/"` or `"/seg1/seg2"`): starts with `'/'`,
                // safe path chars `[a-zA-Z0-9_./-]`, disallowing `'..'`, `'//'`, and trailing `'/'`.
                let mut seg_chars = Vec::new();
                seg_chars.extend(b'a'..=b'z');
                seg_chars.extend(b'A'..=b'Z');
                seg_chars.extend(b'0'..=b'9');
                seg_chars.extend([b'_', b'-']);

                let root_slash = self.new_state();
                let normal = self.new_state();
                let sub_slash = self.new_state();
                let after_dot = self.new_state();

                self.add_byte(q_open, b'/', root_slash);
                let q_root = self.add_literal(root_slash, "\"");
                self.add_eps(q_root, end);

                self.add_bytes(root_slash, &seg_chars, normal);
                self.add_bytes(normal, &seg_chars, normal);
                self.add_byte(normal, b'/', sub_slash);
                self.add_bytes(sub_slash, &seg_chars, normal);
                self.add_byte(normal, b'.', after_dot);
                self.add_bytes(after_dot, &seg_chars, normal);

                let q_close_1 = self.add_literal(normal, "\"");
                self.add_eps(q_close_1, end);
                let q_close_2 = self.add_literal(after_dot, "\"");
                self.add_eps(q_close_2, end);
            }
            "query" => {
                // Package search query: [a-zA-Z0-9._+-]{1,48}
                let mut allowed = Vec::new();
                allowed.extend(b'a'..=b'z');
                allowed.extend(b'A'..=b'Z');
                allowed.extend(b'0'..=b'9');
                allowed.extend([b'_', b'.', b'+', b'-']);
                let mut prev = q_open;
                for _ in 0..48 {
                    let next = self.new_state();
                    self.add_bytes(prev, &allowed, next);
                    let q_close = self.add_literal(next, "\"");
                    self.add_eps(q_close, end);
                    prev = next;
                }
            }
            "name" if tag == "ble_configure_adapter" => {
                // BLE adapter name: 1..=32 printable ASCII without quotes or backslash
                let mut chars = Vec::new();
                for b in 0x20u8..=0x7Eu8 {
                    if b != b'"' && b != b'\\' {
                        chars.push(b);
                    }
                }
                let mut prev = q_open;
                for _ in 0..32 {
                    let next = self.new_state();
                    self.add_bytes(prev, &chars, next);
                    let qc = self.add_literal(next, "\"");
                    self.add_eps(qc, end);
                    prev = next;
                }
            }
            "name" => {
                // Package name: [a-zA-Z0-9_+][a-zA-Z0-9._+-]{0,47} (cannot start with '.' or '-')
                let mut first = Vec::new();
                first.extend(b'a'..=b'z');
                first.extend(b'A'..=b'Z');
                first.extend(b'0'..=b'9');
                first.extend([b'_', b'+']);
                let mut rest = first.clone();
                rest.extend([b'.', b'-']);

                let s1 = self.new_state();
                self.add_bytes(q_open, &first, s1);
                let q_close = self.add_literal(s1, "\"");
                self.add_eps(q_close, end);
                let mut prev = s1;
                for _ in 1..48 {
                    let next = self.new_state();
                    self.add_bytes(prev, &rest, next);
                    let qc = self.add_literal(next, "\"");
                    self.add_eps(qc, end);
                    prev = next;
                }
            }
            "service" => {
                // Service name: [a-zA-Z0-9_-]{1,32}
                let mut allowed = Vec::new();
                allowed.extend(b'a'..=b'z');
                allowed.extend(b'A'..=b'Z');
                allowed.extend(b'0'..=b'9');
                allowed.extend([b'_', b'-']);
                let mut prev = q_open;
                for _ in 0..32 {
                    let next = self.new_state();
                    self.add_bytes(prev, &allowed, next);
                    let q_close = self.add_literal(next, "\"");
                    self.add_eps(q_close, end);
                    prev = next;
                }
            }
            "binary" => {
                // Binary identifier: [a-zA-Z0-9_+][a-zA-Z0-9._+-]{0,31} excluding FORBIDDEN_SHELL_BINARIES
                let inner_end = self.add_identifier_excluding_shells(q_open, 32);
                let q_close = self.add_literal(inner_end, "\"");
                self.add_eps(q_close, end);
            }
            "file_path" => {
                // Managed file path under `/etc/`, `/var/www/`, or `/data/`, excluding `..`, trailing `/`,
                // `/etc/apk/keys*`, and `PROTECTED_FILE_PATHS`.
                let inner_end = self.add_managed_file_path(q_open);
                let q_close = self.add_literal(inner_end, "\"");
                self.add_eps(q_close, end);
            }
            "content" => {
                // Managed text file content (empty or safe printable ASCII, no quotes/backslash)
                let mut chars = Vec::new();
                for b in 0x20u8..=0x7Eu8 {
                    if b != b'"' && b != b'\\' {
                        chars.push(b);
                    }
                }
                let empty_close = self.add_literal(q_open, "\"");
                self.add_eps(empty_close, end);
                let body = self.new_state();
                self.add_bytes(q_open, &chars, body);
                self.add_bytes(body, &chars, body);
                let q_close = self.add_literal(body, "\"");
                self.add_eps(q_close, end);
            }
            "ssid" => {
                // Wi-Fi SSID: 1..=32 printable ASCII without quotes or backslash
                let mut chars = Vec::new();
                for b in 0x20u8..=0x7Eu8 {
                    if b != b'"' && b != b'\\' {
                        chars.push(b);
                    }
                }
                let mut prev = q_open;
                for _ in 0..32 {
                    let next = self.new_state();
                    self.add_bytes(prev, &chars, next);
                    let qc = self.add_literal(next, "\"");
                    self.add_eps(qc, end);
                    prev = next;
                }
            }
            "psk" => {
                // WPA2/WPA3-PSK passphrase: 8..=63 printable ASCII without quotes or backslash
                let mut chars = Vec::new();
                for b in 0x20u8..=0x7Eu8 {
                    if b != b'"' && b != b'\\' {
                        chars.push(b);
                    }
                }
                let mut prev = q_open;
                for i in 1..=63 {
                    let next = self.new_state();
                    self.add_bytes(prev, &chars, next);
                    if i >= 8 {
                        let qc = self.add_literal(next, "\"");
                        self.add_eps(qc, end);
                    }
                    prev = next;
                }
            }
            "script" => {
                // Script name `[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,47}` (excluding `..`)
                // OR `/data/scripts/<name>.svc0` / `/etc/svc0/scripts/<name>.svc0`.
                let mut non_dot = Vec::new();
                non_dot.extend(b'a'..=b'z');
                non_dot.extend(b'A'..=b'Z');
                non_dot.extend(b'0'..=b'9');
                non_dot.extend([b'_', b'-']);

                let mut first = Vec::new();
                first.extend(b'a'..=b'z');
                first.extend(b'A'..=b'Z');
                first.extend(b'0'..=b'9');
                first.push(b'_');

                // Bare script identifier (1..=32 chars, no `..`)
                let mut prev_nd = self.new_state();
                self.add_bytes(q_open, &first, prev_nd);
                let qc0 = self.add_literal(prev_nd, "\"");
                self.add_eps(qc0, end);

                let mut prev_dot: Option<usize> = None;
                for _ in 1..32 {
                    let next_nd = self.new_state();
                    let next_dot = self.new_state();
                    self.add_bytes(prev_nd, &non_dot, next_nd);
                    self.add_byte(prev_nd, b'.', next_dot);
                    if let Some(pd) = prev_dot {
                        self.add_bytes(pd, &non_dot, next_nd);
                    }
                    let qc_nd = self.add_literal(next_nd, "\"");
                    self.add_eps(qc_nd, end);
                    let qc_d = self.add_literal(next_dot, "\"");
                    self.add_eps(qc_d, end);
                    prev_nd = next_nd;
                    prev_dot = Some(next_dot);
                }

                // Explicit script paths under `/data/scripts/` or `/etc/svc0/scripts/` ending in `.svc0`
                for dir_prefix in ["/data/scripts/", "/etc/svc0/scripts/"] {
                    let p_st = self.add_literal(q_open, dir_prefix);
                    let mut prev = self.new_state();
                    self.add_bytes(p_st, &first, prev);
                    let ext0 = self.add_literal(prev, ".svc0\"");
                    self.add_eps(ext0, end);
                    for _ in 1..32 {
                        let nxt = self.new_state();
                        self.add_bytes(prev, &non_dot, nxt);
                        let ext = self.add_literal(nxt, ".svc0\"");
                        self.add_eps(ext, end);
                        prev = nxt;
                    }
                }
            }
            "bdaddr" => {
                // Exact 17-char MAC: [0-9a-fA-F]{2}(:[0-9a-fA-F]{2}){5}
                let hex = b"0123456789abcdefABCDEF";
                let mut cur = q_open;
                for oct in 0..6 {
                    if oct > 0 {
                        let colon = self.new_state();
                        self.add_byte(cur, b':', colon);
                        cur = colon;
                    }
                    let h1 = self.new_state();
                    self.add_bytes(cur, hex, h1);
                    let h2 = self.new_state();
                    self.add_bytes(h1, hex, h2);
                    cur = h2;
                }
                let q_close = self.add_literal(cur, "\"");
                self.add_eps(q_close, end);
            }
            "service_uuid" | "char_uuid" => {
                let uuid_end = self.add_ble_uuid_inner(q_open);
                let q_close = self.add_literal(uuid_end, "\"");
                self.add_eps(q_close, end);
            }
            "target" => {
                // 4-hex UUID or 36-char 8-4-4-4-12 UUID
                let uuid_end = self.add_ble_uuid_inner(q_open);
                let q_uuid = self.add_literal(uuid_end, "\"");
                self.add_eps(q_uuid, end);

                // "handle:0x"[non-zero 1..=4 hex]
                let h_prefix = self.add_literal(q_open, "handle:0x");
                let h_end = self.add_nonzero_hex_u16(h_prefix);
                let q_h = self.add_literal(h_end, "\"");
                self.add_eps(q_h, end);

                // "0x"[non-zero 1..=4 hex]
                let x_prefix = self.add_literal(q_open, "0x");
                let x_end = self.add_nonzero_hex_u16(x_prefix);
                let q_x = self.add_literal(x_end, "\"");
                self.add_eps(q_x, end);

                // Identifier alias `[a-zA-Z1-9_-][a-zA-Z0-9_-]{0,23}` (never starts with `'0'` so `"0x0"` is excluded)
                let mut first = Vec::new();
                first.extend(b'a'..=b'z');
                first.extend(b'A'..=b'Z');
                first.extend(b'1'..=b'9');
                first.extend([b'_', b'-']);
                let mut rest = first.clone();
                rest.push(b'0');

                let mut prev = self.new_state();
                self.add_bytes(q_open, &first, prev);
                let qc0 = self.add_literal(prev, "\"");
                self.add_eps(qc0, end);
                for _ in 1..24 {
                    let nxt = self.new_state();
                    self.add_bytes(prev, &rest, nxt);
                    let qc = self.add_literal(nxt, "\"");
                    self.add_eps(qc, end);
                    prev = nxt;
                }
            }
            "value_hex" => {
                // Bounded non-empty even-length hex pairs: ([0-9a-fA-F]{2}){1,64} (2..=128 hex chars <= MAX_BLE_GATT_HEX_CHARS)
                let hex = b"0123456789abcdefABCDEF";
                let mut prev = q_open;
                for _ in 0..64 {
                    let h1 = self.new_state();
                    let h2 = self.new_state();
                    self.add_bytes(prev, hex, h1);
                    self.add_bytes(h1, hex, h2);
                    let qc = self.add_literal(h2, "\"");
                    self.add_eps(qc, end);
                    prev = h2;
                }
            }
            "raw_adv_hex" => {
                let ltv_end = self.add_ble_ad_ltv_hex(q_open, false);
                let q_close = self.add_literal(ltv_end, "\"");
                self.add_eps(q_close, end);
            }
            "raw_scan_rsp_hex" => {
                let ltv_end = self.add_ble_ad_ltv_hex(q_open, true);
                let q_close = self.add_literal(ltv_end, "\"");
                self.add_eps(q_close, end);
            }
            "profile" => {
                // [a-zA-Z0-9_-]{1,24}
                let mut allowed = Vec::new();
                allowed.extend(b'a'..=b'z');
                allowed.extend(b'A'..=b'Z');
                allowed.extend(b'0'..=b'9');
                allowed.extend([b'_', b'-']);
                let mut prev = q_open;
                for _ in 0..24 {
                    let nxt = self.new_state();
                    self.add_bytes(prev, &allowed, nxt);
                    let qc = self.add_literal(nxt, "\"");
                    self.add_eps(qc, end);
                    prev = nxt;
                }
            }
            "filter" | "beacon_target" => {
                // 1..=32 safe ASCII `[a-zA-Z0-9_.:/-]`
                let mut allowed = Vec::new();
                allowed.extend(b'a'..=b'z');
                allowed.extend(b'A'..=b'Z');
                allowed.extend(b'0'..=b'9');
                allowed.extend([b'_', b'.', b':', b'/', b'-']);
                let mut prev = q_open;
                for _ in 0..32 {
                    let nxt = self.new_state();
                    self.add_bytes(prev, &allowed, nxt);
                    let qc = self.add_literal(nxt, "\"");
                    self.add_eps(qc, end);
                    prev = nxt;
                }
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

    /// Emit 4-hex short UUID (`[0-9a-fA-F]{4}`) or 36-char canonical UUID (`8-4-4-4-12`).
    fn add_ble_uuid_inner(&mut self, from: usize) -> usize {
        let hex = b"0123456789abcdefABCDEF";
        let end = self.new_state();
        let mut cur = from;
        for _ in 0..4 {
            let nxt = self.new_state();
            self.add_bytes(cur, hex, nxt);
            cur = nxt;
        }
        self.add_eps(cur, end);
        // Complete first 8 hex digits, then `-4-4-4-12`
        for _ in 0..4 {
            let nxt = self.new_state();
            self.add_bytes(cur, hex, nxt);
            cur = nxt;
        }
        for &seg_len in &[4usize, 4, 4, 12] {
            let dash = self.new_state();
            self.add_byte(cur, b'-', dash);
            cur = dash;
            for _ in 0..seg_len {
                let nxt = self.new_state();
                self.add_bytes(cur, hex, nxt);
                cur = nxt;
            }
        }
        self.add_eps(cur, end);
        end
    }

    /// Emit non-zero 1..=4 hex digits (`0x0001..=0xffff`, rejecting `0`, `00`, `000`, `0000`).
    fn add_nonzero_hex_u16(&mut self, from: usize) -> usize {
        let hex = b"0123456789abcdefABCDEF";
        let nz_hex = b"123456789abcdefABCDEF";
        let end = self.new_state();

        let z1 = self.new_state();
        let z2 = self.new_state();
        let z3 = self.new_state();
        let nz1 = self.new_state();
        let nz2 = self.new_state();
        let nz3 = self.new_state();
        let nz4 = self.new_state();

        self.add_byte(from, b'0', z1);
        self.add_bytes(from, nz_hex, nz1);

        self.add_byte(z1, b'0', z2);
        self.add_bytes(z1, nz_hex, nz2);
        self.add_bytes(nz1, hex, nz2);

        self.add_byte(z2, b'0', z3);
        self.add_bytes(z2, nz_hex, nz3);
        self.add_bytes(nz2, hex, nz3);

        self.add_bytes(z3, nz_hex, nz4);
        self.add_bytes(nz3, hex, nz4);

        for st in [nz1, nz2, nz3, nz4] {
            self.add_eps(st, end);
        }
        end
    }

    /// Emit bounded BLE Advertising Data LTV hex (`1..=4` elements, each `[len=01..=1f][hex^{2*len}]`),
    /// guaranteeing every accepted sequence passes `validate_ble_ad_ltv` and stays `<= 128 B <= 251 B`.
    fn add_ble_ad_ltv_hex(&mut self, from: usize, allow_empty: bool) -> usize {
        let end = self.new_state();
        if allow_empty {
            self.add_eps(from, end);
        }
        let mut cur = from;
        for _ in 0..4 {
            let elem_end = self.add_one_ltv_element(cur);
            self.add_eps(elem_end, end);
            cur = elem_end;
        }
        end
    }

    fn add_one_ltv_element(&mut self, from: usize) -> usize {
        let hex = b"0123456789abcdefABCDEF";
        let mut tail = Vec::with_capacity(63);
        for _ in 0..=62 {
            tail.push(self.new_state());
        }
        for k in 1..=62 {
            self.add_bytes(tail[k], hex, tail[k - 1]);
        }

        // First length nibble `'0'`: second nibble `'1'..='9'`, `'a'..='f'` -> 1..=15 bytes
        let n0 = self.new_state();
        self.add_byte(from, b'0', n0);
        for d in 1u8..=9 {
            self.add_byte(n0, b'0' + d, tail[2 * usize::from(d)]);
        }
        for (idx, (lo, hi)) in (b'a'..=b'f').zip(b'A'..=b'F').enumerate() {
            let len = 10 + idx;
            self.add_byte(n0, lo, tail[2 * len]);
            self.add_byte(n0, hi, tail[2 * len]);
        }

        // First length nibble `'1'`: second nibble `'0'..='9'`, `'a'..='f'` -> 16..=31 bytes
        let n1 = self.new_state();
        self.add_byte(from, b'1', n1);
        for d in 0u8..=9 {
            let len = 16 + usize::from(d);
            self.add_byte(n1, b'0' + d, tail[2 * len]);
        }
        for (idx, (lo, hi)) in (b'a'..=b'f').zip(b'A'..=b'F').enumerate() {
            let len = 26 + idx;
            self.add_byte(n1, lo, tail[2 * len]);
            self.add_byte(n1, hi, tail[2 * len]);
        }

        tail[0]
    }

    /// Emit `[a-zA-Z0-9_+][a-zA-Z0-9._+-]{0,max_len-1}` while mathematically excluding
    /// case-insensitive exact matches in `FORBIDDEN_SHELL_BINARIES`.
    fn add_identifier_excluding_shells(&mut self, from: usize, max_len: usize) -> usize {
        // Build lowercase trie over FORBIDDEN_SHELL_BINARIES
        let mut trie_children: Vec<BTreeMap<u8, usize>> = vec![BTreeMap::new()];
        let mut trie_terminal: Vec<bool> = vec![false];
        for &word in FORBIDDEN_SHELL_BINARIES {
            let mut node = 0usize;
            for &b in word.as_bytes() {
                let lc = b.to_ascii_lowercase();
                let next = if let Some(&existing) = trie_children[node].get(&lc) {
                    existing
                } else {
                    let idx = trie_children.len();
                    trie_children.push(BTreeMap::new());
                    trie_terminal.push(false);
                    trie_children[node].insert(lc, idx);
                    idx
                };
                node = next;
            }
            trie_terminal[node] = true;
        }

        let mut first_chars = Vec::new();
        first_chars.extend(b'a'..=b'z');
        first_chars.extend(b'A'..=b'Z');
        first_chars.extend(b'0'..=b'9');
        first_chars.extend([b'_', b'+']);

        let mut rest_chars = first_chars.clone();
        rest_chars.extend([b'.', b'-']);

        let end = self.new_state();
        // Map (len_used, Option<trie_node>) -> nfa_state
        // Once out of the forbidden trie (`None`), all remaining characters share a compact chain!
        let mut safe_chain = Vec::with_capacity(max_len + 1);
        for _ in 0..=max_len {
            let st = self.new_state();
            safe_chain.push(st);
        }
        for len in 1..=max_len {
            self.add_eps(safe_chain[len], end);
            if len < max_len {
                self.add_bytes(safe_chain[len], &rest_chars, safe_chain[len + 1]);
            }
        }

        // States still tracking a prefix of FORBIDDEN_SHELL_BINARIES (max forbidden len <= 8)
        let max_trie_depth = FORBIDDEN_SHELL_BINARIES
            .iter()
            .map(|w| w.len())
            .max()
            .unwrap_or(0)
            .min(max_len);
        let mut tracked: HashMap<(usize, usize), usize> = HashMap::new();
        tracked.insert((0, 0), from);

        for len in 0..max_trie_depth {
            let charset = if len == 0 { &first_chars } else { &rest_chars };
            let snapshot: Vec<((usize, usize), usize)> = tracked
                .iter()
                .filter(|((l, _), _)| *l == len)
                .map(|(&k, &v)| (k, v))
                .collect();
            for ((_, tnode), src_state) in snapshot {
                for &ch in charset {
                    let lc = ch.to_ascii_lowercase();
                    if let Some(&next_tnode) = trie_children[tnode].get(&lc) {
                        let dst_state = *tracked
                            .entry((len + 1, next_tnode))
                            .or_insert_with(|| self.new_state());
                        self.add_byte(src_state, ch, dst_state);
                        if !trie_terminal[next_tnode] {
                            self.add_eps(dst_state, end);
                        }
                    } else {
                        self.add_byte(src_state, ch, safe_chain[len + 1]);
                    }
                }
            }
        }
        // Any tracked state at `max_trie_depth` can continue into `safe_chain` if < max_len
        for ((len, _), src_state) in tracked {
            if len == max_trie_depth && len < max_len {
                self.add_bytes(src_state, &rest_chars, safe_chain[len + 1]);
            }
        }

        end
    }

    /// Emit managed file path under `/etc/`, `/var/www/`, or `/data/` without `..`, trailing `/`,
    /// `/etc/apk/keys*`, or `PROTECTED_FILE_PATHS`.
    fn add_managed_file_path(&mut self, from: usize) -> usize {
        // Safe relative path segment chars: non-dot `[a-zA-Z0-9_-]`, single `.` allowed when not `..`
        let mut seg_non_dot = Vec::new();
        seg_non_dot.extend(b'a'..=b'z');
        seg_non_dot.extend(b'A'..=b'Z');
        seg_non_dot.extend(b'0'..=b'9');
        seg_non_dot.extend([b'_', b'-']);

        let end = self.new_state();
        for &prefix in &["/var/www/", "/data/", "/etc/"] {
            let p_state = self.add_literal(from, prefix);
            if prefix == "/etc/" {
                // Exclude exact protected `/etc/...` suffixes and `/etc/apk/keys*` via prefix trie
                let forbidden_etc = [
                    "shadow",
                    "gshadow",
                    "passwd",
                    "group",
                    "ssh/ssh_host_ed25519_key",
                    "wpa_supplicant/wpa_supplicant.conf",
                    "apk/keys",
                ];
                let rel_end = self.add_rel_path_excluding(p_state, &forbidden_etc, "apk/keys");
                self.add_eps(rel_end, end);
            } else if prefix == "/data/" {
                let forbidden_data = [
                    "etc/ssh/ssh_host_ed25519_key",
                    "etc/wpa_supplicant/wpa_supplicant.conf",
                    "var/lib/svc0/ble/bonds.json",
                    "overlay/upper/var/lib/svc0/ble/bonds.json",
                ];
                let rel_end = self.add_rel_path_excluding(p_state, &forbidden_data, "");
                self.add_eps(rel_end, end);
            } else {
                let rel_end = self.add_rel_path_simple(p_state, &seg_non_dot);
                self.add_eps(rel_end, end);
            }
        }
        let _ = PROTECTED_FILE_PATHS;
        end
    }

    fn build_bounded_rel_chain(
        &mut self,
        max_len: usize,
        seg_non_dot: &[u8],
        end: usize,
    ) -> (usize, usize, usize) {
        let mut normal = Vec::with_capacity(max_len);
        let mut dot = Vec::with_capacity(max_len);
        let mut slash = Vec::with_capacity(max_len - 1);
        for _ in 0..max_len {
            normal.push(self.new_state());
            dot.push(self.new_state());
        }
        for _ in 0..(max_len - 1) {
            slash.push(self.new_state());
        }
        for i in 0..max_len {
            self.add_eps(normal[i], end);
            self.add_eps(dot[i], end);
            if i + 1 < max_len {
                self.add_bytes(normal[i], seg_non_dot, normal[i + 1]);
                self.add_byte(normal[i], b'.', dot[i + 1]);
                self.add_bytes(dot[i], seg_non_dot, normal[i + 1]);
            }
            if i + 2 < max_len {
                self.add_byte(normal[i], b'/', slash[i + 1]);
                self.add_byte(dot[i], b'/', slash[i + 1]);
            }
        }
        for i in 0..(max_len - 1) {
            self.add_bytes(slash[i], seg_non_dot, normal[i + 1]);
        }
        (normal[0], dot[0], slash[0])
    }

    fn add_rel_path_simple(&mut self, from: usize, seg_non_dot: &[u8]) -> usize {
        // Bounded (`<= 64` chars) `/` separated segments without `.` or `..` segments
        let end = self.new_state();
        let (safe_normal, _safe_dot, _safe_slash) =
            self.build_bounded_rel_chain(64, seg_non_dot, end);
        self.add_bytes(from, seg_non_dot, safe_normal);
        end
    }

    fn add_rel_path_excluding(
        &mut self,
        from: usize,
        exact_forbidden: &[&str],
        forbidden_prefix: &str,
    ) -> usize {
        let mut seg_non_dot = Vec::new();
        seg_non_dot.extend(b'a'..=b'z');
        seg_non_dot.extend(b'A'..=b'Z');
        seg_non_dot.extend(b'0'..=b'9');
        seg_non_dot.extend([b'_', b'-']);

        // Build exact trie over forbidden suffixes
        let mut trie_children: Vec<BTreeMap<u8, usize>> = vec![BTreeMap::new()];
        let mut trie_exact_bad: Vec<bool> = vec![false];
        let mut trie_prefix_bad: Vec<bool> = vec![false];

        for &w in exact_forbidden {
            let mut n = 0usize;
            for &b in w.as_bytes() {
                let nxt = if let Some(&e) = trie_children[n].get(&b) {
                    e
                } else {
                    let idx = trie_children.len();
                    trie_children.push(BTreeMap::new());
                    trie_exact_bad.push(false);
                    trie_prefix_bad.push(false);
                    trie_children[n].insert(b, idx);
                    idx
                };
                n = nxt;
            }
            trie_exact_bad[n] = true;
            if !forbidden_prefix.is_empty() && w == forbidden_prefix {
                trie_prefix_bad[n] = true;
            }
        }

        let end = self.new_state();
        let (safe_normal, safe_dot, safe_slash) =
            self.build_bounded_rel_chain(64, &seg_non_dot, end);

        let mut node_states = Vec::with_capacity(trie_children.len());
        node_states.push(from);
        for _ in 1..trie_children.len() {
            node_states.push(self.new_state());
        }

        // Collect trie paths to know last byte at each trie node
        let mut node_last_byte = vec![b'/'; trie_children.len()];
        for (parent, map) in trie_children.iter().enumerate() {
            for (&b, &child) in map {
                node_last_byte[child] = b;
                let _ = parent;
            }
        }

        for n in 0..trie_children.len() {
            if trie_prefix_bad[n] {
                // Dead-end: `/etc/apk/keys*` is completely disallowed
                continue;
            }
            let src = node_states[n];
            let last_b = node_last_byte[n];
            if n > 0 && last_b != b'/' && !trie_exact_bad[n] {
                self.add_eps(src, end);
            }
            for &ch in &seg_non_dot {
                if let Some(&nxt) = trie_children[n].get(&ch) {
                    if !trie_prefix_bad[nxt] {
                        self.add_byte(src, ch, node_states[nxt]);
                    }
                } else {
                    self.add_byte(src, ch, safe_normal);
                }
            }
            if n > 0 && last_b != b'/' && last_b != b'.' {
                if let Some(&nxt) = trie_children[n].get(&b'.') {
                    self.add_byte(src, b'.', node_states[nxt]);
                } else {
                    self.add_byte(src, b'.', safe_dot);
                }
                if let Some(&nxt) = trie_children[n].get(&b'/') {
                    self.add_byte(src, b'/', node_states[nxt]);
                } else {
                    self.add_byte(src, b'/', safe_slash);
                }
            }
        }

        end
    }

    /// Emit JSON array of `0..=6` safe CLI argument strings (`[]` or `["--port","8080"]`),
    /// or `key=value` bindings when `tag == "run_script"`.
    fn add_string_array(&mut self, from: usize, tag: &str) -> usize {
        let open_br = self.add_literal(from, "[");
        let after_open = self.add_opt_space(open_br);
        let end = self.new_state();

        // Empty array `[]`
        let empty_close = self.add_literal(after_open, "]");
        self.add_eps(empty_close, end);

        let is_kv = tag == "run_script";
        let mut prev_elem_end = if is_kv {
            self.add_kv_arg_item(after_open)
        } else {
            self.add_arg_item(after_open)
        };
        let close1 = self.add_opt_space(prev_elem_end);
        let closed1 = self.add_literal(close1, "]");
        self.add_eps(closed1, end);

        for _ in 1..6 {
            let comma = self.add_literal(prev_elem_end, ",");
            let ws = self.add_opt_space(comma);
            let elem_end = if is_kv {
                self.add_kv_arg_item(ws)
            } else {
                self.add_arg_item(ws)
            };
            let before_close = self.add_opt_space(elem_end);
            let closed = self.add_literal(before_close, "]");
            self.add_eps(closed, end);
            prev_elem_end = elem_end;
        }

        end
    }

    fn add_kv_arg_item(&mut self, from: usize) -> usize {
        let q_open = self.add_literal(from, "\"");
        let end = self.new_state();

        let mut key_first = Vec::new();
        key_first.extend(b'a'..=b'z');
        key_first.extend(b'A'..=b'Z');
        key_first.push(b'_');

        let mut key_rest = key_first.clone();
        key_rest.extend(b'0'..=b'9');

        let mut val_non_dot = Vec::new();
        val_non_dot.extend(b'a'..=b'z');
        val_non_dot.extend(b'A'..=b'Z');
        val_non_dot.extend(b'0'..=b'9');
        val_non_dot.extend([b'_', b':', b'/', b'-', b'+']);

        let k1 = self.new_state();
        self.add_bytes(q_open, &key_first, k1);
        let mut k_prev = k1;
        let eq = self.new_state();
        self.add_byte(k1, b'=', eq);
        for _ in 1..16 {
            let k_nxt = self.new_state();
            self.add_bytes(k_prev, &key_rest, k_nxt);
            self.add_byte(k_nxt, b'=', eq);
            k_prev = k_nxt;
        }

        const MAX_KV_VAL: usize = 32;
        let mut v_norm = Vec::with_capacity(MAX_KV_VAL);
        let mut v_dot = Vec::with_capacity(MAX_KV_VAL);
        for _ in 0..MAX_KV_VAL {
            v_norm.push(self.new_state());
            v_dot.push(self.new_state());
        }
        self.add_bytes(eq, &val_non_dot, v_norm[0]);
        for i in 0..MAX_KV_VAL {
            let qc1 = self.add_literal(v_norm[i], "\"");
            self.add_eps(qc1, end);
            let qc2 = self.add_literal(v_dot[i], "\"");
            self.add_eps(qc2, end);
            if i + 1 < MAX_KV_VAL {
                self.add_bytes(v_norm[i], &val_non_dot, v_norm[i + 1]);
                self.add_byte(v_norm[i], b'.', v_dot[i + 1]);
                self.add_bytes(v_dot[i], &val_non_dot, v_norm[i + 1]);
            }
        }
        end
    }

    fn add_arg_item(&mut self, from: usize) -> usize {
        let q_open = self.add_literal(from, "\"");
        let end = self.new_state();

        // Non-empty safe CLI argument (`<= 48` chars) without `..` and without `/bin/`
        let mut non_dot_non_slash = Vec::new();
        non_dot_non_slash.extend(b'a'..=b'z');
        non_dot_non_slash.extend(b'A'..=b'Z');
        non_dot_non_slash.extend(b'0'..=b'9');
        non_dot_non_slash.extend([b'_', b',', b':', b'-', b'=', b'+']);

        const MAX_ARG_LEN: usize = 48;
        let mut norm = Vec::with_capacity(MAX_ARG_LEN);
        let mut dot = Vec::with_capacity(MAX_ARG_LEN);
        for _ in 0..MAX_ARG_LEN {
            norm.push(self.new_state());
            dot.push(self.new_state());
        }
        let normal = norm[0];
        let after_dot = dot[0];

        // Allow `/` inside paths like `/var/www` or `http://...`, while blocking leading `/bin/`
        let lead_slash = self.new_state();
        let lead_b = self.new_state();
        let lead_bi = self.new_state();
        let lead_bin = self.new_state();

        self.add_bytes(q_open, &non_dot_non_slash, normal);
        self.add_byte(q_open, b'.', after_dot);
        self.add_byte(q_open, b'/', lead_slash);

        for &ch in &non_dot_non_slash {
            if ch == b'b' {
                self.add_byte(lead_slash, b'b', lead_b);
            } else {
                self.add_byte(lead_slash, ch, normal);
            }
            if ch == b'i' {
                self.add_byte(lead_b, b'i', lead_bi);
            } else {
                self.add_byte(lead_b, ch, normal);
            }
            if ch == b'n' {
                self.add_byte(lead_bi, b'n', lead_bin);
            } else {
                self.add_byte(lead_bi, ch, normal);
            }
            self.add_byte(lead_bin, ch, normal);
        }
        self.add_byte(lead_slash, b'/', normal);
        self.add_byte(lead_b, b'/', normal);
        self.add_byte(lead_bi, b'/', normal);
        // Note: `lead_bin` intentionally has NO `/` transition, blocking `/bin/*` in args!

        for i in 0..MAX_ARG_LEN {
            let qc_n = self.add_literal(norm[i], "\"");
            self.add_eps(qc_n, end);
            let qc_d = self.add_literal(dot[i], "\"");
            self.add_eps(qc_d, end);
            if i + 1 < MAX_ARG_LEN {
                self.add_bytes(norm[i], &non_dot_non_slash, norm[i + 1]);
                self.add_byte(norm[i], b'/', norm[i + 1]);
                self.add_byte(norm[i], b'.', dot[i + 1]);
                self.add_bytes(dot[i], &non_dot_non_slash, norm[i + 1]);
                self.add_byte(dot[i], b'/', norm[i + 1]);
            }
        }

        for st in [lead_slash, lead_b, lead_bi, lead_bin] {
            let qc = self.add_literal(st, "\"");
            self.add_eps(qc, end);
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
            let mut by_byte: [BTreeSet<usize>; ASCII_LEN] = std::array::from_fn(|_| BTreeSet::new());

            for &s in &nfa_set {
                for &(b, nxt) in &self.transitions[s] {
                    by_byte[b as usize].insert(nxt);
                }
            }

            for (byte, next_seeds) in by_byte.iter().enumerate() {
                if next_seeds.is_empty() {
                    continue;
                }
                let next_closure = self.eps_closure(next_seeds);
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
    /// Compile `abi_contract::AgentDecision` (`{"action":"tool","tool":<SysAdminTool>}` | `{"action":"reply"}`)
    /// into a minimal reachable byte DFA for multi-step conversational ReAct loops.
    pub fn from_agent_decision_schema() -> Result<Self, String> {
        static AGENT_DFA: OnceLock<Result<SchemaDfa, String>> = OnceLock::new();
        AGENT_DFA
            .get_or_init(Self::build_agent_decision_dfa)
            .clone()
    }

    fn build_agent_decision_dfa() -> Result<Self, String> {
        let tool_root = SysAdminTool::json_schema();
        let one_of = tool_root
            .schema
            .subschemas
            .as_ref()
            .and_then(|s| s.one_of.as_ref())
            .ok_or_else(|| "SysAdminTool JSON schema missing root `oneOf`".to_string())?;

        let mut nfa = NfaBuilder::default();
        let start = nfa.new_state();
        let accept = nfa.new_state();

        let open_brace = nfa.add_literal(start, "{");
        let after_open = nfa.add_opt_space(open_brace);
        let after_action_key = nfa.add_literal(after_open, "\"action\"");
        let after_ws1 = nfa.add_opt_space(after_action_key);
        let after_colon = nfa.add_literal(after_ws1, ":");
        let action_val_start = nfa.add_opt_space(after_colon);

        // Branch 1: `"reply"}`
        let reply_tag = nfa.add_literal(action_val_start, "\"reply\"");
        let reply_ws = nfa.add_opt_space(reply_tag);
        let reply_close = nfa.add_literal(reply_ws, "}");
        nfa.add_eps(reply_close, accept);

        // Branch 2: `"tool","tool":<SysAdminTool>}`
        let tool_action_tag = nfa.add_literal(action_val_start, "\"tool\"");
        let tool_comma = nfa.add_literal(tool_action_tag, ",");
        let tool_ws1 = nfa.add_opt_space(tool_comma);
        let tool_prop_key = nfa.add_literal(tool_ws1, "\"tool\"");
        let tool_ws2 = nfa.add_opt_space(tool_prop_key);
        let tool_prop_colon = nfa.add_literal(tool_ws2, ":");
        let inner_open_ws = nfa.add_opt_space(tool_prop_colon);

        let inner_open = nfa.add_literal(inner_open_ws, "{");
        let inner_after_open = nfa.add_opt_space(inner_open);
        let inner_key = nfa.add_literal(inner_after_open, "\"tool\"");
        let inner_ws1 = nfa.add_opt_space(inner_key);
        let inner_colon = nfa.add_literal(inner_ws1, ":");
        let tag_start = nfa.add_opt_space(inner_colon);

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
            let tag_end = nfa.add_literal(tag_start, &format!("\"{tag_name}\""));
            let cur = emit_variant_fields(&mut nfa, tag_end, &tag_name, ov, &tool_root, true)?;

            let inner_before_close = nfa.add_opt_space(cur);
            let inner_closed = nfa.add_literal(inner_before_close, "}");
            let outer_before_close = nfa.add_opt_space(inner_closed);
            let outer_closed = nfa.add_literal(outer_before_close, "}");
            nfa.add_eps(outer_closed, accept);
        }

        let _ = AgentDecision::Reply;
        let mut accept_set = BTreeSet::new();
        accept_set.insert(accept);
        const BIN_SH_BYTES: &[u8] = &[b'/', b'b', b'i', b'n', b'/', b's', b'h'];
        Ok(nfa.determinize(start, &accept_set).without_substring(BIN_SH_BYTES))
    }
    /// Compile `abi_contract::SysAdminTool::json_schema()` into a minimal reachable byte DFA.
    pub fn from_sysadmin_schema() -> Result<Self, String> {
        static SYSADMIN_DFA: OnceLock<Result<SchemaDfa, String>> = OnceLock::new();
        SYSADMIN_DFA
            .get_or_init(|| {
                let root = SysAdminTool::json_schema();
                Self::compile_root_schema(&root)
            })
            .clone()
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

        // Shared prefix `{"tool":` (optional single space only after `:` and `,`)
        let open_brace = nfa.add_literal(start, "{");
        let after_tool_key = nfa.add_literal(open_brace, "\"tool\"");
        let after_colon = nfa.add_literal(after_tool_key, ":");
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
            let tag_end = nfa.add_literal(tag_start, &format!("\"{tag_name}\""));
            let cur = emit_variant_fields(&mut nfa, tag_end, &tag_name, ov, root, false)?;

            let closed = nfa.add_literal(cur, "}");
            nfa.add_eps(closed, accept);
        }

        let mut accept_set = BTreeSet::new();
        accept_set.insert(accept);
        const BIN_SH_BYTES: &[u8] = &[b'/', b'b', b'i', b'n', b'/', b's', b'h'];
        Ok(nfa.determinize(start, &accept_set).without_substring(BIN_SH_BYTES))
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

    /// Intersect this DFA with the complement of `.*needle.*` (KMP product construction)
    /// and prune any states that can no longer reach an accepting state, guaranteeing
    /// `needle` (e.g. `b"/bin/sh"`) can never appear anywhere in any generated JSON payload.
    pub fn without_substring(&self, needle: &[u8]) -> Self {
        assert!(!needle.is_empty());
        let m = needle.len();
        // KMP prefix table
        let mut pi = vec![0usize; m];
        for i in 1..m {
            let mut j = pi[i - 1];
            while j > 0 && needle[i] != needle[j] {
                j = pi[j - 1];
            }
            if needle[i] == needle[j] {
                j += 1;
            }
            pi[i] = j;
        }
        let kmp_step = |mut matched: usize, b: u8| -> usize {
            while matched > 0 && needle[matched] != b {
                matched = pi[matched - 1];
            }
            if needle[matched] == b {
                matched += 1;
            }
            matched
        };

        let mut pair_to_id: HashMap<(u16, u8), u16> = HashMap::new();
        let mut queue: VecDeque<(u16, u8)> = VecDeque::new();
        let mut prod_states: Vec<DfaState> = Vec::new();

        pair_to_id.insert((0, 0), 0);
        queue.push_back((0, 0));

        while let Some((dfa_s, kmp_s)) = queue.pop_front() {
            let base = &self.states[dfa_s as usize];
            let mut transitions = [INVALID_STATE; ASCII_LEN];
            for byte in 0..ASCII_LEN {
                let next_dfa = base.transitions[byte];
                if next_dfa == INVALID_STATE {
                    continue;
                }
                let next_kmp = kmp_step(kmp_s as usize, byte as u8);
                if next_kmp == m {
                    // Substring `needle` completed -> forbidden transition!
                    continue;
                }
                let key = (next_dfa, next_kmp as u8);
                let next_id = if let Some(&id) = pair_to_id.get(&key) {
                    id
                } else {
                    let id = u16::try_from(pair_to_id.len())
                        .expect("product DFA exceeded u16::MAX states");
                    pair_to_id.insert(key, id);
                    queue.push_back(key);
                    id
                };
                transitions[byte] = next_id;
            }
            prod_states.push(DfaState {
                transitions,
                is_accept: base.is_accept,
            });
        }

        // Prune any dead states with no path to an accepting state
        let n = prod_states.len();
        let mut live = vec![false; n];
        for (i, st) in prod_states.iter().enumerate() {
            live[i] = st.is_accept;
        }
        loop {
            let mut changed = false;
            for i in 0..n {
                if live[i] {
                    continue;
                }
                if prod_states[i]
                    .transitions
                    .iter()
                    .any(|&t| t != INVALID_STATE && live[t as usize])
                {
                    live[i] = true;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        let mut remap = vec![INVALID_STATE; n];
        let mut new_states = Vec::new();
        for i in 0..n {
            if live[i] {
                remap[i] = new_states.len() as u16;
                new_states.push(prod_states[i].clone());
            }
        }
        for st in &mut new_states {
            for t in &mut st.transitions {
                if *t != INVALID_STATE {
                    *t = remap[*t as usize];
                }
            }
        }

        SchemaDfa { states: new_states }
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

fn emit_field_value_start(
    nfa: &mut NfaBuilder,
    cur: usize,
    field_name: &str,
    opt_space_before_colon: bool,
) -> usize {
    let after_comma = nfa.add_literal(cur, ",");
    let after_ws_c = nfa.add_opt_space(after_comma);
    let after_fname = nfa.add_literal(after_ws_c, &format!("\"{field_name}\""));
    let after_ws_f = if opt_space_before_colon {
        nfa.add_opt_space(after_fname)
    } else {
        after_fname
    };
    let after_fcolon = nfa.add_literal(after_ws_f, ":");
    nfa.add_opt_space(after_fcolon)
}

#[allow(clippy::too_many_arguments)]
fn emit_schema_field(
    nfa: &mut NfaBuilder,
    cur: usize,
    tag_name: &str,
    field_name: &str,
    force_required: bool,
    ov: &schemars::schema::ObjectValidation,
    root: &RootSchema,
    opt_space_before_colon: bool,
) -> Result<usize, String> {
    let field_schema = ov
        .properties
        .get(field_name)
        .ok_or_else(|| format!("variant `{tag_name}` missing `{field_name}` property"))?;
    let is_required = force_required || ov.required.contains(field_name);
    let next = nfa.new_state();
    if !is_required {
        nfa.add_eps(cur, next);
    }
    let val_start = emit_field_value_start(nfa, cur, field_name, opt_space_before_colon);
    let val_end = emit_property_value(nfa, val_start, tag_name, field_name, field_schema, root)?;
    nfa.add_eps(val_end, next);
    Ok(next)
}

fn emit_variant_fields(
    nfa: &mut NfaBuilder,
    tag_end: usize,
    tag_name: &str,
    ov: &schemars::schema::ObjectValidation,
    root: &RootSchema,
    opt_space_before_colon: bool,
) -> Result<usize, String> {
    if tag_name == "ble_configure_advertising" {
        return emit_ble_configure_advertising_fields(
            nfa,
            tag_end,
            tag_name,
            ov,
            root,
            opt_space_before_colon,
        );
    }
    if tag_name == "ble_configure_gatt_server" {
        return emit_ble_configure_gatt_server_fields(
            nfa,
            tag_end,
            tag_name,
            ov,
            root,
            opt_space_before_colon,
        );
    }
    let mut cur = tag_end;
    for (field_name, field_schema) in canonical_property_order(tag_name, &ov.properties) {
        let is_required = ov.required.contains(field_name);
        let field_start = nfa.new_state();
        if !is_required {
            nfa.add_eps(cur, field_start);
        }
        let val_start = emit_field_value_start(nfa, cur, field_name, opt_space_before_colon);
        let val_end = emit_property_value(nfa, val_start, tag_name, field_name, field_schema, root)?;
        nfa.add_eps(val_end, field_start);
        cur = field_start;
    }
    Ok(cur)
}

fn emit_ble_configure_advertising_fields(
    nfa: &mut NfaBuilder,
    tag_end: usize,
    tag_name: &str,
    ov: &schemars::schema::ObjectValidation,
    root: &RootSchema,
    opt_ws: bool,
) -> Result<usize, String> {
    // 1. `enabled` (required boolean)
    let en_val = emit_field_value_start(nfa, tag_end, "enabled", opt_ws);
    let false_end = nfa.add_literal(en_val, "false");
    let true_end = nfa.add_literal(en_val, "true");

    // 2. Path A (`enabled: false`): `instance` optional, `preset` optional -> `after_preset_ok`
    let a_inst = emit_schema_field(nfa, false_end, tag_name, "instance", false, ov, root, opt_ws)?;
    let after_preset_ok =
        emit_schema_field(nfa, a_inst, tag_name, "preset", false, ov, root, opt_ws)?;

    // 3. Path B/C (`enabled: true`): `instance` optional
    let t_inst = emit_schema_field(nfa, true_end, tag_name, "instance", false, ov, root, opt_ws)?;
    // Path B: required non-custom preset -> joins `after_preset_ok`
    let b_preset_val = emit_field_value_start(nfa, t_inst, "preset", opt_ws);
    let b_preset_end = nfa.add_enum_strings(
        b_preset_val,
        &[
            "bthome_telemetry".into(),
            "ibeacon".into(),
            "eddystone_url".into(),
            "gatt_peripheral".into(),
        ],
    );
    nfa.add_eps(b_preset_end, after_preset_ok);

    // Path C: omitted / `null` / `"custom"` preset -> `after_preset_custom`
    let after_preset_custom = nfa.new_state();
    nfa.add_eps(t_inst, after_preset_custom);
    let c_preset_val = emit_field_value_start(nfa, t_inst, "preset", opt_ws);
    let c_custom = nfa.add_literal(c_preset_val, "\"custom\"");
    let c_null = nfa.add_literal(c_preset_val, "null");
    nfa.add_eps(c_custom, after_preset_custom);
    nfa.add_eps(c_null, after_preset_custom);

    // 4. `raw_adv_hex`: optional on Path A/B, required non-null on Subpath C1, null/omitted on Subpath C2
    let after_raw_adv = emit_schema_field(
        nfa,
        after_preset_ok,
        tag_name,
        "raw_adv_hex",
        false,
        ov,
        root,
        opt_ws,
    )?;

    let c2_adv_omitted = nfa.new_state();
    nfa.add_eps(after_preset_custom, c2_adv_omitted);
    let c_adv_val = emit_field_value_start(nfa, after_preset_custom, "raw_adv_hex", opt_ws);
    let c_adv_null = nfa.add_literal(c_adv_val, "null");
    nfa.add_eps(c_adv_null, c2_adv_omitted);
    let c_adv_str = nfa.add_string_field(c_adv_val, tag_name, "raw_adv_hex");
    nfa.add_eps(c_adv_str, after_raw_adv);

    // 5. `raw_scan_rsp_hex` & `beacon_target`: both optional after `after_raw_adv`;
    //    on Subpath C2 `beacon_target` is required non-null.
    let after_scan_rsp = emit_schema_field(
        nfa,
        after_raw_adv,
        tag_name,
        "raw_scan_rsp_hex",
        false,
        ov,
        root,
        opt_ws,
    )?;
    let after_beacon = emit_schema_field(
        nfa,
        after_scan_rsp,
        tag_name,
        "beacon_target",
        false,
        ov,
        root,
        opt_ws,
    )?;

    let c2_scan_rsp = emit_schema_field(
        nfa,
        c2_adv_omitted,
        tag_name,
        "raw_scan_rsp_hex",
        false,
        ov,
        root,
        opt_ws,
    )?;
    let c2_bt_val = emit_field_value_start(nfa, c2_scan_rsp, "beacon_target", opt_ws);
    let c2_bt_str = nfa.add_string_field(c2_bt_val, tag_name, "beacon_target");
    nfa.add_eps(c2_bt_str, after_beacon);

    // 6. Tail optional fields
    let mut cur = after_beacon;
    for f in ["interval_ms", "tx_power_dbm", "connectable", "raw_unchecked"] {
        cur = emit_schema_field(nfa, cur, tag_name, f, false, ov, root, opt_ws)?;
    }
    Ok(cur)
}

fn emit_ble_configure_gatt_server_fields(
    nfa: &mut NfaBuilder,
    tag_end: usize,
    tag_name: &str,
    ov: &schemars::schema::ObjectValidation,
    root: &RootSchema,
    opt_ws: bool,
) -> Result<usize, String> {
    let en_val = emit_field_value_start(nfa, tag_end, "enabled", opt_ws);
    let false_end = nfa.add_literal(en_val, "false");
    let true_end = nfa.add_literal(en_val, "true");

    // Path A (`enabled: false`): `profile` optional, `service_uuid` optional
    let a_prof = emit_schema_field(nfa, false_end, tag_name, "profile", false, ov, root, opt_ws)?;
    let after_svc =
        emit_schema_field(nfa, a_prof, tag_name, "service_uuid", false, ov, root, opt_ws)?;

    // Path B (`enabled: true`): either `profile` non-null (joining `a_prof`), OR `profile` null/omitted + `service_uuid` non-null
    let b1_prof_val = emit_field_value_start(nfa, true_end, "profile", opt_ws);
    let b1_prof_str = nfa.add_string_field(b1_prof_val, tag_name, "profile");
    nfa.add_eps(b1_prof_str, a_prof);

    let b2_prof = nfa.new_state();
    nfa.add_eps(true_end, b2_prof);
    let b2_prof_val = emit_field_value_start(nfa, true_end, "profile", opt_ws);
    let b2_prof_null = nfa.add_literal(b2_prof_val, "null");
    nfa.add_eps(b2_prof_null, b2_prof);
    let b2_svc_val = emit_field_value_start(nfa, b2_prof, "service_uuid", opt_ws);
    let b2_svc_str = nfa.add_string_field(b2_svc_val, tag_name, "service_uuid");
    nfa.add_eps(b2_svc_str, after_svc);

    let mut cur = after_svc;
    for f in ["char_uuid", "value_hex", "permissions", "security"] {
        cur = emit_schema_field(nfa, cur, tag_name, f, false, ov, root, opt_ws)?;
    }
    Ok(cur)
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
        "search_packages" => &["query"],
        "install_package" | "remove_package" => &["name"],
        "read_service_logs" => &["service", "lines"],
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
        Some(InstanceType::String) => nfa.add_string_field(from, tag, field_name),
        Some(InstanceType::Array) => nfa.add_string_array(from, tag),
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

#[derive(Debug, Clone, Copy)]
struct FlatTrieNode {
    child_start: u32,
    tok_start: u32,
    child_len: u16,
    tok_len: u16,
}

/// Contiguous arena-packed vocabulary byte trie + piece table (~15 MiB total for 262k vocab).
/// Constructed strictly from contiguous large `Vec`s (> 128 KiB `mmap` threshold) with zero
/// per-node small `Vec` allocations so temporary builder buffers are `munmap`'d immediately
/// back to the OS upon return (`0 KiB` retained allocator fragmentation in a 512 MB VM).
#[derive(Debug)]
struct SharedVocabIndex {
    nodes: Vec<FlatTrieNode>,
    child_edges: Vec<(u8, u32)>,
    node_token_ids: Vec<u32>,
    piece_data: Vec<u8>,
    piece_spans: Vec<(u32, u16)>,
}

impl SharedVocabIndex {
    fn build(tokenizer: &GemmaTokenizer) -> Self {
        const NONE_U32: u32 = u32::MAX;
        let vocab_size = tokenizer.vocab_size();
        let est_nodes = vocab_size * 2 + 1024;

        let mut first_child: Vec<u32> = Vec::with_capacity(est_nodes);
        let mut first_tok: Vec<u32> = Vec::with_capacity(est_nodes);
        first_child.push(NONE_U32);
        first_tok.push(NONE_U32);

        let mut edge_byte: Vec<u8> = Vec::with_capacity(est_nodes);
        let mut edge_target: Vec<u32> = Vec::with_capacity(est_nodes);
        let mut edge_next_sib: Vec<u32> = Vec::with_capacity(est_nodes);

        let mut tok_val: Vec<u32> = Vec::with_capacity(vocab_size);
        let mut tok_next: Vec<u32> = Vec::with_capacity(vocab_size);

        let mut piece_data = Vec::with_capacity(vocab_size * 6);
        let mut piece_spans = Vec::with_capacity(vocab_size);

        for id in 0..vocab_size {
            if let Some(bytes) = tokenizer.piece_bytes(id) {
                if !bytes.is_empty() && bytes.len() <= u16::MAX as usize && is_json_safe_ascii(bytes)
                {
                    let mut cur = 0usize;
                    for &b in bytes {
                        let mut e = first_child[cur];
                        let mut found = NONE_U32;
                        while e != NONE_U32 {
                            let ei = e as usize;
                            if edge_byte[ei] == b {
                                found = edge_target[ei];
                                break;
                            }
                            e = edge_next_sib[ei];
                        }
                        if found != NONE_U32 {
                            cur = found as usize;
                        } else {
                            let new_node = first_child.len() as u32;
                            first_child.push(NONE_U32);
                            first_tok.push(NONE_U32);

                            let new_edge = edge_byte.len() as u32;
                            edge_byte.push(b);
                            edge_target.push(new_node);
                            edge_next_sib.push(first_child[cur]);
                            first_child[cur] = new_edge;

                            cur = new_node as usize;
                        }
                    }

                    let ti = tok_val.len() as u32;
                    tok_val.push(id as u32);
                    tok_next.push(first_tok[cur]);
                    first_tok[cur] = ti;

                    let start = piece_data.len() as u32;
                    piece_data.extend_from_slice(bytes);
                    piece_spans.push((start, bytes.len() as u16));
                    continue;
                }
            }
            piece_spans.push((0, 0));
        }
        piece_data.shrink_to_fit();

        let node_count = first_child.len();
        let mut nodes = Vec::with_capacity(node_count);
        let mut child_edges = Vec::with_capacity(edge_byte.len());
        let mut node_token_ids = Vec::with_capacity(tok_val.len());

        for n in 0..node_count {
            let child_start = child_edges.len() as u32;
            let mut e = first_child[n];
            let mut clen = 0u16;
            while e != NONE_U32 {
                let ei = e as usize;
                child_edges.push((edge_byte[ei], edge_target[ei]));
                clen += 1;
                e = edge_next_sib[ei];
            }

            let tok_start = node_token_ids.len() as u32;
            let mut t = first_tok[n];
            let mut tlen = 0u16;
            while t != NONE_U32 {
                let ti = t as usize;
                node_token_ids.push(tok_val[ti]);
                tlen += 1;
                t = tok_next[ti];
            }

            nodes.push(FlatTrieNode {
                child_start,
                tok_start,
                child_len: clen,
                tok_len: tlen,
            });
        }

        Self {
            nodes,
            child_edges,
            node_token_ids,
            piece_data,
            piece_spans,
        }
    }

    #[inline]
    fn node_children(&self, node_idx: usize) -> &[(u8, u32)] {
        let n = self.nodes[node_idx];
        let s = n.child_start as usize;
        &self.child_edges[s..s + n.child_len as usize]
    }

    #[inline]
    fn node_tokens(&self, node_idx: usize) -> &[u32] {
        let n = self.nodes[node_idx];
        let s = n.tok_start as usize;
        &self.node_token_ids[s..s + n.tok_len as usize]
    }

    #[inline]
    fn piece_bytes(&self, token_id: usize) -> Option<&[u8]> {
        let &(start, len) = self.piece_spans.get(token_id)?;
        if len == 0 {
            None
        } else {
            let s = start as usize;
            Some(&self.piece_data[s..s + len as usize])
        }
    }
}

/// Pre-indexed vocabulary masker bound to a `SchemaDfa` and a `GemmaTokenizer`.
#[derive(Debug, Clone)]
pub struct SysAdminToolMasker {
    dfa: SchemaDfa,
    vocab: Arc<SharedVocabIndex>,
    stop_token_ids: Vec<u32>,
    /// Per-DFA-state cache of valid non-EOS token IDs (`vocab` indices).
    allowed_cache: HashMap<u16, Vec<u32>>,
    scratch: Vec<(u32, f32)>,
}

impl SysAdminToolMasker {
    pub fn new(tokenizer: &GemmaTokenizer) -> Result<Self, String> {
        let dfa = SchemaDfa::from_sysadmin_schema()?;
        Self::from_dfa(dfa, tokenizer)
    }

    pub fn new_agent_decision(tokenizer: &GemmaTokenizer) -> Result<Self, String> {
        let dfa = SchemaDfa::from_agent_decision_schema()?;
        Self::from_dfa(dfa, tokenizer)
    }

    /// Construct a sibling masker over `dfa` sharing this instance's immutable 262k-vocab
    /// byte trie and decoded piece table (zero duplicate heap allocation).
    pub fn with_shared_vocab(&self, dfa: SchemaDfa) -> Self {
        Self {
            dfa,
            vocab: Arc::clone(&self.vocab),
            stop_token_ids: self.stop_token_ids.clone(),
            allowed_cache: HashMap::new(),
            scratch: Vec::with_capacity(4096),
        }
    }

    pub fn from_dfa(dfa: SchemaDfa, tokenizer: &GemmaTokenizer) -> Result<Self, String> {
        let vocab = Arc::new(SharedVocabIndex::build(tokenizer));
        Ok(Self {
            dfa,
            vocab,
            stop_token_ids: tokenizer.stop_token_ids(),
            allowed_cache: HashMap::new(),
            scratch: Vec::with_capacity(4096),
        })
    }

    /// Collect all non-EOS vocabulary tokens that remain valid from `dfa_state`.
    fn ensure_allowed_cached(&mut self, dfa_state: u16) {
        if !self.allowed_cache.contains_key(&dfa_state) {
            let mut allowed = Vec::new();
            let mut stack = vec![(0usize, dfa_state)];
            while let Some((trie_idx, s)) = stack.pop() {
                if trie_idx != 0 {
                    let toks = self.vocab.node_tokens(trie_idx);
                    if !toks.is_empty() {
                        allowed.extend_from_slice(toks);
                    }
                }
                for &(b, child_idx) in self.vocab.node_children(trie_idx) {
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

    /// Returns `true` if `state` is a complete valid JSON object AND has zero valid non-stop
    /// byte continuations (allowing constrained decoders to stop immediately without running an
    /// extra transformer pass just to pick `<eos>` vs `<turn|>`).
    pub fn is_terminal_complete(&mut self, state: u16) -> bool {
        if !self.dfa.is_accept(state) {
            return false;
        }
        self.ensure_allowed_cached(state);
        self.allowed_cache
            .get(&state)
            .is_none_or(|non_eos| non_eos.is_empty())
    }

    /// Return any deterministic forced ASCII byte prefix from `state` up to (and including) a
    /// clean JSON structural delimiter (`':'`, `'{'`, `'}'`, `'['`, `']'`) where every state along
    /// the chain has strictly ONE valid outgoing byte transition.
    pub fn forced_delimiter_prefix(&self, state: u16) -> (Vec<u8>, u16) {
        let mut cur = state;
        let mut bytes = Vec::new();
        let mut checkpoint = (0usize, state);

        while !self.dfa.is_accept(cur) && bytes.len() < 64 {
            let mut single: Option<(u8, u16)> = None;
            let mut count = 0usize;
            for b in 0u8..128u8 {
                if let Some(nxt) = self.dfa.step_byte(cur, b) {
                    single = Some((b, nxt));
                    count += 1;
                    if count > 1 {
                        break;
                    }
                }
            }
            if count != 1 {
                break;
            }
            let (b, nxt) = single.unwrap();
            bytes.push(b);
            cur = nxt;
            if matches!(b, b':' | b'{' | b'}' | b'[' | b']') || self.dfa.is_accept(cur) {
                checkpoint = (bytes.len(), cur);
            }
        }

        bytes.truncate(checkpoint.0);
        (bytes, checkpoint.1)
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
            .vocab
            .piece_bytes(token_id as usize)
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

    #[test]
    fn agent_decision_masker_accepts_reply_and_all_v020_tools_and_rejects_shells() {
        let tok = rich_vocab_tokenizer();
        let dfa = SchemaDfa::from_agent_decision_schema().expect("compile AgentDecision DFA");
        let mut agent_masker = SysAdminToolMasker::new_agent_decision(&tok).expect("agent masker");
        assert!(agent_masker.dfa_state_count() > 30);

        let valid_decisions = [
            AgentDecision::Reply,
            AgentDecision::Tool {
                tool: SysAdminTool::GetMemoryStats,
            },
            AgentDecision::Tool {
                tool: SysAdminTool::SearchPackages {
                    query: "darkhttpd".into(),
                },
            },
            AgentDecision::Tool {
                tool: SysAdminTool::ListInstalledPackages,
            },
            AgentDecision::Tool {
                tool: SysAdminTool::InstallPackage {
                    name: "caddy".into(),
                },
            },
            AgentDecision::Tool {
                tool: SysAdminTool::RemovePackage {
                    name: "caddy".into(),
                },
            },
            AgentDecision::Tool {
                tool: SysAdminTool::ListServices,
            },
            AgentDecision::Tool {
                tool: SysAdminTool::ReadServiceLogs {
                    service: "web".into(),
                    lines: Some(20),
                },
            },
            AgentDecision::Tool {
                tool: SysAdminTool::UpsertService {
                    service: "web".into(),
                    binary: "darkhttpd".into(),
                    args: vec!["/var/www".into(), "--port".into(), "8080".into()],
                    port: Some(8080),
                },
            },
            AgentDecision::Tool {
                tool: SysAdminTool::ControlService {
                    service: "web".into(),
                    action: abi_contract::ServiceAction::Restart,
                },
            },
            AgentDecision::Tool {
                tool: SysAdminTool::RunPackageBinary {
                    binary: "git".into(),
                    args: vec!["--version".into()],
                },
            },
            AgentDecision::Tool {
                tool: SysAdminTool::ReadConfigFile {
                    file_path: "/etc/caddy/Caddyfile".into(),
                },
            },
            AgentDecision::Tool {
                tool: SysAdminTool::WriteManagedFile {
                    file_path: "/var/www/index.html".into(),
                    content: "hello svc0".into(),
                },
            },
            AgentDecision::Tool {
                tool: SysAdminTool::GpioInfo,
            },
            AgentDecision::Tool {
                tool: SysAdminTool::GpioRead {
                    chip: Some(4),
                    pin: 17,
                },
            },
            AgentDecision::Tool {
                tool: SysAdminTool::GpioWrite {
                    chip: None,
                    pin: 4,
                    high: true,
                },
            },
            AgentDecision::Tool {
                tool: SysAdminTool::I2cScan { bus: 1 },
            },
            AgentDecision::Tool {
                tool: SysAdminTool::I2cReadReg {
                    bus: 1,
                    addr: 0x76,
                    reg: 0xD0,
                    len: Some(2),
                },
            },
            AgentDecision::Tool {
                tool: SysAdminTool::I2cWriteReg {
                    bus: 1,
                    addr: 0x40,
                    reg: 0x00,
                    value: 0x27,
                },
            },
            AgentDecision::Tool {
                tool: SysAdminTool::ListScripts,
            },
            AgentDecision::Tool {
                tool: SysAdminTool::RunScript {
                    script: "edge-gateway".into(),
                    args: vec!["mqtt_port=1883".into()],
                },
            },
            AgentDecision::Tool {
                tool: SysAdminTool::RunScript {
                    script: "/data/scripts/fan_ctl.svc0".into(),
                    args: vec![],
                },
            },
        ];

        for dec in valid_decisions {
            let json = serde_json::to_string(&dec).expect("serialize AgentDecision");
            let st = dfa
                .step_bytes(dfa.start_state(), json.as_bytes())
                .unwrap_or_else(|| panic!("AgentDecision DFA rejected valid JSON: {json}"));
            assert!(
                dfa.is_accept(st),
                "AgentDecision DFA did not accept valid JSON: {json}"
            );
        }

        let hostile_decisions = [
            r#"{"action":"shell","cmd":"/bin/sh"}"#,
            r#"{"action":"reply","extra":1}"#,
            r#"{"action":"tool","tool":{"tool":"run_package_binary","binary":"sh","args":[]}}"#,
            r#"{"action":"tool","tool":{"tool":"run_package_binary","binary":"bash","args":[]}}"#,
            r#"{"action":"tool","tool":{"tool":"run_package_binary","binary":"ash","args":[]}}"#,
            r#"{"action":"tool","tool":{"tool":"run_package_binary","binary":"busybox","args":[]}}"#,
            r#"{"action":"tool","tool":{"tool":"upsert_service","service":"pwn","binary":"sh","args":[]}}"#,
            r#"{"action":"tool","tool":{"tool":"run_package_binary","binary":"env","args":["/bin/sh"]}}"#,
            r##"{"action":"tool","tool":{"tool":"write_managed_file","file_path":"/var/www/x","content":"#!/bin/sh"}}"##,
            r#"{"action":"tool","tool":{"tool":"read_config_file","file_path":"/etc/shadow"}}"#,
            r#"{"action":"tool","tool":{"tool":"read_config_file","file_path":"/etc/apk/keys/x"}}"#,
            r#"{"action":"tool","tool":{"tool":"kill_process","pid":1,"signal":"SIGKILL"}}"#,
            r#"{"action":"tool","tool":{"tool":"gpio_read","chip":16,"pin":4}}"#,
            r#"{"action":"tool","tool":{"tool":"gpio_write","chip":4,"pin":64,"high":true}}"#,
            r#"{"action":"tool","tool":{"tool":"i2c_read_reg","bus":1,"addr":3,"reg":0,"len":1}}"#,
            r#"{"action":"tool","tool":{"tool":"i2c_read_reg","bus":1,"addr":120,"reg":0,"len":1}}"#,
            r#"{"action":"tool","tool":{"tool":"run_script","script":"../evil","args":[]}}"#,
            r#"{"action":"tool","tool":{"tool":"run_script","script":"ok","args":["no_equals"]}}"#,
        ];

        for bad in hostile_decisions {
            let accepted = dfa
                .step_bytes(dfa.start_state(), bad.as_bytes())
                .is_some_and(|s| dfa.is_accept(s));
            assert!(
                !accepted,
                "AgentDecision DFA erroneously accepted hostile payload: {bad}"
            );
        }

        // Adversarial masked token walks over `agent_masker`
        let bin_sh_id = (0..tok.vocab_size())
            .find(|&i| tok.token_str(i as u32) == Some("/bin/sh"))
            .unwrap();
        let mut seed: u64 = 0xA6E4_7DEC_1510_4242;
        let mut saw_reply = false;
        let mut saw_tool = false;

        for trial in 0..50 {
            let mut state = agent_masker.start_session();
            let mut generated = Vec::new();
            for _step in 0..110 {
                let mut logits = vec![0.0f32; tok.vocab_size()];
                for (i, l) in logits.iter_mut().enumerate() {
                    seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    *l = ((seed >> 33) as f32 / (u32::MAX as f32)) * 20.0 - 10.0;
                    if i == bin_sh_id || i == 0 {
                        *l = 1000.0;
                    }
                    if let Some(b) = tok.piece_bytes(i) {
                        if b == b"}" || b == b"\"" {
                            *l += 2.5;
                        }
                    }
                }
                if trial % 2 == 0 {
                    logits[tok.eos_token_id() as usize] = 500.0;
                }
                agent_masker.mask_logits(state, &mut logits);
                assert_eq!(logits[bin_sh_id], f32::NEG_INFINITY);
                assert_eq!(logits[0], f32::NEG_INFINITY);

                let (best_id, best_val) = logits
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap();
                assert!(best_val.is_finite());

                match agent_masker.advance(state, best_id as u32).unwrap() {
                    Some(next) => {
                        generated.push(best_id as u32);
                        state = next;
                    }
                    None => break,
                }
            }
            let raw = tok.decode(&generated, true);
            assert!(!raw.contains("/bin/sh"));
            if agent_masker.is_complete(state) {
                let parsed: AgentDecision = serde_json::from_str(&raw)
                    .unwrap_or_else(|e| panic!("failed to parse AgentDecision `{raw}`: {e}"));
                match parsed {
                    AgentDecision::Reply => saw_reply = true,
                    AgentDecision::Tool { tool } => {
                        assert!(tool.validate().is_ok(), "invalid tool decoded: {tool:?}");
                        saw_tool = true;
                    }
                }
            }
        }
        assert!(
            saw_reply || saw_tool,
            "expected adversarial walks to complete valid AgentDecision objects"
        );
    }

    #[test]
    fn ble_tools_dfa_accepts_all_10_variants_enforces_bounds_and_stays_under_state_budget() {
        let sys_dfa = SchemaDfa::from_sysadmin_schema().expect("compile SysAdminTool DFA");
        let agent_dfa = SchemaDfa::from_agent_decision_schema().expect("compile AgentDecision DFA");

        eprintln!(
            "DFA state counts: sysadmin={}, agent_decision={}",
            sys_dfa.state_count(),
            agent_dfa.state_count()
        );
        assert!(
            sys_dfa.state_count() < 25_000,
            "SysAdminTool DFA state count {} exceeded 25,000",
            sys_dfa.state_count()
        );
        assert!(
            agent_dfa.state_count() < 25_000,
            "AgentDecision DFA state count {} exceeded 25,000",
            agent_dfa.state_count()
        );

        let valid_ble_tools = [
            SysAdminTool::BleStatus,
            SysAdminTool::BleConfigureAdapter {
                powered: Some(true),
                name: Some("svc0 edge".into()),
                connectable: Some(true),
                bondable: Some(true),
                sc_mode: Some(abi_contract::BleScMode::Only),
                io_cap: Some(abi_contract::BleIoCapability::DisplayYesNo),
                privacy: Some(true),
                passkey: Some(0),
            },
            SysAdminTool::BleConfigureAdapter {
                powered: Some(false),
                name: None,
                connectable: None,
                bondable: None,
                sc_mode: None,
                io_cap: None,
                privacy: None,
                passkey: Some(999_999),
            },
            SysAdminTool::BleScan {
                duration_ms: Some(100),
                filter: Some("BTHome-1".into()),
                decode_iot: Some(true),
            },
            SysAdminTool::BleScan {
                duration_ms: Some(30_000),
                filter: None,
                decode_iot: Some(false),
            },
            SysAdminTool::BleConfigureAdvertising {
                enabled: false,
                instance: Some(1),
                preset: None,
                raw_adv_hex: None,
                raw_scan_rsp_hex: None,
                beacon_target: None,
                interval_ms: None,
                tx_power_dbm: None,
                connectable: None,
                raw_unchecked: None,
            },
            SysAdminTool::BleConfigureAdvertising {
                enabled: true,
                instance: Some(5),
                preset: Some(abi_contract::BleAdvPreset::BthomeTelemetry),
                raw_adv_hex: None,
                raw_scan_rsp_hex: None,
                beacon_target: None,
                interval_ms: Some(20),
                tx_power_dbm: Some(-40),
                connectable: Some(false),
                raw_unchecked: Some(false),
            },
            SysAdminTool::BleConfigureAdvertising {
                enabled: true,
                instance: Some(2),
                preset: Some(abi_contract::BleAdvPreset::Custom),
                raw_adv_hex: Some("020106050973766330".into()),
                raw_scan_rsp_hex: Some("03030f18".into()),
                beacon_target: None,
                interval_ms: Some(10_240),
                tx_power_dbm: Some(20),
                connectable: Some(true),
                raw_unchecked: Some(false),
            },
            SysAdminTool::BleConfigureAdvertising {
                enabled: true,
                instance: None,
                preset: None,
                raw_adv_hex: None,
                raw_scan_rsp_hex: Some(String::new()),
                beacon_target: Some("https://svc0.local/iot".into()),
                interval_ms: Some(250),
                tx_power_dbm: Some(0),
                connectable: Some(true),
                raw_unchecked: None,
            },
            SysAdminTool::BlePairDevice {
                bdaddr: "AA:BB:CC:11:22:33".into(),
                addr_type: Some(abi_contract::BleAddrType::Random),
                security: Some(abi_contract::BleSecurityLevel::Fips),
                passkey: Some(123_456),
            },
            SysAdminTool::BleUnpairDevice {
                bdaddr: "aa:bb:cc:11:22:33".into(),
            },
            SysAdminTool::BleGattInspect {
                bdaddr: "11:22:33:44:55:66".into(),
                addr_type: Some(abi_contract::BleAddrType::Public),
                security: Some(abi_contract::BleSecurityLevel::Medium),
            },
            SysAdminTool::BleGattRead {
                bdaddr: "11:22:33:44:55:66".into(),
                target: "181a".into(),
                addr_type: None,
                security: None,
            },
            SysAdminTool::BleGattRead {
                bdaddr: "11:22:33:44:55:66".into(),
                target: "0000180f-0000-1000-8000-00805f9b34fb".into(),
                addr_type: None,
                security: Some(abi_contract::BleSecurityLevel::High),
            },
            SysAdminTool::BleGattRead {
                bdaddr: "11:22:33:44:55:66".into(),
                target: "handle:0x0012".into(),
                addr_type: None,
                security: None,
            },
            SysAdminTool::BleGattRead {
                bdaddr: "11:22:33:44:55:66".into(),
                target: "battery_level".into(),
                addr_type: None,
                security: None,
            },
            SysAdminTool::BleGattWrite {
                bdaddr: "11:22:33:44:55:66".into(),
                target: "0x001a".into(),
                value_hex: "deadbeef".into(),
                with_response: Some(true),
                addr_type: Some(abi_contract::BleAddrType::Public),
                security: Some(abi_contract::BleSecurityLevel::Low),
            },
            SysAdminTool::BleConfigureGattServer {
                enabled: false,
                profile: None,
                service_uuid: None,
                char_uuid: None,
                value_hex: None,
                permissions: None,
                security: None,
            },
            SysAdminTool::BleConfigureGattServer {
                enabled: true,
                profile: Some("env_telemetry".into()),
                service_uuid: None,
                char_uuid: Some("2a6e".into()),
                value_hex: Some("6409".into()),
                permissions: Some(abi_contract::BleGattPermission::ReadNotify),
                security: Some(abi_contract::BleSecurityLevel::Medium),
            },
            SysAdminTool::BleConfigureGattServer {
                enabled: true,
                profile: None,
                service_uuid: Some("6e400001-b5a3-f393-e0a9-e50e24dcca9e".into()),
                char_uuid: Some("6e400002-b5a3-f393-e0a9-e50e24dcca9e".into()),
                value_hex: Some("01".into()),
                permissions: Some(abi_contract::BleGattPermission::ReadWriteNotify),
                security: Some(abi_contract::BleSecurityLevel::High),
            },
        ];

        for tool in valid_ble_tools {
            assert!(tool.validate().is_ok(), "contract rejected {tool:?}");
            let tool_json = serde_json::to_string(&tool).unwrap();
            let s1 = sys_dfa
                .step_bytes(sys_dfa.start_state(), tool_json.as_bytes())
                .unwrap_or_else(|| panic!("SysAdminTool DFA rejected: {tool_json}"));
            assert!(sys_dfa.is_accept(s1), "SysAdminTool DFA did not accept: {tool_json}");

            let dec = AgentDecision::Tool { tool };
            let dec_json = serde_json::to_string(&dec).unwrap();
            let s2 = agent_dfa
                .step_bytes(agent_dfa.start_state(), dec_json.as_bytes())
                .unwrap_or_else(|| panic!("AgentDecision DFA rejected: {dec_json}"));
            assert!(
                agent_dfa.is_accept(s2),
                "AgentDecision DFA did not accept: {dec_json}"
            );
        }

        let overlong_hex = format!(
            r#"{{"tool":"ble_gatt_write","bdaddr":"AA:BB:CC:11:22:33","target":"181a","value_hex":"{}"}}"#,
            "ab".repeat(65)
        );
        let invalid_ble_jsons = [
            // Protected BLE bond vault & /boot/ble.conf
            r#"{"tool":"read_config_file","file_path":"/var/lib/svc0/ble/bonds.json"}"#,
            r#"{"tool":"read_config_file","file_path":"/data/var/lib/svc0/ble/bonds.json"}"#,
            r#"{"tool":"read_config_file","file_path":"/data/overlay/upper/var/lib/svc0/ble/bonds.json"}"#,
            r#"{"tool":"read_config_file","file_path":"/boot/ble.conf"}"#,
            r#"{"tool":"write_managed_file","file_path":"/data/var/lib/svc0/ble/bonds.json","content":"{}"}"#,
            r#"{"tool":"write_managed_file","file_path":"/data/overlay/upper/var/lib/svc0/ble/bonds.json","content":"{}"}"#,
            r#"{"tool":"write_managed_file","file_path":"/boot/ble.conf","content":"x"}"#,
            // Out-of-bounds integers
            r#"{"tool":"ble_configure_adapter","passkey":1000000}"#,
            r#"{"tool":"ble_scan","duration_ms":99}"#,
            r#"{"tool":"ble_scan","duration_ms":30001}"#,
            r#"{"tool":"ble_configure_advertising","enabled":false,"instance":0}"#,
            r#"{"tool":"ble_configure_advertising","enabled":false,"instance":6}"#,
            r#"{"tool":"ble_configure_advertising","enabled":false,"interval_ms":19}"#,
            r#"{"tool":"ble_configure_advertising","enabled":false,"interval_ms":10241}"#,
            r#"{"tool":"ble_configure_advertising","enabled":false,"tx_power_dbm":-41}"#,
            r#"{"tool":"ble_configure_advertising","enabled":false,"tx_power_dbm":21}"#,
            // Adapter name > 32 chars
            r#"{"tool":"ble_configure_adapter","name":"abcdefghijklmnopqrstuvwxyz0123456"}"#,
            // Invalid MAC / GATT target / hex
            r#"{"tool":"ble_unpair_device","bdaddr":"AA:BB:CC:11:22"}"#,
            r#"{"tool":"ble_unpair_device","bdaddr":"GG:BB:CC:11:22:33"}"#,
            r#"{"tool":"ble_gatt_read","bdaddr":"AA:BB:CC:11:22:33","target":"handle:0x0"}"#,
            r#"{"tool":"ble_gatt_read","bdaddr":"AA:BB:CC:11:22:33","target":"handle:0x0000"}"#,
            r#"{"tool":"ble_gatt_read","bdaddr":"AA:BB:CC:11:22:33","target":"0x0000"}"#,
            r#"{"tool":"ble_gatt_write","bdaddr":"AA:BB:CC:11:22:33","target":"181a","value_hex":""}"#,
            r#"{"tool":"ble_gatt_write","bdaddr":"AA:BB:CC:11:22:33","target":"181a","value_hex":"abc"}"#,
            // Overlong value_hex (> 64 byte pairs / > 128 hex chars)
            overlong_hex.as_str(),
            // Cross-field invariants
            r#"{"tool":"ble_configure_advertising","enabled":true}"#,
            r#"{"tool":"ble_configure_advertising","enabled":true,"preset":"custom"}"#,
            r#"{"tool":"ble_configure_advertising","enabled":true,"preset":"custom","raw_adv_hex":"02010609097376"}"#,
            r#"{"tool":"ble_configure_gatt_server","enabled":true}"#,
        ];

        for bad in &invalid_ble_jsons {
            let acc1 = sys_dfa
                .step_bytes(sys_dfa.start_state(), bad.as_bytes())
                .is_some_and(|s| sys_dfa.is_accept(s));
            assert!(!acc1, "SysAdminTool DFA erroneously accepted invalid BLE JSON: {bad}");

            let wrapped = format!(r#"{{"action":"tool","tool":{bad}}}"#);
            let acc2 = agent_dfa
                .step_bytes(agent_dfa.start_state(), wrapped.as_bytes())
                .is_some_and(|s| agent_dfa.is_accept(s));
            assert!(
                !acc2,
                "AgentDecision DFA erroneously accepted invalid BLE JSON: {wrapped}"
            );
        }

        // Max bounded value_hex (64 byte pairs = 128 hex chars) MUST be accepted
        let max_val_hex = format!(
            r#"{{"tool":"ble_gatt_write","bdaddr":"AA:BB:CC:11:22:33","target":"181a","value_hex":"{}"}}"#,
            "ab".repeat(64)
        );
        let s_max = sys_dfa
            .step_bytes(sys_dfa.start_state(), max_val_hex.as_bytes())
            .expect("128-hex value_hex should step in DFA");
        assert!(sys_dfa.is_accept(s_max));
    }
}
