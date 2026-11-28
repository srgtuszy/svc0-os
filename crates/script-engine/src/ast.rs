//! Abstract syntax tree, directives, predicates, and lockfile types for `.svc0` scripts.

use std::collections::BTreeMap;

use abi_contract::{PsiResource, SysAdminTool};
use serde::{Deserialize, Serialize};

/// Maximum `.svc0` script file size in bytes (16 KiB UTF-8).
pub const MAX_SCRIPT_BYTES: usize = 16 * 1024;
/// Maximum `@when` conditional nesting depth.
pub const MAX_WHEN_DEPTH: usize = 4;
/// Maximum `@include` composition depth.
pub const MAX_INCLUDE_DEPTH: usize = 4;
/// Maximum `@sleep` duration per statement (60 seconds).
pub const MAX_SLEEP_MS: u64 = 60_000;
/// Minimum reactive `@cooldown` window (5 seconds).
pub const MIN_COOLDOWN_MS: u64 = 5_000;
/// Default reactive `@cooldown` window (30 seconds).
pub const DEFAULT_COOLDOWN_MS: u64 = 30_000;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParamSpec {
    pub name: String,
    pub default: Option<String>,
    pub description: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OnErrorPolicy {
    #[default]
    Abort,
    Continue,
    Rollback,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConfirmPolicy {
    Interactive,
    Auto,
    Deny,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReplyPolicy {
    #[default]
    Auto,
    All,
    Off,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpioEdge {
    Rising,
    Falling,
    High,
    Low,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TriggerSpec {
    Boot,
    Every {
        interval_ms: u64,
    },
    OnPsi {
        resource: PsiResource,
        min_avg10: f32,
    },
    OnUevent {
        action: Option<String>,
        subsystem: Option<String>,
    },
    OnKmsg {
        contains: String,
    },
    OnThermal {
        min_millicelsius: i64,
    },
    OnGpio {
        chip: Option<u8>,
        pin: u8,
        edge: GpioEdge,
    },
}

impl TriggerSpec {
    pub fn display_label(&self) -> String {
        match self {
            Self::Boot => "boot".to_string(),
            Self::Every { interval_ms } => {
                if *interval_ms % 60_000 == 0 {
                    format!("every {}m", interval_ms / 60_000)
                } else if *interval_ms % 1_000 == 0 {
                    format!("every {}s", interval_ms / 1_000)
                } else {
                    format!("every {interval_ms}ms")
                }
            }
            Self::OnPsi {
                resource,
                min_avg10,
            } => format!("on psi {resource:?}>={min_avg10:.1}%"),
            Self::OnUevent { action, subsystem } => match (action, subsystem) {
                (Some(a), Some(s)) => format!("on uevent {a} {s}"),
                (Some(a), None) => format!("on uevent {a}"),
                (None, Some(s)) => format!("on uevent * {s}"),
                (None, None) => "on uevent".to_string(),
            },
            Self::OnKmsg { contains } => format!("on kmsg '{contains}'"),
            Self::OnThermal { min_millicelsius } => {
                format!("on thermal>={:.1}C", *min_millicelsius as f64 / 1000.0)
            }
            Self::OnGpio { chip, pin, edge } => match chip {
                Some(c) => format!("on gpio {c}:{pin} {edge:?}"),
                None => format!("on gpio {pin} {edge:?}"),
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum WhenPredicate {
    Not(Box<WhenPredicate>),
    LastOk,
    SvcRunning(String),
    PkgInstalled(String),
    FileExists(String),
    NetUp(String),
    WifiConnected,
    GpioHigh { chip: Option<u8>, pin: u8 },
    ThermalAbove(i64),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ScriptStmt {
    Let {
        name: String,
        value: String,
        line: usize,
    },
    Tier0 {
        raw: String,
        line: usize,
    },
    NaturalLanguage {
        prompt: String,
        force_live_ask: bool,
        line: usize,
    },
    Sleep {
        duration_ms: u64,
        line: usize,
    },
    Include {
        target: String,
        line: usize,
    },
    When {
        predicate: WhenPredicate,
        then_body: Vec<ScriptStmt>,
        else_body: Vec<ScriptStmt>,
        line: usize,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParsedScript {
    pub description: String,
    pub params: Vec<ParamSpec>,
    pub on_error: OnErrorPolicy,
    pub confirm: Option<ConfirmPolicy>,
    pub reply: ReplyPolicy,
    pub trigger: Option<TriggerSpec>,
    pub cooldown_ms: u64,
    pub statements: Vec<ScriptStmt>,
    pub source_sha256: String,
}

impl ParsedScript {
    pub fn count_executable_steps(&self) -> usize {
        fn count_slice(stmts: &[ScriptStmt]) -> usize {
            let mut n = 0;
            for s in stmts {
                match s {
                    ScriptStmt::Let { .. } => {}
                    ScriptStmt::Tier0 { .. }
                    | ScriptStmt::NaturalLanguage { .. }
                    | ScriptStmt::Sleep { .. }
                    | ScriptStmt::Include { .. } => n += 1,
                    ScriptStmt::When {
                        then_body,
                        else_body,
                        ..
                    } => {
                        n += count_slice(then_body).max(count_slice(else_body));
                    }
                }
            }
            n
        }
        count_slice(&self.statements)
    }
}

/// SHA-256-pinned deterministic tool cache generated by `!script compile` or `@trigger every`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScriptLockfile {
    pub version: u32,
    pub script_name: String,
    pub source_sha256: String,
    pub resolved_params: BTreeMap<String, String>,
    pub line_tools: BTreeMap<usize, Vec<SysAdminTool>>,
}
