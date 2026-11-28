//! Configuration, binary verification callback, and persisted service spec schema.

use abi_contract::{FORBIDDEN_SHELL_BINARIES, MAX_BINARY_ARGS};
use core::fmt;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

/// Cryptographic / package-database verification hook invoked on canonicalized ELF paths
/// prior to `execve`.
pub type BinaryVerifier = Arc<dyn Fn(&Path) -> bool + Send + Sync>;

/// Configuration for [`crate::ServiceSupervisor`].
#[derive(Clone)]
pub struct SupervisorConfig {
    pub root_dir: PathBuf,
    pub services_dir: PathBuf,
    pub cgroup_root: PathBuf,
    pub search_dirs: Vec<PathBuf>,
    pub verifier: Option<BinaryVerifier>,
    pub default_memory_max_bytes: u64,
    pub default_pids_max: u32,
    pub command_timeout: Duration,
}

impl fmt::Debug for SupervisorConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SupervisorConfig")
            .field("root_dir", &self.root_dir)
            .field("services_dir", &self.services_dir)
            .field("cgroup_root", &self.cgroup_root)
            .field("search_dirs", &self.search_dirs)
            .field(
                "verifier",
                &self.verifier.as_ref().map(|_| "<BinaryVerifier>"),
            )
            .field("default_memory_max_bytes", &self.default_memory_max_bytes)
            .field("default_pids_max", &self.default_pids_max)
            .field("command_timeout", &self.command_timeout)
            .finish()
    }
}

impl Default for SupervisorConfig {
    fn default() -> Self {
        Self {
            root_dir: PathBuf::from("/"),
            services_dir: PathBuf::from("/etc/svc0/services"),
            cgroup_root: PathBuf::from("/sys/fs/cgroup/svc0.slice"),
            search_dirs: vec![
                PathBuf::from("/usr/bin"),
                PathBuf::from("/usr/sbin"),
                PathBuf::from("/bin"),
                PathBuf::from("/sbin"),
                PathBuf::from("/usr/libexec/svc0/plugins"),
            ],
            verifier: None,
            default_memory_max_bytes: 256 * 1024 * 1024,
            default_pids_max: 128,
            command_timeout: Duration::from_secs(10),
        }
    }
}

fn default_enabled() -> bool {
    true
}

/// On-disk JSON specification stored in `<services_dir>/<service>.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServiceSpecFile {
    pub service: String,
    pub binary: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub port: Option<u16>,
    #[serde(default = "default_enabled")]
    pub enabled: bool,
}

/// Returns `true` if `name` matches any banned shell executable (case-insensitive).
pub(crate) fn is_forbidden_shell_name(name: &str) -> bool {
    FORBIDDEN_SHELL_BINARIES
        .iter()
        .any(|sh| name.eq_ignore_ascii_case(sh))
}

/// Validate a supervised service identifier (`1..=32` chars `[a-zA-Z0-9_-]`, no leading `.`/`-`).
pub(crate) fn validate_service_name(service: &str) -> Result<(), String> {
    if service.is_empty()
        || service.len() > 32
        || service.starts_with('.')
        || service.starts_with('-')
        || !service
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err(format!("invalid service identifier '{service}'"));
    }
    Ok(())
}

const ALLOWED_PLUGIN_BINARY_PREFIXES: &[&str] = &[
    "/usr/libexec/svc0/plugins/",
    "/usr/bin/",
    "/usr/sbin/",
    "/bin/",
    "/sbin/",
];

pub(crate) fn validate_args_only(args: &[String]) -> Result<(), String> {
    if args.len() > MAX_BINARY_ARGS {
        return Err(format!(
            "too many binary arguments ({} > {MAX_BINARY_ARGS})",
            args.len()
        ));
    }
    for arg in args {
        if arg.is_empty() || arg.len() > 512 || arg.contains('\0') || arg.contains("..") {
            return Err(format!("invalid or unsafe binary argument '{arg}'"));
        }
        if arg.starts_with('/') {
            if let Some(fname) = Path::new(arg).file_name().and_then(|s| s.to_str()) {
                if is_forbidden_shell_name(fname) {
                    return Err(format!(
                        "forbidden shell path argument '{arg}' is unconditionally banned"
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Validate bare binary name and argument vector prior to path lookup and `execve`.
pub(crate) fn validate_binary_and_args(binary: &str, args: &[String]) -> Result<(), String> {
    if binary.is_empty()
        || binary.len() > 32
        || binary.starts_with('.')
        || binary.starts_with('-')
        || !binary
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'+' | b'-'))
    {
        return Err(format!(
            "invalid bare binary name '{binary}' (paths, traversal, and leading '.'/'-' are forbidden)"
        ));
    }
    if is_forbidden_shell_name(binary) {
        return Err(format!(
            "forbidden shell binary '{binary}' is unconditionally banned"
        ));
    }
    validate_args_only(args)
}

/// Validate an explicit root-confined plugin binary path (or bare binary name) and its `args`.
pub(crate) fn validate_plugin_binary_and_args(binary: &str, args: &[String]) -> Result<(), String> {
    if !binary.starts_with('/') {
        return validate_binary_and_args(binary, args);
    }
    if binary.len() > 256
        || binary.contains('\0')
        || binary.contains("..")
        || binary.contains("//")
        || binary.ends_with('/')
        || !ALLOWED_PLUGIN_BINARY_PREFIXES
            .iter()
            .any(|prefix| binary.starts_with(prefix))
        || !binary
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'/' | b'.' | b'_' | b'+' | b'-'))
    {
        return Err(format!(
            "invalid or disallowed plugin binary path '{binary}'"
        ));
    }
    let Some(fname) = Path::new(binary).file_name().and_then(|s| s.to_str()) else {
        return Err(format!("plugin binary path '{binary}' has no filename"));
    };
    if fname.is_empty() || fname.starts_with('.') || fname.starts_with('-') {
        return Err(format!("invalid plugin binary filename '{fname}'"));
    }
    if is_forbidden_shell_name(fname) {
        return Err(format!(
            "forbidden shell binary '{binary}' is unconditionally banned"
        ));
    }
    validate_args_only(args)
}
