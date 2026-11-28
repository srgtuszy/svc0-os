//! Pure-Rust Alpine Linux `APK` v2 package manager (`crates/pkg-manager`).
//!
//! Provides offline RSA-SHA1/SHA256 `.SIGN.RSA` verification against official Alpine release
//! keys, `APKINDEX.tar.gz` parsing, topological dependency resolution, and transactional
//! `overlayfs` / persistent root installation without C libraries or shell scriptlets.

#![forbid(unsafe_code)]

pub mod crypto;
pub mod index;
pub mod repo_builder;
pub mod transport;

use abi_contract::PackageSummary;
use std::fs;
use std::path::{Path, PathBuf};

/// Configuration and persistent paths for [`ApkPackageManager`].
#[derive(Debug, Clone)]
pub struct ApkConfig {
    pub root_dir: PathBuf,
    pub cache_dir: PathBuf,
    pub db_path: PathBuf,
    pub arch: String,
    pub repositories: Vec<String>,
    pub extra_keys_dir: Option<PathBuf>,
    pub allow_untrusted: bool,
}

impl Default for ApkConfig {
    fn default() -> Self {
        let arch = if cfg!(target_arch = "aarch64") {
            "aarch64"
        } else {
            "x86_64"
        };
        Self {
            root_dir: PathBuf::from("/"),
            cache_dir: PathBuf::from("/var/cache/apk"),
            db_path: PathBuf::from("/var/lib/svc0/pkgdb.json"),
            arch: arch.to_string(),
            repositories: vec![
                "http://dl-cdn.alpinelinux.org/alpine/v3.21/main".to_string(),
                "http://dl-cdn.alpinelinux.org/alpine/v3.21/community".to_string(),
            ],
            extra_keys_dir: None,
            allow_untrusted: false,
        }
    }
}

impl ApkConfig {
    /// Resolve active repositories, preferring non-empty, non-comment lines from
    /// `{root_dir}/etc/apk/repositories` when that file exists and contains entries.
    pub fn active_repositories(&self) -> Vec<String> {
        let repos_file = self.root_dir.join("etc/apk/repositories");
        if let Ok(contents) = fs::read_to_string(&repos_file) {
            let parsed: Vec<String> = contents
                .lines()
                .map(str::trim)
                .filter(|line| !line.is_empty() && !line.starts_with('#'))
                .map(ToOwned::to_owned)
                .collect();
            if !parsed.is_empty() {
                return parsed;
            }
        }
        self.repositories.clone()
    }
}

/// Pure-Rust Alpine APK v2 package manager handle.
#[derive(Debug, Clone, Default)]
pub struct ApkPackageManager {
    config: ApkConfig,
}

impl ApkPackageManager {
    pub fn new(config: ApkConfig) -> Self {
        Self { config }
    }

    pub fn config(&self) -> &ApkConfig {
        &self.config
    }

    pub fn search(&self, _query: &str) -> Result<Vec<PackageSummary>, String> {
        Ok(Vec::new())
    }

    pub fn list_installed(&self) -> Result<Vec<PackageSummary>, String> {
        Ok(Vec::new())
    }

    pub fn is_verified_binary(&self, _path: &Path) -> bool {
        false
    }
}
