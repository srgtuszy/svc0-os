//! Host-side helper CLI using `pkg-manager` (`#![forbid(unsafe_code)]`) to RSA-verify
//! and pre-seed official Alpine Linux packages (e.g. `wpa_supplicant`, `iw`, `wireless-regdb`,
//! `linux-firmware-brcm`) into a staging root directory when building offline OS images.

#![forbid(unsafe_code)]

use pkg_manager::{ApkConfig, ApkPackageManager};
use std::path::PathBuf;

fn main() {
    let mut args = std::env::args().skip(1);
    let Some(root_str) = args.next() else {
        eprintln!("usage: svc0-seed-apks <root_dir> <arch> <pkg1> [pkg2...]");
        std::process::exit(2);
    };
    let Some(arch) = args.next() else {
        eprintln!("usage: svc0-seed-apks <root_dir> <arch> <pkg1> [pkg2...]");
        std::process::exit(2);
    };
    let pkgs: Vec<String> = args.collect();
    if pkgs.is_empty() {
        eprintln!("usage: svc0-seed-apks <root_dir> <arch> <pkg1> [pkg2...]");
        std::process::exit(2);
    }

    let root_dir = PathBuf::from(&root_str);
    let cache_dir = root_dir.join("var/cache/apk");
    let db_path = root_dir.join("var/lib/svc0/pkgdb.json");
    let _ = std::fs::create_dir_all(&cache_dir);
    if let Some(p) = db_path.parent() {
        let _ = std::fs::create_dir_all(p);
    }

    let cfg = ApkConfig {
        root_dir,
        cache_dir,
        db_path,
        arch,
        ..ApkConfig::default()
    };
    let mgr = ApkPackageManager::new(cfg);

    if let Err(err) = mgr.sync_indexes() {
        eprintln!("[svc0-seed-apks] ERROR syncing APKINDEX: {err}");
        std::process::exit(1);
    }

    for pkg in &pkgs {
        match mgr.install_package(pkg) {
            Ok(summary) => eprintln!("[svc0-seed-apks] {summary}"),
            Err(err) => {
                eprintln!("[svc0-seed-apks] ERROR installing '{pkg}': {err}");
                std::process::exit(1);
            }
        }
    }
}
