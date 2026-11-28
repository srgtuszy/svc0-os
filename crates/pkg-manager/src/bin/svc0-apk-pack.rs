//! Pure-Rust CLI tool (`#![forbid(unsafe_code)]`) packing a plugin staging directory
//! (`usr/lib/svc0/plugins/*.plugin` + binaries/scripts) into an RSA-signed Alpine `.apk`
//! and `APKINDEX.tar.gz` repository via `pkg_manager::repo_builder`.

#![forbid(unsafe_code)]

use pkg_manager::repo_builder::{build_signed_repo, package_plugin_directory};
use std::path::PathBuf;

fn print_usage() {
    eprintln!(
        "usage: svc0-apk-pack --staging <dir> --out-repo <dir> --name <pkg> --version <ver> [--arch <arch>] [--desc <text>] [--dep <dep>]"
    );
    eprintln!(
        "   or: svc0-apk-pack <staging_dir> <out_repo_dir> <pkg_name> <version> [arch] [description]"
    );
}

struct PackArgs {
    staging_dir: PathBuf,
    out_repo: PathBuf,
    pkg_name: String,
    version: String,
    arch: String,
    description: String,
    dependencies: Vec<String>,
}

fn parse_cli_args() -> Result<PackArgs, String> {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    if raw.is_empty() || raw.iter().any(|a| a == "-h" || a == "--help") {
        return Err(String::new());
    }

    if !raw[0].starts_with('-') {
        if raw.len() < 4 {
            return Err("expected at least 4 positional arguments".to_string());
        }
        let default_arch = if cfg!(target_arch = "aarch64") {
            "aarch64"
        } else {
            "x86_64"
        };
        return Ok(PackArgs {
            staging_dir: PathBuf::from(&raw[0]),
            out_repo: PathBuf::from(&raw[1]),
            pkg_name: raw[2].clone(),
            version: raw[3].clone(),
            arch: raw
                .get(4)
                .cloned()
                .unwrap_or_else(|| default_arch.to_string()),
            description: raw
                .get(5)
                .cloned()
                .unwrap_or_else(|| format!("svc0-os plugin package {}", raw[2])),
            dependencies: Vec::new(),
        });
    }

    let mut staging_dir: Option<PathBuf> = None;
    let mut out_repo: Option<PathBuf> = None;
    let mut pkg_name: Option<String> = None;
    let mut version: Option<String> = None;
    let mut arch = if cfg!(target_arch = "aarch64") {
        "aarch64".to_string()
    } else {
        "x86_64".to_string()
    };
    let mut description: Option<String> = None;
    let mut dependencies = Vec::new();

    let mut i = 0;
    while i < raw.len() {
        let flag = raw[i].as_str();
        let next_val = |idx: usize| -> Result<String, String> {
            raw.get(idx + 1)
                .cloned()
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match flag {
            "--staging" => {
                staging_dir = Some(PathBuf::from(next_val(i)?));
                i += 2;
            }
            "--out-repo" | "--out" => {
                out_repo = Some(PathBuf::from(next_val(i)?));
                i += 2;
            }
            "--name" => {
                pkg_name = Some(next_val(i)?);
                i += 2;
            }
            "--version" => {
                version = Some(next_val(i)?);
                i += 2;
            }
            "--arch" => {
                arch = next_val(i)?;
                i += 2;
            }
            "--desc" | "--description" => {
                description = Some(next_val(i)?);
                i += 2;
            }
            "--dep" => {
                dependencies.push(next_val(i)?);
                i += 2;
            }
            other => return Err(format!("unknown flag '{other}'")),
        }
    }

    let name = pkg_name.ok_or_else(|| "missing --name".to_string())?;
    Ok(PackArgs {
        staging_dir: staging_dir.ok_or_else(|| "missing --staging".to_string())?,
        out_repo: out_repo.ok_or_else(|| "missing --out-repo".to_string())?,
        description: description.unwrap_or_else(|| format!("svc0-os plugin package {name}")),
        pkg_name: name,
        version: version.ok_or_else(|| "missing --version".to_string())?,
        arch,
        dependencies,
    })
}

fn main() {
    let args = match parse_cli_args() {
        Ok(a) => a,
        Err(msg) => {
            if !msg.is_empty() {
                eprintln!("[svc0-apk-pack] ERROR: {msg}");
            }
            print_usage();
            std::process::exit(2);
        }
    };

    let spec = match package_plugin_directory(
        &args.staging_dir,
        &args.pkg_name,
        &args.version,
        &args.description,
        &args.dependencies,
    ) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("[svc0-apk-pack] ERROR packaging directory: {err}");
            std::process::exit(1);
        }
    };

    match build_signed_repo(&args.out_repo, &args.arch, &[spec]) {
        Ok((key_name, _pub_pem)) => {
            let apk_path = args
                .out_repo
                .join(&args.arch)
                .join(format!("{}-{}.apk", args.pkg_name, args.version));
            let index_path = args.out_repo.join(&args.arch).join("APKINDEX.tar.gz");
            println!(
                "[svc0-apk-pack] packed {} & {} (key={})",
                apk_path.display(),
                index_path.display(),
                key_name
            );
        }
        Err(err) => {
            eprintln!("[svc0-apk-pack] ERROR building signed repo: {err}");
            std::process::exit(1);
        }
    }
}
