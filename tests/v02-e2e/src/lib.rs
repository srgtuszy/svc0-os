//! Pure-Rust signed Alpine `.apk` fixture repository generator and embedded pure-Rust
//! guest test daemon sources for `svc0-os` `v0.2.0` adversarial verification.

#![forbid(unsafe_code)]

use pkg_manager::crypto::split_gzip_streams;
use pkg_manager::repo_builder::{build_signed_repo, SyntheticApkSpec};
use std::fs;
use std::path::Path;

/// 100% pure-Rust, zero-C static HTTP responder source compiled for `x86_64-unknown-linux-musl`
/// during the `v0.2.0` QEMU E2E gate.
///
/// - `hello-httpd --version` prints `"hello-httpd 1.0.0"` and exits `0` (`ReadOnly` invocation).
/// - `hello-httpd <port>` binds `0.0.0.0:<port>`, flushes `"hello-httpd ready"` to `stdout`,
///   tolerates bare TCP health probes (`EOF` on `read`), and replies with `SVC0_HTTP_OK`.
pub const HELLO_HTTPD_RUST_SRC: &str = r#"#![forbid(unsafe_code)]
use std::env;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::time::Duration;

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if matches!(args.first().map(String::as_str), Some("--version" | "-V")) {
        println!("hello-httpd 1.0.0");
        let _ = std::io::stdout().flush();
        return;
    }
    let port: u16 = args
        .first()
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(8080);
    let listener = TcpListener::bind(("0.0.0.0", port)).expect("hello-httpd bind failed");
    println!("hello-httpd ready");
    let _ = std::io::stdout().flush();

    for conn in listener.incoming() {
        let Ok(mut stream) = conn else {
            continue;
        };
        let _ = stream.set_read_timeout(Some(Duration::from_millis(150)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
        let mut req_buf = [0u8; 512];
        if let Ok(0) = stream.read(&mut req_buf) {
            // Bare TCP connect+close from supervisor health_probe; do not write to closed peer.
            continue;
        }
        let resp = b"HTTP/1.0 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 12\r\nConnection: close\r\n\r\nSVC0_HTTP_OK";
        let _ = stream.write_all(resp);
        let _ = stream.flush();
    }
}
"#;

/// 100% pure-Rust failing daemon source used to trigger live `svc-supervisor` + `kernel-reflex`
/// health-probe failure and automatic service rollback.
pub const BROKEN_DAEMON_RUST_SRC: &str = r#"#![forbid(unsafe_code)]
use std::io::Write;

fn main() {
    eprintln!("fatal config error");
    let _ = std::io::stderr().flush();
    std::process::exit(1);
}
"#;

/// Metadata returned after assembling the signed `v0.2.0` E2E APK repository.
#[derive(Debug, Clone)]
pub struct BuiltFixtureRepo {
    pub key_name: String,
    pub public_key_pem: String,
}

/// Build an RSA-2048 signed 3-stream Alpine `.apk` repository under `{repo_root}/{arch}/`
/// containing:
/// 1. `hello-lib-1.0-r0` (support library/config dependency)
/// 2. `hello-httpd-1.0-r0` (depends on `hello-lib`, installs `/usr/bin/hello-httpd`)
/// 3. `broken-daemon-1.0-r0` (installs `/usr/bin/broken-daemon`)
/// 4. `tampered-pkg-1.0-r0` (validly indexed and signed, then corrupted by flipping 1 byte
///    inside Stream 2 `data.tar.gz` post-signing!)
pub fn build_v02_e2e_repo(
    repo_root: &Path,
    arch: &str,
    hello_httpd_elf: &[u8],
    broken_daemon_elf: &[u8],
) -> Result<BuiltFixtureRepo, String> {
    if hello_httpd_elf.len() < 4 || &hello_httpd_elf[..4] != b"\x7fELF" {
        return Err("hello_httpd_elf is not a valid ELF binary".to_string());
    }
    if broken_daemon_elf.len() < 4 || &broken_daemon_elf[..4] != b"\x7fELF" {
        return Err("broken_daemon_elf is not a valid ELF binary".to_string());
    }

    let specs = vec![
        SyntheticApkSpec::new("hello-lib", "1.0-r0")
            .with_description("Pure-Rust support library metadata for hello-httpd")
            .with_provides(["so:libhello.so.1=1.0"])
            .with_dir("etc/hello-httpd", 0o755)
            .with_file(
                "etc/hello-httpd/mime.types",
                b"text/plain txt\ntext/html html\n".to_vec(),
                0o644,
            ),
        SyntheticApkSpec::new("hello-httpd", "1.0-r0")
            .with_description("Static pure-Rust HTTP responder for svc0-os E2E verification")
            .with_dependencies(["hello-lib"])
            .with_provides(["cmd:hello-httpd=1.0-r0"])
            .with_file("usr/bin/hello-httpd", hello_httpd_elf.to_vec(), 0o755),
        SyntheticApkSpec::new("broken-daemon", "1.0-r0")
            .with_description("Intentionally failing daemon exercising supervisor rollback")
            .with_provides(["cmd:broken-daemon=1.0-r0"])
            .with_file("usr/bin/broken-daemon", broken_daemon_elf.to_vec(), 0o755),
        SyntheticApkSpec::new("tampered-pkg", "1.0-r0")
            .with_description("Signed APK whose data.tar.gz stream has 1 byte flipped post-signing")
            .with_file("usr/bin/tampered-bin", hello_httpd_elf.to_vec(), 0o755),
    ];

    let (key_name, public_key_pem) = build_signed_repo(repo_root, arch, &specs)?;

    // Flip strictly 1 byte inside Stream 2 (`data.tar.gz`) of `tampered-pkg-1.0-r0.apk` AFTER
    // signing so `APKINDEX.tar.gz` and Stream 0's `.SIGN.RSA256` over `control.tar.gz` remain
    // intact while `data.tar.gz` integrity/datahash verification MUST reject installation.
    let tampered_path = repo_root.join(arch).join("tampered-pkg-1.0-r0.apk");
    let mut raw_apk = fs::read(&tampered_path)
        .map_err(|e| format!("failed reading '{}': {e}", tampered_path.display()))?;
    let streams = split_gzip_streams(&raw_apk)
        .map_err(|e| format!("failed splitting streams of '{}': {e}", tampered_path.display()))?;
    if streams.len() != 3 {
        return Err(format!(
            "expected 3 gzip streams in signed tampered-pkg, got {}",
            streams.len()
        ));
    }
    let stream2_offset = streams[0].0.len() + streams[1].0.len();
    let stream2_len = streams[2].0.len();
    if stream2_len < 16 {
        return Err(format!(
            "unexpectedly short data.tar.gz stream ({stream2_len} bytes)"
        ));
    }
    let flip_pos = stream2_offset + (stream2_len - 12);
    raw_apk[flip_pos] ^= 0x01;
    fs::write(&tampered_path, &raw_apk)
        .map_err(|e| format!("failed writing tampered '{}': {e}", tampered_path.display()))?;

    Ok(BuiltFixtureRepo {
        key_name,
        public_key_pem,
    })
}
