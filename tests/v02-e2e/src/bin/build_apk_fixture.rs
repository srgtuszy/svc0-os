//! Helper CLI invoked by `tests/qemu_v02_e2e.py` to emit pure-Rust guest test sources
//! (`--emit-sources <dir>`) or assemble the RSA-signed 3-stream Alpine `.apk` fixture
//! repository (`--build-repo <repo_dir> <arch> <hello_httpd_elf> <broken_daemon_elf>`).

#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::path::PathBuf;
use verifier_v02_e2e::{build_v02_e2e_repo, BROKEN_DAEMON_RUST_SRC, HELLO_HTTPD_RUST_SRC};

fn usage() -> ! {
    eprintln!(
        "usage:\n  build_apk_fixture --emit-sources <out_dir>\n  build_apk_fixture --build-repo <repo_dir> <arch> <hello_httpd_elf> <broken_daemon_elf>"
    );
    std::process::exit(2);
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("--emit-sources") => {
            if args.len() != 2 {
                usage();
            }
            let out_dir = PathBuf::from(&args[1]);
            fs::create_dir_all(&out_dir).expect("failed creating source output dir");
            fs::write(out_dir.join("hello_httpd.rs"), HELLO_HTTPD_RUST_SRC)
                .expect("failed writing hello_httpd.rs");
            fs::write(out_dir.join("broken_daemon.rs"), BROKEN_DAEMON_RUST_SRC)
                .expect("failed writing broken_daemon.rs");
        }
        Some("--build-repo") => {
            if args.len() != 5 {
                usage();
            }
            let repo_dir = PathBuf::from(&args[1]);
            let arch = &args[2];
            let hello_elf = fs::read(&args[3]).expect("failed reading hello_httpd ELF");
            let broken_elf = fs::read(&args[4]).expect("failed reading broken_daemon ELF");
            let built = build_v02_e2e_repo(&repo_dir, arch, &hello_elf, &broken_elf)
                .expect("failed building signed APK fixture repo");
            println!("KEY_NAME={}", built.key_name);
        }
        _ => usage(),
    }
}
