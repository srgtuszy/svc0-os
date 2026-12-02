//! Host-side adversarial security & rollback tests for `v0.2.0` (`pkg-manager`,
//! `svc-supervisor`, `syscall-tools`, `kernel-reflex`, and `console-io`).

#![forbid(unsafe_code)]

use abi_contract::{
    GuardedExecutionOutcome, ReflexController, SysAdminTool, SyscallExecutor, ToolSafetyClass,
};
use kernel_reflex::EpollReflexController;
use pkg_manager::crypto::{split_gzip_streams, verify_apk_archive, KeyRing};
use pkg_manager::repo_builder::{build_signed_apk_bytes, generate_signing_keypair, SyntheticApkSpec};
use pkg_manager::{ApkConfig, ApkPackageManager};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use svc_supervisor::{ServiceSupervisor, SupervisorConfig};
use syscall_tools::KernelSyscallExecutor;
use verifier_v02_e2e::build_v02_e2e_repo;

struct ScopedTempDir {
    path: PathBuf,
}

impl ScopedTempDir {
    fn new(tag: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "svc0-verifier-v02-{tag}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for ScopedTempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[test]
fn signed_fixture_repo_rejects_tampered_pkg_and_installs_transitive_deps() {
    let tmp = ScopedTempDir::new("fixture-repo");
    let repo_dir = tmp.path().join("repo");
    let root_dir = tmp.path().join("rootfs");
    let cache_dir = tmp.path().join("cache");
    let db_path = tmp.path().join("pkgdb.json");
    let keys_dir = root_dir.join("etc/apk/keys");
    fs::create_dir_all(&keys_dir).unwrap();

    let fake_httpd_elf = b"\x7fELF\x02\x01\x01\x00hello-httpd-static-stub".to_vec();
    let fake_broken_elf = b"\x7fELF\x02\x01\x01\x00broken-daemon-static-stub".to_vec();

    let built = build_v02_e2e_repo(&repo_dir, "x86_64", &fake_httpd_elf, &fake_broken_elf)
        .expect("build_v02_e2e_repo");
    fs::write(keys_dir.join(&built.key_name), &built.public_key_pem).unwrap();
    fs::write(
        root_dir.join("etc/apk/repositories"),
        format!("file://{}\n", repo_dir.display()),
    )
    .unwrap();

    let mgr = ApkPackageManager::new(ApkConfig {
        root_dir: root_dir.clone(),
        cache_dir,
        db_path,
        arch: "x86_64".to_string(),
        repositories: Vec::new(),
        extra_keys_dir: None,
        allow_untrusted: false,
    });

    // 1. Search finds both hello-httpd and hello-lib.
    let found = mgr.search("hello").expect("search hello");
    let names: Vec<&str> = found.iter().map(|p| p.name.as_str()).collect();
    assert!(names.contains(&"hello-httpd"), "missing hello-httpd: {names:?}");
    assert!(names.contains(&"hello-lib"), "missing hello-lib: {names:?}");

    // 2. Tampered package MUST fail both snapshot_before_install and install_package, leaving db empty.
    assert!(
        mgr.snapshot_before_install("tampered-pkg").is_err(),
        "tampered-pkg must fail snapshot_before_install"
    );
    assert!(
        mgr.install_package("tampered-pkg").is_err(),
        "tampered-pkg must fail install_package"
    );
    assert!(mgr.list_installed().unwrap().is_empty());
    assert!(!root_dir.join("usr/bin/tampered-bin").exists());

    // 3. Valid package pulls transitive hello-lib + hello-httpd and passes binary SHA-256 verification.
    let summary = mgr.install_package("hello-httpd").expect("install hello-httpd");
    assert!(summary.contains("hello-lib-1.0-r0"));
    assert!(summary.contains("hello-httpd-1.0-r0"));

    let installed = mgr.list_installed().unwrap();
    let inst_names: Vec<&str> = installed.iter().map(|p| p.name.as_str()).collect();
    assert_eq!(inst_names, vec!["hello-httpd", "hello-lib"]);

    let installed_bin = root_dir.join("usr/bin/hello-httpd");
    assert!(mgr.is_verified_binary(&installed_bin));

    // 4. Flipping 1 byte on the extracted on-disk ELF immediately revokes supervisor exec permission!
    let mut disk_bytes = fs::read(&installed_bin).unwrap();
    let last = disk_bytes.len() - 1;
    disk_bytes[last] ^= 0xff;
    fs::write(&installed_bin, &disk_bytes).unwrap();
    assert!(
        !mgr.is_verified_binary(&installed_bin),
        "1-byte on-disk ELF mutation must fail SHA-256 verification"
    );

    let pkg_for_sup = Arc::new(mgr);
    let sup = ServiceSupervisor::new(SupervisorConfig {
        root_dir: root_dir.clone(),
        services_dir: root_dir.join("etc/svc0/services"),
        cgroup_root: tmp.path().join("cgroup"),
        search_dirs: vec![root_dir.join("usr/bin")],
        verifier: Some(Arc::new(move |p| pkg_for_sup.is_verified_binary(p))),
        default_memory_max_bytes: 64 * 1024 * 1024,
        default_pids_max: 32,
        command_timeout: Duration::from_secs(3),
    });
    let err = sup
        .run_binary("hello-httpd", &["--version".to_string()])
        .expect_err("tampered on-disk ELF must be refused before execve");
    assert!(
        err.contains("unverified binary"),
        "unexpected error for tampered binary: {err}"
    );
}

#[test]
fn datahash_alone_catches_validly_recompressed_substituted_data_stream() {
    let tmp = ScopedTempDir::new("datahash-swap");
    let keys_dir = tmp.path().join("keys");
    fs::create_dir_all(&keys_dir).unwrap();

    let (priv_key, pub_pem) = generate_signing_keypair(2048).expect("keygen");
    let key_name = "adv@local.rsa.pub";
    fs::write(keys_dir.join(key_name), &pub_pem).unwrap();

    let benign = SyntheticApkSpec::new("demo", "1.0-r0").with_file(
        "usr/bin/demo",
        b"\x7fELF\x02\x01\x01\x00benign".to_vec(),
        0o755,
    );
    let evil = SyntheticApkSpec::new("demo", "1.0-r0").with_file(
        "usr/bin/demo",
        b"\x7fELF\x02\x01\x01\x00evil-payload".to_vec(),
        0o755,
    );

    let (benign_apk, c_sum, _) =
        build_signed_apk_bytes(&benign, "x86_64", key_name, &priv_key, true).unwrap();
    let (evil_apk, _, _) =
        build_signed_apk_bytes(&evil, "x86_64", key_name, &priv_key, true).unwrap();

    let benign_streams = split_gzip_streams(&benign_apk).unwrap();
    let evil_streams = split_gzip_streams(&evil_apk).unwrap();

    // Graft validly gzipped evil Stream 2 onto validly RSA-signed benign Stream 0 + Stream 1.
    let mut spliced = Vec::new();
    spliced.extend_from_slice(&benign_streams[0].0);
    spliced.extend_from_slice(&benign_streams[1].0);
    spliced.extend_from_slice(&evil_streams[2].0);

    let cfg = ApkConfig {
        extra_keys_dir: Some(keys_dir),
        ..ApkConfig::default()
    };
    let keyring = KeyRing::from_config(&cfg).unwrap();
    let err = verify_apk_archive(&spliced, Some(&c_sum), &keyring, false)
        .expect_err("spliced data.tar.gz must fail .PKGINFO datahash check");
    assert!(
        err.contains("SHA-256 mismatch"),
        "expected datahash SHA-256 mismatch, got: {err}"
    );
}

#[test]
fn managed_file_and_readonly_invocation_boundaries_hold_under_reflex_gate() {
    let tmp = ScopedTempDir::new("managed-gate");
    let root = tmp.path().join("root");
    fs::create_dir_all(root.join("etc/apk/keys")).unwrap();
    fs::create_dir_all(root.join("var/www")).unwrap();
    fs::write(root.join("etc/shadow"), "root:!:0::::::\n").unwrap();

    let exec = KernelSyscallExecutor::with_root(root.clone());
    let reflex = EpollReflexController::with_software_watchdog(10)
        .with_settle_delay(Duration::ZERO);

    // 1. Writing into /etc/apk/keys and reading /etc/shadow or SSH host private key MUST be rejected.
    for forbidden in [
        SysAdminTool::WriteManagedFile {
            file_path: "/etc/apk/keys/evil.rsa.pub".into(),
            content: "pwn".into(),
        },
        SysAdminTool::ReadConfigFile {
            file_path: "/etc/shadow".into(),
        },
        SysAdminTool::ReadConfigFile {
            file_path: "/etc/ssh/ssh_host_ed25519_key".into(),
        },
        SysAdminTool::ReadConfigFile {
            file_path: "/etc/ssh/authorized_keys".into(),
        },
        SysAdminTool::WriteManagedFile {
            file_path: "/etc/ssh/authorized_keys".into(),
            content: "ssh-ed25519 AAAA".into(),
        },
        SysAdminTool::WriteManagedFile {
            file_path: "/data/overlay/upper/etc/ssh/authorized_keys".into(),
            content: "ssh-ed25519 AAAA".into(),
        },
        SysAdminTool::RunPackageBinary {
            binary: "sh".into(),
            args: vec!["-c".into(), "id".into()],
        },
    ] {
        let out = reflex.execute_guarded(&forbidden, &exec, true);
        assert!(
            matches!(out, GuardedExecutionOutcome::Rejected(_)),
            "expected Rejected for {forbidden:?}, got {out:?}"
        );
    }

    // 2. --version is ReadOnly, whereas arbitrary daemon port arg on RunPackageBinary is Destructive.
    assert_eq!(
        SysAdminTool::RunPackageBinary {
            binary: "hello-httpd".into(),
            args: vec!["--version".into()],
        }
        .safety_class(),
        ToolSafetyClass::ReadOnly
    );
    assert_eq!(
        SysAdminTool::RunPackageBinary {
            binary: "hello-httpd".into(),
            args: vec!["8080".into()],
        }
        .safety_class(),
        ToolSafetyClass::Destructive
    );

    // 3. Valid /var/www/greeting.txt write + read succeeds through the guarded executor.
    let write_ok = reflex.execute_guarded(
        &SysAdminTool::WriteManagedFile {
            file_path: "/var/www/greeting.txt".into(),
            content: "hello-rpi5".into(),
        },
        &exec,
        false,
    );
    assert!(matches!(write_ok, GuardedExecutionOutcome::Executed(ref r) if r.ok));

    let read_res = exec.execute(&SysAdminTool::ReadConfigFile {
        file_path: "/var/www/greeting.txt".into(),
    });
    assert!(read_res.ok);
    assert!(read_res.to_string().contains("hello-rpi5"));
}
