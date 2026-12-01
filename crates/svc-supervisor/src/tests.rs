//! Comprehensive unit tests for `svc-supervisor`:
//! - `SupervisorConfig` defaults, `Debug`, and `Send + Sync` bounds
//! - `execve_verified` boundary: ELF magic enforcement (`#!` rejection), shell rejection,
//!   `root_dir` confinement, `BinaryVerifier` enforcement
//! - `run_binary` stdout capture, non-zero exit codes, and `command_timeout` `SIGKILL`
//! - `upsert_service`, `cgroup v2` file writes, `list_services`, `read_logs`, `control_service`,
//!   on-disk spec persistence, and `autostart_enabled_services`
//! - `probe_service` (PID crash + unbound TCP port + last-3-log reporting) and `restore_service` rollback

use super::*;
use crate::cgroup::{parse_proc_stat, parse_status_vm_rss_kib};
use crate::exec::{
    create_cloexec_pipe, push_bounded_log_line, spawn_capped_output_reader,
    MAX_ONESHOT_OUTPUT_BYTES, MAX_RING_LOG_BYTES, MAX_RING_LOG_LINES,
};
use abi_contract::{FORBIDDEN_SHELL_BINARIES, MAX_BINARY_ARGS};
use std::fs::{self, File};
use std::io::Write;
use std::net::TcpListener;
use std::os::unix::fs::{symlink, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

static TEST_COUNTER: AtomicUsize = AtomicUsize::new(0);

struct TempSandbox {
    root: PathBuf,
    bin_dir: PathBuf,
    services_dir: PathBuf,
    cgroup_root: PathBuf,
}

impl TempSandbox {
    fn new(prefix: &str) -> Self {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "svc0-sup-test-{prefix}-{}-{id}-{nanos}",
            std::process::id()
        ));
        let bin_dir = root.join("bin");
        let services_dir = root.join("services");
        let cgroup_root = root.join("cgroup");

        fs::create_dir_all(&bin_dir).expect("create bin_dir");
        fs::create_dir_all(&services_dir).expect("create services_dir");
        fs::create_dir_all(&cgroup_root).expect("create cgroup_root");

        Self {
            root,
            bin_dir,
            services_dir,
            cgroup_root,
        }
    }

    fn copy_host_elf(&self, candidates: &[&str], dest_name: &str) -> PathBuf {
        let src = candidates
            .iter()
            .map(Path::new)
            .find(|p| p.exists())
            .unwrap_or_else(|| panic!("missing host test binary from candidates {candidates:?}"));
        let dst = self.bin_dir.join(dest_name);
        fs::copy(src, &dst).expect("copy host ELF");
        let mut perms = fs::metadata(&dst).expect("stat copied ELF").permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&dst, perms).expect("chmod 0755 copied ELF");
        dst
    }

    fn populate_standard_binaries(&self) {
        self.copy_host_elf(&["/bin/echo", "/usr/bin/echo"], "test-echo");
        self.copy_host_elf(&["/bin/sleep", "/usr/bin/sleep"], "test-sleep");
        self.copy_host_elf(&["/bin/false", "/usr/bin/false"], "test-fail");
    }

    fn base_config(&self) -> SupervisorConfig {
        SupervisorConfig {
            root_dir: self.root.clone(),
            services_dir: self.services_dir.clone(),
            cgroup_root: self.cgroup_root.clone(),
            search_dirs: vec![self.bin_dir.clone()],
            verifier: None,
            default_memory_max_bytes: 64 * 1024 * 1024,
            default_pids_max: 64,
            command_timeout: Duration::from_secs(5),
        }
    }
}

impl Drop for TempSandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn assert_send_sync<T: Send + Sync>() {}

#[test]
fn config_defaults_debug_and_send_sync_bounds() {
    assert_send_sync::<SupervisorConfig>();
    assert_send_sync::<ServiceSupervisor>();

    let cfg = SupervisorConfig::default();
    assert_eq!(cfg.root_dir, PathBuf::from("/"));
    assert_eq!(cfg.services_dir, PathBuf::from("/etc/svc0/services"));
    assert_eq!(cfg.cgroup_root, PathBuf::from("/sys/fs/cgroup/svc0.slice"));
    assert_eq!(
        cfg.search_dirs,
        vec![
            PathBuf::from("/usr/bin"),
            PathBuf::from("/usr/sbin"),
            PathBuf::from("/bin"),
            PathBuf::from("/sbin"),
            PathBuf::from("/usr/libexec/svc0/plugins"),
        ]
    );
    assert!(cfg.verifier.is_none());
    assert_eq!(cfg.default_memory_max_bytes, 256 * 1024 * 1024);
    assert_eq!(cfg.default_pids_max, 128);
    assert_eq!(cfg.command_timeout, Duration::from_secs(10));

    let mut with_verifier = cfg.clone();
    with_verifier.verifier = Some(Arc::new(|_| true));
    let dbg = format!("{with_verifier:?}");
    assert!(dbg.contains("SupervisorConfig"));
    assert!(dbg.contains("<BinaryVerifier>"));
}

#[test]
fn proc_stat_and_status_parsers_handle_edge_cases() {
    let sample = "4242 (weird (comm) proc) S 1 4242 4242 0 -1 4194304 100 0 0 0 5 2 0 0 20 0 3 0 987654321 12345678 512";
    let parsed = parse_proc_stat(sample).expect("parse stat");
    assert_eq!(parsed.state, 'S');
    assert_eq!(parsed.starttime, 987_654_321);

    let zombie = "99 (z) Z 1 99 99 0 -1 0 0 0 0 0 0 0 0 0 20 0 1 0 55555 0 0";
    let z_parsed = parse_proc_stat(zombie).expect("parse zombie");
    assert_eq!(z_parsed.state, 'Z');
    assert_eq!(z_parsed.starttime, 55_555);

    let status_sample = "Name:\ttest-sleep\nState:\tS (sleeping)\nVmSize:\t    4200 kB\nVmRSS:\t    1384 kB\nThreads:\t1\n";
    assert_eq!(parse_status_vm_rss_kib(status_sample), Some(1384));
}

#[test]
fn run_binary_captures_stdout_nonzero_exit_and_enforces_timeout() {
    let sb = TempSandbox::new("run-bin");
    sb.populate_standard_binaries();

    let sup = ServiceSupervisor::new(sb.base_config());

    let ok_out = sup
        .run_binary("test-echo", &["hello".to_string(), "pure-rust".to_string()])
        .expect("run test-echo");
    assert_eq!(ok_out.exit_code, 0);
    assert!(!ok_out.timed_out);
    assert_eq!(ok_out.stdout.trim(), "hello pure-rust");
    assert!(ok_out.stderr.is_empty());

    let fail_out = sup.run_binary("test-fail", &[]).expect("run test-fail");
    assert_ne!(fail_out.exit_code, 0);
    assert!(!fail_out.timed_out);

    let mut short_cfg = sb.base_config();
    short_cfg.command_timeout = Duration::from_millis(150);
    let fast_timeout_sup = ServiceSupervisor::new(short_cfg);

    let started = Instant::now();
    let timed_out = fast_timeout_sup
        .run_binary("test-sleep", &["10".to_string()])
        .expect("run test-sleep with timeout");
    assert!(timed_out.timed_out, "expected command to time out");
    assert!(
        started.elapsed() < Duration::from_secs(3),
        "timeout enforcement took too long: {:?}",
        started.elapsed()
    );
}

#[test]
fn execve_boundary_rejects_shells_shebang_scripts_root_escape_and_unverified() {
    let sb = TempSandbox::new("security");
    sb.populate_standard_binaries();

    // Even if a binary named after a shell existed in search_dirs, it must be blocked.
    for sh in FORBIDDEN_SHELL_BINARIES {
        let sup = ServiceSupervisor::new(sb.base_config());
        let err = sup
            .run_binary(sh, &[])
            .expect_err("expected shell binary name to be rejected");
        assert!(
            err.contains("forbidden") || err.contains("banned"),
            "unexpected error for {sh}: {err}"
        );
    }
    let sup = ServiceSupervisor::new(sb.base_config());
    assert!(sup.run_binary("SH", &[]).is_err());
    assert!(sup.run_binary("BASH", &[]).is_err());
    assert!(sup.run_binary("../test-echo", &[]).is_err());
    assert!(sup.run_binary(".hidden", &[]).is_err());
    assert!(sup.run_binary("-leading-dash", &[]).is_err());

    let too_many_args: Vec<String> = (0..=MAX_BINARY_ARGS).map(|i| i.to_string()).collect();
    assert!(sup.run_binary("test-echo", &too_many_args).is_err());

    // Write an executable `#!` script into search_dirs -> must be rejected by 4-byte ELF magic check.
    let script_path = sb.bin_dir.join("test-script");
    fs::write(&script_path, b"#!/usr/bin/env python3\nprint('pwn')\n").expect("write script");
    let mut script_perms = fs::metadata(&script_path).expect("stat script").permissions();
    script_perms.set_mode(0o755);
    fs::set_permissions(&script_path, script_perms).expect("chmod script");

    let script_err = sup
        .run_binary("test-script", &[])
        .expect_err("shebang script must be rejected");
    assert!(
        script_err.contains("ELF"),
        "expected ELF magic error, got: {script_err}"
    );
    assert!(sup
        .upsert_service("bad-script", "test-script", &[], None)
        .is_err());

    // Symlink escaping `config.root_dir` must be rejected after canonicalization.
    let host_echo = if Path::new("/bin/echo").exists() {
        "/bin/echo"
    } else {
        "/usr/bin/echo"
    };
    let escape_link = sb.bin_dir.join("escape-echo");
    symlink(host_echo, &escape_link).expect("create symlink outside root_dir");
    let escape_err = sup
        .run_binary("escape-echo", &["hi".to_string()])
        .expect_err("symlink outside root_dir must be rejected");
    assert!(
        escape_err.contains("outside root_dir"),
        "unexpected escape error: {escape_err}"
    );

    // Cryptographic BinaryVerifier callback must allow verified ELF and reject unverified ELF.
    let mut verified_cfg = sb.base_config();
    verified_cfg.verifier = Some(Arc::new(|resolved: &Path| {
        resolved
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n == "test-echo")
    }));
    let verified_sup = ServiceSupervisor::new(verified_cfg);

    let allowed = verified_sup
        .run_binary("test-echo", &["verified-ok".to_string()])
        .expect("verified binary should execute");
    assert_eq!(allowed.stdout.trim(), "verified-ok");

    let denied_err = verified_sup
        .run_binary("test-sleep", &["1".to_string()])
        .expect_err("unverified binary must be rejected");
    assert!(
        denied_err.contains("unverified") || denied_err.contains("verifier"),
        "unexpected verifier error: {denied_err}"
    );
}

#[test]
fn lifecycle_cgroup_logs_control_persistence_and_autostart() {
    let sb = TempSandbox::new("lifecycle");
    sb.populate_standard_binaries();

    let cfg = sb.base_config();
    {
        let sup = ServiceSupervisor::new(cfg.clone());

        // Verify stdout capture into service ring buffer.
        sup.upsert_service(
            "greeter",
            "test-echo",
            &["boot-greeting-line".to_string()],
            None,
        )
        .expect("upsert greeter");

        let deadline = Instant::now() + Duration::from_secs(2);
        let mut captured_lines = Vec::new();
        while Instant::now() < deadline {
            let log_out = sup.read_logs("greeter", Some(10), None).expect("read_logs");
            if !log_out.lines.is_empty() {
                captured_lines = log_out.lines;
                break;
            }
            thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(captured_lines, vec!["[stdout] boot-greeting-line"]);
        sup.control_service("greeter", ServiceAction::Stop)
            .expect("stop greeter");

        // Start long-running supervised service and inspect cgroup v2 slice + persistence.
        let summary_msg = sup
            .upsert_service("sleeper", "test-sleep", &["30".to_string()], None)
            .expect("upsert sleeper");
        assert!(summary_msg.contains("pid="));

        let slice_dir = sb.cgroup_root.join("sleeper");
        assert_eq!(
            fs::read_to_string(slice_dir.join("memory.max"))
                .expect("memory.max")
                .trim(),
            (64 * 1024 * 1024).to_string()
        );
        assert_eq!(
            fs::read_to_string(slice_dir.join("pids.max"))
                .expect("pids.max")
                .trim(),
            "64"
        );

        let list = sup.list_services().expect("list_services");
        let sleeper = list
            .iter()
            .find(|s| s.name == "sleeper")
            .expect("sleeper present");
        assert_eq!(sleeper.state, "running");
        let first_pid = sleeper.pid.expect("running pid");
        assert_eq!(
            fs::read_to_string(slice_dir.join("cgroup.procs"))
                .expect("cgroup.procs")
                .trim(),
            first_pid.to_string()
        );

        // Restart increments restart_count and spawns a fresh PID.
        sup.control_service("sleeper", ServiceAction::Restart)
            .expect("restart sleeper");
        let after_restart = sup.list_services().expect("list after restart");
        let restarted = after_restart
            .iter()
            .find(|s| s.name == "sleeper")
            .expect("sleeper present");
        assert_eq!(restarted.state, "running");
        assert_eq!(restarted.restart_count, 1);
        assert_ne!(restarted.pid, Some(first_pid));

        // Stop marks enabled=false and terminates child.
        sup.control_service("sleeper", ServiceAction::Stop)
            .expect("stop sleeper");
        let after_stop = sup.list_services().expect("list after stop");
        let stopped = after_stop
            .iter()
            .find(|s| s.name == "sleeper")
            .expect("sleeper present");
        assert_eq!(stopped.state, "stopped");
        assert!(stopped.pid.is_none());

        // Start again so `enabled: true` is persisted on disk before supervisor drop (`stop_all`).
        sup.control_service("sleeper", ServiceAction::Start)
            .expect("start sleeper again");
    }

    // Reload supervisor from persisted specs on disk and run `autostart_enabled_services`.
    let reloaded = ServiceSupervisor::new(cfg);
    let initial_list = reloaded.list_services().expect("reloaded list");
    let sleeper_before = initial_list
        .iter()
        .find(|s| s.name == "sleeper")
        .expect("persisted sleeper loaded");
    assert_eq!(sleeper_before.state, "stopped");

    let results = reloaded.autostart_enabled_services();
    assert_eq!(results.len(), 1);
    assert!(results[0].is_ok(), "autostart failed: {:?}", results[0]);

    let post_autostart = reloaded.list_services().expect("post autostart list");
    let sleeper_after = post_autostart
        .iter()
        .find(|s| s.name == "sleeper")
        .expect("sleeper running");
    assert_eq!(sleeper_after.state, "running");
    assert!(sleeper_after.pid.is_some());
}

#[test]
fn probe_service_and_restore_service_rollback_on_exit_and_unbound_port() {
    let sb = TempSandbox::new("rollback");
    sb.populate_standard_binaries();

    // Spin up a local TCP accept loop simulating a healthy bound port for the initial service.
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    listener
        .set_nonblocking(true)
        .expect("set_nonblocking listener");
    let healthy_port = listener.local_addr().expect("local_addr").port();
    let stop_listener = Arc::new(AtomicBool::new(false));
    let stop_flag = Arc::clone(&stop_listener);
    let accept_thread = thread::spawn(move || {
        while !stop_flag.load(Ordering::Relaxed) {
            let _ = listener.accept();
            thread::sleep(Duration::from_millis(10));
        }
    });

    // Allocate an unused port by binding and immediately dropping a second listener.
    let closed_port = {
        let tmp = TcpListener::bind("127.0.0.1:0").expect("bind closed port");
        tmp.local_addr().expect("closed addr").port()
    };

    let sup = ServiceSupervisor::new(sb.base_config());

    // 1. Start healthy "web" service and verify `probe_service` succeeds.
    let init_tool = SysAdminTool::UpsertService {
        service: "web".to_string(),
        binary: "test-sleep".to_string(),
        args: vec!["30".to_string()],
        port: Some(healthy_port),
    };
    let init_snap = sup
        .snapshot_service(&init_tool)
        .expect("snapshot init")
        .expect("some snapshot");
    sup.upsert_service(
        "web",
        "test-sleep",
        &["30".to_string()],
        Some(healthy_port),
    )
    .expect("upsert healthy web");
    sup.probe_service(&init_snap)
        .expect("healthy web should pass TCP probe");

    // 2. Attempt bad upgrade of "web" to `test-fail` (`exit 1`) -> probe fails -> rollback restores `test-sleep`!
    let bad_upgrade_tool = SysAdminTool::UpsertService {
        service: "web".to_string(),
        binary: "test-fail".to_string(),
        args: vec![],
        port: Some(closed_port),
    };
    let upgrade_snap = sup
        .snapshot_service(&bad_upgrade_tool)
        .expect("snapshot before upgrade")
        .expect("some upgrade snapshot");

    sup.upsert_service("web", "test-fail", &[], Some(closed_port))
        .expect("upsert broken web");
    let probe_err = sup
        .probe_service(&upgrade_snap)
        .expect_err("probe must fail when child exits immediately");
    assert!(
        probe_err.contains("exited") && probe_err.contains("last logs:"),
        "unexpected probe error: {probe_err}"
    );

    let restore_msg = sup
        .restore_service(&upgrade_snap)
        .expect("restore previous running web spec");
    assert!(restore_msg.contains("restarted"));

    let services_after_rb = sup.list_services().expect("list after rollback");
    let restored_web = services_after_rb
        .iter()
        .find(|s| s.name == "web")
        .expect("web still present");
    assert_eq!(restored_web.binary, "test-sleep");
    assert_eq!(restored_web.port, Some(healthy_port));
    assert_eq!(restored_web.state, "running");
    assert!(restored_web.pid.is_some());
    sup.probe_service(&init_snap)
        .expect("restored web passes probe");

    // 3. Brand-new service that stays alive (`test-sleep`) but fails to bind expected TCP port:
    //    `probe_service` fails after 12 attempts (~600ms) with last logs, and `restore_service`
    //    deletes its spec file!
    let new_bad_port_tool = SysAdminTool::UpsertService {
        service: "unready-api".to_string(),
        binary: "test-sleep".to_string(),
        args: vec!["30".to_string()],
        port: Some(closed_port),
    };
    let new_snap = sup
        .snapshot_service(&new_bad_port_tool)
        .expect("snapshot new service")
        .expect("some snapshot");

    sup.upsert_service(
        "unready-api",
        "test-sleep",
        &["30".to_string()],
        Some(closed_port),
    )
    .expect("upsert unready-api");
    assert!(sb.services_dir.join("unready-api.json").exists());

    let tcp_err = sup
        .probe_service(&new_snap)
        .expect_err("probe must fail when expected TCP port is never bound");
    assert!(
        tcp_err.contains(&format!("127.0.0.1:{closed_port}")) && tcp_err.contains("last logs:"),
        "unexpected TCP probe error: {tcp_err}"
    );

    sup.restore_service(&new_snap)
        .expect("rollback brand-new failed service");
    assert!(!sb.services_dir.join("unready-api.json").exists());
    let final_list = sup.list_services().expect("final list");
    assert!(final_list.iter().all(|s| s.name != "unready-api"));

    stop_listener.store(true, Ordering::Relaxed);
    let _ = accept_thread.join();
}

#[test]
fn pid1_reaper_echild_tolerance_and_output_ring_caps() {
    let sb = TempSandbox::new("reaper-caps");
    sb.populate_standard_binaries();
    let sup = ServiceSupervisor::new(sb.base_config());

    // 1. Simulate PID 1's background `SIGCHLD` reaper reaping the child BEFORE `ServiceSupervisor`
    //    calls `waitpid(pid, WNOHANG)` -> `ECHILD` must be treated cleanly as exited!
    let snap = sup
        .snapshot_service(&SysAdminTool::UpsertService {
            service: "ephemeral".to_string(),
            binary: "test-fail".to_string(),
            args: vec![],
            port: None,
        })
        .expect("snapshot")
        .expect("some snapshot");

    let msg = sup
        .upsert_service("ephemeral", "test-fail", &[], None)
        .expect("upsert ephemeral");
    let pid: u32 = msg
        .split("pid=")
        .nth(1)
        .and_then(|s| s.split(',').next())
        .and_then(|s| s.parse().ok())
        .expect("extract pid from upsert summary");

    let mut raw_status: libc::c_int = 0;
    // SAFETY: Waiting specifically on `pid > 1` spawned above to simulate PID 1's reaper consuming its exit status.
    let _ = unsafe { libc::waitpid(pid as libc::pid_t, &mut raw_status, 0) };

    assert!(sup.probe_service(&snap).is_err());
    let svcs = sup.list_services().expect("list after external reap");
    let eph = svcs
        .iter()
        .find(|s| s.name == "ephemeral")
        .expect("ephemeral entry");
    assert!(eph.pid.is_none());
    sup.control_service("ephemeral", ServiceAction::Stop)
        .expect("stop already-reaped service cleanly");

    // 2. Verify 8192-byte output cap drains excess pipe writes without blocking writer.
    let (read_fd, write_fd) = create_cloexec_pipe().expect("pipe2");
    let reader = spawn_capped_output_reader(File::from(read_fd), MAX_ONESHOT_OUTPUT_BYTES);
    {
        let mut writer = File::from(write_fd);
        let payload = vec![b'x'; 24_576];
        writer.write_all(&payload).expect("write 24 KiB without blocking");
    }
    let capped = reader.join().expect("join output reader");
    assert_eq!(capped.len(), MAX_ONESHOT_OUTPUT_BYTES);

    // 3. Verify 256-line / 64 KiB log ring buffer cap and MAX_SERVICE_LOG_LINES read_logs cap.
    let ring = Arc::new(Mutex::new(VecDeque::new()));
    for i in 0..320 {
        push_bounded_log_line(&ring, "[stdout]", &format!("entry-{i:04}-{}", "a".repeat(300)));
    }
    {
        let guard = ring.lock().expect("lock ring");
        assert!(guard.len() <= MAX_RING_LOG_LINES);
        let total_bytes: usize = guard.iter().map(|(_, s)| s.len()).sum();
        assert!(total_bytes <= MAX_RING_LOG_BYTES);
    }
}

#[test]
fn run_plugin_binary_stdin_stdout_timeout_and_security_gates() {
    let sb = TempSandbox::new("plugin-exec");
    sb.populate_standard_binaries();

    // Install verified plugin ELFs under `<root_dir>/usr/libexec/svc0/plugins/`.
    let plugin_dir = sb.root.join("usr/libexec/svc0/plugins");
    fs::create_dir_all(&plugin_dir).expect("create plugin libexec dir");
    let cat_src = ["/bin/cat", "/usr/bin/cat"]
        .into_iter()
        .map(Path::new)
        .find(|p| p.exists())
        .expect("host cat binary");
    let plugin_cat = plugin_dir.join("test-cat");
    fs::copy(cat_src, &plugin_cat).expect("copy cat");
    fs::set_permissions(&plugin_cat, fs::Permissions::from_mode(0o755)).unwrap();

    let sleep_src = ["/bin/sleep", "/usr/bin/sleep"]
        .into_iter()
        .map(Path::new)
        .find(|p| p.exists())
        .expect("host sleep binary");
    let plugin_sleep = plugin_dir.join("test-sleep");
    fs::copy(sleep_src, &plugin_sleep).expect("copy sleep");
    fs::set_permissions(&plugin_sleep, fs::Permissions::from_mode(0o755)).unwrap();

    // Also place a forbidden shebang script and a disallowed `/tmp` binary.
    let shebang_plugin = plugin_dir.join("bad-shebang");
    fs::write(&shebang_plugin, b"#!/bin/sh\necho pwn\n").unwrap();
    fs::set_permissions(&shebang_plugin, fs::Permissions::from_mode(0o755)).unwrap();

    let mut cfg = sb.base_config();
    cfg.verifier = Some(Arc::new(|resolved: &Path| {
        resolved
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n == "test-cat" || n == "test-sleep")
    }));
    let sup = ServiceSupervisor::new(cfg);

    // 1. Stdin -> stdout roundtrip via explicit `/usr/libexec/svc0/plugins/` path.
    let payload = br#"{"op":"execute","plugin":"kv_put","args":{"key":"k"}}"#;
    let out = sup
        .run_plugin_binary(
            "kv_put",
            "/usr/libexec/svc0/plugins/test-cat",
            &[],
            Some(payload),
            Duration::from_secs(2),
        )
        .expect("run_plugin_binary stdin->stdout");
    assert_eq!(out.exit_code, 0);
    assert!(!out.timed_out);
    assert_eq!(out.stdout.as_bytes(), payload);

    // 2. Rejects stdin_payload > MAX_PLUGIN_STATE_BYTES (64 KiB).
    let oversized = vec![b'a'; abi_contract::MAX_PLUGIN_STATE_BYTES + 1];
    let size_err = sup
        .run_plugin_binary(
            "kv_put",
            "/usr/libexec/svc0/plugins/test-cat",
            &[],
            Some(&oversized),
            Duration::from_secs(2),
        )
        .expect_err("oversized stdin must be rejected");
    assert!(size_err.contains("exceeds limit"), "unexpected err: {size_err}");

    // 3. Enforces timeout (clamped >= 100ms).
    let started = Instant::now();
    let timed = sup
        .run_plugin_binary(
            "slow_plug",
            "/usr/libexec/svc0/plugins/test-sleep",
            &["10".to_string()],
            None,
            Duration::from_millis(50),
        )
        .expect("timed out plugin returns CommandExecOutput");
    assert!(timed.timed_out);
    assert!(started.elapsed() < Duration::from_secs(3));

    // 4. Rejects shells, non-ELF shebang scripts, disallowed prefixes, and unverified binaries.
    assert!(sup
        .run_plugin_binary(
            "sh_plug",
            concat!("/bin/", "sh"),
            &[],
            None,
            Duration::from_secs(1),
        )
        .is_err());
    assert!(sup
        .run_plugin_binary("sh_plug", "bash", &[], None, Duration::from_secs(1))
        .is_err());
    let elf_err = sup
        .run_plugin_binary(
            "bad_shebang",
            "/usr/libexec/svc0/plugins/bad-shebang",
            &[],
            None,
            Duration::from_secs(1),
        )
        .expect_err("shebang script must be rejected");
    assert!(elf_err.contains("ELF"), "unexpected err: {elf_err}");
    assert!(sup
        .run_plugin_binary(
            "bad_prefix",
            "/tmp/evil",
            &[],
            None,
            Duration::from_secs(1),
        )
        .is_err());

    fs::copy(cat_src, plugin_dir.join("unverified-cat")).unwrap();
    fs::set_permissions(
        plugin_dir.join("unverified-cat"),
        fs::Permissions::from_mode(0o755),
    )
    .unwrap();
    let ver_err = sup
        .run_plugin_binary(
            "unverified",
            "/usr/libexec/svc0/plugins/unverified-cat",
            &[],
            None,
            Duration::from_secs(1),
        )
        .expect_err("unverified plugin ELF must be rejected");
    assert!(ver_err.contains("unverified"), "unexpected err: {ver_err}");
}

