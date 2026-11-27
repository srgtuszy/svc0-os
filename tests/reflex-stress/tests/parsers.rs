//! Parser robustness: malformed kernel input must never panic PID 1.

use abi_contract::{KernelEvent, PsiResource};
use kernel_reflex::epoll_monitor::{
    parse_kmsg_line, parse_psi_metrics, parse_uevent_payload, PsiSample, PsiTracker,
    PSI_SOME_AVG10_THRESHOLD, PSI_SOME_TOTAL_DELTA_US,
};
use std::time::{Duration, Instant};

#[test]
fn kmsg_malformed_records_never_panic() {
    let long_msg = format!("4,1,2,-;{}", "A".repeat(16 * 1024));
    let inputs: Vec<String> = vec![
        String::new(),
        ";".into(),
        ",,;".into(),
        ";;;;".into(),
        "4;msg".into(),
        "4,;msg".into(),
        "-1,2,3,-;negative prio".into(),
        "7,abc,1,-;bad seq".into(),
        "99999999999999999999999,1,2,-;overflow prio".into(),
        "4,99999999999999999999999,2,-;overflow seq".into(),
        "4,1,2,-;".into(),
        "4,1,2,-;\n".into(),
        "4,1,2,-;\r\n".into(),
        "\u{0}\u{0}\u{0}".into(),
        "4,1,2,-;\u{FFFD}\u{FFFD}".into(),
        long_msg.clone(),
    ];
    for raw in &inputs {
        let _ = parse_kmsg_line(raw);
    }
    // Lossy-decoded non-UTF8 bytes (as produced by drain_kmsg) must also be safe.
    let bytes: Vec<u8> = (0u8..=255).collect();
    let _ = parse_kmsg_line(&String::from_utf8_lossy(&bytes));

    // Oversized message keeps its full payload (no silent truncation in the parser).
    match parse_kmsg_line(&long_msg) {
        Some(KernelEvent::KernelLogAlert { message, .. }) => assert_eq!(message.len(), 16 * 1024),
        other => panic!("expected alert for long level-4 record, got {other:?}"),
    }
}

#[test]
fn kmsg_severity_boundaries_and_continuation_lines() {
    // level 0 (emerg) .. 4 (warn) alert; 5 (notice), 6 (info), 7 (debug) do not.
    for level in 0u32..=7 {
        let raw = format!("{level},10,20,-;routine message");
        let ev = parse_kmsg_line(&raw);
        assert_eq!(ev.is_some(), level <= 4, "level {level}");
    }
    // Facility bits are masked off: prio 12 = facility 1 | level 4.
    match parse_kmsg_line("12,5,6,-;user warn") {
        Some(KernelEvent::KernelLogAlert { level, seq, .. }) => {
            assert_eq!(level, 4);
            assert_eq!(seq, 5);
        }
        other => panic!("expected alert, got {other:?}"),
    }
    // Dictionary continuation lines (" KEY=value") are not part of the message.
    match parse_kmsg_line("3,7,8,-;virtio_blk: I/O error\n SUBSYSTEM=block\n DEVICE=b254:0\n") {
        Some(KernelEvent::KernelLogAlert { message, .. }) => {
            assert_eq!(message, "virtio_blk: I/O error")
        }
        other => panic!("expected alert, got {other:?}"),
    }
    // Keyword match is case-insensitive for watchdog, exact for OOM strings.
    assert!(parse_kmsg_line("6,1,1,-;WATCHDOG: soft lockup").is_some());
    assert!(parse_kmsg_line("6,1,1,-;Out of memory: Killed process 77").is_some());
    assert!(parse_kmsg_line("6,1,1,-;eth0: link becomes ready").is_none());
}

#[test]
fn uevent_garbage_never_panics_and_defaults_subsystem() {
    let garbage: [&[u8]; 8] = [
        b"",
        b"\0\0\0\0",
        b"ACTION=",
        b"ACTION=add\0DEVPATH=",
        b"libudev\0\xfe\xed\xca\xfe\x00\x00\x00\x28",
        &[0xff; 64],
        b"ACTION=add\xff\xfe\0DEVPATH=/x\0",
        b"=\0=\0=\0",
    ];
    for g in garbage {
        let _ = parse_uevent_payload(g);
    }
    let big = vec![b'A'; 64 * 1024];
    let _ = parse_uevent_payload(&big);

    assert_eq!(
        parse_uevent_payload(b"ACTION=change\0DEVPATH=/devices/virtual/net/eth0\0"),
        Some(KernelEvent::Uevent {
            action: "change".into(),
            subsystem: "unknown".into(),
            devpath: "/devices/virtual/net/eth0".into(),
        })
    );
    assert!(parse_uevent_payload(b"SUBSYSTEM=net\0DEVPATH=/x\0").is_none());
}

#[test]
fn psi_parser_rejects_garbage_without_panic() {
    for txt in [
        "",
        "\n\n",
        "some",
        "some avg10=",
        "some avg10=NaNx total=1",
        "some avg10=0.10",
        "some total=100",
        "full avg10=1.00 total=5",
        "some avg10=1.00 total=-5",
        "some avg10=1.00 total=99999999999999999999999",
    ] {
        assert!(parse_psi_metrics(txt).is_none(), "should reject {txt:?}");
    }
    let ok = parse_psi_metrics("some avg10=1.50 avg60=0 avg300=0 total=42\n").unwrap();
    assert_eq!(ok.some_total_us, 42);
    assert_eq!(ok.full_avg10, 0.0);
}

fn sample(avg10: f32, total: u64) -> PsiSample {
    PsiSample {
        some_avg10: avg10,
        full_avg10: 0.0,
        some_total_us: total,
    }
}

#[test]
fn psi_tracker_threshold_boundaries_are_inclusive() {
    let t0 = Instant::now();
    let mut tr = PsiTracker::new(Duration::ZERO);
    // First sample with avg10 exactly at threshold fires immediately.
    assert!(tr
        .observe_sample(PsiResource::Memory, sample(PSI_SOME_AVG10_THRESHOLD, 0), t0)
        .is_some());

    let mut tr = PsiTracker::new(Duration::ZERO);
    assert!(tr.observe_sample(PsiResource::Io, sample(0.0, 1_000), t0).is_none());
    assert!(tr
        .observe_sample(
            PsiResource::Io,
            sample(0.0, 1_000 + PSI_SOME_TOTAL_DELTA_US - 1),
            t0
        )
        .is_none());
    let base = 1_000 + PSI_SOME_TOTAL_DELTA_US - 1;
    assert!(tr
        .observe_sample(PsiResource::Io, sample(0.0, base + PSI_SOME_TOTAL_DELTA_US), t0)
        .is_some());
}

#[test]
fn psi_tracker_counter_regression_and_clock_skew_are_safe() {
    let t0 = Instant::now() + Duration::from_secs(10);
    let mut tr = PsiTracker::new(Duration::from_secs(2));
    assert!(tr.observe_sample(PsiResource::Cpu, sample(0.0, u64::MAX), t0).is_none());
    // Counter wrap/regression must not underflow into a giant delta.
    assert!(tr.observe_sample(PsiResource::Cpu, sample(0.0, 0), t0).is_none());
    // A spike, then an observation with an *earlier* timestamp must not panic.
    assert!(tr.observe_sample(PsiResource::Cpu, sample(5.0, 0), t0).is_some());
    let _ = tr.observe_sample(PsiResource::Cpu, sample(5.0, 0), t0 - Duration::from_secs(5));
    // Non-finite avg10 values must not panic either.
    let _ = tr.observe_sample(PsiResource::Memory, sample(f32::NAN, 0), t0);
    let _ = tr.observe_sample(PsiResource::Memory, sample(f32::INFINITY, 0), t0);
}
