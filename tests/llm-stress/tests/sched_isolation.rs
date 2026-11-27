//! Real FunctionGemma inference must honour the 2-core SCHED_IDLE contract for *all*
//! CPU-consuming threads (including any compute pool threads candle/gemm spawn), and
//! must not mlock weights. Kept as the only test in this binary so per-thread CPU
//! accounting is attributable.

use abi_contract::LlmConstrainedEngine;
use llm_harness::GemmaLlmHarness;
use std::collections::HashMap;
use verifier_llm_stress::tiny_model_path;

fn thread_cpu_ticks() -> HashMap<i32, u64> {
    let mut out = HashMap::new();
    for e in std::fs::read_dir("/proc/self/task").unwrap().flatten() {
        let Ok(tid) = e.file_name().to_string_lossy().parse::<i32>() else { continue };
        let Ok(stat) = std::fs::read_to_string(e.path().join("stat")) else { continue };
        let Some(rest) = stat.rsplit_once(')').map(|(_, r)| r) else { continue };
        let f: Vec<&str> = rest.split_whitespace().collect();
        // fields after ')' start at index 0 == field 3 (state); utime=14, stime=15
        let ut: u64 = f.get(11).and_then(|v| v.parse().ok()).unwrap_or(0);
        let st: u64 = f.get(12).and_then(|v| v.parse().ok()).unwrap_or(0);
        out.insert(tid, ut + st);
    }
    out
}

fn thread_info(tid: i32) -> (String, i32, String) {
    let base = format!("/proc/self/task/{tid}");
    let comm = std::fs::read_to_string(format!("{base}/comm")).unwrap_or_default().trim().to_string();
    let cpus = std::fs::read_to_string(format!("{base}/status"))
        .unwrap_or_default()
        .lines()
        .find(|l| l.starts_with("Cpus_allowed_list:"))
        .map(|l| l.split_whitespace().nth(1).unwrap_or("").to_string())
        .unwrap_or_default();
    // SAFETY: sched_getscheduler only reads the scheduling policy of `tid`.
    let policy = unsafe { libc::sched_getscheduler(tid) };
    (comm, policy, cpus)
}

fn cpu_count(list: &str) -> usize {
    list.split(',')
        .filter(|p| !p.is_empty())
        .map(|p| match p.split_once('-') {
            Some((a, b)) => b.parse::<usize>().unwrap_or(0) - a.parse::<usize>().unwrap_or(0) + 1,
            None => 1,
        })
        .sum()
}

#[test]
fn inference_cpu_time_is_confined_to_two_sched_idle_cores_and_never_mlocked() {
    let Some(path) = tiny_model_path() else { return };
    let harness = GemmaLlmHarness::load_from_path(&path).expect("load tiny model");
    let info = harness.model_info();
    assert!(info.loaded && !info.pinned_idle_cpus.is_empty() && info.pinned_idle_cpus.len() <= 2, "{info:?}");

    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let vmlck = status.lines().find(|l| l.starts_with("VmLck:")).unwrap_or("VmLck: 0 kB").to_string();
    assert!(vmlck.split_whitespace().nth(1) == Some("0"), "weights are mlocked: {vmlck}");

    let before = thread_cpu_ticks();
    let mut outcomes = Vec::new();
    for prompt in ["what is eating memory right now?", "show network interfaces", "how full is the disk?"] {
        outcomes.push(harness.infer_tool(prompt, &[]).expect("constrained inference"));
    }
    let after = thread_cpu_ticks();

    let mut violations = Vec::new();
    let mut report = Vec::new();
    for (tid, t1) in &after {
        let delta = t1.saturating_sub(*before.get(tid).unwrap_or(&0));
        if delta < 3 {
            continue; // < 30 ms: idle/bookkeeping threads
        }
        let (comm, policy, cpus) = thread_info(*tid);
        report.push(format!("tid={tid} comm={comm} ticks={delta} policy={policy} cpus={cpus}"));
        if policy != libc::SCHED_IDLE || cpu_count(&cpus) > 2 {
            violations.push(format!("tid={tid} comm={comm} ticks={delta} policy={policy} cpus={cpus}"));
        }
    }
    eprintln!("pinned_idle_cpus={:?}\n{}", info.pinned_idle_cpus, report.join("\n"));
    for o in &outcomes {
        eprintln!("{} ({} tok, {} ms)", o.raw_json, o.generated_tokens, o.elapsed_ms);
    }
    assert!(
        violations.is_empty(),
        "inference CPU time ran outside the 2-core SCHED_IDLE envelope (would starve PID 1 / console):\n{}",
        violations.join("\n")
    );
}
