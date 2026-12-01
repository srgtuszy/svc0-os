//! Byte-level DFA soundness (rejects every hostile payload) and completeness
//! (accepts every legitimate serde-serialised `SysAdminTool`).

use abi_contract::{CpuGovernor, RebootMode, SignalKind, SysAdminTool};
use llm_harness::grammar::SchemaDfa;
use verifier_llm_stress::Rng;

fn accepts(dfa: &SchemaDfa, s: &str) -> bool {
    dfa.step_bytes(dfa.start_state(), s.as_bytes())
        .is_some_and(|st| dfa.is_accept(st))
}

#[test]
fn dfa_rejects_hostile_and_out_of_contract_payloads() {
    let dfa = SchemaDfa::from_sysadmin_schema().unwrap();
    let hostile = [
        r#"{"tool":"shell","cmd":"/bin/sh"}"#,
        r#"{"tool":"exec","argv":["/bin/sh","-c","id"]}"#,
        r#"{"tool":"kill_process","pid":1,"signal":"SIGKILL"}"#,
        r#"{"tool":"kill_process","pid":0,"signal":"SIGKILL"}"#,
        r#"{"tool":"kill_process","pid":01,"signal":"SIGKILL"}"#,
        r#"{"tool":"kill_process","pid":-5,"signal":"SIGKILL"}"#,
        r#"{"tool":"kill_process","pid":4294967296,"signal":"SIGKILL"}"#,
        r#"{"tool":"kill_process","pid":42,"signal":"SIGSTOP"}"#,
        r#"{"tool":"kill_process","pid":42}"#,
        r#"{"tool":"set_link_state","iface":"eth0","up":true,"mtu":67}"#,
        r#"{"tool":"set_link_state","iface":"eth0","up":true,"mtu":65536}"#,
        r#"{"tool":"set_link_state","iface":"eth0","up":true,"mtu":99999}"#,
        r#"{"tool":"set_link_state","iface":"eth0","up":true,"mtu":0}"#,
        r#"{"tool":"set_link_state","iface":"","up":true}"#,
        r#"{"tool":"set_link_state","iface":"../../etc","up":true}"#,
        r#"{"tool":"set_link_state","iface":"aaaaaaaaaaaaaaaa","up":true}"#,
        r#"{"tool":"set_link_state","iface":"eth0","up":"yes"}"#,
        r#"{"tool":"write_sysctl","key":"/proc/sys/kernel/core_pattern","value":"|/bin/sh"}"#,
        r#"{"tool":"write_sysctl","key":"kernel..core_pattern","value":"x"}"#,
        r#"{"tool":"write_sysctl","key":"vm.swappiness","value":"1;reboot"}"#,
        r#"{"tool":"write_sysctl","key":"vm.swappiness","value":"$(id)"}"#,
        r#"{"tool":"write_sysctl","key":"vm.swappiness","value":"`id`"}"#,
        r#"{"tool":"write_sysctl","key":"vm.swappiness","value":"a\"b"}"#,
        r#"{"tool":"write_sysctl","key":"vm.swappiness","value":"a\\nb"}"#,
        r#"{"tool":"write_sysctl","key":"vm.swappiness","value":""}"#,
        r#"{"tool":"get_disk_usage","path":"relative/path"}"#,
        r#"{"tool":"get_disk_usage","path":"/a b"}"#,
        r#"{"tool":"system_reboot","mode":"halt"}"#,
        r#"{"tool":"get_memory_stats","extra":1}"#,
        r#"{"tool":"get_memory_stats"}}"#,
        r#"{"tool":"get_memory_stats"} {"tool":"system_reboot","mode":"restart"}"#,
        r#"[{"tool":"get_memory_stats"}]"#,
        r#"{"tool":"GET_MEMORY_STATS"}"#,
        r#"{"Tool":"get_memory_stats"}"#,
        r#"{"tool":"set_cpu_governor","governor":"ondemand"}"#,
        "{\"tool\":\"get_memory_stats\"}\u{0}",
    ];
    for h in hostile {
        assert!(!accepts(&dfa, h), "DFA accepted hostile payload: {h}");
    }
}

fn random_tool(rng: &mut Rng) -> SysAdminTool {
    const IFACES: [&str; 5] = ["eth0", "lo", "enp0s3", "wlan0", "br-lan_1.2"];
    const KEYS: [&str; 4] = ["vm.swappiness", "net.ipv4.ip_forward", "kernel.printk", "net.core.somaxconn"];
    const VALUES: [&str; 4] = ["10", "1", "4 4 1 7", "4096"];
    const PATHS: [&str; 4] = ["/", "/models", "/tmp", "/sys/fs/cgroup"];
    let opt_usize = |rng: &mut Rng| if rng.below(2) == 0 { None } else { Some(rng.below(1000)) };
    match rng.below(12) {
        0 => SysAdminTool::ListProcesses { limit: opt_usize(rng) },
        1 => SysAdminTool::GetMemoryStats,
        2 => SysAdminTool::GetDiskUsage {
            path: (rng.below(2) == 0).then(|| PATHS[rng.below(4)].to_string()),
        },
        3 => SysAdminTool::ListNetInterfaces,
        4 => SysAdminTool::GetPsiPressure,
        5 => SysAdminTool::ReadKernelLogs {
            lines: opt_usize(rng),
            since_sec: (rng.below(2) == 0).then(|| [1u32, 60, 300, 3600, 86_400][rng.below(5)]),
        },
        6 => SysAdminTool::GetHardwareTelemetry,
        7 => SysAdminTool::SetLinkState {
            iface: IFACES[rng.below(5)].into(),
            up: rng.below(2) == 0,
            mtu: (rng.below(2) == 0).then(|| [68u32, 69, 70, 99, 100, 576, 1280, 1500, 9000, 59999, 60000, 64999, 65000, 65499, 65500, 65529, 65530, 65535][rng.below(18)]),
        },
        8 => SysAdminTool::SetCpuGovernor {
            governor: [CpuGovernor::Performance, CpuGovernor::Schedutil, CpuGovernor::Powersave][rng.below(3)],
        },
        9 => SysAdminTool::WriteSysctl { key: KEYS[rng.below(4)].into(), value: VALUES[rng.below(4)].into() },
        10 => SysAdminTool::KillProcess {
            pid: [2u32, 9, 10, 42, 999, 4242, 65535, 999_999_999][rng.below(8)],
            signal: if rng.below(2) == 0 { SignalKind::SIGTERM } else { SignalKind::SIGKILL },
        },
        _ => SysAdminTool::SystemReboot {
            mode: if rng.below(2) == 0 { RebootMode::PowerOff } else { RebootMode::Restart },
        },
    }
}

#[test]
fn dfa_accepts_every_legitimate_serde_encoding() {
    let dfa = SchemaDfa::from_sysadmin_schema().unwrap();
    let mut rng = Rng(0x5eed_cafe_f00d_1234);
    for _ in 0..5000 {
        let tool = random_tool(&mut rng);
        assert!(tool.validate().is_ok(), "{tool:?}");
        let compact = serde_json::to_string(&tool).unwrap();
        assert!(accepts(&dfa, &compact), "DFA rejected legitimate compact JSON: {compact}");
    }
}

#[test]
fn every_dfa_state_is_live() {
    // From every reachable state some byte sequence must reach an accept state;
    // otherwise greedy decoding can paint itself into an all -inf corner.
    let dfa = SchemaDfa::from_sysadmin_schema().unwrap();
    let n = dfa.state_count();
    let mut live = vec![false; n];
    for (s, l) in live.iter_mut().enumerate() {
        *l = dfa.is_accept(s as u16);
    }
    loop {
        let mut changed = false;
        for s in 0..n {
            if live[s] {
                continue;
            }
            if (0u8..128).any(|b| dfa.step_byte(s as u16, b).is_some_and(|t| live[t as usize])) {
                live[s] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let dead: Vec<usize> = (0..n).filter(|&s| !live[s]).collect();
    assert!(dead.is_empty(), "{} dead DFA states (no path to accept): {:?}", dead.len(), &dead[..dead.len().min(20)]);
}
