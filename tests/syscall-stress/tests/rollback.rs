//! Rollback correctness: a snapshot captured from live kernel state must be restorable.

use abi_contract::{StateSnapshot, SysAdminTool, SyscallExecutor, ToolOutput};
use syscall_tools::KernelSyscallExecutor;

/// Loopback reports MTU 65536 on every modern kernel, which is outside the ABI's
/// `68..=65535` *request* bound. Restoring a kernel-captured snapshot must never be
/// rejected by that request-side bound, otherwise `SetLinkState{lo, up:false}` can
/// never be auto-rolled back by the dead-man's switch.
#[test]
fn snapshot_of_loopback_is_restorable_despite_65536_mtu() {
    let exec = KernelSyscallExecutor::new();
    let snap = exec
        .snapshot_before(&SysAdminTool::SetLinkState {
            iface: "lo".into(),
            up: false,
            mtu: None,
        })
        .expect("snapshot lo")
        .expect("Some(snapshot)");
    let StateSnapshot::NetInterface { mtu, .. } = &snap else {
        panic!("unexpected snapshot {snap:?}");
    };
    eprintln!("captured lo snapshot: {snap:?}");
    // Restoring may legitimately fail with EPERM in an unprivileged container, but it
    // must not be refused by the request-side MTU validator.
    if let Err(e) = exec.restore_snapshot(&snap) {
        assert!(
            !e.contains("out of valid bounds"),
            "restore of kernel-captured lo snapshot (mtu={mtu}) rejected by MTU validator: {e}"
        );
    }
}

#[test]
fn every_live_interface_snapshot_round_trips_through_restore_validation() {
    let exec = KernelSyscallExecutor::new();
    let res = exec.execute(&SysAdminTool::ListNetInterfaces);
    let Some(ToolOutput::Network(links)) = res.output else {
        panic!("ListNetInterfaces failed: {:?}", res.error);
    };
    for l in links {
        let snap = StateSnapshot::NetInterface {
            iface: l.name.clone(),
            was_up: l.is_up,
            mtu: l.mtu,
            ipv4_addrs: vec![],
        };
        if let Err(e) = exec.restore_snapshot(&snap) {
            assert!(!e.contains("out of valid bounds"), "{}: mtu={} -> {e}", l.name, l.mtu);
        }
    }
}

#[test]
fn sysctl_snapshot_restore_is_symmetric_for_multi_field_values() {
    let exec = KernelSyscallExecutor::new();
    let snap = exec
        .snapshot_before(&SysAdminTool::WriteSysctl {
            key: "kernel.printk".into(),
            value: "7 4 1 7".into(),
        })
        .expect("snapshot")
        .expect("Some");
    match &snap {
        StateSnapshot::Sysctl { previous_value, .. } => {
            assert_eq!(previous_value.split_whitespace().count(), 4, "{previous_value:?}")
        }
        other => panic!("{other:?}"),
    }
    assert!(exec.health_probe(&snap).is_ok());
}
