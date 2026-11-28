//! Pure-Rust Bluetooth Low Energy (BLE 5.0) kernel stack & rootless simulator.
//!
//! - [`adv_iot`]: Zero-unsafe AD LTV builder & multi-format IoT sensor decoder
//!   (`BTHome v2`, `ATC1441`, `PVVX`, `RuuviTag RAWv2`, `iBeacon`, `Eddystone-URL/TLM`)
//! - [`vault`]: Atomic `0600` JSON bond vault (`<root>/var/lib/svc0/ble/bonds.json`)
//! - [`mgmt`]: Kernel `AF_BLUETOOTH` / `BTPROTO_HCI` / `HCI_CHANNEL_CONTROL` MGMT client & SMP agent
//! - [`att`]: Kernel `AF_BLUETOOTH` / `BTPROTO_L2CAP` / `ATT_CID=4` GATT client & peripheral server
//! - [`sim`]: Rootless deterministic simulator (`<root>/run/svc0-ble-sim/`)
//! - [`vhci`]: Virtual HCI (`/dev/vhci`) test responder for live QEMU `CONFIG_BT_HCIVHCI=y` verification

pub mod adv_iot;
pub mod att;
pub mod mgmt;
pub mod sim;
pub mod vault;
pub mod vhci;

#[cfg(test)]
mod tests;

use std::path::Path;

use abi_contract::{BleAddrType, BleSecurityLevel, StateSnapshot, SysAdminTool, ToolOutput};

use crate::ble::att::GattServerConfigDoc;
use crate::ble::mgmt::AdvInstanceSpec;
use crate::ble::vault::{
    find_bond, load_bonds, normalize_bdaddr, read_raw_vault_bytes, restore_raw_vault_bytes,
};

fn is_sim_root(root: &Path) -> bool {
    root != Path::new("/")
}

/// Start the background kernel MGMT/SMP listener thread when running on `/`.
pub fn ensure_ble_background_agent() -> Result<(), String> {
    mgmt::ensure_ble_background_agent()
}

pub fn execute_ble_tool(root: &Path, tool: &SysAdminTool) -> Result<ToolOutput, String> {
    if is_sim_root(root) {
        return execute_ble_sim(root, tool);
    }

    match tool {
        SysAdminTool::BleStatus => Ok(ToolOutput::BleAdapter(mgmt::kernel_ble_status(root)?)),
        SysAdminTool::BleConfigureAdapter {
            powered,
            name,
            connectable,
            bondable,
            sc_mode,
            io_cap,
            privacy,
            passkey,
        } => Ok(ToolOutput::Mutated {
            summary: mgmt::kernel_configure_adapter(
                *powered,
                name.as_deref(),
                *connectable,
                *bondable,
                *sc_mode,
                *io_cap,
                *privacy,
                *passkey,
            )?,
        }),
        SysAdminTool::BleScan {
            duration_ms,
            filter,
            decode_iot,
        } => Ok(ToolOutput::BleDevices(mgmt::kernel_ble_scan(
            *duration_ms,
            filter.as_deref(),
            *decode_iot,
        )?)),
        SysAdminTool::BleConfigureAdvertising {
            enabled,
            instance,
            preset,
            raw_adv_hex,
            raw_scan_rsp_hex,
            beacon_target,
            interval_ms,
            tx_power_dbm,
            connectable,
            raw_unchecked,
        } => Ok(ToolOutput::Mutated {
            summary: mgmt::kernel_configure_advertising(
                *enabled,
                *instance,
                *preset,
                raw_adv_hex.as_deref(),
                raw_scan_rsp_hex.as_deref(),
                beacon_target.as_deref(),
                *interval_ms,
                *tx_power_dbm,
                *connectable,
                *raw_unchecked,
            )?,
        }),
        SysAdminTool::BlePairDevice {
            bdaddr,
            addr_type,
            security,
            passkey,
        } => Ok(ToolOutput::Mutated {
            summary: mgmt::kernel_pair_device(
                root,
                bdaddr,
                *addr_type,
                *security,
                *passkey,
            )?,
        }),
        SysAdminTool::BleUnpairDevice { bdaddr } => Ok(ToolOutput::Mutated {
            summary: mgmt::kernel_unpair_device(root, bdaddr, false)?,
        }),
        SysAdminTool::BleGattInspect {
            bdaddr,
            addr_type,
            security,
        } => Ok(ToolOutput::BleGattProfile(att::kernel_gatt_inspect(
            bdaddr,
            *addr_type,
            *security,
        )?)),
        SysAdminTool::BleGattRead {
            bdaddr,
            target,
            addr_type,
            security,
        } => Ok(ToolOutput::BleGattValue(att::kernel_gatt_read(
            bdaddr,
            target,
            *addr_type,
            *security,
        )?)),
        SysAdminTool::BleGattWrite {
            bdaddr,
            target,
            value_hex,
            with_response,
            addr_type,
            security,
        } => Ok(ToolOutput::Mutated {
            summary: att::kernel_gatt_write(
                bdaddr,
                target,
                value_hex,
                *with_response,
                *addr_type,
                *security,
            )?,
        }),
        SysAdminTool::BleConfigureGattServer {
            enabled,
            profile,
            service_uuid,
            char_uuid,
            value_hex,
            permissions,
            security,
        } => Ok(ToolOutput::Mutated {
            summary: att::kernel_configure_gatt_server(GattServerConfigDoc {
                enabled: *enabled,
                profile: profile.clone(),
                service_uuid: service_uuid.clone(),
                char_uuid: char_uuid.clone(),
                value_hex: value_hex.clone(),
                permissions: *permissions,
                security: *security,
            })?,
        }),
        _ => Err(format!("not a BLE tool: {}", tool.name())),
    }
}

fn execute_ble_sim(root: &Path, tool: &SysAdminTool) -> Result<ToolOutput, String> {
    match tool {
        SysAdminTool::BleStatus => Ok(ToolOutput::BleAdapter(sim::sim_ble_status(root)?)),
        SysAdminTool::BleConfigureAdapter {
            powered,
            name,
            connectable,
            bondable,
            sc_mode,
            io_cap,
            privacy,
            passkey,
        } => Ok(ToolOutput::Mutated {
            summary: sim::sim_configure_adapter(
                root,
                *powered,
                name.as_deref(),
                *connectable,
                *bondable,
                *sc_mode,
                *io_cap,
                *privacy,
                *passkey,
            )?,
        }),
        SysAdminTool::BleScan {
            duration_ms,
            filter,
            decode_iot,
        } => Ok(ToolOutput::BleDevices(sim::sim_ble_scan(
            root,
            *duration_ms,
            filter.as_deref(),
            *decode_iot,
        )?)),
        SysAdminTool::BleConfigureAdvertising {
            enabled,
            instance,
            preset,
            raw_adv_hex,
            raw_scan_rsp_hex,
            beacon_target,
            interval_ms,
            tx_power_dbm,
            connectable,
            raw_unchecked,
        } => Ok(ToolOutput::Mutated {
            summary: sim::sim_configure_advertising(
                root,
                *enabled,
                *instance,
                *preset,
                raw_adv_hex.as_deref(),
                raw_scan_rsp_hex.as_deref(),
                beacon_target.as_deref(),
                *interval_ms,
                *tx_power_dbm,
                *connectable,
                *raw_unchecked,
            )?,
        }),
        SysAdminTool::BlePairDevice {
            bdaddr,
            addr_type,
            security,
            passkey,
        } => Ok(ToolOutput::Mutated {
            summary: sim::sim_pair_device(root, bdaddr, *addr_type, *security, *passkey)?,
        }),
        SysAdminTool::BleUnpairDevice { bdaddr } => Ok(ToolOutput::Mutated {
            summary: sim::sim_unpair_device(root, bdaddr)?,
        }),
        SysAdminTool::BleGattInspect {
            bdaddr,
            addr_type,
            security,
        } => Ok(ToolOutput::BleGattProfile(sim::sim_gatt_inspect(
            root,
            bdaddr,
            *addr_type,
            *security,
        )?)),
        SysAdminTool::BleGattRead {
            bdaddr,
            target,
            addr_type,
            security,
        } => Ok(ToolOutput::BleGattValue(sim::sim_gatt_read(
            root,
            bdaddr,
            target,
            *addr_type,
            *security,
        )?)),
        SysAdminTool::BleGattWrite {
            bdaddr,
            target,
            value_hex,
            with_response,
            addr_type,
            security,
        } => Ok(ToolOutput::Mutated {
            summary: sim::sim_gatt_write(
                root,
                bdaddr,
                target,
                value_hex,
                *with_response,
                *addr_type,
                *security,
            )?,
        }),
        SysAdminTool::BleConfigureGattServer {
            enabled,
            profile,
            service_uuid,
            char_uuid,
            value_hex,
            permissions,
            security,
        } => Ok(ToolOutput::Mutated {
            summary: sim::sim_configure_gatt_server(
                root,
                GattServerConfigDoc {
                    enabled: *enabled,
                    profile: profile.clone(),
                    service_uuid: service_uuid.clone(),
                    char_uuid: char_uuid.clone(),
                    value_hex: value_hex.clone(),
                    permissions: *permissions,
                    security: *security,
                },
            )?,
        }),
        _ => Err(format!("not a BLE tool: {}", tool.name())),
    }
}

pub fn snapshot_ble_before(root: &Path, tool: &SysAdminTool) -> Result<Option<StateSnapshot>, String> {
    if is_sim_root(root) {
        return match tool {
            SysAdminTool::BleConfigureAdapter { .. } => Ok(Some(sim::sim_snapshot_adapter(root)?)),
            SysAdminTool::BleConfigureAdvertising { instance, .. } => {
                Ok(Some(sim::sim_snapshot_advertising(
                    root,
                    instance.unwrap_or(1),
                )?))
            }
            SysAdminTool::BlePairDevice { bdaddr, .. } => {
                Ok(Some(sim::sim_snapshot_bond(root, bdaddr)?))
            }
            SysAdminTool::BleGattWrite {
                bdaddr,
                target,
                addr_type,
                security,
                ..
            } => Ok(Some(sim::sim_snapshot_gatt_char(
                root,
                bdaddr,
                target,
                addr_type.unwrap_or(BleAddrType::Random),
                security.unwrap_or(BleSecurityLevel::Low),
            )?)),
            SysAdminTool::BleConfigureGattServer { .. } => {
                Ok(Some(sim::sim_snapshot_gatt_table(root)?))
            }
            _ => Ok(None),
        };
    }

    match tool {
        SysAdminTool::BleConfigureAdapter { .. } => {
            let doc = mgmt::kernel_snapshot_adapter(root)?;
            let previous_json = serde_json::to_string(&doc)
                .map_err(|e| format!("failed serializing BleAdapterConfig snapshot: {e}"))?;
            Ok(Some(StateSnapshot::BleAdapterConfig { previous_json }))
        }
        SysAdminTool::BleConfigureAdvertising { instance, .. } => {
            let inst = instance.unwrap_or(1);
            let previous_json = match mgmt::kernel_get_active_adv(inst) {
                Some(spec) => Some(
                    serde_json::to_string(&spec)
                        .map_err(|e| format!("failed serializing BleAdvertising snapshot: {e}"))?,
                ),
                None => None,
            };
            Ok(Some(StateSnapshot::BleAdvertising {
                instance: inst,
                previous_json,
            }))
        }
        SysAdminTool::BlePairDevice { bdaddr, .. } => {
            let norm = normalize_bdaddr(bdaddr);
            let previous_bonds_json = read_raw_vault_bytes(root)?;
            let had_bond = find_bond(root, &norm)?.is_some();
            Ok(Some(StateSnapshot::BleBond {
                bdaddr: norm,
                previous_bonds_json,
                had_bond,
            }))
        }
        SysAdminTool::BleGattWrite {
            bdaddr,
            target,
            addr_type,
            security,
            ..
        } => {
            let atype = addr_type.unwrap_or(BleAddrType::Random);
            let sec = security.unwrap_or(BleSecurityLevel::Low);
            let previous_value_hex = att::kernel_gatt_read(bdaddr, target, Some(atype), Some(sec))
                .ok()
                .map(|d| d.value_hex);
            Ok(Some(StateSnapshot::BleGattCharacteristic {
                bdaddr: normalize_bdaddr(bdaddr),
                addr_type: atype,
                security: sec,
                target: target.to_string(),
                previous_value_hex,
            }))
        }
        SysAdminTool::BleConfigureGattServer { .. } => {
            let previous_json = att::snapshot_kernel_gatt_server()?;
            Ok(Some(StateSnapshot::BleLocalGattTable { previous_json }))
        }
        _ => Ok(None),
    }
}

pub fn restore_ble_snapshot(root: &Path, snapshot: &StateSnapshot) -> Result<String, String> {
    if is_sim_root(root) {
        return sim::sim_restore_snapshot(root, snapshot);
    }

    match snapshot {
        StateSnapshot::BleAdapterConfig { previous_json } => {
            let doc: mgmt::AdapterSnapshotDoc = serde_json::from_str(previous_json)
                .map_err(|e| format!("invalid BleAdapterConfig snapshot: {e}"))?;
            mgmt::kernel_configure_adapter(
                Some(doc.powered),
                Some(&doc.name),
                Some(doc.connectable),
                Some(doc.bondable),
                Some(doc.sc_mode),
                Some(doc.io_cap),
                Some(doc.privacy),
                doc.passkey,
            )
        }
        StateSnapshot::BleAdvertising {
            instance,
            previous_json,
        } => {
            let prev: Option<AdvInstanceSpec> = match previous_json {
                Some(json) => Some(
                    serde_json::from_str(json)
                        .map_err(|e| format!("invalid BleAdvertising snapshot: {e}"))?,
                ),
                None => None,
            };
            mgmt::kernel_restore_adv(*instance, prev.as_ref())
        }
        StateSnapshot::BleBond {
            bdaddr,
            previous_bonds_json,
            had_bond,
        } => {
            if !*had_bond {
                let _ = mgmt::kernel_unpair_device(root, bdaddr, true);
            }
            restore_raw_vault_bytes(root, previous_bonds_json.as_deref())?;
            if let Ok(sock) = mgmt::MgmtSocket::open() {
                if let Ok(Some(idx)) = mgmt::resolve_primary_index(&sock) {
                    let _ = mgmt::load_bonds_to_kernel(&sock, idx, root);
                }
            }
            Ok(format!("restored BLE bond vault snapshot for {bdaddr}"))
        }
        StateSnapshot::BleGattCharacteristic {
            bdaddr,
            addr_type,
            security,
            target,
            previous_value_hex,
        } => {
            if let Some(hex) = previous_value_hex {
                att::kernel_gatt_write(
                    bdaddr,
                    target,
                    hex,
                    Some(true),
                    Some(*addr_type),
                    Some(*security),
                )
            } else {
                Ok(format!(
                    "no prior GATT value recorded for {target} on {bdaddr}"
                ))
            }
        }
        StateSnapshot::BleLocalGattTable { previous_json } => {
            let cfg: GattServerConfigDoc = serde_json::from_str(previous_json)
                .map_err(|e| format!("invalid BleLocalGattTable snapshot: {e}"))?;
            att::kernel_configure_gatt_server(cfg)
        }
        _ => Err("restore_ble_snapshot called with non-BLE snapshot".to_string()),
    }
}

pub fn probe_ble_snapshot(root: &Path, snapshot: &StateSnapshot) -> Result<(), String> {
    if is_sim_root(root) {
        return sim::sim_health_probe(root, snapshot);
    }

    match snapshot {
        StateSnapshot::BleAdapterConfig { .. } | StateSnapshot::BleAdvertising { .. } => {
            let st = mgmt::kernel_ble_status(root)?;
            if !st.present {
                return Err("BLE controller hci0 missing".to_string());
            }
            Ok(())
        }
        StateSnapshot::BleBond { bdaddr, .. } => {
            let bonds = load_bonds(root)?;
            if !bonds.iter().any(|b| b.bdaddr.eq_ignore_ascii_case(bdaddr)) {
                return Err(format!("BLE bond for {bdaddr} missing from vault"));
            }
            Ok(())
        }
        StateSnapshot::BleGattCharacteristic { .. } => {
            let st = mgmt::kernel_ble_status(root)?;
            if !st.present || !st.powered {
                return Err("BLE controller hci0 offline after GATT write".to_string());
            }
            Ok(())
        }
        StateSnapshot::BleLocalGattTable { .. } => {
            let cfg_json = att::snapshot_kernel_gatt_server()?;
            let cfg: GattServerConfigDoc = serde_json::from_str(&cfg_json)
                .map_err(|e| format!("corrupt GATT server config: {e}"))?;
            att::GattServerTable::from_config(&cfg).map(|_| ())
        }
        _ => Ok(()),
    }
}
