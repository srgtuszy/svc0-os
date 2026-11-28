//! Atomic `0600` JSON bond vault for BLE SMP LTK/IRK persistence.

use std::fs::{self, OpenOptions};
use std::io::ErrorKind;
use std::io::Write;
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use abi_contract::{BleAddrType, BleBondSummary, BleSecurityLevel};
use serde::{Deserialize, Serialize};

pub const BOND_VAULT_REL_PATH: &str = "var/lib/svc0/ble/bonds.json";
static VAULT_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Full persisted SMP bond record stored at `<root>/var/lib/svc0/ble/bonds.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BleBondRecord {
    pub bdaddr: String,
    pub addr_type: BleAddrType,
    pub security: BleSecurityLevel,
    pub authenticated: bool,
    pub ltk_hex: String,
    pub ediv: u16,
    pub rand: u64,
    pub enc_size: u8,
    #[serde(default)]
    pub irk_hex: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct BondVaultDoc {
    bonds: Vec<BleBondRecord>,
}

pub fn bond_vault_path(root: &Path) -> PathBuf {
    root.join(BOND_VAULT_REL_PATH)
}

pub fn normalize_bdaddr(bdaddr: &str) -> String {
    bdaddr.trim().to_ascii_uppercase()
}

/// Load all persisted SMP bonds from `<root>/var/lib/svc0/ble/bonds.json`.
pub fn load_bonds(root: &Path) -> Result<Vec<BleBondRecord>, String> {
    let path = bond_vault_path(root);
    let raw = match fs::read_to_string(&path) {
        Ok(s) => s,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(format!("failed reading BLE bond vault '{}': {e}", path.display())),
    };
    if raw.trim().is_empty() {
        return Ok(Vec::new());
    }
    let doc: BondVaultDoc = serde_json::from_str(&raw)
        .map_err(|e| format!("corrupt BLE bond vault '{}': {e}", path.display()))?;
    Ok(doc.bonds)
}

/// Atomically persist `bonds` to `<root>/var/lib/svc0/ble/bonds.json` with `0600` permissions.
pub fn save_bonds_atomic(root: &Path, bonds: &[BleBondRecord]) -> Result<(), String> {
    let doc = BondVaultDoc {
        bonds: bonds.to_vec(),
    };
    let json = serde_json::to_vec_pretty(&doc)
        .map_err(|e| format!("failed serializing BLE bond vault: {e}"))?;
    write_raw_vault_bytes(root, &json)
}

fn ensure_vault_dir(path: &Path) -> Result<&Path, String> {
    let parent = path
        .parent()
        .ok_or_else(|| format!("missing parent directory for '{}'", path.display()))?;
    fs::create_dir_all(parent)
        .map_err(|e| format!("failed creating BLE bond dir '{}': {e}", parent.display()))?;
    let _ = fs::set_permissions(parent, fs::Permissions::from_mode(0o700));
    Ok(parent)
}

fn write_raw_vault_bytes(root: &Path, data: &[u8]) -> Result<(), String> {
    let target = bond_vault_path(root);
    let parent = ensure_vault_dir(&target)?;
    let seq = VAULT_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = parent.join(format!(".bonds.json.tmp.{}.{seq}", std::process::id()));

    let res = (|| -> Result<(), String> {
        let mut f = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&tmp)
            .map_err(|e| format!("failed creating temp bond file '{}': {e}", tmp.display()))?;
        f.write_all(data)
            .map_err(|e| format!("failed writing temp bond file '{}': {e}", tmp.display()))?;
        f.sync_all()
            .map_err(|e| format!("failed syncing temp bond file '{}': {e}", tmp.display()))?;
        drop(f);
        fs::set_permissions(&tmp, fs::Permissions::from_mode(0o600))
            .map_err(|e| format!("failed setting 0600 on '{}': {e}", tmp.display()))?;
        fs::rename(&tmp, &target)
            .map_err(|e| format!("failed renaming '{}' -> '{}': {e}", tmp.display(), target.display()))?;
        Ok(())
    })();

    if res.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    res
}

/// Insert or update a bond record in the vault, preserving `irk_hex` / `ltk_hex` when only one arrives.
pub fn upsert_bond(root: &Path, mut record: BleBondRecord) -> Result<(), String> {
    record.bdaddr = normalize_bdaddr(&record.bdaddr);
    let mut bonds = load_bonds(root)?;
    if let Some(existing) = bonds.iter_mut().find(|b| b.bdaddr.eq_ignore_ascii_case(&record.bdaddr)) {
        if record.ltk_hex.is_empty() && !existing.ltk_hex.is_empty() {
            record.ltk_hex = existing.ltk_hex.clone();
            record.ediv = existing.ediv;
            record.rand = existing.rand;
            record.enc_size = existing.enc_size;
        }
        if record.irk_hex.is_none() {
            record.irk_hex = existing.irk_hex.clone();
        }
        *existing = record;
    } else {
        bonds.push(record);
    }
    save_bonds_atomic(root, &bonds)
}

/// Remove a bond record by BD_ADDR, returning `true` if one existed.
pub fn remove_bond(root: &Path, bdaddr: &str) -> Result<bool, String> {
    let norm = normalize_bdaddr(bdaddr);
    let mut bonds = load_bonds(root)?;
    let before = bonds.len();
    bonds.retain(|b| !b.bdaddr.eq_ignore_ascii_case(&norm));
    let removed = bonds.len() != before;
    if removed {
        save_bonds_atomic(root, &bonds)?;
    }
    Ok(removed)
}

pub fn find_bond(root: &Path, bdaddr: &str) -> Result<Option<BleBondRecord>, String> {
    let norm = normalize_bdaddr(bdaddr);
    Ok(load_bonds(root)?
        .into_iter()
        .find(|b| b.bdaddr.eq_ignore_ascii_case(&norm)))
}

pub fn project_bond_summaries(bonds: &[BleBondRecord]) -> Vec<BleBondSummary> {
    bonds
        .iter()
        .map(|b| BleBondSummary {
            bdaddr: b.bdaddr.clone(),
            addr_type: b.addr_type,
            security: b.security,
            authenticated: b.authenticated,
            has_irk: b.irk_hex.as_ref().is_some_and(|s| !s.is_empty()),
        })
        .collect()
}

pub fn read_raw_vault_bytes(root: &Path) -> Result<Option<Vec<u8>>, String> {
    let path = bond_vault_path(root);
    match fs::read(&path) {
        Ok(b) => Ok(Some(b)),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("failed reading raw BLE bond vault '{}': {e}", path.display())),
    }
}

pub fn restore_raw_vault_bytes(root: &Path, previous: Option<&[u8]>) -> Result<(), String> {
    let path = bond_vault_path(root);
    match previous {
        Some(bytes) => write_raw_vault_bytes(root, bytes),
        None => match fs::remove_file(&path) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == ErrorKind::NotFound => Ok(()),
            Err(e) => Err(format!("failed removing BLE bond vault '{}': {e}", path.display())),
        },
    }
}
