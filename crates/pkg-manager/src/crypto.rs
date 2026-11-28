//! Multi-stream gzip splitter and RSA PKCS#1 v1.5 signature/checksum verifier for Alpine APK v2.

use crate::ApkConfig;
use base64::engine::general_purpose::STANDARD as BASE64_STD;
use base64::Engine as _;
use flate2::bufread::GzDecoder;
use rsa::pkcs1::DecodeRsaPublicKey as _;
use rsa::pkcs8::DecodePublicKey as _;
use rsa::{Pkcs1v15Sign, RsaPublicKey};
use sha1::{Digest as _, Sha1};
use sha2::Sha256;
use std::collections::BTreeMap;
use std::fs;
use std::io::{Cursor, Read as _};
use std::path::Path;

const EMBEDDED_ALPINE_KEYS: &[(&str, &str)] = &[
    (
        "alpine-devel@lists.alpinelinux.org-4a6a0840.rsa.pub",
        include_str!("../keys/alpine-devel@lists.alpinelinux.org-4a6a0840.rsa.pub"),
    ),
    (
        "alpine-devel@lists.alpinelinux.org-5243ef4b.rsa.pub",
        include_str!("../keys/alpine-devel@lists.alpinelinux.org-5243ef4b.rsa.pub"),
    ),
    (
        "alpine-devel@lists.alpinelinux.org-524d27bb.rsa.pub",
        include_str!("../keys/alpine-devel@lists.alpinelinux.org-524d27bb.rsa.pub"),
    ),
    (
        "alpine-devel@lists.alpinelinux.org-5261cecb.rsa.pub",
        include_str!("../keys/alpine-devel@lists.alpinelinux.org-5261cecb.rsa.pub"),
    ),
    (
        "alpine-devel@lists.alpinelinux.org-58199dcc.rsa.pub",
        include_str!("../keys/alpine-devel@lists.alpinelinux.org-58199dcc.rsa.pub"),
    ),
    (
        "alpine-devel@lists.alpinelinux.org-58cbb476.rsa.pub",
        include_str!("../keys/alpine-devel@lists.alpinelinux.org-58cbb476.rsa.pub"),
    ),
    (
        "alpine-devel@lists.alpinelinux.org-58e4f17d.rsa.pub",
        include_str!("../keys/alpine-devel@lists.alpinelinux.org-58e4f17d.rsa.pub"),
    ),
    (
        "alpine-devel@lists.alpinelinux.org-5e69ca50.rsa.pub",
        include_str!("../keys/alpine-devel@lists.alpinelinux.org-5e69ca50.rsa.pub"),
    ),
    (
        "alpine-devel@lists.alpinelinux.org-60ac2099.rsa.pub",
        include_str!("../keys/alpine-devel@lists.alpinelinux.org-60ac2099.rsa.pub"),
    ),
    (
        "alpine-devel@lists.alpinelinux.org-6165ee59.rsa.pub",
        include_str!("../keys/alpine-devel@lists.alpinelinux.org-6165ee59.rsa.pub"),
    ),
    (
        "alpine-devel@lists.alpinelinux.org-61666e3f.rsa.pub",
        include_str!("../keys/alpine-devel@lists.alpinelinux.org-61666e3f.rsa.pub"),
    ),
    (
        "alpine-devel@lists.alpinelinux.org-616a9724.rsa.pub",
        include_str!("../keys/alpine-devel@lists.alpinelinux.org-616a9724.rsa.pub"),
    ),
    (
        "alpine-devel@lists.alpinelinux.org-616abc23.rsa.pub",
        include_str!("../keys/alpine-devel@lists.alpinelinux.org-616abc23.rsa.pub"),
    ),
    (
        "alpine-devel@lists.alpinelinux.org-616ac3bc.rsa.pub",
        include_str!("../keys/alpine-devel@lists.alpinelinux.org-616ac3bc.rsa.pub"),
    ),
    (
        "alpine-devel@lists.alpinelinux.org-616adfeb.rsa.pub",
        include_str!("../keys/alpine-devel@lists.alpinelinux.org-616adfeb.rsa.pub"),
    ),
    (
        "alpine-devel@lists.alpinelinux.org-616ae350.rsa.pub",
        include_str!("../keys/alpine-devel@lists.alpinelinux.org-616ae350.rsa.pub"),
    ),
    (
        "alpine-devel@lists.alpinelinux.org-616db30d.rsa.pub",
        include_str!("../keys/alpine-devel@lists.alpinelinux.org-616db30d.rsa.pub"),
    ),
    (
        "alpine-devel@lists.alpinelinux.org-66ba20fe.rsa.pub",
        include_str!("../keys/alpine-devel@lists.alpinelinux.org-66ba20fe.rsa.pub"),
    ),
];

/// Lowercase hex encoder avoiding external hex crate dependencies.
pub(crate) fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Compute Alpine `C:` control-stream checksum (`"Q1" + base64(sha1(raw_control_gz))`).
pub fn compute_apk_control_checksum(control_gz_bytes: &[u8]) -> String {
    let digest = Sha1::digest(control_gz_bytes);
    format!("Q1{}", BASE64_STD.encode(digest))
}

/// Compute lowercase hex SHA-256 digest of a byte slice.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    hex_encode(&digest)
}

/// Split concatenated gzip members (`0x1f 0x8b`) into `(raw_compressed_stream, decompressed_bytes)`.
pub fn split_gzip_streams(data: &[u8]) -> Result<Vec<(Vec<u8>, Vec<u8>)>, String> {
    if data.is_empty() {
        return Err("empty gzip archive".to_string());
    }
    let mut streams = Vec::new();
    let mut offset = 0usize;

    while offset < data.len() {
        let remaining = &data[offset..];
        if remaining.len() < 10 || remaining[0] != 0x1f || remaining[1] != 0x8b {
            return Err(format!(
                "invalid gzip member header at byte offset {offset} (remaining={} bytes)",
                remaining.len()
            ));
        }

        let mut cursor = Cursor::new(remaining);
        let mut decoder = GzDecoder::new(&mut cursor);
        let mut decompressed = Vec::new();
        decoder
            .read_to_end(&mut decompressed)
            .map_err(|e| format!("gzip decompression failed at byte offset {offset}: {e}"))?;

        let consumed = cursor.position() as usize;
        if consumed == 0 {
            return Err(format!(
                "gzip decoder made zero forward progress at byte offset {offset}"
            ));
        }

        let raw_member = remaining[..consumed].to_vec();
        streams.push((raw_member, decompressed));
        offset += consumed;
    }

    Ok(streams)
}

/// Trusted RSA public key store for verifying `.SIGN.RSA.*` and `.SIGN.RSA256.*` signatures.
#[derive(Debug, Clone, Default)]
pub struct KeyRing {
    keys: BTreeMap<String, RsaPublicKey>,
}

impl KeyRing {
    pub fn from_config(config: &ApkConfig) -> Result<Self, String> {
        let mut ring = Self::default();
        for (name, pem) in EMBEDDED_ALPINE_KEYS {
            let key = parse_public_key_pem(pem)
                .map_err(|e| format!("failed to parse embedded Alpine key '{name}': {e}"))?;
            ring.keys.insert((*name).to_string(), key);
        }

        let root_keys_dir = config.root_dir.join("etc/apk/keys");
        if root_keys_dir.is_dir() {
            ring.load_dir(&root_keys_dir)?;
        }

        if let Some(extra_dir) = &config.extra_keys_dir {
            if extra_dir.is_dir() {
                ring.load_dir(extra_dir)?;
            }
        }

        Ok(ring)
    }

    pub fn load_dir(&mut self, dir: &Path) -> Result<(), String> {
        let entries = fs::read_dir(dir)
            .map_err(|e| format!("failed to read keys directory '{}': {e}", dir.display()))?;
        let mut paths = Vec::new();
        for entry in entries {
            let entry = entry
                .map_err(|e| format!("failed reading entry in '{}': {e}", dir.display()))?;
            paths.push(entry.path());
        }
        paths.sort();

        for path in paths {
            let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if !fname.ends_with(".rsa.pub") || !path.is_file() {
                continue;
            }
            let pem = fs::read_to_string(&path)
                .map_err(|e| format!("failed reading key file '{}': {e}", path.display()))?;
            let key = parse_public_key_pem(&pem)
                .map_err(|e| format!("invalid RSA public key PEM in '{}': {e}", path.display()))?;
            self.keys.insert(fname.to_string(), key);
        }
        Ok(())
    }

    pub fn get(&self, key_name: &str) -> Option<&RsaPublicKey> {
        self.keys.get(key_name)
    }
}

pub(crate) fn parse_public_key_pem(pem: &str) -> Result<RsaPublicKey, String> {
    RsaPublicKey::from_public_key_pem(pem.trim())
        .or_else(|_| RsaPublicKey::from_pkcs1_pem(pem.trim()))
        .map_err(|e| e.to_string())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SignatureDigestKind {
    Sha1,
    Sha256,
}

#[derive(Debug, Clone)]
struct ExtractedSignature {
    key_name: String,
    digest_kind: SignatureDigestKind,
    signature_bytes: Vec<u8>,
}

fn extract_signature_entry(tar_bytes: &[u8]) -> Result<Option<ExtractedSignature>, String> {
    let mut archive = tar::Archive::new(Cursor::new(tar_bytes));
    let entries = archive
        .entries()
        .map_err(|e| format!("invalid tar header in stream 0: {e}"))?;

    for entry_res in entries {
        let mut entry = entry_res.map_err(|e| format!("corrupt tar entry in stream 0: {e}"))?;
        let raw_path = entry
            .path()
            .map_err(|e| format!("invalid entry path in stream 0: {e}"))?
            .into_owned();
        let path_str = raw_path.to_string_lossy();
        let trimmed = path_str.trim_start_matches("./").trim_start_matches('/');

        let parsed = if let Some(key_name) = trimmed.strip_prefix(".SIGN.RSA256.") {
            Some((key_name.to_string(), SignatureDigestKind::Sha256))
        } else {
            trimmed
                .strip_prefix(".SIGN.RSA.")
                .map(|key_name| (key_name.to_string(), SignatureDigestKind::Sha1))
        };

        if let Some((key_name, digest_kind)) = parsed {
            if key_name.is_empty() || key_name.contains('/') || key_name.contains("..") {
                return Err(format!("invalid signature key name '{key_name}'"));
            }
            let mut sig_bytes = Vec::new();
            entry
                .read_to_end(&mut sig_bytes)
                .map_err(|e| format!("failed reading signature entry '{trimmed}': {e}"))?;
            return Ok(Some(ExtractedSignature {
                key_name,
                digest_kind,
                signature_bytes: sig_bytes,
            }));
        }
    }

    Ok(None)
}

fn verify_stream_signature(
    sig: &ExtractedSignature,
    signed_raw_gz_stream: &[u8],
    keyring: &KeyRing,
    allow_untrusted: bool,
) -> Result<(), String> {
    let Some(pub_key) = keyring.get(&sig.key_name) else {
        if allow_untrusted {
            return Ok(());
        }
        return Err(format!(
            "untrusted APK signature key '{}' (not present in keyring)",
            sig.key_name
        ));
    };

    match sig.digest_kind {
        SignatureDigestKind::Sha1 => {
            let digest = Sha1::digest(signed_raw_gz_stream);
            pub_key
                .verify(
                    Pkcs1v15Sign::new::<Sha1>(),
                    &digest,
                    &sig.signature_bytes,
                )
                .map_err(|e| {
                    format!(
                        "RSA-SHA1 signature verification failed for key '{}': {e}",
                        sig.key_name
                    )
                })
        }
        SignatureDigestKind::Sha256 => {
            let digest = Sha256::digest(signed_raw_gz_stream);
            pub_key
                .verify(
                    Pkcs1v15Sign::new::<Sha256>(),
                    &digest,
                    &sig.signature_bytes,
                )
                .map_err(|e| {
                    format!(
                        "RSA-SHA256 signature verification failed for key '{}': {e}",
                        sig.key_name
                    )
                })
        }
    }
}

/// Parsed `.PKGINFO` metadata from Stream 1 (`control.tar.gz`) of an `.apk` archive.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ParsedPkgInfo {
    pub pkgname: String,
    pub pkgver: String,
    pub pkgdesc: String,
    pub arch: String,
    pub installed_bytes: u64,
    pub datahash: Option<String>,
    pub dependencies: Vec<String>,
    pub provides: Vec<String>,
}

/// Verified `.apk` archive payload ready for safe extraction.
#[derive(Debug, Clone)]
pub struct VerifiedApkPayload {
    pub control_checksum: String,
    pub pkginfo: ParsedPkgInfo,
    pub data_tar_bytes: Vec<u8>,
}

/// Verify a signed (2-stream) or explicitly untrusted (1-stream) `APKINDEX.tar.gz` and return
/// the UTF-8 contents of `APKINDEX`.
pub fn verify_and_extract_apkindex(
    raw_bytes: &[u8],
    keyring: &KeyRing,
    allow_untrusted: bool,
) -> Result<String, String> {
    let streams = split_gzip_streams(raw_bytes)?;
    let maybe_sig = extract_signature_entry(&streams[0].1)?;

    let index_tar_bytes = if let Some(sig) = maybe_sig {
        if streams.len() != 2 {
            return Err(format!(
                "signed APKINDEX.tar.gz must have 2 gzip streams, found {}",
                streams.len()
            ));
        }
        verify_stream_signature(&sig, &streams[1].0, keyring, allow_untrusted)?;
        &streams[1].1
    } else {
        if !allow_untrusted {
            return Err(
                "APKINDEX.tar.gz is missing a .SIGN.RSA signature stream and allow_untrusted=false"
                    .to_string(),
            );
        }
        if streams.len() != 1 {
            return Err(format!(
                "unsigned APKINDEX.tar.gz must have 1 gzip stream, found {}",
                streams.len()
            ));
        }
        &streams[0].1
    };

    let mut archive = tar::Archive::new(Cursor::new(index_tar_bytes));
    let entries = archive
        .entries()
        .map_err(|e| format!("invalid APKINDEX payload tar: {e}"))?;
    for entry_res in entries {
        let mut entry = entry_res.map_err(|e| format!("corrupt APKINDEX tar entry: {e}"))?;
        let path = entry
            .path()
            .map_err(|e| format!("invalid path in APKINDEX tar: {e}"))?
            .into_owned();
        let trimmed = path
            .to_string_lossy()
            .trim_start_matches("./")
            .trim_start_matches('/')
            .to_string();
        if trimmed == "APKINDEX" {
            let mut text = String::new();
            entry
                .read_to_string(&mut text)
                .map_err(|e| format!("APKINDEX is not valid UTF-8: {e}"))?;
            return Ok(text);
        }
    }

    Err("APKINDEX.tar.gz payload tar did not contain an 'APKINDEX' entry".to_string())
}

/// Verify an `.apk` v2 archive against `KeyRing`, optional `APKINDEX` `C:` checksum, and `.PKGINFO` `datahash`.
pub fn verify_apk_archive(
    raw_bytes: &[u8],
    expected_c_checksum: Option<&str>,
    keyring: &KeyRing,
    allow_untrusted: bool,
) -> Result<VerifiedApkPayload, String> {
    let streams = split_gzip_streams(raw_bytes)?;
    let maybe_sig = extract_signature_entry(&streams[0].1)?;

    let (control_gz, control_tar, data_gz, data_tar) = if let Some(sig) = maybe_sig {
        if streams.len() != 3 {
            return Err(format!(
                "signed .apk archive must contain 3 gzip streams (sig, control, data), found {}",
                streams.len()
            ));
        }
        verify_stream_signature(&sig, &streams[1].0, keyring, allow_untrusted)?;
        (
            &streams[1].0,
            &streams[1].1,
            &streams[2].0,
            &streams[2].1,
        )
    } else {
        if !allow_untrusted {
            return Err(
                "unsigned .apk archive rejected (.SIGN.RSA stream missing and allow_untrusted=false)"
                    .to_string(),
            );
        }
        if streams.len() != 2 {
            return Err(format!(
                "unsigned .apk archive must contain 2 gzip streams (control, data), found {}",
                streams.len()
            ));
        }
        (
            &streams[0].0,
            &streams[0].1,
            &streams[1].0,
            &streams[1].1,
        )
    };

    let computed_c = compute_apk_control_checksum(control_gz);
    if let Some(expected_c) = expected_c_checksum {
        if !expected_c.is_empty() && expected_c != computed_c {
            return Err(format!(
                "APK control stream checksum mismatch: expected C:{expected_c}, computed {computed_c}"
            ));
        }
    }

    let pkginfo = parse_pkginfo_from_control_tar(control_tar)?;
    if let Some(expected_datahash) = &pkginfo.datahash {
        let actual_datahash = sha256_hex(data_gz);
        if !actual_datahash.eq_ignore_ascii_case(expected_datahash) {
            return Err(format!(
                "APK data stream SHA-256 mismatch for '{}': .PKGINFO datahash={expected_datahash}, actual={actual_datahash}",
                pkginfo.pkgname
            ));
        }
    } else if !allow_untrusted {
        return Err(format!(
            "APK control .PKGINFO for '{}' is missing mandatory datahash",
            pkginfo.pkgname
        ));
    }

    Ok(VerifiedApkPayload {
        control_checksum: computed_c,
        pkginfo,
        data_tar_bytes: data_tar.clone(),
    })
}

fn parse_pkginfo_from_control_tar(control_tar: &[u8]) -> Result<ParsedPkgInfo, String> {
    let mut archive = tar::Archive::new(Cursor::new(control_tar));
    let entries = archive
        .entries()
        .map_err(|e| format!("invalid control tar archive: {e}"))?;

    for entry_res in entries {
        let mut entry = entry_res.map_err(|e| format!("corrupt control tar entry: {e}"))?;
        let path = entry
            .path()
            .map_err(|e| format!("invalid path in control tar: {e}"))?
            .into_owned();
        let trimmed = path
            .to_string_lossy()
            .trim_start_matches("./")
            .trim_start_matches('/')
            .to_string();
        if trimmed == ".PKGINFO" {
            let mut text = String::new();
            entry
                .read_to_string(&mut text)
                .map_err(|e| format!(".PKGINFO is not valid UTF-8: {e}"))?;
            return parse_pkginfo_text(&text);
        }
    }

    Err("APK control stream tar is missing '.PKGINFO'".to_string())
}

fn parse_pkginfo_text(text: &str) -> Result<ParsedPkgInfo, String> {
    let mut info = ParsedPkgInfo::default();
    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let key = k.trim();
        let val = v.trim();
        match key {
            "pkgname" => info.pkgname = val.to_string(),
            "pkgver" => info.pkgver = val.to_string(),
            "pkgdesc" => info.pkgdesc = val.to_string(),
            "arch" => info.arch = val.to_string(),
            "size" => {
                if let Ok(sz) = val.parse::<u64>() {
                    info.installed_bytes = sz;
                }
            }
            "datahash" => {
                if !val.is_empty() {
                    info.datahash = Some(val.to_string());
                }
            }
            "depend" => {
                for tok in val.split_whitespace() {
                    info.dependencies.push(tok.to_string());
                }
            }
            "provides" => {
                for tok in val.split_whitespace() {
                    info.provides.push(tok.to_string());
                }
            }
            _ => {}
        }
    }

    if info.pkgname.is_empty() || info.pkgver.is_empty() {
        return Err(".PKGINFO missing mandatory pkgname or pkgver".to_string());
    }
    Ok(info)
}
