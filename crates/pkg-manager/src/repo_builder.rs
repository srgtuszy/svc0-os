//! Public test and smoke-fixture builder (`repo_builder`) generating authentic RSA-signed
//! 3-stream `.apk` packages and 2-stream `APKINDEX.tar.gz` catalogs.

use crate::crypto::{compute_apk_control_checksum, sha256_hex};
use flate2::write::GzEncoder;
use flate2::Compression;
use rsa::pkcs8::{EncodePublicKey as _, LineEnding};
use rsa::rand_core::{CryptoRng, Error as RngError, RngCore};
use rsa::{Pkcs1v15Sign, RsaPrivateKey, RsaPublicKey};
use sha1::{Digest as _, Sha1};
use sha2::Sha256;
use std::fs::{self, File};
use std::io::{self, Read as _, Write as _};
use std::os::unix::fs::PermissionsExt as _;
use std::path::{Path, PathBuf};

const DETERMINISTIC_MTIME: u64 = 1_700_000_000;
const DEFAULT_TEST_KEY_NAME: &str = "svc0-test@local.rsa.pub";

/// Pure-Rust Linux `/dev/urandom` CSPRNG implementing `rsa::rand_core::CryptoRngCore`
/// without `unsafe` or C FFI.
struct UrandomRng {
    file: File,
}

impl UrandomRng {
    fn open() -> Result<Self, String> {
        let file = File::open("/dev/urandom")
            .map_err(|e| format!("failed opening /dev/urandom for RSA key generation: {e}"))?;
        Ok(Self { file })
    }
}

impl RngCore for UrandomRng {
    fn next_u32(&mut self) -> u32 {
        let mut buf = [0u8; 4];
        self.fill_bytes(&mut buf);
        u32::from_le_bytes(buf)
    }

    fn next_u64(&mut self) -> u64 {
        let mut buf = [0u8; 8];
        self.fill_bytes(&mut buf);
        u64::from_le_bytes(buf)
    }

    fn fill_bytes(&mut self, dest: &mut [u8]) {
        self.file
            .read_exact(dest)
            .expect("/dev/urandom read_exact must succeed on Linux");
    }

    fn try_fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), RngError> {
        self.file
            .read_exact(dest)
            .map_err(|_| RngError::from(core::num::NonZeroU32::new(1).unwrap()))
    }
}

impl CryptoRng for UrandomRng {}

/// Filesystem entry type inside a synthetic `.apk` data stream (`data.tar.gz`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SyntheticEntryKind {
    Regular { contents: Vec<u8>, mode: u32 },
    Symlink { target: String },
    Directory { mode: u32 },
    Hardlink { target: String },
}

/// Single tar entry specification for [`SyntheticApkSpec`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SyntheticFileEntry {
    pub path: String,
    pub kind: SyntheticEntryKind,
}

impl SyntheticFileEntry {
    pub fn file(path: impl Into<String>, contents: impl Into<Vec<u8>>, mode: u32) -> Self {
        Self {
            path: path.into(),
            kind: SyntheticEntryKind::Regular {
                contents: contents.into(),
                mode,
            },
        }
    }

    pub fn symlink(path: impl Into<String>, target: impl Into<String>) -> Self {
        Self {
            path: path.into(),
            kind: SyntheticEntryKind::Symlink {
                target: target.into(),
            },
        }
    }

    pub fn dir(path: impl Into<String>, mode: u32) -> Self {
        Self {
            path: path.into(),
            kind: SyntheticEntryKind::Directory { mode },
        }
    }

    pub fn hardlink(path: impl Into<String>, target: impl Into<String>) -> Self {
        Self {
            path: path.into(),
            kind: SyntheticEntryKind::Hardlink {
                target: target.into(),
            },
        }
    }
}

/// Specification for building a synthetic signed Alpine `.apk` package.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SyntheticApkSpec {
    pub name: String,
    pub version: String,
    pub description: String,
    pub dependencies: Vec<String>,
    pub provides: Vec<String>,
    pub entries: Vec<SyntheticFileEntry>,
}

impl SyntheticApkSpec {
    pub fn new(name: impl Into<String>, version: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            version: version.into(),
            description: "Synthetic Alpine package".to_string(),
            dependencies: Vec::new(),
            provides: Vec::new(),
            entries: Vec::new(),
        }
    }

    pub fn with_description(mut self, desc: impl Into<String>) -> Self {
        self.description = desc.into();
        self
    }

    pub fn with_dependencies<I, S>(mut self, deps: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.dependencies = deps.into_iter().map(Into::into).collect();
        self
    }

    pub fn with_provides<I, S>(mut self, provides: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.provides = provides.into_iter().map(Into::into).collect();
        self
    }

    pub fn with_file(
        mut self,
        path: impl Into<String>,
        contents: impl Into<Vec<u8>>,
        mode: u32,
    ) -> Self {
        self.entries
            .push(SyntheticFileEntry::file(path, contents, mode));
        self
    }

    pub fn with_symlink(mut self, path: impl Into<String>, target: impl Into<String>) -> Self {
        self.entries.push(SyntheticFileEntry::symlink(path, target));
        self
    }

    pub fn with_dir(mut self, path: impl Into<String>, mode: u32) -> Self {
        self.entries.push(SyntheticFileEntry::dir(path, mode));
        self
    }

    pub fn with_hardlink(mut self, path: impl Into<String>, target: impl Into<String>) -> Self {
        self.entries
            .push(SyntheticFileEntry::hardlink(path, target));
        self
    }
}

/// Package an on-disk plugin staging directory (`usr/lib/svc0/plugins/*.plugin`, binaries, scripts)
/// into a [`SyntheticApkSpec`] ready for RSA signing via [`build_signed_repo`].
pub fn package_plugin_directory(
    staging_dir: &Path,
    pkg_name: &str,
    version: &str,
    description: &str,
    dependencies: &[String],
) -> Result<SyntheticApkSpec, String> {
    if pkg_name.trim().is_empty()
        || pkg_name.starts_with('.')
        || pkg_name.starts_with('-')
        || !pkg_name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b'+'))
    {
        return Err(format!("invalid package name '{pkg_name}'"));
    }
    if version.trim().is_empty() || version.contains(char::is_whitespace) {
        return Err(format!("invalid package version '{version}'"));
    }
    if !staging_dir.is_dir() {
        return Err(format!(
            "staging directory '{}' does not exist or is not a directory",
            staging_dir.display()
        ));
    }

    let mut entries = Vec::new();
    collect_staging_entries(staging_dir, &PathBuf::new(), &mut entries)?;
    if entries.is_empty() {
        return Err(format!(
            "staging directory '{}' is empty (expected plugin manifests/files)",
            staging_dir.display()
        ));
    }

    let mut spec = SyntheticApkSpec::new(pkg_name, version)
        .with_description(description)
        .with_dependencies(dependencies.iter().cloned());
    spec.entries = entries;
    Ok(spec)
}

fn collect_staging_entries(
    staging_dir: &Path,
    rel_prefix: &Path,
    out: &mut Vec<SyntheticFileEntry>,
) -> Result<(), String> {
    let dir_path = if rel_prefix.as_os_str().is_empty() {
        staging_dir.to_path_buf()
    } else {
        staging_dir.join(rel_prefix)
    };

    let mut dir_entries: Vec<_> = fs::read_dir(&dir_path)
        .map_err(|e| format!("failed reading staging dir '{}': {e}", dir_path.display()))?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| format!("failed iterating staging dir '{}': {e}", dir_path.display()))?;
    dir_entries.sort_by_key(|e| e.file_name());

    for entry in dir_entries {
        let name = entry.file_name();
        let name_str = name
            .to_str()
            .ok_or_else(|| format!("non-UTF8 filename in staging dir '{}'", dir_path.display()))?;
        let rel_path = rel_prefix.join(name_str);
        let rel_str = rel_path.to_string_lossy().into_owned();
        let disk_path = entry.path();

        let meta = fs::symlink_metadata(&disk_path)
            .map_err(|e| format!("failed stat '{}': {e}", disk_path.display()))?;
        let ftype = meta.file_type();

        if ftype.is_dir() {
            let mode = meta.permissions().mode() & 0o777;
            out.push(SyntheticFileEntry::dir(
                &rel_str,
                if mode == 0 { 0o755 } else { mode },
            ));
            collect_staging_entries(staging_dir, &rel_path, out)?;
        } else if ftype.is_symlink() {
            let target = fs::read_link(&disk_path)
                .map_err(|e| format!("failed read_link '{}': {e}", disk_path.display()))?;
            crate::db::validate_relative_symlink_target(&rel_path, &target)?;
            let target_str = target.to_str().ok_or_else(|| {
                format!("non-UTF8 symlink target on '{}'", disk_path.display())
            })?;
            out.push(SyntheticFileEntry::symlink(&rel_str, target_str));
        } else if ftype.is_file() {
            let contents = fs::read(&disk_path)
                .map_err(|e| format!("failed reading file '{}': {e}", disk_path.display()))?;
            let mode = meta.permissions().mode() & 0o777;
            out.push(SyntheticFileEntry::file(&rel_str, contents, mode));
        } else {
            return Err(format!(
                "unsupported special file '{}' in plugin staging directory",
                disk_path.display()
            ));
        }
    }

    Ok(())
}

/// Generate a fresh RSA keypair and encode its SPKI `PUBLIC KEY` PEM string.
pub fn generate_signing_keypair(bits: usize) -> Result<(RsaPrivateKey, String), String> {
    let mut rng = UrandomRng::open()?;
    let private_key = RsaPrivateKey::new(&mut rng, bits)
        .map_err(|e| format!("RSA-{bits} key generation failed: {e}"))?;
    let public_key = RsaPublicKey::from(&private_key);
    let public_pem = public_key
        .to_public_key_pem(LineEnding::LF)
        .map_err(|e| format!("RSA public key PEM encoding failed: {e}"))?;
    Ok((private_key, public_pem))
}

/// Build an authentic RSA-signed Alpine repository under `{repo_root}/{arch}/` with a freshly
/// generated 2048-bit RSA keypair, returning `(key_name, public_key_pem)`.
pub fn build_signed_repo(
    repo_root: &Path,
    arch: &str,
    specs: &[SyntheticApkSpec],
) -> Result<(String, String), String> {
    let (private_key, public_pem) = generate_signing_keypair(2048)?;
    build_signed_repo_with_key(
        repo_root,
        arch,
        specs,
        DEFAULT_TEST_KEY_NAME,
        &private_key,
    )?;
    Ok((DEFAULT_TEST_KEY_NAME.to_string(), public_pem))
}

/// Build an RSA-signed Alpine repository under `{repo_root}/{arch}/` using a caller-supplied key.
pub fn build_signed_repo_with_key(
    repo_root: &Path,
    arch: &str,
    specs: &[SyntheticApkSpec],
    key_name: &str,
    private_key: &RsaPrivateKey,
) -> Result<(), String> {
    let arch_dir = repo_root.join(arch);
    fs::create_dir_all(&arch_dir)
        .map_err(|e| format!("failed creating repo dir '{}': {e}", arch_dir.display()))?;

    let mut index_stanzas = Vec::with_capacity(specs.len());

    for spec in specs {
        let (apk_bytes, c_checksum, installed_bytes) =
            build_signed_apk_bytes(spec, arch, key_name, private_key, true)?;
        let apk_filename = format!("{}-{}.apk", spec.name, spec.version);
        let apk_path = arch_dir.join(&apk_filename);
        fs::write(&apk_path, &apk_bytes)
            .map_err(|e| format!("failed writing '{}': {e}", apk_path.display()))?;

        let mut stanza = String::new();
        stanza.push_str(&format!("C:{c_checksum}\n"));
        stanza.push_str(&format!("P:{}\n", spec.name));
        stanza.push_str(&format!("V:{}\n", spec.version));
        stanza.push_str(&format!("A:{arch}\n"));
        stanza.push_str(&format!("S:{}\n", apk_bytes.len()));
        stanza.push_str(&format!("I:{installed_bytes}\n"));
        stanza.push_str(&format!("T:{}\n", spec.description));
        if !spec.dependencies.is_empty() {
            stanza.push_str(&format!("D:{}\n", spec.dependencies.join(" ")));
        }
        if !spec.provides.is_empty() {
            stanza.push_str(&format!("p:{}\n", spec.provides.join(" ")));
        }
        index_stanzas.push(stanza);
    }

    let mut index_text = index_stanzas.join("\n");
    if !index_text.is_empty() {
        index_text.push('\n');
    }

    let index_archive = build_signed_apkindex_bytes(&index_text, key_name, private_key, true)?;
    let index_path = arch_dir.join("APKINDEX.tar.gz");
    fs::write(&index_path, &index_archive)
        .map_err(|e| format!("failed writing '{}': {e}", index_path.display()))?;

    let pub_pem = RsaPublicKey::from(private_key)
        .to_public_key_pem(LineEnding::LF)
        .map_err(|e| format!("failed encoding public key PEM: {e}"))?;
    let key_out = repo_root.join(key_name);
    fs::write(&key_out, pub_pem)
        .map_err(|e| format!("failed writing '{}': {e}", key_out.display()))?;

    Ok(())
}

/// Build a single 3-stream signed `.apk` byte vector (`sig.tar.gz || control.tar.gz || data.tar.gz`).
pub fn build_signed_apk_bytes(
    spec: &SyntheticApkSpec,
    arch: &str,
    key_name: &str,
    private_key: &RsaPrivateKey,
    use_sha256: bool,
) -> Result<(Vec<u8>, String, u64), String> {
    let (data_gz, installed_bytes) = build_data_tar_gz(&spec.entries)?;
    let datahash = sha256_hex(&data_gz);

    let mut pkginfo = String::new();
    pkginfo.push_str("# Generated by svc0-os repo_builder\n");
    pkginfo.push_str(&format!("pkgname = {}\n", spec.name));
    pkginfo.push_str(&format!("pkgver = {}\n", spec.version));
    pkginfo.push_str(&format!("pkgdesc = {}\n", spec.description));
    pkginfo.push_str(&format!("size = {installed_bytes}\n"));
    pkginfo.push_str(&format!("arch = {arch}\n"));
    for dep in &spec.dependencies {
        pkginfo.push_str(&format!("depend = {dep}\n"));
    }
    for prov in &spec.provides {
        pkginfo.push_str(&format!("provides = {prov}\n"));
    }
    pkginfo.push_str(&format!("datahash = {datahash}\n"));

    let control_gz = build_single_file_tar_gz(".PKGINFO", pkginfo.as_bytes(), 0o644)?;
    let c_checksum = compute_apk_control_checksum(&control_gz);
    let sig_gz = build_signature_tar_gz(key_name, private_key, &control_gz, use_sha256)?;

    let mut apk_bytes = Vec::with_capacity(sig_gz.len() + control_gz.len() + data_gz.len());
    apk_bytes.extend_from_slice(&sig_gz);
    apk_bytes.extend_from_slice(&control_gz);
    apk_bytes.extend_from_slice(&data_gz);

    Ok((apk_bytes, c_checksum, installed_bytes))
}

/// Build a 2-stream signed `APKINDEX.tar.gz` byte vector (`sig.tar.gz || index.tar.gz`).
pub fn build_signed_apkindex_bytes(
    apkindex_text: &str,
    key_name: &str,
    private_key: &RsaPrivateKey,
    use_sha256: bool,
) -> Result<Vec<u8>, String> {
    let payload_gz = {
        let mut tar_buf = Vec::new();
        {
            let mut builder = tar::Builder::new(&mut tar_buf);
            append_regular_entry(&mut builder, "DESCRIPTION", b"svc0-test-repo\n", 0o644)?;
            append_regular_entry(&mut builder, "APKINDEX", apkindex_text.as_bytes(), 0o644)?;
            builder
                .finish()
                .map_err(|e| format!("failed finishing APKINDEX tar: {e}"))?;
        }
        gzip_compress(&tar_buf)?
    };

    let sig_gz = build_signature_tar_gz(key_name, private_key, &payload_gz, use_sha256)?;
    let mut out = Vec::with_capacity(sig_gz.len() + payload_gz.len());
    out.extend_from_slice(&sig_gz);
    out.extend_from_slice(&payload_gz);
    Ok(out)
}

/// Build Stream 0 `.SIGN.RSA.<key>` (SHA-1) or `.SIGN.RSA256.<key>` (SHA-256) gzipped tar.
pub fn build_signature_tar_gz(
    key_name: &str,
    private_key: &RsaPrivateKey,
    signed_raw_gz_stream: &[u8],
    use_sha256: bool,
) -> Result<Vec<u8>, String> {
    let (entry_name, sig_bytes) = if use_sha256 {
        let digest = Sha256::digest(signed_raw_gz_stream);
        let sig = private_key
            .sign(Pkcs1v15Sign::new::<Sha256>(), &digest)
            .map_err(|e| format!("RSA-SHA256 signing failed: {e}"))?;
        (format!(".SIGN.RSA256.{key_name}"), sig)
    } else {
        let digest = Sha1::digest(signed_raw_gz_stream);
        let sig = private_key
            .sign(Pkcs1v15Sign::new::<Sha1>(), &digest)
            .map_err(|e| format!("RSA-SHA1 signing failed: {e}"))?;
        (format!(".SIGN.RSA.{key_name}"), sig)
    };

    build_single_file_tar_gz(&entry_name, &sig_bytes, 0o644)
}

fn build_data_tar_gz(entries: &[SyntheticFileEntry]) -> Result<(Vec<u8>, u64), String> {
    let mut tar_buf = Vec::new();
    let mut installed_bytes = 0u64;
    {
        let mut builder = tar::Builder::new(&mut tar_buf);
        for item in entries {
            let clean_path = item.path.trim_start_matches('/');
            match &item.kind {
                SyntheticEntryKind::Regular { contents, mode } => {
                    installed_bytes = installed_bytes.saturating_add(contents.len() as u64);
                    append_regular_entry(&mut builder, clean_path, contents, *mode)?;
                }
                SyntheticEntryKind::Directory { mode } => {
                    let mut header = tar::Header::new_gnu();
                    header.set_entry_type(tar::EntryType::Directory);
                    header.set_mode(*mode);
                    header.set_uid(0);
                    header.set_gid(0);
                    header.set_mtime(DETERMINISTIC_MTIME);
                    header.set_size(0);
                    header.set_cksum();
                    builder
                        .append_data(&mut header, clean_path, io::empty())
                        .map_err(|e| format!("failed appending dir '{clean_path}': {e}"))?;
                }
                SyntheticEntryKind::Symlink { target } => {
                    let mut header = tar::Header::new_gnu();
                    header.set_entry_type(tar::EntryType::Symlink);
                    header.set_mode(0o777);
                    header.set_uid(0);
                    header.set_gid(0);
                    header.set_mtime(DETERMINISTIC_MTIME);
                    header.set_size(0);
                    builder
                        .append_link(&mut header, clean_path, target)
                        .map_err(|e| format!("failed appending symlink '{clean_path}': {e}"))?;
                }
                SyntheticEntryKind::Hardlink { target } => {
                    let mut header = tar::Header::new_gnu();
                    header.set_entry_type(tar::EntryType::Link);
                    header.set_mode(0o644);
                    header.set_uid(0);
                    header.set_gid(0);
                    header.set_mtime(DETERMINISTIC_MTIME);
                    header.set_size(0);
                    builder
                        .append_link(&mut header, clean_path, target.trim_start_matches('/'))
                        .map_err(|e| format!("failed appending hardlink '{clean_path}': {e}"))?;
                }
            }
        }
        builder
            .finish()
            .map_err(|e| format!("failed finishing data tar: {e}"))?;
    }

    let gz = gzip_compress(&tar_buf)?;
    Ok((gz, installed_bytes))
}

fn build_single_file_tar_gz(entry_name: &str, contents: &[u8], mode: u32) -> Result<Vec<u8>, String> {
    let mut tar_buf = Vec::new();
    {
        let mut builder = tar::Builder::new(&mut tar_buf);
        append_regular_entry(&mut builder, entry_name, contents, mode)?;
        builder
            .finish()
            .map_err(|e| format!("failed finishing tar for '{entry_name}': {e}"))?;
    }
    gzip_compress(&tar_buf)
}

fn append_regular_entry<W: io::Write>(
    builder: &mut tar::Builder<W>,
    path: &str,
    contents: &[u8],
    mode: u32,
) -> Result<(), String> {
    let mut header = tar::Header::new_gnu();
    header.set_entry_type(tar::EntryType::Regular);
    header.set_mode(mode);
    header.set_uid(0);
    header.set_gid(0);
    header.set_mtime(DETERMINISTIC_MTIME);
    header.set_size(contents.len() as u64);
    header.set_cksum();
    builder
        .append_data(&mut header, path, contents)
        .map_err(|e| format!("failed appending regular entry '{path}': {e}"))
}

fn gzip_compress(bytes: &[u8]) -> Result<Vec<u8>, String> {
    let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
    encoder
        .write_all(bytes)
        .map_err(|e| format!("gzip compression failed: {e}"))?;
    encoder
        .finish()
        .map_err(|e| format!("gzip finish failed: {e}"))
}
