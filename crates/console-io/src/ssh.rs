//! Embedded pure-Rust `sunset` Ed25519 SSH2 server (`0` C/C++, `0` shell subprocesses).

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::future::Future;
use std::io::{self, Read as _, Write as _};
use std::net::SocketAddr;
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::Path;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use abi_contract::KernelEvent;
use futures::stream::FuturesUnordered;
use futures::StreamExt;
use sunset::{ChanNum, KeyType, PubKey, ServEvent, SignKey};
use sunset_async::embedded_io_async::{Read as AsyncChanRead, Write as AsyncChanWrite};
use sunset_async::{ChanInOut, ChanOut, ProgressHolder, SSHServer};
use tokio::io::AsyncWriteExt;
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{broadcast, Notify, Semaphore};

use crate::repl::{ConsoleContext, ReplSession};
use crate::uart::MAX_CONSOLE_LINE_BYTES;

/// Default cap on concurrent SSH2 client connections to protect PID 1 FDs/memory.
pub const DEFAULT_MAX_SSH_CONNECTIONS: usize = 8;
/// Default pre-authentication grace period (`LoginGraceTime`) before disconnecting
/// unauthenticated or slowloris TCP connections.
pub const DEFAULT_LOGIN_GRACE_TIME: Duration = Duration::from_secs(10);
/// Default idle timeout after authentication when no SSH channel is open.
pub const DEFAULT_IDLE_NO_CHANNEL_TIMEOUT: Duration = Duration::from_secs(15);
/// Hard byte ceiling when reading an `authorized_keys` file (`64 KiB`).
pub const MAX_AUTHORIZED_KEYS_BYTES: usize = 64 * 1024;
/// Hard ceiling on distinct authorized `ssh-ed25519` public keys loaded at once.
pub const MAX_AUTHORIZED_KEYS: usize = 64;

const OPENSSH_ED25519_BLOB_LEN: usize = 4 + 11 + 4 + 32;

/// Validated 32-byte Ed25519 public key authorized for SSH2 login.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct AuthorizedEd25519Key([u8; 32]);

impl fmt::Debug for AuthorizedEd25519Key {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "AuthorizedEd25519Key({})", self.to_openssh_line(None))
    }
}

impl AuthorizedEd25519Key {
    /// Validate that `bytes` represent a valid compressed Ed25519 public key point.
    pub fn from_bytes(bytes: [u8; 32]) -> Result<Self, String> {
        let vk = sunset::ed25519_dalek::VerifyingKey::from_bytes(&bytes)
            .map_err(|_| "invalid Ed25519 curve point".to_string())?;
        if vk.is_weak() {
            return Err("weak/small-order Ed25519 public key rejected".to_string());
        }
        Ok(Self(bytes))
    }

    /// Extract the `AuthorizedEd25519Key` corresponding to an Ed25519 [`SignKey`].
    pub fn from_sign_key(key: &SignKey) -> Option<Self> {
        match key.pubkey() {
            PubKey::Ed25519(pk) => Self::from_bytes(pk.key.0).ok(),
            _ => None,
        }
    }

    /// Raw 32-byte Ed25519 public key bytes.
    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// Encode the 51-byte OpenSSH `ssh-ed25519` public key wire blob as standard base64.
    pub fn to_base64_blob(&self) -> String {
        let mut blob = Vec::with_capacity(OPENSSH_ED25519_BLOB_LEN);
        push_ssh_bytes(&mut blob, b"ssh-ed25519");
        push_ssh_bytes(&mut blob, &self.0);
        encode_base64(&blob)
    }

    /// Render an OpenSSH `authorized_keys` line (`ssh-ed25519 <base64>[ <comment>]`).
    pub fn to_openssh_line(&self, comment: Option<&str>) -> String {
        let b64 = self.to_base64_blob();
        match comment.map(str::trim).filter(|c| !c.is_empty()) {
            Some(c) => format!("ssh-ed25519 {b64} {c}"),
            None => format!("ssh-ed25519 {b64}"),
        }
    }
}

fn ct_eq_bytes(a: &[u8], b: &[u8]) -> bool {
    let mut diff: usize = a.len() ^ b.len();
    let min_len = a.len().min(b.len());
    for i in 0..min_len {
        diff |= usize::from(a[i] ^ b[i]);
    }
    std::hint::black_box(diff) == 0
}

fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut acc = 0u8;
    for i in 0..32 {
        acc |= a[i] ^ b[i];
    }
    std::hint::black_box(acc) == 0
}

/// Configuration for the embedded pure-Rust `sunset` SSH2 server.
#[derive(Clone)]
pub struct SshServerConfig {
    pub bind_addr: SocketAddr,
    pub host_key: SignKey,
    /// Usernames permitted to authenticate (`["admin"]` by default; `root` rejected).
    pub allowed_users: Vec<String>,
    /// Predefined `ssh-ed25519` public keys permitted to authenticate.
    /// When empty, every SSH2 login attempt is rejected (fail-closed).
    pub authorized_keys: Vec<AuthorizedEd25519Key>,
    /// Maximum number of concurrent SSH2 connections permitted.
    pub max_connections: usize,
    /// Maximum time allowed from TCP accept to completing SSH authentication.
    pub login_grace_time: Duration,
    /// Maximum time an authenticated connection may sit with zero open channels.
    pub idle_no_channel_timeout: Duration,
}

impl SshServerConfig {
    /// Build a fail-closed configuration bound to `bind_addr` with a freshly generated
    /// Ed25519 host key, `allowed_users = ["admin"]`, and zero authorized keys.
    pub fn new(bind_addr: SocketAddr) -> Result<Self, sunset::Error> {
        Ok(Self {
            bind_addr,
            host_key: generate_host_key()?,
            allowed_users: vec!["admin".to_string()],
            authorized_keys: Vec::new(),
            max_connections: DEFAULT_MAX_SSH_CONNECTIONS,
            login_grace_time: DEFAULT_LOGIN_GRACE_TIME,
            idle_no_channel_timeout: DEFAULT_IDLE_NO_CHANNEL_TIMEOUT,
        })
    }

    /// Build a fail-closed configuration bound to `bind_addr` using an Ed25519 host key loaded
    /// from `path` (or freshly generated and best-effort persisted to `path` with mode `0o600`).
    pub fn with_persistent_host_key(
        bind_addr: SocketAddr,
        path: &Path,
    ) -> Result<Self, sunset::Error> {
        Ok(Self {
            bind_addr,
            host_key: load_or_generate_host_key(path)?,
            allowed_users: vec!["admin".to_string()],
            authorized_keys: Vec::new(),
            max_connections: DEFAULT_MAX_SSH_CONNECTIONS,
            login_grace_time: DEFAULT_LOGIN_GRACE_TIME,
            idle_no_channel_timeout: DEFAULT_IDLE_NO_CHANNEL_TIMEOUT,
        })
    }

    /// Attach predefined authorized `ssh-ed25519` public keys to this server configuration.
    pub fn with_authorized_keys(mut self, keys: Vec<AuthorizedEd25519Key>) -> Self {
        self.authorized_keys = keys;
        self
    }

    /// Check in constant time whether `(username, pubkey)` matches an allowed username and
    /// a predefined `ssh-ed25519` public key. Always returns `false` when `authorized_keys`
    /// or `allowed_users` is empty.
    pub fn is_pubkey_authorized(
        &self,
        username: Option<&str>,
        pubkey: Option<&PubKey<'_>>,
    ) -> bool {
        if self.authorized_keys.is_empty() || self.allowed_users.is_empty() {
            return false;
        }
        let Some(u) = username else {
            return false;
        };
        let Some(PubKey::Ed25519(presented)) = pubkey else {
            return false;
        };
        let mut user_ok = 0u8;
        for allowed in &self.allowed_users {
            user_ok |= u8::from(ct_eq_bytes(u.as_bytes(), allowed.as_bytes()));
        }
        let mut key_ok = 0u8;
        for auth_key in &self.authorized_keys {
            key_ok |= u8::from(ct_eq_32(&presented.key.0, auth_key.as_bytes()));
        }
        std::hint::black_box(user_ok & key_ok) == 1
    }
}

impl Default for SshServerConfig {
    fn default() -> Self {
        Self::new(SocketAddr::from(([0, 0, 0, 0], 22)))
            .expect("Ed25519 host key generation must succeed")
    }
}

/// Parse a base64-encoded 51-byte OpenSSH `ssh-ed25519` public key wire blob.
pub fn parse_openssh_ed25519_blob_b64(b64: &str) -> Result<AuthorizedEd25519Key, String> {
    let trimmed = b64.trim();
    if trimmed.is_empty() || trimmed.len() > 128 {
        return Err("invalid ssh-ed25519 base64 length".to_string());
    }
    let blob = decode_base64(trimmed)?;
    if blob.len() != OPENSSH_ED25519_BLOB_LEN {
        return Err(format!(
            "unexpected ssh-ed25519 wire blob length {} (expected {OPENSSH_ED25519_BLOB_LEN})",
            blob.len()
        ));
    }
    if &blob[0..4] != &[0, 0, 0, 11] || &blob[4..15] != b"ssh-ed25519" {
        return Err("wire blob key type header is not 'ssh-ed25519'".to_string());
    }
    if &blob[15..19] != &[0, 0, 0, 32] {
        return Err("wire blob Ed25519 key length is not 32 bytes".to_string());
    }
    let mut raw = [0u8; 32];
    raw.copy_from_slice(&blob[19..51]);
    AuthorizedEd25519Key::from_bytes(raw)
}

/// Parse a single OpenSSH `authorized_keys` line.
///
/// Returns `Ok(None)` for blank or `#`-comment lines. Rejects non-`ssh-ed25519` key types
/// and lines containing OpenSSH key options (`command=`, `from=`, `restrict`, etc.) so
/// restricted keys are never widened to unrestricted `admin` console access.
pub fn parse_openssh_ed25519_line(line: &str) -> Result<Option<AuthorizedEd25519Key>, String> {
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.starts_with('#') {
        return Ok(None);
    }
    let mut parts = trimmed.split_ascii_whitespace();
    let key_type = parts.next().unwrap_or("");
    if key_type != "ssh-ed25519" {
        return Err(format!(
            "unsupported key type or key options '{key_type}' (only plain 'ssh-ed25519' is allowed)"
        ));
    }
    let Some(b64) = parts.next() else {
        return Err("missing base64 public key blob after 'ssh-ed25519'".to_string());
    };
    parse_openssh_ed25519_blob_b64(b64).map(Some)
}

/// Parse multi-line `authorized_keys` text, returning deduplicated [`AuthorizedEd25519Key`]s
/// (capped at [`MAX_AUTHORIZED_KEYS`]) plus human-readable diagnostic warnings for skipped lines.
pub fn parse_authorized_keys(contents: &str) -> (Vec<AuthorizedEd25519Key>, Vec<String>) {
    let mut keys = Vec::new();
    let mut seen = HashSet::new();
    let mut warnings = Vec::new();

    for (idx, raw_line) in contents.lines().enumerate() {
        let lineno = idx + 1;
        match parse_openssh_ed25519_line(raw_line) {
            Ok(None) => {}
            Ok(Some(key)) => {
                if seen.contains(&key) {
                    continue;
                }
                if keys.len() >= MAX_AUTHORIZED_KEYS {
                    warnings.push(format!(
                        "line {lineno}: exceeded MAX_AUTHORIZED_KEYS ({MAX_AUTHORIZED_KEYS}); ignoring extra key"
                    ));
                    continue;
                }
                seen.insert(key);
                keys.push(key);
            }
            Err(reason) => {
                warnings.push(format!("line {lineno}: {reason}"));
            }
        }
    }

    (keys, warnings)
}

/// Parse `svc0.ssh_key=<base64>` or `svc0.ssh_key=ssh-ed25519:<base64>` tokens from a kernel
/// command line (`/proc/cmdline`), returning deduplicated keys and diagnostic warnings.
pub fn parse_cmdline_ssh_keys(cmdline: &str) -> (Vec<AuthorizedEd25519Key>, Vec<String>) {
    let mut keys = Vec::new();
    let mut seen = HashSet::new();
    let mut warnings = Vec::new();

    for tok in cmdline.split_ascii_whitespace() {
        let Some(raw_val) = tok.strip_prefix("svc0.ssh_key=") else {
            continue;
        };
        let unquoted = raw_val
            .strip_prefix('"')
            .and_then(|s| s.strip_suffix('"'))
            .unwrap_or(raw_val);
        let b64 = unquoted.strip_prefix("ssh-ed25519:").unwrap_or(unquoted);
        match parse_openssh_ed25519_blob_b64(b64) {
            Ok(key) => {
                if seen.contains(&key) {
                    continue;
                }
                if keys.len() >= MAX_AUTHORIZED_KEYS {
                    warnings.push(format!(
                        "svc0.ssh_key: exceeded MAX_AUTHORIZED_KEYS ({MAX_AUTHORIZED_KEYS})"
                    ));
                    continue;
                }
                seen.insert(key);
                keys.push(key);
            }
            Err(reason) => {
                warnings.push(format!("svc0.ssh_key: {reason}"));
            }
        }
    }

    (keys, warnings)
}

/// Read and parse an OpenSSH `authorized_keys` file using `O_NOFOLLOW` (rejecting symlinks,
/// non-regular files, non-UTF-8 payloads, and files larger than [`MAX_AUTHORIZED_KEYS_BYTES`]).
pub fn load_authorized_keys_file(
    path: &Path,
) -> io::Result<(Vec<AuthorizedEd25519Key>, Vec<String>)> {
    let sym_meta = std::fs::symlink_metadata(path)?;
    if sym_meta.file_type().is_symlink() || !sym_meta.file_type().is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("'{}' must be a regular non-symlink file", path.display()),
        ));
    }

    let mut opts = std::fs::OpenOptions::new();
    opts.read(true).custom_flags(libc::O_NOFOLLOW);
    let file = opts.open(path)?;
    let meta = file.metadata()?;
    if !meta.file_type().is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("'{}' is not a regular file", path.display()),
        ));
    }
    if meta.len() > MAX_AUTHORIZED_KEYS_BYTES as u64 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "'{}' exceeds {} bytes",
                path.display(),
                MAX_AUTHORIZED_KEYS_BYTES
            ),
        ));
    }

    let mut raw = Vec::new();
    file.take(MAX_AUTHORIZED_KEYS_BYTES as u64 + 1)
        .read_to_end(&mut raw)?;
    if raw.len() > MAX_AUTHORIZED_KEYS_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "'{}' exceeds {} bytes",
                path.display(),
                MAX_AUTHORIZED_KEYS_BYTES
            ),
        ));
    }

    let text = String::from_utf8(raw).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("'{}' is not valid UTF-8", path.display()),
        )
    })?;
    Ok(parse_authorized_keys(&text))
}

/// Generate a fresh Ed25519 SSH2 host key using pure-Rust `ed25519-dalek` via `sunset`.
pub fn generate_host_key() -> Result<SignKey, sunset::Error> {
    SignKey::generate(KeyType::Ed25519, None)
}

/// Load an existing Ed25519 host key from `path` (supporting standard OpenSSH PEM keys via
/// `SignKey::from_openssh` as well as `sunset::sshwire` binary keys), or generate a fresh
/// Ed25519 host key and best-effort persist it to `path` (`0o600` mode) without failing on
/// read-only filesystems.
pub fn load_or_generate_host_key(path: &Path) -> Result<SignKey, sunset::Error> {
    if let Ok(bytes) = std::fs::read(path) {
        if !bytes.is_empty() {
            if let Ok(key) = SignKey::from_openssh(&bytes) {
                return Ok(key);
            }
            if let Ok((key, used)) = sunset::sshwire::read_ssh::<SignKey>(&bytes, None) {
                if used == bytes.len() {
                    return Ok(key);
                }
            }
        }
    }

    let key = generate_host_key()?;
    if let Some(encoded) = encode_openssh_ed25519_private_key(&key) {
        persist_host_key_best_effort(path, encoded.as_bytes());
    } else {
        let mut wire = Vec::new();
        if sunset::sshwire::ssh_push_vec(&mut wire, &key).is_ok() {
            persist_host_key_best_effort(path, &wire);
        }
    }
    Ok(key)
}

fn persist_host_key_best_effort(path: &Path, data: &[u8]) {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() && std::fs::create_dir_all(parent).is_err() {
            return;
        }
    }
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create(true).truncate(true).mode(0o600);
    if let Ok(mut file) = opts.open(path) {
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
        if file.write_all(data).is_ok() {
            let _ = file.sync_all();
        }
    }
}

fn push_ssh_bytes(buf: &mut Vec<u8>, bytes: &[u8]) {
    buf.extend_from_slice(&(bytes.len() as u32).to_be_bytes());
    buf.extend_from_slice(bytes);
}

/// Encode an Ed25519 [`SignKey`] into an OpenSSH PEM private key (`openssh-key-v1`).
pub fn encode_openssh_ed25519_private_key(key: &SignKey) -> Option<String> {
    let SignKey::Ed25519(signing_key) = key else {
        return None;
    };
    let seed = signing_key.to_bytes();
    let pub_bytes = signing_key.verifying_key().to_bytes();

    let mut pub_blob = Vec::with_capacity(51);
    push_ssh_bytes(&mut pub_blob, b"ssh-ed25519");
    push_ssh_bytes(&mut pub_blob, &pub_bytes);

    let checkint: u32 = rand::random();
    let mut priv_blob = Vec::with_capacity(144);
    priv_blob.extend_from_slice(&checkint.to_be_bytes());
    priv_blob.extend_from_slice(&checkint.to_be_bytes());
    push_ssh_bytes(&mut priv_blob, b"ssh-ed25519");
    push_ssh_bytes(&mut priv_blob, &pub_bytes);
    let mut keypair = [0u8; 64];
    keypair[..32].copy_from_slice(&seed);
    keypair[32..].copy_from_slice(&pub_bytes);
    push_ssh_bytes(&mut priv_blob, &keypair);
    push_ssh_bytes(&mut priv_blob, b"svc0-os");
    let mut pad: u8 = 1;
    while priv_blob.len() % 8 != 0 {
        priv_blob.push(pad);
        pad = pad.wrapping_add(1);
    }

    let mut raw = Vec::with_capacity(256);
    raw.extend_from_slice(b"openssh-key-v1\0");
    push_ssh_bytes(&mut raw, b"none");
    push_ssh_bytes(&mut raw, b"none");
    push_ssh_bytes(&mut raw, b"");
    raw.extend_from_slice(&1u32.to_be_bytes());
    push_ssh_bytes(&mut raw, &pub_blob);
    push_ssh_bytes(&mut raw, &priv_blob);

    let b64 = encode_base64(&raw);
    let mut pem = String::from("-----BEGIN OPENSSH PRIVATE KEY-----\n");
    for chunk in b64.as_bytes().chunks(70) {
        pem.push_str(core::str::from_utf8(chunk).ok()?);
        pem.push('\n');
    }
    pem.push_str("-----END OPENSSH PRIVATE KEY-----\n");
    Some(pem)
}

/// Encode an Ed25519 [`SignKey`]'s public half as an OpenSSH `authorized_keys` line.
pub fn encode_openssh_ed25519_public_key(key: &SignKey, comment: Option<&str>) -> Option<String> {
    AuthorizedEd25519Key::from_sign_key(key).map(|k| k.to_openssh_line(comment))
}

fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] =
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0];
        let b1 = *chunk.get(1).unwrap_or(&0);
        let b2 = *chunk.get(2).unwrap_or(&0);
        out.push(TABLE[(b0 >> 2) as usize] as char);
        out.push(TABLE[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[(((b1 & 0x0f) << 2) | (b2 >> 6)) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(b2 & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

fn decode_b64_val(b: u8) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    let bytes = input.as_bytes();
    if bytes.is_empty() {
        return Err("empty base64 string".to_string());
    }
    let pad_len = bytes.iter().rev().take_while(|&&b| b == b'=').count();
    if pad_len > 2 {
        return Err("invalid base64 padding".to_string());
    }
    let data = &bytes[..bytes.len() - pad_len];
    if data.contains(&b'=') {
        return Err("unexpected '=' inside base64 payload".to_string());
    }
    let rem = data.len() % 4;
    if rem == 1 {
        return Err("invalid base64 length".to_string());
    }
    if pad_len > 0 && (data.len() + pad_len) % 4 != 0 {
        return Err("misaligned base64 padding".to_string());
    }

    let mut out = Vec::with_capacity((data.len() * 3) / 4);
    let mut chunks = data.chunks_exact(4);
    for quad in &mut chunks {
        let v0 = decode_b64_val(quad[0]).ok_or_else(|| "invalid base64 character".to_string())?;
        let v1 = decode_b64_val(quad[1]).ok_or_else(|| "invalid base64 character".to_string())?;
        let v2 = decode_b64_val(quad[2]).ok_or_else(|| "invalid base64 character".to_string())?;
        let v3 = decode_b64_val(quad[3]).ok_or_else(|| "invalid base64 character".to_string())?;
        out.push((v0 << 2) | (v1 >> 4));
        out.push((v1 << 4) | (v2 >> 2));
        out.push((v2 << 6) | v3);
    }
    let tail = chunks.remainder();
    if tail.len() == 2 {
        let v0 = decode_b64_val(tail[0]).ok_or_else(|| "invalid base64 character".to_string())?;
        let v1 = decode_b64_val(tail[1]).ok_or_else(|| "invalid base64 character".to_string())?;
        if (v1 & 0x0f) != 0 {
            return Err("non-canonical trailing base64 bits".to_string());
        }
        out.push((v0 << 2) | (v1 >> 4));
    } else if tail.len() == 3 {
        let v0 = decode_b64_val(tail[0]).ok_or_else(|| "invalid base64 character".to_string())?;
        let v1 = decode_b64_val(tail[1]).ok_or_else(|| "invalid base64 character".to_string())?;
        let v2 = decode_b64_val(tail[2]).ok_or_else(|| "invalid base64 character".to_string())?;
        if (v2 & 0x03) != 0 {
            return Err("non-canonical trailing base64 bits".to_string());
        }
        out.push((v0 << 2) | (v1 >> 4));
        out.push((v1 << 4) | (v2 >> 2));
    }
    Ok(out)
}

/// Bind and serve SSH2 connections forever on `config.bind_addr`.
pub async fn serve_ssh(
    config: SshServerConfig,
    ctx: Arc<ConsoleContext>,
    event_tx: broadcast::Sender<KernelEvent>,
) -> io::Result<()> {
    let listener = TcpListener::bind(config.bind_addr).await?;
    serve_ssh_on_listener(listener, config, ctx, event_tx).await
}

/// Accept and handle SSH2 connections on a pre-bound [`TcpListener`].
pub async fn serve_ssh_on_listener(
    listener: TcpListener,
    config: SshServerConfig,
    ctx: Arc<ConsoleContext>,
    event_tx: broadcast::Sender<KernelEvent>,
) -> io::Result<()> {
    let limit = config.max_connections.max(1);
    let permits = Arc::new(Semaphore::new(limit));
    loop {
        let (stream, _peer) = listener.accept().await?;
        let Ok(permit) = permits.clone().try_acquire_owned() else {
            drop(stream);
            continue;
        };
        let cfg = config.clone();
        let ctx = ctx.clone();
        let rx = event_tx.subscribe();
        tokio::spawn(async move {
            let _permit = permit;
            let _ = handle_ssh_connection(stream, cfg, ctx, rx).await;
        });
    }
}

enum ServerAction {
    Authenticated,
    OpenChannel(sunset::ChanHandle),
    StartShell(ChanNum),
    StartExec(ChanNum, String),
    Defunct,
}

struct SessionFinish {
    drain_connection: bool,
}

/// Handle a single accepted SSH2 TCP connection through `sunset_async::SSHServer`.
pub async fn handle_ssh_connection(
    stream: TcpStream,
    config: SshServerConfig,
    ctx: Arc<ConsoleContext>,
    event_rx: broadcast::Receiver<KernelEvent>,
) -> io::Result<()> {
    let server = SSHServer::new_owned();
    let (mut rsock, mut wsock) = tokio::io::split(stream);
    let close_signal = Arc::new(Notify::new());
    let net_done = Arc::new(Notify::new());

    let net_fut = async {
        let res = tokio::select! {
            res = server.run_tokio(&mut rsock, &mut wsock) => {
                let _ = wsock.shutdown().await;
                res.map_err(sunset_err_to_io)
            }
            _ = close_signal.notified() => {
                let _ = wsock.shutdown().await;
                Ok(())
            }
        };
        net_done.notify_waiters();
        res
    };

    let app_fut = run_ssh_server_app(
        &server,
        &config,
        &ctx,
        event_rx,
        &close_signal,
        &net_done,
    );

    let (net_res, app_res) = tokio::join!(net_fut, app_fut);
    net_res.and(app_res)
}

async fn run_ssh_server_app<'a>(
    server: &'a SSHServer<'static>,
    config: &SshServerConfig,
    ctx: &Arc<ConsoleContext>,
    event_rx: broadcast::Receiver<KernelEvent>,
    close_signal: &Notify,
    net_done: &Notify,
) -> io::Result<()> {
    let mut pending_channels: HashMap<ChanNum, ChanInOut<'a>> = HashMap::new();
    let mut pty_channels: HashSet<ChanNum> = HashSet::new();
    let mut active_sessions: FuturesUnordered<Pin<Box<dyn Future<Output = SessionFinish> + Send + 'a>>> =
        FuturesUnordered::new();

    let mut authenticated = false;
    let auth_deadline = tokio::time::sleep(config.login_grace_time);
    tokio::pin!(auth_deadline);
    let mut drain_deadline: Option<Pin<Box<tokio::time::Sleep>>> = None;

    loop {
        tokio::select! {
            _ = net_done.notified() => {
                break;
            }
            _ = &mut auth_deadline, if !authenticated => {
                // Pre-authentication LoginGraceTime expired (anti-slowloris guard).
                break;
            }
            _ = async {
                if let Some(d) = drain_deadline.as_mut() {
                    d.as_mut().await;
                }
            }, if drain_deadline.is_some() => {
                // Fallback drain timeout after server already sent ChannelClose.
                break;
            }
            _ = tokio::time::sleep(config.idle_no_channel_timeout),
                if authenticated && drain_deadline.is_none() && active_sessions.is_empty() => {
                break;
            }
            action_res = poll_next_server_action(server, config, &mut pty_channels) => {
                match action_res {
                    Ok(ServerAction::Authenticated) => {
                        authenticated = true;
                    }
                    Ok(ServerAction::OpenChannel(ch)) => {
                        drain_deadline = None;
                        let num = ch.num();
                        if let Ok(io) = server.stdio(ch).await {
                            pending_channels.insert(num, io);
                        }
                    }
                    Ok(ServerAction::StartShell(num)) => {
                        if let Some(io) = pending_channels.remove(&num) {
                            drain_deadline = None;
                            let is_pty = pty_channels.remove(&num);
                            let rx = event_rx.resubscribe();
                            let ctx = ctx.clone();
                            active_sessions.push(Box::pin(run_ssh_shell(server, io, is_pty, ctx, rx)));
                        }
                    }
                    Ok(ServerAction::StartExec(num, cmd)) => {
                        if let Some(io) = pending_channels.remove(&num) {
                            drain_deadline = None;
                            let is_pty = pty_channels.remove(&num);
                            let ctx = ctx.clone();
                            active_sessions.push(Box::pin(run_ssh_exec(server, io, is_pty, cmd, ctx)));
                        }
                    }
                    Ok(ServerAction::Defunct) | Err(_) => {
                        break;
                    }
                }
            }
            Some(finish) = active_sessions.next(), if !active_sessions.is_empty() => {
                if finish.drain_connection && active_sessions.is_empty() && pending_channels.is_empty() {
                    drain_deadline = Some(Box::pin(tokio::time::sleep(Duration::from_secs(2))));
                }
            }
        }
    }

    close_signal.notify_waiters();
    Ok(())
}

async fn poll_next_server_action(
    server: &SSHServer<'_>,
    config: &SshServerConfig,
    pty_channels: &mut HashSet<ChanNum>,
) -> Result<ServerAction, sunset::Error> {
    loop {
        let mut ph = ProgressHolder::new();
        let ev = server.progress(&mut ph).await?;
        match ev {
            ServEvent::PollAgain => {}
            ServEvent::Authenticated => {
                return Ok(ServerAction::Authenticated);
            }
            ServEvent::Hostkeys(h) => {
                h.hostkeys(&[&config.host_key])?;
            }
            ServEvent::FirstAuth(mut a) => {
                a.set_auth_methods(false, true)?;
                a.reject()?;
            }
            ServEvent::PasswordAuth(mut a) => {
                a.set_auth_methods(false, true)?;
                a.reject()?;
            }
            ServEvent::PubkeyAuth(mut a) => {
                a.set_auth_methods(false, true)?;
                let username = a.username().ok().map(str::to_owned);
                let authorized = {
                    let presented = a.pubkey().ok();
                    config.is_pubkey_authorized(username.as_deref(), presented.as_ref())
                };
                if authorized {
                    a.allow()?;
                } else {
                    a.reject()?;
                }
            }
            ServEvent::OpenSession(s) => {
                let ch = s.accept()?;
                return Ok(ServerAction::OpenChannel(ch));
            }
            ServEvent::SessionPty(p) => {
                pty_channels.insert(p.channel());
                p.succeed()?;
            }
            ServEvent::SessionEnv(e) => {
                e.succeed()?;
            }
            ServEvent::SessionShell(s) => {
                let num = s.channel();
                s.succeed()?;
                return Ok(ServerAction::StartShell(num));
            }
            ServEvent::SessionExec(e) => {
                let num = e.channel();
                let cmd = e.command()?.to_string();
                e.succeed()?;
                return Ok(ServerAction::StartExec(num, cmd));
            }
            ServEvent::SessionSubsystem(sub) => {
                sub.fail()?;
            }
            ServEvent::Defunct => {
                return Ok(ServerAction::Defunct);
            }
        }
    }
}

async fn run_ssh_exec(
    server: &SSHServer<'_>,
    io: ChanInOut<'_>,
    is_pty: bool,
    cmd: String,
    ctx: Arc<ConsoleContext>,
) -> SessionFinish {
    let (chan_in, mut chan_out) = io.split();
    let chan_num = chan_out.num();
    drop(chan_in);
    drop(io);

    if cmd.len() > MAX_CONSOLE_LINE_BYTES {
        let msg = format!(
            "[console] line too long (max {MAX_CONSOLE_LINE_BYTES} bytes); dropped\n"
        );
        let payload = format_for_channel(&msg, is_pty);
        let _ = write_chan_all(&mut chan_out, &payload).await;
        let _ = server.send_exit_status(chan_num, 1).await;
        let _ = server.close_channel(chan_num).await;
        drop(chan_out);
        return SessionFinish {
            drain_connection: true,
        };
    }

    let outcome = tokio::task::spawn_blocking(move || {
        let mut repl = ReplSession::new(ctx);
        repl.handle_line(&cmd)
    })
    .await;

    let exit_code = match outcome {
        Ok(outcome) => {
            let code = outcome.exit_code();
            let payload = format_for_channel(&outcome.output, is_pty);
            let _ = write_chan_all(&mut chan_out, &payload).await;
            code
        }
        Err(_) => 1,
    };

    let _ = server.send_exit_status(chan_num, exit_code).await;
    let _ = server.close_channel(chan_num).await;
    drop(chan_out);
    SessionFinish {
        drain_connection: true,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EscState {
    Normal,
    Esc,
    Csi,
}

async fn run_ssh_shell(
    server: &SSHServer<'_>,
    io: ChanInOut<'_>,
    is_pty: bool,
    ctx: Arc<ConsoleContext>,
    mut events: broadcast::Receiver<KernelEvent>,
) -> SessionFinish {
    let (mut chan_in, mut chan_out) = io.split();
    let chan_num = chan_out.num();
    drop(io);

    let mut repl = Some(ReplSession::new(ctx));

    let welcome = concat!(
        "================================================================\n",
        " svc0-os | Pure-Rust sunset Ed25519 SSH2 Console\n",
        " Type !help for Tier-0 commands or plain English for Gemma.\n",
        "================================================================\n",
    );
    let mut init_bytes = format_for_channel(welcome, is_pty);
    init_bytes.extend_from_slice(repl.as_ref().unwrap().prompt().as_bytes());
    if write_chan_all(&mut chan_out, &init_bytes).await.is_err() {
        return SessionFinish {
            drain_connection: false,
        };
    }

    let mut read_buf = [0u8; 256];
    let mut line_buf: Vec<u8> = Vec::new();
    let mut line_overflowed = false;
    let mut events_open = true;
    let mut esc_state = EscState::Normal;
    let mut last_was_cr = false;

    loop {
        tokio::select! {
            ev = events.recv(), if events_open => {
                match ev {
                    Ok(kernel_event) => {
                        let prompt = repl.as_ref().map(|r| r.prompt()).unwrap_or("svc0# ");
                        let msg = format!("\n{kernel_event}\n{prompt}");
                        let bytes = format_for_channel(&msg, is_pty);
                        if write_chan_all(&mut chan_out, &bytes).await.is_err() {
                            return SessionFinish { drain_connection: false };
                        }
                    }
                    Err(broadcast::error::RecvError::Lagged(skipped)) => {
                        let prompt = repl.as_ref().map(|r| r.prompt()).unwrap_or("svc0# ");
                        let msg = format!("\n[reflex] ({skipped} buffered events skipped)\n{prompt}");
                        let bytes = format_for_channel(&msg, is_pty);
                        if write_chan_all(&mut chan_out, &bytes).await.is_err() {
                            return SessionFinish { drain_connection: false };
                        }
                    }
                    Err(broadcast::error::RecvError::Closed) => {
                        events_open = false;
                    }
                }
            }
            read_res = chan_in.read(&mut read_buf) => {
                match read_res {
                    Ok(0) | Err(_) => {
                        return SessionFinish { drain_connection: false };
                    }
                    Ok(n) => {
                        enum LineAction {
                            Execute(String),
                            OverflowWarning,
                        }

                        let mut actions: Vec<LineAction> = Vec::new();
                        let mut echo_bytes: Vec<u8> = Vec::new();
                        let mut ctrl_d_exit = false;

                        for &b in &read_buf[..n] {
                            if is_pty {
                                match esc_state {
                                    EscState::Esc => {
                                        esc_state = if b == b'[' || b == b'O' {
                                            EscState::Csi
                                        } else {
                                            EscState::Normal
                                        };
                                        continue;
                                    }
                                    EscState::Csi => {
                                        if (0x40..=0x7e).contains(&b) {
                                            esc_state = EscState::Normal;
                                        }
                                        continue;
                                    }
                                    EscState::Normal => {}
                                }

                                if b == 0x1b {
                                    esc_state = EscState::Esc;
                                    last_was_cr = false;
                                    continue;
                                }
                                if (b == b'\n' || b == 0) && last_was_cr {
                                    last_was_cr = false;
                                    continue;
                                }
                                last_was_cr = b == b'\r';

                                match b {
                                    b'\r' | b'\n' => {
                                        echo_bytes.extend_from_slice(b"\r\n");
                                        if line_overflowed {
                                            line_overflowed = false;
                                            actions.push(LineAction::OverflowWarning);
                                        } else {
                                            let line = String::from_utf8_lossy(&line_buf).into_owned();
                                            line_buf.clear();
                                            actions.push(LineAction::Execute(line));
                                        }
                                    }
                                    0x7f | 0x08 => {
                                        if !line_overflowed && pop_utf8_char(&mut line_buf) {
                                            echo_bytes.extend_from_slice(b"\x08 \x08");
                                        }
                                    }
                                    0x03 => {
                                        line_buf.clear();
                                        line_buf.shrink_to(256);
                                        line_overflowed = false;
                                        let prompt = repl.as_ref().map(|r| r.prompt()).unwrap_or("svc0# ");
                                        echo_bytes.extend_from_slice(b"^C\r\n");
                                        echo_bytes.extend_from_slice(prompt.as_bytes());
                                    }
                                    0x04 => {
                                        if line_buf.is_empty() && !line_overflowed {
                                            ctrl_d_exit = true;
                                            break;
                                        }
                                    }
                                    byte if byte >= 0x20 => {
                                        if line_overflowed {
                                            // Discard remainder of oversized line until CR/LF.
                                        } else if line_buf.len() >= MAX_CONSOLE_LINE_BYTES {
                                            line_buf.clear();
                                            line_buf.shrink_to(256);
                                            line_overflowed = true;
                                        } else {
                                            line_buf.push(byte);
                                            echo_bytes.push(byte);
                                        }
                                    }
                                    _ => {}
                                }
                            } else if b == b'\n' {
                                if line_overflowed {
                                    line_overflowed = false;
                                    actions.push(LineAction::OverflowWarning);
                                } else {
                                    let line = String::from_utf8_lossy(&line_buf).into_owned();
                                    line_buf.clear();
                                    actions.push(LineAction::Execute(line));
                                }
                            } else if b != b'\r' {
                                if line_overflowed {
                                    // Discard remainder of oversized line until '\n'.
                                } else if line_buf.len() >= MAX_CONSOLE_LINE_BYTES {
                                    line_buf.clear();
                                    line_buf.shrink_to(256);
                                    line_overflowed = true;
                                } else {
                                    line_buf.push(b);
                                }
                            }
                        }

                        if !echo_bytes.is_empty()
                            && write_chan_all(&mut chan_out, &echo_bytes).await.is_err()
                        {
                            return SessionFinish { drain_connection: false };
                        }

                        if ctrl_d_exit {
                            let bye = format_for_channel("\n[svc0] closing SSH session\n", is_pty);
                            let _ = write_chan_all(&mut chan_out, &bye).await;
                            let _ = server.send_exit_status(chan_num, 0).await;
                            let _ = server.close_channel(chan_num).await;
                            return SessionFinish { drain_connection: true };
                        }

                        for action in actions {
                            match action {
                                LineAction::OverflowWarning => {
                                    let prompt = repl.as_ref().map(|r| r.prompt()).unwrap_or("svc0# ");
                                    let warn = format_for_channel(
                                        &format!(
                                            "[console] line too long (max {MAX_CONSOLE_LINE_BYTES} bytes); dropped\n{prompt}"
                                        ),
                                        is_pty,
                                    );
                                    if write_chan_all(&mut chan_out, &warn).await.is_err() {
                                        return SessionFinish { drain_connection: false };
                                    }
                                }
                                LineAction::Execute(line) => {
                                    let mut session = repl.take().expect("repl session present");
                                    let trimmed = line.trim();
                                    if !session.has_pending_confirmation()
                                        && (trimmed == "exit" || trimmed == "quit")
                                    {
                                        let bye = format_for_channel("[svc0] closing SSH session\n", is_pty);
                                        let _ = write_chan_all(&mut chan_out, &bye).await;
                                        let _ = server.send_exit_status(chan_num, 0).await;
                                        let _ = server.close_channel(chan_num).await;
                                        return SessionFinish { drain_connection: true };
                                    }

                                    if trimmed.is_empty() {
                                        let outcome = session.handle_line(&line);
                                        repl = Some(session);
                                        let mut resp = format_for_channel(&outcome.output, is_pty);
                                        let prompt = repl.as_ref().map(|r| r.prompt()).unwrap_or("svc0# ");
                                        resp.extend_from_slice(prompt.as_bytes());
                                        if write_chan_all(&mut chan_out, &resp).await.is_err() {
                                            return SessionFinish { drain_connection: false };
                                        }
                                    } else {
                                        let (chunk_tx, mut chunk_rx) =
                                            tokio::sync::mpsc::unbounded_channel::<String>();
                                        let handle = tokio::task::spawn_blocking(move || {
                                            let outcome = session.handle_line_streaming(&line, |chunk| {
                                                if !chunk.is_empty() {
                                                    let _ = chunk_tx.send(chunk.to_string());
                                                }
                                            });
                                            (session, outcome)
                                        });

                                        while let Some(chunk) = chunk_rx.recv().await {
                                            let bytes = format_for_channel(&chunk, is_pty);
                                            if write_chan_all(&mut chan_out, &bytes).await.is_err() {
                                                return SessionFinish { drain_connection: false };
                                            }
                                        }

                                        let (returned_session, outcome) = match handle.await {
                                            Ok(pair) => pair,
                                            Err(_) => {
                                                return SessionFinish { drain_connection: false };
                                            }
                                        };
                                        repl = Some(returned_session);

                                        if outcome.should_exit {
                                            let _ = server.send_exit_status(chan_num, 0).await;
                                            let _ = server.close_channel(chan_num).await;
                                            return SessionFinish { drain_connection: true };
                                        }
                                        let prompt = repl.as_ref().map(|r| r.prompt()).unwrap_or("svc0# ");
                                        if write_chan_all(&mut chan_out, prompt.as_bytes()).await.is_err() {
                                            return SessionFinish { drain_connection: false };
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

fn pop_utf8_char(buf: &mut Vec<u8>) -> bool {
    if buf.is_empty() {
        return false;
    }
    while let Some(b) = buf.pop() {
        // Stop once we pop the leading byte of a UTF-8 codepoint.
        if (b & 0b1100_0000) != 0b1000_0000 {
            break;
        }
    }
    true
}

fn format_for_channel(text: &str, is_pty: bool) -> Vec<u8> {
    if !is_pty {
        return text.as_bytes().to_vec();
    }
    let mut out = Vec::with_capacity(text.len() + 16);
    for &b in text.as_bytes() {
        if b == b'\n' {
            out.extend_from_slice(b"\r\n");
        } else {
            out.push(b);
        }
    }
    out
}

async fn write_chan_all(chan: &mut ChanOut<'_>, mut data: &[u8]) -> Result<(), sunset::Error> {
    while !data.is_empty() {
        let n = chan.write(data).await?;
        if n == 0 {
            return Err(sunset::Error::ChannelEOF);
        }
        data = &data[n..];
    }
    chan.flush().await?;
    Ok(())
}

fn sunset_err_to_io(err: sunset::Error) -> io::Error {
    io::Error::other(format!("sunset ssh error: {err}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::repl::test_support::make_test_context;
    use abi_contract::{BleSensorTelemetry, PsiResource, SysAdminTool};
    use sunset::CliEvent;
    use sunset_async::SSHClient;

    fn make_authorized_server_and_client_key(addr: SocketAddr) -> (SshServerConfig, SignKey) {
        let client_key = generate_host_key().expect("generate test client Ed25519 key");
        let auth_key = AuthorizedEd25519Key::from_sign_key(&client_key)
            .expect("extract AuthorizedEd25519Key");
        let config = SshServerConfig::new(addr)
            .expect("create SshServerConfig")
            .with_authorized_keys(vec![auth_key]);
        (config, client_key)
    }

    async fn loopback_ssh_exec(addr: SocketAddr, client_key: &SignKey, cmd: &str) -> String {
        let (out, exit) =
            loopback_ssh_exec_inner(addr, "admin", Some(client_key.clone()), None, cmd, false)
                .await;
        assert_eq!(exit, Some(0), "expected SSH exit-status 0, got {exit:?}");
        out
    }

    async fn loopback_ssh_exec_inner(
        addr: SocketAddr,
        username: &str,
        client_key: Option<SignKey>,
        password: Option<&str>,
        cmd: &str,
        send_immediate_eof: bool,
    ) -> (String, Option<u32>) {
        let stream = TcpStream::connect(addr).await.expect("connect loopback ssh");
        let (mut rsock, mut wsock) = tokio::io::split(stream);
        let client = SSHClient::new_owned();
        let done = Notify::new();
        let ready = Notify::new();
        let chan_slot: tokio::sync::Mutex<Option<ChanInOut<'_>>> = tokio::sync::Mutex::new(None);
        let exit_status_slot: tokio::sync::Mutex<Option<u32>> = tokio::sync::Mutex::new(None);

        let net_fut = async {
            tokio::select! {
                res = client.run_tokio(&mut rsock, &mut wsock) => res,
                _ = done.notified() => Ok(()),
            }
        };

        let progress_fut = async {
            tokio::select! {
                _ = done.notified() => {}
                _ = async {
                    let mut pending_io: Option<ChanInOut<'_>> = None;
                    let mut next_key = client_key;
                    let mut next_pw = password;
                    loop {
                        let action = {
                            let mut ph = ProgressHolder::new();
                            match client.progress(&mut ph).await {
                                Ok(CliEvent::Hostkey(h)) => {
                                    h.accept().unwrap();
                                    0
                                }
                                Ok(CliEvent::Username(u)) => {
                                    u.username(username).unwrap();
                                    0
                                }
                                Ok(CliEvent::Password(p)) => {
                                    if let Some(pw) = next_pw.take() {
                                        if p.password(pw).is_err() {
                                            3
                                        } else {
                                            0
                                        }
                                    } else {
                                        let _ = p.skip();
                                        3
                                    }
                                }
                                Ok(CliEvent::Pubkey(p)) => {
                                    if let Some(k) = next_key.take() {
                                        if p.pubkey(k).is_err() {
                                            3
                                        } else {
                                            0
                                        }
                                    } else if p.skip().is_err() {
                                        3
                                    } else {
                                        0
                                    }
                                }
                                Ok(CliEvent::Authenticated) => 1,
                                Ok(CliEvent::SessionOpened(mut opener)) => {
                                    opener.exec(cmd).unwrap();
                                    2
                                }
                                Ok(CliEvent::SessionExit(sunset::CliSessionExit::Status(code))) => {
                                    *exit_status_slot.lock().await = Some(code);
                                    0
                                }
                                Ok(CliEvent::SessionExit(_)) => 0,
                                Ok(CliEvent::PollAgain) | Ok(CliEvent::Banner(_)) => 0,
                                Ok(CliEvent::Defunct) | Err(_) => 3,
                                Ok(CliEvent::AgentSign(s)) => {
                                    let _ = s.skip();
                                    3
                                }
                            }
                        };

                        if action == 1 && pending_io.is_none() {
                            let (io, _stderr) = client.open_session_nopty().await.unwrap();
                            pending_io = Some(io);
                        } else if action == 2 {
                            if send_immediate_eof {
                                if let Some(io) = pending_io.as_ref() {
                                    client.send_channel_eof(io.num()).await.unwrap();
                                }
                            }
                            *chan_slot.lock().await = pending_io.take();
                            ready.notify_one();
                        } else if action == 3 {
                            ready.notify_one();
                            break;
                        }
                    }
                } => {}
            }
        };

        let io_fut = async {
            ready.notified().await;
            let mut output = String::new();
            if let Some(mut io) = chan_slot.lock().await.take() {
                let mut buf = [0u8; 512];
                while let Ok(n) = io.read(&mut buf).await {
                    if n == 0 {
                        break;
                    }
                    output.push_str(&String::from_utf8_lossy(&buf[..n]));
                }
            }
            done.notify_waiters();
            output
        };

        let (_net_res, _prog_res, output) = tokio::join!(net_fut, progress_fut, io_fut);
        let exit_code = *exit_status_slot.lock().await;
        (output, exit_code)
    }

    #[tokio::test]
    async fn ssh_rejects_none_password_wrong_key_empty_keyring_and_root_user() {
        // 1. Fail-closed when authorized_keys is empty (even for a valid client keypair)
        let listener_empty = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr_empty = listener_empty.local_addr().unwrap();
        let empty_cfg = SshServerConfig::new(addr_empty).unwrap();
        let (ctx, _exec, _reflex, _sys) = make_test_context(SysAdminTool::GetMemoryStats);
        let (event_tx, _) = broadcast::channel(16);

        let empty_task = tokio::spawn({
            let ctx = ctx.clone();
            let event_tx = event_tx.clone();
            async move {
                let _ = serve_ssh_on_listener(listener_empty, empty_cfg, ctx, event_tx).await;
            }
        });

        let any_key = generate_host_key().unwrap();
        let (out_empty, exit_empty) = tokio::time::timeout(
            Duration::from_secs(5),
            loopback_ssh_exec_inner(addr_empty, "admin", Some(any_key), None, "!ping", false),
        )
        .await
        .expect("empty keyring auth check timed out");
        assert!(out_empty.is_empty() && exit_empty.is_none());
        empty_task.abort();

        // 2. Configured server with one authorized key for `admin`
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (config, valid_key) = make_authorized_server_and_client_key(addr);
        let wrong_key = generate_host_key().unwrap();

        let server_task = tokio::spawn({
            let ctx = ctx.clone();
            async move {
                let _ = serve_ssh_on_listener(listener, config, ctx, event_tx).await;
            }
        });

        // 2a. "none" auth only (no key, no password) -> rejected
        let (out_none, exit_none) = tokio::time::timeout(
            Duration::from_secs(5),
            loopback_ssh_exec_inner(addr, "admin", None, None, "!ping", false),
        )
        .await
        .unwrap();
        assert!(out_none.is_empty() && exit_none.is_none());

        // 2b. Password auth -> rejected
        let (out_pw, exit_pw) = tokio::time::timeout(
            Duration::from_secs(5),
            loopback_ssh_exec_inner(addr, "admin", None, Some("root"), "!ping", false),
        )
        .await
        .unwrap();
        assert!(out_pw.is_empty() && exit_pw.is_none());

        // 2c. Wrong Ed25519 key -> rejected
        let (out_wrong, exit_wrong) = tokio::time::timeout(
            Duration::from_secs(5),
            loopback_ssh_exec_inner(addr, "admin", Some(wrong_key), None, "!ping", false),
        )
        .await
        .unwrap();
        assert!(out_wrong.is_empty() && exit_wrong.is_none());

        // 2d. Valid Ed25519 key with `root` username -> rejected (`admin` only)
        let (out_root, exit_root) = tokio::time::timeout(
            Duration::from_secs(5),
            loopback_ssh_exec_inner(
                addr,
                "root",
                Some(valid_key.clone()),
                None,
                "!ping",
                false,
            ),
        )
        .await
        .unwrap();
        assert!(out_root.is_empty() && exit_root.is_none());

        // 2e. Valid Ed25519 key with `admin` username -> succeeds!
        let ok_out = tokio::time::timeout(
            Duration::from_secs(5),
            loopback_ssh_exec(addr, &valid_key, "!ping"),
        )
        .await
        .unwrap();
        assert!(ok_out.contains("PONG pid="));

        server_task.abort();
    }

    #[test]
    fn authorized_keys_and_cmdline_parsers_validate_and_reject_bad_inputs() {
        let k1 = generate_host_key().unwrap();
        let k2 = generate_host_key().unwrap();
        let line1 = encode_openssh_ed25519_public_key(&k1, Some("alice@laptop")).unwrap();
        let line2 = encode_openssh_ed25519_public_key(&k2, None).unwrap();
        let ak1 = AuthorizedEd25519Key::from_sign_key(&k1).unwrap();
        let ak2 = AuthorizedEd25519Key::from_sign_key(&k2).unwrap();

        let file_body = format!(
            "\n# operator keys\n{line1}\n{line1}\ncommand=\"/bin/false\" {line2}\nssh-rsa AAAAB3NzaC1yc2EAAAADAQABAAABAQC7 fake\nssh-ed25519 not_valid_base64!!!\n{line2}\n"
        );
        let (parsed, warnings) = parse_authorized_keys(&file_body);
        assert_eq!(parsed, vec![ak1, ak2]);
        assert_eq!(warnings.len(), 3, "unexpected warnings: {warnings:?}");

        let cmdline = format!(
            "console=ttyS0 quiet svc0.ssh_key={} svc0.ssh_key=ssh-ed25519:{} svc0.ssh_key=badblob init=/init",
            ak1.to_base64_blob(),
            ak2.to_base64_blob()
        );
        let (cmd_keys, cmd_warns) = parse_cmdline_ssh_keys(&cmdline);
        assert_eq!(cmd_keys, vec![ak1, ak2]);
        assert_eq!(cmd_warns.len(), 1);

        // Symlink file must be rejected by `load_authorized_keys_file`
        let dir = std::env::temp_dir().join(format!(
            "svc0-ak-symlink-{}-{}",
            std::process::id(),
            rand::random::<u64>()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let real_path = dir.join("real_keys");
        let link_path = dir.join("authorized_keys");
        std::fs::write(&real_path, format!("{line1}\n")).unwrap();
        std::os::unix::fs::symlink(&real_path, &link_path).unwrap();

        let loaded_real = load_authorized_keys_file(&real_path).expect("load regular file");
        assert_eq!(loaded_real.0, vec![ak1]);
        assert!(
            load_authorized_keys_file(&link_path).is_err(),
            "symlink authorized_keys must be rejected"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn ssh_loopback_exec_and_interactive_shell_with_reflex_stream() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let (config, client_key) = make_authorized_server_and_client_key(addr);
        let (ctx, _exec, _reflex, _sys) = make_test_context(SysAdminTool::GetMemoryStats);
        let (event_tx, _) = broadcast::channel(16);

        let server_task = tokio::spawn({
            let ctx = ctx.clone();
            let event_tx = event_tx.clone();
            async move {
                let _ = serve_ssh_on_listener(listener, config, ctx, event_tx).await;
            }
        });

        // 1. Single-command `exec`: Tier-0 `!ping`
        let ping_out = tokio::time::timeout(
            Duration::from_secs(5),
            loopback_ssh_exec(addr, &client_key, "!ping"),
        )
        .await
        .expect("ssh exec !ping timed out");
        assert!(ping_out.contains("PONG pid="), "unexpected exec output: {ping_out}");

        // 2. Single-command `exec`: Tier-1 plain-English query
        let llm_out = tokio::time::timeout(
            Duration::from_secs(5),
            loopback_ssh_exec(addr, &client_key, "what is eating RAM?"),
        )
        .await
        .expect("ssh exec Tier-1 timed out");
        assert!(llm_out.contains("[gemma] "), "missing [gemma] header: {llm_out}");
        assert!(
            llm_out.contains("[ok] get_memory_stats"),
            "missing memory stats: {llm_out}"
        );

        // 3. Interactive `shell` + live `[reflex]` broadcast alert + clean `exit`
        let stream = TcpStream::connect(addr).await.unwrap();
        let (mut rsock, mut wsock) = tokio::io::split(stream);
        let client = SSHClient::new_owned();
        let done = Notify::new();
        let ready = Notify::new();
        let chan_slot: tokio::sync::Mutex<Option<ChanInOut<'_>>> = tokio::sync::Mutex::new(None);
        let shell_key = client_key.clone();

        let net_fut = async {
            tokio::select! {
                res = client.run_tokio(&mut rsock, &mut wsock) => res,
                _ = done.notified() => Ok(()),
            }
        };

        let progress_fut = async {
            tokio::select! {
                _ = done.notified() => {}
                _ = async {
                    let mut pending_io: Option<ChanInOut<'_>> = None;
                    let mut next_key = Some(shell_key);
                    loop {
                        let action = {
                            let mut ph = ProgressHolder::new();
                            match client.progress(&mut ph).await {
                                Ok(CliEvent::Hostkey(h)) => {
                                    h.accept().unwrap();
                                    0
                                }
                                Ok(CliEvent::Username(u)) => {
                                    u.username("admin").unwrap();
                                    0
                                }
                                Ok(CliEvent::Pubkey(p)) => {
                                    if let Some(k) = next_key.take() {
                                        p.pubkey(k).unwrap();
                                    } else {
                                        let _ = p.skip();
                                    }
                                    0
                                }
                                Ok(CliEvent::Authenticated) => 1,
                                Ok(CliEvent::SessionOpened(mut opener)) => {
                                    opener.shell().unwrap();
                                    2
                                }
                                Ok(CliEvent::PollAgain)
                                | Ok(CliEvent::Banner(_))
                                | Ok(CliEvent::SessionExit(_)) => 0,
                                Ok(CliEvent::Defunct) | Err(_) => 3,
                                _ => 0,
                            }
                        };
                        if action == 1 && pending_io.is_none() {
                            let (ch, _) = client.open_session_nopty().await.unwrap();
                            pending_io = Some(ch);
                        } else if action == 2 {
                            *chan_slot.lock().await = pending_io.take();
                            ready.notify_one();
                        } else if action == 3 {
                            break;
                        }
                    }
                } => {}
            }
        };

        let shell_session = async {
            ready.notified().await;
            let mut io = chan_slot.lock().await.take().unwrap();
            let mut collected = String::new();
            let mut buf = [0u8; 512];

            // Wait for initial prompt
            while !collected.contains("svc0# ") {
                let n = io.read(&mut buf).await.unwrap();
                assert!(n > 0);
                collected.push_str(&String::from_utf8_lossy(&buf[..n]));
            }

            // Broadcast a live KernelEvent alert and ensure SSH receives it
            event_tx
                .send(KernelEvent::PsiSpike {
                    resource: PsiResource::Cpu,
                    some_avg10: 88.5,
                    full_avg10: 0.0,
                })
                .unwrap();

            while !collected.contains("[reflex] PSI Cpu") {
                let n = io.read(&mut buf).await.unwrap();
                assert!(n > 0);
                collected.push_str(&String::from_utf8_lossy(&buf[..n]));
            }

            // Send !mem then exit
            io.write_all(b"!mem\n").await.unwrap();
            while !collected.contains("[ok] get_memory_stats") {
                let n = io.read(&mut buf).await.unwrap();
                assert!(n > 0);
                collected.push_str(&String::from_utf8_lossy(&buf[..n]));
            }

            io.write_all(b"exit\n").await.unwrap();
            while let Ok(n) = io.read(&mut buf).await {
                if n == 0 {
                    break;
                }
                collected.push_str(&String::from_utf8_lossy(&buf[..n]));
            }

            done.notify_waiters();
            collected
        };

        let (_net_res, _prog_res, shell_transcript) =
            tokio::time::timeout(Duration::from_secs(5), async {
                tokio::join!(net_fut, progress_fut, shell_session)
            })
            .await
            .expect("interactive ssh shell test timed out");

        // Broadcast a live KernelEvent alert and ensure SSH receives it
        assert!(shell_transcript.contains("[reflex] PSI Cpu"));
        assert!(shell_transcript.contains("[ok] get_memory_stats"));
        assert!(shell_transcript.contains("closing SSH session"));

        server_task.abort();
    }

    #[tokio::test]
    async fn ssh_loopback_streams_ble_reflex_alerts_and_ble_exec() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let (config, client_key) = make_authorized_server_and_client_key(addr);
        let (ctx, _exec, _reflex, _sys) = make_test_context(SysAdminTool::BleStatus);
        let (event_tx, _) = broadcast::channel(16);

        let server_task = tokio::spawn({
            let ctx = ctx.clone();
            let event_tx = event_tx.clone();
            async move {
                let _ = serve_ssh_on_listener(listener, config, ctx, event_tx).await;
            }
        });

        let ble_exec_out = tokio::time::timeout(
            Duration::from_secs(5),
            loopback_ssh_exec(addr, &client_key, "!ble status"),
        )
        .await
        .expect("ssh exec !ble status timed out");
        assert!(ble_exec_out.contains("[ok] ble_status"), "unexpected exec output: {ble_exec_out}");
        assert!(ble_exec_out.contains("hci0:"), "missing hci0 status: {ble_exec_out}");

        let stream = TcpStream::connect(addr).await.unwrap();
        let (mut rsock, mut wsock) = tokio::io::split(stream);
        let client = SSHClient::new_owned();
        let done = Notify::new();
        let ready = Notify::new();
        let chan_slot: tokio::sync::Mutex<Option<ChanInOut<'_>>> = tokio::sync::Mutex::new(None);
        let shell_key = client_key.clone();

        let net_fut = async {
            tokio::select! {
                res = client.run_tokio(&mut rsock, &mut wsock) => res,
                _ = done.notified() => Ok(()),
            }
        };

        let progress_fut = async {
            tokio::select! {
                _ = done.notified() => {}
                _ = async {
                    let mut pending_io: Option<ChanInOut<'_>> = None;
                    let mut next_key = Some(shell_key);
                    loop {
                        let action = {
                            let mut ph = ProgressHolder::new();
                            match client.progress(&mut ph).await {
                                Ok(CliEvent::Hostkey(h)) => {
                                    h.accept().unwrap();
                                    0
                                }
                                Ok(CliEvent::Username(u)) => {
                                    u.username("admin").unwrap();
                                    0
                                }
                                Ok(CliEvent::Pubkey(p)) => {
                                    if let Some(k) = next_key.take() {
                                        p.pubkey(k).unwrap();
                                    } else {
                                        let _ = p.skip();
                                    }
                                    0
                                }
                                Ok(CliEvent::Authenticated) => 1,
                                Ok(CliEvent::SessionOpened(mut opener)) => {
                                    opener.shell().unwrap();
                                    2
                                }
                                Ok(CliEvent::PollAgain)
                                | Ok(CliEvent::Banner(_))
                                | Ok(CliEvent::SessionExit(_)) => 0,
                                Ok(CliEvent::Defunct) | Err(_) => 3,
                                _ => 0,
                            }
                        };
                        if action == 1 && pending_io.is_none() {
                            let (ch, _) = client.open_session_nopty().await.unwrap();
                            pending_io = Some(ch);
                        } else if action == 2 {
                            *chan_slot.lock().await = pending_io.take();
                            ready.notify_one();
                        } else if action == 3 {
                            break;
                        }
                    }
                } => {}
            }
        };

        let shell_session = async {
            ready.notified().await;
            let mut io = chan_slot.lock().await.take().unwrap();
            let mut collected = String::new();
            let mut buf = [0u8; 512];

            while !collected.contains("svc0# ") {
                let n = io.read(&mut buf).await.unwrap();
                assert!(n > 0);
                collected.push_str(&String::from_utf8_lossy(&buf[..n]));
            }

            for ev in [
                KernelEvent::BleAdvertisement {
                    bdaddr: "AA:BB:CC:DD:EE:FF".into(),
                    rssi_dbm: -52,
                    name: Some("bthome-th".into()),
                    adv_hex: "020106".into(),
                    sensor: Some(BleSensorTelemetry {
                        format: "BTHome v2".into(),
                        temperature_c: Some(22.5),
                        humidity_pct: None,
                        pressure_hpa: None,
                        battery_pct: None,
                        voltage_mv: None,
                        illuminance_lux: None,
                        motion: None,
                        contact_open: None,
                        button_event: None,
                        extra: None,
                    }),
                },
                KernelEvent::BleGattNotification {
                    bdaddr: "AA:BB:CC:DD:EE:FF".into(),
                    uuid: "2a6e".into(),
                    handle: 0x0012,
                    value_hex: "ca08".into(),
                },
                KernelEvent::BleGattWrite {
                    peer_bdaddr: "12:34:56:78:9A:BC".into(),
                    uuid: "6e400002-b5a3-f393-e0a9-e50e24dcca9e".into(),
                    value_hex: "6f6b".into(),
                },
                KernelEvent::BlePairingEvent {
                    bdaddr: "AA:BB:CC:DD:EE:FF".into(),
                    authenticated: true,
                    status: "bonded (SC)".into(),
                },
            ] {
                event_tx.send(ev).unwrap();
            }

            while !collected.contains("[reflex] ble-auth AA:BB:CC:DD:EE:FF") {
                let n = io.read(&mut buf).await.unwrap();
                assert!(n > 0);
                collected.push_str(&String::from_utf8_lossy(&buf[..n]));
            }

            io.write_all(b"exit\n").await.unwrap();
            while let Ok(n) = io.read(&mut buf).await {
                if n == 0 {
                    break;
                }
                collected.push_str(&String::from_utf8_lossy(&buf[..n]));
            }

            done.notify_waiters();
            collected
        };

        let (_net_res, _prog_res, transcript) =
            tokio::time::timeout(Duration::from_secs(5), async {
                tokio::join!(net_fut, progress_fut, shell_session)
            })
            .await
            .expect("ble ssh shell test timed out");

        assert!(transcript.contains("[reflex] ble-adv AA:BB:CC:DD:EE:FF (bthome-th, -52 dBm) [BTHome v2]"));
        assert!(transcript.contains("[reflex] ble-notify AA:BB:CC:DD:EE:FF 2a6e (0x0012) = 0xca08"));
        assert!(transcript.contains("[reflex] ble-write from 12:34:56:78:9A:BC"));
        assert!(transcript.contains("[reflex] ble-auth AA:BB:CC:DD:EE:FF (auth=true): bonded (SC)"));

        server_task.abort();
    }

    #[tokio::test]
    async fn ssh_loopback_pty_shell_line_editing_and_crlf() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let (config, client_key) = make_authorized_server_and_client_key(addr);
        let (ctx, _exec, _reflex, _sys) = make_test_context(SysAdminTool::GetMemoryStats);
        let (event_tx, _) = broadcast::channel(16);

        let server_task = tokio::spawn({
            let ctx = ctx.clone();
            async move {
                let _ = serve_ssh_on_listener(listener, config, ctx, event_tx).await;
            }
        });

        let stream = TcpStream::connect(addr).await.unwrap();
        let (mut rsock, mut wsock) = tokio::io::split(stream);
        let client = SSHClient::new_owned();
        let done = Notify::new();
        let ready = Notify::new();
        let chan_slot: tokio::sync::Mutex<Option<ChanInOut<'_>>> = tokio::sync::Mutex::new(None);

        let net_fut = async {
            tokio::select! {
                res = client.run_tokio(&mut rsock, &mut wsock) => res,
                _ = done.notified() => Ok(()),
            }
        };

        let progress_fut = async {
            tokio::select! {
                _ = done.notified() => {}
                _ = async {
                    let mut pending_io: Option<ChanInOut<'_>> = None;
                    let mut next_key = Some(client_key);
                    loop {
                        let action = {
                            let mut ph = ProgressHolder::new();
                            match client.progress(&mut ph).await {
                                Ok(CliEvent::Hostkey(h)) => {
                                    h.accept().unwrap();
                                    0
                                }
                                Ok(CliEvent::Username(u)) => {
                                    u.username("admin").unwrap();
                                    0
                                }
                                Ok(CliEvent::Pubkey(p)) => {
                                    if let Some(k) = next_key.take() {
                                        p.pubkey(k).unwrap();
                                    } else {
                                        let _ = p.skip();
                                    }
                                    0
                                }
                                Ok(CliEvent::Authenticated) => 1,
                                Ok(CliEvent::SessionOpened(mut opener)) => {
                                    let pty: sunset::Pty = (&sunset::packets::PtyReq {
                                        term: "xterm-256color".into(),
                                        cols: 80,
                                        rows: 24,
                                        width: 0,
                                        height: 0,
                                        modes: sunset::sshwire::BinString(&[]),
                                    })
                                        .try_into()
                                        .unwrap();
                                    opener.pty(pty).unwrap();
                                    opener.shell().unwrap();
                                    2
                                }
                                Ok(CliEvent::PollAgain)
                                | Ok(CliEvent::Banner(_))
                                | Ok(CliEvent::SessionExit(_)) => 0,
                                Ok(CliEvent::Defunct) | Err(_) => 3,
                                _ => 0,
                            }
                        };
                        if action == 1 && pending_io.is_none() {
                            let ch = client.open_session_pty().await.unwrap();
                            pending_io = Some(ch);
                        } else if action == 2 {
                            *chan_slot.lock().await = pending_io.take();
                            ready.notify_one();
                        } else if action == 3 {
                            break;
                        }
                    }
                } => {}
            }
        };

        let pty_session = async {
            ready.notified().await;
            let mut io = chan_slot.lock().await.take().unwrap();
            let mut collected = String::new();
            let mut buf = [0u8; 512];

            while !collected.contains("svc0# ") {
                let n = io.read(&mut buf).await.unwrap();
                assert!(n > 0);
                collected.push_str(&String::from_utf8_lossy(&buf[..n]));
            }
            assert!(collected.contains("\r\n"));

            // Send backspace edit + CR
            io.write_all(b"!pinx\x7fg\r").await.unwrap();
            while !collected.contains("PONG pid=") {
                let n = io.read(&mut buf).await.unwrap();
                assert!(n > 0);
                collected.push_str(&String::from_utf8_lossy(&buf[..n]));
            }

            // Send Ctrl-C to discard partial line, then Ctrl-D on empty line to exit
            io.write_all(b"partial\x03\x04").await.unwrap();
            while let Ok(n) = io.read(&mut buf).await {
                if n == 0 {
                    break;
                }
                collected.push_str(&String::from_utf8_lossy(&buf[..n]));
            }

            done.notify_waiters();
            collected
        };

        let (_net_res, _prog_res, transcript) =
            tokio::time::timeout(Duration::from_secs(5), async {
                tokio::join!(net_fut, progress_fut, pty_session)
            })
            .await
            .expect("pty ssh shell test timed out");

        assert!(transcript.contains("PONG pid="));
        assert!(transcript.contains("^C\r\n"));
        assert!(transcript.contains("closing SSH session"));

        server_task.abort();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn ssh_flood_oversized_line_is_bounded_and_recovers() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let (config, client_key) = make_authorized_server_and_client_key(addr);
        let (ctx, _exec, _reflex, _sys) = make_test_context(SysAdminTool::GetMemoryStats);
        let (event_tx, _) = broadcast::channel(16);

        let server_task = tokio::spawn({
            let ctx = ctx.clone();
            async move {
                let _ = serve_ssh_on_listener(listener, config, ctx, event_tx).await;
            }
        });

        let stream = TcpStream::connect(addr).await.unwrap();
        let (mut rsock, mut wsock) = tokio::io::split(stream);
        let client = SSHClient::new_owned();
        let done = Notify::new();
        let ready = Notify::new();
        let chan_slot: tokio::sync::Mutex<Option<ChanInOut<'_>>> = tokio::sync::Mutex::new(None);

        let net_fut = async {
            tokio::select! {
                res = client.run_tokio(&mut rsock, &mut wsock) => res,
                _ = done.notified() => Ok(()),
            }
        };

        let progress_fut = async {
            tokio::select! {
                _ = done.notified() => {}
                _ = async {
                    let mut pending_io: Option<ChanInOut<'_>> = None;
                    let mut next_key = Some(client_key);
                    loop {
                        let action = {
                            let mut ph = ProgressHolder::new();
                            match client.progress(&mut ph).await {
                                Ok(CliEvent::Hostkey(h)) => {
                                    h.accept().unwrap();
                                    0
                                }
                                Ok(CliEvent::Username(u)) => {
                                    u.username("admin").unwrap();
                                    0
                                }
                                Ok(CliEvent::Pubkey(p)) => {
                                    if let Some(k) = next_key.take() {
                                        p.pubkey(k).unwrap();
                                    } else {
                                        let _ = p.skip();
                                    }
                                    0
                                }
                                Ok(CliEvent::Authenticated) => 1,
                                Ok(CliEvent::SessionOpened(mut opener)) => {
                                    opener.shell().unwrap();
                                    2
                                }
                                Ok(CliEvent::PollAgain)
                                | Ok(CliEvent::Banner(_))
                                | Ok(CliEvent::SessionExit(_)) => 0,
                                Ok(CliEvent::Defunct) | Err(_) => 3,
                                _ => 0,
                            }
                        };
                        if action == 1 && pending_io.is_none() {
                            let (ch, _) = client.open_session_nopty().await.unwrap();
                            pending_io = Some(ch);
                        } else if action == 2 {
                            *chan_slot.lock().await = pending_io.take();
                            ready.notify_one();
                        } else if action == 3 {
                            break;
                        }
                    }
                } => {}
            }
        };

        let flood_session = async {
            ready.notified().await;
            let mut io = chan_slot.lock().await.take().unwrap();
            let mut collected = String::new();
            let mut buf = [0u8; 4096];

            while !collected.contains("svc0# ") {
                let n = io.read(&mut buf).await.unwrap();
                assert!(n > 0);
                collected.push_str(&String::from_utf8_lossy(&buf[..n]));
            }

            // Stream 128 KiB without newline
            let chunk = vec![b'A'; 4096];
            for _ in 0..32 {
                io.write_all(&chunk).await.unwrap();
            }

            io.write_all(b"\n!ping\n").await.unwrap();
            while !collected.contains("PONG pid=") {
                let n = io.read(&mut buf).await.unwrap();
                assert!(n > 0);
                collected.push_str(&String::from_utf8_lossy(&buf[..n]));
            }

            io.write_all(b"exit\n").await.unwrap();
            while let Ok(n) = io.read(&mut buf).await {
                if n == 0 {
                    break;
                }
                collected.push_str(&String::from_utf8_lossy(&buf[..n]));
            }

            done.notify_waiters();
            collected
        };

        let (_net_res, _prog_res, transcript) =
            tokio::time::timeout(Duration::from_secs(10), async {
                tokio::join!(net_fut, progress_fut, flood_session)
            })
            .await
            .expect("ssh flood test timed out");

        assert!(transcript.contains("[console] line too long"));
        assert!(transcript.contains("PONG pid="));

        server_task.abort();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn ssh_slowloris_preauth_timeout_releases_permits() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let (mut config, client_key) = make_authorized_server_and_client_key(addr);
        config.max_connections = 2;
        config.login_grace_time = Duration::from_millis(150);

        let (ctx, _exec, _reflex, _sys) = make_test_context(SysAdminTool::GetMemoryStats);
        let (event_tx, _) = broadcast::channel(16);

        let server_task = tokio::spawn({
            let ctx = ctx.clone();
            async move {
                let _ = serve_ssh_on_listener(listener, config, ctx, event_tx).await;
            }
        });

        // Hold 4 silent TCP sockets open simultaneously (exceeding max_connections=2).
        let mut held_sockets = Vec::new();
        for _ in 0..4 {
            held_sockets.push(TcpStream::connect(addr).await.unwrap());
        }

        // Wait past login_grace_time so idle pre-auth permits are reclaimed even while
        // the client keeps those sockets open.
        tokio::time::sleep(Duration::from_millis(300)).await;

        let ping_out = tokio::time::timeout(
            Duration::from_secs(5),
            loopback_ssh_exec(addr, &client_key, "!ping"),
        )
        .await
        .expect("admin ssh_exec !ping timed out after slowloris grace period");
        assert!(ping_out.contains("PONG pid="), "unexpected output: {ping_out}");

        drop(held_sockets);
        server_task.abort();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn ssh_exec_immediate_client_eof_delivers_output_and_exit_status_zero() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let (config, client_key) = make_authorized_server_and_client_key(addr);
        let (ctx, _exec, _reflex, _sys) = make_test_context(SysAdminTool::GetMemoryStats);
        let (event_tx, _) = broadcast::channel(16);

        let server_task = tokio::spawn({
            let ctx = ctx.clone();
            async move {
                let _ = serve_ssh_on_listener(listener, config, ctx, event_tx).await;
            }
        });

        for _ in 0..5 {
            let (out, exit) = tokio::time::timeout(
                Duration::from_secs(5),
                loopback_ssh_exec_inner(
                    addr,
                    "admin",
                    Some(client_key.clone()),
                    None,
                    "!ping",
                    true,
                ),
            )
            .await
            .expect("ssh exec with immediate EOF timed out");
            assert!(out.contains("PONG pid="), "missing PONG output: {out:?}");
            assert_eq!(exit, Some(0), "expected exit-status 0, got {exit:?}");

            // Also test Tier-1 plain-English query with immediate client EOF
            let (llm_out, llm_exit) = tokio::time::timeout(
                Duration::from_secs(5),
                loopback_ssh_exec_inner(
                    addr,
                    "admin",
                    Some(client_key.clone()),
                    None,
                    "check memory",
                    true,
                ),
            )
            .await
            .expect("ssh exec Tier-1 with immediate EOF timed out");
            assert!(llm_out.contains("[gemma] "), "missing [gemma] output: {llm_out:?}");
            assert!(
                llm_out.contains("[ok] get_memory_stats"),
                "missing memory stats: {llm_out:?}"
            );
            assert_eq!(llm_exit, Some(0));
        }

        server_task.abort();
    }

    #[test]
    fn persistent_ed25519_host_key_saves_reloads_and_tolerates_unwritable_path() {
        let unique = format!(
            "svc0-hostkey-test-{}-{}",
            std::process::id(),
            rand::random::<u64>()
        );
        let dir = std::env::temp_dir().join(unique);
        let key_path = dir.join("etc/ssh/ssh_host_ed25519_key");

        let cfg1 = SshServerConfig::with_persistent_host_key(
            SocketAddr::from(([127, 0, 0, 1], 0)),
            &key_path,
        )
        .expect("generate and save persistent host key");
        assert!(cfg1.authorized_keys.is_empty());
        assert_eq!(cfg1.allowed_users, vec!["admin".to_string()]);

        let saved_pem = std::fs::read_to_string(&key_path).expect("saved host key file");
        assert!(saved_pem.starts_with("-----BEGIN OPENSSH PRIVATE KEY-----\n"));
        let mode = std::fs::metadata(&key_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);

        let reloaded = load_or_generate_host_key(&key_path).expect("reload persistent host key");
        assert_eq!(cfg1.host_key, reloaded);

        // Corrupt file falls back to regenerating and overwriting cleanly
        std::fs::write(&key_path, b"corrupt-key-bytes").unwrap();
        let regenerated = load_or_generate_host_key(&key_path).expect("regenerate after corrupt");
        let reloaded_again = load_or_generate_host_key(&key_path).expect("reload regenerated");
        assert_eq!(regenerated, reloaded_again);

        let _ = std::fs::remove_dir_all(&dir);

        // Read-only / unwritable path (under /proc) must still return Ok(SignKey)
        let ro_key =
            load_or_generate_host_key(Path::new("/proc/svc0-nonexistent/ssh_host_ed25519_key"))
                .expect("best-effort fallback on unwritable path");
        assert!(matches!(ro_key, SignKey::Ed25519(_)));
    }
}
