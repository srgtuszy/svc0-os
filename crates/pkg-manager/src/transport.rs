//! Pure-Rust synchronous `file://` and `http://` repository transport over `std::net::TcpStream`.
//!
//! Avoids nested Tokio runtime panics when called synchronously from `SyscallExecutor::execute`.

use std::fs;
use std::io::{BufRead as _, BufReader, Read as _, Write as _};
use std::net::{TcpStream, ToSocketAddrs as _};
use std::path::Path;
use std::time::Duration;

const IO_TIMEOUT: Duration = Duration::from_secs(15);
const MAX_REDIRECTS: usize = 5;
const MAX_HEADER_LINES: usize = 128;
const MAX_RESPONSE_BYTES: usize = 128 * 1024 * 1024;

/// Fetch a repository artifact (`"APKINDEX.tar.gz"` or `"{name}-{version}.apk"`) from a
/// `file:///abs/path` or `http://host[:port]/path` repository base URL.
pub fn fetch_repo_artifact(repo_url: &str, arch: &str, filename: &str) -> Result<Vec<u8>, String> {
    if filename.is_empty() || filename.contains("..") || filename.contains('/') {
        return Err(format!("invalid repository artifact filename '{filename}'"));
    }

    let trimmed_repo = repo_url.trim().trim_end_matches('/');
    if let Some(local_root) = trimmed_repo.strip_prefix("file://") {
        let base = Path::new(local_root);
        if !base.is_absolute() {
            return Err(format!(
                "file:// repository URL must use an absolute path: '{repo_url}'"
            ));
        }
        let primary = base.join(arch).join(filename);
        if primary.is_file() {
            return fs::read(&primary)
                .map_err(|e| format!("failed reading '{}': {e}", primary.display()));
        }
        let fallback = base.join(filename);
        if fallback.is_file() {
            return fs::read(&fallback)
                .map_err(|e| format!("failed reading '{}': {e}", fallback.display()));
        }
        return Err(format!(
            "artifact '{filename}' not found at '{}' or '{}'",
            primary.display(),
            fallback.display()
        ));
    }

    if trimmed_repo.starts_with("http://") {
        let arch_suffix = format!("/{arch}");
        let primary_url = if trimmed_repo.ends_with(&arch_suffix) {
            format!("{trimmed_repo}/{filename}")
        } else {
            format!("{trimmed_repo}/{arch}/{filename}")
        };

        match fetch_url(&primary_url) {
            Ok(bytes) => Ok(bytes),
            Err(primary_err) => {
                if !trimmed_repo.ends_with(&arch_suffix) {
                    let fallback_url = format!("{trimmed_repo}/{filename}");
                    if let Ok(bytes) = fetch_url(&fallback_url) {
                        return Ok(bytes);
                    }
                }
                Err(primary_err)
            }
        }
    } else {
        Err(format!(
            "unsupported repository URL scheme in '{repo_url}' (expected http:// or file:///)"
        ))
    }
}

/// Fetch an arbitrary `file:///` or `http://` URL, following up to 5 HTTP 301/302/307/308 redirects.
pub fn fetch_url(url: &str) -> Result<Vec<u8>, String> {
    let mut current_url = url.trim().to_string();

    for redirect_idx in 0..=MAX_REDIRECTS {
        if let Some(file_path) = current_url.strip_prefix("file://") {
            let p = Path::new(file_path);
            if !p.is_absolute() {
                return Err(format!("file:// URL must be absolute: '{current_url}'"));
            }
            return fs::read(p)
                .map_err(|e| format!("failed reading local URL '{current_url}': {e}"));
        }

        let parsed = parse_http_url(&current_url)?;
        match perform_http_get(&parsed, &current_url)? {
            HttpOutcome::Body(bytes) => return Ok(bytes),
            HttpOutcome::Redirect(location) => {
                if redirect_idx == MAX_REDIRECTS {
                    return Err(format!(
                        "exceeded maximum HTTP redirects ({MAX_REDIRECTS}) fetching '{url}'"
                    ));
                }
                current_url = resolve_redirect_url(&parsed, &location)?;
            }
        }
    }

    Err(format!(
        "exceeded maximum HTTP redirects ({MAX_REDIRECTS}) fetching '{url}'"
    ))
}

#[derive(Debug, Clone)]
struct ParsedHttpUrl {
    host: String,
    port: u16,
    host_header: String,
    path_and_query: String,
}

enum HttpOutcome {
    Body(Vec<u8>),
    Redirect(String),
}

fn parse_http_url(url: &str) -> Result<ParsedHttpUrl, String> {
    let rest = url.strip_prefix("http://").ok_or_else(|| {
        format!("unsupported URL scheme in '{url}' (only http:// and file:/// are supported)")
    })?;

    let (authority, path_and_query) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/"),
    };

    if authority.is_empty() {
        return Err(format!("empty HTTP authority in URL '{url}'"));
    }

    let (host, port, host_header) = if authority.starts_with('[') {
        let end_bracket = authority
            .find(']')
            .ok_or_else(|| format!("unclosed IPv6 literal in URL '{url}'"))?;
        let ipv6_host = &authority[1..end_bracket];
        let after = &authority[end_bracket + 1..];
        if after.is_empty() {
            (ipv6_host.to_string(), 80u16, format!("[{ipv6_host}]"))
        } else if let Some(port_str) = after.strip_prefix(':') {
            let port = port_str
                .parse::<u16>()
                .map_err(|_| format!("invalid port '{port_str}' in URL '{url}'"))?;
            let hdr = if port == 80 {
                format!("[{ipv6_host}]")
            } else {
                format!("[{ipv6_host}]:{port}")
            };
            (ipv6_host.to_string(), port, hdr)
        } else {
            return Err(format!("invalid authority '{authority}' in URL '{url}'"));
        }
    } else if let Some((h, p_str)) = authority.rsplit_once(':') {
        let port = p_str
            .parse::<u16>()
            .map_err(|_| format!("invalid port '{p_str}' in URL '{url}'"))?;
        let hdr = if port == 80 {
            h.to_string()
        } else {
            format!("{h}:{port}")
        };
        (h.to_string(), port, hdr)
    } else {
        (authority.to_string(), 80u16, authority.to_string())
    };

    if host.is_empty() || port == 0 {
        return Err(format!("invalid host or port in URL '{url}'"));
    }

    Ok(ParsedHttpUrl {
        host,
        port,
        host_header,
        path_and_query: path_and_query.to_string(),
    })
}

fn resolve_redirect_url(base: &ParsedHttpUrl, location: &str) -> Result<String, String> {
    let loc = location.trim();
    if loc.is_empty() {
        return Err("HTTP redirect response had empty Location header".to_string());
    }
    if loc.starts_with("http://") || loc.starts_with("file://") {
        return Ok(loc.to_string());
    }
    if loc.starts_with("https://") {
        return Err(format!(
            "HTTP redirect to unsupported HTTPS URL '{loc}' (pure-Rust HTTP/file transport only)"
        ));
    }
    if loc.starts_with('/') {
        return Ok(format!("http://{}{}", base.host_header, loc));
    }
    let base_dir = match base.path_and_query.rfind('/') {
        Some(idx) => &base.path_and_query[..=idx],
        None => "/",
    };
    Ok(format!("http://{}{}{}", base.host_header, base_dir, loc))
}

fn connect_with_timeout(host: &str, port: u16) -> Result<TcpStream, String> {
    let addrs = (host, port)
        .to_socket_addrs()
        .map_err(|e| format!("DNS resolution failed for '{host}:{port}': {e}"))?;

    let mut last_err = None;
    for addr in addrs {
        match TcpStream::connect_timeout(&addr, IO_TIMEOUT) {
            Ok(stream) => {
                stream
                    .set_read_timeout(Some(IO_TIMEOUT))
                    .map_err(|e| format!("failed setting socket read timeout: {e}"))?;
                stream
                    .set_write_timeout(Some(IO_TIMEOUT))
                    .map_err(|e| format!("failed setting socket write timeout: {e}"))?;
                return Ok(stream);
            }
            Err(e) => last_err = Some(e),
        }
    }

    Err(format!(
        "TCP connection to '{host}:{port}' failed: {}",
        last_err
            .map(|e| e.to_string())
            .unwrap_or_else(|| "no socket addresses resolved".to_string())
    ))
}

fn perform_http_get(parsed: &ParsedHttpUrl, full_url: &str) -> Result<HttpOutcome, String> {
    let mut stream = connect_with_timeout(&parsed.host, parsed.port)?;
    let request = format!(
        "GET {} HTTP/1.1\r\nHost: {}\r\nUser-Agent: svc0-pkg-manager/0.2.0\r\nAccept: */*\r\nConnection: close\r\n\r\n",
        parsed.path_and_query, parsed.host_header
    );
    stream
        .write_all(request.as_bytes())
        .and_then(|()| stream.flush())
        .map_err(|e| format!("HTTP request write failed for '{full_url}': {e}"))?;

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    let n = reader
        .read_line(&mut status_line)
        .map_err(|e| format!("HTTP status read failed for '{full_url}': {e}"))?;
    if n == 0 {
        return Err(format!("empty HTTP response from '{full_url}'"));
    }

    let status_code = parse_status_code(&status_line)
        .ok_or_else(|| format!("malformed HTTP status line '{}' from '{full_url}'", status_line.trim()))?;

    let mut content_length: Option<usize> = None;
    let mut is_chunked = false;
    let mut location: Option<String> = None;

    for _ in 0..MAX_HEADER_LINES {
        let mut line = String::new();
        let read_bytes = reader
            .read_line(&mut line)
            .map_err(|e| format!("HTTP header read failed for '{full_url}': {e}"))?;
        if read_bytes == 0 {
            return Err(format!("unexpected EOF inside HTTP headers from '{full_url}'"));
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((name, val)) = trimmed.split_once(':') {
            let header_name = name.trim();
            let header_val = val.trim();
            if header_name.eq_ignore_ascii_case("content-length") {
                let len = header_val
                    .parse::<usize>()
                    .map_err(|_| format!("invalid Content-Length '{header_val}' from '{full_url}'"))?;
                if len > MAX_RESPONSE_BYTES {
                    return Err(format!(
                        "HTTP Content-Length {len} exceeds {MAX_RESPONSE_BYTES}-byte safety limit"
                    ));
                }
                content_length = Some(len);
            } else if header_name.eq_ignore_ascii_case("transfer-encoding") {
                if header_val
                    .split(',')
                    .any(|tok| tok.trim().eq_ignore_ascii_case("chunked"))
                {
                    is_chunked = true;
                }
            } else if header_name.eq_ignore_ascii_case("location") {
                location = Some(header_val.to_string());
            }
        }
    }

    if matches!(status_code, 301 | 302 | 307 | 308) {
        let loc = location.ok_or_else(|| {
            format!("HTTP {status_code} redirect from '{full_url}' missing Location header")
        })?;
        return Ok(HttpOutcome::Redirect(loc));
    }

    if status_code != 200 {
        return Err(format!("HTTP {status_code} fetching '{full_url}'"));
    }

    let body = if is_chunked {
        read_chunked_body(&mut reader, full_url)?
    } else if let Some(expected_len) = content_length {
        let mut buf = Vec::with_capacity(expected_len.min(1024 * 1024));
        reader
            .take(expected_len as u64)
            .read_to_end(&mut buf)
            .map_err(|e| format!("HTTP body read failed for '{full_url}': {e}"))?;
        if buf.len() != expected_len {
            return Err(format!(
                "truncated HTTP body from '{full_url}': expected {expected_len} bytes, got {}",
                buf.len()
            ));
        }
        buf
    } else {
        let mut buf = Vec::new();
        reader
            .take((MAX_RESPONSE_BYTES + 1) as u64)
            .read_to_end(&mut buf)
            .map_err(|e| format!("HTTP body read failed for '{full_url}': {e}"))?;
        if buf.len() > MAX_RESPONSE_BYTES {
            return Err(format!(
                "HTTP response body from '{full_url}' exceeded {MAX_RESPONSE_BYTES}-byte safety limit"
            ));
        }
        buf
    };

    Ok(HttpOutcome::Body(body))
}

fn parse_status_code(status_line: &str) -> Option<u16> {
    let mut parts = status_line.split_whitespace();
    let proto = parts.next()?;
    if !proto.starts_with("HTTP/1.") {
        return None;
    }
    parts.next()?.parse::<u16>().ok()
}

fn read_chunked_body<R: std::io::BufRead>(
    reader: &mut R,
    full_url: &str,
) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    loop {
        let mut size_line = String::new();
        let n = reader
            .read_line(&mut size_line)
            .map_err(|e| format!("chunk header read failed for '{full_url}': {e}"))?;
        if n == 0 {
            return Err(format!("unexpected EOF in chunked body from '{full_url}'"));
        }
        let size_str = size_line
            .trim_end_matches(['\r', '\n'])
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let chunk_size = usize::from_str_radix(size_str, 16).map_err(|_| {
            format!("invalid chunk size '{size_str}' in chunked response from '{full_url}'")
        })?;

        if chunk_size == 0 {
            // Consume optional trailer lines through final CRLF.
            loop {
                let mut trailer = String::new();
                let tn = reader
                    .read_line(&mut trailer)
                    .map_err(|e| format!("chunk trailer read failed for '{full_url}': {e}"))?;
                if tn == 0 || trailer.trim_end_matches(['\r', '\n']).is_empty() {
                    break;
                }
            }
            break;
        }

        if out.len().saturating_add(chunk_size) > MAX_RESPONSE_BYTES {
            return Err(format!(
                "chunked HTTP body from '{full_url}' exceeded {MAX_RESPONSE_BYTES}-byte limit"
            ));
        }

        let start = out.len();
        out.resize(start + chunk_size, 0);
        reader
            .read_exact(&mut out[start..])
            .map_err(|e| format!("chunk payload read failed for '{full_url}': {e}"))?;

        let mut crlf = [0u8; 2];
        reader
            .read_exact(&mut crlf)
            .map_err(|e| format!("chunk CRLF read failed for '{full_url}': {e}"))?;
        if crlf != *b"\r\n" {
            return Err(format!(
                "malformed chunk delimiter {:?} in response from '{full_url}'",
                crlf
            ));
        }
    }
    Ok(out)
}
