//! Browser guard for every route: `Host` and `Origin` checks.
//!
//! Without `--api-token` the API has no authentication, so on its own any web
//! page the user opens could reach it through the browser. Two checks close
//! that:
//!
//! - **`Origin`** (cross-site requests). Browsers send it on every
//!   cross-origin `POST`, including the "simple" `no-cors` form a page can
//!   send without a preflight. A request with an `Origin` is served only when
//!   that origin is loopback, a local app scheme, the server's own origin, or
//!   listed with `--allow-origin`. Clients outside a browser (SDKs, `curl`,
//!   agents) send no `Origin` and are not affected.
//! - **`Host`** (DNS rebinding). A page on an attacker's domain can re-resolve
//!   that domain to `127.0.0.1` and become same-origin with the server; its
//!   requests then carry `Host: <attacker domain>`. Only IP literals,
//!   `localhost` and the names given with `--allow-host` are served. Any other
//!   name needs listing, this computer's own included: DHCP, mDNS and LLMNR
//!   let others on the network answer lookups of it. A request that carries
//!   the `--api-token` is served under any name, since a page cannot know the
//!   token and browsers never attach it on their own.
//!
//! `*` in either list turns that check off.

use std::net::IpAddr;
use std::sync::Arc;

use axum::extract::{Request, State};
use axum::http::{StatusCode, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};

use crate::error::ApiError;

/// Names and origins accepted besides the built-in ones.
#[derive(Clone, Debug, Default)]
pub struct AccessConfig {
    /// `Host` names (no port), case-insensitive; `*` accepts any.
    pub allowed_hosts: Vec<String>,
    /// Origins (`scheme://host[:port]`), case-insensitive; `*` accepts any.
    pub allowed_origins: Vec<String>,
}

/// URL schemes only installed apps can have as an origin (Electron, Tauri,
/// editor webviews); no web page can claim them.
const APP_SCHEMES: [&str; 5] = ["app", "tauri", "vscode-webview", "vscode-file", "file"];

/// `Host` header or URL authority without its port, brackets or trailing dot.
fn host_name(authority: &str) -> String {
    let name = match authority.strip_prefix('[') {
        Some(rest) => rest.split(']').next().unwrap_or(rest),
        None => match authority.rsplit_once(':') {
            Some((name, port))
                if !name.contains(':') && port.bytes().all(|b| b.is_ascii_digit()) =>
            {
                name
            }
            _ => authority,
        },
    };
    name.trim_end_matches('.').to_ascii_lowercase()
}

fn is_loopback_name(name: &str) -> bool {
    name == "localhost"
        || name.ends_with(".localhost")
        || name.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

/// Whether a request's `Host` may be served (see the module docs).
pub fn host_allowed(host: &str, allowed: &[String]) -> bool {
    let name = host_name(host);
    if name.parse::<IpAddr>().is_ok() || is_loopback_name(&name) {
        return true;
    }
    allowed.iter().any(|a| a == "*" || host_name(a) == name)
}

/// Whether a request carrying `Origin: origin` may be served. `host` is the
/// request's `Host`, for same-origin requests.
pub fn origin_allowed(origin: &str, host: Option<&str>, allowed: &[String]) -> bool {
    let origin = origin.trim_end_matches('/');
    if allowed
        .iter()
        .any(|a| a == "*" || a.trim_end_matches('/').eq_ignore_ascii_case(origin))
    {
        return true;
    }
    // `null` (sandboxed frames, some redirects) has no scheme and is refused.
    let Some((scheme, authority)) = origin.split_once("://") else {
        return false;
    };
    let scheme = scheme.to_ascii_lowercase();
    if APP_SCHEMES.contains(&scheme.as_str()) {
        return true;
    }
    if scheme != "http" && scheme != "https" {
        return false;
    }
    is_loopback_name(&host_name(authority))
        || host.is_some_and(|h| h.eq_ignore_ascii_case(authority))
}

fn forbidden(message: String, code: &str) -> Response {
    ApiError::new(
        StatusCode::FORBIDDEN,
        "invalid_request_error",
        message,
        None::<String>,
        Some(code),
    )
    .into_response()
}

/// Middleware applying [`host_allowed`] and [`origin_allowed`] to every
/// request; the state is the access lists and the API token, if any.
pub async fn guard(
    State((config, token)): State<(AccessConfig, Option<Arc<str>>)>,
    request: Request,
    next: Next,
) -> Response {
    let headers = request.headers();
    let host = headers.get(header::HOST).and_then(|v| v.to_str().ok());
    let proven = token
        .as_deref()
        .is_some_and(|t| crate::server::token_ok(headers, t));
    if !proven
        && let Some(host) = host
        && !host_allowed(host, &config.allowed_hosts)
    {
        let name = host_name(host);
        eprintln!(
            "tachyon serve: refused Host {name:?} (start with --allow-host {name} to serve it)"
        );
        return forbidden(
            format!("Host {name:?} is not allowed; start the server with --allow-host {name}"),
            "host_not_allowed",
        );
    }
    if let Some(origin) = headers.get(header::ORIGIN) {
        let origin = origin.to_str().unwrap_or("null");
        if !origin_allowed(origin, host, &config.allowed_origins) {
            eprintln!("tachyon serve: refused a request from origin {origin:?}");
            return forbidden(
                format!(
                    "requests from origin {origin:?} are not allowed; start the server with --allow-origin {origin}"
                ),
                "origin_not_allowed",
            );
        }
    }
    next.run(request).await
}

#[cfg(test)]
mod tests {
    use super::*;

    fn list(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn host_names_lose_port_brackets_and_case() {
        assert_eq!(host_name("LocalHost:9000"), "localhost");
        assert_eq!(host_name("[::1]:9000"), "::1");
        assert_eq!(host_name("::1"), "::1");
        assert_eq!(host_name("example.com."), "example.com");
    }

    #[test]
    fn local_hosts_pass_and_dns_names_need_listing() {
        for ok in [
            "127.0.0.1:9000",
            "localhost:9000",
            "[::1]:9000",
            "192.168.1.20:9000",
            "app.localhost",
        ] {
            assert!(host_allowed(ok, &[]), "{ok}");
        }
        for refused in [
            "evil.example:9000",
            "127.0.0.1.nip.io",
            "rebind.attacker.net",
            "tachyon-rebind-probe:9000",
            "tachyon-rebind-probe.local:9001",
            "studio:9000",
            "studio.local:9000",
        ] {
            assert!(!host_allowed(refused, &[]), "{refused}");
        }
        assert!(host_allowed(
            "studio.tail.ts.net:9000",
            &list(&["studio.tail.ts.net"])
        ));
        assert!(host_allowed(
            "tachyon-studio.local:9001",
            &list(&["tachyon-studio.local"])
        ));
        assert!(host_allowed("anything.example", &list(&["*"])));
    }

    #[test]
    fn origins_from_web_pages_are_refused() {
        let host = Some("127.0.0.1:9000");
        for refused in [
            "https://evil.example",
            "http://evil.example:9000",
            "null",
            "chrome-extension://abc",
        ] {
            assert!(!origin_allowed(refused, host, &[]), "{refused}");
        }
        for ok in [
            "http://localhost:3000",
            "http://127.0.0.1:8080",
            "http://[::1]:5173",
            "app://obsidian.md",
            "vscode-webview://abc",
            "http://127.0.0.1:9000",
        ] {
            assert!(origin_allowed(ok, host, &[]), "{ok}");
        }
        assert!(origin_allowed(
            "http://192.168.1.20:9000",
            Some("192.168.1.20:9000"),
            &[]
        ));
        assert!(origin_allowed(
            "https://chat.example",
            host,
            &list(&["https://chat.example/"])
        ));
        assert!(origin_allowed("https://evil.example", host, &list(&["*"])));
    }
}
