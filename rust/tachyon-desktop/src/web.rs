//! The phone page the share endpoint serves. These files are the same ones the
//! Android app loads, built into the binary, so a phone browser reaches the
//! chat by opening the shared address. Nothing here is read from disk and
//! nothing in it depends on the installation: the page is public by
//! construction, and only a request for one of the paths below is answered
//! without the share token.

const HTML: &str = "text/html; charset=utf-8";
const CSS: &str = "text/css; charset=utf-8";
const JS: &str = "text/javascript; charset=utf-8";
const PNG: &str = "image/png";

/// Path, content type, bytes. Every other path needs the token.
const ASSETS: &[(&str, &str, &[u8])] = &[
    ("/", HTML, include_bytes!("../ui/mobile.html")),
    ("/mobile.css", CSS, include_bytes!("../ui/mobile.css")),
    ("/mobile.js", JS, include_bytes!("../ui/mobile.js")),
    ("/tokens.css", CSS, include_bytes!("../ui/tokens.css")),
    ("/chat.css", CSS, include_bytes!("../ui/chat.css")),
    ("/chat-core.js", JS, include_bytes!("../ui/chat-core.js")),
    ("/agent-core.js", JS, include_bytes!("../ui/agent-core.js")),
    ("/composer.js", JS, include_bytes!("../ui/composer.js")),
    ("/toast.js", JS, include_bytes!("../ui/toast.js")),
    ("/voice.js", JS, include_bytes!("../ui/voice.js")),
    ("/voice.css", CSS, include_bytes!("../ui/voice.css")),
    ("/cloud-ui.js", JS, include_bytes!("../ui/cloud-ui.js")),
    ("/realtime.js", JS, include_bytes!("../ui/realtime.js")),
    ("/agent.css", CSS, include_bytes!("../ui/agent.css")),
    ("/icon.png", PNG, include_bytes!("../icons/128x128@2x.png")),
    ("/favicon.ico", PNG, include_bytes!("../icons/32x32.png")),
];

/// What the page may load and talk to: its own files and this server, no
/// inline script, no framing.
const POLICY: &str = "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; \
                      base-uri 'none'; form-action 'none'; frame-ancestors 'none'";

/// The path of a `GET` or `HEAD` request head, without query or fragment.
fn target(head: &str) -> Option<(&str, bool)> {
    let mut parts = head.lines().next()?.split(' ');
    let (method, path) = (parts.next()?, parts.next()?);
    let get = match method {
        "GET" => true,
        "HEAD" => false,
        _ => return None,
    };
    let path = path.split(['?', '#']).next()?;
    Some((path, get))
}

/// The complete response to a request for a page file, or `None` when the
/// request is not one. The response closes the connection: a connection that
/// carried a request without the token must not go on to carry others.
pub fn respond(head: &str) -> Option<Vec<u8>> {
    let (path, with_body) = target(head)?;
    let (_, kind, body) = ASSETS.iter().find(|(p, _, _)| *p == path)?;
    let mut out = format!(
        "HTTP/1.1 200 OK\r\ncontent-type: {kind}\r\ncontent-length: {}\r\ncache-control: no-cache\r\n\
         x-content-type-options: nosniff\r\nreferrer-policy: no-referrer\r\nconnection: close\r\n",
        body.len()
    );
    if *kind == HTML {
        out.push_str(&format!(
            "content-security-policy: {POLICY}\r\nx-frame-options: DENY\r\n"
        ));
    }
    out.push_str("\r\n");
    let mut out = out.into_bytes();
    if with_body {
        out.extend_from_slice(body);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn status(head: &str) -> Option<String> {
        respond(head).map(|r| {
            String::from_utf8_lossy(&r)
                .lines()
                .next()
                .unwrap()
                .to_string()
        })
    }

    #[test]
    fn page_files_are_served_and_nothing_else() {
        assert_eq!(
            status("GET / HTTP/1.1\r\nhost: x").as_deref(),
            Some("HTTP/1.1 200 OK")
        );
        assert_eq!(
            status("GET /mobile.js?v=1 HTTP/1.1").as_deref(),
            Some("HTTP/1.1 200 OK")
        );
        assert_eq!(
            status("GET /#token=abc HTTP/1.1").as_deref(),
            Some("HTTP/1.1 200 OK")
        );
        assert!(status("GET /v1/models HTTP/1.1").is_none());
        assert!(status("GET /metrics HTTP/1.1").is_none());
        assert!(status("GET /health HTTP/1.1").is_none());
        assert!(status("GET /../config.json HTTP/1.1").is_none());
        assert!(status("GET //mobile.js HTTP/1.1").is_none());
        assert!(status("POST / HTTP/1.1").is_none());
        assert!(status("").is_none());
    }

    #[test]
    fn head_has_no_body_and_every_answer_closes() {
        let get = String::from_utf8_lossy(&respond("GET / HTTP/1.1").unwrap()).to_string();
        let head = String::from_utf8_lossy(&respond("HEAD / HTTP/1.1").unwrap()).to_string();
        assert!(get.contains("connection: close"));
        assert!(get.contains("content-security-policy"));
        assert!(get.len() > head.len());
        assert!(head.ends_with("\r\n\r\n"));
    }

    #[test]
    fn page_files_carry_no_secrets() {
        for (path, _, body) in ASSETS {
            let text = String::from_utf8_lossy(body);
            assert!(!text.contains("Bearer sk-"), "{path}");
            assert!(!text.contains("/Users/"), "{path}");
        }
    }
}
