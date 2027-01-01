//! Small local web server for playing against Stardust in a browser.
//!
//! See `play` for what the page asks.
use crate::arena::Arena;
use crate::play::{answer, error};
use crate::search::Searcher;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, TcpListener, TcpStream};
use std::sync::Mutex;
use std::time::Duration;

const MAX_BODY: usize = 64 * 1024;

struct Engine {
    searcher: Mutex<Searcher>,
    arena: Arena,
}

/// Listens on this computer only.
pub fn serve(port: u16, searcher: Searcher, arena: Arena) -> Result<(), String> {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, port))
        .map_err(|e| format!("cannot listen on port {port}: {e}"))?;
    let engine = Engine { searcher: Mutex::new(searcher), arena };
    println!("Stardust is ready: http://localhost:{port}");
    std::thread::scope(|scope| {
        for stream in listener.incoming().flatten() {
            let engine = &engine;
            scope.spawn(move || {
                let _ = handle(stream, engine);
            });
        }
    });
    Ok(())
}

struct Response {
    status: &'static str,
    kind: &'static str,
    body: Vec<u8>,
}

fn ok(kind: &'static str, body: impl Into<Vec<u8>>) -> Response {
    Response { status: "200 OK", kind, body: body.into() }
}
fn fail(status: &'static str, message: &str) -> Response {
    Response { status, kind: "application/json", body: error(message).into() }
}

fn handle(mut stream: TcpStream, engine: &Engine) -> std::io::Result<()> {
    stream.set_read_timeout(Some(Duration::from_secs(5)))?;
    let mut reader = BufReader::new(stream.try_clone()?).take(16 * 1024);
    let mut line = String::new();
    reader.read_line(&mut line)?;
    let mut words = line.split_whitespace();
    let method = words.next().unwrap_or("").to_string();
    let path = words.next().unwrap_or("/").split('?').next().unwrap_or("/").to_string();
    let (mut length, mut local, mut foreign) = (0usize, false, false);
    loop {
        let mut header = String::new();
        if reader.read_line(&mut header)? == 0 || header.trim().is_empty() {
            break;
        }
        let (name, value) = header.split_once(':').unwrap_or((&header, ""));
        match name.to_ascii_lowercase().as_str() {
            "content-length" => length = value.trim().parse().unwrap_or(usize::MAX),
            // Other host names would mean a foreign site is pointing at us.
            "host" => {
                let host = value.trim().rsplit_once(':').map_or(value.trim(), |h| h.0);
                local = host == "localhost" || host == "127.0.0.1";
            }
            // Pages on other sites must not be able to start matches.
            "origin" => {
                let origin = value.trim().trim_start_matches("http://");
                let host = origin.rsplit_once(':').map_or(origin, |h| h.0);
                foreign = host != "localhost" && host != "127.0.0.1";
            }
            _ => {}
        }
    }
    let response = if !local || foreign {
        fail("403 Forbidden", "only local requests are allowed")
    } else if length > MAX_BODY {
        fail("413 Payload Too Large", "request is too large")
    } else {
        reader.set_limit(MAX_BODY as u64 + 16 * 1024);
        let mut body = vec![0; length];
        reader.read_exact(&mut body)?;
        route(&method, &path, &String::from_utf8_lossy(&body), engine)
    };
    write!(
        stream,
        "HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nCache-Control: no-cache\r\n\
         X-Content-Type-Options: nosniff\r\nConnection: close\r\n\r\n",
        response.status,
        response.kind,
        response.body.len()
    )?;
    stream.write_all(&response.body)
}

fn route(method: &str, path: &str, body: &str, engine: &Engine) -> Response {
    match (method, path) {
        ("GET", "/") => ok("text/html; charset=utf-8", include_str!("../web/index.html")),
        ("GET", "/about" | "/about/" | "/about/index.html") => {
            ok("text/html; charset=utf-8", include_str!("../web/about/index.html"))
        }
        ("GET", "/cli" | "/cli/" | "/cli/index.html") => {
            ok("text/html; charset=utf-8", include_str!("../web/cli/index.html"))
        }
        ("GET", "/cli/board.png") => ok("image/png", &include_bytes!("../web/cli/board.png")[..]),
        ("GET", "/robots.txt") => ok("text/plain", include_str!("../web/robots.txt")),
        ("GET", "/sitemap.xml") => ok("application/xml", include_str!("../web/sitemap.xml")),
        ("GET", "/llms.txt") => ok("text/plain; charset=utf-8", include_str!("../web/llms.txt")),
        ("GET", "/llms-full.txt") => {
            ok("text/plain; charset=utf-8", include_str!("../web/llms-full.txt"))
        }
        ("GET", "/style.css") => ok("text/css; charset=utf-8", include_str!("../web/style.css")),
        ("GET", "/app.js") => ok("text/javascript; charset=utf-8", include_str!("../web/app.js")),
        ("GET", "/arena.js") => {
            ok("text/javascript; charset=utf-8", include_str!("../web/arena.js"))
        }
        ("POST", "/api/arena") => ok("application/json", engine.arena.state()),
        ("POST", "/api/arena/start") => match engine.arena.start(body) {
            Ok(()) => ok("application/json", "{}"),
            Err(e) => fail("400 Bad Request", &e),
        },
        ("POST", "/api/arena/stop") => {
            engine.arena.stop();
            ok("application/json", "{}")
        }
        ("GET", "/pieces.js") => {
            ok("text/javascript; charset=utf-8", include_str!("../web/pieces.js"))
        }
        ("GET", "/review.js") => {
            ok("text/javascript; charset=utf-8", include_str!("../web/review.js"))
        }
        ("GET", "/dither.js") => {
            ok("text/javascript; charset=utf-8", include_str!("../web/dither.js"))
        }
        ("GET", "/stars.js") => {
            ok("text/javascript; charset=utf-8", include_str!("../web/stars.js"))
        }
        ("GET", "/fx.js") => ok("text/javascript; charset=utf-8", include_str!("../web/fx.js")),
        ("GET", "/player.png") => ok("image/png", &include_bytes!("../web/player.png")[..]),
        // Vercel serves its analytics script; locally there is nothing to load.
        ("GET", "/_vercel/insights/script.js") => ok("text/javascript", &b""[..]),
        ("GET", "/stockfish.png") => ok("image/png", &include_bytes!("../web/stockfish.png")[..]),
        ("GET", "/reckless.png") => ok("image/png", &include_bytes!("../web/reckless.png")[..]),
        ("GET", "/lc0.png") => ok("image/png", &include_bytes!("../web/lc0.png")[..]),
        ("GET", "/viridithas.png") => ok("image/png", &include_bytes!("../web/viridithas.png")[..]),
        ("GET", "/stormphrax.png") => ok("image/png", &include_bytes!("../web/stormphrax.png")[..]),
        ("GET", "/logo.png") => ok("image/png", &include_bytes!("../web/logo.png")[..]),
        ("GET", "/galaxy.gif") => ok("image/gif", &include_bytes!("../web/galaxy.gif")[..]),
        ("GET", "/avatar.png") => ok("image/png", &include_bytes!("../web/avatar.png")[..]),
        ("GET", "/mascot.png") => ok("image/png", &include_bytes!("../web/mascot.png")[..]),
        ("GET", "/favicon.png" | "/favicon.ico") => {
            ok("image/png", &include_bytes!("../web/favicon.png")[..])
        }
        ("GET", "/ask.js") => ok("text/javascript; charset=utf-8", include_str!("../web/ask.js")),
        ("GET", "/site.webmanifest") => {
            ok("application/manifest+json", include_str!("../web/site.webmanifest"))
        }
        ("GET", "/host.js") => ok("text/javascript; charset=utf-8", "export const LOCAL = true;\n"),
        ("POST", "/api/state" | "/api/go" | "/api/eval" | "/api/second") => {
            match answer(&path["/api/".len()..], body, &engine.searcher) {
                Ok(json) => ok("application/json", json),
                Err(e) => fail("400 Bad Request", &e),
            }
        }
        _ => fail("404 Not Found", "not found"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::Evaluator;

    fn test_engine() -> Engine {
        let build = || Searcher::new(1, Evaluator::Classic);
        Engine { searcher: Mutex::new(build()), arena: Arena::new(Vec::new(), build) }
    }

    #[test]
    fn serves_about_robots_and_sitemap() {
        let engine = test_engine();
        for path in ["/about", "/about/", "/about/index.html"] {
            let resp = route("GET", path, "", &engine);
            assert_eq!(resp.status, "200 OK", "GET {path}");
            assert_eq!(resp.kind, "text/html; charset=utf-8", "GET {path}");
            assert_eq!(resp.body, include_bytes!("../web/about/index.html"));
        }

        let robots = route("GET", "/robots.txt", "", &engine);
        assert_eq!(robots.status, "200 OK");
        assert_eq!(robots.kind, "text/plain");
        assert_eq!(robots.body, include_bytes!("../web/robots.txt"));

        let sitemap = route("GET", "/sitemap.xml", "", &engine);
        assert_eq!(sitemap.status, "200 OK");
        assert_eq!(sitemap.kind, "application/xml");
        assert_eq!(sitemap.body, include_bytes!("../web/sitemap.xml"));

        let missing = route("GET", "/does-not-exist", "", &engine);
        assert_eq!(missing.status, "404 Not Found");
    }

    #[test]
    fn http_handle_serves_about_robots_and_sitemap() {
        let engine = test_engine();
        for (path, expected_type, expected_body) in [
            ("/about", "text/html; charset=utf-8", include_str!("../web/about/index.html")),
            ("/cli", "text/html; charset=utf-8", include_str!("../web/cli/index.html")),
            ("/robots.txt", "text/plain", include_str!("../web/robots.txt")),
            ("/sitemap.xml", "application/xml", include_str!("../web/sitemap.xml")),
        ] {
            let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
            let addr = listener.local_addr().unwrap();
            let client = std::thread::spawn(move || {
                let mut stream = TcpStream::connect(addr).unwrap();
                write!(stream, "GET {path} HTTP/1.1\r\nHost: localhost:{}\r\n\r\n", addr.port())
                    .unwrap();
                let mut raw = String::new();
                stream.read_to_string(&mut raw).unwrap();
                raw
            });
            let (server_stream, _) = listener.accept().unwrap();
            handle(server_stream, &engine).unwrap();
            let raw = client.join().unwrap();
            let (headers, body) = raw.split_once("\r\n\r\n").unwrap();
            assert!(headers.starts_with("HTTP/1.1 200 OK\r\n"), "GET {path}: {headers}");
            assert!(
                headers.contains(&format!("Content-Type: {expected_type}\r\n")),
                "GET {path}: {headers}"
            );
            assert_eq!(body, expected_body, "GET {path}");
        }
    }

    #[test]
    fn serves_the_home_page() {
        let engine = test_engine();
        let page = route("GET", "/", "", &engine);
        assert_eq!(page.status, "200 OK");
        assert_eq!(page.kind, "text/html; charset=utf-8");
        assert_eq!(page.body, include_bytes!("../web/index.html"));
    }

    #[test]
    fn serves_static_files_with_their_content_types() {
        let engine = test_engine();
        for (path, kind) in [
            ("/style.css", "text/css; charset=utf-8"),
            ("/app.js", "text/javascript; charset=utf-8"),
            ("/stars.js", "text/javascript; charset=utf-8"),
            ("/llms.txt", "text/plain; charset=utf-8"),
            ("/llms-full.txt", "text/plain; charset=utf-8"),
            ("/logo.png", "image/png"),
            ("/site.webmanifest", "application/manifest+json"),
        ] {
            let file = route("GET", path, "", &engine);
            assert_eq!(file.status, "200 OK", "{path}");
            assert_eq!(file.kind, kind, "{path}");
            assert!(!file.body.is_empty(), "{path}");
        }
    }

    #[test]
    fn arena_returns_the_idle_match_as_json() {
        let engine = test_engine();
        let response = route("POST", "/api/arena", "", &engine);
        assert_eq!(response.status, "200 OK");
        assert_eq!(response.kind, "application/json");
        let body = String::from_utf8(response.body).unwrap();
        assert_eq!(body, engine.arena.state());
        assert!(body.contains(r#""running":false"#));
        assert!(body.contains(r#""opponents":[]"#));
    }

    #[test]
    fn handle_accepts_a_local_origin_and_refuses_a_foreign_one() {
        let engine = test_engine();
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let address = listener.local_addr().unwrap();
        for (origin, status) in [
            (format!("http://{address}"), "200 OK"),
            ("https://example.org".to_owned(), "403 Forbidden"),
        ] {
            let mut client = TcpStream::connect(address).unwrap();
            client.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            let (server, _) = listener.accept().unwrap();
            write!(
                client,
                "POST /api/arena HTTP/1.1\r\nHost: {address}\r\nOrigin: {origin}\r\nContent-Length: 0\r\n\r\n"
            )
            .unwrap();
            handle(server, &engine).unwrap();
            let mut line = String::new();
            BufReader::new(client).read_line(&mut line).unwrap();
            assert_eq!(line, format!("HTTP/1.1 {status}\r\n"), "{origin}");
        }
    }
}
