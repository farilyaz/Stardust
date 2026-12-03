//! Small local web server for playing against Stardust in a browser.
//!
//! The page sends the whole game with every request, so the server keeps no
//! state. Requests are plain text: start FEN, moves in UCI, then the
//! engine's remaining clock in milliseconds (0 for none).
use crate::arena::Arena;
use crate::board::Board;
use crate::game;
use crate::search::{mate_in, Limits, Searcher};
use crate::types::*;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, TcpListener, TcpStream};
use std::sync::Mutex;
use std::time::Duration;

const MAX_BODY: usize = 64 * 1024;
/// Thinking time per move without a clock.
const MOVE_MS: u64 = 2500;
const MAX_MOVES: usize = 2000;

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
    let body = format!("{{\"error\":{}}}", quote(message));
    Response { status, kind: "application/json", body: body.into() }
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
        ("GET", "/player.jpg") => ok("image/jpeg", &include_bytes!("../web/player.jpg")[..]),
        ("GET", "/stockfish.png") => ok("image/png", &include_bytes!("../web/stockfish.png")[..]),
        ("GET", "/mascot.png" | "/favicon.ico") => {
            ok("image/png", &include_bytes!("../web/mascot.png")[..])
        }
        ("POST", "/api/state" | "/api/go" | "/api/eval" | "/api/second") => match Game::parse(body)
        {
            Err(e) => fail("400 Bad Request", &e),
            Ok(g) => ok(
                "application/json",
                match path {
                    "/api/state" => g.state(),
                    "/api/go" => g.go(engine),
                    "/api/second" => g.second(engine),
                    _ => g.eval(engine),
                },
            ),
        },
        _ => fail("404 Not Found", "not found"),
    }
}

struct Game {
    board: Board,
    keys: Vec<u64>,
    fens: Vec<String>,
    sans: Vec<String>,
    /// Whether each move left material to be taken.
    sacs: Vec<bool>,
    clock_ms: u64,
}

impl Game {
    fn parse(body: &str) -> Result<Self, String> {
        let mut lines = body.lines();
        let mut board = Board::from_fen(lines.next().unwrap_or(""))?;
        let (mut keys, mut fens) = (Vec::new(), vec![board.fen()]);
        let (mut sans, mut sacs) = (Vec::new(), Vec::new());
        for uci in lines.next().unwrap_or("").split_whitespace() {
            if keys.len() >= MAX_MOVES {
                return Err("game is too long".into());
            }
            let m = board.parse_uci(uci).ok_or(format!("illegal move {uci}"))?;
            sans.push(game::san(&board, m));
            keys.push(board.hash);
            let taken = if m.is_capture() { board.kind_at(m.to()).map_or(0, worth) } else { 0 };
            board.make_move(m);
            sacs.push(offers_piece(&board, taken));
            fens.push(board.fen());
        }
        let clock_ms = lines.next().unwrap_or("").trim().parse().unwrap_or(0);
        Ok(Game { board, keys, fens, sans, sacs, clock_ms })
    }

    fn over(&self) -> bool {
        game::status(&self.board, &self.keys) != "playing"
    }

    fn state(&self) -> String {
        let b = &self.board;
        let legal: Vec<String> =
            b.legal_moves().iter().map(|m| quote(&m.uci(b.chess960))).collect();
        let legal = if self.over() { String::new() } else { legal.join(",") };
        format!(
            "{{\"fens\":[{}],\"sans\":[{}],\"sacs\":[{}],\"turn\":\"{}\",\"check\":{},\"status\":\"{}\",\"legal\":[{legal}]}}",
            self.fens.iter().map(|f| quote(f)).collect::<Vec<_>>().join(","),
            self.sans.iter().map(|s| quote(s)).collect::<Vec<_>>().join(","),
            self.sacs.iter().map(|s| s.to_string()).collect::<Vec<_>>().join(","),
            if b.stm == Color::White { "w" } else { "b" },
            b.in_check(),
            game::status(b, &self.keys),
        )
    }

    fn report(&self, r: crate::search::Report) -> String {
        let sign = if self.board.stm == Color::White { 1 } else { -1 };
        let mate = mate_in(r.score).map_or("null".to_string(), |n| (n * sign).to_string());
        format!(
            "{{\"move\":{},\"san\":{},\"score\":{},\"mate\":{mate},\"depth\":{}}}",
            quote(&r.best.uci(self.board.chess960)),
            quote(&game::san(&self.board, r.best)),
            r.score * sign,
            r.depth
        )
    }

    fn go(&self, engine: &Engine) -> String {
        if self.over() {
            return "{\"move\":null}".into();
        }
        let ms = match self.clock_ms {
            0 => MOVE_MS,
            left => MOVE_MS.min(left / 30),
        };
        let mut s = engine.searcher.lock().unwrap();
        self.report(s.search(&self.board, &self.keys, Limits::movetime(ms), |_| {}))
    }

    /// Rough score of the best alternative to the engine's favourite move.
    fn second(&self, engine: &Engine) -> String {
        let mut s = engine.searcher.lock().unwrap();
        let best = s.search(&self.board, &self.keys, Limits::movetime(100), |_| {}).best;
        let mut keys = self.keys.clone();
        keys.push(self.board.hash);
        let sign = if self.board.stm == Color::White { 1 } else { -1 };
        let mut top: Option<i32> = None;
        for &m in self.board.legal_moves().iter().filter(|&&m| m != best) {
            let mut next = self.board;
            next.make_move(m);
            // A move that ends the game is scored without searching.
            let score = match game::status(&next, &keys) {
                "playing" => -s.search(&next, &keys, Limits::movetime(20), |_| {}).score,
                "checkmate" => 30_000,
                _ => 0,
            };
            top = Some(top.map_or(score, |t| t.max(score)));
        }
        format!("{{\"score\":{}}}", top.map_or("null".into(), |t| (t * sign).to_string()))
    }

    fn eval(&self, engine: &Engine) -> String {
        if self.over() {
            return "{\"move\":null}".into();
        }
        let mut s = engine.searcher.lock().unwrap();
        self.report(s.search(&self.board, &self.keys, Limits::movetime(200), |_| {}))
    }
}

fn worth(kind: Kind) -> i32 {
    [100, 320, 330, 500, 950, 0][kind.idx()]
}

/// Can the side to move win a piece, beyond the `taken` it has just lost?
fn offers_piece(board: &Board, taken: i32) -> bool {
    board.legal_moves().iter().any(|&m| {
        m.is_capture()
            && board.kind_at(m.to()).is_some_and(|k| k != Kind::Pawn)
            && board.see_ge(m, taken + 180)
    })
}

pub fn quote(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' | '\\' => out.extend(['\\', c]),
            c if c.is_control() => out.push(' '),
            c => out.push(c),
        }
    }
    out + "\""
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::START_FEN;

    #[test]
    fn spots_sacrifices() {
        // The Greek gift, then an even trade of knights.
        let fen = "rnbq1rk1/pppn1ppp/4p3/3pP3/1b1P4/2NB1N2/PPP2PPP/R1BQK2R w KQ - 0 1";
        assert_eq!(Game::parse(&format!("{fen}\nd3h7")).unwrap().sacs, [true]);
        let fen = "4k3/8/5p2/4n3/8/5N2/8/4K3 w - - 0 1";
        assert_eq!(Game::parse(&format!("{fen}\nf3e5")).unwrap().sacs, [false]);
    }

    #[test]
    fn describes_games() {
        let g = Game::parse(&format!("{START_FEN}\nf2f3 e7e5 g2g4 d8h4\n")).unwrap();
        let s = g.state();
        assert!(s.contains("\"status\":\"checkmate\"") && s.contains("Qh4#"));
        assert!(Game::parse(&format!("{START_FEN}\ne2e5")).is_err());
        assert!(Game::parse("").is_err());
    }
}
