//! What the website asks the engine, whether a server or the browser runs it.
//!
//! Every request holds the whole game, so nothing is remembered in between.
//! It is plain text: start FEN, moves in UCI, then the engine's remaining
//! clock in milliseconds (0 for none). Answers are JSON.
use crate::board::Board;
use crate::game;
use crate::search::{mate_in, Limits, Searcher};
use crate::types::*;
use std::sync::Mutex;

/// Thinking time per move without a clock.
const MOVE_MS: u64 = 2500;
const MAX_MOVES: usize = 2000;

/// Answers `state`, `go`, `eval` or `second` for the game in `body`.
pub fn answer(question: &str, body: &str, engine: &Mutex<Searcher>) -> Result<String, String> {
    let g = Game::parse(body)?;
    Ok(match question {
        "state" => g.state(),
        "go" => g.go(engine),
        "second" => g.second(engine),
        "eval" => g.eval(engine),
        _ => return Err(format!("unknown question {question}")),
    })
}

/// An error as JSON.
pub fn error(message: &str) -> String {
    format!("{{\"error\":{}}}", quote(message))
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
            sacs.push(offers_piece(&board, m.to(), taken));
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

    fn go(&self, engine: &Mutex<Searcher>) -> String {
        if self.over() {
            return "{\"move\":null}".into();
        }
        let ms = match self.clock_ms {
            0 => MOVE_MS,
            left => MOVE_MS.min(left / 30),
        };
        let mut s = engine.lock().unwrap();
        self.report(s.search(&self.board, &self.keys, Limits::movetime(ms), |_| {}))
    }

    /// Rough score of the best alternative to the engine's favourite move.
    fn second(&self, engine: &Mutex<Searcher>) -> String {
        let mut s = engine.lock().unwrap();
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

    fn eval(&self, engine: &Mutex<Searcher>) -> String {
        if self.over() {
            return "{\"move\":null}".into();
        }
        let mut s = engine.lock().unwrap();
        self.report(s.search(&self.board, &self.keys, Limits::movetime(200), |_| {}))
    }
}

fn worth(kind: Kind) -> i32 {
    [100, 320, 330, 500, 950, 0][kind.idx()]
}

/// Can the side to move win a piece, beyond the `taken` it has just lost?
fn offers_piece(board: &Board, to: Square, taken: i32) -> bool {
    // Only the piece that just moved counts: a piece already loose elsewhere
    // is not a sacrifice, and a king can never be offered.
    if board.kind_at(to).is_none_or(|k| k == Kind::Pawn || k == Kind::King) {
        return false;
    }
    board
        .legal_moves()
        .iter()
        .any(|&m| m.is_capture() && m.to() == to && board.see_ge(m, taken + 180))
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
        // A king move while a rook already hangs elsewhere offers nothing.
        let fen = "6k1/8/8/8/8/8/4r3/K3Q3 b - - 0 1";
        assert_eq!(Game::parse(&format!("{fen}\ng8h7")).unwrap().sacs, [false]);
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
