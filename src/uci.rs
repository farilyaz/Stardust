//! UCI protocol front end.
use crate::board::Board;
use crate::eval::Evaluator;
use crate::movegen::perft;
use crate::nnue::Network;
use crate::pruning::Pruning;
use crate::search::{mate_in, Limits, Report, Searcher, DEFAULT_MOVE_OVERHEAD_MS};
use crate::types::{Color, Move};
use std::io::{BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

pub fn score_string(score: i32) -> String {
    match mate_in(score) {
        Some(n) => format!("mate {n}"),
        None => format!("cp {score}"),
    }
}

/// One search report as a UCI info line; `multipv` adds the line's rank.
pub(crate) fn info_line(r: &Report, chess960: bool, multipv: bool) -> String {
    let ms = r.time.as_millis().max(1) as u64;
    let pv: Vec<String> = r.pv.iter().map(|m| m.uci(chess960)).collect();
    let rank = if multipv { format!(" multipv {}", r.multipv) } else { String::new() };
    format!(
        "info depth {} seldepth {}{rank} score {} nodes {} nps {} hashfull {} time {ms} pv {}",
        r.depth,
        r.seldepth,
        score_string(r.score),
        r.nodes,
        r.nodes * 1000 / ms,
        r.hashfull,
        pv.join(" ")
    )
}

/// Prints without panicking if the GUI has closed the pipe.
pub(crate) fn say(line: &str) {
    let mut out = std::io::stdout().lock();
    let _ = writeln!(out, "{line}");
    let _ = out.flush();
}

/// The words that can follow `go`; `searchmoves` takes every move up to the next one.
const GO_WORDS: [&str; 12] = [
    "searchmoves",
    "ponder",
    "wtime",
    "btime",
    "winc",
    "binc",
    "movestogo",
    "depth",
    "nodes",
    "mate",
    "movetime",
    "infinite",
];

/// The number after `name` in a `go` command. Some programs send fractions, and a clock that
/// cannot be read must not become a search without end: fractions are cut, anything below
/// zero is zero, and anything huge is a day (or as many positions).
pub(crate) fn number(words: &[&str], name: &str) -> Option<u64> {
    let text = words.get(words.iter().position(|w| *w == name)? + 1)?;
    let n = text.parse::<f64>().ok().filter(|n| !n.is_nan())?;
    let most = if name == "nodes" { 1e15 } else { 86_400_000.0 };
    Some(n.clamp(0.0, most) as u64)
}

/// The legal moves listed after `searchmoves` in a `go` command. Illegal or
/// unreadable moves are skipped, so an empty result means "all moves".
fn search_moves(board: &Board, words: &[&str]) -> Vec<Move> {
    let Some(start) = words.iter().position(|w| *w == "searchmoves") else { return Vec::new() };
    let mut moves = Vec::new();
    for w in words[start + 1..].iter().take_while(|w| !GO_WORDS.contains(w)) {
        match board.parse_uci(w) {
            Some(m) if !moves.contains(&m) => moves.push(m),
            Some(_) => {}
            None => say(&format!("info string ignoring searchmoves entry {w}")),
        }
    }
    moves
}

struct Uci {
    board: Board,
    keys: Vec<u64>,
    chess960: bool,
    move_overhead: u64,
    searcher: Arc<Mutex<Searcher>>,
    stop: Arc<AtomicBool>,
    ponder: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

pub fn run() {
    let searcher = Searcher::new(256, Evaluator::builtin());
    let mut uci = Uci {
        board: Board::startpos(),
        keys: Vec::new(),
        chess960: false,
        move_overhead: DEFAULT_MOVE_OVERHEAD_MS,
        stop: searcher.stop.clone(),
        ponder: searcher.ponder.clone(),
        searcher: Arc::new(Mutex::new(searcher)),
        worker: None,
    };
    for line in std::io::stdin().lock().lines() {
        let line = match line {
            Ok(line) => line,
            // Not readable as text, such as a file name in another encoding: skip it.
            Err(e) if e.kind() == std::io::ErrorKind::InvalidData => continue,
            Err(_) => break,
        };
        let words: Vec<&str> = line.split_whitespace().collect();
        match words.first().copied().unwrap_or("") {
            "uci" => {
                say(concat!("id name ", env!("ENGINE_NAME")));
                say("id author farilyaz");
                say("option name Hash type spin default 256 min 1 max 65536");
                say("option name Threads type spin default 1 min 1 max 256");
                say("option name MultiPV type spin default 1 min 1 max 256");
                say("option name Move Overhead type spin default 30 min 0 max 5000");
                say("option name Ponder type check default false");
                say("option name UCI_Chess960 type check default false");
                say("option name EvalFile type string default <empty>");
                say("option name PruningFile type string default <empty>");
                say("option name Knobs type string default <empty>");
                say("option name Careful type check default false");
                say("option name SyzygyPath type string default <empty>");
                say("option name Clear Hash type button");
                say("uciok");
            }
            "isready" => say("readyok"),
            "ucinewgame" => {
                uci.halt();
                uci.searcher.lock().unwrap().clear();
            }
            "setoption" => uci.set_option(&line),
            "position" => {
                uci.halt();
                if let Err(e) = uci.position(&words[1..]) {
                    say(&format!("info string {e}"));
                }
            }
            "go" => uci.go(&words[1..]),
            "stop" => uci.halt(),
            // The expected move was played: keep searching, on our own clock now.
            "ponderhit" => uci.ponder.store(false, Ordering::Relaxed),
            "d" => say(&uci.board.fen()),
            "quit" => break,
            _ => {}
        }
    }
    uci.halt();
}

impl Uci {
    fn halt(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
    }

    fn set_option(&mut self, line: &str) {
        self.halt();
        let Some(rest) = line.trim().strip_prefix("setoption name ") else { return };
        let (name, value) = rest.split_once(" value ").unwrap_or((rest, ""));
        let value = value.trim();
        let unset = value.is_empty() || value == "<empty>";
        let mut s = self.searcher.lock().unwrap();
        let name = name.trim().to_ascii_lowercase();
        let result = match name.as_str() {
            "hash" => value.parse().map_err(|_| "bad hash size".to_string()).map(|mb: usize| {
                s.set_hash(mb.clamp(1, 65_536));
            }),
            "threads" => value
                .parse()
                .map_err(|_| "bad thread count".to_string())
                .map(|n: usize| s.set_threads(n.clamp(1, 256))),
            "multipv" => value
                .parse::<usize>()
                .map(|n| s.multipv = n.clamp(1, 256))
                .map_err(|_| format!("MultiPV takes a number, not {value}")),
            "move overhead" => match value.parse::<u64>() {
                Ok(ms) => {
                    self.move_overhead = ms.min(5000);
                    Ok(())
                }
                Err(_) => Err("bad move overhead".to_string()),
            },
            // The GUI decides when to ponder; nothing to change here.
            "ponder" => Ok(()),
            "clear hash" => {
                s.clear();
                Ok(())
            }
            "uci_chess960" => {
                self.chess960 = value == "true";
                Ok(())
            }
            "evalfile" if unset => {
                s.evaluator = Evaluator::builtin();
                Ok(())
            }
            "evalfile" if value == "classic" => {
                s.evaluator = Evaluator::Classic;
                Ok(())
            }
            "evalfile" => Network::load(value).map(|n| s.evaluator = Evaluator::Nnue(Arc::new(n))),
            "knobs" => crate::knobs::Knobs::builtin()
                .with(if unset { "" } else { value })
                .map(|k| s.knobs = k.keep()),
            "careful" => value
                .parse()
                .map(|on| s.careful = on)
                .map_err(|_| format!("Careful takes true or false, not {value}")),
            "pruningfile" => match value {
                _ if unset => Ok(Pruning::builtin()),
                "rules" => Ok(Pruning::RULES),
                path => Pruning::load(path),
            }
            .map(|p| s.pruning = p),
            "syzygypath" => crate::syzygy::init(if unset { "" } else { value }).map(|n| {
                if n > 0 {
                    say(&format!("info string tablebases loaded, up to {n} pieces"));
                }
            }),
            _ => Err(format!("unknown option {name}")),
        };
        // Results found with another network or other rules no longer hold; the rest stays.
        if ["evalfile", "pruningfile", "careful", "syzygypath"].contains(&name.as_str()) {
            s.tt.clear();
        }
        if let Err(e) = result {
            say(&format!("info string error: {e}"));
        }
    }

    fn position(&mut self, words: &[&str]) -> Result<(), String> {
        let split = words.iter().position(|w| *w == "moves").unwrap_or(words.len());
        let mut board = match words.first() {
            Some(&"startpos") => Board::startpos(),
            Some(&"fen") => Board::from_fen(&words[1..split].join(" "))?,
            _ => return Err("expected startpos or fen".into()),
        };
        board.chess960 |= self.chess960;
        let mut keys = Vec::new();
        for w in words.iter().skip(split + 1) {
            let m = board.parse_uci(w).ok_or(format!("illegal move {w}"))?;
            keys.push(board.hash);
            board.make_move(m);
        }
        (self.board, self.keys) = (board, keys);
        Ok(())
    }

    fn perft(&self, args: &[&str]) {
        // Match the upper bound for go depth. An invalid count must not start a search.
        let depth = match args {
            [value] => value.parse::<u32>().ok(),
            _ => None,
        };
        let Some(depth @ 0..=100) = depth else {
            say("info string error: expected go perft <depth> with depth from 0 to 100");
            return;
        };
        if depth == 0 {
            say("Nodes searched: 1");
            return;
        }
        let mut total = 0;
        for &m in self.board.legal_moves().iter() {
            let mut next = self.board;
            next.make_move(m);
            let count = perft(&next, depth - 1);
            say(&format!("{}: {count}", m.uci(self.board.chess960)));
            total += count;
        }
        say(&format!("Nodes searched: {total}"));
    }

    fn go(&mut self, words: &[&str]) {
        self.halt();
        if let Some(args) = words.strip_prefix(&["perft"]) {
            self.perft(args);
            return;
        }
        let get = |name: &str| number(words, name);
        let (time, inc) = match self.board.stm {
            Color::White => (get("wtime"), get("winc")),
            Color::Black => (get("btime"), get("binc")),
        };
        let mut limits = match (get("movetime"), time) {
            (Some(ms), _) => {
                let t = Some(Duration::from_millis(ms.saturating_sub(5).max(1)));
                Limits { soft: None, hard: t, ..Default::default() }
            }
            (None, Some(t)) => Limits::clock(
                t,
                inc.unwrap_or(0),
                get("movestogo").filter(|&n| n > 0),
                self.move_overhead,
            ),
            _ => Limits::default(),
        };
        limits.depth = get("depth").map(|d| d.min(100) as i32);
        limits.nodes = get("nodes");
        limits.mate = get("mate").filter(|&n| n > 0).map(|n| n.min(500) as i32);
        limits.searchmoves = search_moves(&self.board, words);
        let infinite = words.contains(&"infinite");
        let ponder = self.ponder.clone();
        ponder.store(words.contains(&"ponder"), Ordering::Relaxed);
        let (board, keys) = (self.board, self.keys.clone());
        let (searcher, stop) = (self.searcher.clone(), self.stop.clone());
        stop.store(false, Ordering::Relaxed);
        self.worker = Some(std::thread::spawn(move || {
            let mut s = searcher.lock().unwrap();
            let multipv = s.multipv > 1;
            let r = s.search(&board, &keys, limits, |r| {
                say(&info_line(r, board.chess960, multipv));
            });
            // A finished search waits for stop, or for ponderhit when pondering.
            while (infinite || ponder.load(Ordering::Relaxed)) && !stop.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(2));
            }
            let reply = match r.pv.get(1) {
                Some(m) => format!(" ponder {}", m.uci(board.chess960)),
                None => String::new(),
            };
            say(&format!("bestmove {}{reply}", r.best.uci(board.chess960)));
        }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_searchmoves_up_to_the_next_go_word() {
        let board = Board::startpos();
        let words = ["wtime", "1000", "searchmoves", "e2e4", "d2d4", "e2e4", "depth", "5"];
        let moves = search_moves(&board, &words);
        let expected: Vec<_> =
            ["e2e4", "d2d4"].iter().map(|m| board.parse_uci(m).unwrap()).collect();
        assert_eq!(moves, expected);
    }

    #[test]
    fn reads_every_clock() {
        let read = |text: &str| number(&["wtime", text], "wtime");
        assert_eq!(read("1500"), Some(1500));
        assert_eq!(read("1500.75"), Some(1500));
        assert_eq!(read("-20"), Some(0));
        assert_eq!(read("99999999999999999999"), Some(86_400_000));
        assert_eq!((read("soon"), number(&["wtime"], "wtime")), (None, None));
    }

    #[test]
    fn skips_illegal_searchmoves() {
        let board = Board::startpos();
        let moves = search_moves(&board, &["searchmoves", "e2e5", "g1f3"]);
        assert_eq!(moves, vec![board.parse_uci("g1f3").unwrap()]);
        assert!(search_moves(&board, &["depth", "3"]).is_empty());
    }
}
