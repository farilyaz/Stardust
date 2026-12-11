//! UCI protocol front end.
use crate::board::Board;
use crate::controller::Controller;
use crate::eval::Evaluator;
use crate::nnue::Network;
use crate::pruning::Pruning;
use crate::search::{mate_in, Limits, Report, Searcher};
use crate::types::Color;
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

fn info_line(r: &Report, chess960: bool) -> String {
    let ms = r.time.as_millis().max(1) as u64;
    let pv: Vec<String> = r.pv.iter().map(|m| m.uci(chess960)).collect();
    format!(
        "info depth {} seldepth {} score {} nodes {} nps {} hashfull {} time {ms} pv {}",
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
fn say(line: &str) {
    let mut out = std::io::stdout().lock();
    let _ = writeln!(out, "{line}");
    let _ = out.flush();
}

struct Uci {
    board: Board,
    keys: Vec<u64>,
    chess960: bool,
    searcher: Arc<Mutex<Searcher>>,
    stop: Arc<AtomicBool>,
    ponder: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

pub fn run() {
    let searcher = Searcher::new(64, Evaluator::builtin());
    let mut uci = Uci {
        board: Board::startpos(),
        keys: Vec::new(),
        chess960: false,
        stop: searcher.stop.clone(),
        ponder: searcher.ponder.clone(),
        searcher: Arc::new(Mutex::new(searcher)),
        worker: None,
    };
    for line in std::io::stdin().lock().lines() {
        let Ok(line) = line else { break };
        let words: Vec<&str> = line.split_whitespace().collect();
        match words.first().copied().unwrap_or("") {
            "uci" => {
                say(concat!("id name Stardust ", env!("CARGO_PKG_VERSION")));
                say("id author farilyaz");
                say("option name Hash type spin default 64 min 1 max 65536");
                say("option name Threads type spin default 1 min 1 max 256");
                say("option name Ponder type check default false");
                say("option name UCI_Chess960 type check default false");
                say("option name EvalFile type string default <empty>");
                say("option name ControllerFile type string default <empty>");
                say("option name RankerFile type string default <empty>");
                say("option name RankerDepth type check default false");
                say("option name RootCulling type check default false");
                say("option name PruningFile type string default <empty>");
                say("option name SyzygyPath type string default <empty>");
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
        let result = match name.trim().to_ascii_lowercase().as_str() {
            "hash" => value.parse().map_err(|_| "bad hash size".to_string()).map(|mb: usize| {
                s.set_hash(mb.clamp(1, 65_536));
            }),
            "threads" => value
                .parse()
                .map_err(|_| "bad thread count".to_string())
                .map(|n: usize| s.set_threads(n.clamp(1, 256))),
            // The GUI decides when to ponder; nothing to change here.
            "ponder" => Ok(()),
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
            "pruningfile" => match value {
                _ if unset => Ok(Pruning::builtin()),
                "rules" => Ok(Pruning::RULES),
                path => Pruning::load(path),
            }
            .map(|p| s.pruning = p),
            "controllerfile" if unset => {
                s.controller = None;
                Ok(())
            }
            "rankerfile" if unset => {
                s.ranker = None;
                Ok(())
            }
            "rankerfile" => {
                crate::ranker::Ranker::load(value).map(|r| s.ranker = Some(Arc::new(r)))
            }
            // Set after RankerFile: a newly loaded ranker starts without it.
            "rankerdepth" => {
                if let Some(r) = &mut s.ranker {
                    Arc::make_mut(r).log_depth = value == "true";
                }
                Ok(())
            }
            "rootculling" => {
                s.cull = value == "true";
                Ok(())
            }
            "controllerfile" => Controller::load(value).map(|c| s.controller = Some(Arc::new(c))),
            "syzygypath" => crate::syzygy::init(if unset { "" } else { value }).map(|n| {
                if n > 0 {
                    say(&format!("info string tablebases loaded, up to {n} pieces"));
                }
            }),
            _ => Err(format!("unknown option {name}")),
        };
        s.tt.clear();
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

    fn go(&mut self, words: &[&str]) {
        self.halt();
        let get = |name: &str| -> Option<u64> {
            let i = words.iter().position(|w| *w == name)?;
            words.get(i + 1)?.parse::<i64>().ok().map(|v| v.max(0) as u64)
        };
        let (time, inc) = match self.board.stm {
            Color::White => (get("wtime"), get("winc")),
            Color::Black => (get("btime"), get("binc")),
        };
        let mut limits = match (get("movetime"), time) {
            (Some(ms), _) => {
                let t = Some(Duration::from_millis(ms.saturating_sub(5).max(1)));
                Limits { soft: None, hard: t, ..Default::default() }
            }
            (None, Some(t)) => Limits::clock(t, inc.unwrap_or(0), get("movestogo")),
            _ => Limits::default(),
        };
        limits.depth = get("depth").map(|d| d.min(100) as i32);
        limits.nodes = get("nodes");
        let infinite = words.contains(&"infinite");
        let ponder = self.ponder.clone();
        ponder.store(words.contains(&"ponder"), Ordering::Relaxed);
        let (board, keys) = (self.board, self.keys.clone());
        let (searcher, stop) = (self.searcher.clone(), self.stop.clone());
        stop.store(false, Ordering::Relaxed);
        self.worker = Some(std::thread::spawn(move || {
            let mut s = searcher.lock().unwrap();
            let r = s.search(&board, &keys, limits, |r| say(&info_line(r, board.chess960)));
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
