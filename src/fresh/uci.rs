//! The fresh engine in chess programs: as much of UCI as playing games takes.
use super::search::{Engine, Limits, Report};
use super::state::State;
use crate::board::Board;
use crate::eval::Evaluator;
use crate::nnue::Network;
use crate::types::Color;
use crate::uci::{info_line, number, say};
use std::io::BufRead;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub fn run(evaluator: Evaluator) -> Result<(), String> {
    let Evaluator::Nnue(net) = evaluator else { return Err("needs a network".into()) };
    let engine = Arc::new(Mutex::new(Engine::new(net, 64)));
    let stop = engine.lock().unwrap().stop.clone();
    let (mut board, mut keys) = (Board::startpos(), Vec::new());
    let mut thinking = None;
    for line in std::io::stdin().lock().lines() {
        let line = line.map_err(|e| e.to_string())?;
        let words: Vec<&str> = line.split_whitespace().collect();
        let Some((&first, rest)) = words.split_first() else { continue };
        if !matches!(first, "isready" | "uci") {
            halt(&stop, &mut thinking);
        }
        match first {
            "uci" => {
                say(concat!("id name Starbreaker fresh ", env!("CARGO_PKG_VERSION")));
                say("id author Farzeen Ilyas");
                say("option name Hash type spin default 64 min 1 max 65536");
                say("option name EvalFile type string default");
                say("uciok");
            }
            "isready" => say("readyok"),
            "ucinewgame" => engine.lock().unwrap().clear(),
            "setoption" => {
                if let Err(e) = option(&engine, rest) {
                    say(&format!("info string error: {e}"));
                }
            }
            "position" => match position(rest) {
                Ok(new) => (board, keys) = new,
                Err(e) => say(&format!("info string error: {e}")),
            },
            "go" => {
                let limits = limits(&board, rest);
                let (engine, keys) = (engine.clone(), keys.clone());
                thinking = Some(std::thread::spawn(move || {
                    let show = |r: &Report| {
                        let r = crate::search::Report {
                            best: r.best,
                            score: r.score,
                            depth: r.depth,
                            seldepth: r.seldepth,
                            nodes: r.nodes,
                            time: r.time,
                            pv: r.pv.clone(),
                            hashfull: r.hashfull,
                            multipv: 1,
                        };
                        say(&info_line(&r, false, false));
                    };
                    let r = engine.lock().unwrap().search(&State::new(&board), &keys, limits, show);
                    say(&format!("bestmove {}", r.best.uci(false)));
                }));
            }
            "quit" => break,
            _ => {}
        }
    }
    halt(&stop, &mut thinking);
    Ok(())
}

fn halt(stop: &AtomicBool, thinking: &mut Option<std::thread::JoinHandle<()>>) {
    if let Some(t) = thinking.take() {
        stop.store(true, Ordering::Relaxed);
        let _ = t.join();
        stop.store(false, Ordering::Relaxed);
    }
}

fn option(engine: &Mutex<Engine>, words: &[&str]) -> Result<(), String> {
    let split = words.iter().position(|w| *w == "value").ok_or("expected a value")?;
    let (name, value) = (words[1..split].join(" "), words[split + 1..].join(" "));
    let mut e = engine.lock().unwrap();
    match name.as_str() {
        "Hash" => e.resize(value.parse().map_err(|_| "bad size")?),
        "EvalFile" => {
            let stop = e.stop.clone();
            *e = Engine::new(Arc::new(Network::load(&value)?), 64);
            e.stop = stop;
        }
        "Settings" => e.settings = e.settings.clone().with(&value)?,
        _ => {}
    }
    Ok(())
}

fn position(words: &[&str]) -> Result<(Board, Vec<u64>), String> {
    let split = words.iter().position(|w| *w == "moves").unwrap_or(words.len());
    let mut board = match words.first() {
        Some(&"startpos") => Board::startpos(),
        Some(&"fen") => Board::from_fen(&words[1..split].join(" "))?,
        _ => return Err("expected startpos or fen".into()),
    };
    let mut keys = Vec::new();
    for w in words.iter().skip(split + 1) {
        let m = board.parse_uci(w).ok_or(format!("illegal move {w}"))?;
        keys.push(State::new(&board).key);
        board.make_move(m);
    }
    Ok((board, keys))
}

fn limits(board: &Board, words: &[&str]) -> Limits {
    let get = |name: &str| number(words, name);
    let (time, more) = match board.stm {
        Color::White => (get("wtime"), get("winc")),
        Color::Black => (get("btime"), get("binc")),
    };
    let (soft, hard) = match (get("movetime"), time) {
        (Some(ms), _) => (None, Some(Duration::from_millis(ms.saturating_sub(5).max(1)))),
        (None, Some(t)) => {
            let to_go = get("movestogo").filter(|&n| n > 0);
            let overhead = crate::search::DEFAULT_MOVE_OVERHEAD_MS;
            let plan = crate::search::Limits::clock(t, more.unwrap_or(0), to_go, overhead);
            (plan.soft, plan.hard)
        }
        _ => (None, None),
    };
    let depth = get("depth").map(|d| d.clamp(1, 100) as i32);
    Limits { nodes: get("nodes"), depth, soft, hard, ..Default::default() }
}
