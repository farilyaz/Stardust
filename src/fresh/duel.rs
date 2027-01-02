//! Matches between the fresh engine and the first one, and its fixed measurement.
use super::search::{Engine, Limits, Settings};
use super::state::State;
use crate::board::Board;
use crate::eval::Evaluator;
use crate::search::Searcher;
use crate::selfplay::{finished, DataOptions};
use crate::types::{Color, Rng};
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// A player of a match.
enum Player {
    Fresh(Box<Engine>),
    First(Box<Searcher>),
}

impl Player {
    fn clear(&mut self) {
        match self {
            Player::Fresh(e) => e.clear(),
            Player::First(s) => s.clear(),
        }
    }
    fn think(
        &mut self,
        board: &Board,
        keys: &[u64],
        (nodes, ms): (u64, u64),
    ) -> (crate::types::Move, i32) {
        let time = (ms > 0).then(|| std::time::Duration::from_millis(ms));
        let nodes = (ms == 0).then_some(nodes);
        match self {
            Player::Fresh(e) => {
                let limits = Limits { nodes, hard: time, ..Default::default() };
                let r = e.search(&State::new(board), keys, limits, |_| {});
                (r.best, r.score)
            }
            Player::First(s) => {
                let limits = crate::search::Limits { nodes, hard: time, ..Default::default() };
                let r = s.search(board, keys, limits, |_| {});
                (r.best, r.score)
            }
        }
    }
}

fn game(mut board: Board, players: [&mut Player; 2], limit: (u64, u64)) -> f32 {
    let [white, black] = players;
    let (mut won, mut level) = (0i32, 0);
    let mut keys = [Vec::new(), Vec::new()];
    loop {
        if let Some(result) = finished(&board, &keys[0], keys[0].len()) {
            return result;
        }
        let white_moves = board.stm == Color::White;
        let p = if white_moves { &mut *white } else { &mut *black };
        let own = matches!(p, Player::Fresh(_)) as usize;
        let (best, score) = p.think(&board, &keys[own], limit);
        // The same early endings as in every other match of ours.
        let score = if white_moves { score } else { -score };
        won = match score {
            s if s > 700 => 1.max(won + 1),
            s if s < -700 => (-1).min(won - 1),
            _ => 0,
        };
        level = if score.abs() <= 8 { level + 1 } else { 0 };
        if won.abs() >= 4 {
            return if won > 0 { 1.0 } else { 0.0 };
        }
        if level >= 20 && keys[0].len() >= 80 {
            return 0.5;
        }
        keys[0].push(board.hash);
        keys[1].push(State::new(&board).key);
        board.make_move(best);
    }
}

/// Plays the fresh engine with settings `ours` against the first engine, or against itself with
/// settings `theirs`, at `o.nodes` a move, or `ms` milliseconds if not 0. A line a pair: points out of 2 for `ours`.
pub fn duel(
    o: &DataOptions,
    book: &[Board],
    ours: &str,
    theirs: Option<&str>,
    ms: u64,
) -> Result<(), String> {
    let net = match &o.evaluator {
        Evaluator::Nnue(n) => n.clone(),
        _ => return Err("needs a network".into()),
    };
    let ours = Settings::default().with(ours)?;
    let theirs = theirs.map(|t| Settings::default().with(t)).transpose()?;
    let fail = |e: std::io::Error| format!("{}: {e}", o.output);
    let file = std::fs::OpenOptions::new().create(true).append(true).open(&o.output);
    let (out, next) = (Mutex::new(file.map_err(fail)?), AtomicUsize::new(0));
    let fresh = |settings: &Settings| {
        let mut e = Engine::new(net.clone(), 16);
        e.settings = settings.clone();
        Player::Fresh(Box::new(e))
    };
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..o.threads)
            .map(|_| {
                scope.spawn(|| -> Result<(), String> {
                    let mut a = fresh(&ours);
                    let mut b = match &theirs {
                        Some(s) => fresh(s),
                        None => Player::First(Box::new(Searcher::new(16, o.evaluator.clone()))),
                    };
                    loop {
                        let pair = next.fetch_add(1, Ordering::Relaxed);
                        if pair >= o.games / 2 {
                            return Ok(());
                        }
                        let opening = book[(o.seed as usize * 7919 + pair * 104_729) % book.len()];
                        let mut score = 0.0;
                        for first in [true, false] {
                            a.clear();
                            b.clear();
                            let players = if first { [&mut a, &mut b] } else { [&mut b, &mut a] };
                            let white = game(opening, players, (o.nodes, ms));
                            score += if first { white } else { 1.0 - white };
                        }
                        writeln!(out.lock().unwrap(), "{score} 1").map_err(fail)?;
                    }
                })
            })
            .collect();
        workers.into_iter().try_for_each(|w| w.join().expect("worker panicked"))
    })
}

/// Plays the fresh engine against itself with every setting of `plan` ("name step" a line) moved by
/// its step, up on one side and down on the other, at random for each pair. A line a pair: points
/// out of 2 for side A, then for each setting 1 if A had it up, -1 if down.
pub fn nudge(o: &DataOptions, book: &[Board], plan: &str, base: &str) -> Result<(), String> {
    let Evaluator::Nnue(net) = &o.evaluator else { return Err("needs a network".into()) };
    let base = Settings::default().with(base)?;
    let mut steps = Vec::new();
    for line in plan.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
        let (name, step) = line.split_once(' ').ok_or("expected: name step")?;
        let step: f32 = step.trim().parse().map_err(|_| format!("bad step: {line}"))?;
        steps.push((name, base.get(name).ok_or(format!("unknown setting {name}"))?, step));
    }
    let fail = |e: std::io::Error| format!("{}: {e}", o.output);
    let file = std::fs::OpenOptions::new().create(true).append(true).open(&o.output);
    let (out, next) = (Mutex::new(file.map_err(fail)?), AtomicUsize::new(0));
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..o.threads)
            .map(|_| {
                scope.spawn(|| -> Result<(), String> {
                    let player = || Player::Fresh(Box::new(Engine::new(net.clone(), 16)));
                    let (mut a, mut b) = (player(), player());
                    loop {
                        let pair = next.fetch_add(1, Ordering::Relaxed);
                        if pair >= o.games / 2 {
                            return Ok(());
                        }
                        let mut rng = Rng(o.seed.wrapping_mul(1_000_003).wrapping_add(pair as u64));
                        for _ in 0..4 {
                            rng.below(2);
                        }
                        let way: Vec<f32> =
                            steps.iter().map(|_| [1.0, -1.0][rng.below(2)]).collect();
                        for (player, side) in [(&mut a, 1.0), (&mut b, -1.0)] {
                            let text: Vec<_> = steps
                                .iter()
                                .zip(&way)
                                .map(|((name, v, step), w)| {
                                    format!("{name}={}", v + side * w * step)
                                })
                                .collect();
                            if let Player::Fresh(e) = player {
                                e.settings = base.clone().with(&text.join(";"))?;
                            }
                        }
                        let opening = book[rng.below(book.len())];
                        let mut score = 0.0;
                        for first in [true, false] {
                            a.clear();
                            b.clear();
                            let players = if first { [&mut a, &mut b] } else { [&mut b, &mut a] };
                            let white = game(opening, players, (o.nodes, 0));
                            score += if first { white } else { 1.0 - white };
                        }
                        let way: Vec<_> = way.iter().map(|w| w.to_string()).collect();
                        writeln!(out.lock().unwrap(), "{score} {}", way.join(" ")).map_err(fail)?;
                    }
                })
            })
            .collect();
        workers.into_iter().try_for_each(|w| w.join().expect("worker panicked"))
    })
}

/// Thinks for `nodes` in each position, with this engine or the first one: for measuring speed.
pub fn bench(
    evaluator: &Evaluator,
    nodes: u64,
    positions: &[Board],
    settings: Option<&str>,
) -> Result<(), String> {
    let mut p = match (settings, evaluator) {
        (Some(s), Evaluator::Nnue(net)) => {
            let mut e = Engine::new(net.clone(), 16);
            e.settings = Settings::default().with(s)?;
            Player::Fresh(Box::new(e))
        }
        _ => Player::First(Box::new(Searcher::new(16, evaluator.clone()))),
    };
    let start = std::time::Instant::now();
    for board in positions {
        p.think(board, &[], (nodes, 0));
    }
    let all = nodes * positions.len() as u64;
    println!("{all} nodes {} nps", (all as f64 / start.elapsed().as_secs_f64()) as u64);
    Ok(())
}
