//! Asks what the network knows and what it misses, on positions from the engine's own games.
use super::search::{is_mate, Engine, Limits};
use super::state::State;
use crate::board::Board;
use crate::eval::Evaluator;
use crate::selfplay::{finished, DataOptions};
use crate::types::{Color, Rng};
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// Plays the engine against itself and writes each quiet position as
/// `game|fen|search|network|doubt|result`, all seen from the side to move. The result is 0, 0.5 or 1.
pub fn games(o: &DataOptions, book: &[Board]) -> Result<(), String> {
    let Evaluator::Nnue(net) = &o.evaluator else { return Err("needs a network".into()) };
    let fail = |e: std::io::Error| format!("{}: {e}", o.output);
    let file = std::fs::OpenOptions::new().create(true).append(true).open(&o.output);
    let (out, next) = (Mutex::new(file.map_err(fail)?), AtomicUsize::new(0));
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..o.threads)
            .map(|_| {
                scope.spawn(|| -> Result<(), String> {
                    let mut e = Engine::new(net.clone(), 16);
                    loop {
                        let game = next.fetch_add(1, Ordering::Relaxed);
                        if game >= o.games {
                            return Ok(());
                        }
                        let mut rng = Rng(o.seed.wrapping_mul(1_000_003).wrapping_add(game as u64));
                        for _ in 0..4 {
                            rng.below(2);
                        }
                        e.clear();
                        let mut board = book[rng.below(book.len())];
                        let (mut keys, mut own, mut rows) = (Vec::new(), Vec::new(), Vec::new());
                        let (mut decided, mut result) = (0, None);
                        while result.is_none() {
                            result = finished(&board, &keys, keys.len());
                            if result.is_some() {
                                break;
                            }
                            let s = State::new(&board);
                            let limits = Limits { nodes: Some(o.nodes), ..Default::default() };
                            let r = e.search(&s, &own, limits, |_| {});
                            decided = if r.score.abs() > 1500 { decided + 1 } else { 0 };
                            if decided >= 4 {
                                let white_wins = (r.score > 0) == (board.stm == Color::White);
                                result = Some(white_wins as u8 as f32);
                                break;
                            }
                            let quiet = s.checkers == 0 && r.best.is_quiet() && !is_mate(r.score);
                            keys.push(board.hash);
                            own.push(s.key);
                            // Now and then another move, so that the games reach more kinds of position.
                            let moves = board.legal_moves();
                            let odd = keys.len() < 60 && rng.below(12) == 0;
                            if quiet {
                                let (raw, doubt) = e.opinion(&s);
                                rows.push((board, r.score, raw, doubt));
                            }
                            board.make_move(if odd {
                                moves[rng.below(moves.len())]
                            } else {
                                r.best
                            });
                        }
                        let white = result.unwrap_or(0.5);
                        let mut text = String::new();
                        for (b, score, raw, doubt) in rows {
                            let result = if b.stm == Color::White { white } else { 1.0 - white };
                            let game = o.seed * 1_000_000 + game as u64;
                            text += &format!("{game}|{}|{score}|{raw}|{doubt}|{result}\n", b.fen());
                        }
                        out.lock().unwrap().write_all(text.as_bytes()).map_err(fail)?;
                    }
                })
            })
            .collect();
        workers.into_iter().try_for_each(|w| w.join().expect("worker panicked"))
    })
}
