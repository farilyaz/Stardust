//! The engine behind the board. It thinks on a thread of its own, so the board never waits for it.
use crate::board::Board;
use crate::eval::Evaluator;
use crate::game::san;
use crate::search::{mate_in, Limits, Report, Searcher};
use crate::types::*;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;

/// Its strength, from the weakest: how many positions it looks at for a move, how many moves it
/// chooses from, and by how many centipawns it misjudges them. The last has no such limits.
pub const LEVELS: [(&str, u64, usize, f32); 8] = [
    ("speck", 200, 12, 260.0),
    ("pebble", 500, 10, 150.0),
    ("comet", 1_500, 8, 90.0),
    ("moon", 5_000, 6, 55.0),
    ("planet", 20_000, 5, 30.0),
    ("star", 80_000, 3, 12.0),
    ("nova", 400_000, 1, 0.0),
    ("galaxy", 0, 1, 0.0),
];

/// What the engine is asked to do with a position.
#[derive(Clone)]
pub enum Job {
    /// Judge it, for this many milliseconds.
    Judge(u64),
    /// Judge it until something else comes, with several lines.
    Analyze,
    /// Choose a move at a level. The clock is what is left and what each move adds, in milliseconds.
    Move { level: usize, clock: Option<(u64, u64)> },
}

/// What the engine thinks of a position. Scores are White's, in centipawns.
#[derive(Clone, Default)]
pub struct View {
    pub score: i32,
    pub depth: i32,
    /// Positions a second.
    pub speed: u64,
    pub best: Move,
    /// The best lines: a score and the moves.
    pub lines: Vec<(i32, String)>,
}

pub enum Word {
    View(u64, View),
    /// The move chosen for the position with this hash.
    Played(u64, Move),
    /// Nothing more comes for this position.
    Done(u64),
}

struct Order {
    id: u64,
    board: Board,
    keys: Vec<u64>,
    job: Job,
}

pub struct Brain {
    orders: Sender<Order>,
    pub words: Receiver<Word>,
    latest: Arc<AtomicU64>,
    stop: Arc<AtomicBool>,
}

/// A score as people write it: `+0.34`, or `#5` and `#-5` for mates.
pub fn score_text(score: i32) -> String {
    match mate_in(score) {
        Some(n) => format!("#{n}"),
        None => format!("{:+.2}", score as f32 / 100.0),
    }
}

/// White's chance to win, from 0 to 1, as far as a score tells.
pub fn chance(score: i32) -> f32 {
    1.0 / (1.0 + (-score as f32 / 190.0).exp())
}

/// A line of moves in short notation.
pub fn line(board: &Board, moves: &[Move], most: usize) -> String {
    let mut board = *board;
    let mut words = Vec::new();
    for &m in moves.iter().take(most) {
        // A line from the hash table can end in something that no longer fits.
        if !board.legal_moves().contains(&m) {
            break;
        }
        words.push(san(&board, m));
        board.make_move(m);
    }
    words.join(" ")
}

impl Brain {
    pub fn new(evaluator: Evaluator, threads: usize) -> Self {
        let (orders, inbox) = channel::<Order>();
        let (tell, words) = channel();
        let (latest, stop) = (Arc::new(AtomicU64::new(0)), Arc::new(AtomicBool::new(false)));
        let (newest, halt) = (latest.clone(), stop.clone());
        std::thread::spawn(move || {
            let mut strong = Searcher::new(64, evaluator.clone());
            strong.set_threads(threads);
            strong.stop = halt.clone();
            // The weaker levels must not see what the strong one has found out.
            let mut weak = Searcher::new(8, evaluator);
            weak.stop = halt.clone();
            let mut rng = Rng(crate::tui::train::chance(1 << 30) as u64 | 1);
            for order in inbox {
                halt.store(false, Ordering::SeqCst);
                // Asked for something else in the meantime: an order raises `latest` before `stop`.
                if newest.load(Ordering::SeqCst) != order.id {
                    continue;
                }
                let hash = order.board.hash;
                if let Job::Move { level, clock } = order.job {
                    let m = choose(&mut strong, &mut weak, &order, level, clock, &mut rng);
                    if newest.load(Ordering::SeqCst) == order.id && !m.is_none() {
                        let _ = tell.send(Word::Played(hash, m));
                    }
                } else {
                    judge(&mut strong, &order, |v| drop(tell.send(Word::View(hash, v))));
                }
                if newest.load(Ordering::SeqCst) == order.id {
                    let _ = tell.send(Word::Done(hash));
                }
            }
        });
        Brain { orders, words, latest, stop }
    }

    /// Drops what it is doing and starts this.
    pub fn ask(&self, board: &Board, keys: Vec<u64>, job: Job) {
        let id = self.latest.fetch_add(1, Ordering::SeqCst) + 1;
        self.stop.store(true, Ordering::SeqCst);
        let _ = self.orders.send(Order { id, board: *board, keys, job });
    }

    pub fn rest(&self) {
        self.latest.fetch_add(1, Ordering::SeqCst);
        self.stop.store(true, Ordering::SeqCst);
    }
}

fn judge(engine: &mut Searcher, order: &Order, mut tell: impl FnMut(View)) {
    let board = &order.board;
    let (limits, lines) = match order.job {
        Job::Judge(ms) => (Limits::movetime(ms), 1),
        _ => (Limits::default(), 3),
    };
    engine.multipv = lines;
    let lines = lines.min(board.legal_moves().len());
    let sign = if board.stm == Color::White { 1 } else { -1 };
    let mut view = View::default();
    engine.search(board, &order.keys, limits, |r: &Report| {
        let ms = r.time.as_millis().max(1) as u64;
        if r.multipv <= 1 {
            view = View {
                score: sign * r.score,
                depth: r.depth,
                speed: r.nodes * 1000 / ms,
                best: r.best,
                lines: Vec::new(),
            };
        }
        view.lines.push((sign * r.score, line(board, &r.pv, 8)));
        if view.lines.len() == lines {
            tell(view.clone());
        }
    });
    engine.multipv = 1;
}

/// The move for a level: the best of its choice, after misjudging each a little.
fn choose(
    strong: &mut Searcher,
    weak: &mut Searcher,
    order: &Order,
    level: usize,
    clock: Option<(u64, u64)>,
    rng: &mut Rng,
) -> Move {
    let (_, nodes, choice, blur) = LEVELS[level.min(LEVELS.len() - 1)];
    if nodes == 0 {
        let limits = match clock {
            Some((left, step)) => Limits::clock(left, step, None, 100),
            None => Limits::movetime(1500),
        };
        return strong.search(&order.board, &order.keys, limits, |_| {}).best;
    }
    weak.multipv = choice;
    let mut found: Vec<(i32, Move)> = Vec::new();
    let limits = Limits { nodes: Some(nodes), ..Default::default() };
    let best = weak
        .search(&order.board, &order.keys, limits, |r| {
            if r.multipv <= 1 {
                found.clear();
            }
            found.push((r.score, r.pv.first().copied().unwrap_or(r.best)));
        })
        .best;
    let Some(top) = found.first().map(|f| f.0) else { return best };
    let mut pick = (f32::MIN, best);
    for (score, m) in found {
        let guess = score as f32 + (rng.unit() + rng.unit() - 1.0) * blur * 1.5;
        if (top - score) as f32 <= blur * 3.0 && guess > pick.0 {
            pick = (guess, m);
        }
    }
    pick.1
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn wait(brain: &Brain) -> Vec<Word> {
        let mut words = Vec::new();
        while let Ok(w) = brain.words.recv_timeout(Duration::from_secs(20)) {
            let done = matches!(w, Word::Done(_));
            words.push(w);
            if done {
                break;
            }
        }
        words
    }

    #[test]
    fn every_level_plays_a_legal_move() {
        let brain = Brain::new(Evaluator::builtin(), 1);
        let board = Board::startpos();
        for level in 0..LEVELS.len() {
            brain.ask(&board, Vec::new(), Job::Move { level, clock: Some((3000, 0)) });
            let words = wait(&brain);
            let played = words.iter().find_map(|w| match w {
                Word::Played(h, m) => Some((*h, *m)),
                _ => None,
            });
            let (hash, m) = played.expect("a move");
            assert!(hash == board.hash && board.legal_moves().contains(&m));
        }
    }

    #[test]
    fn scores_are_whites() {
        let brain = Brain::new(Evaluator::builtin(), 1);
        // Black to move, White a queen up.
        let board = Board::from_fen("4k3/8/8/8/8/8/3Q4/4K3 b - - 0 1").unwrap();
        brain.ask(&board, Vec::new(), Job::Judge(100));
        let last = wait(&brain).into_iter().rev().find_map(|w| match w {
            Word::View(_, v) => Some(v),
            _ => None,
        });
        assert!(last.unwrap().score > 300);
    }
}
