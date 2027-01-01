//! Engine-vs-engine games: training data and strength measurement.
use crate::board::Board;
use crate::eval::Evaluator;
use crate::pruning::{Pruning, WEIGHTS};
use crate::search::{DIALS, is_mate, Limits, Searcher};
use crate::syzygy::Wdl;
use crate::types::*;
use std::fs::OpenOptions;
use std::io::{BufWriter, Write};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;

/// Well-known openings (`name: uci moves` per line), played in turn by every match.
const BOOK: &str = include_str!("../books/openings.txt");

fn book_lines() -> impl Iterator<Item = &'static str> {
    BOOK.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#'))
}

/// The number of openings in the book.
pub fn book_len() -> usize {
    book_lines().count()
}

/// Opening `n` of the book, wrapping around; pair `n` of a match plays it with both colours.
pub fn book_opening(n: usize) -> Board {
    let line = book_lines().nth(n % book_len()).expect("the book is not empty");
    play_line(line).expect("the built-in book is valid")
}

/// The position after a book line, `name: uci moves` or just the moves.
fn play_line(line: &str) -> Result<Board, String> {
    let moves = line.split_once(':').map_or(line, |(_, m)| m);
    let mut board = Board::startpos();
    for m in moves.split_whitespace() {
        let mv = board.parse_uci(m).ok_or(format!("illegal book move {m} in {line}"))?;
        board.make_move(mv);
    }
    Ok(board)
}

/// Openings from a file in the same format as the built-in book.
pub fn load_book(path: &str) -> Result<Vec<Board>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let lines = text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#'));
    let one = |line: &str| match line.strip_prefix("960 ") {
        // A Chess960 start: castling is always written as king takes rook, also from ordinary squares.
        Some(fen) => Board::from_fen(fen).map(|mut b| {
            b.chess960 = true;
            b
        }),
        None => play_line(line),
    };
    let book = lines.map(one).collect::<Result<Vec<_>, _>>()?;
    if book.is_empty() {
        return Err(format!("{path}: no openings"));
    }
    Ok(book)
}

/// A position after a few random moves that is neither over nor lopsided.
/// Used only for training-data variety; matches start from the book.
pub fn random_opening(rng: &mut Rng, check: &mut Searcher, limit: i32) -> Board {
    loop {
        let mut board = Board::startpos();
        for _ in 0..8 + rng.below(2) {
            let moves = board.legal_moves();
            if moves.is_empty() {
                break;
            }
            board.make_move(moves[rng.below(moves.len())]);
        }
        if board.legal_moves().is_empty() {
            continue;
        }
        let limits = Limits { depth: Some(6), ..Default::default() };
        if check.search(&board, &[], limits, |_| {}).score.abs() < limit {
            return board;
        }
    }
}

struct Ply {
    board: Board,
    best: Move,
    /// From the side to move.
    score: i32,
    depth: i32,
}

/// Plays one game; returns the result for White and the positions visited.
fn play(mut board: Board, players: [&mut Searcher; 2], limits: &Limits) -> (f32, Vec<Ply>) {
    let (mut keys, mut plies): (Vec<u64>, Vec<Ply>) = (Vec::new(), Vec::new());
    let mut decisive = 0;
    loop {
        if let Some(result) = finished(&board, &keys, plies.len()) {
            return (result, plies);
        }
        let r = players[board.stm.idx()].search(&board, &keys, limits.clone(), |_| {});
        plies.push(Ply { board, best: r.best, score: r.score, depth: r.depth });
        // Both sides must agree for several moves before the game is called.
        let white = if board.stm == Color::White { r.score } else { -r.score };
        decisive = match white {
            w if w > 1200 => 1.max(decisive + 1),
            w if w < -1200 => (-1).min(decisive - 1),
            _ => 0,
        };
        if i32::abs(decisive) >= 8 {
            return (if decisive > 0 { 1.0 } else { 0.0 }, plies);
        }
        keys.push(board.hash);
        board.make_move(r.best);
    }
}

pub struct DataOptions {
    pub output: String,
    pub games: usize,
    pub nodes: u64,
    pub threads: usize,
    pub seed: u64,
    pub evaluator: Evaluator,
}

fn data_games<S: Send>(
    o: &DataOptions,
    setup: impl Fn(u64) -> Searcher + Sync,
    save: impl Fn(&mut S, &mut Searcher, f32, &[Ply]) -> std::io::Result<usize> + Sync,
    sink: S,
) -> std::io::Result<()> {
    let (next, total) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let sink = Mutex::new(sink);
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..o.threads as u64)
            .map(|t| {
                let (next, total, sink, setup, save) = (&next, &total, &sink, &setup, &save);
                scope.spawn(move || -> std::io::Result<()> {
                    let mut rng = Rng(o.seed.wrapping_mul(1_000_003).wrapping_add(t));
                    let mut s = setup(rng.next());
                    let mut checker = Searcher::new(1, o.evaluator.clone());
                    while next.fetch_add(1, Ordering::Relaxed) < o.games {
                        s.clear();
                        let opening = random_opening(&mut rng, &mut checker, 350);
                        let limits = Limits { nodes: Some(o.nodes), ..Default::default() };
                        let (result, plies) = play_self(opening, &mut s, &limits);
                        let n = save(&mut sink.lock().unwrap(), &mut s, result, &plies)?;
                        let all = total.fetch_add(n, Ordering::Relaxed) + n;
                        eprint!("\r{all} samples");
                    }
                    Ok(())
                })
            })
            .collect();
        workers.into_iter().try_for_each(|w| w.join().expect("worker panicked"))
    })?;
    eprintln!();
    Ok(())
}

/// Plays one self-play game for training data. Games end as soon as their result
/// is clear, because the positions after that teach little and cost as much:
/// a long winning streak, a long dead-level streak late in the game, or an
/// endgame the tablebases (when loaded) settle.
fn play_self(board: Board, s: &mut Searcher, limits: &Limits) -> (f32, Vec<Ply>) {
    let (mut keys, mut plies) = (Vec::new(), Vec::new());
    let mut board = board;
    let (mut winning, mut level) = (0i32, 0);
    loop {
        if let Some(result) = finished(&board, &keys, plies.len()) {
            return (result, plies);
        }
        if let Some(wdl) = crate::syzygy::probe_wdl(&board) {
            let stm = match wdl {
                Wdl::Win => 1.0,
                Wdl::Loss => 0.0,
                _ => 0.5,
            };
            return (if board.stm == Color::White { stm } else { 1.0 - stm }, plies);
        }
        let r = s.search(&board, &keys, limits.clone(), |_| {});
        plies.push(Ply { board, best: r.best, score: r.score, depth: r.depth });
        let white = if board.stm == Color::White { r.score } else { -r.score };
        winning = match white {
            w if w > 2500 => 99,
            w if w < -2500 => -99,
            w if w > 1000 => winning.max(0) + 1,
            w if w < -1000 => winning.min(0) - 1,
            _ => 0,
        };
        if winning.abs() >= 6 {
            return (f32::from(winning > 0), plies);
        }
        level = if plies.len() >= 80 && white.abs() <= 10 { level + 1 } else { 0 };
        if level >= 12 {
            return (0.5, plies);
        }
        keys.push(board.hash);
        board.make_move(r.best);
    }
}

/// Result for White if the game is over.
fn finished(board: &Board, keys: &[u64], plies: usize) -> Option<f32> {
    if board.legal_moves().is_empty() {
        let white_wins = board.stm == Color::Black;
        return Some(if board.in_check() { f32::from(white_wins) } else { 0.5 });
    }
    let repeats = keys.iter().filter(|&&k| k == board.hash).count();
    let draw = repeats >= 2 || board.halfmove >= 100 || board.insufficient_material();
    (draw || plies >= 400).then_some(0.5)
}

fn open(path: &str) -> std::io::Result<BufWriter<std::fs::File>> {
    Ok(BufWriter::new(OpenOptions::new().create(true).append(true).open(path)?))
}

/// Writes `fen|score|result` lines, both from White's point of view, or
/// binary records if the output ends in `.bin`.
pub fn generate_positions(o: &DataOptions) -> std::io::Result<()> {
    let binary = o.output.ends_with(".bin");
    data_games(
        o,
        |_| Searcher::new(8, o.evaluator.clone()),
        |out, _, result, plies| {
            let mut n = 0;
            for p in plies {
                // Only quiet positions have a meaningful static score.
                if p.board.in_check() || !p.best.is_quiet() || is_mate(p.score) {
                    continue;
                }
                let score = if p.board.stm == Color::White { p.score } else { -p.score };
                if binary {
                    match crate::train::record(&p.board, score, result) {
                        Some(r) => out.write_all(&r)?,
                        None => continue,
                    }
                } else {
                    writeln!(out, "{}|{score}|{result}", p.board.fen())?;
                }
                n += 1;
            }
            out.flush()?;
            Ok(n)
        },
        open(&o.output)?,
    )
}

pub struct Player {
    pub evaluator: Evaluator,
}

impl Player {
    fn searcher(&self) -> Searcher {
        Searcher::new(16, self.evaluator.clone())
    }
}

pub struct MatchOptions {
    pub pairs: usize,
    pub limits: Limits,
    pub threads: usize,
    pub seed: u64,
    pub elo0: f64,
    pub elo1: f64,
}

/// Outcomes of game pairs, scored 0, 1/2, 1, 3/2 or 2 for the first player.
#[derive(Clone, Copy, Debug, Default)]
pub struct Tally {
    pub wins: usize,
    pub draws: usize,
    pub losses: usize,
    pub pairs: [usize; 5],
}

fn expected(elo: f64) -> f64 {
    1.0 / (1.0 + 10f64.powf(-elo / 400.0))
}
fn to_elo(score: f64) -> f64 {
    let s = score.clamp(1e-6, 1.0 - 1e-6);
    -400.0 * (1.0 / s - 1.0).log10()
}

impl Tally {
    /// Adds a pair of games, scored for the first player.
    pub fn add(&mut self, results: [f32; 2]) {
        self.pairs[(results.iter().sum::<f32>() * 2.0) as usize] += 1;
        for r in results {
            match r {
                1.0 => self.wins += 1,
                0.0 => self.losses += 1,
                _ => self.draws += 1,
            }
        }
    }
    /// Number of pairs, mean score per game and variance of a pair's mean.
    fn stats(&self) -> (f64, f64, f64) {
        let n: f64 = self.pairs.iter().sum::<usize>() as f64;
        let score = |i: usize| i as f64 / 4.0;
        let mean = (0..5).map(|i| self.pairs[i] as f64 * score(i)).sum::<f64>() / n;
        let var = (0..5).map(|i| self.pairs[i] as f64 * (score(i) - mean).powi(2)).sum::<f64>() / n;
        (n, mean, var)
    }
    /// Log-likelihood ratio of elo1 against elo0 (normal approximation).
    pub fn llr(&self, elo0: f64, elo1: f64) -> f64 {
        let (n, mean, var) = self.stats();
        // A few pairs say too little about the variance to stop on.
        if n < 30.0 || var == 0.0 {
            return 0.0;
        }
        let (s0, s1) = (expected(elo0), expected(elo1));
        n * (s1 - s0) * (2.0 * mean - s0 - s1) / (2.0 * var)
    }
    /// Elo difference and its 95% error margin. The unit is the game pair
    /// (pentanomial): the margin is 1.96 standard errors of the mean pair score,
    /// from the variance of the five pair outcomes, turned into Elo at both ends
    /// and halved. The two games of a pair share an opening, so their results are
    /// correlated, and this margin can be much narrower than one that treats the
    /// same wins, draws and losses as independent games (trinomial).
    pub fn elo(&self) -> (f64, f64) {
        let (n, mean, var) = self.stats();
        let half = 1.96 * (var / n).sqrt();
        (to_elo(mean), (to_elo(mean + half) - to_elo(mean - half)) / 2.0)
    }
}

/// Plays paired games from shared openings until SPRT decides or pairs run out.
pub fn run_match(a: &Player, b: &Player, o: &MatchOptions) -> Tally {
    // Error rates of 5% each way.
    let bound = (0.95f64 / 0.05).ln();
    let (next, done) = (AtomicUsize::new(0), AtomicBool::new(false));
    let tally = Mutex::new(Tally::default());
    std::thread::scope(|scope| {
        for _ in 0..o.threads as u64 {
            let (next, done, tally) = (&next, &done, &tally);
            scope.spawn(move || {
                let (mut sa, mut sb) = (a.searcher(), b.searcher());
                while !done.load(Ordering::Relaxed) {
                    let pair = next.fetch_add(1, Ordering::Relaxed);
                    if pair >= o.pairs {
                        break;
                    }
                    let opening = book_opening(pair + o.seed as usize);
                    let mut results = [0.0; 2];
                    for (r, a_white) in results.iter_mut().zip([true, false]) {
                        sa.clear();
                        sb.clear();
                        let players = if a_white { [&mut sa, &mut sb] } else { [&mut sb, &mut sa] };
                        let white = play(opening, players, &o.limits).0;
                        *r = if a_white { white } else { 1.0 - white };
                    }
                    let mut t = tally.lock().unwrap();
                    t.add(results);
                    let llr = t.llr(o.elo0, o.elo1);
                    let (elo, err) = t.elo();
                    eprint!(
                        "\r+{} ={} -{}  elo {elo:.1} +/- {err:.1}  llr {llr:.2}   ",
                        t.wins, t.draws, t.losses
                    );
                    if llr.abs() >= bound {
                        done.store(true, Ordering::Relaxed);
                    }
                }
            });
        }
    });
    eprintln!();
    let t = *tally.lock().unwrap();
    t
}

/// Learns pruning weights by playing them against their opposite nudge and
/// moving towards whichever wins.
pub fn learn_pruning(o: &DataOptions, start: Pruning, rate: f32) -> std::io::Result<()> {
    let next = AtomicUsize::new(0);
    let best = Mutex::new((start, 0));
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..o.threads as u64)
            .map(|t| {
                let (next, best) = (&next, &best);
                scope.spawn(move || -> std::io::Result<()> {
                    let mut rng = Rng(o.seed.wrapping_mul(1_000_003).wrapping_add(t));
                    let mut a = Searcher::new(4, o.evaluator.clone());
                    let mut b = Searcher::new(4, o.evaluator.clone());
                    let limits = Limits { nodes: Some(o.nodes), ..Default::default() };
                    loop {
                        let game = next.fetch_add(1, Ordering::Relaxed);
                        if game >= o.games {
                            break;
                        }
                        let nudge: [f32; WEIGHTS] =
                            std::array::from_fn(|_| if rng.below(2) == 0 { 1.0 } else { -1.0 });
                        let w = best.lock().unwrap().0 .0;
                        a.pruning = Pruning(std::array::from_fn(|i| w[i] + nudge[i]));
                        b.pruning = Pruning(std::array::from_fn(|i| w[i] - nudge[i]));
                        let opening = book_opening(game);
                        let mut result = 0.0;
                        for a_white in [true, false] {
                            a.clear();
                            b.clear();
                            let players = if a_white { [&mut a, &mut b] } else { [&mut b, &mut a] };
                            let white = 2.0 * play(opening, players, &limits).0 - 1.0;
                            result += if a_white { white } else { -white };
                        }
                        let mut best = best.lock().unwrap();
                        for (w, nudge) in best.0 .0.iter_mut().zip(nudge) {
                            *w += rate * result * nudge;
                        }
                        best.1 += 1;
                        if best.1 % 250 == 0 || best.1 == o.games {
                            std::fs::write(&o.output, best.0.text())?;
                            eprint!("\r{} pairs", best.1);
                        }
                    }
                    Ok(())
                })
            })
            .collect();
        workers.into_iter().try_for_each(|w| w.join().expect("worker panicked"))
    })?;
    eprintln!();
    Ok(())
}

/// Measures which way each pruning weight should go, without moving any: every pair
/// of games plays the settings nudged one way against the same nudged the other, each
/// weight's direction drawn at random. The file gets the number of pairs, the sum of
/// the squared results, and for each weight the sum of result times direction.
/// Unlike `learn_pruning`, runs with different seeds can simply be added up
/// (tools/pruning_step.py), and chance does not carry the weights away.
pub fn pruning_slopes(
    o: &DataOptions,
    book: &[Board],
    nudge: f32,
    hours: f64,
) -> std::io::Result<()> {
    let start = std::time::Instant::now();
    let next = AtomicUsize::new(o.seed as usize * 7919);
    let sums = Mutex::new((0u64, 0.0f64, [0.0f64; WEIGHTS]));
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..o.threads as u64)
            .map(|t| {
                let (next, sums) = (&next, &sums);
                scope.spawn(move || -> std::io::Result<()> {
                    let mut rng = Rng(o.seed.wrapping_mul(1_000_003).wrapping_add(t));
                    let mut a = Searcher::new(16, o.evaluator.clone());
                    let mut b = Searcher::new(16, o.evaluator.clone());
                    let limits = Limits { nodes: Some(o.nodes), ..Default::default() };
                    let middle = Pruning::builtin().0;
                    while start.elapsed().as_secs_f64() < hours * 3600.0 {
                        let way: [f32; WEIGHTS] =
                            std::array::from_fn(|_| if rng.below(2) == 0 { 1.0 } else { -1.0 });
                        a.pruning = Pruning(std::array::from_fn(|i| middle[i] + nudge * way[i]));
                        b.pruning = Pruning(std::array::from_fn(|i| middle[i] - nudge * way[i]));
                        let opening = book[next.fetch_add(1, Ordering::Relaxed) % book.len()];
                        let mut result = 0.0;
                        for a_white in [true, false] {
                            a.clear();
                            b.clear();
                            let players = if a_white { [&mut a, &mut b] } else { [&mut b, &mut a] };
                            let white = 2.0 * play(opening, players, &limits).0 as f64 - 1.0;
                            result += if a_white { white } else { -white };
                        }
                        let mut sums = sums.lock().unwrap();
                        sums.0 += 1;
                        sums.1 += result * result;
                        sums.2.iter_mut().zip(way).for_each(|(s, w)| *s += result * w as f64);
                        if sums.0 % 20 == 0 {
                            let slopes: Vec<_> = sums.2.iter().map(|s| s.to_string()).collect();
                            let text = format!("{} {}\n{}\n", sums.0, sums.1, slopes.join(" "));
                            std::fs::write(&o.output, text)?;
                        }
                    }
                    Ok(())
                })
            })
            .collect();
        workers.into_iter().try_for_each(|w| w.join().expect("worker panicked"))
    })
}

/// Scores positions from other games, such as human games from Lichess, with
/// Stardust's own search. Reads `fen|result` lines (result for White: 0, 0.5
/// or 1) from standard input and writes binary records like `gen-positions`:
/// the search score and the game's result, quiet positions only.
pub fn score_games(o: &DataOptions) -> std::io::Result<()> {
    use std::io::BufRead;
    let input = Mutex::new(std::io::BufReader::new(std::io::stdin()).lines());
    let out = Mutex::new(BufWriter::new(std::fs::File::create(&o.output)?));
    let done = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..o.threads.max(1) {
            scope.spawn(|| {
                let mut searcher = Searcher::new(8, o.evaluator.clone());
                let limits = Limits { nodes: Some(o.nodes), ..Default::default() };
                loop {
                    let Some(Ok(line)) = input.lock().unwrap().next() else { break };
                    let mut parts = line.split('|');
                    let (Some(fen), Some(result)) = (parts.next(), parts.next()) else { continue };
                    let (Ok(board), Ok(result)) =
                        (Board::from_fen(fen), result.trim().parse::<f32>())
                    else {
                        continue;
                    };
                    if board.in_check() || board.legal_moves().is_empty() {
                        continue;
                    }
                    let found = searcher.search(&board, &[], limits.clone(), |_| {});
                    if !found.best.is_quiet() || is_mate(found.score) {
                        continue;
                    }
                    let score = if board.stm == Color::White { found.score } else { -found.score };
                    if let Some(r) = crate::train::record(&board, score, result) {
                        let mut out = out.lock().unwrap();
                        out.write_all(&r).ok();
                        let n = done.fetch_add(1, Ordering::Relaxed) + 1;
                        if n.is_multiple_of(100_000) {
                            out.flush().ok();
                            eprintln!("{n} positions");
                        }
                    }
                }
            });
        }
    });
    println!("{} positions", done.load(Ordering::Relaxed));
    out.into_inner().unwrap().flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn statistics_point_the_right_way() {
        let even = Tally { pairs: [10, 20, 40, 20, 10], ..Default::default() };
        assert!(even.elo().0.abs() < 1e-6 && even.llr(0.0, 10.0) < 0.0);
        let better = Tally { pairs: [0, 100, 300, 300, 50], ..Default::default() };
        assert!(better.elo().0 > 20.0 && better.llr(0.0, 10.0) > 2.9);
    }

    /// Issue #48: +20 =24 -14 was reported as +36.1 +/- 39.1. That is the pair
    /// margin when most pairs split 1-1; as 58 independent games, the same
    /// results give about +/- 69.5.
    #[test]
    fn margins_come_from_pair_scores() {
        let rounded = |(elo, err): (f64, f64)| ((elo * 10.0).round(), (err * 10.0).round());
        let split = Tally { wins: 20, draws: 24, losses: 14, pairs: [0, 0, 26, 0, 3] };
        assert_eq!(rounded(split.elo()), (361.0, 391.0));
        // The same games, paired so that both games of every pair end alike.
        let same = Tally { wins: 20, draws: 24, losses: 14, pairs: [7, 0, 12, 0, 10] };
        assert_eq!(rounded(same.elo()).0, 361.0);
        assert!(same.elo().1 > 90.0);
        // The other example in the issue: +7 =20 -19 as -92.8 +/- 67.9.
        let worse = Tally { wins: 7, draws: 20, losses: 19, pairs: [2, 11, 8, 1, 1] };
        assert_eq!(rounded(worse.elo()), (-928.0, 679.0));
    }
}

#[cfg(test)]
mod book_tests {
    use super::*;

    #[test]
    fn every_book_line_is_legal() {
        assert!(book_len() >= 40);
        for n in 0..book_len() {
            assert!(!book_opening(n).legal_moves().is_empty());
        }
    }
}

/// Nudges every hand-written rule at once, up or down at random, and plays each such set
/// against its exact opposite: one round is five openings with both colours. Adds one line
/// a round: what the nudged side scored out of ten, both sides' average depth, the nudges.
pub fn nudge_rules(
    o: &DataOptions,
    book: &[Board],
    middle: [f32; DIALS.len()],
    step: f32,
) -> std::io::Result<()> {
    use std::io::Write;
    let next = AtomicUsize::new(0);
    let out = Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(&o.output)?);
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..o.threads)
            .map(|_| {
                let (next, out) = (&next, &out);
                scope.spawn(move || -> std::io::Result<()> {
                    let mut a = Searcher::new(16, o.evaluator.clone());
                    let mut b = Searcher::new(16, o.evaluator.clone());
                    let limits = Limits { nodes: Some(o.nodes), ..Default::default() };
                    loop {
                        let round = next.fetch_add(1, Ordering::Relaxed);
                        if round >= o.games / 10 {
                            return Ok(());
                        }
                        let mut rng = Rng(o.seed.wrapping_mul(1_000_003).wrapping_add(round as u64));
                        let way: [f32; DIALS.len()] =
                            std::array::from_fn(|_| if rng.below(2) == 0 { 1.0 } else { -1.0 });
                        a.dials = std::array::from_fn(|i| middle[i] + step * way[i]);
                        b.dials = std::array::from_fn(|i| middle[i] - step * way[i]);
                        let (mut score, mut depth, mut moves) = (0.0, [0.0; 2], [0.0; 2]);
                        for _ in 0..5 {
                            let opening = book[rng.below(book.len())];
                            for a_white in [true, false] {
                                a.clear();
                                b.clear();
                                let players =
                                    if a_white { [&mut a, &mut b] } else { [&mut b, &mut a] };
                                let (white, plies) = play(opening, players, &limits);
                                score += if a_white { white } else { 1.0 - white };
                                for p in &plies {
                                    let side = ((p.board.stm == Color::White) != a_white) as usize;
                                    depth[side] += p.depth as f32;
                                    moves[side] += 1.0;
                                }
                            }
                        }
                        let way: Vec<_> = way.iter().map(|w| w.to_string()).collect();
                        let depth = [0, 1].map(|i| depth[i] / f32::max(moves[i], 1.0));
                        let mut out = out.lock().unwrap();
                        writeln!(out, "{score} {:.3} {:.3} {}", depth[0], depth[1], way.join(" "))?;
                    }
                })
            })
            .collect();
        workers.into_iter().try_for_each(|w| w.join().expect("worker panicked"))
    })
}
