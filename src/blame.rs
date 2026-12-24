//! Finds the position to blame for a search's score. A search result is the
//! static score of one quiet position at the end of the expected line, passed
//! up unchanged; when the result is wrong, that is the position the network
//! misjudged, and so the one worth showing to a stronger teacher.
use crate::board::Board;
use crate::eval::Evaluator;
use crate::search::{is_mate, Limits, Report, Searcher};
use crate::types::*;
use std::io::{BufRead, BufWriter, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// Captures followed past the end of the expected line, at most.
const SETTLE: usize = 24;

/// The quiet position the captures from `board` lead to, with its static score
/// from `board`'s side and the plies played to reach it.
fn settle(e: &Evaluator, board: &Board, mut alpha: i32, beta: i32, left: usize) -> Leaf {
    let check = board.in_check();
    let stand = if check { -INF } else { fixed(e, board) };
    let mut best = Leaf { board: *board, score: stand, plies: 0 };
    if left == 0 || stand >= beta {
        return best;
    }
    alpha = alpha.max(stand);
    let moves = if check { board.legal_moves() } else { board.noisy_moves() };
    for &m in moves.iter() {
        if !check && !board.see_ge(m, 0) {
            continue;
        }
        let mut next = *board;
        next.make_move(m);
        let mut leaf = settle(e, &next, -beta, -alpha, left - 1);
        leaf.score = -leaf.score;
        leaf.plies += 1;
        if leaf.score > best.score {
            best = leaf;
            alpha = alpha.max(best.score);
            if alpha >= beta {
                break;
            }
        }
    }
    best
}

const INF: i32 = 31_000;

fn fixed(e: &Evaluator, board: &Board) -> i32 {
    e.network().map_or(0, |n| n.evaluate(&n.refresh(board), board).score)
}

#[derive(Clone, Copy)]
pub struct Leaf {
    pub board: Board,
    /// From the side to move at the root.
    pub score: i32,
    pub plies: usize,
}

/// The position `found`, a search of `root`, took its score from. None if the
/// line ends in mate or a draw by rule, where no static score is involved.
pub fn culprit(e: &Evaluator, root: &Board, found: &Report) -> Option<Leaf> {
    let mut board = *root;
    for &m in &found.pv {
        board.make_move(m);
    }
    if is_mate(found.score) || board.legal_moves().is_empty() {
        return None;
    }
    let mut leaf = settle(e, &board, -INF, INF, SETTLE);
    if leaf.score.abs() >= INF {
        return None;
    }
    if found.pv.len() % 2 == 1 {
        leaf.score = -leaf.score;
    }
    leaf.plies += found.pv.len();
    Some(leaf)
}

/// Reads `fen|teacher's score for White|...` lines from standard input, searches
/// each position for `nodes` nodes and writes
/// `fen|teacher|search|culprit's fen|its static score|plies`, scores for White.
pub fn run(output: &str, nodes: u64, threads: usize, e: &Evaluator) -> std::io::Result<()> {
    let input = Mutex::new(std::io::BufReader::new(std::io::stdin()).lines());
    let out = Mutex::new(BufWriter::new(std::fs::File::create(output)?));
    let (done, none) = (AtomicUsize::new(0), AtomicUsize::new(0));
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                let mut searcher = Searcher::new(8, e.clone());
                let limits = Limits { nodes: Some(nodes), ..Default::default() };
                loop {
                    let Some(Ok(line)) = input.lock().unwrap().next() else { break };
                    let mut parts = line.split('|');
                    let (Some(fen), Some(teacher)) = (parts.next(), parts.next()) else { continue };
                    let Ok(root) = Board::from_fen(fen) else { continue };
                    if root.legal_moves().is_empty() {
                        continue;
                    }
                    searcher.clear();
                    let found = searcher.search(&root, &[], limits.clone(), |_| {});
                    let Some(leaf) = culprit(e, &root, &found) else {
                        none.fetch_add(1, Ordering::Relaxed);
                        continue;
                    };
                    let sign = if root.stm == Color::White { 1 } else { -1 };
                    let (search, score) = (sign * found.score, sign * leaf.score);
                    let (at, plies) = (leaf.board.fen(), leaf.plies);
                    writeln!(out.lock().unwrap(), "{fen}|{teacher}|{search}|{at}|{score}|{plies}")
                        .ok();
                    done.fetch_add(1, Ordering::Relaxed);
                }
            });
        }
    });
    println!(
        "{} positions, {} more without a culprit (mate or draw)",
        done.load(Ordering::Relaxed),
        none.load(Ordering::Relaxed)
    );
    out.into_inner().unwrap().flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn captures_are_played_out() {
        // White wins the undefended queen; the quiet position after it is the leaf.
        let e = Evaluator::builtin();
        let board = Board::from_fen("4k3/8/8/3q4/4P3/8/8/4K3 w - - 0 1").unwrap();
        let leaf = settle(&e, &board, -INF, INF, SETTLE);
        assert_eq!(leaf.plies, 1);
        assert_eq!(leaf.score, -fixed(&e, &leaf.board));
        assert!(leaf.score > fixed(&e, &board));
    }
}
