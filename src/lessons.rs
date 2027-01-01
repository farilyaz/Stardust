//! Learning from our own search. A search looks deeply at thousands of positions and then
//! forgets them; each is a lesson for the network: this position is worth so much, or at least
//! or at most so much. Here they are collected from self-play games, and checked.
use crate::board::Board;
use crate::eval::Evaluator;
use crate::search::{Limits, Searcher};
use crate::tt::Bound;
use crate::types::*;
use std::collections::HashMap;
use std::io::Write;

#[derive(Clone, Copy)]
pub struct Lesson {
    pub board: Board,
    /// From the side to move, as far as `bound` says.
    pub score: i32,
    pub depth: i32,
    pub bound: Bound,
}

/// Lessons with a higher score are left out: the game is decided, and the exact size says little.
const DECIDED: i32 = 1000;

/// The lessons of one search, the deepest for each position.
pub struct Lessons {
    /// Shallower results are not worth keeping.
    pub depth: i32,
    found: HashMap<u64, Lesson>,
}

impl Lessons {
    pub fn new(depth: i32) -> Self {
        Lessons { depth, found: HashMap::new() }
    }

    pub fn add(&mut self, board: &Board, score: i32, depth: i32, bound: Bound) {
        if score.abs() > DECIDED {
            return;
        }
        let better = self.found.get(&board.hash).is_none_or(|old| {
            depth > old.depth
                || depth == old.depth && (bound == Bound::Exact || old.bound != Bound::Exact)
        });
        if better {
            self.found.insert(board.hash, Lesson { board: *board, score, depth, bound });
        }
    }

    /// Empties the collection: at most `most` lessons, picked at random but the same for a seed.
    pub fn take(&mut self, most: usize, rng: &mut Rng) -> Vec<Lesson> {
        let mut all: Vec<_> = self.found.drain().map(|(_, l)| l).collect();
        all.sort_unstable_by_key(|l| l.board.hash);
        for i in 0..all.len().min(most) {
            let j = i + rng.below(all.len() - i);
            all.swap(i, j);
        }
        all.truncate(most);
        all
    }
}

/// A training record with two bytes more: 0 exact, 1 at least, 2 at most (for the side to move,
/// like the score in it), and the depth of the search behind it.
pub fn record(l: &Lesson, result: f32) -> Option<[u8; crate::train::RECORD]> {
    let white = if l.board.stm == Color::White { l.score } else { -l.score };
    let mut r = crate::train::record(&l.board, white, result)?;
    r[29] = match l.bound {
        Bound::Exact => 0,
        Bound::Lower => 1,
        Bound::Upper => 2,
        Bound::None => return None,
    };
    r[30] = l.depth.clamp(0, 255) as u8;
    Some(r)
}

/// How often is a lesson right? Another searcher, which knows nothing of the first, looks at
/// each for `check` positions. Prints the share confirmed by depth, and among the lessons where
/// the network alone disagrees by more than 20 centipawns.
pub fn check(
    evaluator: &Evaluator,
    lessons: &[Lesson],
    nodes: u64,
    mut out: impl Write,
) -> std::io::Result<()> {
    const SLACK: i32 = 20;
    let net =
        evaluator.network().ok_or_else(|| std::io::Error::other("lessons are for networks"))?;
    let holds = |l: &Lesson, v: i32| match l.bound {
        Bound::Lower => v >= l.score - SLACK,
        Bound::Upper => v <= l.score + SLACK,
        _ => (v - l.score).abs() <= 2 * SLACK,
    };
    let mut judge = Searcher::new(8, evaluator.clone());
    let mut tally: HashMap<(i32, u8), [u32; 4]> = HashMap::new();
    for l in lessons {
        judge.clear();
        let limits = Limits { nodes: Some(nodes), ..Default::default() };
        let truth = judge.search(&l.board, &[], limits, |_| {}).score;
        let alone = net.evaluate(&net.refresh(&l.board), &l.board).score;
        let kind = u8::from(l.bound == Bound::Exact);
        let t = tally.entry((l.depth.min(12) / 2 * 2, kind)).or_default();
        t[0] += 1;
        t[1] += u32::from(holds(l, truth));
        if !holds(l, alone) {
            t[2] += 1;
            // Right here means: the judge is nearer to the lesson than to the network.
            t[3] += u32::from((truth - l.score).abs() < (truth - alone).abs() || holds(l, truth));
        }
    }
    let mut rows: Vec<_> = tally.into_iter().collect();
    rows.sort_unstable();
    writeln!(out, "depth  kind    lessons  confirmed  network disagrees  lesson right then")?;
    for ((d, exact), [n, ok, no, right]) in rows {
        let kind = if exact == 1 { "exact" } else { "limit" };
        let share = |a: u32, b: u32| 100.0 * a as f64 / b.max(1) as f64;
        writeln!(
            out,
            "{d:>3}+   {kind}  {n:>8}  {:>8.1}%  {:>16.1}%  {:>16.1}%",
            share(ok, n),
            share(no, n),
            share(right, no)
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_search_leaves_lessons_and_plays_the_same() {
        let board = Board::startpos();
        let limits = Limits { depth: Some(9), ..Default::default() };
        let mut plain = Searcher::new(4, Evaluator::builtin());
        let mut taught = Searcher::new(4, Evaluator::builtin());
        taught.lessons = Some(Box::new(Lessons::new(4)));
        let a = plain.search(&board, &[], limits.clone(), |_| {});
        let b = taught.search(&board, &[], limits, |_| {});
        assert_eq!((a.best, a.score, a.nodes), (b.best, b.score, b.nodes));
        let lessons = taught.lessons.as_mut().unwrap().take(50, &mut Rng(1));
        assert!(lessons.len() > 10, "{}", lessons.len());
        for l in &lessons {
            assert!(l.depth >= 4 && !l.board.in_check());
            let r = record(l, 0.5).unwrap();
            let kept = i16::from_le_bytes([r[26], r[27]]) as i32;
            // The record's score is the side to move's, as the bound is.
            assert!((kept - l.score).abs() <= 1, "{kept} {}", l.score);
            assert_eq!(r[29], [0, 2, 1, 0][l.bound as usize]);
        }
        assert!(taught.lessons.as_mut().unwrap().take(50, &mut Rng(1)).is_empty());
    }
}
