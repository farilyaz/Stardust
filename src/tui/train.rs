//! Playing alone without an engine: mates to find, moves of famous games to guess, squares to hit.
use crate::board::{Board, START_FEN};
use crate::types::*;

pub enum Task {
    /// Mate in `left` more moves.
    Puzzle { number: usize, left: usize },
    /// Which moves of a game did its winner play?
    Guess { side: Color, found: usize, asked: usize, missed: bool },
    /// Click the named square, until the time is up.
    Find { want: Square, hits: usize, until: f64 },
}

/// One position a line, all mate in two with a single first move. From Stardust's own games,
/// each after one careless move.
pub fn puzzles() -> Vec<&'static str> {
    include_str!("puzzles.txt").lines().collect()
}

/// Whether the side to move mates in `n` moves at most.
pub fn mates(board: &Board, n: usize) -> bool {
    board.legal_moves().iter().any(|&m| solves(board, m, n))
}

/// Whether `m` still mates in `n` moves, this one included.
pub fn solves(board: &Board, m: Move, n: usize) -> bool {
    let mut after = *board;
    after.make_move(m);
    let replies = after.legal_moves();
    if replies.is_empty() {
        return after.in_check();
    }
    n > 1
        && replies.iter().all(|&r| {
            let mut next = after;
            next.make_move(r);
            mates(&next, n - 1)
        })
}

/// The answer that leaves the fewest ways to mate.
pub fn defend(board: &Board, n: usize) -> Option<Move> {
    board.legal_moves().iter().copied().min_by_key(|&m| {
        let mut next = *board;
        next.make_move(m);
        next.legal_moves().iter().filter(|&&a| solves(&next, a, n)).count()
    })
}

/// One of the 960 starting positions of Chess960, by its usual number.
pub fn start_position(number: usize) -> Board {
    let mut row = [' '; 8];
    let put = |row: &mut [char; 8], nth: usize, c: char| {
        let free = (0..8).filter(|&i| row[i] == ' ').nth(nth).unwrap();
        row[free] = c;
    };
    let (n, light) = (number / 4, number % 4);
    row[2 * light + 1] = 'b';
    let (n, dark) = (n / 4, n % 4);
    row[2 * dark] = 'b';
    put(&mut row, n % 6, 'q');
    let pairs = (0..5).flat_map(|a| (a + 1..5).map(move |b| (a, b)));
    let (a, b) = pairs.clone().nth(n / 6).unwrap();
    // The later one first, so that the earlier place keeps its number.
    put(&mut row, b, 'n');
    put(&mut row, a, 'n');
    for c in ['r', 'k', 'r'] {
        put(&mut row, 0, c);
    }
    let black: String = row.iter().collect();
    if black == "rnbqkbnr" {
        return Board::from_fen(START_FEN).unwrap();
    }
    let rooks: String =
        (0..8).filter(|&i| row[i] == 'r').map(|i| (b'a' + i as u8) as char).collect();
    let rooks: String = rooks.chars().rev().collect();
    let (white, large) = (black.to_uppercase(), rooks.to_uppercase());
    let fen = format!("{black}/pppppppp/8/8/8/8/PPPPPPPP/{white} w {large}{rooks} - 0 1");
    Board::from_fen(&fen).unwrap()
}

/// A number below `n` that differs from one time to the next.
pub fn chance(n: usize) -> usize {
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH);
    Rng(now.map_or(1, |d| d.as_nanos() as u64) | 1).next() as usize % n
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_puzzle_has_one_answer() {
        for fen in puzzles() {
            let b = Board::from_fen(fen).unwrap();
            assert!(!mates(&b, 1), "{fen}");
            let keys = b.legal_moves().iter().filter(|&&m| solves(&b, m, 2)).count();
            assert_eq!(keys, 1, "{fen}");
        }
    }

    #[test]
    fn all_960_starts() {
        let fens: std::collections::HashSet<String> =
            (0..960).map(|n| start_position(n).fen()).collect();
        assert_eq!(fens.len(), 960);
        assert!(start_position(0).fen().starts_with("bbqnnrkr/"));
        assert_eq!(start_position(518).fen(), START_FEN);
        for fen in fens {
            let row = &fen[..8];
            let at = |c: char| row.match_indices(c).map(|m| m.0).collect::<Vec<_>>();
            assert!(at('b')[0] % 2 != at('b')[1] % 2, "{fen}");
            assert!(at('r')[0] < at('k')[0] && at('k')[0] < at('r')[1], "{fen}");
        }
    }
}
