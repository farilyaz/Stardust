//! Attack pairs as network inputs: which piece attacks or protects which, and on which squares.
//!
//! Everything is seen from one side: own pieces first, the board turned so that this side plays
//! up it, and mirrored when its king stands on files e to h, exactly as for the piece inputs.
//!
//! An input is (attacker, from, target, to). A piece is `side * 5 + kind` with side 0 for own and
//! kind 0 to 4 for pawn to queen. Kings are neither attackers nor targets: the side to move is
//! never evaluated in check, and the king has its buckets.
//!
//! Where two pieces always attack each other, one input says it all, so the other has no number:
//! - pieces of one kind on different sides (for pawns too): only the own piece attacks;
//! - pieces of one kind on one side (not pawns): only from the lower square to the higher;
//! - queen and rook on a line, queen and bishop on a diagonal: only the rook or bishop attacks.
//!
//! The number of an input: `BASE[attacker][target] + OFFSET[reach][from] + rank of `to` among the
//! squares of `reach` from `from``, where the reach is the attacker's on an empty board, without
//! what the rules above remove. Blocks follow each other by attacker, then target.
use crate::attacks;
use crate::board::Board;
use crate::types::*;
use std::sync::LazyLock;

const PIECES: usize = 10;
/// Reaches: 0 pawn up, 1 pawn down, 2 to 5 knight to queen, 6 to 9 the same to higher squares only.
const REACHES: usize = 10;
const NONE: u8 = REACHES as u8;

struct Tables {
    base: [[u32; PIECES]; PIECES],
    reach: [[u8; PIECES]; PIECES],
    offset: [[u32; 64]; REACHES + 1],
    /// The last, for pairs without a number, is empty.
    squares: [[Bitboard; 64]; REACHES + 1],
    rows: usize,
}

static TABLES: LazyLock<Tables> = LazyLock::new(|| {
    let mut t = Tables {
        base: [[0; PIECES]; PIECES],
        reach: [[NONE; PIECES]; PIECES],
        offset: [[0; 64]; REACHES + 1],
        squares: [[0; 64]; REACHES + 1],
        rows: 0,
    };
    let mut size = [0; REACHES];
    for (r, size) in size.iter_mut().enumerate() {
        for from in 0..64 {
            let sq = Square(from as u8);
            let all = match r {
                0 | 1 if !(8..56).contains(&from) => 0,
                0 => attacks::pawn(Color::White, sq),
                1 => attacks::pawn(Color::Black, sq),
                2 | 6 => attacks::knight(sq),
                3 | 7 => attacks::bishop(sq, 0),
                4 | 8 => attacks::rook(sq, 0),
                _ => attacks::queen(sq, 0),
            };
            let higher = !0 << from & !(1 << from);
            t.squares[r][from] = if r >= 6 { all & higher } else { all };
            t.offset[r][from] = *size;
            *size += t.squares[r][from].count_ones();
        }
    }
    let mut next = 0;
    for a in 0..PIECES {
        for b in 0..PIECES {
            let (mine, kind, other) = (a / 5, a % 5, b % 5);
            let friends = mine == b / 5;
            let r = match (kind, other) {
                (k, o) if k == o && !friends && mine == 1 => continue,
                (k, o) if k == o && friends && k > 0 => 5 + k,
                (4, 3) => 3, // on a line the rook says it
                (4, 2) => 4, // on a diagonal the bishop says it
                (0, _) => mine,
                (k, _) => 1 + k,
            };
            t.reach[a][b] = r as u8;
            t.base[a][b] = next;
            next += size[r];
        }
    }
    t.rows = next as usize;
    t
});

/// How many attack inputs there are.
pub fn rows() -> usize {
    TABLES.rows
}

/// The number of the input, or None where the target says it, or the piece does not reach that far.
/// Squares and pieces are already seen from the side: see the top of this file.
#[inline]
pub fn number(attacker: usize, from: usize, target: usize, to: usize) -> Option<u32> {
    let (row, is) = TABLES.number(attacker, from, target, to);
    is.then_some(row)
}

impl Tables {
    /// The same without a branch: a number, and whether it counts.
    #[inline(always)]
    fn number(&self, attacker: usize, from: usize, target: usize, to: usize) -> (u32, bool) {
        let r = self.reach[attacker][target] as usize;
        let squares = self.squares[r][from];
        let before = (squares & ((1 << to) - 1)).count_ones();
        (self.base[attacker][target] + self.offset[r][from] + before, squares >> to & 1 != 0)
    }
}

/// Every attack input of a position, seen from `view`.
pub fn list(board: &Board, view: Color, out: &mut Vec<u32>) {
    let mirror = crate::nnue::mirrored(board, view);
    let flip = if view == Color::White { 0 } else { 56 } ^ if mirror { 7 } else { 0 };
    let occ = board.occ();
    let piece = |c: Color, k: Kind| (c != view) as usize * 5 + k.idx();
    out.clear();
    for from in Squares(occ) {
        let Some((c, k)) = board.piece_at(from) else { continue };
        if k == Kind::King {
            continue;
        }
        let reach =
            if k == Kind::Pawn { attacks::pawn(c, from) } else { attacks::piece(k, from, occ) };
        for to in Squares(reach & occ) {
            let Some((d, o)) = board.piece_at(to) else { continue };
            if o != Kind::King {
                let (f, t) = (from.idx() ^ flip, to.idx() ^ flip);
                out.extend(number(piece(c, k), f, piece(d, o), t));
            }
        }
    }
}

/// One piece attacking or protecting another, as the board has them.
#[derive(Clone, Copy)]
pub struct Pair {
    by: u8,
    from: u8,
    on: u8,
    to: u8,
}

impl Pair {
    /// Pieces as side * 5 + kind.
    #[inline(always)]
    pub(crate) fn raw(by: u8, from: u8, on: u8, to: u8) -> Self {
        Pair { by, from, on, to }
    }

    fn new(by: (Color, Kind), from: Square, on: (Color, Kind), to: Square) -> Self {
        let piece = |(c, k): (Color, Kind)| (c.idx() * 5 + k.idx()) as u8;
        Pair { by: piece(by), from: from.0, on: piece(on), to: to.0 }
    }
}

/// A list of pairs of fixed room.
#[derive(Clone)]
pub struct Pairs {
    items: [Pair; 256],
    len: usize,
}

/// Room for the numbers of a list of pairs.
#[derive(Clone)]
pub struct Seen([u32; 256]);

impl Default for Seen {
    fn default() -> Self {
        Seen([0; 256])
    }
}

impl Default for Pairs {
    fn default() -> Self {
        Pairs { items: [Pair { by: 0, from: 0, on: 0, to: 0 }; 256], len: 0 }
    }
}

impl Pairs {
    #[inline(always)]
    pub(crate) fn push(&mut self, p: Pair) {
        self.items[self.len] = p;
        self.len += 1;
    }
    pub fn clear(&mut self) {
        self.len = 0;
    }
    /// The inputs these pairs are for `view`, whose squares are turned by `flip`, each plus
    /// `first`. Which pairs have a number is hard to foresee, so nothing here depends on it.
    #[inline]
    pub fn seen<'a>(&self, view: Color, flip: u8, first: u32, out: &'a mut Seen) -> &'a [u32] {
        let t = &*TABLES;
        let turn = if view == Color::White { 0 } else { 5 };
        let side = |p: u8| (if p >= 5 { p - turn } else { p + turn }) as usize % PIECES;
        let mut n = 0;
        for p in &self.items[..self.len] {
            let (from, to) = ((p.from ^ flip) as usize & 63, (p.to ^ flip) as usize & 63);
            let (row, is) = t.number(side(p.by), from, side(p.on), to);
            out.0[n & 255] = first + row;
            n += is as usize;
        }
        &out.0[..n]
    }
}

#[inline]
fn reach(board: &Board, (c, k): (Color, Kind), from: Square, targets: Bitboard) -> Bitboard {
    let all =
        if k == Kind::Pawn { attacks::pawn(c, from) } else { attacks::piece(k, from, board.occ()) };
    all & targets
}

/// The pairs that a move took away and those it made.
pub fn changes(old: &Board, new: &Board, gone: &mut Pairs, come: &mut Pairs) {
    let mut moved = 0;
    for c in Color::ALL {
        for k in Kind::ALL {
            moved |= old.bb(c, k) ^ new.bb(c, k);
        }
    }
    if moved == 0 {
        return;
    }
    let targets =
        |b: &Board| b.occ() & !(b.bb(Color::White, Kind::King) | b.bb(Color::Black, Kind::King));
    let (before, after) = (targets(old), targets(new));
    let add = |board: &Board, by, from, squares, out: &mut Pairs| {
        for to in Squares(squares) {
            if let Some(on) = board.piece_at(to) {
                out.push(Pair::new(by, from, on, to));
            }
        }
    };
    // Whatever stood or stands on a changed square changes all it attacks.
    for from in Squares(moved & before) {
        if let Some(by) = old.piece_at(from) {
            add(old, by, from, reach(old, by, from, before), gone);
        }
    }
    for from in Squares(moved & after) {
        if let Some(by) = new.piece_at(from) {
            add(new, by, from, reach(new, by, from, after), come);
        }
    }
    // The others change only if they reach a changed square, before or after.
    let mut near = 0;
    for sq in Squares(moved) {
        near |= old.attackers_to(sq, old.occ()) | new.attackers_to(sq, new.occ());
    }
    for from in Squares(near & !moved & before) {
        if let Some(by) = old.piece_at(from) {
            let (was, is) = (reach(old, by, from, before), reach(new, by, from, after));
            let same = was & is & !moved;
            add(old, by, from, was & !same, gone);
            add(new, by, from, is & !same, come);
        }
    }
}

/// Every pair of a position.
pub fn every(board: &Board, out: &mut Pairs) {
    let targets =
        board.occ() & !(board.bb(Color::White, Kind::King) | board.bb(Color::Black, Kind::King));
    for from in Squares(targets) {
        let Some(by) = board.piece_at(from) else { continue };
        for to in Squares(reach(board, by, from, targets)) {
            if let Some(on) = board.piece_at(to) {
                out.push(Pair::new(by, from, on, to));
            }
        }
    }
}

/// Prints the sorted inputs of every position of a file, White's view then Black's, for comparing
/// with the trainer.
pub fn print(path: &str) -> Result<(), String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let mut inputs = Vec::new();
    for line in text.lines() {
        let board = Board::from_fen(line.split('|').next().unwrap_or(""))?;
        let sides = Color::ALL.map(|view| {
            list(&board, view, &mut inputs);
            inputs.sort_unstable();
            inputs.iter().map(u32::to_string).collect::<Vec<_>>().join(" ")
        });
        println!("{}", sides.join(";"));
    }
    Ok(())
}

/// How many inputs are on, and how many change with a legal move, over the positions of a file.
pub fn measure(path: &str) -> Result<(), String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let (mut on, mut changed, mut most, mut n, mut moves, mut quiet) = (0, 0, 0, 0, 0, [0; 2]);
    let mut turned = 0;
    let (mut now, mut then) = (Vec::new(), Vec::new());
    for line in text.lines() {
        let Ok(board) = Board::from_fen(line.split('|').next().unwrap_or("")) else { continue };
        for view in Color::ALL {
            list(&board, view, &mut now);
            now.sort_unstable();
            (on, most, n) = (on + now.len(), most.max(now.len()), n + 1);
            for &m in board.legal_moves().iter() {
                let mut next = board;
                next.make_move(m);
                if crate::nnue::mirrored(&next, view) != crate::nnue::mirrored(&board, view) {
                    turned += 1;
                    continue;
                }
                list(&next, view, &mut then);
                let gone = now.iter().filter(|x| !then.contains(x)).count();
                let new = then.iter().filter(|x| now.binary_search(x).is_err()).count();
                changed += gone + new;
                moves += 1;
                if m.is_quiet() {
                    quiet = [quiet[0] + gone + new, quiet[1] + 1];
                }
            }
        }
    }
    let per = |a: usize, b: usize| a as f64 / b.max(1) as f64;
    println!("{} attack inputs", rows());
    println!("on: {:.1} a side, at most {most}", per(on, n));
    println!(
        "changed by a move: {:.1}, by a quiet one {:.1}",
        per(changed, moves),
        per(quiet[0], quiet[1])
    );
    println!("moves that mirror the board: {:.2}%", 100.0 * per(turned, moves + turned));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_number_is_used_once() {
        let mut seen = vec![false; rows()];
        for (a, b) in (0..PIECES).flat_map(|a| (0..PIECES).map(move |b| (a, b))) {
            for (from, to) in (0..64).flat_map(|f| (0..64).map(move |t| (f, t))) {
                if let Some(i) = number(a, from, b, to) {
                    assert!(!std::mem::replace(&mut seen[i as usize], true), "{a} {from} {b} {to}");
                }
            }
        }
        assert!(seen.iter().all(|&s| s));
    }

    #[test]
    fn both_sides_see_a_turned_board_alike() {
        // The same position with colours and ranks exchanged.
        let a = Board::from_fen(
            "r1bqk2r/ppp2ppp/2n2n2/3pp3/1b1PP3/2N2N2/PPP2PPP/R1BQKB1R w KQkq - 0 6",
        );
        let b = Board::from_fen(
            "r1bqkb1r/ppp2ppp/2n2n2/1B1pp3/3PP3/2N2N2/PPP2PPP/R1BQK2R b KQkq - 0 6",
        );
        let (a, b) = (a.unwrap(), b.unwrap());
        let (mut x, mut y) = (Vec::new(), Vec::new());
        for view in Color::ALL {
            list(&a, view, &mut x);
            list(&b, !view, &mut y);
            x.sort_unstable();
            y.sort_unstable();
            assert_eq!(x, y);
            assert!(x.len() > 20);
        }
    }

    #[test]
    fn mutual_attacks_count_once() {
        let board = Board::from_fen("4k3/8/8/q2r4/8/8/8/R2QK3 w - - 0 1").unwrap();
        let mut x = Vec::new();
        list(&board, Color::White, &mut x);
        // Ra1-Qa5, Qd1-Rd5, Ra1-Qd1 and Qa5-Rd5, each once; Qa5-Ke1 is no input.
        assert_eq!(x.len(), 4);
    }
}
