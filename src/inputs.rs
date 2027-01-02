//! All inputs of the v5 network, numbered in one row of tables.
//!
//! Seen from one side as in `pairs.rs`: own pieces first, the board turned so that this side plays
//! up it, and mirrored when its king stands on files e to h. Kinds are 0 to 5 for pawn to king.
//!
//! | First row | Rows | Table |
//! |---|---|---|
//! | 0 | 90,112 | Pieces: `((king_slot * 4 + class) * 11 + plane) * 64 + square`; the plane is the kind for own pieces, 6 + kind for others, and 5 for both kings |
//! | 90,112 | 54,236 | Attack pairs, `pairs.rs` |
//! | 144,348 | 1,280 | Verdicts: `((verdict * 2 + side) * 5 + kind) * 64 + square` |
//! | 145,628 | 1,488 | Pawn pairs |
//! | 147,116 | 96 | Passed pawns: `side * 48 + square - 8` |
//! | 147,212 | 2,998 | Material |
//!
//! A wide network has 49,840 more rows from 150,210 on, those of `behind.rs`: 200,050 in all.
//!
//! **Class** of a side: 2 if the opponent has a queen, plus 1 if its rooks count twice and its
//! minor pieces once make 5 or more.
//!
//! **Verdicts**, from who attacks and protects a piece now, whoever is to move; not for kings.
//! 0, lost: attacked by a cheaper piece, or attacked and not protected. 1, even: not lost, and
//! attacked by a piece of the same worth. Knights and bishops are worth the same, and a king
//! attacks only what is not protected, as the rule for lost already has it. Pins and pieces behind
//! others are left out. No row for any other piece.
//!
//! **Pawn pairs**: pawns are `side * 48 + square - 8`. A row for each two of them, the lower number
//! first, on the same or neighbouring files and on different squares, in order of the first and
//! then of the second.
//!
//! **Passed**: no opposing pawn further up on its own file or a neighbouring one.
//!
//! **Material**: with `sign = min(knights, 2) + 3 min(bishops, 2) + 9 min(rooks, 2) + 27 min(queens, 1)`
//! of each side, `own sign * 54 + other sign`; then 2,916 `+ own pawns * 9 + other pawns`; and 2,997
//! if each side has just one bishop and they stand on squares of different colours.
use crate::attacks;
use crate::behind;
use crate::board::Board;
use crate::nnue::{king_slot, mirrored};
use crate::pairs;
use crate::types::*;
use std::sync::LazyLock;

pub const PAIRS: usize = 90_112;
pub const VERDICTS: usize = PAIRS + 54_236;
pub const PAWNS: usize = VERDICTS + 1_280;
pub const PASSED: usize = PAWNS + 1_488;
pub const MATERIAL: usize = PASSED + 96;
pub const ROWS: usize = MATERIAL + 2_998;
/// The rows of a wide network.
pub const WIDE: usize = ROWS + behind::ROWS;
const DARK: Bitboard = 0xAA55_AA55_AA55_AA55;
const NONE: u16 = u16::MAX;

/// The row of two pawns, the lower number first.
static PAWN_PAIRS: LazyLock<Vec<[u16; 96]>> = LazyLock::new(|| {
    let mut next = 0;
    (0..96)
        .map(|p| {
            std::array::from_fn(|q| {
                if q <= p || p % 48 == q % 48 || (p % 8).abs_diff(q % 8) > 1 {
                    return NONE;
                }
                next += 1;
                next - 1
            })
        })
        .collect()
});

/// What a colour attacks with its pawns, then with minor pieces, rooks, queens and the king.
fn tiers(board: &Board, c: Color) -> [Bitboard; 5] {
    let mut t = [0; 5];
    for (k, tier) in Kind::ALL.into_iter().zip([0, 1, 1, 2, 3, 4]) {
        for sq in Squares(board.bb(c, k)) {
            t[tier] |= match k {
                Kind::Pawn => attacks::pawn(c, sq),
                Kind::King => attacks::king(sq),
                _ => attacks::piece(k, sq, board.occ()),
            };
        }
    }
    t
}

/// The pieces of each colour whose exchange is lost, and those whose exchange is even.
pub fn verdicts(board: &Board) -> [[Bitboard; 2]; 2] {
    let by = Color::ALL.map(|c| tiers(board, c));
    Color::ALL.map(|c| {
        let (theirs, ours) = (&by[(!c).idx()], &by[c.idx()]);
        let kinds = [
            board.bb(c, Kind::Pawn),
            board.bb(c, Kind::Knight) | board.bb(c, Kind::Bishop),
            board.bb(c, Kind::Rook),
            board.bb(c, Kind::Queen),
        ];
        let any = |t: &[Bitboard]| t.iter().fold(0, |a, b| a | b);
        let (attacked, protected) = (any(theirs), any(ours));
        let (mut lost, mut even) = (0, 0);
        for (i, pieces) in kinds.into_iter().enumerate() {
            let gone = pieces & (any(&theirs[..i]) | attacked & !protected);
            lost |= gone;
            even |= pieces & theirs[i] & !gone;
        }
        [lost, even]
    })
}

/// The class of the material that `view` faces.
pub fn class(board: &Board, view: Color) -> usize {
    let n = |k| board.bb(!view, k).count_ones();
    let heavy = 2 * n(Kind::Rook) + n(Kind::Knight) + n(Kind::Bishop) >= 5;
    2 * (n(Kind::Queen) > 0) as usize + heavy as usize
}

fn sign(board: &Board, c: Color) -> usize {
    let n = |k, most| (board.bb(c, k).count_ones() as usize).min(most);
    n(Kind::Knight, 2) + 3 * n(Kind::Bishop, 2) + 9 * n(Kind::Rook, 2) + 27 * n(Kind::Queen, 1)
}

/// The set of small layers for the side to move.
pub fn stack(board: &Board) -> usize {
    let queen = |c| (board.bb(c, Kind::Queen) != 0) as usize;
    crate::nnue::bucket(board) + 8 * queen(board.stm) + 16 * queen(!board.stm)
}

#[inline]
fn flip(board: &Board, view: Color) -> u8 {
    (if view == Color::White { 0 } else { 56 }) ^ if mirrored(board, view) { 7 } else { 0 }
}

/// A table (0 pieces, 1 lost, 2 even), and the piece it speaks of.
type Mark = (u8, Color, Kind, u8);

/// What a move changes, before it is seen from a side.
#[derive(Clone, Default)]
pub struct Change {
    gone: pairs::Pairs,
    come: pairs::Pairs,
    /// The same for `behind`, of wide networks only.
    wide: bool,
    gone_behind: behind::Pairs,
    come_behind: behind::Pairs,
    /// The boards `judged` belongs to, by their hash.
    keys: [u64; 2],
    judged: [[[Bitboard; 2]; 2]; 2],
    /// Pieces that left or came, and verdicts that ended or began: table, colour, kind, square.
    left: Vec<Mark>,
    came: Vec<Mark>,
    seen: pairs::Seen,
    pawns: bool,
    material: bool,
    none: bool,
}

impl Change {
    pub fn between(&mut self, old: &Board, new: &Board, wide: bool) {
        let same = |k| Color::ALL.into_iter().all(|c| old.bb(c, k) == new.bb(c, k));
        self.none = Kind::ALL.into_iter().all(same);
        if self.none {
            return;
        }
        self.gone.clear();
        self.come.clear();
        pairs::changes(old, new, &mut self.gone, &mut self.come);
        self.wide = wide;
        if wide {
            self.gone_behind.clear();
            self.come_behind.clear();
            behind::changes(old, new, &mut self.gone_behind, &mut self.come_behind);
        }
        // The position before is usually the one after of the last update.
        let known = self.keys.iter().position(|&k| k == old.hash && k != 0);
        let was = known.map_or_else(|| verdicts(old), |i| self.judged[i]);
        self.judged = [was, verdicts(new)];
        self.keys = [old.hash, new.hash];
        self.left.clear();
        self.came.clear();
        for c in Color::ALL {
            let ([lost, even], [lost_now, even_now]) =
                (self.judged[0][c.idx()], self.judged[1][c.idx()]);
            let any = lost ^ lost_now | even ^ even_now;
            for k in Kind::ALL {
                let (x, y) = (old.bb(c, k), new.bb(c, k));
                if x == y && any & x == 0 {
                    continue;
                }
                let mut mark = |table, was: Bitboard, is: Bitboard| {
                    Squares(was & !is).for_each(|sq| self.left.push((table, c, k, sq.0)));
                    Squares(is & !was).for_each(|sq| self.came.push((table, c, k, sq.0)));
                };
                mark(0, x, y);
                mark(1, x & lost, y & lost_now);
                mark(2, x & even, y & even_now);
            }
        }
        self.pawns = !same(Kind::Pawn);
        self.material = Color::ALL.into_iter().any(|c| {
            Kind::ALL.into_iter().any(|k| old.bb(c, k).count_ones() != new.bb(c, k).count_ones())
        });
    }

    /// The rows that go and come for `view`. False if the board is mirrored now and was not, or
    /// the other way round: then every row is another one.
    pub fn rows(
        &mut self,
        old: &Board,
        new: &Board,
        view: Color,
        mut gone: impl FnMut(u32),
        mut come: impl FnMut(u32),
    ) -> bool {
        if self.none {
            return true;
        }
        let f = flip(old, view);
        if f != flip(new, view) {
            return false;
        }
        let first = PAIRS as u32;
        self.gone.seen(view, f, first, &mut self.seen).iter().for_each(|&x| gone(x));
        self.come.seen(view, f, first, &mut self.seen).iter().for_each(|&x| come(x));
        if self.wide {
            self.gone_behind.seen(view, f, ROWS as u32, &mut gone);
            self.come_behind.seen(view, f, ROWS as u32, &mut come);
        }
        let (a, b) = (block(old, view), block(new, view));
        // In another block every piece has another row, so the changed ones are not enough.
        let mark = |block, &(table, c, k, sq): &Mark| match table {
            0 if a != b => None,
            0 => Some(piece(block, view, c, k, sq ^ f)),
            v => Some(verdict(v as usize - 1, view, c, k, sq ^ f)),
        };
        self.left.iter().filter_map(|m| mark(a, m)).for_each(&mut gone);
        self.came.iter().filter_map(|m| mark(b, m)).for_each(&mut come);
        if a != b {
            for (c, k) in Color::ALL.into_iter().flat_map(|c| Kind::ALL.map(|k| (c, k))) {
                Squares(old.bb(c, k)).for_each(|sq| gone(piece(a, view, c, k, sq.0 ^ f)));
                Squares(new.bb(c, k)).for_each(|sq| come(piece(b, view, c, k, sq.0 ^ f)));
            }
        }
        if self.pawns {
            let (x, y) = (Pawns::of(old, view, f), Pawns::of(new, view, f));
            x.unlike(&y, &mut gone);
            y.unlike(&x, &mut come);
        }
        if self.material {
            material(old, view, &mut gone);
            material(new, view, &mut come);
        }
        true
    }
}

fn block(board: &Board, view: Color) -> usize {
    (king_slot(board, view) * 4 + class(board, view)) * 11
}

#[inline]
fn piece(block: usize, view: Color, c: Color, k: Kind, seen: u8) -> u32 {
    let plane = if k == Kind::King { 5 } else { (c != view) as usize * 6 + k.idx() };
    ((block + plane) * 64 + seen as usize) as u32
}

#[inline]
fn verdict(v: usize, view: Color, c: Color, k: Kind, seen: u8) -> u32 {
    (VERDICTS + ((v * 2 + (c != view) as usize) * 5 + k.idx()) * 64 + seen as usize) as u32
}

/// The pawns as a side sees them, its own first, and which of them are passed.
pub(crate) struct Pawns {
    set: [Bitboard; 2],
    passed: [Bitboard; 2],
}

/// Squares on the same or a neighbouring file.
fn beside(files: Bitboard) -> Bitboard {
    files | files << 1 & !0x0101_0101_0101_0101 | files >> 1 & !0x8080_8080_8080_8080
}

impl Pawns {
    fn of(board: &Board, view: Color, flip: u8) -> Self {
        Pawns::seen([board.bb(view, Kind::Pawn), board.bb(!view, Kind::Pawn)], flip)
    }

    /// From a side's own pawns and the others.
    pub(crate) fn seen(pawns: [Bitboard; 2], flip: u8) -> Self {
        let turned = |x: Bitboard| {
            let x = if flip & 56 != 0 { x.swap_bytes() } else { x };
            if flip & 7 != 0 {
                x.swap_bytes().reverse_bits()
            } else {
                x
            }
        };
        let set = pawns.map(turned);
        let passed = std::array::from_fn(|side| {
            // Files a rival pawn guards, from its rank on towards where it came from.
            let mut held = beside(set[1 - side]);
            for by in [8, 16, 32] {
                held |= if side == 0 { held >> by } else { held << by };
            }
            set[side] & !if side == 0 { held >> 8 } else { held << 8 }
        });
        Pawns { set, passed }
    }

    /// The rows on here and not in `other`: only pairs with a pawn that is not there.
    pub(crate) fn unlike(&self, other: &Pawns, out: &mut impl FnMut(u32)) {
        let table = &**PAWN_PAIRS;
        let mut left = self.set;
        for side in 0..2 {
            for sq in Squares(self.set[side] & !other.set[side]) {
                left[side] &= !sq.bb();
                let p = side * 48 + sq.idx() - 8;
                let near = beside(0x0101_0101_0101_0101 << sq.file());
                for (s, pawns) in left.into_iter().enumerate() {
                    for to in Squares(pawns & near & !sq.bb()) {
                        let q = s * 48 + to.idx() - 8;
                        out(PAWNS as u32 + table[p.min(q)][p.max(q)] as u32);
                    }
                }
            }
            for sq in Squares(self.passed[side] & !other.passed[side]) {
                out((PASSED + side * 48 + sq.idx() - 8) as u32);
            }
        }
    }
}

fn material(board: &Board, view: Color, out: &mut impl FnMut(u32)) {
    let mut add = |x: usize| out(x as u32);
    add(MATERIAL + sign(board, view) * 54 + sign(board, !view));
    let count = |c| board.bb(c, Kind::Pawn).count_ones() as usize;
    add(MATERIAL + 2_916 + count(view) * 9 + count(!view));
    let [a, b] = Color::ALL.map(|c| board.bb(c, Kind::Bishop));
    if a.count_ones() == 1 && b.count_ones() == 1 && (a & DARK == 0) != (b & DARK == 0) {
        add(MATERIAL + 2_997);
    }
}

/// Every row that is on for `view`, table by table.
pub fn list(board: &Board, view: Color, wide: bool, out: &mut Vec<u32>) {
    let flip =
        if view == Color::White { 0 } else { 56 } ^ if mirrored(board, view) { 7 } else { 0 };
    pairs::list(board, view, out);
    out.iter_mut().for_each(|f| *f += PAIRS as u32);
    let mut add = |f: usize| out.push(f as u32);

    let block = (king_slot(board, view) * 4 + class(board, view)) * 11;
    let judged = verdicts(board);
    for sq in Squares(board.occ()) {
        let Some((c, k)) = board.piece_at(sq) else { continue };
        let (other, seen) = ((c != view) as usize, sq.idx() ^ flip);
        let plane = if k == Kind::King { 5 } else { other * 6 + k.idx() };
        add((block + plane) * 64 + seen);
        for (v, pieces) in judged[c.idx()].iter().enumerate() {
            if pieces >> sq.idx() & 1 != 0 {
                add(VERDICTS + ((v * 2 + other) * 5 + k.idx()) * 64 + seen);
            }
        }
    }

    let pawns = |c: Color| Squares(board.bb(c, Kind::Pawn)).map(move |sq| sq.idx() ^ flip);
    let mut all: Vec<usize> = pawns(view).map(|s| s - 8).collect();
    all.extend(pawns(!view).map(|s| s + 40));
    all.sort_unstable();
    for (i, &p) in all.iter().enumerate() {
        for &q in &all[i + 1..] {
            if PAWN_PAIRS[p][q] != NONE {
                add(PAWNS + PAWN_PAIRS[p][q] as usize);
            }
        }
        let ahead = |q: usize| if p < 48 { q % 48 / 8 > p / 8 } else { q / 8 < p % 48 / 8 };
        let stopped =
            all.iter().any(|&q| q / 48 != p / 48 && ahead(q) && (q % 8).abs_diff(p % 8) < 2);
        if !stopped {
            add(PASSED + p);
        }
    }

    add(MATERIAL + sign(board, view) * 54 + sign(board, !view));
    let count = |c| board.bb(c, Kind::Pawn).count_ones() as usize;
    add(MATERIAL + 2_916 + count(view) * 9 + count(!view));
    let [a, b] = Color::ALL.map(|c| board.bb(c, Kind::Bishop));
    if a.count_ones() == 1 && b.count_ones() == 1 && (a & DARK == 0) != (b & DARK == 0) {
        add(MATERIAL + 2_997);
    }
    if wide {
        let mut more = behind::Pairs::default();
        behind::every(board, &mut more);
        more.seen(view, flip as u8, ROWS as u32, |x| out.push(x));
    }
}

fn boards(path: &str) -> Result<Vec<Board>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    text.lines().map(|l| Board::from_fen(l.split('|').next().unwrap_or(""))).collect()
}

/// Prints the sorted rows of every position of a file, White's view then Black's.
pub fn print(path: &str, wide: bool) -> Result<(), String> {
    let mut rows = Vec::new();
    for board in boards(path)? {
        let sides = Color::ALL.map(|view| {
            list(&board, view, wide, &mut rows);
            rows.sort_unstable();
            rows.iter().map(u32::to_string).collect::<Vec<_>>().join(" ")
        });
        println!("{}", sides.join(";"));
    }
    Ok(())
}

/// Rows on, and rows changed by a legal move, for each table; and how often each class comes up.
pub fn measure(path: &str) -> Result<(), String> {
    const FROM: [usize; 9] =
        [0, PAIRS, VERDICTS, PAWNS, PASSED, MATERIAL, ROWS, WIDE - 8_400, WIDE];
    let table = |f: u32| FROM.iter().rposition(|&x| x <= f as usize).unwrap_or(0);
    let (mut on, mut changed, mut classes) = ([0; 9], [0; 9], [0; 4]);
    let (mut n, mut moves, mut moved_block) = (0, 0, 0);
    let (mut now, mut then) = (Vec::new(), Vec::new());
    for board in boards(path)? {
        for view in Color::ALL {
            list(&board, view, true, &mut now);
            now.iter().for_each(|&f| on[table(f)] += 1);
            classes[class(&board, view)] += 1;
            n += 1;
            for &m in board.legal_moves().iter() {
                let mut next = board;
                next.make_move(m);
                moves += 1;
                if (king_slot(&next, view), class(&next, view), mirrored(&next, view))
                    != (king_slot(&board, view), class(&board, view), mirrored(&board, view))
                {
                    moved_block += 1;
                    continue;
                }
                list(&next, view, true, &mut then);
                now.iter().filter(|f| !then.contains(f)).for_each(|&f| changed[table(f)] += 1);
                then.iter().filter(|f| !now.contains(f)).for_each(|&f| changed[table(f)] += 1);
            }
        }
    }
    println!("{:14} {:>8} {:>8} {:>8}", "table", "rows", "on", "changed");
    for (i, name) in [
        "pieces",
        "attack pairs",
        "verdicts",
        "pawn pairs",
        "passed",
        "material",
        "through",
        "kings",
    ]
    .iter()
    .enumerate()
    {
        let (a, b) = (on[i] as f64 / n as f64, changed[i] as f64 / (moves - moved_block) as f64);
        println!("{name:14} {:8} {a:8.2} {b:8.2}", FROM[i + 1] - FROM[i]);
    }
    println!("classes: {:?} %", classes.map(|c| c * 100 / n));
    println!(
        "moves to another block of piece rows: {:.1}%",
        100.0 * moved_block as f64 / moves as f64
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tables_have_the_sizes_they_claim() {
        assert_eq!(pairs::rows(), VERDICTS - PAIRS);
        assert_eq!(PAWN_PAIRS.iter().flatten().filter(|&&x| x != NONE).count(), PASSED - PAWNS);
        assert_eq!((ROWS, WIDE), (150_210, 200_050));
    }

    #[test]
    fn verdicts_of_known_positions() {
        let of = |fen: &str| verdicts(&Board::from_fen(fen).unwrap());
        // A pawn attacks a protected knight: lost. The pawn, attacked by nobody, is fine.
        let v = of("4k3/8/3p4/4N3/3P4/8/8/4K3 w - - 0 1");
        assert_eq!(v, [[Square(36).bb(), 0], [0, 0]]);
        // Two rooks face each other, White's protected by its king and Black's by nobody.
        let v = of("3rk3/8/8/8/8/8/8/3RK3 w - - 0 1");
        assert_eq!(v, [[0, Square(3).bb()], [0, Square(59).bb()]]);
        let v = of("3r2k1/8/8/8/8/8/8/3RK3 w - - 0 1");
        assert_eq!(v, [[0, Square(3).bb()], [Square(59).bb(), 0]]);
    }

    #[test]
    fn changes_lead_from_one_list_to_the_next() {
        let (mut seed, mut change) = (7u64, Change::default());
        let (mut rows, mut want) = (Vec::new(), Vec::new());
        for _ in 0..60 {
            let mut board = Board::startpos();
            for _ in 0..200 {
                let moves = board.legal_moves();
                if moves.is_empty() {
                    break;
                }
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let old = board;
                board.make_move(moves[seed as usize % moves.len()]);
                change.between(&old, &board, true);
                for view in Color::ALL {
                    list(&old, view, true, &mut rows);
                    let (mut gone, mut come) = (Vec::new(), Vec::new());
                    if !change.rows(&old, &board, view, |x| gone.push(x), |x| come.push(x)) {
                        continue;
                    }
                    for x in gone {
                        let at = rows.iter().position(|&r| r == x).expect("it was on");
                        rows.swap_remove(at);
                    }
                    rows.extend(come);
                    list(&board, view, true, &mut want);
                    rows.sort_unstable();
                    want.sort_unstable();
                    assert_eq!(rows, want, "{}", board.fen());
                }
            }
        }
    }

    #[test]
    fn both_sides_see_a_turned_board_alike() {
        let a = "r2q1rk1/1b2bppp/p3pn2/1p1pN3/3P1B2/P1NB4/1PP2PPP/R2QR1K1 w - - 2 13";
        let b = "r2qr1k1/1pp2ppp/p1nb4/3p1b2/1P1Pn3/P3PN2/1B2BPPP/R2Q1RK1 b - - 2 13";
        let (a, b) = (Board::from_fen(a).unwrap(), Board::from_fen(b).unwrap());
        let (mut x, mut y) = (Vec::new(), Vec::new());
        for view in Color::ALL {
            list(&a, view, true, &mut x);
            list(&b, !view, true, &mut y);
            x.sort_unstable();
            y.sort_unstable();
            assert_eq!(x, y);
            assert!(x.windows(2).all(|w| w[0] < w[1]) && (x[x.len() - 1] as usize) < WIDE);
        }
    }
}
