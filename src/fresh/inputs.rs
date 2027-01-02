//! What a move changes in the version 5 network's inputs, read off two positions that already
//! know who attacks what. The inputs themselves are those of `crate::inputs`.
use super::state::State;
use crate::inputs::{Pawns, MATERIAL, PAIRS, VERDICTS};
use crate::nnue::{Accumulator, Network, Rows};
use crate::pairs::{Pair, Pairs, Seen};
use crate::types::*;

const KING: usize = 5;

/// Room for the lists, kept between calls.
#[derive(Default)]
pub struct Work {
    gone: Pairs,
    come: Pairs,
    seen: Seen,
    adds: Rows,
    subs: Rows,
    /// Verdicts that ended or began: which, piece and square.
    marks: [Vec<(u8, u8, u8)>; 2],
}

/// The pieces of each side whose exchange is lost, and those whose exchange is even.
#[inline(always)]
pub(super) fn verdicts(s: &State) -> [[Bitboard; 2]; 2] {
    let k = &s.kinds;
    [0, 1].map(|side| {
        let (theirs, held, ours) = (&s.seen[1 - side], s.all_seen(side), s.sides[side]);
        let kinds = [k[0], k[1] | k[2], k[3], k[4]].map(|x| x & ours);
        let cheaper = [0, theirs[0], theirs[0] | theirs[1], theirs[0] | theirs[1] | theirs[2]];
        let bare = (cheaper[3] | theirs[3] | theirs[4]) & !held;
        let (mut lost, mut even) = (0, 0);
        for i in 0..4 {
            let gone = kinds[i] & (cheaper[i] | bare);
            lost |= gone;
            even |= kinds[i] & theirs[i] & !gone;
        }
        [lost, even]
    })
}

#[inline(always)]
fn flip(s: &State, view: usize) -> u8 {
    (56 * view as u8) ^ if s.king(view).file() >= 4 { 7 } else { 0 }
}

/// Where the piece rows of `view` begin: by its king's square and the other side's material.
#[inline(always)]
fn block(s: &State, view: usize, flip: u8) -> u32 {
    let king = (s.king(view).0 ^ flip) as u32;
    let n = |kind| s.of(1 - view, kind).count_ones();
    let class = 2 * (n(4) > 0) as u32 + (2 * n(3) + n(1) + n(2) >= 5) as u32;
    ((king / 8 * 4 + king % 8) * 4 + class) * 11
}

/// The row of a piece, which is side * 6 + kind, in a block.
#[inline(always)]
fn piece_row(block: u32, view: usize, piece: u8, seen: u8) -> u32 {
    let (side, kind) = (piece as u32 / 6, piece as u32 % 6);
    let plane = if kind == 5 { 5 } else { (side ^ view as u32) * 6 + kind };
    (block + plane) * 64 + seen as u32
}

fn material(s: &State, view: usize, out: &mut impl FnMut(u32)) {
    let sign = |side| {
        let n = |kind, most| s.of(side, kind).count_ones().min(most);
        n(1, 2) + 3 * n(2, 2) + 9 * n(3, 2) + 27 * n(4, 1)
    };
    let first = MATERIAL as u32;
    out(first + sign(view) * 54 + sign(1 - view));
    let pawns = |side| s.of(side, 0).count_ones();
    out(first + 2_916 + pawns(view) * 9 + pawns(1 - view));
    const DARK: Bitboard = 0xAA55_AA55_AA55_AA55;
    let (a, b) = (s.of(0, 2), s.of(1, 2));
    if a.count_ones() == 1 && b.count_ones() == 1 && (a & DARK == 0) != (b & DARK == 0) {
        out(first + 2_997);
    }
}

/// A piece as the attack pairs number it: side * 5 + kind.
#[inline(always)]
fn in_pairs(piece: u8) -> u8 {
    piece - (piece >= 6) as u8
}

impl Work {
    /// The attack pairs that end and begin. Only pieces that moved, whose reach was renewed, or that
    /// attack a changed square can have any.
    #[inline(always)]
    fn pairs(&mut self, old: &State, new: &State) {
        self.gone.clear();
        self.come.clear();
        let targets = |s: &State| s.occ() & !s.kinds[KING];
        let (before, after, moved) = (targets(old), targets(new), new.moved);
        let k = [0, 1].map(|i| old.kinds[i] & new.kinds[i]);
        let mut near = new.touched;
        for sq in Squares(moved) {
            near |= crate::attacks::knight(sq) & k[1]
                | crate::attacks::pawn(Color::Black, sq) & k[0] & new.sides[0]
                | crate::attacks::pawn(Color::White, sq) & k[0] & new.sides[1];
        }
        let add = |s: &State, from: Square, to: Bitboard, out: &mut Pairs| {
            let by = in_pairs(s.at[from.idx()]);
            for to in Squares(to) {
                out.push(Pair::raw(by, from.0, in_pairs(s.at[to.idx()]), to.0));
            }
        };
        for from in Squares(moved & before) {
            add(old, from, old.reach[from.idx()] & before, &mut self.gone);
        }
        for from in Squares(moved & after) {
            add(new, from, new.reach[from.idx()] & after, &mut self.come);
        }
        for from in Squares(near & !moved & before) {
            let (was, is) = (old.reach[from.idx()] & before, new.reach[from.idx()] & after);
            let same = was & is & !moved;
            add(old, from, was & !same, &mut self.gone);
            add(new, from, is & !same, &mut self.come);
        }
    }

    /// Brings the first layer's sums from `old` to `new`, one move later.
    pub fn update(
        &mut self,
        net: &Network,
        old: &State,
        new: &State,
        from: &Accumulator,
        to: &mut Accumulator,
    ) {
        if new.moved == 0 {
            to.0.copy_from_slice(&from.0);
            return;
        }
        let h = net.hidden;
        self.pairs(old, new);
        let (was, is) = (verdicts(old), verdicts(new));
        self.marks.iter_mut().for_each(Vec::clear);
        let same = !new.moved;
        for side in 0..2 {
            for v in 0..2 {
                let (a, b) = (was[side][v], is[side][v]);
                for sq in Squares(a & !(b & same)) {
                    self.marks[0].push((v as u8, old.at[sq.idx()], sq.0));
                }
                for sq in Squares(b & !(a & same)) {
                    self.marks[1].push((v as u8, new.at[sq.idx()], sq.0));
                }
            }
        }
        let pawns = old.pawn_key != new.pawn_key;
        let taken = old.occ().count_ones() != new.occ().count_ones()
            || old.kinds[0].count_ones() != new.kinds[0].count_ones();
        for view in 0..2 {
            let f = flip(old, view);
            let sums = &mut to.0[view * h..][..h];
            if f != flip(new, view) {
                refresh(net, new, view, &mut self.adds, &mut self.subs, sums);
                continue;
            }
            self.adds.clear();
            self.subs.clear();
            let (adds, subs) = (&mut self.adds, &mut self.subs);
            let mut come = |x| {
                net.fetch(x);
                adds.push(x)
            };
            let mut gone = |x| {
                net.fetch(x);
                subs.push(x)
            };
            let color = Color::ALL[view];
            let first = PAIRS as u32;
            self.gone.seen(color, f, first, &mut self.seen).iter().for_each(|&x| gone(x));
            self.come.seen(color, f, first, &mut self.seen).iter().for_each(|&x| come(x));
            let (a, b) = (block(old, view, f), block(new, view, f));
            // In another block every piece has another row.
            let (out, into) = if a == b {
                (new.moved & old.occ(), new.moved & new.occ())
            } else {
                (old.occ(), new.occ())
            };
            Squares(out).for_each(|sq| gone(piece_row(a, view, old.at[sq.idx()], sq.0 ^ f)));
            Squares(into).for_each(|sq| come(piece_row(b, view, new.at[sq.idx()], sq.0 ^ f)));
            let verdict = |&(v, piece, sq): &(u8, u8, u8)| {
                let side = (piece / 6) as u32 ^ view as u32;
                let kind = (piece % 6) as u32;
                VERDICTS as u32 + ((v as u32 * 2 + side) * 5 + kind) * 64 + (sq ^ f) as u32
            };
            self.marks[0].iter().map(verdict).for_each(&mut gone);
            self.marks[1].iter().map(verdict).for_each(&mut come);
            if pawns {
                let of = |s: &State| Pawns::seen([s.of(view, 0), s.of(1 - view, 0)], f);
                let (x, y) = (of(old), of(new));
                x.unlike(&y, &mut gone);
                y.unlike(&x, &mut come);
            }
            if taken {
                material(old, view, &mut gone);
                material(new, view, &mut come);
            }
            net.join(&from.0[view * h..][..h], sums, &self.adds, &self.subs);
        }
    }

    /// The sums of a position from nothing.
    pub fn refresh(&mut self, net: &Network, s: &State, to: &mut Accumulator) {
        for view in 0..2 {
            let sums = &mut to.0[view * net.hidden..][..net.hidden];
            refresh(net, s, view, &mut self.adds, &mut self.subs, sums);
        }
    }
}

fn refresh(
    net: &Network,
    s: &State,
    view: usize,
    adds: &mut Rows,
    subs: &mut Rows,
    to: &mut [i16],
) {
    adds.clear();
    subs.clear();
    let f = flip(s, view);
    let b = block(s, view, f);
    Squares(s.occ()).for_each(|sq| adds.push(piece_row(b, view, s.at[sq.idx()], sq.0 ^ f)));
    let mut all = Pairs::default();
    let targets = s.occ() & !s.kinds[KING];
    for from in Squares(targets) {
        for t in Squares(s.reach[from.idx()] & targets) {
            let (by, on) = (in_pairs(s.at[from.idx()]), in_pairs(s.at[t.idx()]));
            all.push(Pair::raw(by, from.0, on, t.0));
        }
    }
    let mut seen = Seen::default();
    all.seen(Color::ALL[view], f, PAIRS as u32, &mut seen).iter().for_each(|&x| adds.push(x));
    for (side, [lost, even]) in verdicts(s).into_iter().enumerate() {
        for (v, set) in [lost, even].into_iter().enumerate() {
            for sq in Squares(set) {
                let side = (side ^ view) as u32;
                let kind = s.kind_on(sq) as u32;
                adds.push(
                    VERDICTS as u32 + ((v as u32 * 2 + side) * 5 + kind) * 64 + (sq.0 ^ f) as u32,
                );
            }
        }
    }
    let pawns = Pawns::seen([s.of(view, 0), s.of(1 - view, 0)], f);
    pawns.unlike(&Pawns::seen([0; 2], f), &mut |x| adds.push(x));
    material(s, view, &mut |x| adds.push(x));
    net.join(&net.feature_biases, to, adds, subs);
}

/// The set of small layers for the side to move.
#[inline(always)]
pub fn stack(s: &State) -> usize {
    let queen = |side| (s.of(side, 4) != 0) as usize;
    let few = (s.occ().count_ones() as usize).saturating_sub(2).min(31) / 4;
    few + 8 * queen(s.us()) + 16 * queen(1 - s.us())
}

/// Names of the families that `family_rows` sorts the inputs into. The first `WHOLE` make up all of
/// them, the others are parts of those.
pub const FAMILIES: [&str; 25] = [
    "pieces on squares",
    "pairs: we attack them",
    "pairs: we protect ours",
    "pairs: they attack us",
    "pairs: they protect theirs",
    "verdicts: lost",
    "verdicts: even",
    "pawn pairs",
    "passed pawns",
    "material",
    "of pieces: the two kings",
    "of pieces: pawns",
    "of pieces: the others",
    "of pairs: by pawns",
    "of pairs: by knights",
    "of pairs: by bishops",
    "of pairs: by rooks",
    "of pairs: by queens",
    "of pairs: on pawns",
    "of pairs: on knights",
    "of pairs: on bishops",
    "of pairs: on rooks",
    "of pairs: on queens",
    "all attack pairs",
    "both verdicts",
];
pub const WHOLE: usize = 10;

/// The rows that are on, by family and by whose view: 0 White's.
pub fn family_rows(s: &State) -> Vec<[Vec<u32>; 2]> {
    let mut out = vec![[Vec::new(), Vec::new()]; FAMILIES.len()];
    for view in 0..2 {
        let f = flip(s, view);
        let b = block(s, view, f);
        for sq in Squares(s.occ()) {
            let row = piece_row(b, view, s.at[sq.idx()], sq.0 ^ f);
            out[0][view].push(row);
            out[[11, 12, 12, 12, 12, 10][s.kind_on(sq)]][view].push(row);
        }
        let targets = s.occ() & !s.kinds[KING];
        for from in Squares(targets) {
            for to in Squares(s.reach[from.idx()] & targets) {
                let (by, on) = (s.at[from.idx()], s.at[to.idx()]);
                let mut one = Pairs::default();
                one.push(Pair::raw(in_pairs(by), from.0, in_pairs(on), to.0));
                let mut seen = Seen::default();
                let theirs = (by as usize / 6) ^ view;
                let same = by / 6 == on / 6;
                let family = 1 + 2 * theirs + same as usize;
                for &row in one.seen(Color::ALL[view], f, PAIRS as u32, &mut seen) {
                    for at in [family, 13 + by as usize % 6, 18 + on as usize % 6, 23] {
                        out[at][view].push(row);
                    }
                }
            }
        }
        for (side, sets) in verdicts(s).into_iter().enumerate() {
            for (v, set) in sets.into_iter().enumerate() {
                for sq in Squares(set) {
                    let plane = (v * 2 + (side ^ view)) * 5 + s.kind_on(sq);
                    let row = (VERDICTS + plane * 64) as u32 + (sq.0 ^ f) as u32;
                    out[5 + v][view].push(row);
                    out[24][view].push(row);
                }
            }
        }
        let pawns = Pawns::seen([s.of(view, 0), s.of(1 - view, 0)], f);
        pawns.unlike(&Pawns::seen([0; 2], f), &mut |x| {
            out[7 + (x as usize >= crate::inputs::PASSED) as usize][view].push(x)
        });
        material(s, view, &mut |x| out[9][view].push(x));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::Board;

    fn sums(net: &Network) -> Accumulator {
        Accumulator(crate::nnue::Aligned::zeros(2 * net.hidden))
    }

    /// Random games, the sums followed move by move and worked out afresh by the old code.
    #[test]
    fn inputs_follow_every_move() {
        let net = crate::nnue::tests::random_big(crate::inputs::ROWS, 128);
        let (mut rng, mut work) = (Rng(8), Work::default());
        for game in 0..60 {
            let mut b = crate::selfplay::book_opening(game);
            let mut s = State::new(&b);
            let mut acc = sums(&net);
            work.refresh(&net, &s, &mut acc);
            for _ in 0..150 {
                let truth = net.refresh(&b);
                assert!(acc.0[..] == truth.0[..], "{}", b.fen());
                assert_eq!(net.judge(&acc, b.stm, stack(&s)), net.evaluate(&truth, &b));
                let moves = b.legal_moves();
                if moves.is_empty() {
                    break;
                }
                let m = moves[rng.below(moves.len())];
                b.make_move(m);
                let (next, mut to) = (s.after(m), sums(&net));
                work.update(&net, &s, &next, &acc, &mut to);
                (s, acc) = (next, to);
            }
        }
    }

    /// NOVA=path cargo test --release input_speed -- --ignored --nocapture (a v5 network)
    #[test]
    #[ignore]
    fn input_speed() {
        let net = Network::load(&std::env::var("NOVA").expect("NOVA=path to a network")).unwrap();
        let mut rng = Rng(8);
        let mut games: Vec<(Board, State, Move)> = Vec::new();
        for game in 0..100 {
            let mut b = crate::selfplay::book_opening(game);
            for _ in 0..80 {
                let moves = b.legal_moves();
                if moves.is_empty() {
                    break;
                }
                let m = moves[rng.below(moves.len())];
                games.push((b, State::new(&b), m));
                b.make_move(m);
            }
        }
        let (mut work, mut cache) = (Work::default(), crate::nnue::RefreshCache::default());
        let start = net.refresh(&games[0].0);
        let mut to = net.refresh(&games[0].0);
        for what in ["move only", "move and network inputs"] {
            let (mut old, mut new) = (f64::MAX, f64::MAX);
            for _ in 0..30 {
                let t = std::time::Instant::now();
                for (b, _, m) in &games {
                    let mut next = *b;
                    next.make_move(*m);
                    std::hint::black_box(&next);
                    if what != "move only" {
                        net.update(&start, b, &next, &mut to, &mut cache);
                    }
                }
                old = old.min(t.elapsed().as_nanos() as f64);
                let t = std::time::Instant::now();
                for (_, s, m) in &games {
                    let next = s.after(*m);
                    std::hint::black_box(&next);
                    if what != "move only" {
                        work.update(&net, s, &next, &start, &mut to);
                    }
                }
                new = new.min(t.elapsed().as_nanos() as f64);
            }
            let n = games.len() as f64;
            println!("{what}: {:.0} -> {:.0} ns", old / n, new / n);
        }
    }
}
