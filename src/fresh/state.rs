//! A position that knows who attacks what.
//!
//! An engine asks "what does this piece attack?" for moves, checks, pins, exchanges and, in
//! version 5, for most of the network's inputs. Here it is answered once: `reach` holds the
//! squares each piece attacks, and a move renews it only for the pieces that it touched.
use crate::attacks;
use crate::board::Board;
use crate::types::*;

pub const EMPTY: u8 = 12;
pub const NO_SQUARE: u8 = 64;
const PAWN: usize = 0;
const KNIGHT: usize = 1;
const BISHOP: usize = 2;
const ROOK: usize = 3;
const QUEEN: usize = 4;
const KING: usize = 5;

/// Castling rights: 1 and 2 White's king's and queen's side, 4 and 8 Black's.
/// What is left of them once something moves from or to a square.
static KEEPS: [u8; 64] = {
    let mut keeps = [15; 64];
    (keeps[0], keeps[4], keeps[7]) = (13, 12, 14);
    (keeps[56], keeps[60], keeps[63]) = (7, 3, 11);
    keeps
};

struct Keys {
    piece: [[u64; 64]; 12],
    rights: [u64; 16],
    ep: [u64; 65],
    side: u64,
}

static KEYS: Keys = {
    let mut rng = Rng(0x5EED_F00D_0000_0001);
    let mut k = Keys { piece: [[0; 64]; 12], rights: [0; 16], ep: [0; 65], side: 0 };
    let mut i = 0;
    while i < 12 * 64 {
        k.piece[i / 64][i % 64] = rng.next();
        i += 1;
    }
    i = 1;
    while i < 16 {
        k.rights[i] = rng.next();
        i += 1;
    }
    i = 0;
    while i < 64 {
        k.ep[i] = rng.next();
        i += 1;
    }
    k.side = rng.next();
    k
};

/// What moving a piece between two squares, and the turn, does to the key.
pub fn step_key(piece: usize, a: Square, b: Square) -> u64 {
    KEYS.piece[piece][a.idx()] ^ KEYS.piece[piece][b.idx()] ^ KEYS.side
}

#[derive(Clone, Copy)]
pub struct State {
    /// The piece on each square: side * 6 + kind, or `EMPTY`.
    pub at: [u8; 64],
    pub kinds: [Bitboard; 6],
    pub sides: [Bitboard; 2],
    /// What the piece on a square attacks; whatever is left there for empty squares.
    pub reach: [Bitboard; 64],
    /// What a side attacks with its pawns, minor pieces, rooks, queens and king.
    pub seen: [[Bitboard; 5]; 2],
    /// The squares the last move changed, and the long-range pieces elsewhere whose reach it may
    /// have changed.
    pub moved: Bitboard,
    pub touched: Bitboard,
    pub checkers: Bitboard,
    /// Pieces of the side to move that stand between their king and an attacker.
    pub pinned: Bitboard,
    pub key: u64,
    pub pawn_key: u64,
    /// Keys of each side's pieces other than pawns.
    pub side_keys: [u64; 2],
    pub stm: u8,
    pub rights: u8,
    pub ep: u8,
    pub rule50: u8,
}

#[inline(always)]
fn slides(kind: usize, sq: Square, occ: Bitboard) -> Bitboard {
    match kind {
        BISHOP => attacks::bishop(sq, occ),
        ROOK => attacks::rook(sq, occ),
        _ => attacks::bishop(sq, occ) | attacks::rook(sq, occ),
    }
}

#[inline(always)]
fn pawn_fronts(side: usize, pawns: Bitboard) -> Bitboard {
    const A: Bitboard = 0x0101_0101_0101_0101;
    let (west, east) = (pawns & !A, pawns & !(A << 7));
    if side == 0 {
        west << 7 | east << 9
    } else {
        west >> 9 | east >> 7
    }
}

fn color(side: usize) -> Color {
    Color::ALL[side]
}

impl State {
    /// Standard chess only: castling is always from the usual squares.
    pub fn new(b: &Board) -> Self {
        let mut s = State {
            at: [EMPTY; 64],
            kinds: [0; 6],
            sides: [0; 2],
            reach: [0; 64],
            seen: [[0; 5]; 2],
            moved: 0,
            touched: 0,
            checkers: 0,
            pinned: 0,
            key: 0,
            pawn_key: 0,
            side_keys: [0; 2],
            stm: b.stm.idx() as u8,
            rights: 0,
            ep: b.ep.map_or(NO_SQUARE, |e| e.0),
            rule50: b.halfmove.min(200) as u8,
        };
        for sq in Squares(b.occ()) {
            if let Some((c, k)) = b.piece_at(sq) {
                s.flip(c.idx() * 6 + k.idx(), sq);
                s.at[sq.idx()] = (c.idx() * 6 + k.idx()) as u8;
            }
        }
        for c in 0..2 {
            for side in 0..2 {
                s.rights |= (b.castling[c][side].is_some() as u8) << (2 * c + side);
            }
        }
        for sq in Squares(s.occ()) {
            s.reach[sq.idx()] = s.reach_from(sq);
        }
        s.key ^= KEYS.rights[s.rights as usize] ^ KEYS.ep[s.ep as usize];
        if s.stm == 1 {
            s.key ^= KEYS.side;
        }
        s.survey();
        s
    }

    #[inline(always)]
    pub fn occ(&self) -> Bitboard {
        self.sides[0] | self.sides[1]
    }
    #[inline(always)]
    pub fn us(&self) -> usize {
        (self.stm & 1) as usize
    }
    #[inline(always)]
    pub fn of(&self, side: usize, kind: usize) -> Bitboard {
        self.kinds[kind] & self.sides[side]
    }
    #[inline(always)]
    pub fn king(&self, side: usize) -> Square {
        Square((self.of(side, KING).trailing_zeros() & 63) as u8)
    }
    /// Everything a side attacks.
    #[inline(always)]
    pub fn all_seen(&self, side: usize) -> Bitboard {
        let s = &self.seen[side];
        s[0] | s[1] | s[2] | s[3] | s[4]
    }
    /// The kind on a square, 0 to 5; 6 if it is empty.
    #[inline(always)]
    pub fn kind_on(&self, sq: Square) -> usize {
        const KIND: [u8; 16] = [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6, 6, 6, 6];
        KIND[(self.at[sq.idx()] & 15) as usize] as usize
    }
    /// More than king and pawns?
    #[inline(always)]
    pub fn has_pieces(&self, side: usize) -> bool {
        self.sides[side] & !self.kinds[PAWN] & !self.kinds[KING] != 0
    }

    #[inline(always)]
    fn flip(&mut self, piece: usize, sq: Square) {
        let (side, kind) = (piece / 6, piece % 6);
        self.kinds[kind] ^= sq.bb();
        self.sides[side] ^= sq.bb();
        let key = KEYS.piece[piece][sq.idx()];
        self.key ^= key;
        if kind == PAWN {
            self.pawn_key ^= key;
        } else {
            self.side_keys[side] ^= key;
        }
    }
    #[inline(always)]
    fn lift(&mut self, sq: Square) {
        self.flip(self.at[sq.idx()] as usize % 12, sq);
        self.at[sq.idx()] = EMPTY;
    }
    #[inline(always)]
    fn set(&mut self, piece: usize, sq: Square) {
        self.flip(piece, sq);
        self.at[sq.idx()] = piece as u8;
    }

    fn reach_from(&self, sq: Square) -> Bitboard {
        let piece = self.at[sq.idx()] as usize;
        match piece % 6 {
            PAWN => attacks::pawn(color(piece / 6), sq),
            KNIGHT => attacks::knight(sq),
            KING => attacks::king(sq),
            kind => slides(kind, sq, self.occ()),
        }
    }

    /// What follows from `reach`: who is seen, who gives check, who is pinned.
    #[inline(always)]
    fn survey(&mut self) {
        for side in 0..2 {
            let gather =
                |pieces| Squares(pieces).fold(0, |all, sq: Square| all | self.reach[sq.idx()]);
            let mine = self.sides[side];
            self.seen[side] = [
                pawn_fronts(side, self.kinds[PAWN] & mine),
                gather((self.kinds[KNIGHT] | self.kinds[BISHOP]) & mine),
                gather(self.kinds[ROOK] & mine),
                gather(self.kinds[QUEEN] & mine),
                attacks::king(self.king(side)),
            ];
        }
        let (us, them) = (self.us(), 1 - self.us());
        let king = self.king(us);
        self.checkers = 0;
        if self.all_seen(them) & king.bb() != 0 {
            let near = attacks::pawn(color(us), king) & self.kinds[PAWN]
                | attacks::knight(king) & self.kinds[KNIGHT];
            self.checkers = near & self.sides[them];
            let far =
                (self.kinds[BISHOP] | self.kinds[ROOK] | self.kinds[QUEEN]) & self.sides[them];
            for sq in Squares(far) {
                if self.reach[sq.idx()] & king.bb() != 0 {
                    self.checkers |= sq.bb();
                }
            }
        }
        let (k, occ) = (&self.kinds, self.occ());
        let snipers = attacks::rook(king, 0) & (k[ROOK] | k[QUEEN])
            | attacks::bishop(king, 0) & (k[BISHOP] | k[QUEEN]);
        self.pinned = 0;
        for sniper in Squares(snipers & self.sides[them]) {
            let between = attacks::between(king, sniper) & occ;
            if !several(between) {
                self.pinned |= between & self.sides[us];
            }
        }
    }

    /// The position after a legal move.
    pub fn after(&self, m: Move) -> State {
        let mut s = *self;
        let (us, them) = (self.us(), 1 - self.us());
        let (from, to) = (m.from(), m.to());
        let piece = self.at[from.idx()] as usize;
        s.key ^= KEYS.ep[s.ep as usize] ^ KEYS.rights[s.rights as usize];
        s.ep = NO_SQUARE;
        s.rule50 = s.rule50.saturating_add(1);
        s.moved = from.bb() | to.bb();
        if m.is_castle() {
            let home = from.0 & 56;
            let (k, r) = if to.0 > from.0 { (home + 6, home + 5) } else { (home + 2, home + 3) };
            s.lift(from);
            s.lift(to);
            s.set(us * 6 + KING, Square(k));
            s.set(us * 6 + ROOK, Square(r));
            s.moved |= Square(k).bb() | Square(r).bb();
        } else {
            if m.is_capture() {
                let victim = if m.is_ep() { Square(to.0 ^ 8) } else { to };
                s.lift(victim);
                s.moved |= victim.bb();
            }
            s.lift(from);
            s.set(m.promotion().map_or(piece, |k| us * 6 + k.idx()), to);
            if piece % 6 == PAWN || m.is_capture() {
                s.rule50 = 0;
            }
        }
        s.rights &= KEEPS[from.idx()] & KEEPS[to.idx()];
        s.key ^= KEYS.rights[s.rights as usize] ^ KEYS.side;
        s.stm ^= 1;

        let occ = s.occ();
        for sq in Squares(s.moved & occ) {
            s.reach[sq.idx()] = s.reach_from(sq);
        }
        s.touched = 0;
        for kind in [BISHOP, ROOK, QUEEN] {
            for sq in Squares(s.kinds[kind] & !s.moved) {
                if s.reach[sq.idx()] & s.moved != 0 {
                    s.reach[sq.idx()] = slides(kind, sq, occ);
                    s.touched |= sq.bb();
                }
            }
        }
        s.survey();
        if m.flag() == Move::DOUBLE {
            // En passant counts only where such a capture is legal.
            let square = Square(to.0 ^ 8);
            let takers = attacks::pawn(color(us), square) & s.of(them, PAWN);
            if Squares(takers).any(|p| s.ep_is_legal(p, square)) {
                s.ep = square.0;
            }
        }
        s.key ^= KEYS.ep[s.ep as usize];
        s
    }

    /// The position with the other side to move.
    pub fn after_null(&self) -> State {
        let mut s = *self;
        s.key ^= KEYS.ep[s.ep as usize] ^ KEYS.ep[NO_SQUARE as usize] ^ KEYS.side;
        s.ep = NO_SQUARE;
        s.stm ^= 1;
        s.rule50 = s.rule50.saturating_add(1);
        (s.moved, s.touched) = (0, 0);
        s.survey();
        s
    }

    /// The key after a move, near enough to fetch its table entry early.
    #[inline(always)]
    pub fn key_after(&self, m: Move) -> u64 {
        let (from, to) = (m.from().idx(), m.to().idx());
        let piece = self.at[from] as usize % 12;
        let mut key = self.key ^ KEYS.side ^ KEYS.ep[self.ep as usize] ^ KEYS.ep[64];
        key ^= KEYS.piece[piece][from] ^ KEYS.piece[piece][to];
        if self.at[to] != EMPTY {
            key ^= KEYS.piece[self.at[to] as usize % 12][to];
        }
        key
    }

    /// Two pawns leave their squares at once, so the king's safety is looked at afresh.
    fn ep_is_legal(&self, from: Square, to: Square) -> bool {
        let (us, them) = (self.us(), 1 - self.us());
        let victim = Square(to.0 ^ 8).bb();
        let occ = (self.occ() ^ from.bb() ^ victim) | to.bb();
        let (king, k, theirs) = (self.king(us), &self.kinds, self.sides[them]);
        let lines = attacks::rook(king, occ) & (k[ROOK] | k[QUEEN])
            | attacks::bishop(king, occ) & (k[BISHOP] | k[QUEEN]);
        let near = attacks::knight(king) & k[KNIGHT] | attacks::pawn(color(us), king) & k[PAWN];
        (lines | near) & theirs & !victim == 0
    }

    /// Legal moves: captures and promotions, or all the others.
    pub fn moves<const LOUD: bool>(&self, list: &mut MoveList) {
        let (us, them) = (self.us(), 1 - self.us());
        let (ours, theirs, occ) = (self.sides[us], self.sides[them], self.occ());
        let wanted = if LOUD { theirs } else { !occ };
        let king = self.king(us);
        // A checker also covers the squares behind the king.
        let far = self.kinds[BISHOP] | self.kinds[ROOK] | self.kinds[QUEEN];
        let behind =
            Squares(self.checkers & far).fold(0, |all, c| all | attacks::line(king, c) & !c.bb());
        let steps = attacks::king(king) & wanted & !self.all_seen(them) & !behind;
        list.push_all(king, steps, theirs);
        if several(self.checkers) {
            return;
        }
        let mut stops = !0;
        if self.checkers != 0 {
            let checker = Square(self.checkers.trailing_zeros() as u8 & 63);
            stops = self.checkers | attacks::between(king, checker);
        }
        let allowed = |from: Square| {
            if self.pinned & from.bb() != 0 {
                stops & attacks::line(king, from)
            } else {
                stops
            }
        };
        for from in Squares(ours & !self.kinds[PAWN] & !self.kinds[KING]) {
            list.push_all(from, self.reach[from.idx()] & wanted & allowed(from), theirs);
        }
        self.pawn_moves::<LOUD>(list, stops, king);
        if !LOUD && self.checkers == 0 {
            let home = 56 * us as u8;
            let held = self.all_seen(them);
            for (side, empty, safe) in [(0, 0x60, 0x60), (1, 0x0E, 0x0C)] {
                if self.rights >> (2 * us + side) & 1 != 0
                    && (occ >> home) & empty == 0
                    && (held >> home) & safe == 0
                {
                    let rook = Square(home + if side == 0 { 7 } else { 0 });
                    list.push(Move::new(king, rook, Move::CASTLE));
                }
            }
        }
    }

    /// Pawns move all at once: one shift for each direction.
    #[inline(always)]
    fn pawn_moves<const LOUD: bool>(&self, list: &mut MoveList, stops: Bitboard, king: Square) {
        let us = self.us();
        let (pawns, occ) = (self.of(us, PAWN), self.occ());
        let theirs = self.sides[1 - us];
        let up = |b: Bitboard| if us == 0 { b << 8 } else { b >> 8 };
        let back = |to: Square, by: i8| {
            Square(if us == 0 { to.0 as i8 - by } else { to.0 as i8 + by } as u8 & 63)
        };
        const ENDS: Bitboard = 0xFF00_0000_0000_00FF;
        let fine = |from: Square, to: Square| {
            self.pinned & from.bb() == 0 || attacks::line(king, from) & to.bb() != 0
        };
        let one = up(pawns) & !occ;
        if LOUD {
            for to in Squares(one & ENDS & stops) {
                let from = back(to, 8);
                if fine(from, to) {
                    for k in 0..4 {
                        list.push(Move::new(from, to, Move::PROMO | (3 - k)));
                    }
                }
            }
            const A: Bitboard = 0x0101_0101_0101_0101;
            // Towards file a, then towards file h, as White sees it.
            for (off, by) in [(A, 7), (A << 7, 9)] {
                let by = if us == 0 { by } else { 16 - by };
                let p = pawns & !off;
                let hits = if us == 0 { p << by } else { p >> by };
                for to in Squares(hits & theirs & stops) {
                    let from = back(to, by);
                    if !fine(from, to) {
                        continue;
                    }
                    if to.bb() & ENDS != 0 {
                        for k in 0..4 {
                            let flag = Move::PROMO | Move::CAPTURE | (3 - k);
                            list.push(Move::new(from, to, flag));
                        }
                    } else {
                        list.push(Move::new(from, to, Move::CAPTURE));
                    }
                }
            }
            if self.ep != NO_SQUARE {
                let to = Square(self.ep);
                for from in Squares(attacks::pawn(color(1 - us), to) & pawns) {
                    if self.ep_is_legal(from, to) {
                        list.push(Move::new(from, to, Move::EP));
                    }
                }
            }
            return;
        }
        let third = if us == 0 { 0xFF_0000 } else { 0xFF00_0000_0000 };
        let two = up(one & third) & !occ & stops;
        for to in Squares(one & !ENDS & stops) {
            let from = back(to, 8);
            list.push_if(Move::new(from, to, Move::QUIET), fine(from, to));
        }
        for to in Squares(two) {
            let from = back(to, 16);
            list.push_if(Move::new(from, to, Move::DOUBLE), fine(from, to));
        }
    }

    /// Does the exchange a move starts win at least `least`? Values in hundredths of a pawn.
    pub fn wins(&self, m: Move, least: i32) -> bool {
        const VALUE: [i32; 7] = [100, 320, 330, 500, 950, 20_000, 0];
        if m.is_castle() || m.is_ep() || m.promotion().is_some() {
            return least <= 0;
        }
        let (us, them) = (self.us(), 1 - self.us());
        let (from, to) = (m.from(), m.to());
        let mut balance = VALUE[self.kind_on(to)] - least;
        if balance < 0 {
            return false;
        }
        // Nobody can take back: unless the piece opens a line by leaving, that settles it.
        let held = self.all_seen(them);
        if held & (to.bb() | from.bb()) == 0 {
            return true;
        }
        balance -= VALUE[self.kind_on(from)];
        if balance >= 0 {
            return true;
        }
        let k = &self.kinds;
        let (diagonal, straight) = (k[BISHOP] | k[QUEEN], k[ROOK] | k[QUEEN]);
        let mut occ = self.occ() & !from.bb() & !to.bb();
        let mut attackers = attacks::pawn(Color::Black, to) & self.of(0, PAWN)
            | attacks::pawn(Color::White, to) & self.of(1, PAWN)
            | attacks::knight(to) & k[KNIGHT]
            | attacks::king(to) & k[KING]
            | attacks::bishop(to, occ) & diagonal
            | attacks::rook(to, occ) & straight;
        let mut turn = them;
        loop {
            attackers &= occ;
            let mine = attackers & self.sides[turn];
            if mine == 0 {
                break;
            }
            let kind = (0..6).find(|&i| mine & k[i] != 0).unwrap_or(KING);
            turn = 1 - turn;
            balance = -balance - 1 - VALUE[kind];
            if balance >= 0 {
                // A king may not take what is still protected.
                if kind == KING && attackers & self.sides[turn] != 0 {
                    turn = 1 - turn;
                }
                break;
            }
            let pieces = mine & k[kind];
            occ &= !(pieces & pieces.wrapping_neg());
            if kind == PAWN || kind == BISHOP || kind == QUEEN {
                attackers |= attacks::bishop(to, occ) & diagonal;
            }
            if kind == ROOK || kind == QUEEN {
                attackers |= attacks::rook(to, occ) & straight;
            }
        }
        turn != us
    }

    /// Too little material left for either side to mate.
    pub fn dead(&self) -> bool {
        let k = &self.kinds;
        if k[PAWN] | k[ROOK] | k[QUEEN] != 0 {
            return false;
        }
        const DARK: u64 = 0xAA55_AA55_AA55_AA55;
        (k[KNIGHT] | k[BISHOP]).count_ones() <= 1
            || k[KNIGHT] == 0 && (k[BISHOP] & DARK == 0 || k[BISHOP] & !DARK == 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const POSITIONS: [(&str, usize, u64); 7] = [
        ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 5, 4_865_609),
        ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 4, 4_085_603),
        ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 6, 11_030_083),
        ("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 5, 15_833_292),
        ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 4, 2_103_487),
        ("r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", 4, 3_894_594),
        ("8/8/8/8/k2Pp2Q/8/8/3K4 b - d3 0 1", 2, 136),
    ];

    fn perft(s: &State, depth: usize) -> u64 {
        let mut list = MoveList::default();
        s.moves::<true>(&mut list);
        s.moves::<false>(&mut list);
        if depth == 1 {
            return list.len() as u64;
        }
        list.iter().map(|&m| perft(&s.after(m), depth - 1)).sum()
    }

    #[test]
    fn every_legal_move_and_no_other() {
        for (fen, depth, count) in POSITIONS {
            assert_eq!(perft(&State::new(&Board::from_fen(fen).unwrap()), depth), count, "{fen}");
        }
    }

    /// cargo test --release state_speed -- --ignored --nocapture
    #[test]
    #[ignore]
    fn state_speed() {
        for (fen, depth, _) in &POSITIONS[1..6] {
            let board = Board::from_fen(fen).unwrap();
            let (mut old, mut new, mut n) = (f64::MAX, f64::MAX, 0);
            for _ in 0..5 {
                let t = std::time::Instant::now();
                n = crate::movegen::perft(&board, *depth as u32);
                old = old.min(t.elapsed().as_secs_f64());
                let t = std::time::Instant::now();
                assert_eq!(perft(&State::new(&board), *depth), n);
                new = new.min(t.elapsed().as_secs_f64());
            }
            println!("{:.0} -> {:.0} million a second", n as f64 / old / 1e6, n as f64 / new / 1e6);
        }
        println!("{} bytes, board {}", size_of::<State>(), size_of::<Board>());
    }

    /// Long random games: what a move renews is what a fresh look finds.
    #[test]
    fn positions_stay_true() {
        let mut rng = Rng(3);
        for game in 0..300 {
            let mut b = Board::from_fen(POSITIONS[game % 6].0).unwrap();
            let mut s = State::new(&b);
            for _ in 0..120 {
                let fresh = State::new(&b);
                assert!(s.at == fresh.at && s.kinds == fresh.kinds && s.sides == fresh.sides);
                assert!(Squares(s.occ()).all(|q| s.reach[q.idx()] == fresh.reach[q.idx()]));
                assert!(s.seen == fresh.seen && s.pinned == fresh.pinned, "{}", b.fen());
                assert_eq!(s.checkers, b.checkers());
                let keys = |s: &State| (s.key, s.pawn_key, s.side_keys, s.ep, s.rights, s.stm);
                assert_eq!(keys(&s), keys(&fresh), "{}", b.fen());
                let mut list = MoveList::default();
                s.moves::<true>(&mut list);
                s.moves::<false>(&mut list);
                let (mut a, mut c): (Vec<u16>, Vec<u16>) = (
                    list.iter().map(|m| m.0).collect(),
                    b.legal_moves().iter().map(|m| m.0).collect(),
                );
                a.sort();
                c.sort();
                assert_eq!(a, c, "{}", b.fen());
                if list.is_empty() || s.rule50 > 99 {
                    break;
                }
                for &m in list.iter() {
                    for least in [-300, -1, 0, 1, 50, 200] {
                        let plain = !(m.is_castle() || m.is_ep() || m.promotion().is_some());
                        if plain {
                            assert_eq!(
                                s.wins(m, least),
                                slow_wins(&b, m, least),
                                "{} {m:?} {least}",
                                b.fen()
                            );
                        }
                    }
                }
                let m = list[rng.below(list.len())];
                b.make_move(m);
                s = s.after(m);
            }
        }
    }

    /// The exchange played out by the cheapest piece each time, without shortcuts.
    fn slow_wins(b: &Board, m: Move, least: i32) -> bool {
        const VALUE: [i32; 6] = [100, 320, 330, 500, 950, 20_000];
        fn best(b: &Board, to: Square, occ: u64, side: Color, standing: i32) -> i32 {
            let all = b.attackers_to(to, occ) & occ;
            let Some((sq, kind)) = Kind::ALL
                .into_iter()
                .find_map(|k| Squares(all & b.bb(side, k)).next().map(|sq| (sq, k)))
            else {
                return 0;
            };
            let after = occ & !sq.bb();
            if kind == Kind::King && b.attackers_to(to, after) & after & b.color(!side) != 0 {
                return 0;
            }
            (standing - best(b, to, after, !side, VALUE[kind.idx()])).max(0)
        }
        let gain = b.kind_at(m.to()).map_or(0, |k| VALUE[k.idx()]);
        let occ = b.occ() & !m.from().bb() & !m.to().bb();
        let kind = b.kind_at(m.from()).unwrap();
        gain - best(b, m.to(), occ, !b.stm, VALUE[kind.idx()]) >= least
    }
}
