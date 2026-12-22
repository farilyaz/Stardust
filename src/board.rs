//! Position state: FEN, hashing, making moves and static exchange evaluation.
use crate::attacks;
use crate::types::*;
use std::sync::LazyLock;

pub const START_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
pub const KING_SIDE: usize = 0;
pub const QUEEN_SIDE: usize = 1;
const EMPTY: u8 = 6;

struct Keys {
    piece: [[[u64; 64]; 6]; 2],
    castle: [[[u64; 8]; 2]; 2],
    ep: [u64; 8],
    side: u64,
}

/// Every piece move that can be undone, found by the change it makes to the hash.
static STEPS: LazyLock<Steps> = LazyLock::new(Steps::new);

struct Steps(Vec<(u64, u8, u8)>);

impl Steps {
    const SIZE: usize = 1 << 14;

    fn new() -> Self {
        let mut table = vec![(0, 0, 0); Self::SIZE];
        for side in KEYS.piece.iter() {
            for (kind, keys) in side.iter().enumerate().skip(1) {
                for a in 0..64u8 {
                    let from = Square(a);
                    let reach = match kind {
                        1 => attacks::knight(from),
                        2 => attacks::bishop(from, 0),
                        3 => attacks::rook(from, 0),
                        4 => attacks::queen(from, 0),
                        _ => attacks::king(from),
                    };
                    for b in (a + 1..64).filter(|b| reach >> b & 1 != 0) {
                        let change = keys[a as usize] ^ keys[b as usize] ^ KEYS.side;
                        let mut at = change as usize % Self::SIZE;
                        while table[at].0 != 0 {
                            at = (at + 1) % Self::SIZE;
                        }
                        table[at] = (change, a, b);
                    }
                }
            }
        }
        Steps(table)
    }

    fn find(&self, change: u64) -> Option<(Square, Square)> {
        let mut at = change as usize % Self::SIZE;
        while self.0[at].0 != 0 {
            if self.0[at].0 == change {
                return Some((Square(self.0[at].1), Square(self.0[at].2)));
            }
            at = (at + 1) % Self::SIZE;
        }
        None
    }
}

static KEYS: Keys = {
    let mut rng = Rng(0xC4E5_5000);
    let mut k =
        Keys { piece: [[[0; 64]; 6]; 2], castle: [[[0; 8]; 2]; 2], ep: [0; 8], side: rng.next() };
    let mut i = 0;
    while i < 768 {
        k.piece[i / 384][i / 64 % 6][i % 64] = rng.next();
        i += 1;
    }
    i = 0;
    while i < 32 {
        k.castle[i / 16][i / 8 % 2][i % 8] = rng.next();
        i += 1;
    }
    i = 0;
    while i < 8 {
        k.ep[i] = rng.next();
        i += 1;
    }
    k
};

/// Positions are small and `Copy`: search copies the board and then moves on it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Board {
    pieces: [Bitboard; 6],
    colors: [Bitboard; 2],
    mailbox: [u8; 64],
    pub stm: Color,
    /// Castling rook squares, indexed by colour then side.
    pub castling: [[Option<Square>; 2]; 2],
    /// Set only when an en passant capture is actually legal.
    pub ep: Option<Square>,
    pub halfmove: u16,
    pub fullmove: u16,
    pub hash: u64,
    /// Enemy pieces giving check, kept up to date because every search node asks.
    checkers: Bitboard,
    pub chess960: bool,
}

impl Board {
    pub fn startpos() -> Self {
        Board::from_fen(START_FEN).expect("start position is valid")
    }

    pub fn from_fen(fen: &str) -> Result<Self, String> {
        let mut parts = fen.split_whitespace();
        let mut b = Board {
            pieces: [0; 6],
            colors: [0; 2],
            mailbox: [EMPTY; 64],
            stm: Color::White,
            castling: [[None; 2]; 2],
            ep: None,
            halfmove: 0,
            fullmove: 1,
            hash: 0,
            checkers: 0,
            chess960: false,
        };
        let ranks: Vec<&str> = parts.next().ok_or("empty FEN")?.split('/').collect();
        if ranks.len() != 8 {
            return Err("board must have 8 ranks".into());
        }
        for (i, row) in ranks.iter().enumerate() {
            let mut file = 0;
            for c in row.chars() {
                if let Some(n @ 1..=8) = c.to_digit(10) {
                    file += n as u8;
                } else {
                    let kind = Kind::from_letter(c).ok_or("bad piece letter")?;
                    if file > 7 {
                        return Err("rank is too long".into());
                    }
                    let color = if c.is_uppercase() { Color::White } else { Color::Black };
                    b.toggle(color, kind, Square::new(file, 7 - i as u8));
                    file += 1;
                }
                if file > 8 {
                    return Err("rank is too long".into());
                }
            }
            if file != 8 {
                return Err("rank is too short".into());
            }
        }
        b.stm = match parts.next().unwrap_or("w") {
            "w" => Color::White,
            "b" => Color::Black,
            _ => return Err("bad side to move".into()),
        };
        b.validate_material()?;
        b.parse_castling(parts.next().unwrap_or("-"))?;
        let ep = parts.next().unwrap_or("-");
        if ep != "-" {
            let sq = Square::parse(ep).ok_or("bad en passant square")?;
            let us = b.stm;
            if us.rel_rank(sq.rank()) == 5
                && b.occ() & sq.bb() == 0
                && b.bb(!us, Kind::Pawn) & Square(sq.0 ^ 8).bb() != 0
            {
                b.ep = Some(sq).filter(|&sq| b.ep_is_legal(sq));
            }
        }
        b.halfmove = parts.next().unwrap_or("0").parse().map_err(|_| "bad halfmove clock")?;
        b.fullmove = parts.next().unwrap_or("1").parse().map_err(|_| "bad move number")?;
        if b.halfmove > 1000 || b.fullmove > 10_000 {
            return Err("move counter is too large".into());
        }
        if b.attackers_to(b.king(!b.stm), b.occ()) & b.color(b.stm) != 0 {
            return Err("side not to move is in check".into());
        }
        b.hash = b.compute_hash();
        b.checkers = b.find_checkers();
        Ok(b)
    }

    /// Rejects positions that could break engine invariants.
    fn validate_material(&self) -> Result<(), String> {
        if self.pieces[0] & 0xFF00_0000_0000_00FF != 0 {
            return Err("pawn on first or last rank".into());
        }
        for c in Color::ALL {
            let n = |k| self.bb(c, k).count_ones() as i32;
            if n(Kind::King) != 1 {
                return Err("each side needs exactly one king".into());
            }
            let extra = (n(Kind::Queen) - 1).max(0)
                + [Kind::Rook, Kind::Bishop, Kind::Knight]
                    .iter()
                    .map(|&k| (n(k) - 2).max(0))
                    .sum::<i32>();
            if n(Kind::Pawn) + extra > 8 {
                return Err("impossible number of pieces".into());
            }
        }
        Ok(())
    }

    fn parse_castling(&mut self, s: &str) -> Result<(), String> {
        if s == "-" {
            return Ok(());
        }
        for ch in s.chars() {
            let c = if ch.is_ascii_uppercase() { Color::White } else { Color::Black };
            let back = if c == Color::White { 0 } else { 7 };
            let king = self.king(c);
            if king.rank() != back {
                return Err("castling right without king on back rank".into());
            }
            let rooks: Vec<Square> =
                Squares(self.bb(c, Kind::Rook) & (0xFF << (8 * back))).collect();
            let rook = match ch.to_ascii_lowercase() {
                'k' => rooks.iter().rev().find(|r| r.file() > king.file()).copied(),
                'q' => rooks.iter().find(|r| r.file() < king.file()).copied(),
                f @ 'a'..='h' => rooks.iter().find(|r| r.file() == f as u8 - b'a').copied(),
                _ => return Err("bad castling rights".into()),
            }
            .ok_or("castling right without rook")?;
            let side = if rook.file() > king.file() { KING_SIDE } else { QUEEN_SIDE };
            self.castling[c.idx()][side] = Some(rook);
            let usual = if side == KING_SIDE { 7 } else { 0 };
            if king.file() != 4 || rook.file() != usual {
                self.chess960 = true;
            }
        }
        Ok(())
    }

    pub fn fen(&self) -> String {
        let mut s = String::new();
        for rank in (0..8).rev() {
            let mut gap = 0;
            for file in 0..8 {
                match self.piece_at(Square::new(file, rank)) {
                    None => gap += 1,
                    Some((c, k)) => {
                        if gap > 0 {
                            s += &gap.to_string();
                            gap = 0;
                        }
                        let l = k.letter();
                        s.push(if c == Color::White { l.to_ascii_uppercase() } else { l });
                    }
                }
            }
            if gap > 0 {
                s += &gap.to_string();
            }
            if rank > 0 {
                s.push('/');
            }
        }
        s += if self.stm == Color::White { " w " } else { " b " };
        let before = s.len();
        for c in Color::ALL {
            for (side, std) in ['k', 'q'].into_iter().enumerate() {
                if let Some(r) = self.castling[c.idx()][side] {
                    let l = if self.chess960 { (b'a' + r.file()) as char } else { std };
                    s.push(if c == Color::White { l.to_ascii_uppercase() } else { l });
                }
            }
        }
        if s.len() == before {
            s.push('-');
        }
        let ep = self.ep.map_or("-".to_string(), |e| e.to_string());
        format!("{s} {ep} {} {}", self.halfmove, self.fullmove)
    }

    pub fn bb(&self, c: Color, k: Kind) -> Bitboard {
        self.pieces[k.idx()] & self.colors[c.idx()]
    }
    pub fn kinds(&self, k: Kind) -> Bitboard {
        self.pieces[k.idx()]
    }
    pub fn color(&self, c: Color) -> Bitboard {
        self.colors[c.idx()]
    }
    pub fn occ(&self) -> Bitboard {
        self.colors[0] | self.colors[1]
    }
    pub fn king(&self, c: Color) -> Square {
        Square((self.bb(c, Kind::King).trailing_zeros() & 63) as u8)
    }
    pub fn kind_at(&self, sq: Square) -> Option<Kind> {
        Kind::ALL.get(self.mailbox[sq.idx()] as usize).copied()
    }
    pub fn piece_at(&self, sq: Square) -> Option<(Color, Kind)> {
        let c = if self.colors[0] & sq.bb() != 0 { Color::White } else { Color::Black };
        self.kind_at(sq).map(|k| (c, k))
    }
    pub fn has_pieces(&self, c: Color) -> bool {
        self.color(c) & !self.pieces[Kind::Pawn.idx()] & !self.pieces[Kind::King.idx()] != 0
    }

    fn toggle(&mut self, c: Color, k: Kind, sq: Square) {
        self.pieces[k.idx()] ^= sq.bb();
        self.colors[c.idx()] ^= sq.bb();
        let added = self.pieces[k.idx()] & sq.bb() != 0;
        self.mailbox[sq.idx()] = if added { k as u8 } else { EMPTY };
        self.hash ^= KEYS.piece[c.idx()][k.idx()][sq.idx()];
    }

    pub fn compute_hash(&self) -> u64 {
        let mut h = 0;
        for sq in Squares(self.occ()) {
            if let Some((c, k)) = self.piece_at(sq) {
                h ^= KEYS.piece[c.idx()][k.idx()][sq.idx()];
            }
        }
        for c in 0..2 {
            for side in 0..2 {
                if let Some(r) = self.castling[c][side] {
                    h ^= KEYS.castle[c][side][r.file() as usize];
                }
            }
        }
        if let Some(e) = self.ep {
            h ^= KEYS.ep[e.file() as usize];
        }
        if self.stm == Color::Black {
            h ^= KEYS.side;
        }
        h
    }

    /// Pieces of both colours attacking `sq`.
    pub fn attackers_to(&self, sq: Square, occ: Bitboard) -> Bitboard {
        let p = &self.pieces;
        (attacks::pawn(Color::Black, sq) & self.bb(Color::White, Kind::Pawn))
            | (attacks::pawn(Color::White, sq) & self.bb(Color::Black, Kind::Pawn))
            | (attacks::knight(sq) & p[1])
            | (attacks::bishop(sq, occ) & (p[2] | p[4]))
            | (attacks::rook(sq, occ) & (p[3] | p[4]))
            | (attacks::king(sq) & p[5])
    }
    fn find_checkers(&self) -> Bitboard {
        self.attackers_to(self.king(self.stm), self.occ()) & self.color(!self.stm)
    }
    pub fn checkers(&self) -> Bitboard {
        self.checkers
    }
    pub fn in_check(&self) -> bool {
        self.checkers() != 0
    }

    /// Whether some pawn of the side to move may legally capture on `sq`.
    fn ep_is_legal(&self, sq: Square) -> bool {
        Squares(attacks::pawn(!self.stm, sq) & self.bb(self.stm, Kind::Pawn))
            .any(|from| self.ep_capture_ok(from, sq))
    }
    /// Both pawns leave the board squares, so king safety is checked directly.
    pub fn ep_capture_ok(&self, from: Square, sq: Square) -> bool {
        let captured = Square(sq.0 ^ 8).bb();
        let occ = (self.occ() ^ from.bb() ^ captured) | sq.bb();
        let attackers = self.attackers_to(self.king(self.stm), occ);
        attackers & self.color(!self.stm) & !captured == 0
    }

    fn drop_right(&mut self, c: Color, side: usize) {
        if let Some(r) = self.castling[c.idx()][side].take() {
            self.hash ^= KEYS.castle[c.idx()][side][r.file() as usize];
        }
    }
    fn clear_ep(&mut self) {
        if let Some(e) = self.ep.take() {
            self.hash ^= KEYS.ep[e.file() as usize];
        }
    }
    fn switch_side(&mut self) {
        self.stm = !self.stm;
        self.hash ^= KEYS.side;
        if self.stm == Color::White {
            self.fullmove += 1;
        }
    }

    /// Plays a legal move.
    pub fn make_move(&mut self, m: Move) {
        let (us, them) = (self.stm, !self.stm);
        let (from, to) = (m.from(), m.to());
        let kind = self.kind_at(from).expect("move from an empty square");
        self.clear_ep();
        self.halfmove += 1;
        let mut new_ep = None;

        if m.is_castle() {
            let king_side = to.file() > from.file();
            let (kf, rf) = if king_side { (6, 5) } else { (2, 3) };
            self.toggle(us, Kind::King, from);
            self.toggle(us, Kind::Rook, to);
            self.toggle(us, Kind::King, Square::new(kf, from.rank()));
            self.toggle(us, Kind::Rook, Square::new(rf, from.rank()));
        } else {
            if m.is_capture() {
                let sq = if m.is_ep() { Square(to.0 ^ 8) } else { to };
                let victim = self.kind_at(sq).expect("capture of an empty square");
                self.toggle(them, victim, sq);
            }
            self.toggle(us, kind, from);
            self.toggle(us, m.promotion().unwrap_or(kind), to);
            if kind == Kind::Pawn || m.is_capture() {
                self.halfmove = 0;
            }
            if m.flag() == Move::DOUBLE {
                new_ep = Some(Square(to.0 ^ 8));
            }
        }
        for side in [KING_SIDE, QUEEN_SIDE] {
            if kind == Kind::King || self.castling[us.idx()][side] == Some(from) {
                self.drop_right(us, side);
            }
            if self.castling[them.idx()][side] == Some(to) {
                self.drop_right(them, side);
            }
        }
        self.switch_side();
        if let Some(e) = new_ep.filter(|&e| self.ep_is_legal(e)) {
            self.ep = Some(e);
            self.hash ^= KEYS.ep[e.file() as usize];
        }
        self.checkers = self.find_checkers();
    }

    pub fn make_null(&mut self) {
        self.clear_ep();
        self.halfmove += 1;
        self.switch_side();
        self.checkers = 0; // the side that passed was not giving check
    }

    /// Can the side to move step back into the position hashed as `key`, one
    /// that was reached an odd number of plies ago?
    pub fn can_step_to(&self, key: u64) -> bool {
        let Some((a, b)) = STEPS.find(self.hash ^ key) else { return false };
        // The piece stands on one of the two squares; the other must be empty.
        let (here, there) = if self.kind_at(a).is_some() { (a, b) } else { (b, a) };
        let ours = self.colors[self.stm.idx()] & 1 << here.idx() != 0;
        ours && self.kind_at(there).is_none() && attacks::between(a, b) & self.occ() == 0
    }

    /// Neither side has enough material to deliver mate.
    pub fn insufficient_material(&self) -> bool {
        if self.pieces[0] | self.pieces[3] | self.pieces[4] != 0 {
            return false;
        }
        const DARK: u64 = 0xAA55_AA55_AA55_AA55;
        let (n, b) = (self.pieces[1], self.pieces[2]);
        (n | b).count_ones() <= 1 || (n == 0 && (b & DARK == 0 || b & !DARK == 0))
    }

    /// Does the exchange started by `m` win at least `threshold` centipawns?
    pub fn see_ge(&self, m: Move, threshold: i32) -> bool {
        const VALUE: [i32; 6] = [100, 320, 330, 500, 950, 20_000];
        if m.is_castle() {
            return threshold <= 0;
        }
        let (from, to) = (m.from(), m.to());
        let value_at = |sq| self.kind_at(sq).map_or(0, |k| VALUE[k.idx()]);
        let mut gain = if m.is_ep() { VALUE[0] } else { value_at(to) };
        let mut risk = value_at(from);
        if let Some(p) = m.promotion() {
            gain += VALUE[p.idx()] - VALUE[0];
            risk = VALUE[p.idx()];
        }
        let mut balance = gain - threshold;
        if balance < 0 {
            return false;
        }
        balance -= risk;
        if balance >= 0 {
            return true;
        }
        let mut occ = (self.occ() ^ from.bb()) | to.bb();
        if m.is_ep() {
            occ ^= Square(to.0 ^ 8).bb();
        }
        let diagonal = self.pieces[2] | self.pieces[4];
        let straight = self.pieces[3] | self.pieces[4];
        let mut attackers = self.attackers_to(to, occ) & occ;
        let mut side = !self.stm;
        loop {
            let ours = attackers & self.color(side);
            if ours == 0 {
                break;
            }
            let kind = Kind::ALL
                .into_iter()
                .find(|k| ours & self.pieces[k.idx()] != 0)
                .expect("attacker has a kind");
            let sq = ours & self.pieces[kind.idx()];
            occ ^= sq & sq.wrapping_neg();
            if matches!(kind, Kind::Pawn | Kind::Bishop | Kind::Queen) {
                attackers |= attacks::bishop(to, occ) & diagonal;
            }
            if matches!(kind, Kind::Rook | Kind::Queen) {
                attackers |= attacks::rook(to, occ) & straight;
            }
            attackers &= occ;
            side = !side;
            balance = -balance - 1 - VALUE[kind.idx()];
            if balance >= 0 {
                // A king may not recapture onto a defended square.
                if kind == Kind::King && attackers & self.color(side) != 0 {
                    side = !side;
                }
                break;
            }
        }
        side != self.stm
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn play(mut b: Board, moves: &str) -> Board {
        for m in moves.split(' ') {
            b.make_move(b.parse_uci(m).unwrap());
        }
        b
    }

    #[test]
    fn stepping_back_is_seen() {
        let start = Board::startpos();
        // Black can finish the shuffle with Ng8, but not from other positions.
        assert!(play(start, "g1f3 g8f6 f3g1").can_step_to(start.hash));
        assert!(!play(start, "g1f3 g8f6 b1c3").can_step_to(start.hash));
        assert!(!play(start, "e2e4").can_step_to(start.hash));
        // The only step back is White's, and it is Black's turn.
        assert!(!play(start, "g1f3").can_step_to(start.hash));
    }
    #[test]
    fn stepping_back_matches_the_legal_moves() {
        let mut rng = Rng(11);
        let mut seen = 0;
        for _ in 0..300 {
            let (mut b, mut keys) = (Board::startpos(), Vec::new());
            for _ in 0..150 {
                let moves = b.legal_moves();
                if moves.is_empty() {
                    break;
                }
                let span = (b.halfmove as usize).min(keys.len());
                for back in (1..=span).step_by(2) {
                    let key = keys[keys.len() - back];
                    let real = moves.iter().any(|&m| {
                        let mut next = b;
                        next.make_move(m);
                        next.hash == key
                    });
                    assert_eq!(b.can_step_to(key), real, "{} back {back}", b.fen());
                    seen += real as usize;
                }
                keys.push(b.hash);
                b.make_move(moves[rng.below(moves.len())]);
            }
        }
        assert!(seen > 100, "only {seen} repeats came up");
    }

    #[test]
    fn stored_checkers_stay_right() {
        let mut rng = Rng(3);
        let mut checks = 0;
        for _ in 0..200 {
            let mut b = Board::startpos();
            for _ in 0..150 {
                let moves = b.legal_moves();
                if moves.is_empty() {
                    break;
                }
                b.make_move(moves[rng.below(moves.len())]);
                assert_eq!(b.checkers(), b.find_checkers(), "{}", b.fen());
                checks += b.in_check() as usize;
                if !b.in_check() {
                    let mut passed = b;
                    passed.make_null();
                    assert_eq!(passed.checkers(), passed.find_checkers(), "{}", b.fen());
                }
            }
        }
        assert!(checks > 100);
    }
}
