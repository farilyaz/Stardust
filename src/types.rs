//! Basic chess types shared by the whole engine.
use std::fmt;
use std::mem::MaybeUninit;

pub type Bitboard = u64;

/// Squares run from a1 = 0 to h8 = 63.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct Square(pub u8);

impl Square {
    pub const fn new(file: u8, rank: u8) -> Self {
        Square(rank * 8 + file)
    }
    /// Always below 64, which spares every table lookup a check.
    #[inline(always)]
    pub const fn idx(self) -> usize {
        (self.0 & 63) as usize
    }
    #[inline(always)]
    pub const fn bb(self) -> Bitboard {
        1 << self.0
    }
    pub const fn file(self) -> u8 {
        self.0 & 7
    }
    pub const fn rank(self) -> u8 {
        self.0 >> 3
    }
    pub fn parse(s: &str) -> Option<Self> {
        match s.as_bytes() {
            [f @ b'a'..=b'h', r @ b'1'..=b'8'] => Some(Square::new(f - b'a', r - b'1')),
            _ => None,
        }
    }
}

impl fmt::Display for Square {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{}{}", (b'a' + self.file()) as char, self.rank() + 1)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Color {
    White,
    Black,
}

impl Color {
    pub const ALL: [Color; 2] = [Color::White, Color::Black];
    pub const fn idx(self) -> usize {
        self as usize
    }
    /// Rank as seen from this side (0 = own back rank).
    pub const fn rel_rank(self, rank: u8) -> u8 {
        match self {
            Color::White => rank,
            Color::Black => 7 - rank,
        }
    }
}

impl std::ops::Not for Color {
    type Output = Color;
    fn not(self) -> Color {
        match self {
            Color::White => Color::Black,
            Color::Black => Color::White,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Kind {
    Pawn,
    Knight,
    Bishop,
    Rook,
    Queen,
    King,
}

impl Kind {
    pub const ALL: [Kind; 6] =
        [Kind::Pawn, Kind::Knight, Kind::Bishop, Kind::Rook, Kind::Queen, Kind::King];
    pub const PROMOTIONS: [Kind; 4] = [Kind::Queen, Kind::Knight, Kind::Rook, Kind::Bishop];
    pub const fn idx(self) -> usize {
        self as usize
    }
    pub fn letter(self) -> char {
        ['p', 'n', 'b', 'r', 'q', 'k'][self.idx()]
    }
    pub fn from_letter(c: char) -> Option<Self> {
        "pnbrqk".find(c.to_ascii_lowercase()).map(|i| Kind::ALL[i])
    }
}

/// 16-bit move: from (6), to (6), flags (4). Flag bit 2 marks captures and bit
/// 3 marks promotions. Castling is stored as "king takes own rook", which makes
/// standard chess and Chess960 identical internally.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Hash)]
pub struct Move(pub u16);

impl Move {
    pub const NONE: Move = Move(0);
    pub const QUIET: u16 = 0;
    pub const DOUBLE: u16 = 1;
    pub const CASTLE: u16 = 2;
    pub const CAPTURE: u16 = 4;
    pub const EP: u16 = 5;
    pub const PROMO: u16 = 8;

    pub const fn new(from: Square, to: Square, flag: u16) -> Self {
        Move(from.0 as u16 | (to.0 as u16) << 6 | flag << 12)
    }
    pub const fn from(self) -> Square {
        Square((self.0 & 63) as u8)
    }
    pub const fn to(self) -> Square {
        Square((self.0 >> 6 & 63) as u8)
    }
    pub const fn flag(self) -> u16 {
        self.0 >> 12
    }
    pub const fn is_capture(self) -> bool {
        self.flag() & 4 != 0
    }
    pub const fn is_castle(self) -> bool {
        self.flag() == Self::CASTLE
    }
    pub const fn is_ep(self) -> bool {
        self.flag() == Self::EP
    }
    pub fn promotion(self) -> Option<Kind> {
        (self.flag() & 8 != 0).then(|| Kind::ALL[1 + (self.flag() & 3) as usize])
    }
    /// Neither a capture nor a promotion.
    pub const fn is_quiet(self) -> bool {
        self.flag() < 4
    }
    pub fn is_none(self) -> bool {
        self == Move::NONE
    }
    pub fn uci(self, chess960: bool) -> String {
        if self.is_none() {
            return "0000".into();
        }
        let (from, mut to) = (self.from(), self.to());
        if self.is_castle() && !chess960 {
            to = Square::new(if to.file() > from.file() { 6 } else { 2 }, from.rank());
        }
        let promo = self.promotion().map(|k| k.letter().to_string()).unwrap_or_default();
        format!("{from}{to}{promo}")
    }
}

/// Fixed-size move list; no legal chess position exceeds 218 moves, and `push_all`
/// wants room for 64 more.
/// Only the first `len` are ever written or read: blanking the rest of the list
/// at every node would cost more than filling it.
#[derive(Clone, Copy)]
pub struct MoveList {
    moves: [MaybeUninit<Move>; 288],
    len: usize,
}

impl Default for MoveList {
    #[inline(always)]
    fn default() -> Self {
        MoveList { moves: [MaybeUninit::uninit(); 288], len: 0 }
    }
}

impl MoveList {
    pub fn push(&mut self, m: Move) {
        self.moves[self.len].write(m);
        self.len += 1;
    }

    /// The moves from one square to each of `targets`, which are captures on `theirs`.
    /// Four are written at a time, whether or not there are as many: the processor
    /// guesses the end of a short loop wrong too often.
    #[inline(always)]
    pub fn push_all(&mut self, from: Square, mut targets: Bitboard, theirs: Bitboard) {
        let count = targets.count_ones() as usize;
        let room = &mut self.moves[self.len..];
        assert!(room.len() >= 64);
        let mut n = 0;
        while n < count {
            for k in 0..4 {
                let to = targets.trailing_zeros() & 63;
                let capture = (theirs >> to & 1) as u16 * Move::CAPTURE;
                // SAFETY: `count` is at most 64 and `n` goes up in fours, so this is below 64.
                unsafe { room.get_unchecked_mut(n + k) }.write(Move::new(
                    from,
                    Square(to as u8),
                    capture,
                ));
                targets &= targets.wrapping_sub(1);
            }
            n += 4;
        }
        self.len += count;
    }

    /// Writes this move, and keeps it only if `wanted`.
    #[inline(always)]
    pub fn push_if(&mut self, m: Move, wanted: bool) {
        self.moves[self.len].write(m);
        self.len += wanted as usize;
    }
}

impl std::ops::Deref for MoveList {
    type Target = [Move];
    fn deref(&self) -> &[Move] {
        // SAFETY: `push` wrote the first `len`.
        unsafe { self.moves[..self.len].assume_init_ref() }
    }
}

impl std::ops::DerefMut for MoveList {
    fn deref_mut(&mut self) -> &mut [Move] {
        // SAFETY: `push` wrote the first `len`.
        unsafe { self.moves[..self.len].assume_init_mut() }
    }
}

/// More than one square? Cheaper than counting them.
#[inline(always)]
pub const fn several(b: Bitboard) -> bool {
    b & b.wrapping_sub(1) != 0
}

/// Iterates over the set squares of a bitboard.
pub struct Squares(pub Bitboard);

impl Iterator for Squares {
    type Item = Square;
    #[inline(always)]
    fn next(&mut self) -> Option<Square> {
        if self.0 == 0 {
            return None;
        }
        let sq = Square(self.0.trailing_zeros() as u8);
        self.0 &= self.0 - 1;
        Some(sq)
    }
}

/// Small deterministic generator, used for hashing keys, magics and openings.
pub struct Rng(pub u64);

impl Rng {
    pub const fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    /// Uniform in [0, 1).
    pub fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
}
