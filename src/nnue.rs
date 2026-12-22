//! Efficiently updatable network: (768 x K -> H) x 2 perspectives -> 8 x 2 outputs.
//!
//! Each perspective is mirrored so its own king stands on files a to d, and
//! that king's square picks one of K sets of input weights (king buckets), so
//! the network can value pieces differently around a castled or a central king.
//! The output layer is chosen by the number of pieces left. Output 0 is the
//! score, output 1 the expected absolute error.
//!
//! Nova networks (`SDNNUE05`, ARCHITECTURE.md) share the first layer and its
//! incremental updates, then take a pairwise product and a deep head per
//! output bucket instead of the single output layer.
//!
//! File layout (little endian): magic, u32 hidden size, u8 king bucket for each
//! of the 32 king squares (rank by rank, files a to d, from that side's view),
//! i16 feature weights [768 K][H], i16 feature biases [H], i16 output weights
//! [8][2][2H], i32 output biases [8][2]. Older files without the king buckets
//! load as one bucket.
//!
//! Threat networks (`SDNNUE06`) are the same plus one more table, i16 [768][H]
//! after the feature weights: a row for each piece en prise (attacked and not
//! defended, or attacked by a cheaper piece),
//! indexed like the piece features and shared by every king bucket.
use crate::attacks;
use crate::board::Board;
use crate::eval::{Eval, MAX_EVAL};
use crate::types::*;

pub const MAGIC: &[u8; 8] = b"SDNNUE03";
/// Files from before king buckets: the same, without the bucket table.
const MAGIC_V2: &[u8; 8] = b"SDNNUE02";
/// SDNNUE03 with the threat table.
pub const THREAT_MAGIC: &[u8; 8] = b"SDNNUE06";
/// Piece-square features in one king bucket.
pub const FEATURES: usize = 768;
/// King buckets for new networks. Fine near the home corner, where kings live
/// most of the game, and coarse further up the board.
pub const KING_LAYOUT: [u8; 32] = [
    0, 1, 2, 3, //
    4, 4, 5, 5, //
    6, 6, 6, 6, //
    7, 7, 7, 7, //
    7, 7, 7, 7, //
    7, 7, 7, 7, //
    7, 7, 7, 7, //
    7, 7, 7, 7, //
];
/// Nova's king buckets: one per square on the first three ranks (files a to d
/// after mirroring), then coarser. Must match NOVA_KINGS in kaggle/train_gpu.py.
pub const NOVA_KINGS: [u8; 32] = [
    0, 1, 2, 3, //
    4, 5, 6, 7, //
    8, 9, 10, 11, //
    12, 12, 13, 13, //
    14, 14, 15, 15, //
    14, 14, 15, 15, //
    14, 14, 15, 15, //
    14, 14, 15, 15, //
];
pub const NOVA_MAGIC: &[u8; 8] = b"SDNNUE05";
/// Nova's head: output buckets, and the sizes of its two hidden layers.
pub const NOVA_BUCKETS: usize = 16;
const L2: usize = 16;
const L3: usize = 32;
/// The pairwise product's scale: `(a * b) >> 9` of two values up to 255.
const QP: f32 = 127.0;
/// Largest first layer a Nova network may have (per side).
const NOVA_MAX: usize = 2048;
/// One bucket: the same as a network without king buckets.
pub const FLAT: [u8; 32] = [0; 32];
pub const BUCKETS: usize = 8;
pub const QA: i32 = 255;
pub const QB: i32 = 64;
pub const SCALE: i32 = 400;
const MAX_HIDDEN: usize = 4096;

#[derive(Clone, Debug, PartialEq)]
pub struct Network {
    pub hidden: usize,
    /// King bucket for each king square, as in `king_slot`.
    pub kings: [u8; 32],
    pub feature_weights: Vec<i16>,
    pub feature_biases: Vec<i16>,
    /// One row per attacked piece, [768][H]; empty for networks without threats.
    pub threat_weights: Vec<i16>,
    pub output_weights: Vec<i16>,
    pub output_biases: Vec<i32>,
    /// Nova's deep head; `None` for the single output layer.
    pub head: Option<Box<Head>>,
}

/// Nova's layers after the first, for each of the 16 output buckets.
#[derive(Clone, Debug, PartialEq)]
pub struct Head {
    /// [bucket][input][L2], int8 at scale QB: one row of L2 weights per input,
    /// so only the inputs that are not zero are visited.
    pub w2: Vec<i8>,
    pub b2: Vec<f32>,
    /// [bucket][L3][2 L2]
    pub w3: Vec<f32>,
    pub b3: Vec<f32>,
    /// `w3` transposed, [bucket][2 L2][L3], built on loading (not in the file).
    pub w3t: Vec<f32>,
    /// [bucket][2][L3 + 2 L2]: from L3 and, skipping it, from L2's activations.
    pub w4: Vec<f32>,
    pub b4: Vec<f32>,
}

impl Head {
    pub fn new(
        w2: Vec<i8>,
        b2: Vec<f32>,
        w3: Vec<f32>,
        b3: Vec<f32>,
        w4: Vec<f32>,
        b4: Vec<f32>,
    ) -> Self {
        let mut w3t = vec![0.0; w3.len()];
        for b in 0..w3.len() / (L3 * 2 * L2) {
            for k in 0..L3 {
                for j in 0..2 * L2 {
                    w3t[(b * 2 * L2 + j) * L3 + k] = w3[(b * L3 + k) * 2 * L2 + j];
                }
            }
        }
        Head { w2, b2, w3, b3, w3t, w4, b4 }
    }
}

/// Nova's output bucket: the piece-count bucket, plus 8 with a queen on the board.
pub fn nova_bucket(board: &Board) -> usize {
    let queens = board.bb(Color::White, Kind::Queen) | board.bb(Color::Black, Kind::Queen);
    bucket(board) + 8 * (queens != 0) as usize
}

/// Hidden layer values seen from White and from Black, stored back to back.
#[derive(Clone, Default, Debug, PartialEq)]
pub struct Accumulator(pub Vec<i16>, pub [Bitboard; 2]);

/// Saved accumulators, one for each side, half of the board and king bucket,
/// with the pieces each was computed for. When a king move changes bucket, the
/// saved one is brought up to date by the few pieces that differ, instead of
/// adding up every piece again. One per search thread.
#[derive(Clone, Default)]
pub struct RefreshCache {
    /// The network the entries belong to.
    owner: usize,
    entries: Vec<(Vec<i16>, [[u64; 6]; 2])>,
}

/// Is the view of this colour flipped left to right?
pub fn mirrored(board: &Board, view: Color) -> bool {
    board.king(view).file() >= 4
}

pub fn feature(view: Color, mirror: bool, c: Color, k: Kind, sq: Square) -> usize {
    let flip = if view == Color::White { 0 } else { 56 } ^ if mirror { 7 } else { 0 };
    (c != view) as usize * 384 + k.idx() * 64 + (sq.idx() ^ flip)
}

/// Where this side's king stands in its own view: rank * 4 + file, 0 to 31.
pub fn king_slot(board: &Board, view: Color) -> usize {
    let flip =
        if view == Color::White { 0 } else { 56 } ^ if mirrored(board, view) { 7 } else { 0 };
    let sq = board.king(view).idx() ^ flip;
    sq / 8 * 4 + sq % 8
}

/// Number of king buckets in a layout.
pub fn king_buckets(kings: &[u8; 32]) -> usize {
    kings.iter().map(|&k| k as usize).max().unwrap_or(0) + 1
}

/// The squares `c` attacks: by pawns, by pawns and minor pieces, by those and
/// rooks, and by every piece.
fn attack_tiers(board: &Board, c: Color) -> [Bitboard; 4] {
    const FILE_A: Bitboard = 0x0101_0101_0101_0101;
    const FILE_H: Bitboard = FILE_A << 7;
    let occ = board.occ();
    let p = board.bb(c, Kind::Pawn);
    let pawns = match c {
        Color::White => ((p << 7) & !FILE_H) | ((p << 9) & !FILE_A),
        Color::Black => ((p >> 9) & !FILE_H) | ((p >> 7) & !FILE_A),
    };
    let from = |kinds: &[Kind]| {
        let mut a = 0;
        for &k in kinds {
            for sq in Squares(board.bb(c, k)) {
                a |= attacks::piece(k, sq, occ);
            }
        }
        a
    };
    let minors = pawns | from(&[Kind::Knight, Kind::Bishop]);
    let rooks = minors | from(&[Kind::Rook]);
    [pawns, minors, rooks, rooks | from(&[Kind::Queen, Kind::King])]
}

/// Each colour's pieces that are en prise: attacked and not defended, or
/// attacked by a cheaper piece.
pub fn threatened(board: &Board) -> [Bitboard; 2] {
    let tiers = [attack_tiers(board, Color::White), attack_tiers(board, Color::Black)];
    let mut t = [0; 2];
    for c in Color::ALL {
        let (theirs, ours) = (&tiers[(!c).idx()], &tiers[c.idx()]);
        let minors = board.bb(c, Kind::Knight) | board.bb(c, Kind::Bishop);
        let (rooks, queens) = (board.bb(c, Kind::Rook), board.bb(c, Kind::Queen));
        let hanging = board.color(c) & theirs[3] & !ours[3];
        let cheaper = (minors & theirs[0]) | (rooks & theirs[1]) | (queens & theirs[2]);
        t[c.idx()] = (hanging | cheaper) & !board.bb(c, Kind::King);
    }
    t
}

/// Squares where a piece of `c` stood before and a different one stands now,
/// which only castling can do.
fn replaced(old: &Board, new: &Board, c: Color) -> Bitboard {
    if old.bb(c, Kind::King) == new.bb(c, Kind::King) {
        return 0;
    }
    old.color(c) & new.color(c) & (old.bb(c, Kind::Rook) ^ new.bb(c, Kind::Rook))
}

/// Weight rows to add to and take from an accumulator together.
#[derive(Default)]
struct Rows<'a> {
    adds: Few<'a>,
    subs: Few<'a>,
}
struct Few<'a>([&'a [i16]; 40], usize);
impl Default for Few<'_> {
    fn default() -> Self {
        Few([&[]; 40], 0)
    }
}

impl<'a> Rows<'a> {
    fn add(&mut self, row: &'a [i16]) {
        self.adds.0[self.adds.1] = row;
        self.adds.1 += 1;
    }
    fn sub(&mut self, row: &'a [i16]) {
        self.subs.0[self.subs.1] = row;
        self.subs.1 += 1;
    }
    /// `to = from + adds - subs`, with a loop of its own for each usual count so
    /// that every value is loaded and stored once.
    fn apply(&self, from: &[i16], to: &mut [i16]) {
        let (a, s) = (&self.adds.0[..self.adds.1], &self.subs.0[..self.subs.1]);
        // The first three of each, then the rest one by one.
        macro_rules! pick {
            ($($x:literal $y:literal),*) => {
                match (a.len().min(3), s.len().min(3)) {
                    $(($x, $y) => combine::<$x, $y>(from, to, a, s),)*
                    _ => unreachable!(),
                }
            };
        }
        pick!(0 0, 0 1, 0 2, 0 3, 1 0, 1 1, 1 2, 1 3, 2 0, 2 1, 2 2, 2 3, 3 0, 3 1, 3 2, 3 3);
        for row in a.iter().skip(3) {
            to.iter_mut().zip(*row).for_each(|(x, w)| *x = x.wrapping_add(*w));
        }
        for row in s.iter().skip(3) {
            to.iter_mut().zip(*row).for_each(|(x, w)| *x = x.wrapping_sub(*w));
        }
    }
}

fn combine<const A: usize, const S: usize>(
    from: &[i16],
    to: &mut [i16],
    adds: &[&[i16]],
    subs: &[&[i16]],
) {
    let h = from.len();
    let to = &mut to[..h];
    let adds: [&[i16]; A] = std::array::from_fn(|j| &adds[j][..h]);
    let subs: [&[i16]; S] = std::array::from_fn(|j| &subs[j][..h]);
    for i in 0..h {
        let mut x = from[i];
        for row in &adds {
            x = x.wrapping_add(row[i]);
        }
        for row in &subs {
            x = x.wrapping_sub(row[i]);
        }
        to[i] = x;
    }
}

pub fn bucket(board: &Board) -> usize {
    (board.occ().count_ones() as usize).saturating_sub(2).min(31) / 4
}

impl Network {
    pub fn to_bytes(&self) -> Vec<u8> {
        if let Some(head) = &self.head {
            let mut out = NOVA_MAGIC.to_vec();
            out.extend((self.hidden as u32).to_le_bytes());
            out.extend(self.kings);
            out.extend([NOVA_BUCKETS as u8, L2 as u8, L3 as u8, 0]);
            for part in [&self.feature_weights, &self.feature_biases] {
                out.extend(part.iter().flat_map(|w| w.to_le_bytes()));
            }
            out.extend(head.w2.iter().map(|&w| w as u8));
            for part in [&head.b2, &head.w3, &head.b3, &head.w4, &head.b4] {
                out.extend(part.iter().flat_map(|w| w.to_le_bytes()));
            }
            return out;
        }
        let threats = !self.threat_weights.is_empty();
        let mut out = if threats { THREAT_MAGIC } else { MAGIC }.to_vec();
        out.extend((self.hidden as u32).to_le_bytes());
        out.extend(self.kings);
        for part in [
            &self.feature_weights,
            &self.threat_weights,
            &self.feature_biases,
            &self.output_weights,
        ] {
            out.extend(part.iter().flat_map(|w| w.to_le_bytes()));
        }
        out.extend(self.output_biases.iter().flat_map(|b| b.to_le_bytes()));
        out
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        if data.len() >= 8 && &data[..8] == NOVA_MAGIC {
            return Self::from_nova_bytes(data);
        }
        let threats = data.len() >= 8 && &data[..8] == THREAT_MAGIC;
        if data.len() < 12 || (&data[..8] != MAGIC && &data[..8] != MAGIC_V2 && !threats) {
            return Err("not a Stardust network".into());
        }
        let hidden = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
        if hidden == 0 || hidden > MAX_HIDDEN {
            return Err("unsupported hidden size".into());
        }
        let (kings, start) = match &data[..8] == MAGIC || threats {
            true if data.len() >= 44 => (data[12..44].try_into().unwrap(), 44),
            true => return Err("network file has the wrong length".into()),
            false => (FLAT, 12),
        };
        if king_buckets(&kings) > 32 {
            return Err("too many king buckets".into());
        }
        let rows = FEATURES * king_buckets(&kings);
        let threat_rows = if threats { FEATURES } else { 0 };
        let shorts = (rows + threat_rows) * hidden + hidden + BUCKETS * 4 * hidden;
        if data.len() != start + shorts * 2 + BUCKETS * 8 {
            return Err("network file has the wrong length".into());
        }
        let data = &data[start..];
        let mut w =
            data[..shorts * 2].as_chunks::<2>().0.iter().map(|b| i16::from_le_bytes([b[0], b[1]]));
        let mut take = |n: usize| w.by_ref().take(n).collect::<Vec<i16>>();
        let feature_weights = take(rows * hidden);
        let threat_weights = take(threat_rows * hidden);
        let feature_biases = take(hidden);
        let output_weights = take(BUCKETS * 4 * hidden);
        // Larger weights would overflow the 16-bit products in `evaluate`.
        if output_weights.iter().any(|w| w.abs() > 127) {
            return Err("network output weights are out of range".into());
        }
        let output_biases =
            data[shorts * 2..].as_chunks::<4>().0.iter().map(|b| i32::from_le_bytes(*b)).collect();
        Ok(Network {
            hidden,
            kings,
            feature_weights,
            feature_biases,
            threat_weights,
            output_weights,
            output_biases,
            head: None,
        })
    }

    fn from_nova_bytes(data: &[u8]) -> Result<Self, String> {
        if data.len() < 48 {
            return Err("network file has the wrong length".into());
        }
        let hidden = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
        if hidden == 0 || hidden > NOVA_MAX || !hidden.is_multiple_of(16) {
            return Err("unsupported hidden size".into());
        }
        let kings: [u8; 32] = data[12..44].try_into().unwrap();
        if king_buckets(&kings) > 32 {
            return Err("too many king buckets".into());
        }
        if data[44..47] != [NOVA_BUCKETS as u8, L2 as u8, L3 as u8] {
            return Err("unsupported Nova head".into());
        }
        let rows = FEATURES * king_buckets(&kings);
        let nb = NOVA_BUCKETS;
        let floats = nb * (L2 + L3 * 2 * L2 + L3 + 2 * (L3 + 2 * L2) + 2);
        let shorts = rows * hidden + hidden;
        if data.len() != 48 + shorts * 2 + nb * hidden * L2 + floats * 4 {
            return Err("network file has the wrong length".into());
        }
        let mut at = 48;
        let mut i16s = |n: usize| {
            let v = data[at..at + 2 * n]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| i16::from_le_bytes(*b))
                .collect();
            at += 2 * n;
            v
        };
        let feature_weights: Vec<i16> = i16s(rows * hidden);
        let feature_biases: Vec<i16> = i16s(hidden);
        let w2: Vec<i8> = data[at..at + nb * hidden * L2].iter().map(|&b| b as i8).collect();
        at += nb * hidden * L2;
        let mut f32s = |n: usize| {
            let v: Vec<f32> = data[at..at + 4 * n]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            at += 4 * n;
            v
        };
        let b2 = f32s(nb * L2);
        let w3 = f32s(nb * L3 * 2 * L2);
        let b3 = f32s(nb * L3);
        let w4 = f32s(nb * 2 * (L3 + 2 * L2));
        let b4 = f32s(nb * 2);
        Ok(Network {
            hidden,
            kings,
            feature_weights,
            feature_biases,
            threat_weights: Vec::new(),
            output_weights: Vec::new(),
            output_biases: Vec::new(),
            head: Some(Box::new(Head::new(w2, b2, w3, b3, w4, b4))),
        })
    }

    pub fn load(path: &str) -> Result<Self, String> {
        Self::from_bytes(&std::fs::read(path).map_err(|e| format!("{path}: {e}"))?)
    }

    fn row(&self, f: usize) -> &[i16] {
        &self.feature_weights[f * self.hidden..][..self.hidden]
    }

    /// First feature row of this side's king bucket.
    fn base(&self, board: &Board, view: Color) -> usize {
        self.kings[king_slot(board, view)] as usize * FEATURES
    }

    fn threat_row(&self, f: usize) -> &[i16] {
        &self.threat_weights[f * self.hidden..][..self.hidden]
    }

    /// Adds the rows of every attacked piece, for networks with threats.
    fn add_threats(&self, board: &Board, view: Color, acc: &mut [i16]) {
        if self.threat_weights.is_empty() {
            return;
        }
        let (mirror, t) = (mirrored(board, view), threatened(board));
        for c in Color::ALL {
            for k in Kind::ALL {
                for sq in Squares(board.bb(c, k) & t[c.idx()]) {
                    let row = self.threat_row(feature(view, mirror, c, k, sq));
                    acc.iter_mut().zip(row).for_each(|(a, w)| *a = a.wrapping_add(*w));
                }
            }
        }
    }

    fn refresh_view(&self, board: &Board, view: Color, acc: &mut [i16]) {
        acc.copy_from_slice(&self.feature_biases);
        let (mirror, base) = (mirrored(board, view), self.base(board, view));
        for sq in Squares(board.occ()) {
            if let Some((c, k)) = board.piece_at(sq) {
                let row = self.row(base + feature(view, mirror, c, k, sq));
                acc.iter_mut().zip(row).for_each(|(a, w)| *a = a.wrapping_add(*w));
            }
        }
        self.add_threats(board, view, acc);
    }

    /// Like `refresh_view`, from the saved accumulator for this bucket.
    fn refresh_cached(
        &self,
        board: &Board,
        view: Color,
        acc: &mut [i16],
        cache: &mut RefreshCache,
    ) {
        let owner = self.feature_weights.as_ptr() as usize;
        let slots = 2 * 2 * king_buckets(&self.kings);
        if cache.owner != owner || cache.entries.len() != slots {
            let empty = (self.feature_biases.clone(), [[0; 6]; 2]);
            *cache = RefreshCache { owner, entries: vec![empty; slots] };
        }
        let mirror = mirrored(board, view);
        let base = self.base(board, view);
        let slot = (base / FEATURES * 2 + mirror as usize) * 2 + view.idx();
        let (saved, pieces) = &mut cache.entries[slot];
        for c in Color::ALL {
            for k in Kind::ALL {
                let now = board.bb(c, k);
                let was = &mut pieces[c.idx()][k.idx()];
                for sq in Squares(now & !*was) {
                    let row = self.row(base + feature(view, mirror, c, k, sq));
                    saved.iter_mut().zip(row).for_each(|(a, w)| *a = a.wrapping_add(*w));
                }
                for sq in Squares(*was & !now) {
                    let row = self.row(base + feature(view, mirror, c, k, sq));
                    saved.iter_mut().zip(row).for_each(|(a, w)| *a = a.wrapping_sub(*w));
                }
                *was = now;
            }
        }
        acc.copy_from_slice(saved);
        self.add_threats(board, view, acc);
    }

    pub fn refresh(&self, board: &Board) -> Accumulator {
        let mut acc = vec![0; 2 * self.hidden];
        for (view, half) in Color::ALL.into_iter().zip(acc.chunks_exact_mut(self.hidden)) {
            self.refresh_view(board, view, half);
        }
        let t = if self.threat_weights.is_empty() { [0; 2] } else { threatened(board) };
        Accumulator(acc, t)
    }

    /// Updates `next` from the accumulator of the previous position.
    pub fn update(
        &self,
        prev: &Accumulator,
        old: &Board,
        new: &Board,
        next: &mut Accumulator,
        cache: &mut RefreshCache,
    ) {
        let h = self.hidden;
        next.0.resize(2 * h, 0);
        // A move changes at most four piece squares; null moves change none.
        let mut added = [(Color::White, Kind::Pawn, Square(0)); 4];
        let mut removed = added;
        let (mut n_add, mut n_sub) = (0, 0);
        for c in Color::ALL {
            let changed = old.color(c) ^ new.color(c);
            if changed == 0 {
                continue;
            }
            for k in Kind::ALL {
                for sq in Squares(old.bb(c, k) ^ new.bb(c, k)) {
                    if new.bb(c, k) & sq.bb() != 0 {
                        added[n_add] = (c, k, sq);
                        n_add += 1;
                    } else {
                        removed[n_sub] = (c, k, sq);
                        n_sub += 1;
                    }
                }
            }
        }
        // Attacked pieces before and after, for networks with threats.
        let with_threats = !self.threat_weights.is_empty();
        let (t_old, t_new) =
            if with_threats { (prev.1, threatened(new)) } else { ([0; 2], [0; 2]) };
        next.1 = t_new;
        // Pieces that came to be en prise (true) or ceased to be: at most all 30.
        let mut flips = [(Color::White, Kind::Pawn, Square(0), false); 64];
        let mut n_flips = 0;
        if with_threats {
            for c in Color::ALL {
                let (was, now) = (t_old[c.idx()], t_new[c.idx()]);
                // A square may keep its flag while the piece on it changes.
                let moved = old.color(c) ^ new.color(c);
                for sq in Squares((was ^ now) | ((was | now) & (moved | replaced(old, new, c)))) {
                    let (before, after) = (old.kind_at(sq), new.kind_at(sq));
                    if let (true, Some(k)) = (was & sq.bb() != 0, before) {
                        flips[n_flips] = (c, k, sq, false);
                        n_flips += 1;
                    }
                    if let (true, Some(k)) = (now & sq.bb() != 0, after) {
                        flips[n_flips] = (c, k, sq, true);
                        n_flips += 1;
                    }
                }
            }
        }
        for view in Color::ALL {
            let from = &prev.0[view.idx() * h..][..h];
            let to = &mut next.0[view.idx() * h..][..h];
            let (mirror, base) = (mirrored(new, view), self.base(new, view));
            // A king move into another bucket or half of the board changes every feature.
            if mirror != mirrored(old, view) || base != self.base(old, view) {
                self.refresh_cached(new, view, to, cache);
                continue;
            }
            let row = |&(c, k, sq): &(Color, Kind, Square)| {
                self.row(base + feature(view, mirror, c, k, sq))
            };
            if n_flips > 0 {
                // Everything in one pass over the accumulator, as for a plain move.
                let mut rows = Rows::default();
                added[..n_add].iter().for_each(|p| rows.add(row(p)));
                removed[..n_sub].iter().for_each(|p| rows.sub(row(p)));
                for &(c, k, sq, now) in &flips[..n_flips] {
                    let w = self.threat_row(feature(view, mirror, c, k, sq));
                    if now {
                        rows.add(w)
                    } else {
                        rows.sub(w)
                    }
                }
                rows.apply(from, to);
                continue;
            }
            match (&added[..n_add], &removed[..n_sub]) {
                ([a], [s]) => {
                    let (a, s) = (row(a), row(s));
                    for i in 0..h {
                        to[i] = from[i].wrapping_add(a[i]).wrapping_sub(s[i]);
                    }
                }
                ([a], [s, t]) => {
                    let (a, s, t) = (row(a), row(s), row(t));
                    for i in 0..h {
                        to[i] = from[i].wrapping_add(a[i]).wrapping_sub(s[i]).wrapping_sub(t[i]);
                    }
                }
                (adds, subs) => {
                    to.copy_from_slice(from);
                    for p in adds {
                        to.iter_mut().zip(row(p)).for_each(|(x, w)| *x = x.wrapping_add(*w));
                    }
                    for p in subs {
                        to.iter_mut().zip(row(p)).for_each(|(x, w)| *x = x.wrapping_sub(*w));
                    }
                }
            }
        }
    }

    pub fn evaluate(&self, acc: &Accumulator, board: &Board) -> Eval {
        if let Some(head) = &self.head {
            return self.evaluate_nova(head, acc, board);
        }
        // Both outputs share the activations, so each is computed once.
        let sums = self.output_sums(acc, board);
        let b = bucket(board);
        let score = self.output(sums[0], b * 2).clamp(-MAX_EVAL, MAX_EVAL);
        Eval { score, uncertainty: self.output(sums[1], b * 2 + 1).clamp(0, 400) }
    }

    /// The score alone, at about two thirds of the cost of `evaluate`.
    pub fn score(&self, acc: &Accumulator, board: &Board) -> i32 {
        if self.head.is_some() {
            return self.evaluate(acc, board).score;
        }
        let (h, b) = (self.hidden, bucket(board));
        let mut sum = 0i64;
        for (i, view) in [board.stm, !board.stm].into_iter().enumerate() {
            let values = &acc.0[view.idx() * h..][..h];
            let weights = &self.output_weights[((b * 2) * 2 + i) * h..][..h];
            // Short runs cannot overflow 32 bits.
            for (vs, ws) in values.chunks(128).zip(weights.chunks(128)) {
                let mut s = 0i32;
                for (v, w) in vs.iter().zip(ws) {
                    let v = (*v).clamp(0, QA as i16);
                    s += v.wrapping_mul(*w) as i32 * v as i32;
                }
                sum += s as i64;
            }
        }
        self.output(sum, b * 2).clamp(-MAX_EVAL, MAX_EVAL)
    }

    /// An output in centipawns, from its weighted sum.
    fn output(&self, sum: i64, o: usize) -> i32 {
        let x = sum / QA as i64 + self.output_biases[o] as i64;
        (x * SCALE as i64 / (QA * QB) as i64) as i32
    }

    fn output_sums(&self, acc: &Accumulator, board: &Board) -> [i64; 2] {
        let (h, b) = (self.hidden, bucket(board));
        let mut sums = [0i64; 2];
        for (i, view) in [board.stm, !board.stm].into_iter().enumerate() {
            let values = &acc.0[view.idx() * h..][..h];
            let w0 = &self.output_weights[((b * 2) * 2 + i) * h..][..h];
            let w1 = &self.output_weights[((b * 2 + 1) * 2 + i) * h..][..h];
            // Short runs cannot overflow 32 bits.
            for ((vs, a), c) in values.chunks(128).zip(w0.chunks(128)).zip(w1.chunks(128)) {
                let (mut s0, mut s1) = (0i32, 0i32);
                for ((v, x), y) in vs.iter().zip(a).zip(c) {
                    let v = (*v).clamp(0, QA as i16);
                    s0 += v.wrapping_mul(*x) as i32 * v as i32;
                    s1 += v.wrapping_mul(*y) as i32 * v as i32;
                }
                sums[0] += s0 as i64;
                sums[1] += s1 as i64;
            }
        }
        sums
    }

    /// Nova: pairwise product of each side's two halves, then the bucket's head.
    fn evaluate_nova(&self, head: &Head, acc: &Accumulator, board: &Board) -> Eval {
        let (h, b) = (self.hidden, nova_bucket(board));
        let half = h / 2;
        // Pairwise products, 0 to 127, stm side first: a straight loop that vectorises.
        let mut prods = [0u8; NOVA_MAX];
        for (i, view) in [board.stm, !board.stm].into_iter().enumerate() {
            let (lo, hi) = acc.0[view.idx() * h..][..h].split_at(half);
            pair_products(lo, hi, &mut prods[i * half..][..half]);
        }
        // L2 as integers, visiting only non-zero products; blocks of 8 zeros are skipped at once.
        let w2 = &head.w2[b * h * L2..][..h * L2];
        // First the indices of the non-zero products, without branching on each byte.
        // Products are at most 127, so adding 0x7F to a byte sets its top bit exactly when it is
        // not zero, with no carry into the next byte. Blocks of eight zeros cost one test.
        let y = sparse_l2(&prods[..h], w2);
        // L2's dual activation: clipped, and clipped squared.
        let mut d = [0f32; 2 * L2];
        let b2 = &head.b2[b * L2..][..L2];
        for k in 0..L2 {
            let c = (y[k] as f32 * (1.0 / (QP * QB as f32)) + b2[k]).clamp(0.0, 1.0);
            d[k] = c;
            d[L2 + k] = c * c;
        }
        // L3 from the transposed weights: one axpy per input, which vectorises.
        let mut z: [f32; L3] = head.b3[b * L3..][..L3].try_into().unwrap();
        let w3t = &head.w3t[b * 2 * L2 * L3..][..2 * L2 * L3];
        for (rows, xs) in w3t.chunks_exact(4 * L3).zip(d.chunks_exact(4)) {
            let (r0, r1) = (&rows[..L3], &rows[L3..2 * L3]);
            let (r2, r3) = (&rows[2 * L3..3 * L3], &rows[3 * L3..]);
            for k in 0..L3 {
                z[k] += r0[k] * xs[0] + r1[k] * xs[1] + r2[k] * xs[2] + r3[k] * xs[3];
            }
        }
        z.iter_mut().for_each(|v| *v = v.clamp(0.0, 1.0));
        let n = L3 + 2 * L2;
        let out = |o: usize| {
            let row = &head.w4[(b * 2 + o) * n..][..n];
            let (wz, wd): (&[f32; L3], &[f32; 2 * L2]) =
                (row[..L3].try_into().unwrap(), row[L3..].try_into().unwrap());
            let mut lanes = [0f32; 8];
            for i in 0..L3 {
                lanes[i % 8] += wz[i] * z[i];
            }
            for i in 0..2 * L2 {
                lanes[i % 8] += wd[i] * d[i];
            }
            let s = lanes.iter().sum::<f32>() + head.b4[b * 2 + o];
            (s * SCALE as f32).round() as i32
        };
        Eval { score: out(0).clamp(-MAX_EVAL, MAX_EVAL), uncertainty: out(1).clamp(0, 400) }
    }
}

/// Nova's second layer: the sum over non-zero products p of p times that input's 16 weights.
#[inline]
fn sparse_l2(prods: &[u8], w2: &[i8]) -> [i32; L2] {
    let mut y = [0i32; L2];
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is always present on aarch64; i < prods.len() and w2 holds prods.len() rows
    // of L2 = 16 weights, so every 16-byte load stays inside w2.
    unsafe {
        use std::arch::aarch64::*;
        debug_assert!(w2.len() >= prods.len() * L2);
        let mut acc = [vdupq_n_s32(0); 4];
        for (blk, chunk) in prods.chunks_exact(8).enumerate() {
            let v = u64::from_le_bytes(chunk.try_into().unwrap());
            let mut m = v.wrapping_add(0x7F7F_7F7F_7F7F_7F7F) & 0x8080_8080_8080_8080;
            while m != 0 {
                let i = blk * 8 + (m.trailing_zeros() / 8) as usize;
                m &= m - 1;
                let p = *prods.get_unchecked(i) as i16;
                let w = vld1q_s8(w2.as_ptr().add(i * L2));
                // p <= 127 and |w| <= 128, so each product fits in 16 bits.
                let lo = vmulq_n_s16(vmovl_s8(vget_low_s8(w)), p);
                let hi = vmulq_n_s16(vmovl_high_s8(w), p);
                acc[0] = vaddw_s16(acc[0], vget_low_s16(lo));
                acc[1] = vaddw_high_s16(acc[1], lo);
                acc[2] = vaddw_s16(acc[2], vget_low_s16(hi));
                acc[3] = vaddw_high_s16(acc[3], hi);
            }
        }
        for (j, a) in acc.iter().enumerate() {
            vst1q_s32(y.as_mut_ptr().add(4 * j), *a);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for (blk, chunk) in prods.chunks_exact(8).enumerate() {
        let v = u64::from_le_bytes(chunk.try_into().unwrap());
        let mut m = v.wrapping_add(0x7F7F_7F7F_7F7F_7F7F) & 0x8080_8080_8080_8080;
        while m != 0 {
            let i = blk * 8 + (m.trailing_zeros() / 8) as usize;
            m &= m - 1;
            let p = prods[i] as i32;
            for (k, yk) in y.iter_mut().enumerate() {
                *yk += p * w2[i * L2 + k] as i32;
            }
        }
    }
    y
}

/// Nova's pairwise products: clamp both to 0..=QA, multiply, shift down to 0..=127.
#[inline]
fn pair_products(lo: &[i16], hi: &[i16], out: &mut [u8]) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is always present on aarch64; all three slices have the same length, a
    // multiple of 16 (hidden sizes are multiples of 32), and every access stays within it.
    unsafe {
        use std::arch::aarch64::*;
        debug_assert!(lo.len() == hi.len() && out.len() == lo.len() && lo.len().is_multiple_of(16));
        let (zero, top) = (vdupq_n_s16(0), vdupq_n_s16(QA as i16));
        for j in (0..lo.len()).step_by(16) {
            let f = |p: *const i16| {
                vreinterpretq_u16_s16(vminq_s16(vmaxq_s16(vld1q_s16(p), zero), top))
            };
            let p0 = vmulq_u16(f(lo.as_ptr().add(j)), f(hi.as_ptr().add(j)));
            let p1 = vmulq_u16(f(lo.as_ptr().add(j + 8)), f(hi.as_ptr().add(j + 8)));
            // A narrowing shift goes at most 8, so take the high byte, then halve it.
            let packed = vshrq_n_u8::<1>(vcombine_u8(vshrn_n_u16::<8>(p0), vshrn_n_u16::<8>(p1)));
            vst1q_u8(out.as_mut_ptr().add(j), packed);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for ((p, a), c) in out.iter_mut().zip(lo).zip(hi) {
        let (a, c) = ((*a).clamp(0, QA as i16) as u16, (*c).clamp(0, QA as i16) as u16);
        *p = (a.wrapping_mul(c) >> 9) as u8;
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn random_net() -> Network {
        let mut rng = Rng(3);
        let mut v = |n: usize, m: usize| -> Vec<i16> {
            (0..n).map(|_| rng.below(2 * m) as i16 - m as i16).collect()
        };
        Network {
            hidden: 16,
            kings: KING_LAYOUT,
            feature_weights: v(FEATURES * king_buckets(&KING_LAYOUT) * 16, 40),
            feature_biases: v(16, 40),
            threat_weights: Vec::new(),
            output_weights: v(64 * BUCKETS, 60),
            output_biases: vec![100; 2 * BUCKETS],
            head: None,
        }
    }

    #[test]
    fn file_round_trip_and_bad_files() {
        let net = random_net();
        let bytes = net.to_bytes();
        assert_eq!(Network::from_bytes(&bytes).unwrap(), net);
        assert!(Network::from_bytes(&bytes[..bytes.len() - 1]).is_err());
        assert!(Network::from_bytes(b"nope").is_err());
    }

    #[test]
    fn old_files_load_as_one_bucket() {
        let mut net = random_net();
        net.kings = FLAT;
        net.feature_weights.truncate(FEATURES * 16);
        let mut old = MAGIC_V2.to_vec();
        old.extend(16u32.to_le_bytes());
        old.extend(&net.to_bytes()[44..]);
        assert_eq!(Network::from_bytes(&old).unwrap(), net);
    }

    #[test]
    fn king_slots_are_seen_from_each_side() {
        let board = Board::startpos();
        // Kings on e1 and e8 are mirrored to d1 and d8: slot 3 for both.
        assert_eq!(king_slot(&board, Color::White), 3);
        assert_eq!(king_slot(&board, Color::Black), 3);
        let board = Board::from_fen("8/8/8/8/8/8/1k6/6K1 w - - 0 1").unwrap();
        assert_eq!(king_slot(&board, Color::White), 1); // g1 mirrors to b1
        assert_eq!(king_slot(&board, Color::Black), 6 * 4 + 1); // b2 is b7 from Black's side
    }

    pub(crate) fn random_nova() -> Network {
        let mut rng = Rng(5);
        let mut i16s = |n: usize, m: usize| -> Vec<i16> {
            (0..n).map(|_| rng.below(2 * m) as i16 - m as i16 + m as i16 / 2).collect()
        };
        let h = 32;
        let fw = i16s(FEATURES * king_buckets(&NOVA_KINGS) * h, 60);
        let fb = i16s(h, 60);
        let mut rng = Rng(7);
        let mut f = |n: usize| -> Vec<f32> {
            (0..n).map(|_| rng.below(2000) as f32 / 1000.0 - 1.0).collect()
        };
        let nb = NOVA_BUCKETS;
        let w2 = f(nb * h * L2).iter().map(|x| (x * 100.0) as i8).collect();
        let head = Head::new(
            w2,
            f(nb * L2),
            f(nb * L3 * 2 * L2),
            f(nb * L3),
            f(nb * 2 * (L3 + 2 * L2)),
            f(nb * 2),
        );
        Network {
            hidden: h,
            kings: NOVA_KINGS,
            feature_weights: fw,
            feature_biases: fb,
            threat_weights: Vec::new(),
            output_weights: Vec::new(),
            output_biases: Vec::new(),
            head: Some(Box::new(head)),
        }
    }

    #[test]
    fn nova_files_round_trip_and_evaluate() {
        let net = random_nova();
        let back = Network::from_bytes(&net.to_bytes()).unwrap();
        assert_eq!(net, back);
        let mut bytes = net.to_bytes();
        bytes.pop();
        assert!(Network::from_bytes(&bytes).is_err());
        let mut scores = std::collections::HashSet::new();
        for fen in [
            crate::board::START_FEN,
            "8/8/4k3/8/8/8/4K3/Q7 w - - 0 1",
            "8/8/4k3/8/8/8/4K3/7R b - - 0 1",
        ] {
            let board = Board::from_fen(fen).unwrap();
            let e = back.evaluate(&back.refresh(&board), &board);
            assert!(e.uncertainty >= 0 && e.score.abs() <= MAX_EVAL);
            scores.insert(e.score);
        }
        assert!(scores.len() > 1, "different positions should score differently");
    }

    #[test]
    fn nova_incremental_updates_match_refresh() {
        let net = random_nova();
        let mut rng = Rng(13);
        let mut board =
            Board::from_fen("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1")
                .unwrap();
        let mut acc = net.refresh(&board);
        let mut cache = RefreshCache::default();
        for _ in 0..300 {
            let moves = board.legal_moves();
            if moves.is_empty() {
                break;
            }
            let old = board;
            board.make_move(moves[rng.below(moves.len())]);
            let mut next = Accumulator::default();
            net.update(&acc, &old, &board, &mut next, &mut cache);
            acc = next;
            assert_eq!(acc, net.refresh(&board));
            assert_eq!(net.evaluate(&acc, &board), net.evaluate(&net.refresh(&board), &board));
        }
    }

    fn random_threat_net() -> Network {
        let mut net = random_net();
        let mut rng = Rng(5);
        net.threat_weights = (0..FEATURES * 16).map(|_| rng.below(80) as i16 - 40).collect();
        net
    }

    #[test]
    fn threat_files_round_trip() {
        let net = random_threat_net();
        let bytes = net.to_bytes();
        assert_eq!(&bytes[..8], THREAT_MAGIC);
        assert_eq!(Network::from_bytes(&bytes).unwrap(), net);
        assert!(Network::from_bytes(&bytes[..bytes.len() - 1]).is_err());
    }

    #[test]
    fn threats_are_pieces_en_prise() {
        // The white knight on f3 is attacked by the e4 pawn; nothing black is attacked.
        let b = Board::from_fen("4k3/8/8/8/4p3/5N2/8/4K3 w - - 0 1").unwrap();
        let t = threatened(&b);
        assert_eq!(t[Color::White.idx()], Square(21).bb());
        assert_eq!(t[Color::Black.idx()], 0);
        // Knights on d4 and e6 attack each other, both defended by pawns: neither is
        // en prise. The undefended rook on a8 attacked by the bishop on h1 is.
        let b = Board::from_fen("r3k3/3p4/4n3/8/3N4/4P3/8/4K2B w - - 0 1").unwrap();
        let t = threatened(&b);
        assert_eq!(t[Color::White.idx()], 0);
        assert_eq!(t[Color::Black.idx()], Square(56).bb());
    }

    #[test]
    fn threat_updates_match_refresh() {
        let net = random_threat_net();
        let mut rng = Rng(13);
        for fen in [
            crate::board::START_FEN,
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        ] {
            let mut board = Board::from_fen(fen).unwrap();
            let mut acc = net.refresh(&board);
            let mut cache = RefreshCache::default();
            for _ in 0..300 {
                let moves = board.legal_moves();
                if moves.is_empty() {
                    break;
                }
                let old = board;
                board.make_move(moves[rng.below(moves.len())]);
                let mut next = Accumulator::default();
                net.update(&acc, &old, &board, &mut next, &mut cache);
                acc = next;
                assert_eq!(acc, net.refresh(&board));
            }
        }
    }

    #[test]
    fn incremental_updates_match_refresh() {
        let net = random_net();
        let mut rng = Rng(11);
        for fen in [
            crate::board::START_FEN,
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "bqnb1rkr/pp3ppp/3ppn2/2p5/5P2/P2P4/NPP1P1PP/BQ1BNRKR w HFhf - 2 9",
        ] {
            let mut board = Board::from_fen(fen).unwrap();
            let mut acc = net.refresh(&board);
            let mut cache = RefreshCache::default();
            for _ in 0..200 {
                let moves = board.legal_moves();
                if moves.is_empty() {
                    break;
                }
                let old = board;
                board.make_move(moves[rng.below(moves.len())]);
                let mut next = Accumulator::default();
                net.update(&acc, &old, &board, &mut next, &mut cache);
                acc = next;
                assert_eq!(acc, net.refresh(&board));
            }
        }
    }
}

#[cfg(test)]
mod speed {
    use super::*;

    /// NOVA=path cargo test --release nova_speed -- --ignored --nocapture (any network file)
    #[test]
    #[ignore]
    fn nova_speed() {
        let path = std::env::var("NOVA").expect("NOVA=path to a Nova network");
        let net = Network::load(&path).unwrap();
        let board =
            Board::from_fen("r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P4/2PBPN2/PP1N1PPP/R2QK2R w KQ - 0 8")
                .unwrap();
        let acc = net.refresh(&board);
        let t = std::time::Instant::now();
        let mut s = 0i64;
        let iters: usize = std::env::var("ITERS").map(|v| v.parse().unwrap()).unwrap_or(1_000_000);
        for _ in 0..iters {
            s += net.evaluate(std::hint::black_box(&acc), &board).score as i64;
        }
        println!("{:.1} ns per evaluation ({s})", t.elapsed().as_nanos() as f64 / iters as f64);
    }
}
