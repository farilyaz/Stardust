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
//! Doubletake networks (`SDNNUE07`, DOUBLETAKE.md) are such a network, the
//! glance, followed by a second look that search asks for only when the
//! glance's own error could change its decision.
//!
//! File layout (little endian): magic, u32 hidden size, u8 king bucket for each
//! of the 32 king squares (rank by rank, files a to d, from that side's view),
//! i16 feature weights [768 K][H], i16 feature biases [H], i16 output weights
//! [8][2][2H], i32 output biases [8][2]. Older files without the king buckets
//! load as one bucket.
use crate::attacks;
use crate::board::Board;
use crate::eval::{Eval, MAX_EVAL};
use crate::types::*;

pub const MAGIC: &[u8; 8] = b"SDNNUE03";
/// Files from before king buckets: the same, without the bucket table.
const MAGIC_V2: &[u8; 8] = b"SDNNUE02";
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
pub const DOUBLETAKE_MAGIC: &[u8; 8] = b"SDNNUE07";
/// Relations, as one side sees them: an attacker (own or enemy, 6 kinds) times
/// the piece it attacks or defends (own or enemy, 6 kinds) times its square.
pub const RELATIONS: usize = 12 * 12 * 64;
/// Largest first layer (per side) a Doubletake network may have.
const SECOND_MAX: usize = 1024;
/// Neurons per side fed by the relations.
pub const RELATION_WIDTH: usize = 128;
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

#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(align(64))]
struct Line([i16; 32]);

/// Numbers that start on a cache line, so that no vector register is ever loaded from
/// two lines. A whole number of lines is kept; the length counts what was asked for.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Aligned(Vec<Line>, usize);

impl Aligned {
    pub fn zeros(n: usize) -> Self {
        let lines = n.div_ceil(32);
        let mut v = crate::tt::roomy(lines);
        v.resize(lines, Line([0; 32]));
        Aligned(v, n)
    }
}

impl From<Vec<i16>> for Aligned {
    fn from(v: Vec<i16>) -> Self {
        let mut a = Aligned::zeros(v.len());
        a.copy_from_slice(&v);
        a
    }
}

impl std::ops::Deref for Aligned {
    type Target = [i16];
    #[inline]
    fn deref(&self) -> &[i16] {
        // SAFETY: the lines are 32 numbers each, one after another, and hold at least the length.
        unsafe { std::slice::from_raw_parts(self.0.as_ptr().cast(), self.1) }
    }
}

impl std::ops::DerefMut for Aligned {
    #[inline]
    fn deref_mut(&mut self) -> &mut [i16] {
        // SAFETY: as above, and borrowed for writing.
        unsafe { std::slice::from_raw_parts_mut(self.0.as_mut_ptr().cast(), self.1) }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Network {
    pub hidden: usize,
    /// King bucket for each king square, as in `king_slot`.
    pub kings: [u8; 32],
    pub feature_weights: Aligned,
    pub feature_biases: Vec<i16>,
    pub output_weights: Aligned,
    /// The same as bytes (all are within 127) for `bytes::sums`; empty without it.
    pub output_bytes: Vec<i8>,
    pub output_biases: Vec<i32>,
    /// Nova's deep head; `None` for the single output layer.
    pub head: Option<Box<Head>>,
    /// Doubletake's second look; `None` for every other network.
    pub second: Option<Box<Second>>,
}

/// The second look: which piece attacks or defends which, and a deep head over
/// that and the first layer. Its outputs are added to the glance's.
#[derive(Clone, Debug, PartialEq)]
pub struct Second {
    /// [relation][RELATION_WIDTH], scale QA.
    pub weights: Vec<i8>,
    pub biases: Vec<i16>,
    pub head: Head,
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
pub struct Accumulator(pub Aligned);

/// Saved accumulators, one for each side, half of the board and king bucket,
/// with the pieces each was computed for. When a king move changes bucket, the
/// saved one is brought up to date by the few pieces that differ, instead of
/// adding up every piece again. One per search thread.
#[derive(Clone, Default)]
pub struct RefreshCache {
    /// The network the entries belong to.
    owner: usize,
    entries: Vec<(Aligned, [[u64; 6]; 2])>,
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
            for part in [&self.feature_weights[..], &self.feature_biases] {
                out.extend(part.iter().flat_map(|w| w.to_le_bytes()));
            }
            out.extend(head.w2.iter().map(|&w| w as u8));
            for part in [&head.b2, &head.w3, &head.b3, &head.w4, &head.b4] {
                out.extend(part.iter().flat_map(|w| w.to_le_bytes()));
            }
            return out;
        }
        let magic = if self.second.is_some() { DOUBLETAKE_MAGIC } else { MAGIC };
        let mut out = magic.to_vec();
        out.extend((self.hidden as u32).to_le_bytes());
        out.extend(self.kings);
        for part in [&self.feature_weights[..], &self.feature_biases, &self.output_weights] {
            out.extend(part.iter().flat_map(|w| w.to_le_bytes()));
        }
        out.extend(self.output_biases.iter().flat_map(|b| b.to_le_bytes()));
        if let Some(s) = &self.second {
            out.extend(s.weights.iter().map(|&w| w as u8));
            out.extend(s.biases.iter().flat_map(|w| w.to_le_bytes()));
            out.extend(s.head.w2.iter().map(|&w| w as u8));
            for part in [&s.head.b2, &s.head.w3, &s.head.b3, &s.head.w4, &s.head.b4] {
                out.extend(part.iter().flat_map(|w| w.to_le_bytes()));
            }
        }
        out
    }

    /// This network with a second look that changes nothing yet: its last layer
    /// is zero and the layers before it random, ready to be trained.
    pub fn with_blank_second_look(mut self, seed: u64) -> Result<Self, String> {
        if self.head.is_some() || !self.hidden.is_multiple_of(16) || self.hidden > SECOND_MAX {
            return Err("only a plain network can be given a second look".into());
        }
        let mut rng = Rng(seed | 1);
        let mut unit = |n: usize| -> Vec<f32> {
            (0..n).map(|_| rng.below(20_001) as f32 / 10_000.0 - 1.0).collect()
        };
        let (nb, inputs) = (BUCKETS, 2 * self.hidden + RELATION_WIDTH);
        let small = |v: Vec<f32>, by: f32| v.into_iter().map(|x| x * by).collect::<Vec<f32>>();
        let whole = |v: Vec<f32>, by: f32| v.into_iter().map(|x| (x * by) as i8).collect();
        let head = Head::new(
            whole(unit(nb * inputs * L2), 6.0),
            vec![0.25; nb * L2],
            small(unit(nb * L3 * 2 * L2), 0.25),
            vec![0.0; nb * L3],
            vec![0.0; nb * 2 * (L3 + 2 * L2)],
            vec![0.0; nb * 2],
        );
        let weights = whole(unit(RELATIONS * RELATION_WIDTH), 25.0);
        let second = Second { weights, biases: vec![64; RELATION_WIDTH], head };
        self.second = Some(Box::new(second));
        Ok(self)
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        if data.len() >= 8 && &data[..8] == NOVA_MAGIC {
            return Self::from_nova_bytes(data);
        }
        let double = data.len() >= 8 && &data[..8] == DOUBLETAKE_MAGIC;
        if data.len() < 12 || (&data[..8] != MAGIC && &data[..8] != MAGIC_V2 && !double) {
            return Err("not a Stardust network".into());
        }
        let hidden = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
        if hidden == 0 || hidden > MAX_HIDDEN {
            return Err("unsupported hidden size".into());
        }
        let (kings, start) = match double || &data[..8] == MAGIC {
            true if data.len() >= 44 => (data[12..44].try_into().unwrap(), 44),
            true => return Err("network file has the wrong length".into()),
            false => (FLAT, 12),
        };
        if king_buckets(&kings) > 32 {
            return Err("too many king buckets".into());
        }
        let rows = FEATURES * king_buckets(&kings);
        let shorts = rows * hidden + hidden + BUCKETS * 4 * hidden;
        let glance = start + shorts * 2 + BUCKETS * 8;
        if data.len() != glance + if double { Second::bytes(hidden) } else { 0 } {
            return Err("network file has the wrong length".into());
        }
        if double && (!hidden.is_multiple_of(16) || hidden > SECOND_MAX) {
            return Err("unsupported hidden size".into());
        }
        let second = double.then(|| Box::new(Second::from_bytes(&data[glance..], hidden)));
        let data = &data[start..glance];
        let mut w =
            data[..shorts * 2].as_chunks::<2>().0.iter().map(|b| i16::from_le_bytes([b[0], b[1]]));
        let mut take = |n: usize| {
            let mut v = crate::tt::roomy::<i16>(n);
            v.extend(w.by_ref().take(n));
            v
        };
        let feature_weights = take(rows * hidden);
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
            feature_weights: feature_weights.into(),
            feature_biases,
            output_bytes: as_bytes(&output_weights),
            output_weights: output_weights.into(),
            output_biases,
            head: None,
            second,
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
            feature_weights: feature_weights.into(),
            feature_biases,
            output_weights: Aligned::default(),
            output_bytes: Vec::new(),
            output_biases: Vec::new(),
            head: Some(Box::new(Head::new(w2, b2, w3, b3, w4, b4))),
            second: None,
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

    fn refresh_view(&self, board: &Board, view: Color, acc: &mut [i16]) {
        acc.copy_from_slice(&self.feature_biases);
        let (mirror, base) = (mirrored(board, view), self.base(board, view));
        for sq in Squares(board.occ()) {
            if let Some((c, k)) = board.piece_at(sq) {
                let row = self.row(base + feature(view, mirror, c, k, sq));
                acc.iter_mut().zip(row).for_each(|(a, w)| *a = a.wrapping_add(*w));
            }
        }
    }

    /// Adds the first `A` rows and subtracts the first `S` in one pass; returns both counts.
    fn apply<const A: usize, const S: usize>(
        &self,
        acc: &mut [i16],
        adds: &[usize],
        subs: &[usize],
    ) -> (usize, usize) {
        let h = self.hidden;
        let acc = &mut acc[..h];
        let a: [&[i16]; A] = std::array::from_fn(|i| &self.row(adds[i])[..h]);
        let s: [&[i16]; S] = std::array::from_fn(|i| &self.row(subs[i])[..h]);
        for i in 0..h {
            let mut x = acc[i];
            for r in &a {
                x = x.wrapping_add(r[i]);
            }
            for r in &s {
                x = x.wrapping_sub(r[i]);
            }
            acc[i] = x;
        }
        (A, S)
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
            let empty = (self.feature_biases.clone().into(), [[0; 6]; 2]);
            *cache = RefreshCache { owner, entries: vec![empty; slots] };
        }
        let mirror = mirrored(board, view);
        let base = self.base(board, view);
        let slot = (base / FEATURES * 2 + mirror as usize) * 2 + view.idx();
        let (saved, pieces) = &mut cache.entries[slot];
        // At most 32 pieces can appear and 32 disappear.
        let (mut adds, mut subs) = ([0usize; 32], [0usize; 32]);
        let (mut n_add, mut n_sub) = (0, 0);
        for c in Color::ALL {
            for k in Kind::ALL {
                let now = board.bb(c, k);
                let was = &mut pieces[c.idx()][k.idx()];
                for sq in Squares(now & !*was) {
                    adds[n_add] = base + feature(view, mirror, c, k, sq);
                    n_add += 1;
                }
                for sq in Squares(*was & !now) {
                    subs[n_sub] = base + feature(view, mirror, c, k, sq);
                    n_sub += 1;
                }
                *was = now;
            }
        }
        // Several rows a pass: the saved values are then loaded and stored once for all of them.
        let (mut adds, mut subs) = (&adds[..n_add], &subs[..n_sub]);
        while !adds.is_empty() || !subs.is_empty() {
            let (a, s) = match (adds.len(), subs.len()) {
                (3.., 3..) => self.apply::<3, 3>(saved, adds, subs),
                (2.., 2..) => self.apply::<2, 2>(saved, adds, subs),
                (1.., 1..) => self.apply::<1, 1>(saved, adds, subs),
                (4.., _) => self.apply::<4, 0>(saved, adds, subs),
                (2.., _) => self.apply::<2, 0>(saved, adds, subs),
                (1.., _) => self.apply::<1, 0>(saved, adds, subs),
                (_, 4..) => self.apply::<0, 4>(saved, adds, subs),
                (_, 2..) => self.apply::<0, 2>(saved, adds, subs),
                _ => self.apply::<0, 1>(saved, adds, subs),
            };
            (adds, subs) = (&adds[a..], &subs[s..]);
        }
        acc.copy_from_slice(saved);
    }

    pub fn refresh(&self, board: &Board) -> Accumulator {
        let mut acc = Aligned::zeros(2 * self.hidden);
        for (view, half) in Color::ALL.into_iter().zip(acc.chunks_exact_mut(self.hidden)) {
            self.refresh_view(board, view, half);
        }
        Accumulator(acc)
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
        if next.0.len() != 2 * h {
            next.0 = Aligned::zeros(2 * h);
        }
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
        #[cfg(target_arch = "aarch64")]
        if self.output_bytes.len() == self.output_weights.len() {
            for (i, view) in [board.stm, !board.stm].into_iter().enumerate() {
                let values = &acc.0[view.idx() * h..][..h];
                sum += bytes::sums(values, [self.output_row(b * 2, i)])[0];
            }
            return self.output(sum, b * 2).clamp(-MAX_EVAL, MAX_EVAL);
        }
        for (i, view) in [board.stm, !board.stm].into_iter().enumerate() {
            let values = &acc.0[view.idx() * h..][..h];
            let weights = &self.output_weights[((b * 2) * 2 + i) * h..][..h];
            let ((vs, v_rest), (ws, w_rest)) = (values.as_chunks::<RUN>(), weights.as_chunks());
            for (v, w) in vs.iter().zip(ws) {
                sum += run_sums::<RUN, 1>(v, [w])[0] as i64;
            }
            for (v, w) in v_rest.iter().zip(w_rest) {
                sum += run_sums(&[*v], [&[*w]])[0] as i64;
            }
        }
        self.output(sum, b * 2).clamp(-MAX_EVAL, MAX_EVAL)
    }

    /// An output in centipawns, from its weighted sum.
    fn output(&self, sum: i64, o: usize) -> i32 {
        let x = sum / QA as i64 + self.output_biases[o] as i64;
        (x * SCALE as i64 / (QA * QB) as i64) as i32
    }

    /// Output `o`'s weights for the side to move's values (0) or the other's (1).
    #[cfg(target_arch = "aarch64")]
    fn output_row(&self, o: usize, side: usize) -> &[i8] {
        &self.output_bytes[(o * 2 + side) * self.hidden..][..self.hidden]
    }

    fn output_sums(&self, acc: &Accumulator, board: &Board) -> [i64; 2] {
        let (h, b) = (self.hidden, bucket(board));
        let mut sums = [0i64; 2];
        #[cfg(target_arch = "aarch64")]
        if self.output_bytes.len() == self.output_weights.len() {
            for (i, view) in [board.stm, !board.stm].into_iter().enumerate() {
                let values = &acc.0[view.idx() * h..][..h];
                let rows = [self.output_row(b * 2, i), self.output_row(b * 2 + 1, i)];
                let s = bytes::sums(values, rows);
                sums = [sums[0] + s[0], sums[1] + s[1]];
            }
            return sums;
        }
        for (i, view) in [board.stm, !board.stm].into_iter().enumerate() {
            let values = &acc.0[view.idx() * h..][..h];
            let w0 = &self.output_weights[((b * 2) * 2 + i) * h..][..h];
            let w1 = &self.output_weights[((b * 2 + 1) * 2 + i) * h..][..h];
            let (vs, v_rest) = values.as_chunks::<RUN>();
            let ((xs, x_rest), (ys, y_rest)) = (w0.as_chunks(), w1.as_chunks());
            for ((v, x), y) in vs.iter().zip(xs).zip(ys) {
                let [s0, s1] = run_sums::<RUN, 2>(v, [x, y]);
                sums[0] += s0 as i64;
                sums[1] += s1 as i64;
            }
            for ((v, x), y) in v_rest.iter().zip(x_rest).zip(y_rest) {
                let [s0, s1] = run_sums(&[*v], [&[*x], &[*y]]);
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
        let [score, uncertainty] = head.run(b, &prods[..h]);
        Eval { score: score.clamp(-MAX_EVAL, MAX_EVAL), uncertainty: uncertainty.clamp(0, 400) }
    }

    /// Doubletake's second look: the glance corrected by the deep head. Costs
    /// several times the glance, so search asks only where it could matter.
    pub fn look_again(&self, acc: &Accumulator, board: &Board, glance: Eval) -> Eval {
        let Some(second) = &self.second else { return glance };
        let (h, half) = (self.hidden, RELATION_WIDTH / 2);
        let mut prods = [0u8; 2 * SECOND_MAX + RELATION_WIDTH];
        let mut related = [[0i16; RELATION_WIDTH]; 2];
        second.relate(board, &mut related);
        for (i, view) in [board.stm, !board.stm].into_iter().enumerate() {
            // The first layer was trained on squares, so the head reads squares too.
            let values = &acc.0[view.idx() * h..][..h];
            pair_products(values, values, &mut prods[i * h..][..h]);
            let (lo, hi) = related[view.idx()].split_at(half);
            pair_products(lo, hi, &mut prods[2 * h + i * half..][..half]);
        }
        let inputs = 2 * h + RELATION_WIDTH;
        let [score, uncertainty] = second.head.run(bucket(board), &prods[..inputs]);
        Eval {
            score: (glance.score + score).clamp(-MAX_EVAL, MAX_EVAL),
            uncertainty: (glance.uncertainty + uncertainty).clamp(0, 400),
        }
    }
}

/// Every attacked or defended piece on the board, as (attacker, victim, square)
/// with pieces numbered 0 to 11, White's first.
pub fn relations(board: &Board, mut each: impl FnMut(usize, usize, usize)) {
    let occ = board.occ();
    let number = |c: Color, k: Kind| c.idx() * 6 + k.idx();
    for sq in Squares(occ) {
        let Some((c, k)) = board.piece_at(sq) else { continue };
        let reach = if k == Kind::Pawn { attacks::pawn(c, sq) } else { attacks::piece(k, sq, occ) };
        for to in Squares(reach & occ) {
            if let Some((vc, vk)) = board.piece_at(to) {
                each(number(c, k), number(vc, vk), to.idx());
            }
        }
    }
}

/// A relation's row as `view` sees it: own pieces first, from its side of the
/// board, mirrored like the first layer.
pub fn relation_row(view: Color, mirror: bool, by: usize, to: usize, sq: usize) -> usize {
    let own = |p: usize| if view == Color::White { p } else { (p + 6) % 12 };
    let flip = if view == Color::White { 0 } else { 56 } ^ if mirror { 7 } else { 0 };
    (own(by) * 12 + own(to)) * 64 + (sq ^ flip)
}

impl Second {
    fn bytes(hidden: usize) -> usize {
        let floats = L2 + L3 * 2 * L2 + L3 + 2 * (L3 + 2 * L2) + 2;
        RELATIONS * RELATION_WIDTH
            + RELATION_WIDTH * 2
            + BUCKETS * ((2 * hidden + RELATION_WIDTH) * L2 + floats * 4)
    }

    /// `data` has exactly `bytes(hidden)` bytes.
    fn from_bytes(data: &[u8], hidden: usize) -> Self {
        let mut at = 0;
        let mut take = |n: usize| {
            at += n;
            &data[at - n..at]
        };
        let i8s = |d: &[u8]| d.iter().map(|&b| b as i8).collect::<Vec<i8>>();
        let weights = i8s(take(RELATIONS * RELATION_WIDTH));
        let biases = take(RELATION_WIDTH * 2)
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| i16::from_le_bytes(*b))
            .collect();
        let w2 = i8s(take(BUCKETS * (2 * hidden + RELATION_WIDTH) * L2));
        let mut f32s = |n: usize| -> Vec<f32> {
            take(BUCKETS * n * 4)
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect()
        };
        let (b2, w3, b3) = (f32s(L2), f32s(L3 * 2 * L2), f32s(L3));
        let (w4, b4) = (f32s(2 * (L3 + 2 * L2)), f32s(2));
        Second { weights, biases, head: Head::new(w2, b2, w3, b3, w4, b4) }
    }

    /// Adds up the rows of every relation on the board, for White and Black.
    fn relate(&self, board: &Board, out: &mut [[i16; RELATION_WIDTH]; 2]) {
        /// Neurons summed at a time: few enough to stay in registers.
        const TILE: usize = 64;
        /// More than any legal position has: 32 pieces reach at most 8 others each.
        const MOST: usize = 256;
        let mirrors = Color::ALL.map(|v| mirrored(board, v));
        let mut rows = [[0u32; MOST]; 2];
        let mut n = 0;
        relations(board, |by, to, sq| {
            for (view, rows) in Color::ALL.into_iter().zip(rows.iter_mut()) {
                let row = relation_row(view, mirrors[view.idx()], by, to, sq);
                rows[n] = (row * RELATION_WIDTH) as u32;
            }
            n += 1;
        });
        for (rows, half) in rows.iter().zip(out.iter_mut()) {
            for (t, sums) in half.as_chunks_mut::<TILE>().0.iter_mut().enumerate() {
                let mut x: [i16; TILE] = self.biases[t * TILE..][..TILE].try_into().unwrap();
                for &at in &rows[..n] {
                    let row: &[i8; TILE] =
                        self.weights[at as usize + t * TILE..][..TILE].try_into().unwrap();
                    for (x, &w) in x.iter_mut().zip(row) {
                        *x = x.wrapping_add(w as i16);
                    }
                }
                *sums = x;
            }
        }
    }
}

impl Head {
    /// The two outputs of bucket `b` for these products, in centipawns.
    fn run(&self, b: usize, prods: &[u8]) -> [i32; 2] {
        let (head, h) = (self, prods.len());
        // L2 as integers, visiting only non-zero products; blocks of 8 zeros are skipped at once.
        let w2 = &head.w2[b * h * L2..][..h * L2];
        // First the indices of the non-zero products, without branching on each byte.
        // Products are at most 127, so adding 0x7F to a byte sets its top bit exactly when it is
        // not zero, with no carry into the next byte. Blocks of eight zeros cost one test.
        let y = sparse_l2(prods, w2);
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
        [out(0), out(1)]
    }
}

/// Values summed in 32 bits at a time. The largest possible sum still fits:
/// 256 * 255 * 255 * 127 < 2^31. A fixed length spares the loop its length checks.
const RUN: usize = 256;

/// Sums of clamped value squared times weight over one run, for K rows of weights at once.
#[inline]
fn run_sums<const N: usize, const K: usize>(v: &[i16; N], w: [&[i16; N]; K]) -> [i32; K] {
    #[cfg(target_arch = "x86_64")]
    if N.is_multiple_of(x86::LANES) {
        return x86::run_sums(v, w);
    }
    let mut s = [0i32; K];
    for i in 0..N {
        let x = v[i].clamp(0, QA as i16);
        for k in 0..K {
            s[k] += x.wrapping_mul(w[k][i]) as i32 * x as i32;
        }
    }
    s
}

/// The output weights as bytes if this processor can use them so, else nothing.
pub fn as_bytes(weights: &[i16]) -> Vec<i8> {
    #[cfg(target_arch = "aarch64")]
    let usable = std::arch::is_aarch64_feature_detected!("i8mm");
    #[cfg(not(target_arch = "aarch64"))]
    let usable = false;
    if !usable || weights.iter().any(|w| w.abs() > 127) {
        return Vec::new();
    }
    weights.iter().map(|&w| w as i8).collect()
}

/// `run_sums` over whole rows with ARM's sums of byte products, sixteen values at a time
/// (Apple M2 and later). A squared value has two bytes: the high and the low ones are
/// summed apart and put together at the end, so the result is exact.
#[cfg(target_arch = "aarch64")]
mod bytes {
    use std::arch::aarch64::*;

    /// `sum + x[0..4] * w[0..4] + ...`, for unsigned x and signed w.
    #[inline(always)]
    unsafe fn dot(mut sum: int32x4_t, x: uint8x16_t, w: int8x16_t) -> int32x4_t {
        // SAFETY: only reached when `as_bytes` found the instruction, which touches only registers.
        unsafe {
            std::arch::asm!(".arch_extension i8mm", "usdot {0:v}.4s, {1:v}.16b, {2:v}.16b",
                inout(vreg) sum, in(vreg) x, in(vreg) w, options(pure, nomem, nostack));
        }
        sum
    }

    #[inline]
    pub fn sums<const K: usize>(v: &[i16], w: [&[i8]; K]) -> [i64; K] {
        assert!(v.len() <= 4096 && w.iter().all(|w| w.len() == v.len()));
        let whole = v.len() / 32 * 32;
        // SAFETY: NEON is always present, and every load is of 16 values below `whole`.
        // A lane adds at most 4096 / 8 * 2 products of 255 * 127, far below 2^31.
        let mut out = unsafe {
            let zero = vdupq_n_s32(0);
            let mut sums = [[[zero; 2]; 2]; K];
            for i in (0..whole).step_by(32) {
                for part in 0..2 {
                    let at = i + 16 * part;
                    let (a, b) = (vld1q_s16(v.as_ptr().add(at)), vld1q_s16(v.as_ptr().add(at + 8)));
                    // Narrowing to unsigned bytes also clamps to 0..=255.
                    let x = vqmovun_high_s16(vqmovun_s16(a), b);
                    let low = vreinterpretq_u8_u16(vmull_u8(vget_low_u8(x), vget_low_u8(x)));
                    let high = vreinterpretq_u8_u16(vmull_high_u8(x, x));
                    let (low, high) = (vuzp1q_u8(low, high), vuzp2q_u8(low, high));
                    for (s, w) in sums.iter_mut().zip(w) {
                        let w = vld1q_s8(w.as_ptr().add(at));
                        s[part] = [dot(s[part][0], low, w), dot(s[part][1], high, w)];
                    }
                }
            }
            sums.map(|[a, b]| {
                let all = |k: usize| vaddvq_s32(a[k]) as i64 + vaddvq_s32(b[k]) as i64;
                all(0) + 256 * all(1)
            })
        };
        for i in whole..v.len() {
            let x = v[i].clamp(0, 255) as i64;
            out.iter_mut().zip(w).for_each(|(s, w)| *s += x * x * w[i] as i64);
        }
        out
    }
}

/// The same with x86's multiply-and-add-pairs instruction, which the compiler does not
/// find by itself: 2.5 times faster.
#[cfg(target_arch = "x86_64")]
mod x86 {
    #[cfg(not(target_feature = "avx2"))]
    use std::arch::x86_64::{
        __m128i as Lanes, _mm_add_epi32 as add, _mm_loadu_si128 as load, _mm_madd_epi16 as madd,
        _mm_max_epi16 as max, _mm_min_epi16 as min, _mm_mullo_epi16 as mullo,
        _mm_set1_epi16 as all, _mm_setzero_si128 as zero,
    };
    #[cfg(target_feature = "avx2")]
    use std::arch::x86_64::{
        __m256i as Lanes, _mm256_add_epi32 as add, _mm256_loadu_si256 as load,
        _mm256_madd_epi16 as madd, _mm256_max_epi16 as max, _mm256_min_epi16 as min,
        _mm256_mullo_epi16 as mullo, _mm256_set1_epi16 as all, _mm256_setzero_si256 as zero,
    };
    pub const LANES: usize = size_of::<Lanes>() / 2;

    #[inline]
    pub fn run_sums<const N: usize, const K: usize>(v: &[i16; N], w: [&[i16; N]; K]) -> [i32; K] {
        const { assert!(N.is_multiple_of(LANES) || N == 1) };
        // SAFETY: the instructions are ones this build may use, the loads stay inside the
        // arrays, and a register is as good as an array of numbers.
        unsafe {
            let mut sums = [zero(); K];
            for i in (0..N / LANES).map(|i| i * LANES) {
                let x = min(max(load(v.as_ptr().add(i).cast()), zero()), all(super::QA as i16));
                for (s, w) in sums.iter_mut().zip(w) {
                    *s = add(*s, madd(mullo(x, load(w.as_ptr().add(i).cast())), x));
                }
            }
            sums.map(|s| std::mem::transmute::<Lanes, [i32; LANES / 2]>(s).iter().sum())
        }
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
        let mut net = Network {
            hidden: 16,
            kings: KING_LAYOUT,
            feature_weights: v(FEATURES * king_buckets(&KING_LAYOUT) * 16, 40).into(),
            feature_biases: v(16, 40),
            output_weights: v(64 * BUCKETS, 60).into(),
            output_bytes: Vec::new(),
            output_biases: vec![100; 2 * BUCKETS],
            head: None,
            second: None,
        };
        net.output_bytes = as_bytes(&net.output_weights);
        net
    }

    #[test]
    fn output_bytes_change_nothing() {
        let data = include_bytes!("../nets/stardust.nnue");
        let net = Network::from_bytes(data).unwrap();
        let mut plain = net.clone();
        plain.output_bytes.clear();
        let mut rng = Rng(9);
        for round in 0..200 {
            let board = Board::startpos();
            // Far outside the usual range too: values are clamped to 0..=255.
            let spread = if round % 2 == 0 { 700 } else { 60_000 };
            let mut acc = net.refresh(&board);
            acc.0
                .iter_mut()
                .for_each(|v| *v = (rng.below(spread) as i32 - spread as i32 / 3) as i16);
            assert_eq!(net.output_sums(&acc, &board), plain.output_sums(&acc, &board));
            assert_eq!(net.score(&acc, &board), plain.score(&acc, &board));
        }
    }

    #[test]
    fn run_sums_match_the_formula() {
        let mut rng = Rng(5);
        for _ in 0..200 {
            let v: [i16; RUN] = std::array::from_fn(|_| rng.below(1200) as i16 - 400);
            let mut row = || std::array::from_fn::<i16, RUN, _>(|_| rng.below(255) as i16 - 127);
            let (a, b) = (row(), row());
            let sum = |w: &[i16; RUN]| {
                let term = |(&x, &w): (&i16, &i16)| (x as i32).clamp(0, 255).pow(2) * w as i32;
                v.iter().zip(w).map(term).sum::<i32>()
            };
            assert_eq!(run_sums(&v, [&a, &b]), [sum(&a), sum(&b)]);
        }
        assert_eq!(run_sums(&[999; RUN], [&[127; RUN]]), [256 * 255 * 255 * 127]);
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
        net.feature_weights = net.feature_weights[..FEATURES * 16].to_vec().into();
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
            feature_weights: fw.into(),
            feature_biases: fb,
            output_weights: Aligned::default(),
            output_bytes: Vec::new(),
            output_biases: Vec::new(),
            head: Some(Box::new(head)),
            second: None,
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
    fn a_blank_second_look_changes_nothing() {
        let plain = random_net();
        let net = plain.clone().with_blank_second_look(9).unwrap();
        let back = Network::from_bytes(&net.to_bytes()).unwrap();
        assert_eq!(net, back);
        assert!(Network::from_bytes(&net.to_bytes()[1..]).is_err());
        let mut rng = Rng(17);
        let mut board = Board::startpos();
        for _ in 0..80 {
            let acc = net.refresh(&board);
            let glance = net.evaluate(&acc, &board);
            assert_eq!(glance, plain.evaluate(&acc, &board));
            assert_eq!(back.look_again(&acc, &board, glance), glance);
            let moves = board.legal_moves();
            if moves.is_empty() {
                break;
            }
            board.make_move(moves[rng.below(moves.len())]);
        }
    }

    #[test]
    fn relations_are_the_same_for_both_colours() {
        // The same position with colours and ranks swapped: each side must see
        // exactly what the other saw.
        let rows = |fen: &str, view: Color| {
            let board = Board::from_fen(fen).unwrap();
            let mut v = Vec::new();
            relations(&board, |by, to, sq| {
                v.push(relation_row(view, mirrored(&board, view), by, to, sq));
            });
            v.sort();
            v
        };
        let a = "r1bqk2r/ppp2ppp/2n2n2/3pp3/1b2P3/2NP1N2/PPP1BPPP/R1BQ1RK1 w - - 0 1";
        let b = "r1bq1rk1/ppp1bppp/2np1n2/1B2p3/3PP3/2N2N2/PPP2PPP/R1BQK2R b - - 0 1";
        assert!(rows(a, Color::White).len() > 20);
        assert_eq!(rows(a, Color::White), rows(b, Color::Black));
        assert_eq!(rows(a, Color::Black), rows(b, Color::White));
        assert!(rows(a, Color::White).iter().all(|&r| r < RELATIONS));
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

    /// cargo test --release second_look_speed -- --ignored --nocapture
    /// DOUBLETAKE=path uses a trained network instead of a blank one.
    #[test]
    #[ignore]
    fn second_look_speed() {
        let net = match std::env::var("DOUBLETAKE") {
            Ok(path) => Network::load(&path).unwrap(),
            Err(_) => Network::from_bytes(include_bytes!("../nets/stardust.nnue"))
                .and_then(|n| n.with_blank_second_look(1))
                .unwrap(),
        };
        let second = net.second.as_ref().unwrap();
        let (h, half) = (net.hidden, RELATION_WIDTH / 2);
        for fen in [
            "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P4/2PBPN2/PP1N1PPP/R2QK2R w KQ - 0 8",
            "5r2/6k1/4ppp1/pbq5/4P1NP/1P4P1/PQ6/3R2K1 w - - 1 29",
        ] {
            let board = Board::from_fen(fen).unwrap();
            let acc = net.refresh(&board);
            let glance = net.evaluate(&acc, &board);
            let mut prods = vec![0u8; 2 * h + RELATION_WIDTH];
            let mut related = [[0i16; RELATION_WIDTH]; 2];
            second.relate(&board, &mut related);
            for i in 0..2 {
                let v = &acc.0[i * h..][..h];
                pair_products(v, v, &mut prods[i * h..][..h]);
                let (lo, hi) = related[i].split_at(half);
                pair_products(lo, hi, &mut prods[2 * h + i * half..][..half]);
            }
            let on = |p: &[u8]| p.iter().filter(|&&x| x != 0).count();
            let mut n = 0;
            relations(&board, |_, _, _| n += 1);
            println!(
                "{n} relations; inputs on: first layer {} of {}, relations {} of {RELATION_WIDTH}",
                on(&prods[..2 * h]),
                2 * h,
                on(&prods[2 * h..])
            );
            let b = std::hint::black_box(&board);
            let mut out = [[0i16; RELATION_WIDTH]; 2];
            type Part<'a> = (&'a str, Box<dyn FnMut() -> i64 + 'a>);
            let mut parts: [Part; 5] = [
                ("glance", Box::new(|| net.evaluate(&acc, b).score as i64)),
                ("second look", Box::new(|| net.look_again(&acc, b, glance).score as i64)),
                (
                    "  finding relations",
                    Box::new(|| {
                        let mut n = 0;
                        relations(b, |x, y, z| n += x * y + z);
                        n as i64
                    }),
                ),
                (
                    "  finding and adding them",
                    Box::new(|| {
                        second.relate(b, &mut out);
                        out[0][0] as i64
                    }),
                ),
                (
                    "  deep head",
                    Box::new(|| second.head.run(bucket(b), std::hint::black_box(&prods))[0] as i64),
                ),
            ];
            // Taken in turns, so a busy moment does not land on one part alone.
            let mut best = [f64::MAX; 5];
            for _ in 0..200 {
                for ((_, f), best) in parts.iter_mut().zip(&mut best) {
                    let t = std::time::Instant::now();
                    for _ in 0..1000 {
                        std::hint::black_box(f());
                    }
                    *best = best.min(t.elapsed().as_nanos() as f64 / 1000.0);
                }
            }
            for ((name, _), ns) in parts.iter().zip(best) {
                println!("{name}: {ns:.0} ns");
            }
        }
    }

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
