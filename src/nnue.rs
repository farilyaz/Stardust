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
/// The third hidden layer's size, where a network has one (byte 47 of the file: 0 or this).
const L4: usize = 32;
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
    /// The slow network, in two-clock networks.
    pub tide: Option<Box<Tide>>,
}

/// The slow network of a two-clock network (`SDNNUE08`, RESEARCH-V4.md). It reads only the pawns
/// and writes settings for the fast one. Its answers are kept in a `TideCache`.
#[derive(Clone, Debug, PartialEq)]
pub struct Tide {
    slow: usize,
    /// How wide its answer for one side's view is.
    neck: usize,
    /// [own or other pawn][square][slow]
    rows: Vec<f32>,
    bias: Vec<f32>,
    /// [slow][neck], one row an input
    s2: Vec<f32>,
    b2: Vec<f32>,
    /// [neck][hidden / 2]: a factor for every product of one side's view; empty without them.
    gate: Vec<f32>,
    gate_bias: Vec<f32>,
    /// [2 neck][SCALES], the side to move's answer first: factors for L2's outputs and L3's
    /// sums, then shifts of L3's sums; empty without them.
    scale: Vec<f32>,
    scale_bias: Vec<f32>,
}

/// The slow network's answers, by pawns. One per search thread.
#[derive(Clone, Default)]
pub struct TideCache {
    owner: usize,
    /// White's and Black's pawns, and in their never used first two bits who sees the board mirrored.
    keys: Vec<[u64; 2]>,
    /// [entry][colour][hidden / 2]: the factor times 64.
    gates: Vec<u8>,
    /// [entry][side to move]
    scales: Vec<[f32; SCALES]>,
}

const TIDE_MAGIC: &[u8; 8] = b"SDNNUE08";
const TIDE_ENTRIES: usize = 1 << 12;
/// Numbers the slow network writes for the head.
const SCALES: usize = 2 * L2 + 2 * L3;
/// One, as a factor for a product.
const GATE_ONE: f32 = 64.0;

/// What the slow network says of one position.
struct Settings<'a> {
    /// White's and Black's factors, one after the other; empty without them.
    gates: &'a [u8],
    scales: Option<&'a [f32; SCALES]>,
}

/// `out += w^T x` for rows `w[i]` of `out`'s length, four rows a pass.
fn add_rows(out: &mut [f32], w: &[f32], x: &[f32]) {
    let n = out.len();
    let mut pairs = x.chunks_exact(4).zip(w.chunks_exact(4 * n));
    for (x, w) in &mut pairs {
        let ((a, b), (c, d)) = (w[..2 * n].split_at(n), w[2 * n..].split_at(n));
        for i in 0..n {
            let two = fused(fused(out[i], a[i], x[0]), b[i], x[1]);
            out[i] = fused(fused(two, c[i], x[2]), d[i], x[3]);
        }
    }
    let done = x.len() / 4 * 4;
    for (x, w) in x[done..].iter().zip(w[done * n..].chunks_exact(n)) {
        out.iter_mut().zip(w).for_each(|(o, w)| *o = fused(*o, *w, *x));
    }
}

impl Tide {
    /// The slow network's view of the board for one side.
    fn think(&self, board: &Board, view: Color) -> Vec<f32> {
        let mut x = self.bias.clone();
        let mirror = mirrored(board, view);
        for (which, c) in [view, !view].into_iter().enumerate() {
            for sq in Squares(board.bb(c, Kind::Pawn)) {
                let at = which * 64 + feature(view, mirror, c, Kind::Pawn, sq) % 64;
                let row = &self.rows[at * self.slow..][..self.slow];
                x.iter_mut().zip(row).for_each(|(x, w)| *x += w);
            }
        }
        x.iter_mut().for_each(|x| *x = x.clamp(0.0, 1.0));
        let mut y = self.b2.clone();
        add_rows(&mut y, &self.s2, &x);
        y.iter_mut().for_each(|y| *y = if *y < 0.0 { *y * 0.05 } else { *y });
        y
    }

    /// The settings for this position, from the table if they are there.
    fn settings<'a>(&self, board: &Board, cache: &'a mut TideCache) -> Settings<'a> {
        let (owner, half) = (self.rows.as_ptr() as usize, self.gate_bias.len());
        if cache.owner != owner || cache.gates.len() != TIDE_ENTRIES * 2 * half {
            *cache = TideCache {
                owner,
                keys: vec![[u64::MAX; 2]; TIDE_ENTRIES],
                gates: vec![0; TIDE_ENTRIES * 2 * half],
                scales: vec![[0.0; SCALES]; 2 * TIDE_ENTRIES],
            };
        }
        let key = [Color::White, Color::Black]
            .map(|c| board.bb(c, Kind::Pawn) | mirrored(board, c) as u64);
        let hash = (key[0].wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(32) ^ key[1])
            .wrapping_mul(0xD6E8_FEB8_6659_FD93);
        let at = (hash >> (64 - TIDE_ENTRIES.ilog2())) as usize;
        let gates = &mut cache.gates[at * 2 * half..][..2 * half];
        let scales = &mut cache.scales[2 * at..][..2];
        if cache.keys[at] != key {
            cache.keys[at] = key;
            let necks = Color::ALL.map(|view| self.think(board, view));
            if half > 0 {
                for (gate, neck) in gates.chunks_exact_mut(half).zip(&necks) {
                    let mut g = self.gate_bias.clone();
                    add_rows(&mut g, &self.gate, neck);
                    for (gate, g) in gate.iter_mut().zip(g) {
                        *gate = ((1.0 + g) * GATE_ONE + 0.5) as u8; // stops at 0 and 255
                    }
                }
            }
            if !self.scale.is_empty() {
                let (mine, theirs) = self.scale.split_at(self.neck * SCALES);
                for (stm, out) in scales.iter_mut().enumerate() {
                    out.copy_from_slice(&self.scale_bias);
                    add_rows(out, mine, &necks[stm]);
                    add_rows(out, theirs, &necks[1 - stm]);
                    out[..2 * L2 + L3].iter_mut().for_each(|s| *s = (1.0 + *s).clamp(0.0, 4.0));
                }
            }
        }
        Settings { gates, scales: (!self.scale.is_empty()).then(|| &scales[board.stm.idx()]) }
    }
}

/// Pairwise products times a factor (`GATE_ONE` is one), at most 127.
#[inline]
fn gated_products(lo: &[i16], hi: &[i16], gate: &[u8], out: &mut [u8]) {
    let n = out.len();
    let (lo, hi, gate) = (&lo[..n], &hi[..n], &gate[..n]);
    for i in 0..n {
        let (a, c) = (lo[i].clamp(0, QA as i16) as u16, hi[i].clamp(0, QA as i16) as u16);
        let g = 2 * gate[i] as u16;
        out[i] = ((a.wrapping_mul(c) as u32 * g as u32) >> 16).min(127) as u8;
    }
}

/// Nova's layers after the first, for each of the 16 output buckets.
#[derive(Clone, Debug, PartialEq)]
pub struct Head {
    /// [bucket][input][L2], int8 at scale QB: one row of L2 weights per input,
    /// so only the inputs that are not zero are visited.
    pub w2: Vec<i8>,
    /// `w2` as [bucket][input / 4][L2][input % 4] for `quads`; empty where the processor
    /// lacks the instructions. Built on loading.
    pub w2q: Vec<i8>,
    pub b2: Vec<f32>,
    /// [bucket][L3][2 L2]
    pub w3: Vec<f32>,
    pub b3: Vec<f32>,
    /// `w3` transposed, [bucket][2 L2][L3], built on loading (not in the file).
    pub w3t: Vec<f32>,
    /// The third hidden layer, transposed: [bucket][L3][L4]. Empty in networks without one.
    pub w5t: Vec<f32>,
    pub b5: Vec<f32>,
    /// [bucket][2][L3 + 2 L2]: from the last hidden layer (L4 is as wide as L3) and,
    /// skipping it, from L2's activations.
    pub w4: Vec<f32>,
    pub b4: Vec<f32>,
}

/// Turns [bucket][rows][cols] into [bucket][cols][rows], or back.
fn transposed(w: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut t = vec![0.0; w.len()];
    for (from, to) in w.chunks_exact(rows * cols).zip(t.chunks_exact_mut(rows * cols)) {
        for (i, v) in from.iter().enumerate() {
            to[i % cols * rows + i / cols] = *v;
        }
    }
    t
}

impl Head {
    /// `third` is the third hidden layer's weights [bucket][L4][L3] and biases, or empty.
    pub fn new(
        w2: Vec<i8>,
        [b2, w3, b3]: [Vec<f32>; 3],
        third: [Vec<f32>; 2],
        [w4, b4]: [Vec<f32>; 2],
    ) -> Self {
        let w3t = transposed(&w3, L3, 2 * L2);
        let [w5, b5] = third;
        Head {
            w2q: quads::arrange(&w2),
            w2,
            b2,
            w3,
            b3,
            w3t,
            w5t: transposed(&w5, L4, L3),
            b5,
            w4,
            b4,
        }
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
            let l4 = if head.b5.is_empty() { 0 } else { L4 as u8 };
            out.extend([NOVA_BUCKETS as u8, L2 as u8, L3 as u8, l4]);
            for part in [&self.feature_weights[..], &self.feature_biases] {
                out.extend(part.iter().flat_map(|w| w.to_le_bytes()));
            }
            out.extend(head.w2.iter().map(|&w| w as u8));
            let w5 = transposed(&head.w5t, L3, L4);
            for part in [&head.b2, &head.w3, &head.b3, &w5, &head.b5, &head.w4, &head.b4] {
                out.extend(part.iter().flat_map(|w| w.to_le_bytes()));
            }
            return out;
        }
        let mut out = MAGIC.to_vec();
        out.extend((self.hidden as u32).to_le_bytes());
        out.extend(self.kings);
        for part in [&self.feature_weights[..], &self.feature_biases, &self.output_weights] {
            out.extend(part.iter().flat_map(|w| w.to_le_bytes()));
        }
        out.extend(self.output_biases.iter().flat_map(|b| b.to_le_bytes()));
        out
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        if data.len() >= 8 && &data[..8] == NOVA_MAGIC {
            return Self::from_nova_bytes(data);
        }
        if data.len() >= 8 && &data[..8] == TIDE_MAGIC {
            return Self::from_tide_bytes(data);
        }
        if data.len() < 12 || (&data[..8] != MAGIC && &data[..8] != MAGIC_V2) {
            return Err("not a Stardust network".into());
        }
        let hidden = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
        if hidden == 0 || hidden > MAX_HIDDEN {
            return Err("unsupported hidden size".into());
        }
        let (kings, start) = match &data[..8] == MAGIC {
            true if data.len() >= 44 => (data[12..44].try_into().unwrap(), 44),
            true => return Err("network file has the wrong length".into()),
            false => (FLAT, 12),
        };
        if king_buckets(&kings) > 32 {
            return Err("too many king buckets".into());
        }
        let rows = FEATURES * king_buckets(&kings);
        let shorts = rows * hidden + hidden + BUCKETS * 4 * hidden;
        if data.len() != start + shorts * 2 + BUCKETS * 8 {
            return Err("network file has the wrong length".into());
        }
        let data = &data[start..];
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
            tide: None,
        })
    }

    /// A Nova file with another magic, then the slow network: u32 slow, u32 neck, u32 gate (0 or
    /// 1), u32 scale (0 or 1), u32 length of the Nova part, and its numbers in `Tide`'s order.
    fn from_tide_bytes(data: &[u8]) -> Result<Self, String> {
        let wrong = || "network file has the wrong length".to_string();
        let u32s: Vec<usize> = data
            .get(8..28)
            .ok_or_else(wrong)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b) as usize)
            .collect();
        let [slow, neck, gate, scale, len] = u32s[..] else { return Err(wrong()) };
        if slow == 0 || slow > 1024 || neck == 0 || neck > 1024 || gate > 1 || scale > 1 {
            return Err("unsupported slow network".into());
        }
        let rest = data.get(28..).ok_or_else(wrong)?;
        let mut net = Self::from_nova_bytes(rest.get(..len).ok_or_else(wrong)?)?;
        let half = net.hidden / 2;
        let sizes = [
            2 * 64 * slow,
            slow,
            slow * neck,
            neck,
            gate * neck * half,
            gate * half,
            scale * 2 * neck * SCALES,
            scale * SCALES,
        ];
        let rest = &rest[len..];
        if rest.len() != 4 * sizes.iter().sum::<usize>() {
            return Err(wrong());
        }
        let mut numbers = rest.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b));
        let mut parts = sizes.map(|n| numbers.by_ref().take(n).collect::<Vec<f32>>()).into_iter();
        let mut next = || parts.next().unwrap();
        net.tide = Some(Box::new(Tide {
            slow,
            neck,
            rows: next(),
            bias: next(),
            s2: next(),
            b2: next(),
            gate: next(),
            gate_bias: next(),
            scale: next(),
            scale_bias: next(),
        }));
        Ok(net)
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
        let l4 = data[47] as usize;
        if data[44..47] != [NOVA_BUCKETS as u8, L2 as u8, L3 as u8] || (l4 != 0 && l4 != L4) {
            return Err("unsupported Nova head".into());
        }
        let rows = FEATURES * king_buckets(&kings);
        let nb = NOVA_BUCKETS;
        let floats = nb * (L2 + L3 * 2 * L2 + L3 + l4 * (L3 + 1) + 2 * (L3 + 2 * L2) + 2);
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
        let third = [f32s(nb * l4 * L3), f32s(nb * l4)];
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
            head: Some(Box::new(Head::new(w2, [b2, w3, b3], third, [w4, b4]))),
            tide: None,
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
        self.evaluate_with(acc, board, &mut TideCache::default())
    }

    /// `evaluate`, with the slow network's earlier answers at hand.
    pub fn evaluate_with(&self, acc: &Accumulator, board: &Board, cache: &mut TideCache) -> Eval {
        if let Some(head) = &self.head {
            let tide = self.tide.as_ref().map(|t| t.settings(board, cache));
            return self.evaluate_nova(head, acc, board, tide);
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
    fn evaluate_nova(
        &self,
        head: &Head,
        acc: &Accumulator,
        board: &Board,
        tide: Option<Settings>,
    ) -> Eval {
        let (h, b) = (self.hidden, nova_bucket(board));
        let half = h / 2;
        // Pairwise products, 0 to 127, stm side first: a straight loop that vectorises.
        let mut prods = [0u8; NOVA_MAX];
        for (i, view) in [board.stm, !board.stm].into_iter().enumerate() {
            let (lo, hi) = acc.0[view.idx() * h..][..h].split_at(half);
            let out = &mut prods[i * half..][..half];
            match &tide {
                Some(t) if !t.gates.is_empty() => {
                    gated_products(lo, hi, &t.gates[view.idx() * half..][..half], out)
                }
                _ => pair_products(lo, hi, out),
            }
        }
        // L2 as integers, visiting only non-zero products; blocks of 8 zeros are skipped at once.
        let w2 = &head.w2[b * h * L2..][..h * L2];
        // First the indices of the non-zero products, without branching on each byte.
        // Products are at most 127, so adding 0x7F to a byte sets its top bit exactly when it is
        // not zero, with no carry into the next byte. Blocks of eight zeros cost one test.
        let y = match head.w2q.get(b * h * L2..(b + 1) * h * L2) {
            Some(w2q) => quads::sums(&prods[..h], w2q),
            None => sparse_l2(&prods[..h], w2),
        };
        // L2's dual activation: clipped, and clipped squared.
        let mut d = [0f32; 2 * L2];
        let b2 = &head.b2[b * L2..][..L2];
        for k in 0..L2 {
            let c = (y[k] as f32 * (1.0 / (QP * QB as f32)) + b2[k]).clamp(0.0, 1.0);
            d[k] = c;
            d[L2 + k] = c * c;
        }
        let scales = tide.and_then(|t| t.scales);
        if let Some(s) = scales {
            d.iter_mut().zip(s).for_each(|(d, s)| *d *= s);
        }
        let (w3, b3) = (&head.w3t[b * 2 * L2 * L3..][..2 * L2 * L3], &head.b3[b * L3..]);
        let mut z = match scales {
            None => dense(w3, b3, &d),
            Some(s) => {
                let mut z = sums(w3, b3, &d);
                let (factors, shifts) = s[2 * L2..].split_at(L3);
                for k in 0..L3 {
                    z[k] = (z[k] * factors[k] + shifts[k]).clamp(0.0, 1.0);
                }
                z
            }
        };
        if !head.b5.is_empty() {
            z = dense(&head.w5t[b * L3 * L4..][..L3 * L4], &head.b5[b * L4..], &z);
        }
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

/// `sum + a * b`, in one instruction where the processor surely has it.
#[inline(always)]
fn fused(sum: f32, a: f32, b: f32) -> f32 {
    if cfg!(any(target_arch = "aarch64", target_feature = "fma")) {
        a.mul_add(b, sum)
    } else {
        sum + a * b
    }
}

/// One hidden layer of 32 neurons from transposed weights: one axpy per input, which
/// vectorises. Clipped to 0..1.
#[inline]
fn dense(w: &[f32], bias: &[f32], xs: &[f32]) -> [f32; L3] {
    sums(w, bias, xs).map(|v| v.clamp(0.0, 1.0))
}

/// `dense` before the clipping.
#[inline(always)]
fn sums(w: &[f32], bias: &[f32], xs: &[f32]) -> [f32; L3] {
    // Two running sums, so that the second pair of inputs need not wait for the first.
    let mut z: [f32; L3] = bias[..L3].try_into().unwrap();
    let mut more = [0f32; L3];
    for (rows, xs) in w.as_chunks::<{ 4 * L3 }>().0.iter().zip(xs.as_chunks::<4>().0) {
        for k in 0..L3 {
            z[k] = fused(fused(z[k], rows[k], xs[0]), rows[L3 + k], xs[1]);
            more[k] = fused(fused(more[k], rows[2 * L3 + k], xs[2]), rows[3 * L3 + k], xs[3]);
        }
    }
    z.iter_mut().zip(more).for_each(|(z, m)| *z += m);
    z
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

/// `sparse_l2` with four inputs at a time: one instruction multiplies four products by their
/// weights for several neurons and adds them up. The sums
/// are exact: products are at most 127 and weights at least -128, so pairs fit in 16 bits.
mod quads {
    use super::L2;

    /// The weights in the order `sums` reads them, or nothing if it cannot run here.
    pub fn arrange(w2: &[i8]) -> Vec<i8> {
        #[cfg(target_arch = "aarch64")]
        let able = std::arch::is_aarch64_feature_detected!("dotprod");
        #[cfg(not(target_arch = "aarch64"))]
        let able = cfg!(all(target_arch = "x86_64", target_feature = "avx2"));
        if !able {
            return Vec::new();
        }
        w2.as_chunks::<{ 4 * L2 }>()
            .0
            .iter()
            .flat_map(|rows| (0..4 * L2).map(|i| rows[i % 4 * L2 + i / 4]))
            .collect()
    }

    /// Every group, zero or not: finding the zeros costs more than multiplying them.
    #[cfg(target_arch = "aarch64")]
    #[inline]
    pub fn sums(prods: &[u8], w: &[i8]) -> [i32; L2] {
        use std::arch::aarch64::*;
        assert!(w.len() == prods.len() * L2 && prods.len().is_multiple_of(16));
        /// Adds to each lane four weights times the four products in lane `LANE` of `x`.
        #[inline(always)]
        unsafe fn dot<const LANE: u32>(sum: &mut int32x4_t, x: uint8x16_t, w: *const i8) {
            // SAFETY: only reached when `arrange` found the instruction; `w` holds 16 weights.
            unsafe {
                std::arch::asm!(".arch_extension dotprod", "sdot {0:v}.4s, {1:v}.16b, {2:v}.4b[{3}]",
                    inout(vreg) *sum, in(vreg) vld1q_s8(w), in(vreg) x, const LANE,
                    options(pure, nomem, nostack));
            }
        }
        let mut y = [0i32; L2];
        // SAFETY: NEON is always present; 16 products use the 256 weights at 16 times their index.
        unsafe {
            // Four sets of sums, so that no group waits for the one before.
            let mut acc = [[vdupq_n_s32(0); 4]; 4];
            for i in (0..prods.len()).step_by(16) {
                let (x, w) = (vld1q_u8(prods.as_ptr().add(i)), w.as_ptr().add(i * L2));
                for k in 0..4 {
                    dot::<0>(&mut acc[0][k], x, w.add(16 * k));
                    dot::<1>(&mut acc[1][k], x, w.add(64 + 16 * k));
                    dot::<2>(&mut acc[2][k], x, w.add(128 + 16 * k));
                    dot::<3>(&mut acc[3][k], x, w.add(192 + 16 * k));
                }
            }
            for k in 0..4 {
                let (a, b) = (vaddq_s32(acc[0][k], acc[1][k]), vaddq_s32(acc[2][k], acc[3][k]));
                vst1q_s32(y.as_mut_ptr().add(4 * k), vaddq_s32(a, b));
            }
        }
        y
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline]
    pub fn sums(prods: &[u8], w: &[i8]) -> [i32; L2] {
        use std::arch::x86_64::*;
        assert!(w.len() == prods.len() * L2 && prods.len() <= super::NOVA_MAX);
        let mut y = [0i32; L2];
        // SAFETY: the build has AVX2; each group's 64 weights lie inside `w`.
        unsafe {
            let ones = _mm256_set1_epi16(1);
            let mut acc = [_mm256_setzero_si256(); 2];
            for (i, four) in prods.as_chunks::<4>().0.iter().enumerate() {
                let v = i32::from_le_bytes(*four);
                if v == 0 {
                    continue;
                }
                let (x, w) = (_mm256_set1_epi32(v), w.as_ptr().add(i * 4 * L2));
                for (k, a) in acc.iter_mut().enumerate() {
                    let pairs = _mm256_maddubs_epi16(x, _mm256_loadu_si256(w.add(32 * k).cast()));
                    *a = _mm256_add_epi32(*a, _mm256_madd_epi16(pairs, ones));
                }
            }
            for (k, a) in acc.into_iter().enumerate() {
                _mm256_storeu_si256(y.as_mut_ptr().add(8 * k).cast(), a);
            }
        }
        y
    }

    /// Never called: `arrange` returns nothing here.
    #[cfg(not(any(
        target_arch = "aarch64",
        all(target_arch = "x86_64", target_feature = "avx2")
    )))]
    pub fn sums(_: &[u8], _: &[i8]) -> [i32; L2] {
        unreachable!()
    }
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
            tide: None,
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

    pub(crate) fn random_nova(l4: usize) -> Network {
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
        let first = [f(nb * L2), f(nb * L3 * 2 * L2), f(nb * L3)];
        let third = [f(nb * l4 * L3), f(nb * l4)];
        let head = Head::new(w2, first, third, [f(nb * 2 * (L3 + 2 * L2)), f(nb * 2)]);
        Network {
            hidden: h,
            kings: NOVA_KINGS,
            feature_weights: fw.into(),
            feature_biases: fb,
            output_weights: Aligned::default(),
            output_bytes: Vec::new(),
            output_biases: Vec::new(),
            head: Some(Box::new(head)),
            tide: None,
        }
    }

    #[test]
    fn nova_files_round_trip_and_evaluate() {
        for l4 in [0, L4] {
            check_nova_file(random_nova(l4));
        }
    }

    fn check_nova_file(net: Network) {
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

    /// Four inputs at a time against one at a time, from no zeros to nearly all, at the extremes.
    #[test]
    fn quads_change_nothing() {
        let mut rng = Rng(17);
        for zeros in [0, 30, 90, 99] {
            let h = 1024;
            let prods: Vec<u8> = (0..h)
                .map(|_| if rng.below(100) < zeros { 0 } else { 127 - (rng.below(4) * 40) as u8 })
                .collect();
            let w2: Vec<i8> = (0..h * L2)
                .map(|_| [-128, 127, rng.below(256) as i16 - 128][rng.below(3)] as i8)
                .collect();
            let w2q = quads::arrange(&w2);
            if !w2q.is_empty() {
                assert_eq!(quads::sums(&prods, &w2q), sparse_l2(&prods, &w2));
            }
        }
    }

    /// The two hidden layers against the plain formula, from weights in the file's order.
    #[test]
    fn dense_layers_match_the_formula() {
        let mut rng = Rng(11);
        let mut f = |n: usize| -> Vec<f32> {
            (0..n).map(|_| rng.below(2000) as f32 / 5000.0 - 0.2).collect()
        };
        let (w, bias, xs) = (f(L4 * L3), f(L4), f(L3));
        let z = dense(&transposed(&w, L4, L3), &bias, &xs);
        for k in 0..L4 {
            let sum: f32 = (0..L3).map(|j| w[k * L3 + j] * xs[j]).sum::<f32>() + bias[k];
            assert!((z[k] - sum.clamp(0.0, 1.0)).abs() < 1e-5);
        }
    }

    /// A two-clock network's answers are the same from the table as computed afresh.
    #[test]
    fn remembered_settings_change_nothing() {
        let mut net = random_nova(0);
        let mut rng = Rng(23);
        let mut f = |n: usize, m: f32| -> Vec<f32> {
            (0..n).map(|_| (rng.below(2000) as f32 / 1000.0 - 1.0) * m).collect()
        };
        let (slow, neck) = (16, 8);
        net.tide = Some(Box::new(Tide {
            slow,
            neck,
            rows: f(2 * 64 * slow, 0.3),
            bias: f(slow, 0.3),
            s2: f(slow * neck, 1.0),
            b2: f(neck, 1.0),
            gate: f(neck * net.hidden / 2, 0.5),
            gate_bias: f(net.hidden / 2, 0.5),
            scale: f(2 * neck * SCALES, 0.5),
            scale_bias: f(SCALES, 0.5),
        }));
        let (mut cache, mut rng, mut differ) = (TideCache::default(), Rng(29), 0);
        for _ in 0..20 {
            let mut board = Board::startpos();
            for _ in 0..80 {
                let moves = board.legal_moves();
                if moves.is_empty() {
                    break;
                }
                board.make_move(moves[rng.below(moves.len())]);
                let acc = net.refresh(&board);
                let fresh = net.evaluate(&acc, &board);
                assert_eq!(net.evaluate_with(&acc, &board, &mut cache), fresh);
                let plain = net.evaluate_nova(net.head.as_ref().unwrap(), &acc, &board, None);
                differ += (plain != fresh) as usize;
            }
        }
        assert!(differ > 100);
    }

    #[test]
    fn nova_incremental_updates_match_refresh() {
        let net = random_nova(L4);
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
