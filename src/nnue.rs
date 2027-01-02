//! Efficiently updatable network: (768 x K -> H) x 2 perspectives -> 8 x 2 outputs.
//!
//! Each perspective is mirrored so its own king stands on files a to d, and
//! that king's square picks one of K sets of input weights (king buckets), so
//! the network can value pieces differently around a castled or a central king.
//! The output layer is chosen by the number of pieces left. Output 0 is the
//! score, output 1 the expected absolute error.
//!
//! Nova networks (`SDNNUE05`, docs/archive/ARCHITECTURE.md) share the first layer and its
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
/// A Nova network whose products also cross the two sides (`Clash`, RESEARCH-V4.md). The same
/// file, except that byte 47 says which products there are.
pub const CLASH_MAGIC: &[u8; 8] = b"SDNNUE09";
/// A Nova network with a wider or deeper head (`Block`, RESEARCH-V4.md): four bytes more after the
/// header, the first the number of blocks, and L2's weights in banks of 16 neurons.
pub const DEEP_MAGIC: &[u8; 8] = b"SDNNUE10";
/// Most blocks a head may have.
/// Neighbouring products that pooled networks add up.
const POOL: usize = 4;
/// First 8 bytes of a network whose first layer counts in bytes (RESEARCH-V4.md).
pub const COUNT_MAGIC: &[u8; 8] = b"SDNNUE11";
/// Neurons a side in such a network, and in its first hidden layer, at most.
const COUNT_MAX: usize = 16384;
const MAX_L2: usize = 256;
/// The same with a middle stage, `Funnel`, in the head.
pub const FUNNEL_MAGIC: &[u8; 8] = b"SDNNUE12";
/// `Funnel` after a first layer of ordinary 16-bit weights.
pub const WIDE_FUNNEL_MAGIC: &[u8; 8] = b"SDNNUE13";
/// Neurons in the middle stage.
const MID: usize = 64;
const MAX_BLOCKS: usize = 16;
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
/// Products of one panel, at most.
const PANEL_MAX: usize = 4096;
/// Products of a v5 network, which `listed` is made for.
const SMALL_PANEL: usize = 1024;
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
    pub clash: Clash,
    /// Each neuron's step in QA units, in networks whose first layer counts in bytes: a neuron's
    /// value is its count times its step. `feature_weights` and `feature_biases` then hold two
    /// counts in each i16. Empty otherwise.
    pub steps: Vec<u8>,
    /// Equal slices of the first layer. With more than one, each bank of 16 neurons of the first
    /// hidden layer reads the products of its own slice only.
    pub panels: usize,
    /// Products added up into one input of the first hidden layer: 1, or `POOL` in counting
    /// networks. `steps` then holds shifts: a value is the count shifted left, in 127ths, so the
    /// first layer multiplies nothing but its products.
    pub pool: usize,
    /// One-byte weights of the v5 network, a row for each input of `inputs.rs`, in place of
    /// `feature_weights`; empty in every other network.
    pub big: Aligned,
    /// A piece row's byte counts `1 << shift` in it.
    pub shift: u8,
}

/// A number the first layer keeps its running sums in.
trait Lane: Copy {
    fn plus(self, o: Self) -> Self;
    fn minus(self, o: Self) -> Self;
    fn of(v: &[i16]) -> &[Self];
    fn of_mut(v: &mut [i16]) -> &mut [Self];
}

impl Lane for i16 {
    #[inline(always)]
    fn plus(self, o: i16) -> i16 {
        self.wrapping_add(o)
    }
    #[inline(always)]
    fn minus(self, o: i16) -> i16 {
        self.wrapping_sub(o)
    }
    fn of(v: &[i16]) -> &[i16] {
        v
    }
    fn of_mut(v: &mut [i16]) -> &mut [i16] {
        v
    }
}

impl Lane for i8 {
    #[inline(always)]
    fn plus(self, o: i8) -> i8 {
        self.wrapping_add(o)
    }
    #[inline(always)]
    fn minus(self, o: i8) -> i8 {
        self.wrapping_sub(o)
    }
    fn of(v: &[i16]) -> &[i8] {
        // SAFETY: the same memory; every byte is a valid i8, and bytes need no alignment.
        unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), 2 * v.len()) }
    }
    fn of_mut(v: &mut [i16]) -> &mut [i8] {
        // SAFETY: as in `of`, and the borrow is exclusive.
        unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast(), 2 * v.len()) }
    }
}

/// Two counts to an i16, as they lie in memory.
fn packed(bytes: &[u8]) -> Vec<i16> {
    bytes.as_chunks::<2>().0.iter().map(|b| i16::from_ne_bytes(*b)).collect()
}

/// The v5 network: all inputs of `inputs.rs`, one byte a weight.
pub const BIG_MAGIC: &[u8; 8] = b"SDNNUE20";
const BIG_STACKS: usize = 32;
/// Neurons a block of its rows is added up in.
const TILE: usize = 128;
/// The last neurons of a first layer that is not a multiple of `TILE` wide.
const HALF_TILE: usize = TILE / 2;

/// Which clipped values the pairwise products multiply. Every side has a low and a high half.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Clash {
    /// Low by high of the same side, as everywhere else: `hidden` products.
    #[default]
    None,
    /// Those, and low of each side by high of the other: twice as many from the same values.
    All,
    /// The first half of the pairs within a side, the rest across: `hidden` products.
    Half,
}

impl Clash {
    /// Products for a first layer of `h` values a side.
    fn products(self, h: usize) -> usize {
        if self == Clash::All {
            2 * h
        } else {
            h
        }
    }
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
    /// Neurons in L2: 16, or 32 as two banks. `w2` is [bucket][bank][input][16].
    pub l2: usize,
    pub blocks: Vec<Block>,
    pub funnel: Option<Funnel>,
}

/// A head that narrows in steps: the first hidden layer, `MID` neurons with gated layers of their
/// own, then L3 with its gated layers. Everything but the output is in int8. The output reads all
/// three stages. `w3` and `b3` of the head are empty; `lower` takes their place.
#[derive(Clone, Debug, PartialEq)]
pub struct Funnel {
    pub upper: Layer,
    pub mid: Vec<Layer>,
    pub lower: Layer,
    pub low: Vec<Layer>,
}

/// One int8 layer of every bucket, inputs in 127ths, before the clipping. A gated block is one
/// layer whose outputs are the gates, then the values.
#[derive(Clone, Debug, PartialEq)]
pub struct Layer {
    inputs: usize,
    outputs: usize,
    /// [bucket][bank of 16 outputs][input][16]
    pub weights: Vec<i8>,
    /// The same for `quads`; empty where the processor lacks the instructions.
    pub quads: Vec<i8>,
    pub biases: Vec<f32>,
}

impl Layer {
    /// Bytes in a file.
    fn size(inputs: usize, outputs: usize) -> usize {
        NOVA_BUCKETS * outputs * (inputs + 4)
    }

    fn read(data: &[u8], at: &mut usize, inputs: usize, outputs: usize) -> Self {
        let bytes = &data[*at..][..Self::size(inputs, outputs)];
        *at += bytes.len();
        let (weights, biases) = bytes.split_at(NOVA_BUCKETS * inputs * outputs);
        let weights: Vec<i8> = weights.iter().map(|&w| w as i8).collect();
        let biases = biases.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
        Layer { inputs, outputs, quads: quads::arrange(&weights), weights, biases }
    }

    fn write(&self, out: &mut Vec<u8>) {
        out.extend(self.weights.iter().map(|&w| w as u8));
        out.extend(self.biases.iter().flat_map(|w| w.to_le_bytes()));
    }

    #[inline]
    fn apply(&self, b: usize, x: &[f32], out: &mut [f32]) {
        let mut q = [0u8; 2 * MAX_L2];
        let q = &mut q[..self.inputs];
        q.iter_mut().zip(x).for_each(|(q, x)| *q = (x * QP) as u8);
        let bank = self.inputs * L2;
        let biases = &self.biases[b * self.outputs..][..self.outputs];
        let rows = out[..self.outputs].as_chunks_mut::<L2>().0.iter_mut();
        for (i, (out, biases)) in rows.zip(biases.as_chunks::<L2>().0).enumerate() {
            let at = (b * self.outputs / L2 + i) * bank;
            let y = match self.quads.get(at..at + bank) {
                Some(w) => quads::sums(q, w),
                None => sparse_l2(q, &self.weights[at..][..bank]),
            };
            for k in 0..L2 {
                out[k] = y[k] as f32 * (1.0 / (QP * QB as f32)) + biases[k];
            }
        }
    }

    /// z becomes clip(z + clip(gate) * value).
    #[inline]
    fn gate(&self, b: usize, z: &mut [f32]) {
        let mut out = [0f32; 2 * MID];
        self.apply(b, z, &mut out);
        let (gates, values) = out[..2 * z.len()].split_at(z.len());
        for ((z, gate), value) in z.iter_mut().zip(gates).zip(values) {
            *z = fused(*z, gate.clamp(0.0, 1.0), *value).clamp(0.0, 1.0);
        }
    }
}

impl Funnel {
    /// The middle stage and L3 from the first hidden layer's activations.
    fn run(&self, b: usize, d: &[f32]) -> ([f32; MID], [f32; L3]) {
        let (mut mid, mut low) = ([0f32; MID], [0f32; L3]);
        self.upper.apply(b, d, &mut mid);
        mid.iter_mut().for_each(|z| *z = z.clamp(0.0, 1.0));
        self.mid.iter().for_each(|block| block.gate(b, &mut mid));
        self.lower.apply(b, &mid, &mut low);
        low.iter_mut().for_each(|z| *z = z.clamp(0.0, 1.0));
        self.low.iter().for_each(|block| block.gate(b, &mut low));
        (mid, low)
    }
}

/// Two more layers that change L3's values instead of replacing them:
/// s becomes clip(s + clip(U s + b) * (V s + c)). One half decides what matters here, the other what
/// to add, and a block that has learned nothing adds nothing. The products use s in 127ths and int8
/// weights at scale QB, like L2, which makes them several times cheaper than in floats.
#[derive(Clone, Debug, PartialEq)]
pub struct Block {
    /// U's two banks of 16 neurons, then V's: [bucket][4][input][16].
    pub weights: Vec<i8>,
    /// The same for `quads`; empty where the processor lacks the instructions.
    pub quads: Vec<i8>,
    /// b, then c: [bucket][2 L3].
    pub biases: Vec<f32>,
}

impl Block {
    fn new(weights: Vec<i8>, biases: Vec<f32>) -> Self {
        Block { quads: quads::arrange(&weights), weights, biases }
    }

    #[inline]
    fn apply(&self, b: usize, z: &mut [f32; L3]) {
        let q: [u8; L3] = std::array::from_fn(|k| (z[k] * QP) as u8);
        let mut out = [0f32; 2 * L3];
        let biases = &self.biases[b * 2 * L3..][..2 * L3];
        const BANK: usize = L3 * L2;
        for (bank, out) in out.as_chunks_mut::<L2>().0.iter_mut().enumerate() {
            let at = (b * 4 + bank) * BANK;
            let y = match self.quads.get(at..at + BANK) {
                Some(w) => quads::sums(&q, w),
                None => sparse_l2(&q, &self.weights[at..][..BANK]),
            };
            for k in 0..L2 {
                out[k] = y[k] as f32 * (1.0 / (QP * QB as f32)) + biases[bank * L2 + k];
            }
        }
        let (gate, value) = out.split_at(L3);
        for k in 0..L3 {
            z[k] = fused(z[k], gate[k].clamp(0.0, 1.0), value[k]).clamp(0.0, 1.0);
        }
    }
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
        let l2 = b2.len() / (b4.len() / 2);
        let w3t = transposed(&w3, L3, 2 * l2);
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
            l2,
            blocks: Vec::new(),
            funnel: None,
        }
    }
}

/// Nova's output bucket: the piece-count bucket, plus 8 with a queen on the board.
pub fn nova_bucket(board: &Board) -> usize {
    let queens = board.bb(Color::White, Kind::Queen) | board.bb(Color::Black, Kind::Queen);
    bucket(board) + 8 * (queens != 0) as usize
}

/// Rows by number.
#[derive(Clone)]
struct List([u32; 512], usize);

impl List {
    #[inline]
    fn all(&self) -> &[u32] {
        &self.0[..self.1]
    }
}

/// Rows of the v5 network, those of the pieces apart.
#[derive(Clone)]
pub(crate) struct Rows {
    pieces: List,
    rest: List,
}

impl Default for Rows {
    fn default() -> Self {
        Rows { pieces: List([0; 512], 0), rest: List([0; 512], 0) }
    }
}

impl Rows {
    #[inline]
    pub(crate) fn push(&mut self, row: u32) {
        let piece = (row as usize) < crate::inputs::PAIRS;
        let list = if piece { &mut self.pieces } else { &mut self.rest };
        list.0[list.1] = row;
        list.1 += 1;
    }
    pub(crate) fn clear(&mut self) {
        (self.pieces.1, self.rest.1) = (0, 0);
    }
}

/// Adds and takes away one tile of each row. A row that goes is taken from one that comes while
/// both are bytes, which costs one instruction.
#[inline(always)]
fn add_tiles<'a, const N: usize>(
    acc: &mut [i16; N],
    adds: &[u32],
    subs: &[u32],
    tile: impl Fn(u32) -> &'a [i8; N],
) {
    let both = adds.len().min(subs.len());
    let mut sums = *acc;
    for (&a, &s) in adds.iter().zip(subs) {
        let (a, s) = (tile(a), tile(s));
        for i in 0..N {
            sums[i] += a[i] as i16 - s[i] as i16;
        }
    }
    for &a in &adds[both..] {
        let a = tile(a);
        for i in 0..N {
            sums[i] += a[i] as i16;
        }
    }
    for &s in &subs[both..] {
        let s = tile(s);
        for i in 0..N {
            sums[i] -= s[i] as i16;
        }
    }
    *acc = sums;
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
    /// What the last update of a v5 network changed, kept so that no update has to blank it.
    lists: Box<Lists>,
}

#[derive(Clone, Default)]
struct Lists {
    change: crate::inputs::Change,
    adds: Rows,
    subs: Rows,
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
        if let (false, Some(head)) = (self.big.is_empty(), &self.head) {
            let mut out = BIG_MAGIC.to_vec();
            out.extend((self.hidden as u32).to_le_bytes());
            out.extend(((<i8 as Lane>::of(&self.big).len() / self.hidden) as u32).to_le_bytes());
            out.extend([head.l2 as u8, L3 as u8, BIG_STACKS as u8, self.shift]);
            out.extend(self.feature_biases.iter().flat_map(|w| w.to_le_bytes()));
            out.extend(<i8 as Lane>::of(&self.big).iter().map(|&w| w as u8));
            out.extend(head.w2.iter().map(|&w| w as u8));
            for part in [&head.b2, &head.w3, &head.b3, &head.w4, &head.b4] {
                out.extend(part.iter().flat_map(|w| w.to_le_bytes()));
            }
            return out;
        }
        if let Some(head) = &self.head {
            let clash = self.clash != Clash::None;
            let counts = !self.steps.is_empty();
            let deep = counts
                || self.panels > 1
                || head.l2 != L2
                || !head.blocks.is_empty()
                || head.funnel.is_some();
            let magic = if clash { CLASH_MAGIC } else { NOVA_MAGIC };
            let deep_magic = match &head.funnel {
                Some(_) if counts => FUNNEL_MAGIC,
                Some(_) => WIDE_FUNNEL_MAGIC,
                None if counts => COUNT_MAGIC,
                None => DEEP_MAGIC,
            };
            let (blocks, mids) = match &head.funnel {
                Some(f) => (f.low.len(), f.mid.len()),
                None => (head.blocks.len(), 0),
            };
            let mut out = if deep { deep_magic } else { magic }.to_vec();
            out.extend((self.hidden as u32).to_le_bytes());
            out.extend(self.kings);
            let l4 = match self.clash {
                Clash::None => {
                    if head.b5.is_empty() {
                        0
                    } else {
                        L4 as u8
                    }
                }
                clash => clash as u8,
            };
            out.extend([NOVA_BUCKETS as u8, head.l2 as u8, L3 as u8, l4]);
            if deep {
                out.extend([blocks as u8, self.panels as u8, self.pool as u8, mids as u8]);
            }
            for part in [&self.feature_weights[..], &self.feature_biases] {
                // Counts lie in memory as in the file, two to an i16.
                let bytes = |w: &i16| if counts { w.to_ne_bytes() } else { w.to_le_bytes() };
                out.extend(part.iter().flat_map(bytes));
            }
            out.extend(&self.steps);
            out.extend(head.w2.iter().map(|&w| w as u8));
            let w5 = transposed(&head.w5t, L3, L4);
            for part in [&head.b2, &head.w3, &head.b3, &w5, &head.b5, &head.w4, &head.b4] {
                out.extend(part.iter().flat_map(|w| w.to_le_bytes()));
            }
            if let Some(f) = &head.funnel {
                let layers = [&f.upper].into_iter().chain(&f.mid).chain([&f.lower]).chain(&f.low);
                layers.for_each(|layer| layer.write(&mut out));
            }
            for block in &head.blocks {
                out.extend(block.weights.iter().map(|&w| w as u8));
                out.extend(block.biases.iter().flat_map(|w| w.to_le_bytes()));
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
        if data.starts_with(BIG_MAGIC) {
            return Self::from_big_bytes(data);
        }
        if data.len() >= 8
            && [NOVA_MAGIC, CLASH_MAGIC, DEEP_MAGIC, COUNT_MAGIC, FUNNEL_MAGIC, WIDE_FUNNEL_MAGIC]
                .contains(&data[..8].try_into().unwrap())
        {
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
            clash: Clash::None,
            steps: Vec::new(),
            panels: 1,
            pool: 1,
            big: Aligned::default(),
            shift: 0,
        })
    }

    /// A Nova file with another magic, then the slow network: u32 slow, u32 neck, u32 gate (0 or
    /// 1), u32 scale (0 or 1), u32 length of the Nova part, and its numbers in `Tide`'s order.
    /// `SDNNUE20`: u32 neurons, u32 rows, a byte each for the first small layer, the second and
    /// the stacks, the piece rows' shift; i16 biases; i8 rows as numbered in `inputs.rs`, scale QA
    /// (piece rows: QA >> shift); then the small
    /// layers as in `SDNNUE10`.
    fn from_big_bytes(data: &[u8]) -> Result<Self, String> {
        if data.len() < 20 {
            return Err("network file has the wrong length".into());
        }
        let hidden = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
        let rows = u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize;
        let (l2, nb) = (data[16] as usize, BIG_STACKS);
        let known = [crate::inputs::ROWS, crate::inputs::WIDE].contains(&rows);
        if !known || data[17..19] != [L3 as u8, nb as u8] || data[19] > 3 {
            return Err("made for other inputs or layers".into());
        }
        if hidden == 0 || hidden > NOVA_MAX || !hidden.is_multiple_of(HALF_TILE) {
            return Err("unsupported hidden size".into());
        }
        if l2 == 0 || l2 > MAX_L2 || !l2.is_multiple_of(L2) {
            return Err("unsupported first small layer".into());
        }
        let shapes = [nb * l2, nb * L3 * 2 * l2, nb * L3, nb * 2 * (L3 + 2 * l2), nb * 2];
        let sizes = [2 * hidden, rows * hidden, nb * hidden * l2];
        let whole = sizes.iter().sum::<usize>() + 4 * shapes.iter().sum::<usize>();
        if data.len() != 20 + whole {
            return Err("network file has the wrong length".into());
        }
        let mut rest = &data[20..];
        let mut take = |n: usize| {
            let (part, more) = rest.split_at(n);
            rest = more;
            part
        };
        let biases = take(sizes[0]).as_chunks::<2>().0.iter().map(|b| i16::from_le_bytes(*b));
        let feature_biases = biases.collect();
        let big = packed(take(sizes[1])).into();
        let w2 = take(sizes[2]).iter().map(|&b| b as i8).collect();
        let [b2, w3, b3, w4, b4] = shapes.map(|n| -> Vec<f32> {
            take(4 * n).as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
        });
        let head = Head::new(w2, [b2, w3, b3], [Vec::new(), Vec::new()], [w4, b4]);
        Ok(Network {
            hidden,
            kings: FLAT,
            feature_weights: Aligned::default(),
            feature_biases,
            output_weights: Aligned::default(),
            output_bytes: Vec::new(),
            output_biases: Vec::new(),
            head: Some(Box::new(head)),
            tide: None,
            clash: Clash::None,
            steps: Vec::new(),
            panels: 1,
            pool: 1,
            big,
            shift: data[19],
        })
    }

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
        let narrows = [FUNNEL_MAGIC, WIDE_FUNNEL_MAGIC].contains(&data[..8].try_into().unwrap());
        let counts = [FUNNEL_MAGIC, COUNT_MAGIC].contains(&data[..8].try_into().unwrap());
        let most = if counts { COUNT_MAX } else { NOVA_MAX };
        if hidden == 0 || hidden > most || !hidden.is_multiple_of(16) {
            return Err("unsupported hidden size".into());
        }
        let kings: [u8; 32] = data[12..44].try_into().unwrap();
        if king_buckets(&kings) > 32 {
            return Err("too many king buckets".into());
        }
        let deep = counts || narrows || &data[..8] == DEEP_MAGIC;
        if deep && data.len() < 52 {
            return Err("network file has the wrong length".into());
        }
        let (l2, blocks) = if deep { (data[45] as usize, data[48] as usize) } else { (L2, 0) };
        let (clash, l4) = match (deep || &data[..8] == CLASH_MAGIC, data[47]) {
            (true, 0) if deep => (Clash::None, 0),
            (false, l4) => (Clash::None, l4 as usize),
            (true, 1) => (Clash::All, 0),
            (true, 2) => (Clash::Half, 0),
            _ => return Err("unsupported products".into()),
        };
        let panels = if deep { data[49].max(1) as usize } else { 1 };
        if !hidden.is_multiple_of(panels) || !l2.is_multiple_of(panels * L2) {
            return Err("unsupported panels".into());
        }
        // Products that each neuron of the first hidden layer reads.
        let pool = if deep { data[50].max(1) as usize } else { 1 };
        if pool != 1 && !(counts && pool == POOL && (hidden / panels).is_multiple_of(256)) {
            return Err("unsupported pooling".into());
        }
        let products = clash.products(hidden / panels) / pool;
        let divisor = if clash != Clash::None || counts { 64 } else { 16 };
        if !(hidden / panels).is_multiple_of(divisor) || products > PANEL_MAX {
            return Err("unsupported hidden size".into());
        }
        if data[44..47] != [NOVA_BUCKETS as u8, l2 as u8, L3 as u8]
            || (l4 != 0 && l4 != L4)
            || l2 == 0
            || l2 > MAX_L2
            || blocks > MAX_BLOCKS
        {
            return Err("unsupported Nova head".into());
        }
        // The middle stage's blocks, in a byte that is zero without one.
        let mids = data.get(51).map_or(0, |&n| if narrows { n as usize } else { 0 });
        if mids > MAX_BLOCKS || (narrows && data[47] > 2) {
            return Err("unsupported middle stage".into());
        }
        let rows = FEATURES * king_buckets(&kings);
        let nb = NOVA_BUCKETS;
        let outs = L3 + 2 * l2 + if narrows { MID } else { 0 };
        let l3 = if narrows { 0 } else { L3 };
        let floats = nb * (l2 + l3 * 2 * l2 + l3 + l4 * (L3 + 1) + 2 * outs + 2);
        let stages = if narrows {
            Layer::size(2 * l2, MID) + mids * Layer::size(MID, 2 * MID) + Layer::size(MID, L3)
        } else {
            0
        };
        let start = if deep { 52 } else { 48 };
        let block = nb * 2 * L3 * (L3 + 4);
        let first = if counts { (rows + 2) * hidden } else { 2 * (rows + 1) * hidden };
        if data.len() != start + first + nb * products * l2 + floats * 4 + stages + blocks * block {
            return Err("network file has the wrong length".into());
        }
        let (weights, rest) =
            data[start..start + first].split_at(rows * hidden * if counts { 1 } else { 2 });
        let (feature_weights, feature_biases, steps) = if counts {
            let (biases, steps) = rest.split_at(hidden);
            if pool > 1 && steps.iter().any(|&shift| shift > 6) {
                return Err("unsupported steps".into());
            }
            (packed(weights), packed(biases), steps.to_vec())
        } else {
            let i16s = |v: &[u8]| -> Vec<i16> {
                v.as_chunks::<2>().0.iter().map(|b| i16::from_le_bytes(*b)).collect()
            };
            (i16s(weights), i16s(rest), Vec::new())
        };
        let mut at = start + first;
        let w2: Vec<i8> = data[at..at + nb * products * l2].iter().map(|&b| b as i8).collect();
        at += nb * products * l2;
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
        let b2 = f32s(nb * l2);
        let w3 = f32s(nb * l3 * 2 * l2);
        let b3 = f32s(nb * l3);
        let third = [f32s(nb * l4 * L3), f32s(nb * l4)];
        let w4 = f32s(nb * 2 * outs);
        let b4 = f32s(nb * 2);
        let mut head = Head::new(w2, [b2, w3, b3], third, [w4, b4]);
        if narrows {
            let upper = Layer::read(data, &mut at, 2 * l2, MID);
            let mid = (0..mids).map(|_| Layer::read(data, &mut at, MID, 2 * MID)).collect();
            let lower = Layer::read(data, &mut at, MID, L3);
            let low = (0..blocks).map(|_| Layer::read(data, &mut at, L3, 2 * L3)).collect();
            head.funnel = Some(Funnel { upper, mid, lower, low });
        }
        for part in data[at..].chunks_exact(block) {
            let (weights, biases) = part.split_at(nb * 2 * L3 * L3);
            head.blocks.push(Block::new(
                weights.iter().map(|&w| w as i8).collect(),
                biases.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect(),
            ));
        }
        Ok(Network {
            hidden,
            kings,
            feature_weights: feature_weights.into(),
            feature_biases,
            output_weights: Aligned::default(),
            output_bytes: Vec::new(),
            output_biases: Vec::new(),
            head: Some(Box::new(head)),
            tide: None,
            clash,
            steps,
            panels,
            pool,
            big: Aligned::default(),
            shift: 0,
        })
    }

    pub fn load(path: &str) -> Result<Self, String> {
        Self::from_bytes(&std::fs::read(path).map_err(|e| format!("{path}: {e}"))?)
    }

    #[inline(always)]
    fn row<T: Lane>(&self, f: usize) -> &[T] {
        &T::of(&self.feature_weights)[f * self.hidden..][..self.hidden]
    }

    /// i16s that hold one side's running sums.
    fn stride(&self) -> usize {
        if self.steps.is_empty() {
            self.hidden
        } else {
            self.hidden / 2
        }
    }

    /// First feature row of this side's king bucket.
    fn base(&self, board: &Board, view: Color) -> usize {
        self.kings[king_slot(board, view)] as usize * FEATURES
    }

    fn refresh_view<T: Lane>(&self, board: &Board, view: Color, acc: &mut [i16]) {
        acc.copy_from_slice(&self.feature_biases);
        let acc = T::of_mut(acc);
        let (mirror, base) = (mirrored(board, view), self.base(board, view));
        for sq in Squares(board.occ()) {
            if let Some((c, k)) = board.piece_at(sq) {
                let row = self.row::<T>(base + feature(view, mirror, c, k, sq));
                acc.iter_mut().zip(row).for_each(|(a, w)| *a = a.plus(*w));
            }
        }
    }

    #[inline(always)]
    fn big_row(&self, f: u32) -> &[i8] {
        &<i8 as Lane>::of(&self.big)[f as usize * self.hidden..][..self.hidden]
    }

    /// Does the first layer have the rows of `behind.rs` too?
    #[inline(always)]
    fn wide(&self) -> bool {
        <i8 as Lane>::of(&self.big).len() > crate::inputs::ROWS * self.hidden
    }

    /// Adds and takes away rows of the v5 network. A block of neurons stays in registers until
    /// every row has been through it. Piece rows are summed first, since they count in steps.
    pub(crate) fn join(&self, from: &[i16], to: &mut [i16], adds: &Rows, subs: &Rows) {
        let done = self.hidden / TILE * TILE;
        self.join_tiles::<TILE>(0..done, from, to, adds, subs);
        self.join_tiles::<HALF_TILE>(done..self.hidden, from, to, adds, subs);
    }

    #[inline(always)]
    fn join_tiles<const N: usize>(
        &self,
        part: std::ops::Range<usize>,
        from: &[i16],
        to: &mut [i16],
        adds: &Rows,
        subs: &Rows,
    ) {
        let start = part.start;
        let (to, _) = to[part.clone()].as_chunks_mut::<N>();
        let (from, _) = from[part].as_chunks::<N>();
        for (t, (to, from)) in to.iter_mut().zip(from).enumerate() {
            let mut acc = *from;
            let tile = |f: u32| -> &[i8; N] {
                self.big_row(f)[start + t * N..].first_chunk().expect("rows are whole tiles")
            };
            if adds.pieces.1 + subs.pieces.1 > 0 {
                let mut steps = [0i16; N];
                add_tiles(&mut steps, adds.pieces.all(), subs.pieces.all(), tile);
                for i in 0..N {
                    acc[i] += steps[i] << self.shift;
                }
            }
            add_tiles(&mut acc, adds.rest.all(), subs.rest.all(), tile);
            *to = acc;
        }
    }

    /// Adds one row of the v5 network to plain sums: slow, for looking into the network.
    pub(crate) fn add_row(&self, row: usize, to: &mut [i32]) {
        let shift = if row < crate::inputs::PAIRS { self.shift } else { 0 };
        to.iter_mut().zip(self.big_row(row as u32)).for_each(|(a, &w)| *a += (w as i32) << shift);
    }

    /// Asks the processor to bring the start of a row into its cache. It foresees the rest by
    /// itself: asking for all of a row costs a PC 8% of its time and gains an M2 nothing.
    #[inline(always)]
    pub(crate) fn fetch(&self, row: u32) {
        crate::tt::prefetch(&self.big_row(row)[0]);
    }

    fn refresh_big(&self, board: &Board, view: Color, acc: &mut [i16]) {
        let (mut rows, mut lists) = (Vec::with_capacity(128), Lists::default());
        crate::inputs::list(board, view, self.wide(), &mut rows);
        rows.into_iter().for_each(|x| lists.adds.push(x));
        self.join(&self.feature_biases, acc, &lists.adds, &lists.subs);
    }

    fn update_big(
        &self,
        prev: &Accumulator,
        old: &Board,
        new: &Board,
        next: &mut Accumulator,
        cache: &mut RefreshCache,
    ) {
        let h = self.hidden;
        let Lists { change, adds, subs } = &mut *cache.lists;
        change.between(old, new, self.wide());
        for view in Color::ALL {
            adds.clear();
            subs.clear();
            let to = &mut next.0[view.idx() * h..][..h];
            // The rows lie all over a large table: ask for each as soon as it is known.
            let gone = |x| {
                self.fetch(x);
                subs.push(x)
            };
            let come = |x| {
                self.fetch(x);
                adds.push(x)
            };
            if change.rows(old, new, view, gone, come) {
                self.join(&prev.0[view.idx() * h..][..h], to, adds, subs);
            } else {
                self.refresh_big(new, view, to);
            }
        }
    }

    /// Adds the first `A` rows and subtracts the first `S` in one pass; returns both counts.
    fn apply<T: Lane, const A: usize, const S: usize>(
        &self,
        acc: &mut [T],
        adds: &[usize],
        subs: &[usize],
    ) -> (usize, usize) {
        let h = self.hidden;
        let acc = &mut acc[..h];
        let a: [&[T]; A] = std::array::from_fn(|i| &self.row(adds[i])[..h]);
        let s: [&[T]; S] = std::array::from_fn(|i| &self.row(subs[i])[..h]);
        for i in 0..h {
            let mut x = acc[i];
            for r in &a {
                x = x.plus(r[i]);
            }
            for r in &s {
                x = x.minus(r[i]);
            }
            acc[i] = x;
        }
        (A, S)
    }

    /// Like `refresh_view`, from the saved accumulator for this bucket.
    fn refresh_cached<T: Lane>(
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
            (cache.owner, cache.entries) = (owner, vec![empty; slots]);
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
        let sums = T::of_mut(saved);
        while !adds.is_empty() || !subs.is_empty() {
            let (a, s) = match (adds.len(), subs.len()) {
                (3.., 3..) => self.apply::<T, 3, 3>(sums, adds, subs),
                (2.., 2..) => self.apply::<T, 2, 2>(sums, adds, subs),
                (1.., 1..) => self.apply::<T, 1, 1>(sums, adds, subs),
                (4.., _) => self.apply::<T, 4, 0>(sums, adds, subs),
                (2.., _) => self.apply::<T, 2, 0>(sums, adds, subs),
                (1.., _) => self.apply::<T, 1, 0>(sums, adds, subs),
                (_, 4..) => self.apply::<T, 0, 4>(sums, adds, subs),
                (_, 2..) => self.apply::<T, 0, 2>(sums, adds, subs),
                _ => self.apply::<T, 0, 1>(sums, adds, subs),
            };
            (adds, subs) = (&adds[a..], &subs[s..]);
        }
        acc.copy_from_slice(saved);
    }

    /// The same v5 network with its neurons in another order: those often above zero in `boards`
    /// together, so that `listed` finds more groups of four without any. Scores stay the same.
    pub fn arranged(mut self, boards: &[Board]) -> Result<Self, String> {
        let (h, half) = (self.hidden, self.hidden / 2);
        let Some(head) = self.head.take().filter(|_| !self.big.is_empty()) else {
            return Err("only networks like version 5 can be rearranged".into());
        };
        let mut on = vec![0u32; half];
        for board in boards {
            for side in self.refresh(board).0.chunks_exact(h) {
                let (lo, hi) = side.split_at(half);
                for ((on, &a), &b) in on.iter_mut().zip(lo).zip(hi) {
                    let (a, b) = ((a as i32).clamp(0, QA), (b as i32).clamp(0, QA));
                    *on += ((a * b) >> 9 > 0) as u32;
                }
            }
        }
        let mut order: Vec<usize> = (0..half).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(on[i]));
        order.extend_from_within(..);
        order[half..].iter_mut().for_each(|i| *i += half);
        self.feature_biases = order.iter().map(|&i| self.feature_biases[i]).collect();
        let mut row = vec![0i8; h];
        for weights in i8::of_mut(&mut self.big).chunks_exact_mut(h) {
            order.iter().zip(&mut row).for_each(|(&i, w)| *w = weights[i]);
            weights.copy_from_slice(&row);
        }
        // The products of the side to move, then the other side's: a half of a side's neurons each.
        let bank = h * L2;
        let moved = |at: usize| at / bank * bank + order[at % bank / L2] * L2 + at % L2;
        let w2: Vec<i8> = (0..head.w2.len()).map(|at| head.w2[moved(at)]).collect();
        self.head = Some(Box::new(Head { w2q: quads::arrange(&w2), w2, ..*head }));
        Ok(self)
    }

    pub fn refresh(&self, board: &Board) -> Accumulator {
        let mut acc = Aligned::zeros(2 * self.stride());
        for (view, half) in Color::ALL.into_iter().zip(acc.chunks_exact_mut(self.stride())) {
            if !self.big.is_empty() {
                self.refresh_big(board, view, half);
            } else if self.steps.is_empty() {
                self.refresh_view::<i16>(board, view, half);
            } else {
                self.refresh_view::<i8>(board, view, half);
            }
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
        if self.steps.is_empty() {
            self.update_in::<i16>(prev, old, new, next, cache);
        } else {
            self.update_in::<i8>(prev, old, new, next, cache);
        }
    }

    #[inline]
    fn update_in<T: Lane>(
        &self,
        prev: &Accumulator,
        old: &Board,
        new: &Board,
        next: &mut Accumulator,
        cache: &mut RefreshCache,
    ) {
        let (h, stride) = (self.hidden, self.stride());
        if next.0.len() != 2 * stride {
            next.0 = Aligned::zeros(2 * stride);
        }
        if !self.big.is_empty() {
            return self.update_big(prev, old, new, next, cache);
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
            let from = &prev.0[view.idx() * stride..][..stride];
            let to = &mut next.0[view.idx() * stride..][..stride];
            let (mirror, base) = (mirrored(new, view), self.base(new, view));
            // A king move into another bucket or half of the board changes every feature.
            if mirror != mirrored(old, view) || base != self.base(old, view) {
                self.refresh_cached::<T>(new, view, to, cache);
                continue;
            }
            let (from, to) = (&T::of(from)[..h], &mut T::of_mut(to)[..h]);
            let row = |&(c, k, sq): &(Color, Kind, Square)| {
                &self.row::<T>(base + feature(view, mirror, c, k, sq))[..h]
            };
            match (&added[..n_add], &removed[..n_sub]) {
                ([a], [s]) => {
                    let (a, s) = (row(a), row(s));
                    for i in 0..h {
                        to[i] = from[i].plus(a[i]).minus(s[i]);
                    }
                }
                ([a], [s, t]) => {
                    let (a, s, t) = (row(a), row(s), row(t));
                    for i in 0..h {
                        to[i] = from[i].plus(a[i]).minus(s[i]).minus(t[i]);
                    }
                }
                (adds, subs) => {
                    to.copy_from_slice(from);
                    for p in adds {
                        to.iter_mut().zip(row(p)).for_each(|(x, w)| *x = x.plus(*w));
                    }
                    for p in subs {
                        to.iter_mut().zip(row(p)).for_each(|(x, w)| *x = x.minus(*w));
                    }
                }
            }
        }
    }

    pub fn evaluate(&self, acc: &Accumulator, board: &Board) -> Eval {
        self.evaluate_with(acc, board, &mut TideCache::default())
    }

    /// What a v5 network says of sums kept elsewhere, for a side to move and its set of layers.
    pub(crate) fn judge(&self, acc: &Accumulator, stm: Color, stack: usize) -> Eval {
        let head = self.head.as_ref().expect("a v5 network");
        self.evaluate_nova(head, acc, stm, stack, None)
    }

    /// `evaluate`, with the slow network's earlier answers at hand.
    pub fn evaluate_with(&self, acc: &Accumulator, board: &Board, cache: &mut TideCache) -> Eval {
        if let Some(head) = &self.head {
            let tide = self.tide.as_ref().map(|t| t.settings(board, cache));
            let b =
                if self.big.is_empty() { nova_bucket(board) } else { crate::inputs::stack(board) };
            return self.evaluate_nova(head, acc, board.stm, b, tide);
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
        stm: Color,
        b: usize,
        tide: Option<Settings>,
    ) -> Eval {
        let h = self.hidden / self.panels;
        let half = h / 2;
        // Where the products within a side end and those across begin, in a half.
        let own = if self.clash == Clash::Half { half / 2 } else { half };
        let pool = self.pool;
        let p = self.clash.products(h) / pool;
        // L2's dual activation: clipped, and clipped squared.
        let l2 = head.l2;
        let (banks, size) = (l2 / L2 / self.panels, p * L2);
        let mut d = [0f32; 2 * MAX_L2];
        // Pairwise products, 0 to 127, stm side first.
        let mut prods = [0u8; PANEL_MAX];
        for panel in 0..self.panels {
            // The low (0) or high (1) half of a side's slice from its value `at` on, times that of
            // another (or the same) side.
            let multiply = |a: Color, b: Color, at: usize, out: &mut [u8]| {
                let (lo, hi, n) = (panel * h + at, panel * h + half + at, pool * out.len());
                if self.steps.is_empty() {
                    let side = |v: Color, at: usize| &acc.0[v.idx() * self.hidden + at..][..n];
                    return pair_products(side(a, lo), side(b, hi), out);
                }
                let sums = i8::of(&acc.0);
                let side = |v: Color, at: usize| {
                    (&sums[v.idx() * self.hidden + at..][..n], &self.steps[at..][..n])
                };
                if pool == POOL {
                    return pooled_products(side(a, lo), side(b, hi), out);
                }
                count_products(side(a, lo), side(b, hi), out)
            };
            let (half, own) = (half / pool, own / pool);
            for (i, view) in [stm, !stm].into_iter().enumerate() {
                if self.clash != Clash::None {
                    let first = if self.clash == Clash::Half { own } else { 0 };
                    multiply(view, view, 0, &mut prods[i * own..][..own]);
                    let out = &mut prods[2 * own + i * (half - first)..][..half - first];
                    multiply(view, !view, pool * first, out);
                    continue;
                }
                let out = &mut prods[i * half..][..half];
                match &tide {
                    Some(t) if !t.gates.is_empty() => {
                        let (lo, hi) = acc.0[view.idx() * h..][..h].split_at(half);
                        gated_products(lo, hi, &t.gates[view.idx() * half..][..half], out)
                    }
                    _ => multiply(view, view, 0, out),
                }
            }
            // The usual v5 shape: both sets of 16 neurons together, without the zeros.
            let together = (p == SMALL_PANEL && banks == 2 && !head.w2q.is_empty()).then(|| {
                let at = b * p * l2 + panel * banks * size;
                let (first, second) = head.w2q[at..][..2 * size].split_at(size);
                listed::sums(prods.first_chunk().unwrap(), [first, second])
            });
            for bank in panel * banks..(panel + 1) * banks {
                let at = b * p * l2 + bank * size;
                let y = match head.w2q.get(at..at + size) {
                    Some(_) if together.is_some() => together.unwrap()[bank % banks],
                    Some(w2q) => quads::sums(&prods[..p], w2q),
                    None => sparse_l2(&prods[..p], &head.w2[at..][..size]),
                };
                let b2 = &head.b2[b * l2 + bank * L2..][..L2];
                for k in 0..L2 {
                    let c = (y[k] as f32 * (1.0 / (QP * QB as f32)) + b2[k]).clamp(0.0, 1.0);
                    d[bank * L2 + k] = c;
                    d[l2 + bank * L2 + k] = c * c;
                }
            }
        }
        let d = &mut d[..2 * l2];
        if let Some(funnel) = &head.funnel {
            let (mid, low) = funnel.run(b, d);
            let n = L3 + MID + 2 * l2;
            let out = |o: usize| {
                let (wz, rest) = head.w4[(b * 2 + o) * n..][..n].split_at(L3);
                let (wm, wd) = rest.split_at(MID);
                let sum = dot(wz, &low) + dot(wm, &mid) + dot(wd, d) + head.b4[b * 2 + o];
                (sum * SCALE as f32).round() as i32
            };
            let score = out(0).clamp(-MAX_EVAL, MAX_EVAL);
            return Eval { score, uncertainty: out(1).clamp(0, 400) };
        }
        let scales = tide.and_then(|t| t.scales);
        if let Some(s) = scales {
            d.iter_mut().zip(s).for_each(|(d, s)| *d *= s);
        }
        let (w3, b3) = (&head.w3t[b * 2 * l2 * L3..][..2 * l2 * L3], &head.b3[b * L3..]);
        let mut z = match scales {
            None => dense(w3, b3, d),
            Some(s) => {
                let mut z = sums(w3, b3, d);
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
        for block in &head.blocks {
            block.apply(b, &mut z);
        }
        let n = L3 + 2 * l2;
        let out = |o: usize| {
            let row = &head.w4[(b * 2 + o) * n..][..n];
            let (wz, wd) = row.split_at(L3);
            let mut lanes = [0f32; 8];
            for (w, x) in [(wz, &z[..]), (wd, &d[..])] {
                for (w, x) in w.as_chunks::<8>().0.iter().zip(x.as_chunks::<8>().0) {
                    for i in 0..8 {
                        lanes[i] += w[i] * x[i];
                    }
                }
            }
            let s = lanes.iter().sum::<f32>() + head.b4[b * 2 + o];
            (s * SCALE as f32).round() as i32
        };
        Eval { score: out(0).clamp(-MAX_EVAL, MAX_EVAL), uncertainty: out(1).clamp(0, 400) }
    }
}

/// The sum of the products, in eight lanes; both lengths are multiples of eight.
#[inline]
fn dot(w: &[f32], x: &[f32]) -> f32 {
    let mut lanes = [0f32; 8];
    for (w, x) in w.as_chunks::<8>().0.iter().zip(x.as_chunks::<8>().0) {
        for i in 0..8 {
            lanes[i] = fused(lanes[i], w[i], x[i]);
        }
    }
    lanes.iter().sum()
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

/// Two sets of 16 neurons at once, from the groups of four products that are not all zero. About
/// 70% are, but a test for each costs more in wrong guesses than it saves, so the others are first
/// written down in a list, without a branch. Weights lie as `quads::arrange` leaves them.
mod listed {
    use super::{L2, SMALL_PANEL};

    /// For every pattern of eight bits, the places of those set.
    static PLACES: [[u16; 8]; 256] = {
        let mut table = [[0; 8]; 256];
        let mut i = 0;
        while i < 256 * 8 {
            let (pattern, bit) = (i / 8, i % 8);
            if pattern >> bit & 1 != 0 {
                table[pattern][(pattern & ((1 << bit) - 1)).count_ones() as usize] = bit as u16;
            }
            i += 1;
        }
        table
    };

    /// Writes the numbers of the groups with a product above zero into `list`; returns how many.
    #[inline(always)]
    fn groups(prods: &[u8; SMALL_PANEL], list: &mut [u16; SMALL_PANEL / 4 + 8]) -> usize {
        let mut n = 0;
        for (i, part) in prods.as_chunks::<32>().0.iter().enumerate() {
            #[cfg(target_arch = "aarch64")]
            // SAFETY: NEON is always present on aarch64, and a part is 32 bytes.
            let pattern = unsafe {
                use std::arch::aarch64::*;
                let bits = vld1q_u16([1, 2, 4, 8, 16, 32, 64, 128].as_ptr());
                let some = |at| {
                    let x = vreinterpretq_u32_u8(vld1q_u8(part.as_ptr().add(at)));
                    vmovn_u32(vtstq_u32(x, x))
                };
                vaddvq_u16(vandq_u16(vcombine_u16(some(0), some(16)), bits)) as usize
            };
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
            // SAFETY: the build has AVX2, and a part is 32 bytes. Products are at most 127, so a
            // group is above zero as one number.
            let pattern = unsafe {
                use std::arch::x86_64::*;
                let x = _mm256_loadu_si256(part.as_ptr().cast());
                let some = _mm256_cmpgt_epi32(x, _mm256_setzero_si256());
                _mm256_movemask_ps(_mm256_castsi256_ps(some)) as usize
            };
            #[cfg(not(any(
                target_arch = "aarch64",
                all(target_arch = "x86_64", target_feature = "avx2")
            )))]
            let pattern = {
                let some = |k: usize| part[4 * k..][..4].iter().any(|&x| x != 0);
                (0..8).fold(0, |bits, k| bits | (some(k) as usize) << k)
            };
            let to: &mut [u16; 8] = (&mut list[n..n + 8]).try_into().unwrap();
            for (to, place) in to.iter_mut().zip(PLACES[pattern]) {
                *to = 8 * i as u16 + place;
            }
            n += pattern.count_ones() as usize;
        }
        n
    }

    pub fn sums(prods: &[u8; SMALL_PANEL], w: [&[i8]; 2]) -> [[i32; L2]; 2] {
        let w: [&[[i8; 4 * L2]]; 2] = w.map(|w| &w.as_chunks().0[..SMALL_PANEL / 4]);
        let mut list = [0; SMALL_PANEL / 4 + 8];
        let n = groups(prods, &mut list);
        let list = &list[..n];
        let fours = prods.as_chunks::<4>().0;
        let mut y = [[0i32; L2]; 2];
        #[allow(clippy::needless_range_loop)]
        #[cfg(target_arch = "aarch64")]
        // SAFETY: NEON is always present, and only networks that `arrange` took (it looks for the
        // dot product) have weights here; the list holds groups below `SMALL_PANEL / 4`.
        unsafe {
            use std::arch::aarch64::*;
            let mut acc = [[[vdupq_n_s32(0); 4]; 2]; 2];
            let mut add = |turn: usize, g: u16| {
                let g = g as usize;
                let x = vdupq_n_s32(i32::from_le_bytes(*fours.get_unchecked(g)));
                for bank in 0..2 {
                    let w = w[bank].get_unchecked(g).as_ptr();
                    for k in 0..4 {
                        std::arch::asm!(".arch_extension dotprod", "sdot {0:v}.4s, {1:v}.16b, {2:v}.16b",
                            inout(vreg) acc[turn][bank][k], in(vreg) vld1q_s8(w.add(16 * k)), in(vreg) x,
                            options(pure, nomem, nostack));
                    }
                }
            };
            // Two sets of sums, so that no group waits for the one before.
            let (pairs, last) = list.as_chunks::<2>();
            for &[a, b] in pairs {
                add(0, a);
                add(1, b);
            }
            last.iter().for_each(|&g| add(0, g));
            for bank in 0..2 {
                for k in 0..4 {
                    let sum = vaddq_s32(acc[0][bank][k], acc[1][bank][k]);
                    vst1q_s32(y[bank].as_mut_ptr().add(4 * k), sum);
                }
            }
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        // SAFETY: the build has AVX2; the list holds groups below `SMALL_PANEL / 4`.
        unsafe {
            use std::arch::x86_64::*;
            let ones = _mm256_set1_epi16(1);
            let mut acc = [[_mm256_setzero_si256(); 2]; 2];
            for &g in list {
                let g = g as usize;
                let x = _mm256_set1_epi32(i32::from_le_bytes(*fours.get_unchecked(g)));
                for (acc, w) in acc.iter_mut().zip(w) {
                    let w = w.get_unchecked(g).as_ptr();
                    for (k, acc) in acc.iter_mut().enumerate() {
                        let pairs =
                            _mm256_maddubs_epi16(x, _mm256_loadu_si256(w.add(32 * k).cast()));
                        *acc = _mm256_add_epi32(*acc, _mm256_madd_epi16(pairs, ones));
                    }
                }
            }
            for (y, acc) in y.iter_mut().zip(acc) {
                for (k, acc) in acc.into_iter().enumerate() {
                    _mm256_storeu_si256(y.as_mut_ptr().add(8 * k).cast(), acc);
                }
            }
        }
        #[cfg(not(any(
            target_arch = "aarch64",
            all(target_arch = "x86_64", target_feature = "avx2")
        )))]
        for &g in list {
            for (y, w) in y.iter_mut().zip(w) {
                for (i, &w) in w[g as usize].iter().enumerate() {
                    y[i / 4] += w as i32 * fours[g as usize][i % 4] as i32;
                }
            }
        }
        y
    }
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

    /// Every group, zero or not. `listed` skips the zeros, for networks of v5's shape.
    #[cfg(target_arch = "aarch64")]
    #[inline]
    #[allow(clippy::needless_range_loop)]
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
        assert!(w.len() == prods.len() * L2 && prods.len() <= super::PANEL_MAX);
        if std::arch::is_x86_feature_detected!("avxvnni") {
            // SAFETY: the instruction was just found; the lengths were checked above.
            return unsafe { dot_sums(prods, w) };
        }
        let mut y = [0i32; L2];
        // SAFETY: the build has AVX2; each group's 64 weights lie inside `w`.
        unsafe {
            // No test for zeros: with a quarter of the products non-zero the processor cannot
            // guess it, and each wrong guess costs more than several groups' sums.
            let ones = _mm256_set1_epi16(1);
            let mut acc = [_mm256_setzero_si256(); 2];
            for (i, four) in prods.as_chunks::<4>().0.iter().enumerate() {
                let x = _mm256_set1_epi32(i32::from_le_bytes(*four));
                let w = w.as_ptr().add(i * 4 * L2);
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

    /// `sums` with the processor's dot product (Intel since 2021, AMD since Zen 5): one instruction for three.
    ///
    /// # Safety
    /// The processor has AVX-VNNI, `w` holds 16 weights for every product, and there are whole groups of four.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline]
    unsafe fn dot_sums(prods: &[u8], w: &[i8]) -> [i32; L2] {
        use std::arch::x86_64::*;
        /// Adds group `at`'s products times weights to `sum`.
        #[inline(always)]
        unsafe fn dot(sum: &mut [__m256i; 2], prods: *const u8, w: *const i8, at: usize) {
            // SAFETY: only reached from `dot_sums`, with a group inside both slices.
            unsafe {
                let x = _mm256_set1_epi32(prods.add(4 * at).cast::<i32>().read_unaligned());
                for (k, sum) in sum.iter_mut().enumerate() {
                    std::arch::asm!("{{vex}} vpdpbusd {0}, {1}, ymmword ptr [{2}]",
                        inout(ymm_reg) *sum, in(ymm_reg) x, in(reg) w.add(4 * L2 * at + 32 * k),
                        options(pure, readonly, nostack, preserves_flags));
                }
            }
        }
        let mut y = [0i32; L2];
        let (groups, p, q) = (prods.len() / 4, prods.as_ptr(), w.as_ptr());
        // SAFETY: as above; every group is below `groups`.
        unsafe {
            // Four sets of sums, so that no group waits for the one before.
            let [mut a, mut b, mut c, mut d] = [[_mm256_setzero_si256(); 2]; 4];
            for at in (0..groups / 4).map(|i| 4 * i) {
                dot(&mut a, p, q, at);
                dot(&mut b, p, q, at + 1);
                dot(&mut c, p, q, at + 2);
                dot(&mut d, p, q, at + 3);
            }
            for at in groups / 4 * 4..groups {
                dot(&mut a, p, q, at);
            }
            for k in 0..2 {
                let sum =
                    _mm256_add_epi32(_mm256_add_epi32(a[k], b[k]), _mm256_add_epi32(c[k], d[k]));
                _mm256_storeu_si256(y.as_mut_ptr().add(8 * k).cast(), sum);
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

/// `pair_products` from counts and each neuron's step: count times step is the value in QA units.
/// Counts below zero are off; a product of 255 or more saturates, which is the clamp.
#[inline]
fn count_products((lo, a): (&[i8], &[u8]), (hi, b): (&[i8], &[u8]), out: &mut [u8]) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is always present on aarch64; the slices have the same length, a multiple of 16.
    unsafe {
        use std::arch::aarch64::*;
        let n = out.len();
        assert!([lo.len(), hi.len(), a.len(), b.len()] == [n; 4] && n.is_multiple_of(16));
        let zero = vdupq_n_s8(0);
        for j in (0..n).step_by(16) {
            let f = |x: *const i8, step: *const u8| {
                let (x, step) = (vreinterpretq_u8_s8(vmaxq_s8(vld1q_s8(x), zero)), vld1q_u8(step));
                let low = vqmovn_u16(vmull_u8(vget_low_u8(x), vget_low_u8(step)));
                vqmovn_high_u16(low, vmull_high_u8(x, step))
            };
            let x = f(lo.as_ptr().add(j), a.as_ptr().add(j));
            let y = f(hi.as_ptr().add(j), b.as_ptr().add(j));
            let high = vuzp2q_u8(
                vreinterpretq_u8_u16(vmull_u8(vget_low_u8(x), vget_low_u8(y))),
                vreinterpretq_u8_u16(vmull_high_u8(x, y)),
            );
            vst1q_u8(out.as_mut_ptr().add(j), vshrq_n_u8::<1>(high));
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for (i, p) in out.iter_mut().enumerate() {
        let f = |x: i8, step: u8| (x.max(0) as u16 * step as u16).min(QA as u16);
        *p = ((f(lo[i], a[i]) * f(hi[i], b[i])) >> 9) as u8;
    }
}

/// Sums of four neighbouring products, as a value of 0 to 127 that saturates. The factors are counts
/// shifted left, 0 to 127, so four products fit the processor's dot product.
#[inline]
fn pooled_products((lo, a): (&[i8], &[u8]), (hi, b): (&[i8], &[u8]), out: &mut [u8]) {
    let n = POOL * out.len();
    assert!([lo.len(), hi.len(), a.len(), b.len()] == [n; 4] && n.is_multiple_of(64));
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        use std::arch::aarch64::*;
        // SAFETY: the instruction was just found; every access stays inside the checked lengths.
        unsafe {
            let (zero, top) = (vdupq_n_s8(0), vdupq_n_u8(127));
            // The shift saturates at 127, the clamp from above.
            let f = |x: *const i8, shift: *const u8| {
                let x = vqshlq_s8(vld1q_s8(x), vld1q_s8(shift.cast()));
                vreinterpretq_u8_s8(vmaxq_s8(x, zero))
            };
            for j in (0..n).step_by(64) {
                let four = |j: usize| {
                    let x = f(lo.as_ptr().add(j), a.as_ptr().add(j));
                    let y = f(hi.as_ptr().add(j), b.as_ptr().add(j));
                    let mut sum = vdupq_n_u32(0);
                    std::arch::asm!(".arch_extension dotprod", "udot {0:v}.4s, {1:v}.16b, {2:v}.16b",
                        inout(vreg) sum, in(vreg) x, in(vreg) y, options(pure, nomem, nostack));
                    vreinterpretq_u16_u32(sum)
                };
                // Four products are at most 64,516: the low halves of the sums hold them.
                let low = vqshrn_n_u16::<7>(vuzp1q_u16(four(j), four(j + 16)));
                let all = vqshrn_high_n_u16::<7>(low, vuzp1q_u16(four(j + 32), four(j + 48)));
                vst1q_u8(out.as_mut_ptr().add(j / POOL), vminq_u8(all, top));
            }
        }
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: the build has AVX2; every access stays inside the lengths checked above.
    unsafe {
        use std::arch::x86_64::*;
        let zero = _mm256_setzero_si256();
        let (top, ones) = (_mm256_set1_epi8(127), _mm256_set1_epi16(1));
        let powers = _mm256_broadcastsi128_si256(_mm_setr_epi8(
            1, 2, 4, 8, 16, 32, 64, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ));
        // There is no shift of bytes: multiply by the power of two in 16 bits, at most 127 * 64.
        let f = |x: *const i8, shift: *const u8| {
            let x = _mm256_max_epi8(_mm256_loadu_si256(x.cast()), zero);
            let m = _mm256_shuffle_epi8(powers, _mm256_loadu_si256(shift.cast()));
            let low =
                _mm256_maddubs_epi16(_mm256_unpacklo_epi8(x, zero), _mm256_unpacklo_epi8(m, zero));
            let high =
                _mm256_maddubs_epi16(_mm256_unpackhi_epi8(x, zero), _mm256_unpackhi_epi8(m, zero));
            _mm256_min_epu8(_mm256_packus_epi16(low, high), top)
        };
        let eight = |j: usize| {
            let x = f(lo.as_ptr().add(j), a.as_ptr().add(j));
            let y = f(hi.as_ptr().add(j), b.as_ptr().add(j));
            _mm256_madd_epi16(_mm256_maddubs_epi16(x, y), ones)
        };
        for j in (0..n).step_by(64) {
            let sums = _mm256_packus_epi32(eight(j), eight(j + 32));
            let sums = _mm256_srli_epi16::<7>(_mm256_permute4x64_epi64::<0xD8>(sums));
            let (low, high) = (_mm256_castsi256_si128(sums), _mm256_extracti128_si256::<1>(sums));
            let all = _mm_min_epu8(_mm_packus_epi16(low, high), _mm256_castsi256_si128(top));
            _mm_storeu_si128(out.as_mut_ptr().add(j / POOL).cast(), all);
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    for (i, p) in out.iter_mut().enumerate() {
        *p = pooled(POOL * i, (lo, a), (hi, b));
    }
}

/// One input of `pooled_products`, by the formula.
#[allow(dead_code)]
fn pooled(at: usize, (lo, a): (&[i8], &[u8]), (hi, b): (&[i8], &[u8])) -> u8 {
    let f = |x: i8, shift: u8| ((x.max(0) as u32) << shift).min(127);
    let sum: u32 = (at..at + POOL).map(|k| f(lo[k], a[k]) * f(hi[k], b[k])).sum();
    (sum >> 7).min(127) as u8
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
            big: Aligned::default(),
            shift: 0,
            hidden: 16,
            kings: KING_LAYOUT,
            feature_weights: v(FEATURES * king_buckets(&KING_LAYOUT) * 16, 40).into(),
            feature_biases: v(16, 40),
            output_weights: v(64 * BUCKETS, 60).into(),
            output_bytes: Vec::new(),
            output_biases: vec![100; 2 * BUCKETS],
            head: None,
            steps: Vec::new(),
            panels: 1,
            pool: 1,
            tide: None,
            clash: Clash::None,
        };
        net.output_bytes = as_bytes(&net.output_weights);
        net
    }

    /// Its small layers are those of a random Nova network, given twice.
    pub(crate) fn random_big(rows: usize, h: usize) -> Network {
        let mut rng = Rng(31);
        let bytes: Vec<u8> = (0..rows * h).map(|_| (rng.below(41) as i8 - 20) as u8).collect();
        let mut net = random_clash(0, Clash::None, h);
        let old = net.head.take().unwrap();
        let twice = |v: &[f32]| [v, v].concat();
        let parts = [&old.b2, &old.w3, &old.b3, &old.w4, &old.b4].map(|v| twice(v));
        let [b2, w3, b3, w4, b4] = parts;
        let w2 = [&old.w2[..], &old.w2[..]].concat();
        let none = [Vec::new(), Vec::new()];
        net.head = Some(Box::new(Head::new(w2, [b2, w3, b3], none, [w4, b4])));
        Network {
            shift: 3,
            big: packed(&bytes).into(),
            feature_weights: Aligned::default(),
            kings: FLAT,
            ..net
        }
    }

    #[test]
    fn big_files_round_trip_and_evaluate() {
        check_nova_file(random_big(crate::inputs::ROWS, TILE));
        check_nova_file(random_big(crate::inputs::WIDE, HALF_TILE * 3));
    }

    #[test]
    fn big_rows_follow_every_move() {
        follow_moves(random_big(crate::inputs::ROWS, TILE));
        follow_moves(random_big(crate::inputs::WIDE, HALF_TILE * 3));
    }

    #[test]
    fn rearranged_networks_score_alike() {
        let net = random_big(crate::inputs::ROWS, 1024);
        let boards: Vec<Board> = (0..40).map(crate::selfplay::book_opening).collect();
        let other = net.clone().arranged(&boards).unwrap();
        assert!(net.feature_biases != other.feature_biases);
        for b in &boards {
            assert_eq!(net.evaluate(&net.refresh(b), b), other.evaluate(&other.refresh(b), b));
        }
    }

    fn follow_moves(net: Network) {
        let mut rng = Rng(33);
        let mut cache = RefreshCache::default();
        for _ in 0..40 {
            let mut board = Board::startpos();
            let mut acc = net.refresh(&board);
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
                assert_eq!(acc, net.refresh(&board), "{}", board.fen());
            }
        }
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
        random_clash(l4, Clash::None, 32)
    }

    fn random_clash(l4: usize, clash: Clash, h: usize) -> Network {
        let mut rng = Rng(5);
        let mut i16s = |n: usize, m: usize| -> Vec<i16> {
            (0..n).map(|_| rng.below(2 * m) as i16 - m as i16 + m as i16 / 2).collect()
        };
        let fw = i16s(FEATURES * king_buckets(&NOVA_KINGS) * h, 60);
        let fb = i16s(h, 60);
        let mut rng = Rng(7);
        let mut f = |n: usize| -> Vec<f32> {
            (0..n).map(|_| rng.below(2000) as f32 / 1000.0 - 1.0).collect()
        };
        let nb = NOVA_BUCKETS;
        let w2 = f(nb * clash.products(h) * L2).iter().map(|x| (x * 100.0) as i8).collect();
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
            clash,
            steps: Vec::new(),
            panels: 1,
            pool: 1,
            big: Aligned::default(),
            shift: 0,
        }
    }

    #[test]
    fn nova_files_round_trip_and_evaluate() {
        for l4 in [0, L4] {
            check_nova_file(random_nova(l4));
        }
        for clash in [Clash::All, Clash::Half] {
            check_nova_file(random_clash(0, clash, 64));
        }
    }

    /// A network whose first layer counts in bytes, with weights of -3 to 3, in `panels` slices.
    fn random_count(h: usize, panels: usize, l2: usize, clash: Clash, pool: usize) -> Network {
        let mut rng = Rng(23);
        let mut counts = |n: usize, m: usize| -> Vec<u8> {
            (0..n).map(|_| (rng.below(2 * m + 1) as i32 - m as i32) as i8 as u8).collect()
        };
        let (weights, biases) = (counts(FEATURES * h, 3), counts(h, 31));
        let steps = (0..h).map(|_| if pool > 1 { rng.below(7) } else { 1 + rng.below(255) } as u8);
        let steps = steps.collect();
        let mut f = |n: usize| -> Vec<f32> {
            (0..n).map(|_| rng.below(2000) as f32 / 1000.0 - 1.0).collect()
        };
        let nb = NOVA_BUCKETS;
        let w2: Vec<f32> = f(nb * clash.products(h / panels) / pool * l2);
        let w2 = w2.iter().map(|x| (x * 9.0) as i8).collect();
        let first = [f(nb * l2), f(nb * L3 * 2 * l2), f(nb * L3)];
        let last = [f(nb * 2 * (L3 + 2 * l2)), f(nb * 2)];
        let mut head = Head::new(w2, first, [Vec::new(), Vec::new()], last);
        for _ in 0..2 {
            let weights = f(nb * 2 * L3 * L3).iter().map(|x| (x * 60.0) as i8).collect();
            head.blocks.push(Block::new(weights, f(nb * 2 * L3)));
        }
        Network {
            hidden: h,
            kings: FLAT,
            feature_weights: packed(&weights).into(),
            feature_biases: packed(&biases),
            head: Some(Box::new(head)),
            clash,
            steps,
            panels,
            pool,
            ..random_net()
        }
    }

    #[test]
    fn counting_files_round_trip_and_evaluate() {
        let shapes = [(64, 1, 16, 1), (256, 1, 32, 1), (256, 4, 64, 1), (320, 5, 80, 1)];
        for (h, panels, l2, pool) in shapes.into_iter().chain([(256, 1, 32, 4), (512, 2, 32, 4)]) {
            for clash in [Clash::None, Clash::All, Clash::Half] {
                let mut net = random_count(h, panels, l2, clash, pool);
                net.output_weights = Aligned::default();
                (net.output_biases, net.output_bytes) = (Vec::new(), Vec::new());
                check_nova_file(net);
            }
        }
    }

    /// A narrowing head: files, and the stages against the plain formula.
    #[test]
    fn funnel_heads_round_trip_and_match_the_formula() {
        let mut rng = Rng(37);
        let (h, l2, panels) = (512, 64, 2);
        let mut net = random_count(h, panels, l2, Clash::Half, POOL);
        net.output_weights = Aligned::default();
        (net.output_biases, net.output_bytes) = (Vec::new(), Vec::new());
        let mut layer = |inputs: usize, outputs: usize| {
            let mut f = |n: usize| -> Vec<f32> {
                (0..n).map(|_| rng.below(2000) as f32 / 1000.0 - 1.0).collect()
            };
            let weights = f(NOVA_BUCKETS * inputs * outputs);
            let weights: Vec<i8> = weights.iter().map(|x| (x * 30.0) as i8).collect();
            let quads = quads::arrange(&weights);
            Layer { inputs, outputs, weights, quads, biases: f(NOVA_BUCKETS * outputs) }
        };
        let upper = layer(2 * l2, MID);
        let mid = vec![layer(MID, 2 * MID), layer(MID, 2 * MID)];
        let lower = layer(MID, L3);
        let funnel = Funnel { upper, mid, lower, low: vec![layer(L3, 2 * L3)] };
        let head = net.head.as_mut().unwrap();
        head.blocks.clear();
        (head.w3, head.b3, head.w3t) = (Vec::new(), Vec::new(), Vec::new());
        let n = NOVA_BUCKETS * 2 * (L3 + MID + 2 * l2);
        head.w4 = (0..n).map(|i| (i * 7919 % 200) as f32 / 400.0 - 0.25).collect();
        head.funnel = Some(funnel.clone());
        check_nova_file(net);

        let plain = |l: &Layer, b: usize, x: &[f32]| -> Vec<f32> {
            let sum = |k: usize| -> f32 {
                let row = |j: usize| {
                    let at = ((b * l.outputs + k) / L2 * l.inputs + j) * L2 + k % L2;
                    l.weights[at] as f32 / QB as f32 * (x[j] * QP).floor() / QP
                };
                (0..l.inputs).map(row).sum::<f32>() + l.biases[b * l.outputs + k]
            };
            (0..l.outputs).map(sum).collect()
        };
        let clip = |v: Vec<f32>| v.iter().map(|x| x.clamp(0.0, 1.0)).collect::<Vec<f32>>();
        let gated = |l: &Layer, b: usize, z: &[f32]| {
            let y = plain(l, b, z);
            let n = z.len();
            clip((0..n).map(|k| z[k] + y[k].clamp(0.0, 1.0) * y[n + k]).collect())
        };
        for b in 0..NOVA_BUCKETS {
            let d: Vec<f32> = (0..2 * l2).map(|i| ((i * 31 + b) % 101) as f32 / 100.0).collect();
            let (mid, low) = funnel.run(b, &d);
            let mut z = clip(plain(&funnel.upper, b, &d));
            for l in &funnel.mid {
                z = gated(l, b, &z);
            }
            let mut y = clip(plain(&funnel.lower, b, &z));
            for l in &funnel.low {
                y = gated(l, b, &y);
            }
            let close = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 0.05);
            assert!(close(&mid, &z) && close(&low, &y));
        }
    }

    /// The fast sums of four products against the formula, with the extremes.
    #[test]
    fn pooled_products_match_the_formula() {
        let mut rng = Rng(31);
        let mut bytes = |odd: [u8; 2]| -> Vec<u8> {
            (0..256).map(|_| [odd[0], odd[1], rng.below(256) as u8][rng.below(3)]).collect()
        };
        for _ in 0..50 {
            let [lo, hi] = [(); 2].map(|()| bytes([127, 128]).iter().map(|&x| x as i8).collect());
            let (lo, hi): (Vec<i8>, Vec<i8>) = (lo, hi);
            let [a, b] = [(); 2].map(|()| bytes([0, 6]).iter().map(|x| x % 7).collect::<Vec<u8>>());
            let mut out = [0u8; 64];
            pooled_products((&lo, &a), (&hi, &b), &mut out);
            for (i, p) in out.into_iter().enumerate() {
                assert_eq!(p, pooled(POOL * i, (&lo, &a), (&hi, &b)));
            }
        }
    }

    /// Counts and steps must give what the same weights give as ordinary 16-bit numbers, along a
    /// game, updated move by move.
    #[test]
    fn counting_changes_nothing() {
        for clash in [Clash::None, Clash::All, Clash::Half] {
            let net = random_count(256, 1, 32, clash, 1);
            let wide = |v: &[i16]| -> Vec<i16> {
                let steps = net.steps.iter().cycle();
                i8::of(v).iter().zip(steps).map(|(&w, &step)| w as i16 * step as i16).collect()
            };
            let ordinary = Network {
                feature_weights: wide(&net.feature_weights).into(),
                feature_biases: wide(&net.feature_biases),
                steps: Vec::new(),
                ..net.clone()
            };
            let mut rng = Rng(29);
            let mut board = Board::from_fen(crate::board::START_FEN).unwrap();
            let (mut acc, mut cache) = (net.refresh(&board), RefreshCache::default());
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
                let slow = ordinary.evaluate(&ordinary.refresh(&board), &board);
                assert_eq!(net.evaluate(&acc, &board), slow);
            }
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
                let back: Vec<i8> = w2q.iter().rev().copied().collect();
                let both = listed::sums(prods.first_chunk().unwrap(), [&w2q, &back]);
                assert_eq!(both, [&w2q, &back].map(|w| quads::sums(&prods, w)));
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
                let plain = net.judge(
                    &acc,
                    board.stm,
                    if net.big.is_empty() {
                        nova_bucket(&board)
                    } else {
                        crate::inputs::stack(&board)
                    },
                );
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

    /// cargo test --release join_speed -- --ignored --nocapture
    #[test]
    #[ignore]
    fn join_speed() {
        let net = super::tests::random_big(crate::inputs::ROWS, 1024);
        let mut rng = Rng(5);
        let mut acc = vec![0i16; net.hidden];
        // Rows come from this many different ones: all in the nearest cache, or ever further off.
        for spread in [16, 200, 2_000, 10_000, 100_000] {
            let pool: Vec<u32> =
                (0..spread).map(|_| rng.below(crate::inputs::ROWS) as u32).collect();
            let turns = 40_000;
            let lists: Vec<[Rows; 2]> = (0..1_000)
                .map(|_| {
                    std::array::from_fn(|_| {
                        let mut rows = Rows::default();
                        (0..8).for_each(|_| rows.push(pool[rng.below(spread)]));
                        rows
                    })
                })
                .collect();
            let mut best = f64::MAX;
            for _ in 0..5 {
                let t = std::time::Instant::now();
                for i in 0..turns {
                    let [adds, subs] = &lists[i * 7 % 1_000];
                    let from = acc.clone();
                    net.join(&from, &mut acc, adds, subs);
                }
                best = best.min(t.elapsed().as_nanos() as f64 / turns as f64);
            }
            println!("16 rows of {spread:6} different: {best:5.0} ns a side ({})", acc[0]);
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
