//! Mentor: a small transformer that knows far more about a position than the
//! network the search uses, and costs thousands of times as much. The search asks
//! it at a few important nodes and carries its opinion down to the nodes below
//! (MENTOR.md on branch `lab`).
//!
//! One token per piece, from the side to move's view; attention with a learned
//! bias for "attacks" and "is attacked by"; the mean of the tokens gives the score
//! and its expected error. Must match `Transformer` in lab/lab.py.
use crate::attacks;
use crate::board::Board;
use crate::nnue::{feature, mirrored, SCALE};
use crate::types::*;

pub const MAGIC: &[u8; 8] = b"SDMENT01";
const PIECES: usize = 32;

/// Outputs worked out together: few enough that their sums stay in registers.
const WIDE: usize = 16;

/// `y[t] = x[t] * weights + bias` for each token. The weights are kept in panels of
/// `WIDE` outputs, a row for each input, so a panel stays in the fastest cache while
/// every token goes through it.
struct Linear {
    inputs: usize,
    outputs: usize,
    panels: Vec<[f32; WIDE]>,
    bias: Vec<f32>,
}

struct Norm {
    scale: Vec<f32>,
    shift: Vec<f32>,
}

struct Block {
    norm: [Norm; 2],
    qkv: Linear,
    out: Linear,
    /// For each head: what "I attack it" and "it attacks me" add to the attention.
    seen: Vec<[f32; 2]>,
    up: Linear,
    down: Linear,
}

pub struct Mentor {
    pub dim: usize,
    heads: usize,
    embed: Vec<f32>,
    blocks: Vec<Block>,
    norm: Norm,
    head: Linear,
}

/// One multiply-add, fused where the processor does that in one instruction.
#[inline(always)]
fn fma(a: f32, b: f32, c: f32) -> f32 {
    if cfg!(any(target_arch = "aarch64", target_feature = "fma")) {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

/// `WIDE` running sums in the processor's vector registers. The compiler does not keep
/// them there by itself, which makes the whole network several times slower.
#[cfg(target_arch = "aarch64")]
mod lanes {
    use super::WIDE;
    use std::arch::aarch64::*;
    pub type Sums = [float32x4_t; WIDE / 4];

    #[inline(always)]
    pub fn load(from: &[f32; WIDE]) -> Sums {
        // SAFETY: NEON is always present on aarch64, and the four loads stay in the array.
        unsafe { std::array::from_fn(|i| vld1q_f32(from.as_ptr().add(4 * i))) }
    }
    #[inline(always)]
    pub fn add(sums: &mut Sums, x: f32, row: &[f32; WIDE]) {
        let row = load(row);
        for (s, w) in sums.iter_mut().zip(row) {
            // SAFETY: as above.
            *s = unsafe { vfmaq_n_f32(*s, w, x) };
        }
    }
}
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
mod lanes {
    use super::WIDE;
    use std::arch::x86_64::*;
    pub type Sums = [__m256; WIDE / 8];

    #[inline(always)]
    pub fn load(from: &[f32; WIDE]) -> Sums {
        // SAFETY: this build may use AVX2, and the two loads stay in the array.
        unsafe { std::array::from_fn(|i| _mm256_loadu_ps(from.as_ptr().add(8 * i))) }
    }
    #[inline(always)]
    pub fn add(sums: &mut Sums, x: f32, row: &[f32; WIDE]) {
        let row = load(row);
        for (s, w) in sums.iter_mut().zip(row) {
            // SAFETY: this build may use FMA.
            *s = unsafe { _mm256_fmadd_ps(_mm256_set1_ps(x), w, *s) };
        }
    }
}
#[cfg(not(any(
    target_arch = "aarch64",
    all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")
)))]
mod lanes {
    use super::WIDE;
    pub type Sums = [f32; WIDE];

    #[inline(always)]
    pub fn load(from: &[f32; WIDE]) -> Sums {
        *from
    }
    #[inline(always)]
    pub fn add(sums: &mut Sums, x: f32, row: &[f32; WIDE]) {
        sums.iter_mut().zip(row).for_each(|(s, w)| *s += x * w);
    }
}

/// One panel's outputs for `T` tokens.
#[inline(always)]
fn panel<const T: usize>(
    x: [&[f32]; T],
    rows: &[[f32; WIDE]],
    bias: &[f32; WIDE],
) -> [[f32; WIDE]; T] {
    let mut sums = [lanes::load(bias); T];
    let x = x.map(|x| &x[..rows.len()]);
    for (j, row) in rows.iter().enumerate() {
        for (s, x) in sums.iter_mut().zip(x) {
            lanes::add(s, x[j], row);
        }
    }
    // SAFETY: vector registers of floats are as good as an array of floats of that size.
    sums.map(|s| unsafe { std::mem::transmute::<lanes::Sums, [f32; WIDE]>(s) })
}

impl Linear {
    /// From weights with a row for each output, as PyTorch keeps them.
    fn new(rows: &[f32], bias: Vec<f32>) -> Self {
        let (outputs, inputs) = (bias.len(), rows.len() / bias.len());
        let mut panels = vec![[0.0; WIDE]; outputs.div_ceil(WIDE) * inputs];
        for (o, row) in rows.chunks_exact(inputs).enumerate() {
            for (j, w) in row.iter().enumerate() {
                panels[o / WIDE * inputs + j][o % WIDE] = *w;
            }
        }
        Linear { inputs, outputs, panels, bias }
    }

    fn run(&self, x: &[f32], tokens: usize) -> Vec<f32> {
        let mut out = vec![0f32; tokens * self.outputs];
        let token = |t: usize| &x[t * self.inputs..][..self.inputs];
        for (p, rows) in self.panels.chunks_exact(self.inputs).enumerate() {
            let from = p * WIDE;
            let n = WIDE.min(self.outputs - from);
            let mut bias = [0f32; WIDE];
            bias[..n].copy_from_slice(&self.bias[from..][..n]);
            let mut keep = |t: usize, y: &[f32; WIDE]| {
                out[t * self.outputs + from..][..n].copy_from_slice(&y[..n]);
            };
            let mut t = 0;
            while t + 4 <= tokens {
                let y = panel([token(t), token(t + 1), token(t + 2), token(t + 3)], rows, &bias);
                y.iter().enumerate().for_each(|(i, y)| keep(t + i, y));
                t += 4;
            }
            for t in t..tokens {
                keep(t, &panel([token(t)], rows, &bias)[0]);
            }
        }
        out
    }
}

impl Norm {
    fn run(&self, x: &[f32]) -> Vec<f32> {
        let dim = self.scale.len();
        let mut out = x.to_vec();
        for token in out.chunks_exact_mut(dim) {
            let mean = sum(token.iter().copied()) / dim as f32;
            let var = sum(token.iter().map(|v| (v - mean) * (v - mean))) / dim as f32;
            let by = 1.0 / (var + 1e-5).sqrt();
            for ((v, s), b) in token.iter_mut().zip(&self.scale).zip(&self.shift) {
                *v = fma((*v - mean) * by, *s, *b);
            }
        }
        out
    }
}

/// A sum in eight lanes, which the compiler may then do eight at a time.
fn sum(values: impl Iterator<Item = f32>) -> f32 {
    let mut lanes = [0f32; 8];
    values.enumerate().for_each(|(i, v)| lanes[i % 8] += v);
    lanes.iter().sum()
}

/// e^x to about seven digits, without branches so that loops of it are vectorised.
#[inline(always)]
fn exp(x: f32) -> f32 {
    let x = x.clamp(-87.0, 87.0);
    let n = (x * std::f32::consts::LOG2_E + 12_582_912.0) - 12_582_912.0;
    let r = fma(n, 2.121_944_4e-4, fma(n, -0.693_359_4, x));
    let mut p = 1.0 / 720.0;
    for c in [1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0] {
        p = fma(p, r, c);
    }
    p * f32::from_bits(((n as i32 + 127) << 23) as u32)
}

/// The exact GELU, x times the normal distribution up to x (Abramowitz and Stegun 7.1.26).
#[inline(always)]
fn gelu(x: f32) -> f32 {
    let z = x.abs() * std::f32::consts::FRAC_1_SQRT_2;
    let t = 1.0 / fma(0.327_591_1, z, 1.0);
    let mut p = 1.061_405_4;
    for c in [-1.453_152, 1.421_413_7, -0.284_496_74, 0.254_829_6] {
        p = fma(p, t, c);
    }
    let tail = 0.5 * p * t * exp(-z * z);
    x * if x > 0.0 { 1.0 - tail } else { tail }
}

/// The pieces in order of squares, as features of the side to move, and for each
/// the pieces it attacks or defends.
fn tokens(board: &Board) -> ([usize; PIECES], [u32; PIECES], usize) {
    let (mut token, mut hits, mut n) = ([0; PIECES], [0; PIECES], 0);
    let (occ, mirror) = (board.occ(), mirrored(board, board.stm));
    for sq in Squares(occ) {
        let (c, k) = board.piece_at(sq).expect("a piece on every occupied square");
        token[n] = feature(board.stm, mirror, c, k, sq);
        let reach = if k == Kind::Pawn { attacks::pawn(c, sq) } else { attacks::piece(k, sq, occ) };
        for to in Squares(reach & occ) {
            hits[n] |= 1 << (occ & (to.bb() - 1)).count_ones();
        }
        n += 1;
    }
    (token, hits, n)
}

impl Block {
    fn run(&self, x: &mut [f32], hits: &[u32; PIECES], n: usize) {
        let (dim, heads) = (x.len() / n, self.seen.len());
        let size = dim / heads;
        let qkv = self.qkv.run(&self.norm[0].run(x), n);
        let part =
            |t: usize, which: usize, h: usize| &qkv[t * 3 * dim + which * dim + h * size..][..size];
        let mut mixed = vec![0f32; n * dim];
        let by = 1.0 / (size as f32).sqrt();
        let mut keys = vec![[0f32; PIECES]; size];
        for (h, bias) in self.seen.iter().enumerate() {
            for t in 0..n {
                keys.iter_mut().zip(part(t, 1, h)).for_each(|(row, k)| row[t] = k * by);
            }
            for i in 0..n {
                let mut a = [0f32; PIECES];
                for (row, q) in keys.iter().zip(part(i, 0, h)) {
                    a.iter_mut().zip(row).for_each(|(a, k)| *a = fma(*q, *k, *a));
                }
                for (j, a) in a[..n].iter_mut().enumerate() {
                    *a += bias[0] * (hits[i] >> j & 1) as f32 + bias[1] * (hits[j] >> i & 1) as f32;
                }
                let top = a[..n].iter().copied().fold(f32::MIN, f32::max);
                a.iter_mut().for_each(|a| *a = exp(*a - top));
                let by = 1.0 / a[..n].iter().sum::<f32>();
                let to = &mut mixed[i * dim + h * size..][..size];
                for (j, a) in a[..n].iter().enumerate() {
                    let a = a * by;
                    to.iter_mut().zip(part(j, 2, h)).for_each(|(y, v)| *y = fma(a, *v, *y));
                }
            }
        }
        x.iter_mut().zip(self.out.run(&mixed, n)).for_each(|(x, y)| *x += y);
        let mut wide = self.up.run(&self.norm[1].run(x), n);
        wide.iter_mut().for_each(|v| *v = gelu(*v));
        x.iter_mut().zip(self.down.run(&wide, n)).for_each(|(x, y)| *x += y);
    }
}

impl Mentor {
    /// The score for the side to move and its expected error, both in centipawns.
    pub fn evaluate(&self, board: &Board) -> (f32, f32) {
        let (token, hits, n) = tokens(board);
        let mut x = Vec::with_capacity(n * self.dim);
        for t in &token[..n] {
            x.extend_from_slice(&self.embed[t * self.dim..][..self.dim]);
        }
        for block in &self.blocks {
            block.run(&mut x, &hits, n);
        }
        let x = self.norm.run(&x);
        let mut mean = vec![0f32; self.dim];
        for token in x.chunks_exact(self.dim) {
            mean.iter_mut().zip(token).for_each(|(m, v)| *m += v / n as f32);
        }
        let out = self.head.run(&mean, 1);
        (out[0] * SCALE as f32, out[1] * SCALE as f32)
    }

    pub fn load(path: &str) -> Result<Self, String> {
        let data = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        Self::from_bytes(&data).map_err(|e| format!("{path}: {e}"))
    }

    /// Magic, then width, blocks and heads as 32-bit numbers, then every weight as a
    /// 32-bit float in the order below (lab/export_mentor.py writes it).
    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        if data.len() < 20 || &data[..8] != MAGIC || !data.len().is_multiple_of(4) {
            return Err("not a Mentor file".into());
        }
        let size = |i: usize| {
            u32::from_le_bytes(data[8 + 4 * i..][..4].try_into().expect("four bytes")) as usize
        };
        let (dim, blocks, heads) = (size(0), size(1), size(2));
        if !(16..=1024).contains(&dim)
            || !(1..=32).contains(&blocks)
            || heads == 0
            || !dim.is_multiple_of(heads)
        {
            return Err("a Mentor file with impossible sizes".into());
        }
        let count = FEATURES * dim
            + blocks * (4 * dim + 3 * dim * dim + dim * dim + dim + 2 * heads)
            + blocks * (2 * dim * dim + 2 * dim + 2 * dim * dim + dim)
            + 2 * dim
            + 2 * dim
            + 2;
        if data.len() != 20 + 4 * count {
            return Err("a Mentor file of the wrong length".into());
        }
        let (words, _) = data[20..].as_chunks::<4>();
        let mut words = words.iter().map(|b| f32::from_le_bytes(*b));
        let mut take = |n: usize| -> Vec<f32> { words.by_ref().take(n).collect() };
        let linear = |take: &mut dyn FnMut(usize) -> Vec<f32>, inputs, outputs, biased| {
            let rows = take(inputs * outputs);
            Linear::new(&rows, if biased { take(outputs) } else { vec![0.0; outputs] })
        };
        let norm = |take: &mut dyn FnMut(usize) -> Vec<f32>| {
            let scale = take(dim);
            Norm { scale, shift: take(dim) }
        };
        let embed = take(FEATURES * dim);
        let blocks = (0..blocks)
            .map(|_| {
                let first = norm(&mut take);
                let qkv = linear(&mut take, dim, 3 * dim, false);
                let out = linear(&mut take, dim, dim, true);
                let seen = take(2 * heads).as_chunks::<2>().0.to_vec();
                let second = norm(&mut take);
                let up = linear(&mut take, dim, 2 * dim, true);
                let down = linear(&mut take, 2 * dim, dim, true);
                Block { norm: [first, second], qkv, out, seen, up, down }
            })
            .collect();
        let norm = norm(&mut take);
        let head = linear(&mut take, dim, 2, true);
        Ok(Mentor { dim, heads, embed, blocks, norm, head })
    }

    /// A file of random weights, for tests and for timing a size before it is trained.
    pub fn random(dim: usize, blocks: usize, heads: usize) -> Vec<u8> {
        let mut out = MAGIC.to_vec();
        [dim, blocks, heads].iter().for_each(|&n| out.extend((n as u32).to_le_bytes()));
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut fill = |n: usize, mean: f32, spread: f32| {
            for _ in 0..n {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let v = (seed >> 40) as f32 / (1u64 << 23) as f32 - 1.0;
                out.extend((mean + v * spread).to_le_bytes());
            }
        };
        let w = 1.7 / (dim as f32).sqrt();
        fill(FEATURES * dim, 0.0, 0.2);
        for _ in 0..blocks {
            fill(dim, 1.0, 0.1);
            fill(dim, 0.0, 0.1);
            fill(4 * dim * dim, 0.0, w);
            fill(dim, 0.0, 0.1);
            fill(2 * heads, 0.0, 1.0);
            fill(dim, 1.0, 0.1);
            fill(dim, 0.0, 0.1);
            fill(2 * dim * dim, 0.0, w);
            fill(2 * dim, 0.0, 0.1);
            fill(2 * dim * dim, 0.0, w);
            fill(dim, 0.0, 0.1);
        }
        fill(dim, 1.0, 0.1);
        fill(dim, 0.0, 0.1);
        fill(2 * dim + 2, 0.0, w);
        out
    }

    /// Search nodes per question at which the questions take about a tenth of the time
    /// (measured on an M2: 0.45 ms a question at 128 wide with 4 blocks).
    pub fn every(&self) -> u64 {
        7_500 * (self.dim * self.dim * self.blocks.len()) as u64 / (128 * 128 * 4)
    }

    pub fn describe(&self) -> String {
        format!("{} wide, {} blocks, {} heads", self.dim, self.blocks.len(), self.heads)
    }
}

const FEATURES: usize = crate::nnue::FEATURES;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp_and_gelu_are_accurate() {
        for i in -4000..4000 {
            let x = i as f32 / 100.0;
            assert!((exp(x) / x.exp() - 1.0).abs() < 1e-6, "exp {x}");
        }
        // From math.erf in Python.
        for (x, y) in [(0.0, 0.0), (1.0, 0.841_344_7), (-1.0, -0.158_655_3), (2.5, 2.484_476)] {
            assert!((gelu(x) - y).abs() < 1e-5, "gelu {x} is {}", gelu(x));
        }
    }

    #[test]
    fn colours_and_sides_are_the_same_position() {
        let net = Mentor::from_bytes(&Mentor::random(32, 2, 4)).unwrap();
        let of = |fen: &str| net.evaluate(&Board::from_fen(fen).unwrap());
        let white = of("r2q1rk1/pp2bppp/2n1pn2/3p4/3P4/2N2N2/PP2BPPP/R1BQ1RK1 w - - 0 9");
        let black = of("r1bq1rk1/pp2bppp/2n2n2/3p4/3P4/2N1PN2/PP2BPPP/R2Q1RK1 b - - 0 9");
        assert!((white.0 - black.0).abs() < 0.05, "{white:?} {black:?}");
        let other = of("r2q1rk1/pp2bppp/2n1pn2/3p4/3P4/2N2N2/PP2BPPP/R1BQ1RK1 b - - 0 9");
        assert!((white.0 - other.0).abs() > 0.05);
    }

    #[test]
    fn bad_files_are_refused() {
        let good = Mentor::random(32, 1, 4);
        assert!(Mentor::from_bytes(&good).is_ok());
        assert!(Mentor::from_bytes(&good[..good.len() - 4]).is_err());
        assert!(Mentor::from_bytes(b"SDNNUE03").is_err());
    }
}
