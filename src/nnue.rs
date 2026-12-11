//! Efficiently updatable network: (768 x K -> H) x 2 perspectives -> 8 x 2 outputs.
//!
//! Each perspective is mirrored so its own king stands on files a to d, and
//! that king's square picks one of K sets of input weights (king buckets), so
//! the network can value pieces differently around a castled or a central king.
//! The output layer is chosen by the number of pieces left. Output 0 is the
//! score, output 1 the expected absolute error.
//!
//! File layout (little endian): magic, u32 hidden size, u8 king bucket for each
//! of the 32 king squares (rank by rank, files a to d, from that side's view),
//! i16 feature weights [768 K][H], i16 feature biases [H], i16 output weights
//! [8][2][2H], i32 output biases [8][2]. Older files without the king buckets
//! load as one bucket.
//!
//! Version 4 ("SDNNUE04") replaces the output layer with a small stack per
//! output bucket, 2H -> L1 -> L2 -> 2, in f32 after the i16 feature layer:
//! magic, u32 H, kings, u32 L1, u32 L2, feature weights and biases as above,
//! then f32 [8][L1][2H], [8][L1], [8][L2][L1], [8][L2], [8][2][L2], [8][2].
//! The stack is tiny next to the accumulator, so it costs little speed.
use crate::board::Board;
use crate::eval::{Eval, MAX_EVAL};
use crate::types::*;

pub const MAGIC: &[u8; 8] = b"SDNNUE03";
/// Files from before king buckets: the same, without the bucket table.
const MAGIC_V2: &[u8; 8] = b"SDNNUE02";
pub const MAGIC_V4: &[u8; 8] = b"SDNNUE04";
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
    pub output_weights: Vec<i16>,
    pub output_biases: Vec<i32>,
    /// Hidden layers of a version 4 network; empty output weights then.
    pub stack: Option<Stack>,
}

/// The layers after the accumulator, one set per output bucket.
#[derive(Clone, Debug, PartialEq)]
pub struct Stack {
    pub l1: usize,
    /// In memory [8][2H][L1], so each active input adds one row; the file
    /// stores [8][L1][2H], as the trainer does.
    pub l2: usize,
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub w2: Vec<f32>,
    pub b2: Vec<f32>,
    pub w3: Vec<f32>,
    pub b3: Vec<f32>,
}

/// Hidden layer values seen from White and from Black, stored back to back.
#[derive(Clone, Default, Debug, PartialEq)]
pub struct Accumulator(pub Vec<i16>);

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

pub fn bucket(board: &Board) -> usize {
    (board.occ().count_ones() as usize).saturating_sub(2).min(31) / 4
}

impl Network {
    pub fn to_bytes(&self) -> Vec<u8> {
        if let Some(s) = &self.stack {
            let mut out = MAGIC_V4.to_vec();
            out.extend((self.hidden as u32).to_le_bytes());
            out.extend(self.kings);
            out.extend((s.l1 as u32).to_le_bytes());
            out.extend((s.l2 as u32).to_le_bytes());
            for part in [&self.feature_weights, &self.feature_biases] {
                out.extend(part.iter().flat_map(|w| w.to_le_bytes()));
            }
            let w1 = transpose(&s.w1, BUCKETS, 2 * self.hidden, s.l1);
            for part in [&w1, &s.b1, &s.w2, &s.b2, &s.w3, &s.b3] {
                out.extend(part.iter().flat_map(|w| w.to_le_bytes()));
            }
            return out;
        }
        let mut out = MAGIC.to_vec();
        out.extend((self.hidden as u32).to_le_bytes());
        out.extend(self.kings);
        for part in [&self.feature_weights, &self.feature_biases, &self.output_weights] {
            out.extend(part.iter().flat_map(|w| w.to_le_bytes()));
        }
        out.extend(self.output_biases.iter().flat_map(|b| b.to_le_bytes()));
        out
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        if data.len() >= 8 && &data[..8] == MAGIC_V4 {
            return Self::from_v4(data);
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
        let mut w = data[..shorts * 2].chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]]));
        let mut take = |n: usize| w.by_ref().take(n).collect::<Vec<i16>>();
        let feature_weights = take(rows * hidden);
        let feature_biases = take(hidden);
        let output_weights = take(BUCKETS * 4 * hidden);
        // Larger weights would overflow the 16-bit products in `evaluate`.
        if output_weights.iter().any(|w| w.abs() > 127) {
            return Err("network output weights are out of range".into());
        }
        let output_biases = data[shorts * 2..]
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        Ok(Network {
            hidden,
            kings,
            feature_weights,
            feature_biases,
            output_weights,
            output_biases,
            stack: None,
        })
    }

    fn from_v4(data: &[u8]) -> Result<Self, String> {
        let wrong = || "network file has the wrong length".to_string();
        if data.len() < 52 {
            return Err(wrong());
        }
        let u = |i: usize| u32::from_le_bytes(data[i..i + 4].try_into().unwrap()) as usize;
        let (hidden, l1, l2) = (u(8), u(44), u(48));
        let kings: [u8; 32] = data[12..44].try_into().unwrap();
        if hidden == 0 || hidden > MAX_HIDDEN || l1 == 0 || l1 > 256 || l2 == 0 || l2 > 256 {
            return Err("unsupported layer sizes".into());
        }
        if king_buckets(&kings) > 32 {
            return Err("too many king buckets".into());
        }
        let rows = FEATURES * king_buckets(&kings);
        let shorts = rows * hidden + hidden;
        let sizes = [
            BUCKETS * l1 * 2 * hidden,
            BUCKETS * l1,
            BUCKETS * l2 * l1,
            BUCKETS * l2,
            BUCKETS * 2 * l2,
            BUCKETS * 2,
        ];
        if data.len() != 52 + shorts * 2 + sizes.iter().sum::<usize>() * 4 {
            return Err(wrong());
        }
        let mut w =
            data[52..52 + shorts * 2].chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]]));
        let feature_weights = w.by_ref().take(rows * hidden).collect();
        let feature_biases = w.collect();
        let mut f = data[52 + shorts * 2..]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()));
        let mut take = |n: usize| f.by_ref().take(n).collect::<Vec<f32>>();
        let stack = Stack {
            l1,
            l2,
            w1: transpose(&take(sizes[0]), BUCKETS, l1, 2 * hidden),
            b1: take(sizes[1]),
            w2: take(sizes[2]),
            b2: take(sizes[3]),
            w3: take(sizes[4]),
            b3: take(sizes[5]),
        };
        Ok(Network {
            hidden,
            kings,
            feature_weights,
            feature_biases,
            output_weights: Vec::new(),
            output_biases: Vec::new(),
            stack: Some(stack),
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
    }

    pub fn refresh(&self, board: &Board) -> Accumulator {
        let mut acc = vec![0; 2 * self.hidden];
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
        let (h, b) = (self.hidden, bucket(board));
        if let Some(s) = &self.stack {
            return s.evaluate(acc, board, h, b);
        }
        // Both outputs share the activations, so each is computed once.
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
        let out = |o: usize| {
            let x = sums[o] / QA as i64 + self.output_biases[b * 2 + o] as i64;
            (x * SCALE as i64 / (QA * QB) as i64) as i32
        };
        Eval { score: out(0).clamp(-MAX_EVAL, MAX_EVAL), uncertainty: out(1).clamp(0, 400) }
    }
}

/// [b][rows][cols] to [b][cols][rows].
fn transpose(w: &[f32], b: usize, rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0; w.len()];
    for (i, &x) in w.iter().enumerate().take(b * rows * cols) {
        let (k, r, c) = (i / (rows * cols), i / cols % rows, i % cols);
        out[(k * cols + c) * rows + r] = x;
    }
    out
}

impl Stack {
    fn evaluate(&self, acc: &Accumulator, board: &Board, h: usize, b: usize) -> Eval {
        let (n, l1, l2) = (2 * h, self.l1, self.l2);
        // Squared clipped ReLU, as in training, side to move first. Most inputs
        // are zero, so only active ones add their row of the first layer.
        let mut a = [0f32; 256];
        a[..l1].copy_from_slice(&self.b1[b * l1..][..l1]);
        let rows = &self.w1[b * n * l1..][..n * l1];
        for (i, view) in [board.stm, !board.stm].into_iter().enumerate() {
            for (k, &v) in acc.0[view.idx() * h..][..h].iter().enumerate() {
                if v > 0 {
                    let x = v.min(QA as i16) as f32 / QA as f32;
                    let x = x * x;
                    for (s, w) in a[..l1].iter_mut().zip(&rows[(i * h + k) * l1..][..l1]) {
                        *s += x * w;
                    }
                }
            }
        }
        let squash = |y: f32| y.clamp(0.0, 1.0) * y.clamp(0.0, 1.0);
        let mut c = [0f32; 256];
        for (j, row) in self.w2[b * l2 * l1..][..l2 * l1].chunks_exact(l1).enumerate() {
            let y = row.iter().zip(&a[..l1]).map(|(w, x)| w * squash(*x)).sum::<f32>();
            c[j] = squash(y + self.b2[b * l2 + j]);
        }
        let out = |o: usize| {
            let row = &self.w3[(b * 2 + o) * l2..][..l2];
            let y = row.iter().zip(&c[..l2]).map(|(w, x)| w * x).sum::<f32>() + self.b3[b * 2 + o];
            (y * SCALE as f32).round() as i32
        };
        Eval { score: out(0).clamp(-MAX_EVAL, MAX_EVAL), uncertainty: out(1).clamp(0, 400) }
    }
}

#[cfg(test)]
mod tests {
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
            output_weights: v(64 * BUCKETS, 60),
            output_biases: vec![100; 2 * BUCKETS],
            stack: None,
        }
    }

    #[test]
    fn stacked_network_round_trips_and_evaluates() {
        let mut net = random_net();
        let f = |n: usize| {
            (0..n).map(|i| ((i * 7919) % 200) as f32 / 1000.0 - 0.1).collect::<Vec<f32>>()
        };
        let (l1, l2) = (4, 8);
        net.stack = Some(Stack {
            l1,
            l2,
            w1: f(BUCKETS * l1 * 32),
            b1: f(BUCKETS * l1),
            w2: f(BUCKETS * l2 * l1),
            b2: f(BUCKETS * l2),
            w3: f(BUCKETS * 2 * l2),
            b3: f(BUCKETS * 2),
        });
        net.output_weights.clear();
        net.output_biases.clear();
        let back = Network::from_bytes(&net.to_bytes()).unwrap();
        assert_eq!(back, net);
        let board = Board::startpos();
        let e = back.evaluate(&back.refresh(&board), &board);
        assert!(e.score.abs() < MAX_EVAL && e.uncertainty >= 0);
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
