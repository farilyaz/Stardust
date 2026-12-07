//! Efficiently updatable network: (768 -> H) x 2 perspectives -> 8 x 2 outputs.
//!
//! Each perspective is mirrored so its own king stands on files a to d. The
//! output layer is chosen by the number of pieces left. Output 0 is the score,
//! output 1 the expected absolute error.
//! File layout (little endian): magic, u32 hidden size, i16 feature weights
//! [768][H], i16 feature biases [H], i16 output weights [8][2][2H], i32 output
//! biases [8][2].
use crate::board::Board;
use crate::eval::{Eval, MAX_EVAL};
use crate::types::*;

pub const MAGIC: &[u8; 8] = b"SDNNUE02";
pub const FEATURES: usize = 768;
pub const BUCKETS: usize = 8;
pub const QA: i32 = 255;
pub const QB: i32 = 64;
pub const SCALE: i32 = 400;
const MAX_HIDDEN: usize = 4096;

#[derive(Clone, Debug, PartialEq)]
pub struct Network {
    pub hidden: usize,
    pub feature_weights: Vec<i16>,
    pub feature_biases: Vec<i16>,
    pub output_weights: Vec<i16>,
    pub output_biases: Vec<i32>,
}

/// Hidden layer values seen from White and from Black, stored back to back.
#[derive(Clone, Default, Debug, PartialEq)]
pub struct Accumulator(pub Vec<i16>);

/// Is the view of this colour flipped left to right?
pub fn mirrored(board: &Board, view: Color) -> bool {
    board.king(view).file() >= 4
}

pub fn feature(view: Color, mirror: bool, c: Color, k: Kind, sq: Square) -> usize {
    let flip = if view == Color::White { 0 } else { 56 } ^ if mirror { 7 } else { 0 };
    (c != view) as usize * 384 + k.idx() * 64 + (sq.idx() ^ flip)
}

pub fn bucket(board: &Board) -> usize {
    (board.occ().count_ones() as usize).saturating_sub(2).min(31) / 4
}

impl Network {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = MAGIC.to_vec();
        out.extend((self.hidden as u32).to_le_bytes());
        for part in [&self.feature_weights, &self.feature_biases, &self.output_weights] {
            out.extend(part.iter().flat_map(|w| w.to_le_bytes()));
        }
        out.extend(self.output_biases.iter().flat_map(|b| b.to_le_bytes()));
        out
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        if data.len() < 12 || &data[..8] != MAGIC {
            return Err("not a Stardust network".into());
        }
        let hidden = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
        if hidden == 0 || hidden > MAX_HIDDEN {
            return Err("unsupported hidden size".into());
        }
        let shorts = FEATURES * hidden + hidden + BUCKETS * 4 * hidden;
        if data.len() != 12 + shorts * 2 + BUCKETS * 8 {
            return Err("network file has the wrong length".into());
        }
        let mut w =
            data[12..12 + shorts * 2].chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]]));
        let mut take = |n: usize| w.by_ref().take(n).collect::<Vec<i16>>();
        let feature_weights = take(FEATURES * hidden);
        let feature_biases = take(hidden);
        let output_weights = take(BUCKETS * 4 * hidden);
        // Larger weights would overflow the 16-bit products in `evaluate`.
        if output_weights.iter().any(|w| w.abs() > 127) {
            return Err("network output weights are out of range".into());
        }
        let output_biases = data[12 + shorts * 2..]
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        Ok(Network { hidden, feature_weights, feature_biases, output_weights, output_biases })
    }

    pub fn load(path: &str) -> Result<Self, String> {
        Self::from_bytes(&std::fs::read(path).map_err(|e| format!("{path}: {e}"))?)
    }

    fn row(&self, f: usize) -> &[i16] {
        &self.feature_weights[f * self.hidden..][..self.hidden]
    }

    fn refresh_view(&self, board: &Board, view: Color, acc: &mut [i16]) {
        acc.copy_from_slice(&self.feature_biases);
        let mirror = mirrored(board, view);
        for sq in Squares(board.occ()) {
            if let Some((c, k)) = board.piece_at(sq) {
                let row = self.row(feature(view, mirror, c, k, sq));
                acc.iter_mut().zip(row).for_each(|(a, w)| *a = a.wrapping_add(*w));
            }
        }
    }

    pub fn refresh(&self, board: &Board) -> Accumulator {
        let mut acc = vec![0; 2 * self.hidden];
        for (view, half) in Color::ALL.into_iter().zip(acc.chunks_exact_mut(self.hidden)) {
            self.refresh_view(board, view, half);
        }
        Accumulator(acc)
    }

    /// Updates `next` from the accumulator of the previous position.
    pub fn update(&self, prev: &Accumulator, old: &Board, new: &Board, next: &mut Accumulator) {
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
            let mirror = mirrored(new, view);
            if mirror != mirrored(old, view) {
                self.refresh_view(new, view, to);
                continue;
            }
            let row =
                |&(c, k, sq): &(Color, Kind, Square)| self.row(feature(view, mirror, c, k, sq));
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
            feature_weights: v(FEATURES * 16, 40),
            feature_biases: v(16, 40),
            output_weights: v(64 * BUCKETS, 60),
            output_biases: vec![100; 2 * BUCKETS],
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
            for _ in 0..200 {
                let moves = board.legal_moves();
                if moves.is_empty() {
                    break;
                }
                let old = board;
                board.make_move(moves[rng.below(moves.len())]);
                let mut next = Accumulator::default();
                net.update(&acc, &old, &board, &mut next);
                acc = next;
                assert_eq!(acc, net.refresh(&board));
            }
        }
    }
}
