//! Efficiently updatable network: (768 -> H) x 2 perspectives -> 2 outputs.
//!
//! Output 0 is the score, output 1 the expected absolute error.
//! File layout (little endian): magic, u32 hidden size, i16 feature weights
//! [768][H], i16 feature biases [H], i16 output weights [2][2H], i32 output
//! biases [2].
use crate::board::Board;
use crate::eval::{Eval, MAX_EVAL};
use crate::types::*;

pub const MAGIC: &[u8; 8] = b"SDNNUE01";
pub const FEATURES: usize = 768;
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
    pub output_biases: [i32; 2],
}

/// Hidden layer values seen from White and from Black, stored back to back.
#[derive(Clone, Default, Debug, PartialEq)]
pub struct Accumulator(pub Vec<i16>);

pub fn feature(view: Color, c: Color, k: Kind, sq: Square) -> usize {
    let flip = if view == Color::White { 0 } else { 56 };
    (c != view) as usize * 384 + k.idx() * 64 + (sq.idx() ^ flip)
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
        let shorts = FEATURES * hidden + hidden + 4 * hidden;
        if data.len() != 12 + shorts * 2 + 8 {
            return Err("network file has the wrong length".into());
        }
        let mut w =
            data[12..12 + shorts * 2].chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]]));
        let mut take = |n: usize| w.by_ref().take(n).collect::<Vec<i16>>();
        let feature_weights = take(FEATURES * hidden);
        let feature_biases = take(hidden);
        let output_weights = take(4 * hidden);
        let tail = &data[data.len() - 8..];
        let bias = |i: usize| i32::from_le_bytes(tail[i..i + 4].try_into().unwrap());
        Ok(Network {
            hidden,
            feature_weights,
            feature_biases,
            output_weights,
            output_biases: [bias(0), bias(4)],
        })
    }

    pub fn load(path: &str) -> Result<Self, String> {
        Self::from_bytes(&std::fs::read(path).map_err(|e| format!("{path}: {e}"))?)
    }

    fn apply(&self, acc: &mut [i16], view: Color, c: Color, k: Kind, sq: Square, add: bool) {
        let f = feature(view, c, k, sq) * self.hidden;
        let half = &mut acc[view.idx() * self.hidden..][..self.hidden];
        for (a, w) in half.iter_mut().zip(&self.feature_weights[f..f + self.hidden]) {
            *a = if add { a.wrapping_add(*w) } else { a.wrapping_sub(*w) };
        }
    }

    pub fn refresh(&self, board: &Board) -> Accumulator {
        let mut acc = Accumulator([&self.feature_biases[..], &self.feature_biases].concat());
        for sq in Squares(board.occ()) {
            if let Some((c, k)) = board.piece_at(sq) {
                for view in Color::ALL {
                    self.apply(&mut acc.0, view, c, k, sq, true);
                }
            }
        }
        acc
    }

    /// Updates `next` from the accumulator of the previous position.
    pub fn update(&self, prev: &Accumulator, old: &Board, new: &Board, next: &mut Accumulator) {
        next.0.clone_from(&prev.0);
        for c in Color::ALL {
            let changed = old.color(c) ^ new.color(c);
            if changed == 0 {
                continue;
            }
            for k in Kind::ALL {
                for sq in Squares(old.bb(c, k) ^ new.bb(c, k)) {
                    let add = new.bb(c, k) & sq.bb() != 0;
                    for view in Color::ALL {
                        self.apply(&mut next.0, view, c, k, sq, add);
                    }
                }
            }
        }
    }

    pub fn evaluate(&self, acc: &Accumulator, stm: Color) -> Eval {
        let h = self.hidden;
        let mut sums = [0i64; 2];
        for (out, sum) in sums.iter_mut().enumerate() {
            for (i, view) in [stm, !stm].into_iter().enumerate() {
                let weights = &self.output_weights[(out * 2 + i) * h..][..h];
                let values = &acc.0[view.idx() * h..][..h];
                for (a, w) in values.iter().zip(weights) {
                    let v = (*a as i32).clamp(0, QA);
                    *sum += (v * v * *w as i32) as i64;
                }
            }
        }
        let out = |i: usize| {
            let x = sums[i] / QA as i64 + self.output_biases[i] as i64;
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
            output_weights: v(64, 60),
            output_biases: [100, 50],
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
