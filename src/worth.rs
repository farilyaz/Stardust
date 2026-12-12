//! The search-worthiness model: does this position hide something (a
//! sacrifice, a defence, a deep resource) that only a deep search finds?
//!
//! It is a small head on the evaluation network's own accumulator, so it reads
//! the same position features the evaluator does and costs one tiny layer.
//! Labels come from `gen-worth`: positions from self-play games are searched
//! deliberately deep from an empty table, and a position is *worthy* when that
//! deep score beats its static score by a clear margin. The search then never
//! prunes moves (quiet or losing captures) in a position the model calls
//! worthy. It starts strict, vetoing only where it is confident, and can be
//! allowed to prune more elsewhere as it improves.
//!
//! File: magic, u32 H (network width), u32 K (hidden), f32 threshold, then f32
//! w1 [K][2H], b1 [K], w2 [K], b2. Inputs are the squared clipped accumulator
//! values, side to move first, as the network's own output layer sees them.
use crate::board::Board;
use crate::nnue::{Accumulator, QA};
use crate::search::{Limits, Searcher};
use crate::selfplay::random_opening;
use crate::train::{record, RECORD};
use crate::types::*;
use std::io::Write;
use std::sync::{Arc, Mutex};

pub const MAGIC: &[u8; 8] = b"SDWORTH1";

#[derive(Clone, Debug)]
pub struct Worth {
    pub hidden: usize,
    pub k: usize,
    /// A position is worthy when its probability reaches this.
    pub threshold: f32,
    /// In memory [2H][K], so each active input adds one row.
    w1: Vec<f32>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: f32,
}

impl Worth {
    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        let body = data.strip_prefix(MAGIC.as_slice()).ok_or("not a Stardust worth model")?;
        if body.len() < 12 {
            return Err("worth model too short".into());
        }
        let u = |i: usize| u32::from_le_bytes(body[i..i + 4].try_into().unwrap()) as usize;
        let (hidden, k) = (u(0), u(4));
        let threshold = f32::from_le_bytes(body[8..12].try_into().unwrap());
        let f: Vec<f32> =
            body[12..].chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        let n = 2 * hidden;
        if hidden == 0 || k == 0 || k > 64 || f.len() != k * n + 2 * k + 1 {
            return Err("worth model has the wrong size".into());
        }
        let mut w1 = vec![0.0; k * n];
        for j in 0..k {
            for i in 0..n {
                w1[i * k + j] = f[j * n + i];
            }
        }
        let rest = &f[k * n..];
        Ok(Worth {
            hidden,
            k,
            threshold,
            w1,
            b1: rest[..k].to_vec(),
            w2: rest[k..2 * k].to_vec(),
            b2: rest[2 * k],
        })
    }

    pub fn load(path: &str) -> Result<Self, String> {
        Self::from_bytes(&std::fs::read(path).map_err(|e| format!("{path}: {e}"))?)
    }

    /// Probability that a deep search finds much more here than the static score.
    pub fn probability(&self, acc: &Accumulator, board: &Board) -> f32 {
        let (h, k) = (self.hidden, self.k);
        let mut a = [0f32; 64];
        a[..k].copy_from_slice(&self.b1);
        for (side, view) in [board.stm, !board.stm].into_iter().enumerate() {
            for (i, &v) in acc.0[view.idx() * h..][..h].iter().enumerate() {
                if v > 0 {
                    let x = v.min(QA as i16) as f32 / QA as f32;
                    let row = &self.w1[(side * h + i) * k..][..k];
                    for (s, w) in a[..k].iter_mut().zip(row) {
                        *s += x * x * w;
                    }
                }
            }
        }
        let out = a[..k].iter().zip(&self.w2).map(|(x, w)| x.max(0.0) * w).sum::<f32>() + self.b2;
        1.0 / (1.0 + (-out).exp())
    }

    pub fn worthy(&self, acc: &Accumulator, board: &Board) -> bool {
        self.probability(acc, board) >= self.threshold
    }
}

/// Labelled positions for the model, in the network's binary format: the deep
/// score goes in the score field and the static score in bytes 29 and 30 (both
/// for the side to move, centipawns), so the trainer reads them with the same
/// decoder. Positions come from fast self-play games; each is searched to
/// `depth` from an empty table, one position per thread at a time.
pub fn generate(
    out: &str,
    positions: usize,
    depth: i32,
    seed: u64,
    threads: usize,
    evaluator: crate::eval::Evaluator,
) -> std::io::Result<()> {
    let file = Arc::new(Mutex::new(std::io::BufWriter::new(std::fs::File::create(out)?)));
    let done = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    std::thread::scope(|scope| {
        for t in 0..threads.max(1) {
            let (file, done, evaluator) = (file.clone(), done.clone(), evaluator.clone());
            scope.spawn(move || {
                let mut rng = Rng(seed.wrapping_mul(1_000_003) ^ ((t as u64 + 1) * 0x9E37_79B9));
                let mut player = Searcher::new(16, evaluator.clone());
                let mut probe = Searcher::new(64, evaluator.clone());
                let net = evaluator.network().cloned();
                use std::sync::atomic::Ordering::Relaxed;
                while done.load(Relaxed) < positions {
                    let mut board = random_opening(&mut rng, &mut player, 300);
                    for ply in 0..160 {
                        if done.load(Relaxed) >= positions
                            || board.legal_moves().is_empty()
                            || board.halfmove >= 100
                            || board.insufficient_material()
                        {
                            break;
                        }
                        if ply % 4 == 0 && !board.in_check() {
                            let stat = net
                                .as_ref()
                                .map_or(0, |n| n.evaluate(&n.refresh(&board), &board).score);
                            // Long decided positions teach little and cost a deep search.
                            if stat.abs() > 2000 && rng.below(8) != 0 {
                                let fast = Limits { nodes: Some(3000), ..Default::default() };
                                board.make_move(player.search(&board, &[], fast, |_| {}).best);
                                continue;
                            }
                            probe.clear();
                            let limits = Limits { depth: Some(depth), ..Default::default() };
                            let deep = probe.search(&board, &[], limits, |_| {}).score;
                            let white = |s: i32| if board.stm == Color::White { s } else { -s };
                            if let Some(mut rec) =
                                record(&board, white(deep.clamp(-3000, 3000)), 0.5)
                            {
                                let s = (stat.clamp(-3000, 3000) as i16).to_le_bytes();
                                rec[29..31].copy_from_slice(&s);
                                debug_assert_eq!(rec.len(), RECORD);
                                file.lock().unwrap().write_all(&rec).ok();
                                let n = done.fetch_add(1, Relaxed) + 1;
                                if n % 1000 == 0 {
                                    file.lock().unwrap().flush().ok();
                                    eprintln!("{n} positions");
                                }
                            }
                        }
                        let fast = Limits { nodes: Some(3000), ..Default::default() };
                        let best = player.search(&board, &[], fast, |_| {}).best;
                        board.make_move(best);
                    }
                }
            });
        }
    });
    let mut f = file.lock().unwrap();
    f.flush()
}
