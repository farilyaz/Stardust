//! The search-worthiness model: does this position hide something (a
//! sacrifice, a defence, a deep resource) that only a deep search finds?
//!
//! It is a small head on the evaluation network's own accumulator, so it reads
//! the same position features the evaluator does and costs one tiny layer.
//! Labels come from `gen-worth`: positions from self-play games are searched
//! deliberately deep from an empty table, and a position is *worthy* when that
//! deep score beats its static score by a clear margin. The search then never
//! prunes moves (quiet or losing captures) in a position the model calls
//! worthy. At the other end, a position it is very sure is *dead* (nothing a
//! deep search would find) is searched shallower, which is where the saved
//! nodes and the extra depth come from. The dead threshold is set strictly, so
//! almost no position with a hidden resource falls under it.
//!
//! Two shapes. Version 3 (the default) is a network of its own, about half the
//! evaluator's size: its own input layer (768 inputs per king bucket → 512 per
//! side, updated incrementally like the evaluator's), then 1024 → 32 → 32 → 1.
//! Its input layer starts as a copy of the evaluator's most important neurons
//! and is fine-tuned, so it learns its own patterns without needing millions
//! of labels. Versions 1 and 2 are a tiny head on the evaluator's accumulator.
//!
//! File v3: magic, u32 n, n bytes of an `SDNNUE03` input layer (its output
//! layer is unused), u32 L1, u32 L2, f32 threshold, f32 dead threshold, then
//! f32 w1 [L1][2H], b1 [L1], w2 [L2][L1], b2 [L2], w3 [L2], b3.
//! File v1/v2: magic, u32 H (network width), u32 K (hidden), f32 threshold,
//! (v2) f32 dead threshold, then f32 w1 [K][2H], b1 [K], w2 [K], b2.
//! Inputs are squared clipped accumulator values, side to move first.
use crate::board::Board;
use crate::nnue::{Accumulator, Network, QA};
use crate::search::{Limits, Searcher};
use crate::selfplay::random_opening;
use crate::train::{record, RECORD};
use crate::types::*;
use std::io::Write;
use std::sync::{Arc, Mutex};

pub const MAGIC: &[u8; 8] = b"SDWORTH3";
const MAGIC_V2: &[u8; 8] = b"SDWORTH2";
const MAGIC_V1: &[u8; 8] = b"SDWORTH1";
const MAX_LAYER: usize = 64;

/// The version 3 network: its own input layer and two hidden layers.
#[derive(Clone, Debug)]
pub struct Own {
    pub ft: Network,
    l1: usize,
    l2: usize,
    /// In memory [2H][L1], so each active input adds one row.
    w1: Vec<f32>,
    b1: Vec<f32>,
    /// In memory [L1][L2].
    w2: Vec<f32>,
    b2: Vec<f32>,
    w3: Vec<f32>,
    b3: f32,
}

/// What the model says about a position.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Verdict {
    /// A deep search may find much more here: prune nothing.
    Worthy,
    /// Very likely nothing hidden: search it shallower.
    Dead,
    Unsure,
}

#[derive(Clone, Debug)]
pub struct Worth {
    pub hidden: usize,
    pub k: usize,
    /// A position is worthy when its probability reaches this.
    pub threshold: f32,
    /// A position is dead below this (negative: never).
    pub dead: f32,
    /// Version 3: a network of its own. Versions 1 and 2 use the fields below.
    pub own: Option<Own>,
    /// In memory [2H][K], so each active input adds one row.
    w1: Vec<f32>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: f32,
}

impl Worth {
    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        if let Some(body) = data.strip_prefix(MAGIC.as_slice()) {
            return Self::own_from_bytes(body);
        }
        let (body, v2) = match data.strip_prefix(MAGIC_V2.as_slice()) {
            Some(b) => (b, true),
            None => {
                (data.strip_prefix(MAGIC_V1.as_slice()).ok_or("not a Stardust worth model")?, false)
            }
        };
        let head = if v2 { 16 } else { 12 };
        if body.len() < head {
            return Err("worth model too short".into());
        }
        let u = |i: usize| u32::from_le_bytes(body[i..i + 4].try_into().unwrap()) as usize;
        let g = |i: usize| f32::from_le_bytes(body[i..i + 4].try_into().unwrap());
        let (hidden, k, threshold) = (u(0), u(4), g(8));
        let dead = if v2 { g(12) } else { -1.0 };
        let f: Vec<f32> = body[head..]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes((&b[..]).try_into().unwrap()))
            .collect();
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
            dead,
            own: None,
            w1,
            b1: rest[..k].to_vec(),
            w2: rest[k..2 * k].to_vec(),
            b2: rest[2 * k],
        })
    }

    fn own_from_bytes(body: &[u8]) -> Result<Self, String> {
        let short = || "worth model too short".to_string();
        let u = |i: usize| -> Result<usize, String> {
            Ok(u32::from_le_bytes(body.get(i..i + 4).ok_or_else(short)?.try_into().unwrap())
                as usize)
        };
        let n = u(0)?;
        let ft = Network::from_bytes(body.get(4..4 + n).ok_or_else(short)?)?;
        let at = 4 + n;
        let (l1, l2) = (u(at)?, u(at + 4)?);
        let g = |i: usize| f32::from_le_bytes(body[i..i + 4].try_into().unwrap());
        let rest = body.get(at + 8..).ok_or_else(short)?;
        if rest.len() < 8 {
            return Err(short());
        }
        let (threshold, dead) = (g(at + 8), g(at + 12));
        let f: Vec<f32> = rest[8..]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes((&b[..]).try_into().unwrap()))
            .collect();
        let inputs = 2 * ft.hidden;
        let size = l1 * inputs + l1 + l2 * l1 + l2 + l2 + 1;
        if l1 == 0 || l2 == 0 || l1 > MAX_LAYER || l2 > MAX_LAYER || f.len() != size {
            return Err("worth model has the wrong size".into());
        }
        let mut w1 = vec![0.0; inputs * l1];
        for j in 0..l1 {
            for i in 0..inputs {
                w1[i * l1 + j] = f[j * inputs + i];
            }
        }
        let mut at = l1 * inputs;
        let b1 = f[at..at + l1].to_vec();
        at += l1;
        let mut w2 = vec![0.0; l1 * l2];
        for j in 0..l2 {
            for i in 0..l1 {
                w2[i * l2 + j] = f[at + j * l1 + i];
            }
        }
        at += l2 * l1;
        let b2 = f[at..at + l2].to_vec();
        at += l2;
        let w3 = f[at..at + l2].to_vec();
        let b3 = f[at + l2];
        Ok(Worth {
            hidden: ft.hidden,
            k: 0,
            threshold,
            dead,
            own: Some(Own { ft, l1, l2, w1, b1, w2, b2, w3, b3 }),
            w1: Vec::new(),
            b1: Vec::new(),
            w2: Vec::new(),
            b2: 0.0,
        })
    }

    pub fn load(path: &str) -> Result<Self, String> {
        Self::from_bytes(&std::fs::read(path).map_err(|e| format!("{path}: {e}"))?)
    }

    /// Probability that a deep search finds much more here than the static
    /// score. `acc` is the model's own accumulator for version 3, the
    /// evaluator's for versions 1 and 2.
    pub fn probability(&self, acc: &Accumulator, board: &Board) -> f32 {
        if let Some(own) = &self.own {
            return own.probability(acc, board);
        }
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

    /// The verdict from a probability.
    pub fn judge(&self, p: f32) -> Verdict {
        if p >= self.threshold {
            Verdict::Worthy
        } else if p < self.dead {
            Verdict::Dead
        } else {
            Verdict::Unsure
        }
    }

    pub fn verdict(&self, acc: &Accumulator, board: &Board) -> Verdict {
        self.judge(self.probability(acc, board))
    }
}

impl Own {
    fn probability(&self, acc: &Accumulator, board: &Board) -> f32 {
        let (h, l1, l2) = (self.ft.hidden, self.l1, self.l2);
        let mut a = [0f32; MAX_LAYER];
        a[..l1].copy_from_slice(&self.b1);
        for (side, view) in [board.stm, !board.stm].into_iter().enumerate() {
            for (i, &v) in acc.0[view.idx() * h..][..h].iter().enumerate() {
                if v > 0 {
                    let x = v.min(QA as i16) as f32 / QA as f32;
                    let x = x * x;
                    let row = &self.w1[(side * h + i) * l1..][..l1];
                    for (s, w) in a[..l1].iter_mut().zip(row) {
                        *s += x * w;
                    }
                }
            }
        }
        let mut b = [0f32; MAX_LAYER];
        b[..l2].copy_from_slice(&self.b2);
        for (i, &x) in a[..l1].iter().enumerate() {
            let x = x.max(0.0);
            if x > 0.0 {
                for (s, w) in b[..l2].iter_mut().zip(&self.w2[i * l2..][..l2]) {
                    *s += x * w;
                }
            }
        }
        let out = b[..l2].iter().zip(&self.w3).map(|(x, w)| x.max(0.0) * w).sum::<f32>() + self.b3;
        1.0 / (1.0 + (-out).exp())
    }
}

/// Labelled positions for the model, in the network's binary format: the deep
/// score goes in the score field, and the score of a short search of `shallow`
/// plies in bytes 29 and 30 (both for the side to move, centipawns), with
/// `shallow` in byte 31, so the trainer reads them with the same decoder. A
/// position is worth searching when the deep search finds what the short one
/// cannot: ordinary tactics the short search already sees do not count. (Byte
/// 31 is 0 in older files, which held the static score instead.) Positions come from fast self-play games; each is searched to
/// `depth` from an empty table, one position per thread at a time.
pub fn generate(
    out: &str,
    positions: usize,
    depth: i32,
    shallow: i32,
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
                            let limits = Limits { depth: Some(shallow), ..Default::default() };
                            let short = probe.search(&board, &[], limits, |_| {}).score;
                            probe.clear();
                            let limits = Limits { depth: Some(depth), ..Default::default() };
                            let deep = probe.search(&board, &[], limits, |_| {}).score;
                            let white = |s: i32| if board.stm == Color::White { s } else { -s };
                            if let Some(mut rec) =
                                record(&board, white(deep.clamp(-3000, 3000)), 0.5)
                            {
                                let s = (short.clamp(-3000, 3000) as i16).to_le_bytes();
                                rec[29..31].copy_from_slice(&s);
                                rec[31] = shallow as u8;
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
