//! Move ranker: a tiny network, shared by every move, that predicts whether a
//! late move is still worth a real search, and so how much less depth it gets.
//!
//! Each move is scored on its own from what the search knows about it (the
//! controller's `Context`), so nodes with any number of moves cost one small
//! evaluation per move. Labels come from deeper reference searches of the same
//! move: a move is valuable if, searched two plies deeper, it comes within
//! `MARGIN` of alpha. Missing a valuable move is penalised far more than
//! searching a useless one (see `kaggle/train_ranker.py`).
//!
//! For each move it picks the cheapest of: one ply deeper, the usual depth,
//! one to three plies shallower, or skipping the move, by expected cost (see
//! `decide`). Checks, check evasions and winning captures are never reduced
//! further or skipped, and any reduced move that beats alpha is searched again
//! at full depth, so tactics and defences are kept.
use crate::controller::{Context, INPUTS};

pub const HIDDEN: usize = 16;
pub const MAGIC: &[u8; 8] = b"SDRANK01";
/// Nodes shallower than this use the usual reduction alone.
pub const MIN_DEPTH: i32 = 4;
/// Centipawns below alpha that still count as a valuable move.
pub const MARGIN: i32 = 25;
/// Plies deeper than the real search that the reference search goes.
pub const DEEPER: i32 = 2;
/// `train_ranker.py --miss`: how much more a missed valuable move costs.
pub const MISS_WEIGHT: f32 = 8.0;
/// How many searches of this move a missed valuable move is worth.
pub const MISS_COST: f32 = 60.0;
/// Share of a miss that one ply beyond the normal depth is taken to recover.
/// This and `MISS_COST` are starting points, to be tuned by matches.
pub const EXTENSION_GAIN: f32 = 0.3;
/// Work grows by about this much per ply of depth.
pub const BRANCHING: f32 = 1.6;
const NET: usize = (INPUTS + 1) * HIDDEN + HIDDEN + 1;

#[derive(Clone, Debug, PartialEq)]
pub struct Ranker {
    /// Hidden weights [HIDDEN][INPUTS], hidden biases, output weights, output bias.
    pub w: Vec<f32>,
    /// Probability depth: a move costs -log2(p) plies instead of one, as in
    /// realization probability search (Tsuruoka et al., 2002, for shogi).
    pub log_depth: bool,
}

impl Ranker {
    pub fn new(w: Vec<f32>) -> Result<Self, String> {
        if w.len() != NET || w.iter().any(|x| !x.is_finite()) {
            return Err("invalid ranker weights".into());
        }
        Ok(Ranker { w, log_depth: false })
    }

    pub fn load(path: &str) -> Result<Self, String> {
        let data = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        let body = data.strip_prefix(MAGIC.as_slice()).ok_or("not a Stardust ranker")?;
        Ranker::new(
            body.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect(),
        )
    }

    /// Probability that the move is valuable.
    pub fn importance(&self, ctx: &Context) -> f32 {
        let x = ctx.features();
        let (rows, rest) = self.w.split_at(INPUTS * HIDDEN);
        let mut out = rest[2 * HIDDEN];
        for h in 0..HIDDEN {
            let sum: f32 = rows[h * INPUTS..][..INPUTS].iter().zip(&x).map(|(w, x)| w * x).sum();
            out += (sum + rest[h]).max(0.0) * rest[HIDDEN + h];
        }
        1.0 / (1.0 + (-out).exp())
    }

    /// Probability that the move is valuable, with the training weight undone:
    /// training counts valuable moves MISS_WEIGHT times, which raises the odds
    /// by that much.
    pub fn probability(&self, ctx: &Context) -> f32 {
        let p = self.importance(ctx);
        p / (p + MISS_WEIGHT * (1.0 - p))
    }

    /// What to do with a move, given the usual reduction: `Some(r)` searches it
    /// `r` plies shallower than normal (-1 is one ply deeper), `None` skips it.
    ///
    /// Each choice is priced in units of the usual search's work. One ply less
    /// divides the work by about `BRANCHING`; a reduced search misses a valuable
    /// move with a chance that grows with the reduction (a fail-high is caught
    /// by the full-depth re-search, but not every valuable move fails high);
    /// skipping always misses it; one ply more costs `BRANCHING` times the work
    /// and finds a little more. A miss costs `MISS_COST` searches, times the
    /// chance p that the move is valuable. The cheapest choice wins.
    ///
    /// With `log_depth`, the move instead costs -log2(p) plies: one for a coin
    /// flip, about five for a 1-in-30 move, a fraction of one for forced moves.
    pub fn decide(&self, ctx: &Context, usual: i32) -> Option<i32> {
        let p = self.probability(ctx);
        let protected = ctx.gives_check || ctx.in_check || (!ctx.quiet && ctx.good_see);
        if self.log_depth {
            let r = (-p.max(1e-4).log2()).round() as i32 - 1;
            return Some(if protected { r.min(usual) } else { r });
        }
        let usual = usual.max(0);
        let cost = |extra: i32| -> f32 {
            let r = usual + extra;
            let miss = if r < 0 { -EXTENSION_GAIN } else { 1.0 - 0.85f32.powi(r) };
            BRANCHING.powi(-extra) + MISS_COST * p * miss
        };
        let mut best = (cost(0), Some(usual));
        for extra in [-3, -2, -1, 1, 2, 3] {
            if usual + extra < -1 || protected && extra > 0 {
                continue;
            }
            if cost(extra) < best.0 {
                best = (cost(extra), Some(usual + extra));
            }
        }
        // Skipping saves the whole search but always misses a valuable move.
        if !protected && MISS_COST * p < best.0 {
            return None;
        }
        best.1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decisions_follow_the_probability() {
        let mut w = vec![0.0; NET];
        let ctx = Context { depth: 8, index: 6, quiet: true, ..Default::default() };
        let check = Context { gives_check: true, ..ctx };
        let mut with = |bias: f32| {
            w[NET - 1] = bias;
            Ranker::new(w.clone()).unwrap()
        };
        // Likely: one ply deeper than normal. Unlikely: reduced further.
        // Hopeless: skipped, but a check never is.
        assert_eq!(with(8.0).decide(&ctx, 2), Some(-1));
        assert_eq!(with(-1.5).decide(&ctx, 2), Some(5));
        assert_eq!(with(-9.0).decide(&ctx, 2), None);
        assert_eq!(with(-9.0).decide(&check, 2), Some(2));
        let mut r = with(-5.0);
        r.log_depth = true; // p = 0.00084 calibrated: 10 plies, a reduction of 9
        assert_eq!(r.decide(&ctx, 2), Some(9));
        assert_eq!(r.decide(&check, 2), Some(2));
        assert!(Ranker::new(vec![0.0; 3]).is_err());
    }
}
