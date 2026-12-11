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
//! Checks, check evasions and winning captures are never reduced further, and
//! any reduced move that beats alpha is searched again at full depth, so
//! tactics and defences are kept.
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

    /// The reduction for a move, given the usual one: less for likely moves,
    /// up to three plies more for moves the ranker is confident don't matter.
    /// With `log_depth`, the move costs -log2(p) plies: one for a coin flip,
    /// about five for a 1-in-30 move, and a fraction of one for forced moves,
    /// which the extra plies of the line then reach.
    pub fn reduce(&self, ctx: &Context, usual: i32) -> i32 {
        let p = self.importance(ctx);
        let protected = ctx.gives_check || ctx.in_check || (!ctx.quiet && ctx.good_see);
        if self.log_depth {
            // Training weights valuable moves MISS_WEIGHT times, which raises
            // the odds by that much; undo it to get a real probability.
            let p = p / (p + MISS_WEIGHT * (1.0 - p));
            let r = (-p.max(1e-4).log2()).round() as i32 - 1;
            return if protected { r.min(usual) } else { r };
        }
        usual
            + match p {
                _ if p >= 0.6 => -1,
                _ if protected => 0,
                _ if p < 0.03 => 3,
                _ if p < 0.1 => 2,
                _ if p < 0.25 => 1,
                _ => 0,
            }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn confidence_sets_the_reduction() {
        let mut w = vec![0.0; NET];
        let ctx = Context { depth: 8, index: 6, quiet: true, ..Default::default() };
        assert_eq!(Ranker::new(w.clone()).unwrap().reduce(&ctx, 2), 2); // p = 0.5
        w[NET - 1] = -5.0;
        let mut r = Ranker::new(w.clone()).unwrap();
        assert_eq!(r.reduce(&ctx, 2), 5);
        assert_eq!(r.reduce(&Context { gives_check: true, ..ctx }, 2), 2);
        r.log_depth = true; // p = 0.0067, 0.00084 calibrated: 10 plies, a reduction of 9
        assert_eq!(r.reduce(&ctx, 2), 9);
        assert_eq!(r.reduce(&Context { gives_check: true, ..ctx }, 2), 2);
        w[NET - 1] = 5.0;
        assert_eq!(Ranker::new(w).unwrap().reduce(&ctx, 2), 1);
        assert!(Ranker::new(vec![0.0; 3]).is_err());
    }
}
