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
const NET: usize = (INPUTS + 1) * HIDDEN + HIDDEN + 1;

#[derive(Clone, Debug, PartialEq)]
pub struct Ranker {
    /// Hidden weights [HIDDEN][INPUTS], hidden biases, output weights, output bias.
    pub w: Vec<f32>,
}

impl Ranker {
    pub fn new(w: Vec<f32>) -> Result<Self, String> {
        if w.len() != NET || w.iter().any(|x| !x.is_finite()) {
            return Err("invalid ranker weights".into());
        }
        Ok(Ranker { w })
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

    /// Change to the usual reduction: less for likely moves, up to three plies
    /// more for moves the ranker is confident don't matter.
    pub fn adjust(&self, ctx: &Context) -> i32 {
        let p = self.importance(ctx);
        let protected = ctx.gives_check || ctx.in_check || (!ctx.quiet && ctx.good_see);
        match p {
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
        assert_eq!(Ranker::new(w.clone()).unwrap().adjust(&ctx), 0); // p = 0.5
        w[NET - 1] = -5.0;
        let r = Ranker::new(w.clone()).unwrap();
        assert_eq!(r.adjust(&ctx), 3);
        assert_eq!(r.adjust(&Context { gives_check: true, ..ctx }), 0);
        w[NET - 1] = 5.0;
        assert_eq!(Ranker::new(w).unwrap().adjust(&ctx), -1);
        assert!(Ranker::new(vec![0.0; 3]).is_err());
    }
}
