//! Search controller: decides how far late moves are reduced, or skipped.
//!
//! The baseline is the usual depth/move-count formula. A trained controller
//! corrects it with a tiny network that predicts the chance that searching the
//! move to full depth would change the decision (raise alpha). Moves more
//! promising than usual for their depth and place in the list are searched
//! deeper, less promising ones shallower, and hopeless ones not at all. A
//! surprising result is always re-searched.
pub const INPUTS: usize = 14;
pub const HIDDEN: usize = 16;
pub const MAGIC: &[u8; 8] = b"SDCTRL02";
/// Below this depth a saved search is worth less than the network's cost.
pub const MIN_DEPTH: i32 = 3;
const NET: usize = INPUTS * HIDDEN + HIDDEN + HIDDEN + 1;
/// The usual log-odds for each depth and move-count bucket.
const DEPTHS: usize = 24;
const PLACES: usize = 10;
const WEIGHTS: usize = NET + DEPTHS * PLACES;
/// Plies of reduction per unit of log-odds away from the usual.
pub const STRENGTH: f32 = 0.35;
/// Moves with lower log-odds than this are skipped at low depth.
pub const SKIP: f32 = -7.0;
const SKIP_DEPTH: i32 = 7;

/// What the search knows about a move just before searching it.
#[derive(Clone, Copy, Debug, Default)]
pub struct Context {
    pub depth: i32,
    pub index: usize,
    pub pv: bool,
    pub cut_node: bool,
    pub improving: bool,
    pub quiet: bool,
    pub gives_check: bool,
    pub in_check: bool,
    pub killer: bool,
    pub tt_move: bool,
    pub tt_capture: bool,
    pub good_see: bool,
    pub history: i32,
    /// Static evaluation minus alpha.
    pub margin: i32,
    pub uncertainty: i32,
}

impl Context {
    pub fn features(&self) -> [f32; INPUTS] {
        let flag = |b: bool| b as u8 as f32;
        [
            self.depth as f32 / 16.0,
            (self.index as f32).max(1.0).ln() / 4.0,
            flag(self.pv),
            flag(self.cut_node),
            flag(self.improving),
            flag(self.quiet),
            flag(self.gives_check) - flag(self.in_check),
            flag(self.killer),
            flag(self.tt_move),
            flag(self.tt_capture),
            flag(self.good_see),
            self.history as f32 / 32_768.0,
            (self.margin as f32 / 400.0).clamp(-2.0, 2.0),
            self.uncertainty as f32 / 200.0,
        ]
    }

    /// Hand-written reduction, in plies.
    pub fn baseline(&self) -> f32 {
        let base = 0.6 + (self.depth as f32).ln() * (self.index as f32 + 1.0).ln() / 2.3;
        let mut r = base - self.history as f32 / 10_000.0;
        r += if self.cut_node { 0.8 } else { 0.0 };
        r -= if self.pv { 1.0 } else { 0.0 };
        r -= if self.improving { 0.5 } else { 0.0 };
        r -= if self.killer { 0.8 } else { 0.0 };
        r -= if self.gives_check || self.in_check { 0.8 } else { 0.0 };
        r
    }

    /// Where the usual log-odds for this kind of move are kept.
    pub fn usual_slot(&self) -> usize {
        let depth = (self.depth.max(0) as usize).min(DEPTHS - 1);
        let place = (2.0 * (self.index as f32 + 1.0).log2()) as usize;
        NET + depth * PLACES + place.saturating_sub(2).min(PLACES - 1)
    }
}

/// What to do with a late move.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Decision {
    Reduce(i32),
    Skip,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Controller {
    /// Hidden weights, hidden biases, output weights, output bias, then the
    /// usual log-odds by depth and move count.
    pub w: Vec<f32>,
}

impl Controller {
    pub fn new(w: Vec<f32>) -> Result<Self, String> {
        if w.len() != WEIGHTS || w.iter().any(|x| !x.is_finite()) {
            return Err("invalid controller weights".into());
        }
        Ok(Controller { w })
    }
    /// Size of the network alone.
    pub const fn weight_count() -> usize {
        NET
    }
    pub const fn table_size() -> usize {
        DEPTHS * PLACES
    }

    /// Log-odds that a full-depth search would raise alpha.
    pub fn logit(&self, x: &[f32; INPUTS]) -> f32 {
        let (hidden, rest) = self.w[..NET].split_at(INPUTS * HIDDEN);
        let (bias, out) = rest.split_at(HIDDEN);
        let mut sum = out[HIDDEN];
        for h in 0..HIDDEN {
            let row = &hidden[h * INPUTS..][..INPUTS];
            let a: f32 = row.iter().zip(x).map(|(w, x)| w * x).sum::<f32>() + bias[h];
            sum += a.max(0.0) * out[h];
        }
        sum
    }

    pub fn decide(&self, ctx: &Context) -> Decision {
        let z = self.logit(&ctx.features());
        let usual = self.w[ctx.usual_slot()];
        if z < SKIP && ctx.depth <= SKIP_DEPTH && !ctx.pv && !ctx.in_check {
            return Decision::Skip;
        }
        let change = (STRENGTH * (usual - z)).clamp(-2.0, 2.0);
        Decision::Reduce((ctx.baseline() + change) as i32)
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = MAGIC.to_vec();
        out.extend(self.w.iter().flat_map(|w| w.to_le_bytes()));
        out
    }
    pub fn load(path: &str) -> Result<Self, String> {
        let data = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        let body = data.strip_prefix(MAGIC.as_slice()).ok_or("not a Stardust controller")?;
        Controller::new(
            body.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect(),
        )
    }
}

/// A logged decision: what was known, and whether full depth raised alpha.
#[derive(Clone, Copy, Debug)]
pub struct Sample {
    pub features: [f32; INPUTS],
    pub slot: usize,
    pub changed: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unlikely_moves_are_reduced_more() {
        let mut w = vec![0.0; WEIGHTS];
        let ctx = Context { depth: 10, index: 10, ..Default::default() };
        let reduction = |w: &[f32]| match Controller::new(w.to_vec()).unwrap().decide(&ctx) {
            Decision::Reduce(r) => r,
            Decision::Skip => unreachable!(),
        };
        let usual = reduction(&w);
        assert_eq!(usual, ctx.baseline() as i32);
        w[NET - 1] = -5.0;
        assert!(reduction(&w) > usual);
        w[NET - 1] = 5.0;
        assert!(reduction(&w) < usual);
        assert!(Controller::new(vec![0.0; 3]).is_err());
    }

    #[test]
    fn hopeless_moves_are_skipped_only_at_low_depth() {
        let mut w = vec![0.0; WEIGHTS];
        w[NET - 1] = -20.0;
        let c = Controller::new(w).unwrap();
        let at = |depth| c.decide(&Context { depth, index: 10, ..Default::default() });
        assert_eq!(at(5), Decision::Skip);
        assert!(at(12) != Decision::Skip);
    }
}
