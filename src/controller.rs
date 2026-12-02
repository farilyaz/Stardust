//! Search controller: decides how far late moves are reduced.
//!
//! The baseline is the usual depth/move-count formula. A trained controller
//! replaces it with a tiny network that predicts the chance that searching the
//! move to full depth would change the decision (raise alpha). Unlikely moves
//! are searched shallowly; a surprising result is always re-searched.
pub const INPUTS: usize = 14;
pub const HIDDEN: usize = 16;
pub const MAGIC: &[u8; 8] = b"SDCTRL01";
/// Below this depth a saved search is worth less than the network's cost.
pub const MIN_DEPTH: i32 = 4;
const WEIGHTS: usize = INPUTS * HIDDEN + HIDDEN + HIDDEN + 1;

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
    pub fn baseline(&self) -> i32 {
        let base = 0.6 + (self.depth as f32).ln() * (self.index as f32 + 1.0).ln() / 2.3;
        let mut r = base - self.history as f32 / 10_000.0;
        r += if self.cut_node { 0.8 } else { 0.0 };
        r -= if self.pv { 1.0 } else { 0.0 };
        r -= if self.improving { 0.5 } else { 0.0 };
        r -= if self.killer { 0.8 } else { 0.0 };
        r -= if self.gives_check || self.in_check { 0.8 } else { 0.0 };
        r as i32
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Controller {
    /// Hidden weights, hidden biases, output weights, output bias.
    pub w: Vec<f32>,
}

impl Controller {
    pub fn new(w: Vec<f32>) -> Result<Self, String> {
        if w.len() != WEIGHTS || w.iter().any(|x| !x.is_finite()) {
            return Err("invalid controller weights".into());
        }
        Ok(Controller { w })
    }
    pub const fn weight_count() -> usize {
        WEIGHTS
    }

    /// Log-odds that a full-depth search would raise alpha.
    pub fn logit(&self, x: &[f32; INPUTS]) -> f32 {
        let (hidden, rest) = self.w.split_at(INPUTS * HIDDEN);
        let (bias, out) = rest.split_at(HIDDEN);
        let mut sum = out[HIDDEN];
        for h in 0..HIDDEN {
            let row = &hidden[h * INPUTS..][..INPUTS];
            let a: f32 = row.iter().zip(x).map(|(w, x)| w * x).sum::<f32>() + bias[h];
            sum += a.max(0.0) * out[h];
        }
        sum
    }

    /// Reduction in plies: proportional to how surprising a success would be.
    pub fn reduction(&self, ctx: &Context) -> i32 {
        // ln(1 + e^-z) is -ln(probability).
        let surprise = (1.0 + (-self.logit(&ctx.features()).clamp(-12.0, 12.0)).exp()).ln();
        let r = surprise * (ctx.depth as f32).ln() / 3.2 - if ctx.pv { 0.7 } else { 0.0 };
        r as i32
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
    pub changed: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unlikely_moves_are_reduced_more() {
        let mut w = vec![0.0; WEIGHTS];
        w[WEIGHTS - 1] = -5.0;
        let ctx = Context { depth: 10, index: 10, ..Default::default() };
        let unlikely = Controller::new(w.clone()).unwrap().reduction(&ctx);
        w[WEIGHTS - 1] = 3.0;
        let likely = Controller::new(w).unwrap().reduction(&ctx);
        assert!(unlikely > 2 && likely == 0);
        assert!(Controller::new(vec![0.0; 3]).is_err());
    }
}
