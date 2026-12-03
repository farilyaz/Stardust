//! Search controller: decides how far late moves are reduced.
//!
//! The baseline is the usual depth/move-count formula. A trained controller
//! chooses between that and a slightly smaller or larger reduction, by
//! predicting what each would cost: the work it takes, compared with a full
//! search, plus a penalty for missing a move that mattered. It learns from
//! decisions that were tried both ways. A surprising result is always
//! re-searched.
pub const INPUTS: usize = 15;
pub const HIDDEN: usize = 16;
pub const MAGIC: &[u8; 8] = b"SDCTRL03";
/// Below this depth a saved search is worth less than the network's cost.
pub const MIN_DEPTH: i32 = 4;
/// Changes to the usual reduction it may choose from.
pub const OPTIONS: [i32; 4] = [0, -1, 1, 2];
/// For each option: the work it takes and the risk of missing something.
pub const OUTPUTS: usize = 2 * OPTIONS.len();
const NET: usize = (INPUTS + 1) * HIDDEN + (HIDDEN + 1) * OUTPUTS;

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
            self.baseline() / 8.0,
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
}

#[derive(Clone, Debug, PartialEq)]
pub struct Controller {
    /// Hidden weights, hidden biases, then weights and a bias for each output.
    /// The last entry is how many full searches a missed pawn is worth.
    pub w: Vec<f32>,
}

impl Controller {
    pub fn new(w: Vec<f32>) -> Result<Self, String> {
        if w.len() != NET + 1 || w.iter().any(|x| !x.is_finite()) {
            return Err("invalid controller weights".into());
        }
        Ok(Controller { w })
    }
    /// Size of the network alone.
    pub const fn weight_count() -> usize {
        NET
    }

    pub fn hidden(&self, x: &[f32; INPUTS]) -> [f32; HIDDEN] {
        let (rows, rest) = self.w.split_at(INPUTS * HIDDEN);
        std::array::from_fn(|h| {
            let row = &rows[h * INPUTS..][..INPUTS];
            let sum: f32 = row.iter().zip(x).map(|(w, x)| w * x).sum();
            (sum + rest[h]).max(0.0)
        })
    }

    pub fn output(&self, hidden: &[f32; HIDDEN], i: usize) -> f32 {
        let out = &self.w[(INPUTS + 1) * HIDDEN + i * (HIDDEN + 1)..][..HIDDEN + 1];
        hidden.iter().zip(out).map(|(a, w)| a * w).sum::<f32>() + out[HIDDEN]
    }

    /// Predicted cost of one of the options.
    pub fn cost(&self, hidden: &[f32; HIDDEN], option: usize) -> f32 {
        let risk = 1.0 / (1.0 + (-self.output(hidden, 2 * option + 1)).exp());
        self.output(hidden, 2 * option) + self.w[NET] * risk
    }

    /// How many plies to reduce, before limiting to the depth available.
    pub fn reduction(&self, ctx: &Context) -> i32 {
        let hidden = self.hidden(&ctx.features());
        let (mut best, mut least) = (0, self.cost(&hidden, 0));
        for (option, &change) in OPTIONS.iter().enumerate().skip(1) {
            let cost = self.cost(&hidden, option);
            if cost < least {
                (best, least) = (change, cost);
            }
        }
        ctx.baseline() as i32 + best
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

/// One reduction tried against a full search.
#[derive(Clone, Copy, Debug)]
pub struct Sample {
    pub features: [f32; INPUTS],
    pub option: usize,
    /// Work compared with the full search alone, re-search included.
    pub work: f32,
    /// Pawns lost by missing a move that mattered, else 0.
    pub missed: f32,
    /// Nodes in the full search.
    pub size: f32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cheapest_option_is_chosen() {
        let ctx = Context { depth: 10, index: 10, ..Default::default() };
        let usual = ctx.baseline() as i32;
        let mut w = vec![0.0; NET + 1];
        assert_eq!(Controller::new(w.clone()).unwrap().reduction(&ctx), usual);
        for (option, change) in OPTIONS.iter().enumerate() {
            let bias = (INPUTS + 1) * HIDDEN + 2 * option * (HIDDEN + 1) + HIDDEN;
            w[bias] = -1.0;
            assert_eq!(Controller::new(w.clone()).unwrap().reduction(&ctx), usual + change);
            w[bias] = 0.0;
        }
        assert!(Controller::new(vec![0.0; 3]).is_err());
    }
}
