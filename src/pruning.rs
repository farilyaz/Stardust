//! Learned search settings: how much to reduce late moves, when to skip
//! them, and a few other limits the search uses.
//!
//! The weights change the hand-written rules, which all zeros leave alone.
//! They are learned from game results, in `selfplay::learn_pruning`.
pub const WEIGHTS: usize = 50;

/// The search was tuned on a network whose scores were about twice as large as
/// the Leela-trained ones. The fixed part of the pruning margins, and limits
/// that compare search scores with each other (aspiration window, singular
/// margins, null-move bonus and the like), are narrowed to match. The
/// uncertainty part of a margin follows the network by itself.
pub const SCALE: f32 = 0.6;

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
    /// How far the correction tables move the score here: large where the
    /// network has often been wrong.
    pub correction: i32,
    /// Static evaluation now minus two plies ago.
    pub gain: i32,
    /// A move here already beat the first alpha.
    pub raised: bool,
    /// The hash table expects nothing here to reach alpha.
    pub tt_low: bool,
}

impl Context {
    /// Hand-written reduction, in plies.
    pub fn baseline(&self) -> f32 {
        let base = 1.6 + (self.depth as f32).ln() * (self.index as f32 + 1.0).ln() / 2.3;
        let mut r = base - self.history as f32 / 10_000.0;
        r += if self.cut_node { 0.8 } else { 0.0 };
        r -= if self.pv { 1.0 } else { 0.0 };
        r -= if self.improving { 0.5 } else { 0.0 };
        r -= if self.killer { 0.8 } else { 0.0 };
        r -= if self.gives_check || self.in_check { 0.8 } else { 0.0 };
        r
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pruning(pub [f32; WEIGHTS]);

impl Pruning {
    pub const RULES: Pruning = Pruning([0.0; WEIGHTS]);

    pub fn builtin() -> Self {
        Self::parse(include_str!("../nets/stardust.prune")).expect("built-in pruning weights")
    }

    pub fn parse(text: &str) -> Result<Self, String> {
        let mut w: Vec<f32> = text.split_whitespace().filter_map(|x| x.parse().ok()).collect();
        // Files from before later weights were added leave those at zero.
        if (26..WEIGHTS).contains(&w.len()) {
            w.resize(WEIGHTS, 0.0);
        }
        // Far outside anything learned, the limits below could overflow.
        match <[f32; WEIGHTS]>::try_from(w) {
            Ok(w) if w.iter().all(|x| x.abs() <= 100.0) => Ok(Pruning(w)),
            _ => Err("invalid pruning weights".into()),
        }
    }

    pub fn load(path: &str) -> Result<Self, String> {
        Self::parse(&std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?)
    }

    pub fn text(&self) -> String {
        self.0.map(|w| format!("{w:.3}")).join(" ") + "\n"
    }

    /// How many plies to reduce a late move, before limiting to the depth.
    pub fn reduction(&self, c: &Context) -> i32 {
        let w = &self.0;
        let when = |b: bool, i: usize| if b { 0.2 * w[i] } else { 0.0 };
        let change = 0.15 * w[0]
            + 0.03 * w[1] * (c.depth as f32).ln() * (c.index as f32 + 1.0).ln()
            + when(c.cut_node, 2)
            + when(c.pv, 3)
            + when(c.improving, 4)
            + when(c.killer, 5)
            + when(c.gives_check || c.in_check, 6)
            + 0.15 * w[7] * c.history as f32 / 10_000.0
            + 0.2 * w[8] * (c.margin as f32 / (SCALE * 400.0)).clamp(-2.0, 2.0)
            + 0.2 * w[9] * c.uncertainty as f32 / 200.0
            + when(c.tt_capture, 10)
            + when(!c.quiet, 11)
            + when(!c.tt_move, 12)
            + when(c.cut_node && !c.tt_move, 41)
            - 0.2 * w[46] * (c.correction as f32 / (SCALE * 60.0)).min(2.0)
            + when(c.raised, 47)
            - 0.2 * w[48] * (c.gain as f32 / (SCALE * 100.0)).clamp(-1.5, 1.5)
            + when(c.tt_low, 49);
        (c.baseline() + change) as i32
    }

    /// Quiet moves after this many are skipped.
    pub fn move_count(&self, depth: i32, improving: bool) -> i32 {
        let w = &self.0;
        // From four plies the count grows at its own pace: the tuner sees few
        // nodes that high, so one shared weight switched the rule off there.
        let grow = 1.0 + 0.15 * if depth < 4 { w[15] } else { 3.0 + w[42] };
        let count = 3.0 + 0.6 * w[14] + (depth * depth) as f32 * grow.max(0.3);
        (count / if improving { 1.0 } else { 2.0 }) as i32
    }

    /// Quiet moves are skipped if the score is this far below alpha.
    pub fn futility(&self, depth: i32, uncertainty: i32) -> i32 {
        let w = &self.0;
        let margin = 90.0 + 15.0 * w[16] + (90.0 + 12.0 * w[17]) * depth as f32;
        (SCALE * margin + uncertainty as f32 * (1.0 + 0.3 * w[18])) as i32
    }

    /// Quiet moves with a worse history than this are skipped.
    pub fn history(&self, depth: i32) -> i32 {
        (-5000.0 + 700.0 * self.0[19]) as i32 * depth
    }

    /// Moves that lose more material than this are skipped.
    pub fn exchange(&self, depth: i32, quiet: bool) -> i32 {
        let limit = if quiet { -50.0 + 8.0 * self.0[20] } else { -90.0 + 12.0 * self.0[13] };
        limit as i32 * depth
    }

    /// A position this far above beta is not searched.
    pub fn winning(&self, depth: i32, uncertainty: i32) -> i32 {
        let w = &self.0;
        let margin = (75.0 + 9.0 * w[21]) * depth as f32;
        let steeper = SCALE * w[44] * (depth * depth) as f32;
        (SCALE * margin + steeper + uncertainty as f32 * (0.5 + 0.2 * w[22])) as i32
    }

    /// A position this far below alpha only has its captures searched.
    pub fn losing(&self, depth: i32, uncertainty: i32) -> i32 {
        (SCALE * (220.0 + 25.0 * self.0[23])) as i32 * depth + uncertainty
    }

    /// So far below alpha that only captures are searched, at any depth.
    pub fn hopeless(&self, depth: i32) -> i32 {
        (SCALE * (350.0 + 25.0 * self.0[43]) * (depth * depth) as f32) as i32
    }

    /// A capture is skipped if the score with the piece won is this far below alpha.
    pub fn capture_futility(&self, depth: i32) -> i32 {
        (SCALE * (300.0 + 25.0 * self.0[45] + 200.0 * depth as f32)) as i32
    }

    /// Reduction after passing the move.
    pub fn null(&self, depth: i32) -> i32 {
        (4.0 + 0.3 * self.0[24] + depth as f32 * (0.33 + 0.04 * self.0[25])) as i32
    }

    /// First aspiration window, and how much it widens after a miss.
    pub fn window(&self) -> (i32, f32) {
        ((SCALE * (20.0 + 3.0 * self.0[26])) as i32, 3.0 + 0.3 * self.0[27])
    }

    /// How far below the hash move the others must stay for it to be extended,
    /// and how much further for a double extension.
    pub fn singular(&self, depth: i32) -> (i32, i32) {
        (
            (SCALE * depth as f32 * (2.0 + 0.3 * self.0[28])) as i32,
            (SCALE * (20.0 + 4.0 * self.0[29])) as i32,
        )
    }

    /// Captures that cannot lift the score this close to alpha are skipped.
    pub fn delta(&self) -> i32 {
        (SCALE * (180.0 + 25.0 * self.0[30])) as i32
    }

    /// Captures in quiescence that lose more than this are skipped.
    pub fn capture_limit(&self) -> i32 {
        (15.0 * self.0[31]) as i32
    }

    /// History reward for a move that caused a cutoff.
    pub fn bonus(&self, depth: i32) -> i32 {
        let cap = (1600.0 + 150.0 * self.0[33]) as i32;
        ((depth * depth) as f32 * (16.0 + 2.0 * self.0[32])).min(cap as f32) as i32
    }

    /// ProbCut: how far above beta a capture must reach, and the shallowest
    /// node where it is tried.
    pub fn probcut(&self, depth: i32) -> Option<i32> {
        let from = 5.0 + 0.4 * self.0[39];
        ((depth as f32) >= from).then(|| (SCALE * (200.0 + 20.0 * self.0[38])) as i32)
    }

    /// How much capture history counts in move ordering, out of 1024.
    pub fn capture_weight(&self) -> i32 {
        (64.0 + 8.0 * self.0[40]) as i32
    }

    /// Deepest node where each rule applies: winning, losing, move count and
    /// futility, then history.
    pub fn reaches(&self, depth: i32, rule: usize) -> bool {
        let base = [7.0, 3.0, 6.0, 4.0][rule];
        (depth as f32) < base + 1.0 + 0.4 * self.0[34 + rule]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zeros_are_the_rules() {
        let p = Pruning::RULES;
        assert_eq!((p.window(), p.delta(), p.capture_limit()), ((12, 3.0), 108, 0));
        assert_eq!((p.probcut(4), p.probcut(5), p.capture_weight()), (None, Some(120), 64));
        for depth in 1..12 {
            let grow = if depth < 4 { 1.0 } else { 1.45 };
            let count = 3.0 + (depth * depth) as f32 * grow;
            assert_eq!(p.move_count(depth, true), count as i32);
            assert_eq!(p.move_count(depth, false), (count / 2.0) as i32);
            assert_eq!(p.hopeless(depth), 210 * depth * depth);
            assert_eq!(p.capture_futility(depth), 180 + 120 * depth);
            assert_eq!(p.futility(depth, 30), 84 + 54 * depth);
            assert_eq!(p.history(depth), -5000 * depth);
            assert_eq!(p.exchange(depth, true), -50 * depth);
            assert_eq!(p.exchange(depth, false), -90 * depth);
            assert_eq!(p.winning(depth, 30), 45 * depth + 15);
            assert_eq!(p.losing(depth, 30), 132 * depth + 30);
            assert_eq!(p.null(depth), (4.0 + depth as f32 * 0.33) as i32);
            assert_eq!(p.singular(depth), ((1.2 * depth as f32) as i32, 12));
            assert_eq!(p.bonus(depth), (depth * depth * 16).min(1600));
            for (rule, last) in [7, 3, 6, 4].into_iter().enumerate() {
                assert!(p.reaches(last, rule) && !p.reaches(last + 1, rule));
            }
            let c = Context { depth, index: 9, quiet: true, tt_move: true, ..Default::default() };
            assert_eq!(p.reduction(&c), c.baseline() as i32);
        }
    }

    #[test]
    fn weights_survive_saving() {
        let p = Pruning(std::array::from_fn(|i| i as f32 / 8.0));
        assert_eq!(Pruning::parse(&p.text()), Ok(p));
        assert!(Pruning::parse("1 2 3").is_err());
        assert_eq!(Pruning::parse(&"1 ".repeat(26)).unwrap().0[26..], [0.0; WEIGHTS - 26]);
        assert!(Pruning::parse(&"NaN ".repeat(WEIGHTS)).is_err());
        Pruning::builtin();
    }
}
