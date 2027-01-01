//! Looks inside the search: how often each rule cuts, and how often it is wrong to. A random sample of
//! its cuts is searched again at the full depth, in an empty table, with the rules of that node off.
//! Built only with the feature `audit`; the searches it adds cost no nodes of the budget.
use crate::knobs::Knobs;
use crate::tt::Table;
use std::sync::Arc;

pub const RULES: [&str; 22] = [
    "other",
    "stored result",
    "far above beta",
    "razoring",
    "null move",
    "probcut",
    "proven reply",
    "multi-cut",
    "moves, 0 plies off",
    "moves, 1 ply off",
    "moves, 2 plies off",
    "moves, 3+ plies off",
    "late move reduced 1",
    "late move reduced 2",
    "late move reduced 3",
    "late move reduced 4+",
    "quiet by count",
    "quiet futility",
    "quiet history",
    "quiet exchange",
    "capture futility",
    "capture exchange",
];
pub const FIRST_MOVES: usize = 8;
pub const REDUCED: usize = 12;
pub const SKIPPED: usize = 16;
const DEPTHS: usize = 4;

#[derive(Clone, Copy, Default)]
struct Count {
    fired: u64,
    sampled: u64,
    wrong: u64,
}

pub struct Audit {
    pub on: bool,
    /// Why the last node returned, as an index into `RULES`.
    pub why: usize,
    /// The ply whose node-wide rules are off.
    pub bare: usize,
    pub table: Arc<Table>,
    pub plain: &'static Knobs,
    seed: u64,
    counts: [[Count; DEPTHS]; RULES.len()],
    /// By depth: nodes whose moves were searched to a cutoff, those cut by the first move, moves
    /// searched in them, and those that had a stored move.
    cuts: [[u64; 4]; 32],
    /// By depth: nodes searched without a cutoff, and moves searched in them.
    alls: [[u64; 2]; 32],
    /// Positions entered, by the depth left (0: quiescence).
    pub entered: [u64; 32],
    /// At 1 to 4 plies, without a stored move: what was tried first, and what cut (see `kind`).
    pub order: [[u64; 6]; 6],
    /// Reduced moves that beat alpha, and those that still did at full depth.
    pub again: [u64; 2],
}

fn group(depth: i32) -> usize {
    match depth {
        ..=3 => 0,
        4..=6 => 1,
        7..=9 => 2,
        _ => 3,
    }
}

impl Audit {
    pub fn new() -> Self {
        let plain = "flat=0;shallow=0;near=0;hind_down=0;hind_up=0;unknown=0";
        Audit {
            on: false,
            why: 0,
            bare: usize::MAX,
            table: Arc::new(Table::new(1)),
            plain: Knobs::builtin().with(plain).expect("plain settings").keep(),
            seed: 1,
            counts: [[Count::default(); DEPTHS]; RULES.len()],
            cuts: [[0; 4]; 32],
            alls: [[0; 2]; 32],
            entered: [0; 32],
            order: [[0; 6]; 6],
            again: [0; 2],
        }
    }

    /// Counts a cut; true if this one is to be checked.
    pub fn fired(&mut self, rule: usize, depth: i32) -> bool {
        self.counts[rule][group(depth)].fired += 1;
        self.seed ^= self.seed << 13;
        self.seed ^= self.seed >> 7;
        self.seed ^= self.seed << 17;
        (2..=11).contains(&depth) && self.seed % if depth <= 6 { 150 } else { 40 } == 0
    }

    pub fn checked(&mut self, rule: usize, depth: i32, wrong: bool) {
        let c = &mut self.counts[rule][group(depth)];
        c.sampled += 1;
        c.wrong += wrong as u64;
    }

    pub fn searched(&mut self, depth: i32, moves: usize, cut: bool, stored: bool) {
        let d = depth.clamp(0, 31) as usize;
        if cut {
            let c = &mut self.cuts[d];
            c[0] += 1;
            c[1] += (moves == 1) as u64;
            c[2] += moves as u64;
            c[3] += stored as u64;
        } else {
            self.alls[d][0] += 1;
            self.alls[d][1] += moves as u64;
        }
    }

    pub fn report(&self) {
        let pct = |a: u64, b: u64| 100.0 * a as f64 / b.max(1) as f64;
        println!("wrong cuts, in % of those checked (checked; times it cut)");
        println!("{:22}{:>24}{:>24}{:>24}{:>24}", "depth left", "1-3", "4-6", "7-9", "10+");
        for (name, row) in RULES.iter().zip(&self.counts) {
            print!("{name:22}");
            for c in row {
                let cell =
                    format!("{:.1} ({}; {}k)", pct(c.wrong, c.sampled), c.sampled, c.fired / 1000);
                print!("{cell:>24}");
            }
            println!();
        }
        const KINDS: [&str; 6] = [
            "winning capture",
            "even capture",
            "losing capture",
            "killer",
            "escape",
            "other quiet",
        ];
        println!("cutoffs at 1-4 plies without a stored move, in %: tried first (down), what cut (across)");
        let all: u64 = self.order.iter().flatten().sum();
        println!("{:18}{}", "", KINDS.map(|k| format!("{k:>17}")).concat());
        for (k, row) in KINDS.iter().zip(&self.order) {
            println!("{k:18}{}", row.map(|n| format!("{:17.1}", pct(n, all))).concat());
        }
        println!("depth: nodes entered | cutoffs: by first move %, moves searched, with a stored move % | no cutoff: nodes, moves");
        for d in 0..18 {
            let (c, a) = (self.cuts[d], self.alls[d]);
            println!(
                "{d:3}: {:8}k | {:8} {:5.1} {:6.2} {:5.1} | {:8} {:5.1}",
                self.entered[d] / 1000,
                c[0],
                pct(c[1], c[0]),
                c[2] as f64 / c[0].max(1) as f64,
                pct(c[3], c[0]),
                a[0],
                a[1] as f64 / a[0].max(1) as f64
            );
        }
        println!(
            "reduced moves that beat alpha: {}, still at full depth: {:.0}%",
            self.again[0],
            pct(self.again[1], self.again[0])
        );
    }
}
