//! The search of the fresh engine: principal variation search on a continuous budget.
//!
//! Depth is counted in 1/128 of a ply. Every rule gives or takes what it means to, and nothing is
//! rounded until a position has too little left and goes to quiescence.
use super::inputs::{stack, Work};
use super::state::State;
use super::table::{Table, EXACT, LOWER, NONE, UPPER};
use crate::attacks;
use crate::nnue::{Accumulator, Aligned, Network};
use crate::types::*;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock};
use std::time::{Duration, Instant};

/// One ply of budget.
pub const PLY: i32 = 128;
pub const INF: i32 = 32_001;
pub const MATE: i32 = 32_000;
const MATE_BOUND: i32 = MATE - 1000;
const MAX_EVAL: i32 = crate::eval::MAX_EVAL;
const DEEPEST: usize = 127;
const UNKNOWN: i32 = -INF;

/// A piece on a square: 12 * 64, and one more for none.
const PLACES: usize = 768;
const NOWHERE: usize = PLACES;
const PAWN_SETS: usize = 1024;
const TOP: i32 = 16_384;
const SLOTS: usize = 1 << 14;
const CORRECTION_TOP: i32 = 2048;
const GAIN: [i32; 7] = [100, 320, 330, 500, 950, 0, 100];

macro_rules! settings {
    ($($(#[$doc:meta])* $name:ident = $value:expr;)*) => {
        /// What can be tried out without building again.
        #[derive(Clone, Debug)]
        pub struct Settings { $($(#[$doc])* pub $name: f32,)* }
        impl Settings {
            pub fn get(&self, name: &str) -> Option<f32> {
                match name { $(stringify!($name) => Some(self.$name),)* _ => None }
            }
        }
        impl Default for Settings {
            fn default() -> Self { Settings { $($name: $value,)* } }
        }
        impl Settings {
            /// "name=value;name=value", on top of these.
            pub fn with(mut self, text: &str) -> Result<Self, String> {
                for part in text.split([';', ',']).map(str::trim).filter(|p| !p.is_empty()) {
                    let (name, value) = part.split_once(['=', ':']).ok_or("expected name=value")?;
                    let value: f32 = value.trim().parse().map_err(|_| format!("bad value: {part}"))?;
                    match name.trim() {
                        $(stringify!($name) => self.$name = value,)*
                        _ => return Err(format!("unknown setting {name}")),
                    }
                }
                Ok(self)
            }
        }
    };
}

settings! {
    /// Reductions keep their fraction (1), or are cut to whole plies (0).
    smooth = 1.0;
    /// Plies added to every reduction; whole plies lose half a ply on average.
    reduce = -0.5;
    /// A reply in the table that proves a cutoff is looked for (1).
    proven = 1.0;
    /// Share of the time and node rules for easy and hard positions.
    effort = 1.0;
    /// Less time for a position where the best move took most of the nodes, more where it did not.
    easy = 0.0;
    /// More time where the network is in doubt, for each 100 points.
    hard = 0.0;
    /// Share of the planned time at which no new depth is begun.
    enough = 0.6;
    /// Budget below which a position goes to quiescence, in plies.
    floor = 0.5;
    /// Far above beta: margin for each ply, plies off it when improving, share of the doubt, reach.
    far_ply = 44.81;
    far_better = 1.672;
    /// And less margin for each point the score rose since our last turn.
    far_rise = 0.09354;
    far_doubt = 0.2361;
    far_reach = 17.5;
    /// Far below alpha: the same.
    low_ply = 128.0;
    low_doubt = 0.969;
    low_reach = 3.5;
    /// Passing the turn: plies less, for each ply, and for this much above beta; almost held.
    null_base = 5.313;
    null_ply = 0.2286;
    null_step = 126.3;
    near = 15.99;
    /// A capture this far above beta in a short search is believed.
    high = 162.4;
    /// The last move lost this much more than expected; the line is flat below this.
    hind = 18.2;
    flat = 10.68;
    /// Quiet moves too far below alpha, with a bad history, or that lose material.
    fut_base = 18.09;
    fut_ply = 45.67;
    fut_doubt = 0.3463;
    fut_reach = 8.069;
    hist_ply = 3599.0;
    hist_reach = 3.261;
    see_quiet = 23.48;
    see_loud = 86.52;
    /// Captures too far below alpha.
    cap_base = 50.02;
    cap_ply = 56.01;
    cap_gain = 0.5483;
    cap_hist = 0.008414;
    cap_reach = 4.827;
    /// How many quiet moves are tried, and the share of it when not improving.
    most_base = 1.749;
    most_ply = 1.147;
    most_worse = 0.4104;
    /// Reductions, in plies.
    red_base = 0.8366;
    red_log = 0.3796;
    red_hist = 1.839;
    red_margin = 0.5366;
    red_doubt = 0.743;
    red_cut = 2.968;
    red_wide = 0.3851;
    red_better = 0.4006;
    red_blank = -0.2054;
    red_taken = 0.6603;
    red_loud = 2.025;
    red_share = 0.7184;
    red_raised = 0.7568;
    red_close = 0.5255;
    red_line = 0.8526;
    close = 9.556;
    /// A move holds if it is at most this much below the static score.
    holds = 66.39;
    /// The only good move: margin for each ply, and for two plies.
    single = 1.236;
    twice = 8.262;
    /// A reduced move that beats the best by much is searched deeper, by little less deep.
    deeper = 48.13;
    less = 8.932;
    /// Order of quiet moves.
    killer = 7595.0;
    killer2 = 3466.0;
    flee = 26020.0;
    weigh_pawns = 0.4959;
    weigh_one = 1.026;
    weigh_two = 0.9273;
    /// Order of captures: the share of history.
    loud_hist = 0.0602;
    /// Capture history knows whether the square is protected (1).
    guarded = 0.0;
    /// Learning: for each ply squared, each ply, at most, and more after a surprise.
    learn = 78.68;
    learn_flat = 169.6;
    learn_top = 5427.0;
    learn_loud = 32.32;
    surprise = 0.389;
    /// Corrections of the score: by pawns, pieces and the last moves; how fast they are learned.
    trust_pawns = 2.886;
    trust_side = 1.836;
    trust_moves = 1.47;
    /// By which pieces hang, on both sides.
    trust_hanging = -0.1344;
    trust_fast = 1.421;
    /// First window; captures in quiescence may lose this.
    window = 8.2;
    q_see = 36.33;
    // Possible reasons, none of them counted until games say that they matter.
    /// Margin far above beta: one of our pieces hangs; the network has been off, for each point.
    far_hang = 1.993;
    far_wrong = 0.0675;
    /// Passing the turn, when one of our pieces hangs: this much further above beta.
    null_hang = -2.087;
    /// Far below alpha, and for quiet moves below it: one of theirs hangs.
    low_hang = -22.05;
    fut_hang = -2.495;
    /// Share of quiet moves more when one of our pieces hangs.
    most_hang = -0.1279;
    /// Reductions: the replies keep refuting; the network has been off, and the score has moved, for
    /// each 100 points; the move checks; we are in check; it enters, or leaves, an attacked square.
    red_kids = -0.2341;
    red_wrong = -0.2178;
    red_swing = 0.03789;
    red_check = 0.01208;
    red_checked = -0.0275;
    red_enter = -0.3;
    red_leave = -0.1246;
    /// The stored search was as deep; its score was exact; ours or theirs hang; pieces are gone;
    /// a pawn nears promotion; a killer.
    red_deep = 0.01979;
    red_exact = -0.1269;
    red_ours = -0.05726;
    red_theirs = -0.07176;
    red_phase = -2.125e-05;
    red_push = -0.2785;
    red_killer = -0.2137;
    /// Order: pawns near promotion; rooks and queens that flee; captures of unprotected pieces.
    key_push = 1190.0;
    key_big = 2491.0;
    loud_free = -262.7;
    /// The only good move: a wider margin on the main line, for each ply.
    single_line = -0.2129;
    /// A leaf whose doubt is above this, and could matter, gets a ply of search (0: never).
    look = 0.0;
    /// Killers are forgotten once the parent is left (1).
    siblings = 0.0;
    /// History by from and to knows whether the opponent attacks either square (1).
    mapped = 1.0;
    /// The history after the last move knows it for the square entered (1).
    mapped_one = 0.0;
    /// Order: a quiet move onto a square that something cheaper attacks loses this much.
    walk = 0.0;
    /// Quiescence: captures that stay this far below alpha are skipped, more for each point of doubt.
    short = 353.7;
    short_doubt = 0.0;
    /// Quiescence: a capture that certainly wins enough to clear beta by this, and by the doubt times
    /// the next, is believed without making it (0: never).
    sure = 0.0;
    sure_doubt = 2.0;
}

#[derive(Clone, Default)]
pub struct Limits {
    pub nodes: Option<u64>,
    pub depth: Option<i32>,
    /// Aim for this, and never go beyond that.
    pub soft: Option<Duration>,
    /// The same aim in nodes: a clock that runs alike on every machine.
    pub soft_nodes: Option<u64>,
    pub hard: Option<Duration>,
}

#[derive(Clone, Default)]
pub struct Report {
    pub best: Move,
    pub score: i32,
    pub depth: i32,
    pub seldepth: usize,
    pub nodes: u64,
    pub time: Duration,
    pub hashfull: usize,
    pub pv: Vec<Move>,
}

/// What the search keeps about each ply of the line it is on.
#[derive(Clone, Copy)]
struct Step {
    /// The corrected static score, or `UNKNOWN`.
    eval: i32,
    made: Move,
    place: usize,
    /// What the parent took off this node's budget.
    reduced: i32,
    excluded: Move,
    passed: bool,
    killers: [Move; 2],
    /// How often this ply has cut off since its parent was entered.
    cuts: i32,
}

const BLANK: Step = Step {
    eval: UNKNOWN,
    made: Move::NONE,
    place: NOWHERE,
    reduced: 0,
    excluded: Move::NONE,
    passed: false,
    killers: [Move::NONE; 2],
    cuts: 0,
};

/// What was learned about moves, from this search and those before.
struct Memory {
    plain: Vec<[i16; 4096]>,
    /// After each of the last two moves.
    follow: [Vec<[i16; PLACES]>; 2],
    pawns: Vec<[i16; PLACES]>,
    captures: Vec<[i16; 14]>,
    /// How far the network was off: by pawns, by each side's pieces, by the last two moves.
    wrong: Vec<[[i16; 2]; SLOTS]>,
}

impl Memory {
    fn new() -> Self {
        Memory {
            plain: vec![[0; 4096]; 8],
            follow: [vec![[0; PLACES]; 2 * (PLACES + 1)], vec![[0; PLACES]; PLACES + 1]],
            pawns: vec![[0; PLACES]; PAWN_SETS],
            captures: vec![[0; 14]; PLACES],
            wrong: vec![[[0; 2]; SLOTS]; 5],
        }
    }
}

#[inline(always)]
fn drift(h: &mut i16, delta: i32, size: i32) {
    *h = (*h as i32 + delta - *h as i32 * size / TOP) as i16;
}

/// The rows of the history that matter at one node.
struct Rows<'a> {
    plain: &'a [[i16; 4096]],
    /// What the opponent attacks, where the history is to know.
    attacked: Bitboard,
    after: [&'a [i16; PLACES]; 2],
    /// The first of them for squares the opponent attacks.
    entered: &'a [i16; PLACES],
    pawns: &'a [i16; PLACES],
    /// What the last three count, in 256ths.
    weights: [i32; 3],
}

impl Rows<'_> {
    #[inline(always)]
    fn of(&self, s: &State, m: Move) -> i32 {
        let place = place(s, m);
        let hot = self.attacked >> m.to().idx() & 1 != 0;
        let after = if hot { self.entered } else { self.after[0] };
        self.plain[danger(self.attacked, m)][(m.0 & 4095) as usize] as i32
            + (after[place] as i32 * self.weights[0]
                + self.after[1][place] as i32 * self.weights[1]
                + self.pawns[place] as i32 * self.weights[2])
                / 256
    }
}

/// 0 to 3: does the move leave an attacked square, and does it enter one?
#[inline(always)]
fn danger(attacked: Bitboard, m: Move) -> usize {
    (attacked >> m.from().idx() & 1) as usize * 2 + (attacked >> m.to().idx() & 1) as usize
}

#[inline(always)]
fn place(s: &State, m: Move) -> usize {
    (s.at[m.from().idx()] as usize * 64 + m.to().idx()) % PLACES
}

pub(super) fn is_mate(s: i32) -> bool {
    s.abs() >= MATE_BOUND
}
fn into_table(s: i32, ply: usize) -> i32 {
    if is_mate(s) {
        s + s.signum() * ply as i32
    } else {
        s
    }
}
fn from_table(s: i32, ply: usize) -> i32 {
    if is_mate(s) {
        s - s.signum() * ply as i32
    } else {
        s
    }
}

/// Every move of a piece other than a pawn on an empty board, by what it does to the key.
static STEPS: LazyLock<Vec<(u64, u8, u8)>> = LazyLock::new(|| {
    let mut table = vec![(0, 0, 0); 8192];
    for piece in (0..12).filter(|p| p % 6 != 0) {
        for a in 0..64u8 {
            let reach = attacks::piece(Kind::ALL[piece % 6], Square(a), 0);
            for b in Squares(reach).filter(|b| b.0 > a) {
                let key = super::state::step_key(piece, Square(a), b);
                let mut i = key as usize % 8192;
                while table[i].0 != 0 {
                    i = (i + 1) % 8192;
                }
                table[i] = (key, a, b.0);
            }
        }
    }
    table
});

/// Hands out moves best first, and makes the quiet ones only once the others have run out.
struct Picker {
    list: MoveList,
    /// Written for the first `end` moves of `list`.
    scores: [MaybeUninit<i32>; 256],
    at: usize,
    end: usize,
    stage: u8,
    first: Move,
    /// Captures that lose material, kept for the end.
    losing: MoveList,
    losing_at: usize,
    quiets: bool,
}

const FIRST: u8 = 0;
const LOUD: u8 = 1;
const GOOD: u8 = 2;
const QUIET: u8 = 3;
const QUIETS: u8 = 4;
const LOSING: u8 = 5;

impl Picker {
    #[inline(always)]
    fn new(first: Move, quiets: bool) -> Self {
        Picker {
            list: MoveList::default(),
            scores: [MaybeUninit::uninit(); 256],
            at: 0,
            end: 0,
            stage: if first.is_none() { LOUD } else { FIRST },
            first,
            losing: MoveList::default(),
            losing_at: 0,
            quiets,
        }
    }

    /// Brings the best of the moves left to the front.
    #[inline(always)]
    fn take(&mut self) -> Option<(Move, i32)> {
        let n = self.end;
        if self.at >= n {
            return None;
        }
        // SAFETY: `end` only covers moves whose scores were written.
        let scores = unsafe { self.scores[..n].assume_init_ref() };
        let (mut best, mut top) = (self.at, scores[self.at]);
        for (i, &score) in scores.iter().enumerate().skip(self.at + 1) {
            if score > top {
                (best, top) = (i, score);
            }
        }
        self.list.swap(self.at, best);
        self.scores.swap(self.at, best);
        self.at += 1;
        Some((self.list[self.at - 1], top))
    }

    /// The next move, and its history if it is quiet.
    #[inline]
    fn next(
        &mut self,
        s: &State,
        loud: impl Fn(Move) -> i32,
        quiet: impl Fn(Move) -> i32,
    ) -> Option<(Move, i32)> {
        loop {
            match self.stage {
                FIRST => {
                    self.stage = LOUD;
                    return Some((self.first, 0));
                }
                LOUD => {
                    s.moves::<true>(&mut self.list);
                    for (i, &m) in self.list.iter().enumerate() {
                        self.scores[i].write(loud(m));
                    }
                    self.end = self.list.len();
                    self.stage = GOOD;
                }
                GOOD => match self.take() {
                    Some((m, _)) if m == self.first => {}
                    Some((m, _)) if !s.wins(m, 0) => self.losing.push(m),
                    Some((m, _)) => return Some((m, 0)),
                    None => self.stage = if self.quiets { QUIET } else { LOSING },
                },
                QUIET => {
                    self.list = MoveList::default();
                    self.at = 0;
                    s.moves::<false>(&mut self.list);
                    for (i, &m) in self.list.iter().enumerate() {
                        self.scores[i].write(quiet(m));
                    }
                    self.end = self.list.len();
                    self.stage = QUIETS;
                }
                QUIETS => match self.take() {
                    Some((m, _)) if m == self.first => {}
                    Some(x) => return Some(x),
                    None => self.stage = LOSING,
                },
                _ => {
                    let m = *self.losing.get(self.losing_at)?;
                    self.losing_at += 1;
                    return Some((m, 0));
                }
            }
        }
    }

    /// Of the quiet moves left, only those that pass are still wanted.
    fn keep_quiets(&mut self, wanted: impl Fn(Move) -> bool) {
        let (mut to, n) = (self.at, self.list.len());
        for from in self.at..n {
            if wanted(self.list[from]) {
                self.list.swap(to, from);
                self.scores.swap(to, from);
                to += 1;
            }
        }
        self.end = to;
    }
}

pub struct Engine {
    net: Arc<Network>,
    table: Table,
    memory: Memory,
    pub settings: Settings,
    pub stop: Arc<AtomicBool>,
    line: Vec<State>,
    sums: Vec<Accumulator>,
    ready: Vec<bool>,
    steps: Vec<Step>,
    pv: Vec<Vec<Move>>,
    keys: Vec<u64>,
    /// Which positions before the root came twice.
    twice: Vec<bool>,
    work: Work,
    limits: Limits,
    start: Instant,
    nodes: u64,
    seldepth: usize,
    root_depth: i32,
    aborted: bool,
    /// Nodes spent on each of the root's moves, by from and to.
    spent: Vec<u64>,
    /// Logarithms of 1 to 255, for the reductions.
    logs: [f32; 256],
}

impl Engine {
    pub fn new(net: Arc<Network>, megabytes: usize) -> Self {
        let start = State::new(&crate::board::Board::startpos());
        let sums = || Accumulator(Aligned::zeros(2 * net.hidden));
        Engine {
            table: Table::new(megabytes),
            memory: Memory::new(),
            settings: Settings::default(),
            stop: Arc::new(AtomicBool::new(false)),
            line: vec![start; DEEPEST + 2],
            sums: (0..DEEPEST + 2).map(|_| sums()).collect(),
            ready: vec![false; DEEPEST + 2],
            steps: vec![BLANK; DEEPEST + 4],
            pv: vec![Vec::new(); DEEPEST + 3],
            keys: Vec::new(),
            twice: Vec::new(),
            work: Work::default(),
            limits: Limits::default(),
            start: Instant::now(),
            nodes: 0,
            seldepth: 0,
            root_depth: 0,
            aborted: false,
            spent: vec![0; 4096],
            logs: std::array::from_fn(|i| (i.max(1) as f32).ln()),
            net,
        }
    }

    /// The network's own score and doubt, without a search.
    pub fn opinion(&mut self, s: &State) -> (i32, i32) {
        self.line[0] = *s;
        self.work.refresh(&self.net, s, &mut self.sums[0]);
        self.ready[0] = true;
        self.ask(0)
    }

    pub fn resize(&mut self, megabytes: usize) {
        self.table = Table::new(megabytes);
    }

    /// Forgets everything, for a new game.
    pub fn clear(&mut self) {
        self.table.clear();
        self.memory = Memory::new();
    }

    /// Searches `root`; `before` holds the keys of the game's positions so far, without the root's.
    pub fn search(
        &mut self,
        root: &State,
        before: &[u64],
        limits: Limits,
        mut info: impl FnMut(&Report),
    ) -> Report {
        self.start = Instant::now();
        self.limits = limits;
        (self.nodes, self.seldepth, self.aborted) = (0, 0, false);
        self.table.new_search();
        self.steps.fill(BLANK);
        self.spent.fill(0);
        self.twice = (0..before.len()).map(|i| before[..i].contains(&before[i])).collect();
        self.keys = before.to_vec();
        self.keys.push(root.key);
        self.line[0] = *root;
        self.work.refresh(&self.net, root, &mut self.sums[0]);
        self.ready[0] = true;
        let mut list = MoveList::default();
        root.moves::<true>(&mut list);
        root.moves::<false>(&mut list);
        let mut report = Report::default();
        let root_doubt = if self.settings.hard > 0.0 { self.ask(0).1 } else { 0 };
        let Some(&first) = list.first() else { return report };
        report.best = first;
        let (mut stable, mut before, mut last) = (0usize, Move::NONE, 0);
        for depth in 1..=self.limits.depth.unwrap_or(100).clamp(1, 100) {
            self.root_depth = depth;
            let score = self.window(depth, report.score);
            if let Some(&best) = self.pv[0].first() {
                report.best = best;
                report.pv.clone_from(&self.pv[0]);
                if !self.aborted {
                    (report.score, report.depth) = (score, depth);
                }
            }
            report.nodes = self.nodes;
            report.seldepth = self.seldepth;
            report.time = self.start.elapsed();
            if self.aborted {
                break;
            }
            report.hashfull = self.table.fill();
            info(&report);
            stable = if before == report.best { stable + 1 } else { 0 };
            before = report.best;
            let mut share = 1.0;
            if depth >= 6 && self.settings.effort > 0.0 {
                share = [1.6, 1.25, 1.0, 0.85, 0.75][stable.min(4)];
                share *= 1.0 + ((last - report.score) as f64 / 60.0).clamp(0.0, 0.6);
                let on_best = self.spent[(report.best.0 & 4095) as usize] as f64;
                let easy = self.settings.easy as f64 * (on_best / self.nodes.max(1) as f64 - 0.6);
                share *= (1.0 - easy).clamp(0.4, 1.8);
                share *= 1.0 + self.settings.hard as f64 * (root_doubt as f64 - 50.0) / 100.0;
                if list.len() == 1 {
                    share = 0.02;
                }
            }
            last = report.score;
            let enough = self.settings.enough as f64 * share;
            let spent = self.start.elapsed().as_secs_f64();
            if self.limits.soft.is_some_and(|t| spent >= t.as_secs_f64() * enough)
                || self.limits.soft_nodes.is_some_and(|n| self.nodes as f64 >= n as f64 * enough)
            {
                break;
            }
            if is_mate(score) && MATE - score.abs() <= depth / 2 && self.limits.depth.is_none() {
                break;
            }
        }
        report
    }

    fn window(&mut self, depth: i32, last: i32) -> i32 {
        let mut delta = self.settings.window as i32;
        let (mut alpha, mut beta) =
            if depth >= 5 { (last - delta, last + delta) } else { (-INF, INF) };
        let mut kept = Vec::new();
        loop {
            (alpha, beta) = (alpha.max(-INF), beta.min(INF));
            let score = self.node(alpha, beta, depth * PLY, 0, false);
            if self.aborted {
                if self.pv[0].is_empty() {
                    self.pv[0] = kept;
                }
                return score;
            }
            if score <= alpha && alpha > -INF {
                alpha = score - delta;
            } else if score >= beta && beta < INF {
                kept.clone_from(&self.pv[0]);
                beta = score + delta;
            } else {
                return score;
            }
            delta = delta * 14 / 5;
            if delta > 1500 {
                (alpha, beta) = (-INF, INF);
            }
        }
    }

    #[inline(always)]
    fn check_limits(&mut self) {
        if self.limits.nodes.is_some_and(|n| self.nodes >= n) {
            self.aborted = self.root_depth > 1 || self.nodes > 20_000;
        } else if self.nodes & 1023 == 0 && self.root_depth > 1 {
            self.aborted |= self.stop.load(Ordering::Relaxed)
                || self.limits.hard.is_some_and(|t| self.start.elapsed() >= t);
        }
    }

    /// Steps into the position after a move.
    #[inline(always)]
    fn enter(&mut self, ply: usize, m: Move) {
        let s = &self.line[ply];
        self.table.prefetch(s.key_after(m));
        let (next, at) = (s.after(m), place(s, m));
        (self.steps[ply].made, self.steps[ply].place) = (m, at);
        self.keys.push(next.key);
        self.line[ply + 1] = next;
        self.ready[ply + 1] = false;
        self.nodes += 1;
    }

    /// The network's own score and doubt.
    fn ask(&mut self, ply: usize) -> (i32, i32) {
        let known = (0..=ply).rev().find(|&p| self.ready[p]).expect("the root is ready");
        for p in known + 1..=ply {
            let (from, to) = self.sums.split_at_mut(p);
            self.work.update(&self.net, &self.line[p - 1], &self.line[p], &from[p - 1], &mut to[0]);
            self.ready[p] = true;
        }
        let s = &self.line[ply];
        let e = self.net.judge(&self.sums[ply], Color::ALL[s.us()], stack(s));
        (e.score, e.uncertainty)
    }

    /// Where this position's errors are kept: by pawns, each side's pieces, and the last two moves.
    #[inline(always)]
    fn slots(&self, ply: usize) -> [usize; 5] {
        let s = &self.line[ply];
        let small = |key: u64| key as usize & (SLOTS - 1);
        let moves = match ply {
            0 | 1 => 0,
            _ => {
                let (a, b) = (self.steps[ply - 2].place, self.steps[ply - 1].place);
                small(((a * 800 + b) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40)
            }
        };
        let loose = match self.settings.trust_hanging > 0.0 {
            true => hanging(s, 0) | hanging(s, 1),
            false => 0,
        };
        let loose = small(loose.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40);
        [small(s.pawn_key), small(s.side_keys[0]), small(s.side_keys[1]), moves, loose]
    }

    /// The network's score, less for a long quiet spell, and with what the search has found out.
    #[inline(always)]
    fn settled(&self, ply: usize, raw: i32) -> i32 {
        let s = &self.line[ply];
        let ([p, w, b, m, h], set) = (self.slots(ply), &self.settings);
        let (t, us) = (&self.memory.wrong, s.us());
        let sides = t[1][w][us] as i32 + t[2][b][us] as i32;
        let sum = set.trust_pawns * t[0][p][us] as f32
            + set.trust_side * sides as f32
            + set.trust_hanging * t[4][h][us] as f32
            + set.trust_moves * t[3][m][us] as f32;
        let raw = raw * (200 - s.rule50.min(100) as i32) / 200;
        (raw + (sum / 128.0) as i32).clamp(-MAX_EVAL, MAX_EVAL)
    }

    fn correct(&mut self, ply: usize, error: i32, depth: i32) {
        let weight = ((depth / PLY + 1).min(16) as f32 * self.settings.trust_fast) as i32;
        let target = (error * 32).clamp(-CORRECTION_TOP, CORRECTION_TOP);
        let us = self.line[ply].us();
        let slots = self.slots(ply);
        for (t, slot) in self.memory.wrong.iter_mut().zip(slots) {
            let c = &mut t[slot][us];
            *c = ((*c as i32 * (256 - weight) + target * weight) / 256) as i16;
        }
    }

    fn is_draw(&self, ply: usize) -> bool {
        let s = &self.line[ply];
        if s.dead() {
            return true;
        }
        if s.rule50 >= 100 {
            if s.checkers == 0 {
                return true;
            }
            let mut list = MoveList::default();
            s.moves::<true>(&mut list);
            s.moves::<false>(&mut list);
            return !list.is_empty();
        }
        let last = self.keys.len() - 1;
        (4..=(s.rule50 as usize).min(last))
            .step_by(2)
            .any(|back| self.keys[last - back] == s.key && self.counts(last - back))
    }
    /// A position of the search counts as a repetition at once, one of the game if it came twice.
    fn counts(&self, i: usize) -> bool {
        self.twice.get(i).is_none_or(|&t| t)
    }
    /// Can the side to move bring back an earlier position with its next move?
    fn can_repeat(&self, ply: usize) -> bool {
        let s = &self.line[ply];
        let last = self.keys.len() - 1;
        (3..=(s.rule50 as usize).min(last)).step_by(2).any(|back| {
            let change = s.key ^ self.keys[last - back];
            let mut i = change as usize % 8192;
            while STEPS[i].0 != 0 {
                let (key, a, b) = STEPS[i];
                if key == change {
                    let (a, b) = (Square(a), Square(b));
                    return self.counts(last - back)
                        && attacks::between(a, b) & s.occ() == 0
                        && (a.bb() | b.bb()) & s.sides[s.us()] != 0;
                }
                i = (i + 1) % 8192;
            }
            false
        })
    }

    /// How far on in the first follow table the rows for attacked squares begin.
    #[inline(always)]
    fn entered(&self) -> usize {
        if self.settings.mapped_one > 0.0 {
            PLACES + 1
        } else {
            0
        }
    }

    #[inline(always)]
    fn rows(&self, ply: usize) -> Rows<'_> {
        let s = &self.line[ply];
        let back = |n: usize| ply.checked_sub(n).map_or(NOWHERE, |p| self.steps[p].place);
        Rows {
            plain: &self.memory.plain[4 * s.us()..],
            attacked: if self.settings.mapped > 0.0 { s.all_seen(1 - s.us()) } else { 0 },
            after: [&self.memory.follow[0][back(1)], &self.memory.follow[1][back(2)]],
            entered: &self.memory.follow[0][back(1) + self.entered()],
            pawns: &self.memory.pawns[s.pawn_key as usize & (PAWN_SETS - 1)],
            weights: [self.settings.weigh_one, self.settings.weigh_two, self.settings.weigh_pawns]
                .map(|w| (w * 256.0) as i32),
        }
    }

    #[inline(always)]
    fn loud_score(&self, s: &State, m: Move) -> i32 {
        let victim = s.kind_on(m.to());
        let promoted = m.promotion().map_or(0, |k| k.idx() as i32 * 1280);
        let gain = if victim < 6 { victim as i32 * 2048 } else { 0 };
        let learned = self.memory.captures[place(s, m)][self.victim(s, m)] as f32;
        let free = s.all_seen(1 - s.us()) & m.to().bb() == 0;
        gain + promoted
            + (learned * self.settings.loud_hist) as i32
            + if free { self.settings.loud_free as i32 } else { 0 }
            - s.kind_on(m.from()) as i32
    }

    /// What a capture takes, and whether that is protected if the history is to know.
    #[inline(always)]
    fn victim(&self, s: &State, m: Move) -> usize {
        let guards = if self.settings.guarded > 0.0 { s.all_seen(1 - s.us()) } else { 0 };
        s.kind_on(m.to()) + 7 * (guards >> m.to().idx() & 1) as usize
    }

    /// Is a move from the table, or from an earlier node, legal here?
    fn allows(&self, s: &State, m: Move) -> bool {
        let piece = s.at[m.from().idx()];
        if m.is_none() || piece as usize / 6 != s.us() {
            return false;
        }
        let mut list = MoveList::default();
        if m.is_quiet() {
            s.moves::<false>(&mut list);
        } else {
            s.moves::<true>(&mut list);
        }
        list.contains(&m)
    }

    fn node(
        &mut self,
        mut alpha: i32,
        mut beta: i32,
        mut depth: i32,
        ply: usize,
        cut: bool,
    ) -> i32 {
        self.pv[ply].clear();
        let floor = (self.settings.floor * PLY as f32) as i32;
        if depth < floor.max(1) {
            return self.settle(alpha, beta, ply, ply > 0 && self.steps[ply].excluded.is_none());
        }
        self.check_limits();
        if self.aborted {
            return 0;
        }
        let wide = beta - alpha > 1;
        self.seldepth = self.seldepth.max(ply);
        if ply > 0 {
            if self.is_draw(ply) {
                return 0;
            }
            if ply >= DEEPEST - 1 {
                let raw = self.ask(ply).0;
                return self.settled(ply, raw);
            }
            (alpha, beta) = (alpha.max(ply as i32 - MATE), beta.min(MATE - ply as i32 - 1));
            if alpha >= beta {
                return alpha;
            }
            if alpha < 0 && self.can_repeat(ply) {
                alpha = 0;
                if alpha >= beta {
                    return alpha;
                }
            }
        }
        let s = self.line[ply];
        let (key, in_check) = (s.key, s.checkers != 0);
        let excluded = self.steps[ply].excluded;
        let alone = excluded.is_none();
        let entry = self.table.get(key);
        if let Some(e) = entry.filter(|_| alone && !wide) {
            let t = from_table(e.score as i32, ply);
            let usable = e.bound() == EXACT
                || e.bound() == LOWER && t >= beta
                || e.bound() == UPPER && t <= alpha;
            if usable && e.depth() + PLY / 4 > depth && s.rule50 < 90 {
                return t;
            }
        }
        let first = entry.map_or(Move::NONE, |e| e.mv);
        let first = if self.allows(&s, first) { first } else { Move::NONE };
        let main_line = wide || entry.is_some_and(|e| e.main_line());

        // What the position is worth without a search.
        let (raw, doubt) = match entry {
            _ if in_check => (0, 0),
            Some(e) if e.eval as i32 != UNKNOWN => (e.eval as i32, 2 * e.doubt as i32),
            _ => {
                let e = self.ask(ply);
                self.table.note(key, e);
                e
            }
        };
        let kept = if in_check { (UNKNOWN, 0) } else { (raw, doubt) };
        let quiet_score =
            if in_check { alpha.clamp(-MAX_EVAL, MAX_EVAL) } else { self.settled(ply, raw) };
        let before = if ply >= 2 { self.steps[ply - 2].eval } else { UNKNOWN };
        self.steps[ply].eval = if in_check { before } else { quiet_score };
        let improving = !in_check && (ply >= 2 && quiet_score > before || quiet_score >= beta);

        // The parent gave this node less. Was that right, now that the scores are known?
        let reduced = self.steps[ply].reduced;
        if reduced >= PLY / 2 && !in_check && self.steps[ply - 1].eval != UNKNOWN {
            let change = quiet_score + self.steps[ply - 1].eval;
            if reduced >= 2 * PLY && change < 0 {
                depth += PLY;
            } else if !wide && depth >= 2 * PLY && change > self.settings.hind as i32 {
                depth -= PLY;
            }
        }
        // Nothing has happened for a while: this line needs less attention.
        if !wide && !in_check && alone && depth >= 3 * PLY && self.flat(quiet_score, depth, ply) {
            depth -= PLY;
        }
        // A search result is a better guess than the static score.
        let mut score = quiet_score;
        if let Some(e) = entry.filter(|_| !in_check && alone) {
            let t = from_table(e.score as i32, ply);
            let better = e.bound() == EXACT
                || e.bound() == LOWER && t > score
                || e.bound() == UPPER && t < score;
            if better && !is_mate(t) {
                score = t;
            }
        }
        if cut
            && depth >= 8 * PLY
            && alone
            && !first.is_none()
            && entry.is_some_and(|e| e.depth() + 4 * PLY <= depth)
        {
            depth -= PLY;
        }

        let (ours, theirs) = (hanging(&s, s.us()), hanging(&s, 1 - s.us()));
        let (one, other) = ((ours != 0) as i32 as f32, (theirs != 0) as i32 as f32);
        let wrong = if in_check {
            0.0
        } else {
            (quiet_score - raw * (200 - s.rule50.min(100) as i32) / 200).abs() as f32
        };
        let plies = |d: i32| d as f32 / PLY as f32;
        if !wide && !in_check && !is_mate(beta) && alone {
            // Far above beta.
            let d = plies(depth);
            let set = &self.settings;
            let margin = set.far_ply * (d - set.far_better * improving as i32 as f32)
                + set.far_hang * one
                + set.far_wrong * wrong
                + set.far_doubt * doubt as f32
                - if improving {
                    set.far_rise * (quiet_score - before).clamp(0, 100) as f32
                } else {
                    0.0
                };
            if d < set.far_reach && score as f32 - margin >= beta as f32 && !main_line {
                return score;
            }
            // Far below alpha: only captures could help.
            if d < set.low_reach
                && score
                    + (set.low_ply * d + set.low_doubt * doubt as f32 + set.low_hang * other) as i32
                    <= alpha
            {
                let t = self.settle(alpha, beta, ply, false);
                if t <= alpha {
                    return t;
                }
            }
            // Even passing the turn holds.
            let passed = ply > 0 && self.steps[ply - 1].passed;
            let clear = score >= beta + (self.settings.null_hang * one).max(0.0) as i32;
            if d >= 3.0 && clear && !passed && cut && ply > 0 && s.has_pieces(s.us()) {
                let set = &self.settings;
                let lead = ((score - beta) as f32 / set.null_step).min(3.0);
                let less = set.null_base + set.null_ply * d;
                let less =
                    if set.smooth > 0.0 { less - 0.5 + lead } else { less.floor() + lead.floor() };
                let next = s.after_null();
                self.table.prefetch(next.key);
                let step = &mut self.steps[ply];
                (step.made, step.place, step.passed) = (Move::NONE, NOWHERE, true);
                self.keys.push(next.key);
                self.line[ply + 1] = next;
                self.ready[ply + 1] = false;
                self.nodes += 1;
                let t =
                    -self.node(-beta, 1 - beta, depth - (less * PLY as f32) as i32, ply + 1, false);
                self.steps[ply].passed = false;
                self.keys.pop();
                if self.aborted {
                    return 0;
                }
                if t >= beta {
                    return if is_mate(t) { beta } else { t };
                }
                if t >= beta - self.settings.near as i32 {
                    depth -= PLY;
                }
            }
        }
        // A capture that clears beta by far in a short search very likely does in a long one.
        let high = beta + self.settings.high as i32;
        if !wide
            && !in_check
            && depth >= 4 * PLY
            && alone
            && !is_mate(beta)
            && !entry.is_some_and(|e| {
                e.depth() >= depth - 3 * PLY && from_table(e.score as i32, ply) < high
            })
        {
            let try_first = if first.is_quiet() { Move::NONE } else { first };
            let mut picker = Picker::new(try_first, false);
            while let Some((m, _)) = picker.next(&s, |m| self.loud_score(&s, m), |_| 0) {
                if !s.wins(m, high - score) {
                    continue;
                }
                self.enter(ply, m);
                let mut t = -self.settle(-high, 1 - high, ply + 1, false);
                if t >= high {
                    t = -self.node(-high, 1 - high, depth - 4 * PLY, ply + 1, !cut);
                }
                self.keys.pop();
                if self.aborted {
                    return 0;
                }
                if t >= high {
                    self.table.put(key, m, into_table(t, ply), depth - 3 * PLY, LOWER, false, kept);
                    return t;
                }
            }
        }
        if first.is_none() && depth >= 5 * PLY && alone {
            depth -= PLY;
        }
        // A reply already searched deep enough may prove that a move reaches beta.
        if self.settings.proven > 0.0
            && depth >= 2 * PLY
            && ply > 0
            && !wide
            && !in_check
            && alone
            && !is_mate(beta)
            && s.rule50 < 90
            && self.proven(&s, beta, depth, ply)
        {
            return beta;
        }

        let killers = self.steps[ply].killers;
        let hanging = if in_check { 0 } else { ours };
        let walk = self.settings.walk as i32;
        let unsafe_to = if walk > 0 { unsafe_squares(&s) } else { [0; 6] };
        let close = entry.is_some_and(|e| {
            e.bound() != NONE
                && e.depth() >= depth - 4 * PLY
                && (from_table(e.score as i32, ply) - alpha).abs() <= self.settings.close as i32
        });
        let d = plies(depth);
        let log_depth = self.logs[(depth / PLY).clamp(1, 255) as usize]
            + if depth >= PLY { (depth % PLY) as f32 / depth as f32 } else { 0.0 };
        let set = &self.settings;
        let most = (set.most_base + set.most_ply * d * d)
            * if improving { 1.0 } else { set.most_worse }
            * (1.0 + set.most_hang * one);
        // What holds for all the late moves of this node.
        let moved = if in_check || before == UNKNOWN { 0 } else { (quiet_score - before).abs() };
        let common = set.red_wrong * wrong / 100.0
            + set.red_swing * moved.min(200) as f32 / 100.0
            + set.red_checked * in_check as i32 as f32
            + set.red_deep * entry.is_some_and(|e| e.depth() >= depth) as i32 as f32
            + set.red_exact * entry.is_some_and(|e| e.bound() == EXACT) as i32 as f32
            + set.red_ours * one
            + set.red_theirs * other
            + set.red_phase * (16.0 - s.occ().count_ones() as f32) / 8.0;
        let attacked = s.all_seen(1 - s.us());
        // The two ranks before promotion.
        let near_end: u64 = if s.us() == 0 { 0x00FF_FF00_0000_0000 } else { 0x0000_0000_00FF_FF00 };
        self.steps[ply + 1].cuts = 0;
        let floor_alpha = alpha;
        let (mut best, mut best_move) = (-INF, Move::NONE);
        let (mut quiets, mut louds) = (MoveList::default(), MoveList::default());
        let (mut index, mut raised, mut skipped) = (0usize, false, false);
        let mut narrowed = false;
        if self.settings.siblings > 0.0 {
            self.steps[ply + 1].killers = [Move::NONE; 2];
        }
        let mut picker = Picker::new(first, true);
        loop {
            let rows = self.rows(ply);
            let quiet_key = |m: Move| {
                let h = rows.of(&s, m);
                let killer = match () {
                    _ if m == killers[0] => self.settings.killer as i32,
                    _ if m == killers[1] => self.settings.killer2 as i32,
                    _ => 0,
                };
                let walks = unsafe_to[s.kind_on(m.from()) % 6] >> m.to().idx() & 1;
                let pushes = s.kinds[0] & m.from().bb() != 0 && near_end & m.to().bb() != 0;
                let big = hanging & (s.kinds[3] | s.kinds[4]) & m.from().bb() != 0;
                h + killer - walk * walks as i32
                    + (self.settings.key_push * pushes as i32 as f32) as i32
                    + (self.settings.key_big * big as i32 as f32) as i32
                    + if hanging & m.from().bb() != 0 { self.settings.flee as i32 } else { 0 }
            };
            let Some((m, _)) = picker.next(&s, |m| self.loud_score(&s, m), quiet_key) else {
                break;
            };
            if m == excluded {
                continue;
            }
            let quiet = m.is_quiet();
            let h = if quiet {
                rows.of(&s, m)
            } else {
                self.memory.captures[place(&s, m)][self.victim(&s, m)] as i32
            };
            // How much of the budget a late move does not get.
            let mut less = 0.0;
            if index > 0 {
                let w = self.logs[(index + 1).min(255)];
                let set = &self.settings;
                less = set.red_base + set.red_log * log_depth * w
                    - set.red_hist * h as f32 / 10_000.0
                    - set.red_margin * (score - alpha).clamp(-480, 480) as f32 / 100.0
                    - set.red_doubt * doubt as f32 / 100.0;
                less += if cut { set.red_cut } else { 0.0 };
                less -= if wide { set.red_wide } else { 0.0 };
                less -= if improving { set.red_better } else { 0.0 };
                less += if first.is_none() { set.red_blank } else { 0.0 };
                less += if first.is_capture() { set.red_taken } else { 0.0 };
                less -= if quiet { 0.0 } else { set.red_loud };
                less += if raised { set.red_raised } else { 0.0 };
                less -= if close { set.red_close } else { 0.0 };
                less -= if main_line { set.red_line } else { 0.0 };
                let is = |x: bool| x as i32 as f32;
                less += common
                    + set.red_kids * is(self.steps[ply + 1].cuts > 2)
                    + set.red_enter * is(attacked & m.to().bb() != 0)
                    + set.red_leave * is(attacked & m.from().bb() != 0)
                    + set.red_push
                        * is(s.kinds[0] & m.from().bb() != 0 && near_end & m.to().bb() != 0)
                    + set.red_killer * is(killers.contains(&m));
                if set.red_check != 0.0 && depth >= 3 * PLY && self.gives_check(&s, m) {
                    less += set.red_check;
                }
                if !quiet {
                    less *= set.red_share;
                }
                let real = (d - 1.0 - less.max(0.0)).max(0.0);
                if ply > 0 && best > -MATE_BOUND && !in_check {
                    let holds = best >= score - set.holds as i32;
                    let below = |margin: f32| {
                        score as f32 + margin + set.fut_doubt * doubt as f32 + set.fut_hang * other
                            <= alpha as f32
                    };
                    let weak = if quiet {
                        holds && index as f32 > most
                            || !wide
                                && real < set.fut_reach
                                && below(set.fut_base + set.fut_ply * real)
                            || holds && real < set.hist_reach && (h as f32) < -set.hist_ply * d
                            || !s.wins(m, -(set.see_quiet * real * real) as i32)
                    } else {
                        let gain = GAIN[s.kind_on(m.to())] as f32;
                        !wide
                            && m.promotion().is_none()
                            && real < set.cap_reach
                            && below(
                                set.cap_base
                                    + set.cap_ply * real
                                    + set.cap_gain * gain
                                    + set.cap_hist * h as f32,
                            )
                            || d < 7.0 && !s.wins(m, -(set.see_loud * d) as i32)
                    };
                    if weak && !self.gives_check(&s, m) {
                        skipped |= quiet;
                        // This reason holds for all that are left, but not for checks.
                        if holds && index as f32 > most && !narrowed && picker.stage == QUIETS {
                            narrowed = true;
                            let this = &*self;
                            picker.keep_quiets(|m| this.gives_check(&s, m));
                        }
                        continue;
                    }
                }
            }

            // Is the first move the only good one?
            let mut more = 0;
            if m == first
                && ply > 0
                && alone
                && depth >= 7 * PLY
                && (ply as i32) < 2 * self.root_depth
            {
                let e = entry.expect("the first move came from it");
                let t = from_table(e.score as i32, ply);
                if e.bound() != UPPER && e.depth() >= depth - 3 * PLY && !is_mate(t) {
                    let target = t
                        - ((self.settings.single
                            + if main_line { self.settings.single_line } else { 0.0 })
                            * d) as i32;
                    let saved = self.steps[ply];
                    self.steps[ply].excluded = m;
                    let rest = self.node(target - 1, target, (depth - PLY) / 2, ply, cut);
                    self.steps[ply] = saved;
                    self.pv[ply].clear();
                    if self.aborted {
                        return 0;
                    }
                    if rest < target {
                        more = PLY
                            + if !wide && rest < target - self.settings.twice as i32 {
                                PLY
                            } else {
                                0
                            };
                    } else if target >= beta {
                        return target;
                    } else if rest >= beta && !is_mate(rest) {
                        return rest;
                    } else if t >= beta {
                        more = -2 * PLY;
                    } else if cut {
                        more = -PLY;
                    }
                }
            }

            let started = self.nodes;
            self.enter(ply, m);
            let mut next = depth - PLY + more;
            let mut t;
            if index == 0 {
                t = -self.node(-beta, -alpha, next, ply + 1, !wide && !cut);
            } else {
                let mut r = 0;
                if depth >= 3 * PLY {
                    r = if self.settings.smooth > 0.0 {
                        ((less + self.settings.reduce) * PLY as f32) as i32
                    } else {
                        less as i32 * PLY
                    };
                    r = r.clamp(0, (next - PLY).max(0));
                }
                self.steps[ply + 1].reduced = r;
                t = -self.node(-alpha - 1, -alpha, next - r, ply + 1, true);
                self.steps[ply + 1].reduced = 0;
                if t > alpha && r > 0 {
                    if !is_mate(t) && ply > 0 {
                        next += if t > best + self.settings.deeper as i32 { PLY } else { 0 };
                        next -= if t < best + self.settings.less as i32 { PLY } else { 0 };
                    }
                    t = -self.node(-alpha - 1, -alpha, next, ply + 1, !cut);
                }
                if t > alpha && t < beta {
                    t = -self.node(-beta, -alpha, next, ply + 1, false);
                }
            }
            self.keys.pop();
            if self.aborted {
                return 0;
            }
            if ply == 0 {
                self.spent[(m.0 & 4095) as usize] += self.nodes - started;
            }
            index += 1;
            if t > best {
                best = t;
                if t > alpha {
                    (alpha, best_move, raised) = (t, m, true);
                    if wide {
                        let (head, tail) = self.pv.split_at_mut(ply + 1);
                        head[ply].clear();
                        head[ply].push(m);
                        head[ply].extend_from_slice(&tail[0]);
                    }
                    if t >= beta {
                        self.steps[ply].cuts += 1;
                        let surprised = !in_check && quiet_score <= floor_alpha;
                        self.learn(ply, m, &quiets, &louds, depth, surprised);
                        break;
                    }
                }
            }
            if quiet && quiets.len() < 64 {
                quiets.push(m);
            } else if !quiet && louds.len() < 32 {
                louds.push(m);
            }
        }
        if index == 0 && !skipped {
            return match alone {
                false => floor_alpha,
                true if in_check => ply as i32 - MATE,
                true => 0,
            };
        }
        // One of the skipped moves would probably have kept what the position is worth.
        if skipped && best < floor_alpha {
            best = best.max(score.min(floor_alpha));
        }
        if !alone {
            return if best == -INF { floor_alpha } else { best };
        }
        let bound = match () {
            _ if best >= beta => LOWER,
            _ if best > floor_alpha => EXACT,
            _ => UPPER,
        };
        self.table.put(key, best_move, into_table(best, ply), depth, bound, main_line, kept);
        let useful = bound == EXACT
            || bound == LOWER && best > quiet_score
            || bound == UPPER && best < quiet_score;
        if !in_check && (best_move.is_none() || best_move.is_quiet()) && useful && !is_mate(best) {
            self.correct(ply, best - quiet_score, depth);
        }
        best
    }

    /// Would this legal move give check? Its reach from the new square, or a line it opens.
    #[inline(always)]
    fn gives_check(&self, s: &State, m: Move) -> bool {
        let (us, them) = (s.us(), 1 - s.us());
        let king = s.king(them);
        if m.is_castle() || m.is_ep() || m.promotion().is_some() {
            return s.after(m).checkers != 0;
        }
        let (from, to) = (m.from(), m.to());
        let occ = s.occ() & !from.bb() | to.bb();
        let kind = Kind::ALL[s.kind_on(from) % 6];
        let hits = match kind {
            Kind::Pawn => attacks::pawn(Color::ALL[us], to),
            Kind::King => 0,
            _ => attacks::piece(kind, to, occ),
        };
        if hits & king.bb() != 0 {
            return true;
        }
        let line = attacks::line(king, from);
        if line == 0 || line & to.bb() != 0 {
            return false;
        }
        // Does anything behind the piece now look at the king?
        let k = &s.kinds;
        let straight = attacks::rook(king, 0) & from.bb() != 0;
        let behind = if straight {
            attacks::rook(king, occ) & (k[3] | k[4])
        } else {
            attacks::bishop(king, occ) & (k[2] | k[4])
        };
        behind & line & s.sides[us] != 0
    }

    /// Has the score hardly moved over the last four plies?
    fn flat(&self, score: i32, depth: i32, ply: usize) -> bool {
        let Some(from) = ply.checked_sub(4) else { return false };
        let (mut low, mut high) = (score, score);
        for (i, step) in self.steps[from..ply].iter().enumerate() {
            if step.eval == UNKNOWN {
                return false;
            }
            let e = if i % 2 == 1 { -step.eval } else { step.eval };
            (low, high) = (low.min(e), high.max(e));
        }
        (high - low) * (depth / PLY) <= self.settings.flat as i32
    }

    /// Is the reply to some move already known to be good enough for us?
    fn proven(&self, s: &State, beta: i32, depth: i32, ply: usize) -> bool {
        let mut list = MoveList::default();
        s.moves::<true>(&mut list);
        s.moves::<false>(&mut list);
        for &m in list.iter() {
            self.table.prefetch(s.key_after(m));
        }
        list.iter().any(|&m| {
            self.table.get(s.key_after(m)).is_some_and(|e| {
                let t = -from_table(e.score as i32, ply + 1);
                e.bound() & UPPER != 0 && e.depth() >= depth - PLY && t >= beta && !is_mate(t)
            })
        })
    }

    /// A move refuted the opponent's last one: it and those before it change what is remembered.
    fn learn(
        &mut self,
        ply: usize,
        good: Move,
        quiets: &[Move],
        louds: &[Move],
        depth: i32,
        surprised: bool,
    ) {
        let s = self.line[ply];
        let d = depth as f32 / PLY as f32;
        let set = &self.settings;
        let loud = (set.learn_loud * d * d).min(1363.0);
        let guards = if set.guarded > 0.0 { s.all_seen(1 - s.us()) } else { 0 };
        if good.is_quiet() {
            let k = &mut self.steps[ply].killers;
            if k[0] != good {
                *k = [good, k[0]];
            }
            let size = (set.learn * d * d).min(2726.0) + set.learn_flat * d;
            let size = size.min(set.learn_top) * if surprised { 1.0 + set.surprise } else { 1.0 };
            let size = size as i32;
            let back = |n: usize| ply.checked_sub(n).map_or(NOWHERE, |p| self.steps[p].place);
            let backs = [back(1), back(2)];
            let attacked = if self.settings.mapped > 0.0 { s.all_seen(1 - s.us()) } else { 0 };
            let entered = self.entered();
            let memory = &mut self.memory;
            let pawns = &mut memory.pawns[s.pawn_key as usize & (PAWN_SETS - 1)];
            for (m, delta) in quiets.iter().map(|&m| (m, -size)).chain([(good, size)]) {
                let at = place(&s, m);
                drift(
                    &mut memory.plain[4 * s.us() + danger(attacked, m)][(m.0 & 4095) as usize],
                    delta,
                    size,
                );
                drift(&mut pawns[at], delta, size);
                let hot = (attacked >> m.to().idx() & 1) as usize * entered;
                for (table, (back, extra)) in
                    memory.follow.iter_mut().zip(backs.into_iter().zip([hot, 0]))
                {
                    if back != NOWHERE {
                        drift(&mut table[back + extra][at], delta, size);
                    }
                }
            }
        }
        let size = loud as i32;
        let good = (!good.is_quiet()).then_some((good, size));
        for (m, delta) in louds.iter().map(|&m| (m, -size)).chain(good) {
            let victim = s.kind_on(m.to()) + 7 * (guards >> m.to().idx() & 1) as usize;
            drift(&mut self.memory.captures[place(&s, m)][victim], delta, size);
        }
    }

    /// Captures only, until nothing hangs; every move when in check.
    fn settle(&mut self, mut alpha: i32, beta: i32, ply: usize, leaf: bool) -> i32 {
        self.pv[ply].clear();
        self.check_limits();
        if self.aborted {
            return 0;
        }
        self.seldepth = self.seldepth.max(ply);
        if self.is_draw(ply) {
            return 0;
        }
        if ply >= DEEPEST - 1 {
            let raw = self.ask(ply).0;
            return self.settled(ply, raw);
        }
        let key = self.line[ply].key;
        let entry = self.table.get(key);
        if let Some(e) = entry.filter(|_| beta - alpha == 1) {
            let t = from_table(e.score as i32, ply);
            if e.bound() == EXACT
                || e.bound() == LOWER && t >= beta
                || e.bound() == UPPER && t <= alpha
            {
                return t;
            }
        }
        let in_check = self.line[ply].checkers != 0;
        let (mut best, mut stand, mut kept) = (ply as i32 - MATE, 0, (UNKNOWN, 0));
        if !in_check {
            kept = match entry {
                Some(e) if e.eval as i32 != UNKNOWN => (e.eval as i32, 2 * e.doubt as i32),
                _ => {
                    let e = self.ask(ply);
                    self.table.note(key, e);
                    e
                }
            };
            stand = self.settled(ply, kept.0);
            if let Some(e) = entry {
                let t = from_table(e.score as i32, ply);
                let better = e.bound() == EXACT
                    || e.bound() == LOWER && t > stand
                    || e.bound() == UPPER && t < stand;
                if better && !is_mate(t) {
                    stand = t;
                }
            }
            // Not sure enough of this to stop here.
            let (look, doubt) = (self.settings.look as i32, kept.1);
            if look > 0 && leaf && doubt > look && stand < beta + doubt && stand + doubt > alpha {
                return self.node(alpha, beta, PLY, ply, false);
            }
            best = stand;
            if best >= beta {
                return best;
            }
            alpha = alpha.max(best);
        }
        let s = self.line[ply];
        let set = &self.settings;
        let short = (set.short + set.short_doubt * kept.1 as f32) as i32;
        // What a capture must win, in the exchange's own points, to be believed.
        let sure = if set.sure > 0.0 && !in_check && beta - alpha == 1 && !is_mate(beta) {
            ((beta - stand) as f32 + set.sure + set.sure_doubt * kept.1 as f32) / 0.6
        } else {
            1e6
        } as i32;
        let first = entry.map_or(Move::NONE, |e| e.mv);
        let first = if (in_check || !first.is_quiet()) && self.allows(&s, first) {
            first
        } else {
            Move::NONE
        };
        let mut picker = Picker::new(first, in_check);
        let mut best_move = Move::NONE;
        loop {
            let rows = self.rows(ply);
            let Some((m, _)) = picker.next(&s, |m| self.loud_score(&s, m), |m| rows.of(&s, m))
            else {
                break;
            };
            if !in_check {
                if (picker.stage == LOSING || m == first) && !s.wins(m, -self.settings.q_see as i32)
                {
                    continue;
                }
                // Too little to get back to alpha, even if the piece came for free.
                if m.promotion().is_none() && stand + short + GAIN[s.kind_on(m.to())] <= alpha {
                    continue;
                }
            }
            if sure <= 1000 && s.wins(m, sure) {
                return beta;
            }
            self.enter(ply, m);
            let t = -self.settle(-beta, -alpha, ply + 1, false);
            self.keys.pop();
            if self.aborted {
                return 0;
            }
            if t > best {
                best = t;
                if t > alpha {
                    (alpha, best_move) = (t, m);
                    if t >= beta {
                        break;
                    }
                }
            }
        }
        let bound = if best >= beta { LOWER } else { UPPER };
        self.table.put(key, best_move, into_table(best, ply), 0, bound, false, kept);
        best
    }
}

/// One side's pieces that are attacked by something cheaper, or attacked and not protected.
#[inline(always)]
fn hanging(s: &State, us: usize) -> Bitboard {
    let them = 1 - us;
    let (k, t) = (&s.kinds, &s.seen[them]);
    let bare = s.all_seen(them) & !s.all_seen(us);
    let cheaper = (k[1] | k[2]) & t[0] | k[3] & (t[0] | t[1]) | k[4] & (t[0] | t[1] | t[2]);
    s.sides[us] & !k[0] & !k[5] & (cheaper | bare)
}

/// For each of our kinds of piece, the squares where something cheaper would take it.
fn unsafe_squares(s: &State) -> [Bitboard; 6] {
    let t = &s.seen[1 - s.us()];
    [0, t[0], t[0], t[0] | t[1], t[0] | t[1] | t[2], 0]
}
