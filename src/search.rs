//! Iterative-deepening principal variation search.
use crate::board::Board;
use crate::clock::Instant;
use crate::eval::{Eval, Evaluator, MAX_EVAL};
use crate::nnue::{Accumulator, RefreshCache};
use crate::pruning::{Context, Pruning, SCALE};
use crate::tt::{Bound, Table};
use crate::types::*;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

pub const MAX_PLY: usize = 128;
pub const INF: i32 = 32_001;
pub const MATE: i32 = 32_000;
pub const MATE_BOUND: i32 = MATE - 1000;
/// A tablebase win, less the ply it is found at; above any evaluation, below mates.
pub const TB_WIN: i32 = MATE_BOUND - 1 - MAX_PLY as i32;
const HISTORY_MAX: i32 = 16_384;
/// Colour, piece and target square of a move, as one index.
const PLACES: usize = 12 * 64;
const NO_PLACE: usize = usize::MAX;
const CORRECTION_SIZE: usize = 1 << 14;
const CORRECTION_MAX: i32 = 64 * 32;
/// Correction tables: pawns, each side's other pieces, and the last two moves.
const CORRECTIONS: usize = 4;

/// Marks a cached evaluation made without its uncertainty.
const UNKNOWN: i32 = -1;

/// Time kept in reserve per move, so lag does not cause a forfeit on time.
pub const DEFAULT_MOVE_OVERHEAD_MS: u64 = 30;

#[derive(Clone, Debug, Default)]
pub struct Limits {
    pub depth: Option<i32>,
    pub nodes: Option<u64>,
    /// No new iteration starts after `soft`; the search aborts at `hard`.
    pub soft: Option<Duration>,
    pub hard: Option<Duration>,
    /// Root moves to search (UCI `go searchmoves`); empty means all of them.
    pub searchmoves: Vec<Move>,
    /// Stop once a mate in this many moves or fewer is found (UCI `go mate`).
    pub mate: Option<i32>,
}

impl Limits {
    pub fn movetime(ms: u64) -> Self {
        let t = Some(Duration::from_millis(ms.max(1)));
        Limits { soft: t, hard: t, ..Default::default() }
    }
    pub fn clock(time_ms: u64, inc_ms: u64, moves_to_go: Option<u64>, overhead_ms: u64) -> Self {
        let time = time_ms.saturating_sub(overhead_ms).max(1);
        // Most moves stop well before `soft`, so it plans for fewer moves than a
        // game has left: planning for 25 left 40% of the clock unused at move 40.
        let soft = time / moves_to_go.unwrap_or(17).clamp(2, 40) + inc_ms * 17 / 20;
        let hard = (soft * 3).min(time * 2 / 5).max(1);
        Limits {
            soft: Some(Duration::from_millis(soft.min(hard))),
            hard: Some(Duration::from_millis(hard)),
            ..Default::default()
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Report {
    pub best: Move,
    pub score: i32,
    pub depth: i32,
    pub seldepth: usize,
    pub nodes: u64,
    pub time: Duration,
    pub pv: Vec<Move>,
    pub hashfull: usize,
    /// Which line this is in a MultiPV search, from 1 (best first).
    pub multipv: usize,
}

/// Entries in each thread's evaluation cache (a power of two).
const EVAL_CACHE: usize = 1 << 18;
/// Entries in each thread's search-worthiness cache (a power of two).
const WORTH_CACHE: usize = 1 << 14;

/// A node where the search asks the search-worthiness model, with its context.
#[derive(Clone, Copy, Debug)]
pub struct Sample {
    pub board: Board,
    pub depth: i32,
    /// The node's alpha, and its static score minus alpha, for the side to move.
    pub alpha: i32,
    pub margin: i32,
    pub uncertainty: i32,
}

/// A node the search really met, searched there three ways with the same
/// window and table (`gen-worth --decide 3`): does it end above alpha when
/// searched shallower (as a dead verdict would), at its depth, and 3 deeper?
#[derive(Clone, Copy, Debug)]
pub struct Probe {
    pub sample: Sample,
    pub reduced: bool,
    pub normal: bool,
    pub deeper: bool,
}

/// What a node's search returned, recorded while sampling: with the window it
/// was searched in, the score is exact, a lower bound or an upper bound.
#[derive(Clone, Copy, Debug)]
pub struct NodeResult {
    pub hash: u64,
    pub depth: i8,
    pub bound: Bound,
    pub score: i32,
}
/// Node results are kept up to this remaining depth.
pub const RESULT_MAX_DEPTH: i32 = 16;
const MAX_RESULTS: usize = 1 << 23;
const MAX_SAMPLES: usize = 1 << 18;
const WORTH_MIN_DEPTH: i32 = 2;
const WORTH_MAX_DEPTH: i32 = 10;
const WORTH_DEPTHS: std::ops::RangeInclusive<i32> = WORTH_MIN_DEPTH..=WORTH_MAX_DEPTH;
const WORTH_BUCKETS: usize = (WORTH_MAX_DEPTH - WORTH_MIN_DEPTH + 1) as usize;

/// Model verdicts at the remaining search depth, before any dead-position reduction.
#[derive(Clone, Copy, Default)]
pub(crate) struct WorthCounts {
    pub worthy: u64,
    pub dead: u64,
    pub unsure: u64,
}

impl WorthCounts {
    pub fn add(&mut self, other: Self) {
        self.worthy += other.worthy;
        self.dead += other.dead;
        self.unsure += other.unsure;
    }
}

pub struct Searcher {
    pub tt: Arc<Table>,
    /// Extra searchers that share the table, one per extra thread.
    helpers: Vec<Searcher>,
    pub evaluator: Evaluator,
    pub pruning: Pruning,
    /// The search-worthiness model: positions it calls worthy are never pruned.
    pub worth: Option<Arc<crate::worth::Worth>>,
    /// How a dead verdict is used: 0 searches the node shallower; 1 does too,
    /// but at most once on any path from the root; 2 keeps the node's depth and
    /// reduces its late moves one ply more instead; 4 searches it shallower and
    /// again at full depth when that would change the parent's choice; 5 asks
    /// it about each move instead (a move model, `gen-worth --decide 4`) and
    /// leaves out the moves it calls dead, alongside the usual pruning; 6 does
    /// the same in place of the usual move pruning; 3 (a control) ignores the
    /// model and calls `worth_random` nodes in 1000 dead at random.
    pub worth_mode: u8,
    /// For mode 3: how many nodes in 1000 are called dead.
    pub worth_random: u64,
    /// Whether a node on the path to this ply was searched shallower as dead.
    worth_path: [bool; MAX_PLY + 2],
    /// Moves the move pruner (modes 5 and 6) left out, for reports.
    pub moves_pruned: u64,
    /// The move pruner leaves a dead move out only with at most this many plies
    /// left; higher up it reduces it instead.
    pub worth_prune_depth: i32,
    /// Set while a dead node at this ply is searched shallower first (mode 4).
    worth_verify: [bool; MAX_PLY + 2],
    worth_counts: [WorthCounts; WORTH_BUCKETS],
    /// How many best lines to search and report (UCI `MultiPV`). Helper
    /// threads keep 1: they only fill the shared table.
    pub multipv: usize,
    /// Root moves left out of the current MultiPV line: the earlier lines' moves.
    root_skip: Vec<Move>,
    pub stop: Arc<AtomicBool>,
    /// Set while thinking on the opponent's time: time limits wait until it clears.
    pub ponder: Arc<AtomicBool>,
    pondering: bool,
    history: Box<[[[i32; 64]; 64]; 2]>,
    /// How well captures have done, by moving piece, target square and victim.
    captures: Vec<i16>,
    /// How well a move follows the one played one or two plies earlier.
    follow: Vec<i16>,
    /// How far static scores have been off, by pawn structure.
    correction: Vec<[i16; 2]>,
    killers: [[Move; 2]; MAX_PLY + 2],
    /// What was played at each ply, and any move left out of the search there.
    places: [usize; MAX_PLY + 2],
    /// Plies where passing is being checked against real moves, so not tried again.
    no_null: [bool; MAX_PLY + 2],
    excluded: [Move; MAX_PLY + 2],
    root_depth: i32,
    evals: [i32; MAX_PLY + 2],
    /// The late-move reduction each node was searched with (0 if none).
    reductions: [i32; MAX_PLY + 2],
    acc: Vec<Accumulator>,
    refresh: RefreshCache,
    /// Boards on the current line, and which of them have an accumulator.
    line: Vec<Board>,
    ready: Vec<bool>,
    /// The search-worthiness network's own accumulators (version 3 models),
    /// kept up to date lazily like the evaluator's.
    worth_acc: Vec<Accumulator>,
    worth_ready: Vec<bool>,
    worth_refresh: RefreshCache,
    /// When set, every position the search-worthiness model would be asked
    /// about is kept here (for `gen-worth`, which labels them).
    pub sampling: bool,
    /// When nonzero, about one asked node in this many is probed (see Probe),
    /// at most `probe_cap` of each depth per search.
    pub probing: u64,
    pub probe_cap: usize,
    pub probes: Vec<Probe>,
    probe_rng: u64,
    in_probe: bool,
    probe_count: [usize; 16],
    pub samples: Vec<Sample>,
    /// While sampling, what every node at remaining depth 1..=RESULT_MAX_DEPTH returned.
    pub results: Vec<NodeResult>,
    /// Each node's remaining depth once extensions and hindsight are applied.
    node_depth: [i32; MAX_PLY + 2],
    keys: Vec<u64>,
    pv: Vec<Vec<Move>>,
    limits: Limits,
    start: Instant,
    nodes: u64,
    /// `nodes` as other threads may see it, refreshed every 1024 nodes.
    shown_nodes: Arc<AtomicU64>,
    /// The helpers' `shown_nodes`, so that reports count every thread.
    helper_nodes: Vec<Arc<AtomicU64>>,
    seldepth: usize,
    aborted: bool,
    /// Raw evaluations by position hash; see `evaluate`.
    eval_cache: Vec<(u64, Eval)>,
    /// Doubletake networks: how far from the window the glance may land, in
    /// percent of its own expected error, for search to look again.
    pub gate: i32,
    /// If above zero, a fixed distance in centipawns instead: the control that
    /// shows whether the network's own error is the better judge.
    pub fixed_gate: i32,
    /// Second looks taken and glances they were chosen from.
    pub looks: [u64; 2],
    /// Whether each cached evaluation is already a second look.
    looked: Vec<bool>,
    /// The move pruner's probability by position hash (context-free models
    /// only), and which model filled it: positions recur every iteration. It
    /// holds only the probability, since a cache of first-layer sums (4 MB)
    /// pushed the search's own data out of the CPU cache.
    worth_cache: Vec<(u64, f32)>,
    worth_owner: usize,
    /// The network the cached scores came from (0 for the classic evaluation).
    cache_owner: usize,
}

pub fn is_mate(score: i32) -> bool {
    score.abs() >= MATE_BOUND
}

/// Mate distance in moves, signed, if the score is a mate score.
pub fn mate_in(score: i32) -> Option<i32> {
    is_mate(score).then(|| {
        let plies = MATE - score.abs();
        (plies + 1) / 2 * score.signum()
    })
}

fn to_tt(score: i32, ply: usize) -> i32 {
    if is_mate(score) {
        score + score.signum() * ply as i32
    } else {
        score
    }
}
fn from_tt(score: i32, ply: usize) -> i32 {
    if is_mate(score) {
        score - score.signum() * ply as i32
    } else {
        score
    }
}

impl Searcher {
    pub fn new(hash_mb: usize, evaluator: Evaluator) -> Self {
        Searcher {
            tt: Arc::new(Table::new(hash_mb)),
            helpers: Vec::new(),
            looked: vec![false; if evaluator.looks_twice() { EVAL_CACHE } else { 0 }],
            evaluator,
            pruning: Pruning::builtin(),
            worth: None,
            worth_mode: 0,
            worth_random: 400,
            worth_path: [false; MAX_PLY + 2],
            worth_verify: [false; MAX_PLY + 2],
            moves_pruned: 0,
            worth_prune_depth: 4,
            worth_counts: [WorthCounts::default(); WORTH_BUCKETS],
            eval_cache: filled(EVAL_CACHE, (0, Eval { score: 0, uncertainty: 0 })),
            gate: 100,
            fixed_gate: 0,
            looks: [0; 2],
            worth_cache: vec![(0, 0.0); WORTH_CACHE],
            worth_owner: usize::MAX,
            cache_owner: usize::MAX,
            multipv: 1,
            root_skip: Vec::new(),
            stop: Arc::new(AtomicBool::new(false)),
            ponder: Arc::new(AtomicBool::new(false)),
            pondering: false,
            history: Box::new([[[0; 64]; 64]; 2]),
            captures: vec![0; PLACES * 6],
            follow: filled(2 * PLACES * PLACES, 0),
            correction: vec![[0; 2]; CORRECTIONS * CORRECTION_SIZE],
            killers: [[Move::NONE; 2]; MAX_PLY + 2],
            places: [NO_PLACE; MAX_PLY + 2],
            excluded: [Move::NONE; MAX_PLY + 2],
            no_null: [false; MAX_PLY + 2],
            root_depth: 0,
            evals: [0; MAX_PLY + 2],
            reductions: [0; MAX_PLY + 2],
            acc: vec![Accumulator::default(); MAX_PLY + 2],
            refresh: RefreshCache::default(),
            line: vec![Board::startpos(); MAX_PLY + 2],
            ready: vec![false; MAX_PLY + 2],
            worth_acc: vec![Accumulator::default(); MAX_PLY + 2],
            worth_ready: vec![false; MAX_PLY + 2],
            worth_refresh: RefreshCache::default(),
            sampling: false,
            probing: 0,
            probe_cap: 40,
            probes: Vec::new(),
            probe_rng: 0x2545_F491_4F6C_DD1D,
            in_probe: false,
            probe_count: [0; 16],
            samples: Vec::new(),
            results: Vec::new(),
            node_depth: [0; MAX_PLY + 2],
            keys: Vec::new(),
            pv: vec![Vec::new(); MAX_PLY + 2],
            limits: Limits::default(),
            start: Instant::now(),
            nodes: 0,
            shown_nodes: Arc::default(),
            helper_nodes: Vec::new(),
            seldepth: 0,
            aborted: false,
        }
    }

    pub fn clear(&mut self) {
        self.probe_count = [0; 16];
        self.tt.clear();
        self.clear_history();
        self.helpers.iter_mut().for_each(Searcher::clear_history);
    }

    fn clear_history(&mut self) {
        *self.history = [[[0; 64]; 64]; 2];
        self.captures.fill(0);
        self.follow.fill(0);
        self.correction.fill([0; 2]);
    }

    /// Uses `n` threads from now on. Data generation relies on the default, one.
    pub fn set_threads(&mut self, n: usize) {
        self.helpers.clear();
        for _ in 1..n {
            let mut s = Searcher::new(1, self.evaluator.clone());
            s.tt = self.tt.clone();
            self.helpers.push(s);
        }
        self.helper_nodes = self.helpers.iter().map(|h| h.shown_nodes.clone()).collect();
    }

    pub fn set_hash(&mut self, megabytes: usize) {
        self.tt = Arc::new(Table::new(megabytes));
        self.helpers.iter_mut().for_each(|h| h.tt = self.tt.clone());
    }

    /// Searches `board`. `history` holds the hashes of earlier game positions.
    /// Clearing `stop` beforehand is the caller's job.
    pub fn search(
        &mut self,
        board: &Board,
        history: &[u64],
        limits: Limits,
        mut info: impl FnMut(&Report),
    ) -> Report {
        if self.worth.is_some() {
            self.worth_counts.fill(WorthCounts::default());
        }
        self.tt.new_search();
        // In a timed search with tablebases, the tables pick the move outright,
        // unless the root moves are restricted.
        if limits.hard.is_some()
            && limits.searchmoves.is_empty()
            && !self.ponder.load(Ordering::Relaxed)
        {
            if let Some((m, wdl, _)) = crate::syzygy::probe_root(board) {
                use crate::syzygy::Wdl;
                let score = match wdl {
                    Wdl::Win => TB_WIN - 1,
                    Wdl::CursedWin => 1,
                    Wdl::Draw => 0,
                    Wdl::BlessedLoss => -1,
                    Wdl::Loss => -TB_WIN + 1,
                };
                let report = Report {
                    best: m,
                    score,
                    depth: 1,
                    pv: vec![m],
                    multipv: 1,
                    ..Default::default()
                };
                info(&report);
                return report;
            }
        }
        if self.helpers.is_empty() {
            return self.run(board, history, limits, info);
        }
        let mut helpers = std::mem::take(&mut self.helpers);
        let done = Arc::new(AtomicBool::new(false));
        let report = std::thread::scope(|scope| {
            for h in &mut helpers {
                h.shown_nodes.store(0, Ordering::Relaxed);
                h.evaluator = self.evaluator.clone();
                h.gate = self.gate;
                h.fixed_gate = self.fixed_gate;
                h.worth = self.worth.clone();
                h.worth_mode = self.worth_mode;
                h.worth_random = self.worth_random;
                h.worth_prune_depth = self.worth_prune_depth;
                h.pruning = self.pruning;
                h.stop = done.clone();
                let helper_limits = Limits {
                    depth: limits.depth,
                    searchmoves: limits.searchmoves.clone(),
                    ..Default::default()
                };
                scope.spawn(move || {
                    if h.worth.is_some() {
                        h.worth_counts.fill(WorthCounts::default());
                    }
                    h.run(board, history, helper_limits, |_| {})
                });
            }
            let report = self.run(board, history, limits, info);
            done.store(true, Ordering::Relaxed);
            report
        });
        if self.worth.is_some() {
            for h in &helpers {
                for (counts, helper) in self.worth_counts.iter_mut().zip(h.worth_counts) {
                    counts.add(helper);
                }
            }
        }
        self.helpers = helpers;
        Report { nodes: self.nodes + self.helpers.iter().map(|h| h.nodes).sum::<u64>(), ..report }
    }

    pub(crate) fn worth_counts(&self) -> impl Iterator<Item = (i32, WorthCounts)> + '_ {
        WORTH_DEPTHS.zip(self.worth_counts)
    }

    fn run(
        &mut self,
        board: &Board,
        history: &[u64],
        limits: Limits,
        mut info: impl FnMut(&Report),
    ) -> Report {
        self.prepare(board, history, limits);
        let mut report = Report { multipv: 1, ..Default::default() };
        // The root moves allowed by `searchmoves`; MultiPV lines come from these only.
        let legal = self.root_moves(board);
        let Some(&first) = legal.first() else { return report };
        report.best = first;
        let max_depth = self.limits.depth.unwrap_or(100).clamp(1, 100);
        let (mut stable, mut best_before, mut last_score) = (0usize, Move::NONE, 0);
        // MultiPV: each line's last score, for its aspiration window.
        let lines = self.multipv.clamp(1, legal.len());
        let mut line_scores = vec![0; lines];
        for depth in 1..=max_depth {
            self.root_depth = depth;
            self.root_skip.clear();
            let mut score = self.aspiration(board, depth, report.score);
            // A partial iteration is still usable: it starts with the old best move.
            if let Some(&best) = self.pv[0].first() {
                report.best = best;
                report.pv.clone_from(&self.pv[0]);
                if !self.aborted {
                    report.score = score;
                    report.depth = depth;
                }
            }
            report.nodes = self.all_nodes();
            report.seldepth = self.seldepth;
            report.time = self.start.elapsed();
            report.hashfull = self.tt.fill();
            if self.aborted {
                break;
            }
            if lines > 1 {
                // The next lines leave out the moves of the lines before them.
                let mut found = vec![(score, report.pv.clone())];
                for &prev in &line_scores[1..] {
                    let Some(&m) = found.last().and_then(|line| line.1.first()) else { break };
                    self.root_skip.push(m);
                    let s = self.aspiration(board, depth, prev);
                    if self.aborted || self.pv[0].is_empty() {
                        break;
                    }
                    found.push((s, self.pv[0].clone()));
                }
                self.root_skip.clear();
                // A later line can come out higher; best first, as GUIs expect.
                found.sort_by_key(|line| std::cmp::Reverse(line.0));
                (score, report.pv) = found[0].clone();
                (report.score, report.best) = (score, report.pv[0]);
                report.nodes = self.all_nodes();
                report.time = self.start.elapsed();
                for (k, (s, pv)) in found.into_iter().enumerate() {
                    line_scores[k] = s;
                    let best = pv[0];
                    info(&Report { best, score: s, pv, multipv: k + 1, ..report.clone() });
                }
                if self.aborted {
                    break;
                }
            } else {
                info(&report);
            }
            // With a clock, spend less when the best move keeps its place and
            // more when it changes or the score drops.
            let (clock, soft) = (self.limits.soft != self.limits.hard, self.limits.soft);
            stable = if Some(best_before) == report.pv.first().copied() { stable + 1 } else { 0 };
            best_before = report.best;
            let mut scale = 1.0;
            if clock && depth >= 6 {
                scale = [1.6, 1.25, 1.0, 0.85, 0.75][stable.min(4)];
                scale *= 1.0
                    + ((last_score - report.score) as f64 / (SCALE as f64 * 100.0)).clamp(0.0, 0.6);
            }
            last_score = report.score;
            self.check_ponder();
            let elapsed = self.start.elapsed().as_secs_f64();
            if !self.pondering && soft.is_some_and(|t| elapsed >= t.as_secs_f64() * 0.6 * scale) {
                break;
            }
            if is_mate(score) && MATE - score.abs() <= depth / 2 && self.limits.depth.is_none() {
                break;
            }
            let wanted = self.limits.mate;
            if wanted.is_some_and(|n| mate_in(report.score).is_some_and(|m| (1..=n).contains(&m))) {
                break;
            }
        }
        report
    }

    /// The legal moves of `board`, keeping only `searchmoves` when that is set.
    fn root_moves(&self, board: &Board) -> MoveList {
        let moves = board.legal_moves();
        if self.limits.searchmoves.is_empty() {
            return moves;
        }
        let mut kept = MoveList::default();
        for &m in moves.iter().filter(|m| self.limits.searchmoves.contains(m)) {
            kept.push(m);
        }
        kept
    }

    /// The score of a null-window search of `board` around `alpha` to `depth`
    /// (above `alpha` or not), for labelling moves (`gen-worth --decide 4`);
    /// None when it needs more than `nodes`.
    pub fn window(
        &mut self,
        board: &Board,
        history: &[u64],
        alpha: i32,
        depth: i32,
        nodes: u64,
    ) -> Option<i32> {
        let limits = Limits { depth: Some(depth), nodes: Some(nodes), ..Default::default() };
        self.prepare(board, history, limits);
        self.root_depth = depth;
        let s = self.negamax(board, alpha, alpha + 1, depth, 0, false);
        (!self.aborted).then_some(s)
    }

    /// Sets up a search from `board`: limits, counters, repetition keys, accumulators.
    fn prepare(&mut self, board: &Board, history: &[u64], limits: Limits) {
        self.start = Instant::now();
        self.pondering = self.ponder.load(Ordering::Relaxed);
        self.limits = limits;
        self.nodes = 0;
        self.moves_pruned = 0;
        self.seldepth = 0;
        self.aborted = false;
        self.killers = [[Move::NONE; 2]; MAX_PLY + 2];
        self.excluded = [Move::NONE; MAX_PLY + 2];
        self.no_null = [false; MAX_PLY + 2];
        self.keys = history.to_vec();
        self.keys.push(board.hash);
        let owner = self.evaluator.network().map_or(0, |n| n as *const _ as usize);
        if owner != self.cache_owner {
            self.eval_cache.iter_mut().for_each(|e| e.0 = 0);
            self.cache_owner = owner;
            self.looked = vec![false; if self.evaluator.looks_twice() { EVAL_CACHE } else { 0 }];
        }
        let worth_owner = self.worth.as_ref().map_or(0, |w| Arc::as_ptr(w) as usize);
        if worth_owner != self.worth_owner {
            self.worth_cache.iter_mut().for_each(|e| e.0 = 0);
            self.worth_owner = worth_owner;
        }
        if let Some(net) = self.evaluator.network() {
            self.acc[0] = net.refresh(board);
            // Saved accumulators may belong to a network loaded since.
            self.refresh = RefreshCache::default();
            self.line[0] = *board;
            self.ready[0] = true;
        }
        if let Some(own) = self.worth.as_ref().and_then(|w| w.own.as_ref()) {
            self.worth_acc[0] = own.ft.refresh(board);
            self.worth_refresh = RefreshCache::default();
            self.line[0] = *board;
            self.worth_ready[0] = true;
        }
    }

    fn aspiration(&mut self, board: &Board, depth: i32, prev: i32) -> i32 {
        let (mut delta, growth) = self.pruning.window();
        let (mut alpha, mut beta) =
            if depth >= 5 { (prev - delta, prev + delta) } else { (-INF, INF) };
        // Kept if a fail-low re-search is aborted before finding a move.
        let mut best_pv = Vec::new();
        loop {
            alpha = alpha.max(-INF);
            beta = beta.min(INF);
            let score = self.negamax(board, alpha, beta, depth, 0, false);
            if self.aborted {
                if self.pv[0].is_empty() {
                    self.pv[0] = best_pv;
                }
                return score;
            }
            if score <= alpha && alpha > -INF {
                alpha = score - delta;
            } else if score >= beta && beta < INF {
                best_pv.clone_from(&self.pv[0]);
                beta = score + delta;
            } else {
                return score;
            }
            delta = (delta as f32 * growth) as i32;
            if delta > 1500 {
                (alpha, beta) = (-INF, INF);
            }
        }
    }

    /// Positions searched so far by every thread.
    fn all_nodes(&self) -> u64 {
        self.nodes + self.helper_nodes.iter().map(|n| n.load(Ordering::Relaxed)).sum::<u64>()
    }

    fn check_limits(&mut self) {
        if self.aborted {
            return;
        }
        let out_of_nodes = self.limits.nodes.is_some_and(|n| self.nodes >= n);
        if self.nodes & 1023 == 0 {
            self.shown_nodes.store(self.nodes, Ordering::Relaxed);
            self.check_ponder();
        }
        let out_of_time = self.nodes & 1023 == 0
            && (self.stop.load(Ordering::Relaxed)
                || !self.pondering && self.limits.hard.is_some_and(|t| self.start.elapsed() >= t));
        self.aborted = out_of_nodes || out_of_time;
    }

    /// When the opponent plays the expected move, the clock starts now.
    fn check_ponder(&mut self) {
        if self.pondering && !self.ponder.load(Ordering::Relaxed) {
            self.pondering = false;
            self.start = Instant::now();
        }
    }

    fn is_draw(&self, board: &Board) -> bool {
        if board.insufficient_material() {
            return true;
        }
        if board.halfmove >= 100 {
            return !board.in_check() || !board.legal_moves().is_empty();
        }
        let last = self.keys.len() - 1;
        let span = (board.halfmove as usize).min(last);
        (4..=span).step_by(2).any(|back| self.keys[last - back] == board.hash)
    }

    fn evaluate(&mut self, board: &Board, ply: usize) -> Eval {
        // Positions recur through transpositions and every iteration, so raw
        // network scores are kept by hash: a hit skips the network entirely.
        let slot = board.hash as usize & (EVAL_CACHE - 1);
        let e = match self.eval_cache[slot] {
            (key, e) if key == board.hash && e.uncertainty != UNKNOWN => e,
            _ => {
                let e = self.network_eval(board, ply);
                self.eval_cache[slot] = (board.hash, e);
                if let Some(l) = self.looked.get_mut(slot) {
                    *l = false;
                }
                e
            }
        };
        Eval { score: self.adjust(board, ply, e.score), ..e }
    }

    /// Like `evaluate`, for a search that only needs to know where the score
    /// stands against `alpha` and `beta`. A Doubletake network looks again if
    /// its glance is closer to either than its own expected error.
    fn evaluate_for(&mut self, board: &Board, ply: usize, alpha: i32, beta: i32) -> Eval {
        let glance = self.evaluate(board, ply);
        if self.looked.is_empty() {
            return glance;
        }
        let slot = board.hash as usize & (EVAL_CACHE - 1);
        self.looks[1] += 1;
        let off = (glance.score - beta).max(alpha - glance.score);
        let reach = match self.fixed_gate {
            0 => self.gate * glance.uncertainty,
            fixed => fixed * 100,
        };
        if self.looked[slot] || off * 100 >= reach {
            return glance;
        }
        self.looks[0] += 1;
        self.sync_accumulators(ply);
        let first = self.eval_cache[slot].1;
        let net = self.evaluator.network().expect("only a network looks twice");
        let e = net.look_again(&self.acc[ply], board, first);
        self.eval_cache[slot] = (board.hash, e);
        self.looked[slot] = true;
        Eval { score: self.adjust(board, ply, e.score), ..e }
    }

    /// The score of `evaluate`, for quiescence, which has no use for the uncertainty.
    fn evaluate_score(&mut self, board: &Board, ply: usize) -> i32 {
        let slot = board.hash as usize & (EVAL_CACHE - 1);
        let score = match self.eval_cache[slot] {
            (key, e) if key == board.hash => e.score,
            _ => {
                self.sync_accumulators(ply);
                let score = self.evaluator.score(board, &self.acc[ply]);
                self.eval_cache[slot] = (board.hash, Eval { score, uncertainty: UNKNOWN });
                score
            }
        };
        self.adjust(board, ply, score)
    }

    /// The network's score corrected for the fifty-move count and
    /// what the search has learned about similar positions.
    fn adjust(&self, board: &Board, ply: usize, score: i32) -> i32 {
        let score = score * (200 - board.halfmove.min(100) as i32) / 200;
        (score + self.correction_value(board, ply)).clamp(-MAX_EVAL, MAX_EVAL)
    }

    fn network_eval(&mut self, board: &Board, ply: usize) -> Eval {
        self.sync_accumulators(ply);
        self.evaluator.evaluate(board, &self.acc[ply])
    }

    /// Accumulators are brought up to date only when something reads them.
    fn sync_accumulators(&mut self, ply: usize) {
        if let Evaluator::Nnue(net) = &self.evaluator {
            let known = (0..=ply).rev().find(|&p| self.ready[p]).expect("the root is ready");
            for p in known + 1..=ply {
                let (prev, next) = self.acc.split_at_mut(p);
                let (old, new) = (&self.line[p - 1], &self.line[p]);
                net.update(&prev[p - 1], old, new, &mut next[0], &mut self.refresh);
                self.ready[p] = true;
            }
        }
    }

    /// The search-worthiness model's verdict on this position: worthy (prune
    /// nothing), dead (search shallower) or unsure.
    fn verdict(
        &mut self,
        board: &Board,
        ply: usize,
        context: &[f32; crate::worth::CONTEXT],
    ) -> crate::worth::Verdict {
        use crate::worth::Verdict;
        let Some(w) = self.worth.clone() else { return Verdict::Unsure };
        let slot = board.hash as usize & (WORTH_CACHE - 1);
        let free = w.context_free();
        if free && self.worth_cache[slot].0 == board.hash {
            return w.judge(self.worth_cache[slot].1);
        }
        if let Some(own) = &w.own {
            let known = (0..=ply).rev().find(|&p| self.worth_ready[p]).expect("the root is ready");
            for p in known + 1..=ply {
                let (prev, next) = self.worth_acc.split_at_mut(p);
                let (old, new) = (&self.line[p - 1], &self.line[p]);
                own.ft.update(&prev[p - 1], old, new, &mut next[0], &mut self.worth_refresh);
                self.worth_ready[p] = true;
            }
            let first = own.first(&self.worth_acc[ply], board);
            if free {
                // Only the probability is kept: 12 bytes an entry, so the cache
                // stays small enough not to push the search's own data out.
                let p = w.probabilities(&first, context)[0];
                self.worth_cache[slot] = (board.hash, p);
                return w.judge(p);
            }
            return w.decide(&first, context);
        }
        let Evaluator::Nnue(net) = &self.evaluator else { return Verdict::Unsure };
        if net.hidden != w.hidden {
            return Verdict::Unsure;
        }
        self.sync_accumulators(ply);
        w.verdict(&self.acc[ply], board)
    }

    /// Starts loading what the search will ask first about the position with this hash.
    #[inline]
    fn prefetch(&self, hash: u64) {
        self.tt.prefetch(hash);
        crate::tt::prefetch(&self.eval_cache[hash as usize & (EVAL_CACHE - 1)]);
    }

    fn enter(&mut self, new: &Board, ply: usize) {
        self.nodes += 1;
        self.keys.push(new.hash);
        self.line[ply + 1] = *new;
        self.ready[ply + 1] = false;
        self.worth_ready[ply + 1] = false;
    }

    /// Where this position's entries sit in the correction tables: its pawn
    /// structure, White's and Black's other pieces, and the two moves that led
    /// here (slot 0 of the last table when they are unknown).
    fn correction_slots(&self, board: &Board, ply: usize) -> [usize; CORRECTIONS] {
        let others =
            |c| (board.color(c) & !board.bb(c, Kind::Pawn)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let mix = |h: u64| ((h ^ h >> 29).wrapping_mul(0xBF58_476D_1CE4_E5B9) >> 50) as usize;
        let moves = match (
            ply.checked_sub(2).map(|p| self.places[p]),
            ply.checked_sub(1).map(|p| self.places[p]),
        ) {
            (Some(a), Some(b)) if a != NO_PLACE && b != NO_PLACE => {
                mix((a * PLACES + b) as u64 ^ 0xA5A5_5A5A)
            }
            _ => 0,
        };
        [
            pawn_slot(board),
            CORRECTION_SIZE + mix(others(Color::White)),
            2 * CORRECTION_SIZE + mix(others(Color::Black).rotate_left(17)),
            3 * CORRECTION_SIZE + moves,
        ]
    }

    /// The learned correction to the network's score, in centipawns: pawns count
    /// double, the other three tables once each.
    fn correction_value(&self, board: &Board, ply: usize) -> i32 {
        let stm = board.stm.idx();
        let [p, w, b, m] =
            self.correction_slots(board, ply).map(|i| self.correction[i][stm] as i32);
        (2 * p + w + b + m) / 128
    }

    /// Moves every correction for this position towards what search found.
    fn correct(&mut self, board: &Board, ply: usize, error: i32, depth: i32) {
        let weight = (depth + 1).min(16);
        let target = (error * 32).clamp(-CORRECTION_MAX, CORRECTION_MAX);
        let stm = board.stm.idx();
        for i in self.correction_slots(board, ply) {
            let c = &mut self.correction[i][stm];
            *c = ((*c as i32 * (256 - weight) + target * weight) / 256) as i16;
        }
    }

    fn place(board: &Board, m: Move) -> usize {
        let kind = board.kind_at(m.from()).map_or(0, |k| k.idx());
        (board.stm.idx() * 6 + kind) * 64 + m.to().idx()
    }

    fn follow_slot(&self, ply: usize, back: usize, place: usize) -> Option<usize> {
        let before = *self.places.get(ply.checked_sub(back)?)?;
        (before != NO_PLACE).then(|| ((back - 1) * PLACES + before) * PLACES + place)
    }

    /// Everything known about how well a quiet move has done.
    fn quiet_history(&self, board: &Board, m: Move, ply: usize) -> i32 {
        self.quiet_tables(board, ply).score(board, m)
    }

    /// The parts of the history tables that matter at this node.
    fn quiet_tables(&self, board: &Board, ply: usize) -> QuietTables<'_> {
        let follow = |back| {
            let i = self.follow_slot(ply, back, 0)?;
            self.follow[i..].first_chunk()
        };
        QuietTables { plain: &self.history[board.stm.idx()], follow: [follow(1), follow(2)] }
    }

    #[inline(always)]
    fn negamax(
        &mut self,
        board: &Board,
        alpha: i32,
        beta: i32,
        depth: i32,
        ply: usize,
        cut_node: bool,
    ) -> i32 {
        if !self.sampling {
            return self.node(board, alpha, beta, depth, ply, cut_node);
        }
        self.node_depth[ply] = 0;
        let s = self.node(board, alpha, beta, depth, ply, cut_node);
        let d = self.node_depth[ply];
        if !self.aborted
            && ply > 0
            && (1..=RESULT_MAX_DEPTH).contains(&d)
            && self.excluded[ply].is_none()
            && !is_mate(s)
            && self.results.len() < MAX_RESULTS
        {
            let bound = if s >= beta {
                Bound::Lower
            } else if s <= alpha {
                Bound::Upper
            } else {
                Bound::Exact
            };
            self.results.push(NodeResult { hash: board.hash, depth: d as i8, bound, score: s });
        }
        s
    }

    fn node(
        &mut self,
        board: &Board,
        mut alpha: i32,
        mut beta: i32,
        mut depth: i32,
        ply: usize,
        cut_node: bool,
    ) -> i32 {
        self.pv[ply].clear();
        let in_check = board.in_check();
        self.node_depth[ply] = depth;
        if depth <= 0 {
            return self.quiesce(board, alpha, beta, ply);
        }
        self.check_limits();
        if self.aborted {
            return 0;
        }
        let pv_node = beta - alpha > 1;
        self.seldepth = self.seldepth.max(ply);
        if ply > 0 {
            if self.is_draw(board) {
                return 0;
            }
            if ply >= MAX_PLY - 1 {
                return self.evaluate(board, ply).score;
            }
            alpha = alpha.max(-MATE + ply as i32);
            beta = beta.min(MATE - ply as i32 - 1);
            if alpha >= beta {
                return alpha;
            }
        }

        let excluded = self.excluded[ply];
        let entry = self.tt.get(board.hash);
        if let Some(e) = entry.filter(|_| excluded.is_none()) {
            let s = from_tt(e.score as i32, ply);
            let usable = match e.bound {
                Bound::Exact => true,
                Bound::Lower => s >= beta,
                Bound::Upper => s <= alpha,
                Bound::None => false,
            };
            if !pv_node && usable && e.depth as i32 >= depth && board.halfmove < 90 {
                return s;
            }
        }
        let tt_move = entry.map_or(Move::NONE, |e| e.mv);

        // Few pieces left: the tablebases know the result.
        if ply > 0 && excluded.is_none() {
            if let Some(wdl) = crate::syzygy::probe_wdl(board) {
                use crate::syzygy::Wdl;
                let win = TB_WIN - ply as i32;
                let (score, bound) = match wdl {
                    Wdl::Win => (win, Bound::Lower),
                    Wdl::Loss => (-win, Bound::Upper),
                    Wdl::CursedWin => (1, Bound::Exact),
                    Wdl::BlessedLoss => (-1, Bound::Exact),
                    Wdl::Draw => (0, Bound::Exact),
                };
                let cut = match bound {
                    Bound::Lower => score >= beta,
                    Bound::Upper => score <= alpha,
                    _ => true,
                };
                if cut {
                    let d = (depth + 6).min(MAX_PLY as i32 - 1);
                    self.tt.put(board.hash, Move::NONE, score, d, bound);
                    return score;
                }
            }
        }

        let eval = if in_check {
            Eval { score: alpha.clamp(-MAX_EVAL, MAX_EVAL), uncertainty: 0 }
        } else {
            self.evaluate_for(board, ply, alpha, beta)
        };
        self.evals[ply] = if in_check { -INF } else { eval.score };
        let improving = !in_check && ply >= 2 && eval.score > self.evals[ply - 2];
        let gain = if in_check || ply < 2 || self.evals[ply - 2] == -INF {
            0
        } else {
            eval.score - self.evals[ply - 2]
        };
        // Hindsight: the parent reduced this node, and the static scores now say
        // whether that move turned out better or worse for it than expected.
        let reduced = self.reductions[ply];
        if reduced > 0 && !in_check && self.evals[ply - 1] != -INF {
            let delta = eval.score + self.evals[ply - 1];
            if reduced >= 2 && delta < 0 {
                depth += 1;
            } else if !pv_node && depth >= 2 && delta > (SCALE * 60.0) as i32 {
                depth -= 1;
            }
        }
        self.node_depth[ply] = depth;

        // Search-worthiness, asked once per shallow non-PV node: a worthy position
        // below alpha has nothing pruned; a dead one is searched shallower.
        let mut worthy = false;
        let mut dead_late = false;
        if excluded.is_none() {
            self.worth_path[ply] = ply > 0 && self.worth_path[ply - 1];
        }
        let asked =
            ply > 0 && !pv_node && !in_check && excluded.is_none() && WORTH_DEPTHS.contains(&depth);
        if asked && self.sampling && self.samples.len() < MAX_SAMPLES {
            self.samples.push(Sample {
                board: *board,
                depth,
                alpha,
                margin: eval.score - alpha,
                uncertainty: eval.uncertainty,
            });
        }
        if asked && self.probing > 0 && !self.in_probe {
            self.probe_rng ^= self.probe_rng << 13;
            self.probe_rng ^= self.probe_rng >> 7;
            self.probe_rng ^= self.probe_rng << 17;
            let slot = depth as usize;
            if self.probe_rng.is_multiple_of(self.probing)
                && self.probe_count[slot] < self.probe_cap
            {
                self.probe_count[slot] += 1;
                self.in_probe = true;
                let (saved_reduction, saved_place) = (self.reductions[ply], self.places[ply]);
                self.reductions[ply] = 0; // the depth already has hindsight in it
                let above = |me: &mut Self, d: i32| {
                    let s = me.node(board, alpha, alpha + 1, d, ply, cut_node);
                    me.places[ply] = saved_place;
                    s > alpha
                };
                let reduced = above(self, depth - 1 - (depth >= 6) as i32);
                let normal = above(self, depth);
                let deeper = above(self, depth + 3);
                self.reductions[ply] = saved_reduction;
                self.in_probe = false;
                if !self.aborted {
                    let sample = Sample {
                        board: *board,
                        depth,
                        alpha,
                        margin: eval.score - alpha,
                        uncertainty: eval.uncertainty,
                    };
                    self.probes.push(Probe { sample, reduced, normal, deeper });
                }
                self.pv[ply].clear();
                self.evals[ply] = eval.score;
                self.node_depth[ply] = depth;
                if self.aborted {
                    return 0;
                }
            }
        }
        if asked && self.worth.is_some() && self.worth_mode < 5 {
            let context = crate::worth::context(depth, eval.score - alpha, eval.uncertainty);
            let mut verdict = self.verdict(board, ply, &context);
            if self.worth_mode == 3 {
                // A control: dead at random, whatever the model says.
                self.probe_rng ^= self.probe_rng << 13;
                self.probe_rng ^= self.probe_rng >> 7;
                self.probe_rng ^= self.probe_rng << 17;
                verdict = if self.probe_rng % 1000 < self.worth_random {
                    crate::worth::Verdict::Dead
                } else {
                    crate::worth::Verdict::Unsure
                };
            }
            let counts = &mut self.worth_counts[(depth - WORTH_MIN_DEPTH) as usize];
            match verdict {
                crate::worth::Verdict::Worthy => {
                    counts.worthy += 1;
                    worthy = depth <= 8 && eval.score <= alpha;
                }
                crate::worth::Verdict::Dead => {
                    counts.dead += 1;
                    match self.worth_mode {
                        2 => dead_late = true,
                        // Search it shallower first and trust that only when it
                        // fails high (the parent's move is refuted, as expected);
                        // a result that would change the parent's choice is
                        // searched again at full depth, as late-move reductions do.
                        4 if !self.worth_verify[ply] => {
                            self.worth_verify[ply] = true;
                            let (saved_reduction, saved_place) =
                                (self.reductions[ply], self.places[ply]);
                            self.reductions[ply] = 0;
                            let short = depth - 1 - (depth >= 6) as i32;
                            let s = self.node(board, alpha, beta, short, ply, cut_node);
                            self.reductions[ply] = saved_reduction;
                            self.places[ply] = saved_place;
                            self.worth_verify[ply] = false;
                            if self.aborted {
                                return 0;
                            }
                            if s > alpha {
                                return s;
                            }
                            self.pv[ply].clear();
                            self.evals[ply] = eval.score;
                            self.node_depth[ply] = depth;
                        }
                        4 => {}
                        1 if self.worth_path[ply] => {}
                        _ => {
                            depth -= 1 + (depth >= 6) as i32;
                            self.worth_path[ply] = true;
                        }
                    }
                }
                crate::worth::Verdict::Unsure => counts.unsure += 1,
            }
        }

        // A search result is a better guess than the static score.
        let static_score = eval.score;
        let mut eval = eval;
        if let Some(e) = entry.filter(|_| !in_check && excluded.is_none()) {
            let s = from_tt(e.score as i32, ply);
            let better = match e.bound {
                Bound::Exact => true,
                Bound::Lower => s > eval.score,
                Bound::Upper => s < eval.score,
                Bound::None => false,
            };
            if better && !is_mate(s) {
                eval.score = s;
            }
        }

        if !pv_node && !in_check && !is_mate(beta) && excluded.is_none() {
            // Margins widen with uncertainty: prune only when the score is trustworthy.
            let margin = self.pruning.winning(depth - improving as i32, eval.uncertainty);
            if self.pruning.reaches(depth, 0) && eval.score - margin >= beta {
                return eval.score;
            }
            if eval.score < alpha - self.pruning.hopeless(depth) {
                return self.quiesce(board, alpha, beta, ply);
            }
            if self.pruning.reaches(depth, 1)
                && eval.score + self.pruning.losing(depth, eval.uncertainty) < alpha
            {
                let s = self.quiesce(board, alpha, beta, ply);
                if s <= alpha {
                    return s;
                }
            }
            let last_was_null = ply > 0 && self.killers[ply][0] == NULL_MARK;
            if depth >= 3
                && eval.score >= beta
                && !last_was_null
                && !self.no_null[ply]
                && ply > 0
                && board.has_pieces(board.stm)
            {
                let r = self.pruning.null(depth)
                    + ((eval.score - beta) / (SCALE * 200.0) as i32).min(3);
                let mut next = *board;
                next.make_null();
                self.prefetch(next.hash);
                self.places[ply] = NO_PLACE;
                self.enter(&next, ply);
                let saved = std::mem::replace(&mut self.killers[ply + 1][0], NULL_MARK);
                let s = -self.negamax(&next, -beta, -beta + 1, depth - r, ply + 1, !cut_node);
                self.killers[ply + 1][0] = saved;
                self.keys.pop();
                if self.aborted {
                    return 0;
                }
                if s >= beta {
                    let s = if is_mate(s) { beta } else { s };
                    if depth < 14 {
                        return s;
                    }
                    // So much rests on this near the root that a shallow search with
                    // a real move must agree (in a zugzwang, passing looks too good).
                    self.no_null[ply] = true;
                    let (reduced, place) = (self.reductions[ply], self.places[ply]);
                    self.reductions[ply] = 0;
                    let real = self.negamax(board, beta - 1, beta, depth - r, ply, false);
                    (self.reductions[ply], self.places[ply]) = (reduced, place);
                    self.no_null[ply] = false;
                    if self.aborted {
                        return 0;
                    }
                    if real >= beta {
                        return s;
                    }
                    self.pv[ply].clear();
                    self.evals[ply] = static_score;
                    self.node_depth[ply] = depth;
                }
            }
        }
        // ProbCut: a capture that clears beta by a wide margin in a shallow
        // search very likely clears it in a full one.
        let probcut = beta + self.pruning.probcut(depth).unwrap_or(0);
        if !pv_node
            && !in_check
            && self.pruning.probcut(depth).is_some()
            && excluded.is_none()
            && !is_mate(beta)
            && !entry.is_some_and(|e| {
                e.depth as i32 >= depth - 3 && (from_tt(e.score as i32, ply)) < probcut
            })
        {
            let noisy = board.noisy_moves();
            let killers = [Move::NONE; 2];
            let quiets = self.quiet_tables(board, ply);
            let mut picker =
                Picker::new(&noisy, |m| self.order(board, m, tt_move, &killers, &quiets));
            while let Some(m) = picker.next(board) {
                if !board.see_ge(m, probcut - eval.score) {
                    continue;
                }
                self.prefetch(board.hash_after(m));
                let mut next = *board;
                next.make_move(m);
                self.places[ply] = Self::place(board, m);
                self.enter(&next, ply);
                let mut s = -self.quiesce(&next, -probcut, -probcut + 1, ply + 1);
                if s >= probcut {
                    s = -self.negamax(&next, -probcut, -probcut + 1, depth - 4, ply + 1, !cut_node);
                }
                self.keys.pop();
                if self.aborted {
                    return 0;
                }
                if s >= probcut {
                    self.tt.put(board.hash, m, to_tt(s, ply), depth - 3, Bound::Lower);
                    return s;
                }
            }
        }
        if tt_move.is_none() && depth >= 5 && excluded.is_none() {
            depth -= 1;
        }

        let moves = if ply == 0 { self.root_moves(board) } else { board.legal_moves() };
        if moves.is_empty() {
            return if in_check { -MATE + ply as i32 } else { 0 };
        }
        let killers = self.killers[ply];
        let quiets = self.quiet_tables(board, ply);
        let mut picker = Picker::new(&moves, |m| self.order(board, m, tt_move, &killers, &quiets));
        let original_alpha = alpha;
        let correction = if in_check { 0 } else { self.correction_value(board, ply).abs() };
        let tt_low = entry.is_some_and(|e| {
            e.bound != Bound::Lower
                && e.bound != Bound::None
                && from_tt(e.score as i32, ply) <= alpha
        });
        let (mut best, mut best_move) = (-INF, Move::NONE);
        let (mut tried, mut n_tried) = ([Move::NONE; 64], 0);
        let (mut tried_captures, mut n_captures) = ([Move::NONE; 32], 0);
        let mut index = 0;
        let mut checks = None;

        while let Some(m) = picker.next(board) {
            if m == excluded || (ply == 0 && self.root_skip.contains(&m)) {
                continue;
            }
            let quiet = m.is_quiet();
            let mut history = None;
            if ply > 0
                && best > -MATE_BOUND
                && !in_check
                && !worthy
                && self.worth_mode != 6
                && !board.gives_check(m, checks.get_or_insert_with(|| board.check_info()))
            {
                if quiet
                    && (index as i32 > self.pruning.move_count(depth, improving)
                        || !pv_node
                            && self.pruning.reaches(depth, 2)
                            && eval.score + self.pruning.futility(depth, eval.uncertainty) <= alpha)
                {
                    // Neither reason goes away, so every quiet move left goes at once,
                    // except those that give check.
                    if let Some(info) = &checks {
                        picker.retain(|m| !m.is_quiet() || board.gives_check(m, info));
                    }
                    continue;
                }
                if quiet && self.pruning.reaches(depth, 3) {
                    let h = self.quiet_history(board, m, ply);
                    if h < self.pruning.history(depth) {
                        continue;
                    }
                    history = Some(h);
                }
                if !quiet && !pv_node && depth <= 6 && m.promotion().is_none() {
                    let won = if m.is_castle() { 0 } else { victim_value(board, m) };
                    if eval.score + won + self.pruning.capture_futility(depth) <= alpha {
                        continue;
                    }
                }
                let limit = self.pruning.exchange(depth, quiet);
                if depth <= 6 && !board.see_ge(m, limit) {
                    continue;
                }
            }

            self.prefetch(board.hash_after(m));
            let mut next = *board;
            next.make_move(m);
            let gives_check = next.in_check();

            // The move pruner (modes 5 and 6): the model looks at the position
            // after the move and says whether it is worth exploring. It is asked
            // only about moves the usual rules keep. Dead: with few plies left
            // the move is not searched at all; higher up it is reduced 2 plies
            // more (searched again in full if it beats alpha). Worthy: it is
            // not reduced.
            let (mut explore, mut dead_reduce) = (false, 0);
            if self.worth_mode >= 5
                && ply > 0
                && index > 0
                && !in_check
                && best > -MATE_BOUND
                && excluded.is_none()
                && self.worth.is_some()
            {
                self.line[ply + 1] = next;
                self.worth_ready[ply + 1] = false;
                match self.verdict(&next, ply + 1, &[0.0; crate::worth::CONTEXT]) {
                    crate::worth::Verdict::Dead if !gives_check => {
                        if depth <= self.worth_prune_depth {
                            self.moves_pruned += 1;
                            continue;
                        }
                        dead_reduce = 2;
                    }
                    crate::worth::Verdict::Worthy => explore = true,
                    _ => {}
                }
            }

            let mut extension = 0;
            if let Some(e) = entry.filter(|_| {
                m == tt_move && ply > 0 && depth >= 7 && (ply as i32) < 2 * self.root_depth
            }) {
                let s = from_tt(e.score as i32, ply);
                let reliable = e.bound != Bound::Upper && e.depth as i32 >= depth - 3;
                if reliable && excluded.is_none() && !is_mate(s) {
                    // Is every other move clearly worse?
                    let (margin, double) = self.pruning.singular(depth);
                    let target = s - margin;
                    let saved = self.places[ply];
                    self.excluded[ply] = m;
                    let rest =
                        self.negamax(board, target - 1, target, (depth - 1) / 2, ply, cut_node);
                    self.excluded[ply] = Move::NONE;
                    self.places[ply] = saved;
                    if self.aborted {
                        return 0;
                    }
                    if rest < target {
                        extension = 1 + (!pv_node && rest < target - double) as i32;
                    } else if rest >= beta && !is_mate(rest) {
                        // Another move refutes the position as well: enough proof.
                        return rest;
                    } else if s >= beta || cut_node {
                        extension = -2;
                    }
                }
            }

            if quiet && history.is_none() && depth >= 3 && index >= 2 {
                history = Some(self.quiet_history(board, m, ply));
            }
            self.places[ply] = Self::place(board, m);
            self.enter(&next, ply);
            let new_depth = depth - 1 + extension;
            let mut s;
            if index == 0 {
                s = -self.negamax(&next, -beta, -alpha, new_depth, ply + 1, !pv_node && !cut_node);
            } else {
                let mut r = 0;
                if depth >= 3 && index >= 2 && (quiet || !board.see_ge(m, 0)) {
                    let history = history.unwrap_or(0);
                    let ctx = Context {
                        depth,
                        index,
                        pv: pv_node,
                        cut_node,
                        improving,
                        quiet,
                        gives_check,
                        in_check,
                        killer: killers.contains(&m),
                        tt_move: !tt_move.is_none(),
                        tt_capture: tt_move.is_capture(),
                        good_see: quiet,
                        history,
                        margin: eval.score - alpha,
                        uncertainty: eval.uncertainty,
                        correction,
                        gain,
                        raised: alpha > original_alpha,
                        tt_low,
                    };
                    r = (self.pruning.reduction(&ctx) + dead_late as i32 + dead_reduce)
                        .clamp(0, (new_depth - 1).max(0));
                    if explore {
                        r = 0;
                    }
                }
                self.reductions[ply + 1] = r.max(0);
                s = -self.negamax(&next, -alpha - 1, -alpha, new_depth - r, ply + 1, true);
                self.reductions[ply + 1] = 0;
                if s > alpha && r > 0 {
                    s = -self.negamax(&next, -alpha - 1, -alpha, new_depth, ply + 1, !cut_node);
                }
                if s > alpha && s < beta {
                    s = -self.negamax(&next, -beta, -alpha, new_depth, ply + 1, false);
                }
            }
            self.keys.pop();
            if self.aborted {
                return 0;
            }
            index += 1;

            if s > best {
                best = s;
                if s > alpha {
                    best_move = m;
                    alpha = s;
                    if pv_node {
                        let (head, tail) = self.pv.split_at_mut(ply + 1);
                        head[ply].clear();
                        head[ply].push(m);
                        head[ply].extend_from_slice(&tail[0]);
                    }
                    if s >= beta {
                        if quiet {
                            self.reward(board, ply, m, &tried[..n_tried], depth);
                        }
                        let good = (!quiet).then_some(m);
                        self.reward_captures(board, good, &tried_captures[..n_captures], depth);
                        break;
                    }
                }
            }
            if quiet && n_tried < tried.len() {
                tried[n_tried] = m;
                n_tried += 1;
            } else if !quiet && n_captures < tried_captures.len() {
                tried_captures[n_captures] = m;
                n_captures += 1;
            }
        }

        // Only the excluded move was legal.
        if !excluded.is_none() {
            return if best == -INF { original_alpha } else { best };
        }
        // A later MultiPV line searched only some of the root moves: its result is
        // not the position's, so it updates neither the table nor the corrections.
        if ply == 0 && !self.root_skip.is_empty() {
            return best;
        }
        let bound = if best >= beta {
            Bound::Lower
        } else if best > original_alpha {
            Bound::Exact
        } else {
            Bound::Upper
        };
        self.tt.put(board.hash, best_move, to_tt(best, ply), depth, bound);
        let quiet_best = best_move.is_none() || best_move.is_quiet();
        let useful = match bound {
            Bound::Lower => best > static_score,
            Bound::Upper => best < static_score,
            _ => true,
        };
        if !in_check && quiet_best && useful && !is_mate(best) {
            self.correct(board, ply, best - static_score, depth);
        }
        best
    }

    /// Rewards the capture that caused a cutoff, if any, and penalises the
    /// captures tried before it.
    fn reward_captures(&mut self, board: &Board, good: Option<Move>, bad: &[Move], depth: i32) {
        let bonus = self.pruning.bonus(depth);
        for (m, delta) in bad.iter().map(|&m| (m, -bonus)).chain(good.map(|m| (m, bonus))) {
            let h = &mut self.captures[Self::capture_slot(board, m)];
            let v = *h as i32;
            *h = (v + delta - v * bonus / HISTORY_MAX) as i16;
        }
    }

    fn reward(&mut self, board: &Board, ply: usize, m: Move, tried: &[Move], depth: i32) {
        if self.killers[ply][0] != m {
            // The null-move marker must survive until its search returns.
            if self.killers[ply][0] != NULL_MARK {
                self.killers[ply][1] = self.killers[ply][0];
                self.killers[ply][0] = m;
            } else {
                self.killers[ply][1] = m;
            }
        }
        let bonus = self.pruning.bonus(depth);
        let us = board.stm.idx();
        for (q, delta) in tried.iter().map(|&q| (q, -bonus)).chain([(m, bonus)]) {
            let h = &mut self.history[us][q.from().idx()][q.to().idx()];
            *h += delta - *h * bonus / HISTORY_MAX;
            let place = Self::place(board, q);
            for back in 1..=2 {
                if let Some(i) = self.follow_slot(ply, back, place) {
                    let h = self.follow[i] as i32;
                    self.follow[i] = (h + delta - h * bonus / HISTORY_MAX) as i16;
                }
            }
        }
    }

    fn capture_slot(board: &Board, m: Move) -> usize {
        let victim = if m.is_castle() { None } else { board.kind_at(m.to()) };
        Self::place(board, m) * 6 + victim.map_or(0, |k| k.idx())
    }

    fn order(
        &self,
        board: &Board,
        m: Move,
        tt_move: Move,
        killers: &[Move; 2],
        quiets: &QuietTables,
    ) -> i32 {
        if m == tt_move {
            return 4 * GOOD_CAPTURE;
        }
        if !m.is_quiet() {
            let victim = board.kind_at(m.to()).map_or(0, |k| k.idx() as i32);
            let victim = if m.is_castle() { 0 } else { victim };
            let attacker = board.kind_at(m.from()).map_or(0, |k| k.idx() as i32);
            let promo = m.promotion().map_or(0, |k| k.idx() as i32 * 10);
            let learned = self.captures[Self::capture_slot(board, m)] as i32
                * self.pruning.capture_weight()
                / 1024;
            return GOOD_CAPTURE + victim * 2048 + promo * 128 + learned - attacker;
        }
        if m == killers[0] {
            return 100_001;
        }
        if m == killers[1] {
            return 100_000;
        }
        quiets.score(board, m)
    }

    fn quiesce(&mut self, board: &Board, mut alpha: i32, beta: i32, ply: usize) -> i32 {
        self.pv[ply].clear();
        self.check_limits();
        if self.aborted {
            return 0;
        }
        self.seldepth = self.seldepth.max(ply);
        if self.is_draw(board) {
            return 0;
        }
        if ply >= MAX_PLY - 1 {
            return self.evaluate(board, ply).score;
        }
        let entry = self.tt.get(board.hash);
        if let Some(e) = entry {
            let s = from_tt(e.score as i32, ply);
            if beta - alpha == 1
                && (e.bound == Bound::Exact
                    || (e.bound == Bound::Lower && s >= beta)
                    || (e.bound == Bound::Upper && s <= alpha))
            {
                return s;
            }
        }
        let in_check = board.in_check();
        let mut best = -MATE + ply as i32;
        let mut stand = 0;
        if !in_check {
            stand = if self.looked.is_empty() {
                self.evaluate_score(board, ply)
            } else {
                self.evaluate_for(board, ply, alpha, beta).score
            };
            best = stand;
            if best >= beta {
                return best;
            }
            alpha = alpha.max(best);
        }
        let mut moves = MoveList::default();
        if in_check {
            board.generate::<false>(&mut moves);
        } else {
            board.generate::<true>(&mut moves);
        }
        let tt_move = entry.map_or(Move::NONE, |e| e.mv);
        let killers = [Move::NONE; 2];
        let quiets = self.quiet_tables(board, ply);
        let mut picker = Picker::new(&moves, |m| self.order(board, m, tt_move, &killers, &quiets));
        let mut best_move = Move::NONE;
        // Too little to win back to alpha, even if the piece came for free. Alpha only
        // rises, so moves that fail this now need no closer look.
        let ahead = stand + self.pruning.delta();
        let hopeless = |m: Move, alpha: i32| {
            !in_check && m.promotion().is_none() && ahead + victim_value(board, m) <= alpha
        };
        picker.retain(|m| !hopeless(m, alpha));
        while let Some(m) = picker.next(board) {
            if !in_check {
                if hopeless(m, alpha) {
                    continue;
                }
                // The picker already knows which captures lose material.
                let limit = self.pruning.capture_limit();
                if limit == 0 && m != tt_move {
                    if picker.losing {
                        break; // and so are the rest
                    }
                } else if !board.see_ge(m, limit) {
                    continue;
                }
            }
            self.prefetch(board.hash_after(m));
            let mut next = *board;
            next.make_move(m);
            self.places[ply] = Self::place(board, m);
            self.enter(&next, ply);
            let s = -self.quiesce(&next, -beta, -alpha, ply + 1);
            self.keys.pop();
            if self.aborted {
                return 0;
            }
            if s > best {
                best = s;
                if s > alpha {
                    alpha = s;
                    best_move = m;
                    if s >= beta {
                        break;
                    }
                }
            }
        }
        let bound = if best >= beta { Bound::Lower } else { Bound::Upper };
        self.tt.put(board.hash, best_move, to_tt(best, ply), 0, bound);
        best
    }
}

/// The history tables' rows for one node: by square, and after each of the last two moves.
struct QuietTables<'a> {
    plain: &'a [[i32; 64]; 64],
    follow: [Option<&'a [i16; PLACES]>; 2],
}

impl QuietTables<'_> {
    #[inline]
    fn score(&self, board: &Board, m: Move) -> i32 {
        let place = Searcher::place(board, m);
        let after = |t: Option<&[i16; PLACES]>| t.map_or(0, |t| t[place] as i32);
        self.plain[m.from().idx()][m.to().idx()] + after(self.follow[0]) + after(self.follow[1])
    }
}

/// Centipawns won by a capture (a pawn for en passant, which finds its target empty).
fn victim_value(board: &Board, m: Move) -> i32 {
    [100, 320, 330, 500, 950, 0][board.kind_at(m.to()).map_or(0, |k| k.idx())]
}

fn filled<T: Clone>(n: usize, value: T) -> Vec<T> {
    let mut v = crate::tt::roomy(n);
    v.resize(n, value);
    v
}

fn pawn_slot(board: &Board) -> usize {
    let pawns = |c| board.bb(c, Kind::Pawn);
    let h = pawns(Color::White).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ pawns(Color::Black).wrapping_mul(0xC2B2_AE3D_27D4_EB4F).rotate_left(32);
    ((h ^ h >> 29).wrapping_mul(0xBF58_476D_1CE4_E5B9) >> 50) as usize
}

/// Stored in the killer slot of a node reached by a null move. From == to, so
/// it can never equal a legal move.
const NULL_MARK: Move = Move(65);

/// Ordering score of a capture that loses nothing, before its details. Losing
/// ones are moved below the quiet moves, but only once they come up.
const GOOD_CAPTURE: i32 = 1 << 20;

/// Hands out moves best first, finding each only when asked: most nodes need
/// just the first few.
struct Picker<'a> {
    moves: &'a [Move],
    /// Each move's score, then its place in the list counted down, in one number:
    /// a plain maximum finds the first of the best. `GONE` once handed out.
    /// Only the first `len` are filled: the moves, and `GONE` up to a multiple of eight.
    keys: [MaybeUninit<i32>; 256],
    len: usize,
    /// Whether the last move returned is a capture that loses material.
    losing: bool,
}

const GONE: i32 = i32::MIN;

impl<'a> Picker<'a> {
    #[inline(always)]
    fn new(moves: &'a [Move], score: impl Fn(Move) -> i32) -> Self {
        let len = moves.len().next_multiple_of(8);
        let mut picker = Picker { moves, keys: [MaybeUninit::uninit(); 256], len, losing: false };
        for (i, key) in picker.keys[..len].iter_mut().enumerate() {
            key.write(moves.get(i).map_or(GONE, |&m| score(m) << 8 | (255 - i as i32)));
        }
        picker
    }

    #[inline(always)]
    fn keys(&mut self) -> &mut [i32] {
        // SAFETY: `new` wrote the first `len`.
        unsafe { self.keys[..self.len].assume_init_mut() }
    }

    /// Drops the moves left that `keep` turns down.
    fn retain(&mut self, keep: impl Fn(Move) -> bool) {
        let moves = self.moves;
        for (key, &m) in self.keys().iter_mut().zip(moves) {
            if *key != GONE && !keep(m) {
                *key = GONE;
            }
        }
    }

    fn next(&mut self, board: &Board) -> Option<Move> {
        loop {
            let top = self.keys().iter().fold(GONE, |a, &b| a.max(b));
            if top == GONE {
                return None;
            }
            let i = 255 - (top & 255) as usize;
            let (m, score) = (self.moves[i], top >> 8);
            // Most captures are never reached, so the exchange is worked out here.
            let unchecked = (GOOD_CAPTURE / 2..2 * GOOD_CAPTURE).contains(&score);
            if unchecked && !board.see_ge(m, 0) {
                self.keys()[i] -= (2 * GOOD_CAPTURE) << 8;
                continue;
            }
            self.keys()[i] = GONE;
            self.losing = score < -GOOD_CAPTURE / 2;
            return Some(m);
        }
    }
}
