//! Iterative-deepening principal variation search.
use crate::board::Board;
use crate::clock::Instant;
use crate::controller::{self, Context, Controller, Sample};
use crate::eval::{Eval, Evaluator, MAX_EVAL};
use crate::nnue::{Accumulator, RefreshCache};
use crate::pruning::Pruning;
use crate::ranker::{self, Ranker};
use crate::tt::{Bound, Table};
use crate::types::*;
use std::sync::atomic::{AtomicBool, Ordering};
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

#[derive(Clone, Debug, Default)]
pub struct Limits {
    pub depth: Option<i32>,
    pub nodes: Option<u64>,
    /// No new iteration starts after `soft`; the search aborts at `hard`.
    pub soft: Option<Duration>,
    pub hard: Option<Duration>,
}

impl Limits {
    pub fn movetime(ms: u64) -> Self {
        let t = Some(Duration::from_millis(ms.max(1)));
        Limits { soft: t, hard: t, ..Default::default() }
    }
    pub fn clock(time_ms: u64, inc_ms: u64, moves_to_go: Option<u64>) -> Self {
        let time = time_ms.saturating_sub(30).max(1);
        let soft = time / moves_to_go.unwrap_or(25).clamp(2, 40) + inc_ms * 7 / 10;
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
}

/// Collects training data for the controller.
pub struct Recorder {
    pub samples: Vec<Sample>,
    pub rng: Rng,
    /// One in this many decisions is checked with a full-depth search.
    pub rate: usize,
    /// Label moves for the ranker instead: `work` is 1 for a valuable move,
    /// `missed` how far past the margin it scored, in pawns.
    pub ranks: bool,
}

/// Entries in each thread's evaluation cache (a power of two).
const EVAL_CACHE: usize = 1 << 16;

pub struct Searcher {
    pub tt: Arc<Table>,
    /// Extra searchers that share the table, one per extra thread.
    helpers: Vec<Searcher>,
    pub evaluator: Evaluator,
    pub controller: Option<Arc<Controller>>,
    pub pruning: Pruning,
    /// The search-worthiness model: positions it calls worthy are never pruned.
    pub worth: Option<Arc<crate::worth::Worth>>,
    pub ranker: Option<Arc<Ranker>>,
    pub recorder: Option<Recorder>,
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
    keys: Vec<u64>,
    pv: Vec<Vec<Move>>,
    limits: Limits,
    start: Instant,
    nodes: u64,
    seldepth: usize,
    aborted: bool,
    shadow: bool,
    /// Raw evaluations by position hash; see `evaluate`.
    eval_cache: Vec<(u64, Eval)>,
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
            evaluator,
            controller: None,
            pruning: Pruning::builtin(),
            ranker: crate::ranker::Ranker::builtin(),
            worth: None,
            eval_cache: vec![(0, Eval { score: 0, uncertainty: 0 }); EVAL_CACHE],
            cache_owner: usize::MAX,
            recorder: None,
            stop: Arc::new(AtomicBool::new(false)),
            ponder: Arc::new(AtomicBool::new(false)),
            pondering: false,
            history: Box::new([[[0; 64]; 64]; 2]),
            captures: vec![0; PLACES * 6],
            follow: vec![0; 2 * PLACES * PLACES],
            correction: vec![[0; 2]; CORRECTIONS * CORRECTION_SIZE],
            killers: [[Move::NONE; 2]; MAX_PLY + 2],
            places: [NO_PLACE; MAX_PLY + 2],
            excluded: [Move::NONE; MAX_PLY + 2],
            root_depth: 0,
            evals: [0; MAX_PLY + 2],
            reductions: [0; MAX_PLY + 2],
            acc: vec![Accumulator::default(); MAX_PLY + 2],
            refresh: RefreshCache::default(),
            line: vec![Board::startpos(); MAX_PLY + 2],
            ready: vec![false; MAX_PLY + 2],
            keys: Vec::new(),
            pv: vec![Vec::new(); MAX_PLY + 2],
            limits: Limits::default(),
            start: Instant::now(),
            nodes: 0,
            seldepth: 0,
            aborted: false,
            shadow: false,
        }
    }

    pub fn clear(&mut self) {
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
        self.tt.new_search();
        // In a timed search with tablebases, the tables pick the move outright.
        if limits.hard.is_some() && !self.ponder.load(Ordering::Relaxed) {
            if let Some((m, wdl, _)) = crate::syzygy::probe_root(board) {
                use crate::syzygy::Wdl;
                let score = match wdl {
                    Wdl::Win => TB_WIN - 1,
                    Wdl::CursedWin => 1,
                    Wdl::Draw => 0,
                    Wdl::BlessedLoss => -1,
                    Wdl::Loss => -TB_WIN + 1,
                };
                let report = Report { best: m, score, depth: 1, pv: vec![m], ..Default::default() };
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
                h.evaluator = self.evaluator.clone();
                h.controller = self.controller.clone();
                h.ranker = self.ranker.clone();
                h.worth = self.worth.clone();
                h.pruning = self.pruning;
                h.stop = done.clone();
                let depth = limits.depth;
                scope.spawn(move || {
                    h.run(board, history, Limits { depth, ..Default::default() }, |_| {})
                });
            }
            let report = self.run(board, history, limits, info);
            done.store(true, Ordering::Relaxed);
            report
        });
        self.helpers = helpers;
        Report { nodes: report.nodes + self.helpers.iter().map(|h| h.nodes).sum::<u64>(), ..report }
    }

    fn run(
        &mut self,
        board: &Board,
        history: &[u64],
        limits: Limits,
        mut info: impl FnMut(&Report),
    ) -> Report {
        self.start = Instant::now();
        self.pondering = self.ponder.load(Ordering::Relaxed);
        self.limits = limits;
        self.nodes = 0;
        self.seldepth = 0;
        self.aborted = false;
        self.killers = [[Move::NONE; 2]; MAX_PLY + 2];
        self.excluded = [Move::NONE; MAX_PLY + 2];
        self.keys = history.to_vec();
        self.keys.push(board.hash);
        let owner = self.evaluator.network().map_or(0, |n| n as *const _ as usize);
        if owner != self.cache_owner {
            self.eval_cache.iter_mut().for_each(|e| e.0 = 0);
            self.cache_owner = owner;
        }
        if let Some(net) = self.evaluator.network() {
            self.acc[0] = net.refresh(board);
            // Saved accumulators may belong to a network loaded since.
            self.refresh = RefreshCache::default();
            self.line[0] = *board;
            self.ready[0] = true;
        }

        let mut report = Report::default();
        let Some(&first) = board.legal_moves().first() else { return report };
        report.best = first;
        let max_depth = self.limits.depth.unwrap_or(100).clamp(1, 100);
        let (mut stable, mut best_before, mut last_score) = (0usize, Move::NONE, 0);
        for depth in 1..=max_depth {
            self.root_depth = depth;
            let score = self.aspiration(board, depth, report.score);
            // A partial iteration is still usable: it starts with the old best move.
            if let Some(&best) = self.pv[0].first() {
                report.best = best;
                report.pv.clone_from(&self.pv[0]);
                if !self.aborted {
                    report.score = score;
                    report.depth = depth;
                }
            }
            report.nodes = self.nodes;
            report.seldepth = self.seldepth;
            report.time = self.start.elapsed();
            report.hashfull = self.tt.fill();
            if self.aborted {
                break;
            }
            info(&report);
            // With a clock, spend less when the best move keeps its place and
            // more when it changes or the score drops.
            let (clock, soft) = (self.limits.soft != self.limits.hard, self.limits.soft);
            stable = if Some(best_before) == report.pv.first().copied() { stable + 1 } else { 0 };
            best_before = report.best;
            let mut scale = 1.0;
            if clock && depth >= 6 {
                scale = [1.6, 1.25, 1.0, 0.85, 0.75][stable.min(4)];
                scale *= 1.0 + ((last_score - report.score) as f64 / 100.0).clamp(0.0, 0.6);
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
        }
        report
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

    fn check_limits(&mut self) {
        if self.aborted {
            return;
        }
        let out_of_nodes = self.limits.nodes.is_some_and(|n| self.nodes >= n);
        if self.nodes & 1023 == 0 {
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
        let mut e = match self.eval_cache[slot] {
            (key, e) if key == board.hash => e,
            _ => {
                let e = self.network_eval(board, ply);
                self.eval_cache[slot] = (board.hash, e);
                e
            }
        };
        e.score = e.score * (200 - board.halfmove.min(100) as i32) / 200;
        e.score = (e.score + self.correction_value(board, ply)).clamp(-MAX_EVAL, MAX_EVAL);
        e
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

    /// Whether the search-worthiness model sees something here that only a
    /// deep search would find, so nothing should be pruned. Asked only where
    /// pruning could happen: shallow, non-PV nodes whose score is below alpha.
    fn worthy(&mut self, board: &Board, ply: usize) -> bool {
        let Some(w) = self.worth.clone() else { return false };
        let Evaluator::Nnue(net) = &self.evaluator else { return false };
        if net.hidden != w.hidden {
            return false;
        }
        self.sync_accumulators(ply);
        w.worthy(&self.acc[ply], board)
    }

    fn enter(&mut self, new: &Board, ply: usize) {
        self.nodes += 1;
        self.keys.push(new.hash);
        self.line[ply + 1] = *new;
        self.ready[ply + 1] = false;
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
        let place = Self::place(board, m);
        let mut h = self.history[board.stm.idx()][m.from().idx()][m.to().idx()];
        for back in 1..=2 {
            h += self.follow_slot(ply, back, place).map_or(0, |i| self.follow[i] as i32);
        }
        h
    }

    fn negamax(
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
        if in_check {
            depth += 1;
        }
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
            self.evaluate(board, ply)
        };
        self.evals[ply] = if in_check { -INF } else { eval.score };
        let improving = !in_check && ply >= 2 && eval.score > self.evals[ply - 2];
        // Hindsight: the parent reduced this node, and the static scores now say
        // whether that move turned out better or worse for it than expected.
        let reduced = self.reductions[ply];
        if reduced > 0 && !in_check && self.evals[ply - 1] != -INF {
            let delta = eval.score + self.evals[ply - 1];
            if reduced >= 2 && delta < 0 {
                depth += 1;
            } else if !pv_node && depth >= 2 && delta > 60 {
                depth -= 1;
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
                && ply > 0
                && board.has_pieces(board.stm)
            {
                let r = self.pruning.null(depth) + ((eval.score - beta) / 200).min(3);
                let mut next = *board;
                next.make_null();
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
                    return if is_mate(s) { beta } else { s };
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
            let mut picker = Picker::new(&noisy, |m| self.order(board, m, tt_move, &killers, ply));
            while let Some(m) = picker.next() {
                if !board.see_ge(m, probcut - eval.score) {
                    continue;
                }
                let mut next = *board;
                next.make_move(m);
                self.tt.prefetch(next.hash);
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

        let moves = board.legal_moves();
        if moves.is_empty() {
            return if in_check { -MATE + ply as i32 } else { 0 };
        }
        let killers = self.killers[ply];
        let mut picker = Picker::new(&moves, |m| self.order(board, m, tt_move, &killers, ply));
        let original_alpha = alpha;
        let (mut best, mut best_move) = (-INF, Move::NONE);
        let (mut tried, mut n_tried) = ([Move::NONE; 64], 0);
        let (mut tried_captures, mut n_captures) = ([Move::NONE; 32], 0);
        let mut index = 0;

        // Asked once per node, before any move is pruned.
        let worthy = self.worth.is_some()
            && ply > 0
            && !pv_node
            && !in_check
            && depth <= 8
            && eval.score <= alpha
            && self.worthy(board, ply);
        while let Some(m) = picker.next() {
            if m == excluded {
                continue;
            }
            let quiet = m.is_quiet();
            let history = if quiet { self.quiet_history(board, m, ply) } else { 0 };
            let mut next = *board;
            next.make_move(m);
            self.tt.prefetch(next.hash);
            let gives_check = next.in_check();

            if ply > 0 && best > -MATE_BOUND && !in_check && !gives_check && !worthy {
                if quiet {
                    let count = self.pruning.move_count(depth, improving);
                    if self.pruning.reaches(depth, 2) && index as i32 > count {
                        continue;
                    }
                    if self.pruning.reaches(depth, 2)
                        && !pv_node
                        && eval.score + self.pruning.futility(depth, eval.uncertainty) <= alpha
                    {
                        continue;
                    }
                }
                if quiet && self.pruning.reaches(depth, 3) && history < self.pruning.history(depth)
                {
                    continue;
                }
                let limit = self.pruning.exchange(depth, quiet);
                if depth <= 6 && !board.see_ge(m, limit) {
                    continue;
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
                    } else if target >= beta {
                        return target;
                    } else if s >= beta {
                        extension = -1;
                    }
                }
            }

            self.places[ply] = Self::place(board, m);
            self.enter(&next, ply);
            let new_depth = depth - 1 + extension;
            let mut s;
            if index == 0 {
                s = -self.negamax(&next, -beta, -alpha, new_depth, ply + 1, !pv_node && !cut_node);
            } else {
                let mut r = 0;
                let mut skip = false;
                let good_see = quiet || board.see_ge(m, 0);
                if depth >= 3 && index >= 2 && (quiet || !good_see) {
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
                        good_see,
                        history,
                        margin: eval.score - alpha,
                        uncertainty: eval.uncertainty,
                    };
                    self.record(&ctx, &next, alpha, new_depth, ply);
                    r = match &self.controller {
                        Some(c) if depth >= controller::MIN_DEPTH => c.reduction(&ctx),
                        _ => self.pruning.reduction(&ctx),
                    };
                    let mut lowest = 0;
                    if let Some(k) = &self.ranker {
                        if depth >= ranker::MIN_DEPTH {
                            match k.decide(&ctx, r) {
                                Some(x) => (r, lowest) = (x, -1),
                                None => skip = true,
                            }
                        }
                    }
                    r = r.clamp(lowest, (new_depth - 1).max(lowest));
                }
                if skip {
                    self.keys.pop();
                    index += 1;
                    continue;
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
        if !in_check && quiet_best && useful && !is_mate(best) && !self.shadow {
            self.correct(board, ply, best - static_score, depth);
        }
        best
    }

    /// Occasionally searches a move to full depth to learn what it was worth.
    /// Tries one reduction, picked at random, then the full search. Trying
    /// several would let each profit from what the last left in the table.
    fn record(&mut self, ctx: &Context, next: &Board, alpha: i32, depth: i32, ply: usize) {
        if self.shadow || ctx.depth < controller::MIN_DEPTH || is_mate(alpha) {
            return;
        }
        let Some(rec) = &mut self.recorder else { return };
        if rec.rng.below(rec.rate) != 0 {
            return;
        }
        if rec.ranks {
            // A deeper reference search, just below alpha.
            let target = alpha - ranker::MARGIN;
            self.shadow = true;
            let start = self.nodes;
            let s =
                -self.negamax(next, -target - 1, -target, depth + ranker::DEEPER, ply + 1, true);
            self.shadow = false;
            if self.aborted {
                return;
            }
            let valuable = (s > target) as u8 as f32;
            let past = ((s - target) as f32 / 100.0).clamp(-3.0, 3.0);
            let size = (self.nodes - start) as f32;
            let sample =
                Sample { features: ctx.features(), option: 0, work: valuable, missed: past, size };
            self.recorder.as_mut().expect("recorder is set").samples.push(sample);
            return;
        }
        let option = rec.rng.below(controller::OPTIONS.len());
        let r = (ctx.baseline() as i32 + controller::OPTIONS[option]).clamp(0, depth - 1);
        self.shadow = true;
        let start = self.nodes;
        let mut reduced = None;
        if r > 0 {
            reduced = Some(-self.negamax(next, -alpha - 1, -alpha, depth - r, ply + 1, true));
        }
        let middle = self.nodes;
        // The search that follows a reduction, or that replaces one.
        let cut = if r > 0 { !ctx.cut_node } else { true };
        let s = -self.negamax(next, -alpha - 1, -alpha, depth, ply + 1, cut);
        self.shadow = false;
        if self.aborted {
            return;
        }
        let full = (self.nodes - middle).max(1) as f32;
        let tried = (middle - start) as f32 / full;
        let (work, missed) = match reduced {
            None => (1.0, 0.0),
            Some(x) if x > alpha => (1.0 + tried, 0.0),
            Some(_) if s > alpha => (tried, ((s - alpha) as f32 / 100.0).min(3.0)),
            Some(_) => (tried, 0.0),
        };
        let work = work.min(4.0);
        let sample = Sample { features: ctx.features(), option, work, missed, size: full };
        self.recorder.as_mut().expect("recorder is set").samples.push(sample);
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

    fn order(&self, board: &Board, m: Move, tt_move: Move, killers: &[Move; 2], ply: usize) -> i32 {
        if m == tt_move {
            return 1 << 30;
        }
        if !m.is_quiet() {
            let victim = board.kind_at(m.to()).map_or(0, |k| k.idx() as i32);
            let victim = if m.is_castle() { 0 } else { victim };
            let attacker = board.kind_at(m.from()).map_or(0, |k| k.idx() as i32);
            let promo = m.promotion().map_or(0, |k| k.idx() as i32 * 10);
            let base = if board.see_ge(m, 0) { 1 << 20 } else { -(1 << 20) };
            let learned = self.captures[Self::capture_slot(board, m)] as i32
                * self.pruning.capture_weight()
                / 1024;
            return base + victim * 2048 + promo * 128 + learned - attacker;
        }
        if m == killers[0] {
            return 100_001;
        }
        if m == killers[1] {
            return 100_000;
        }
        self.quiet_history(board, m, ply)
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
            stand = self.evaluate(board, ply).score;
            best = stand;
            if best >= beta {
                return best;
            }
            alpha = alpha.max(best);
        }
        let moves = if in_check { board.legal_moves() } else { board.noisy_moves() };
        let tt_move = entry.map_or(Move::NONE, |e| e.mv);
        let killers = [Move::NONE; 2];
        let mut picker = Picker::new(&moves, |m| self.order(board, m, tt_move, &killers, ply));
        let mut best_move = Move::NONE;
        while let Some(m) = picker.next() {
            if !in_check {
                let gain =
                    [100, 320, 330, 500, 950, 0][board.kind_at(m.to()).map_or(0, |k| k.idx())];
                if m.promotion().is_none() && stand + gain + self.pruning.delta() <= alpha {
                    continue;
                }
                if !board.see_ge(m, self.pruning.capture_limit()) {
                    continue;
                }
            }
            let mut next = *board;
            next.make_move(m);
            self.tt.prefetch(next.hash);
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

fn pawn_slot(board: &Board) -> usize {
    let pawns = |c| board.bb(c, Kind::Pawn);
    let h = pawns(Color::White).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ pawns(Color::Black).wrapping_mul(0xC2B2_AE3D_27D4_EB4F).rotate_left(32);
    ((h ^ h >> 29).wrapping_mul(0xBF58_476D_1CE4_E5B9) >> 50) as usize
}

/// Stored in the killer slot of a node reached by a null move. From == to, so
/// it can never equal a legal move.
const NULL_MARK: Move = Move(65);

/// Selection-sorts moves lazily, since most nodes need only the first few.
struct Picker {
    moves: [(i32, Move); 256],
    len: usize,
    at: usize,
}

impl Picker {
    fn new(list: &MoveList, score: impl Fn(Move) -> i32) -> Self {
        let mut p = Picker { moves: [(0, Move::NONE); 256], len: list.len(), at: 0 };
        for (slot, &m) in p.moves.iter_mut().zip(list.iter()) {
            *slot = (score(m), m);
        }
        p
    }
    fn next(&mut self) -> Option<Move> {
        if self.at >= self.len {
            return None;
        }
        let mut best = self.at;
        for i in self.at + 1..self.len {
            if self.moves[i].0 > self.moves[best].0 {
                best = i;
            }
        }
        self.moves.swap(self.at, best);
        self.at += 1;
        Some(self.moves[self.at - 1].1)
    }
}
