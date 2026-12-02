//! Iterative-deepening principal variation search.
use crate::board::Board;
use crate::controller::{self, Context, Controller, Sample};
use crate::eval::{Eval, Evaluator, MAX_EVAL};
use crate::nnue::Accumulator;
use crate::tt::{Bound, Table};
use crate::types::*;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

pub const MAX_PLY: usize = 128;
pub const INF: i32 = 32_001;
pub const MATE: i32 = 32_000;
pub const MATE_BOUND: i32 = MATE - 1000;
const HISTORY_MAX: i32 = 16_384;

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
}

pub struct Searcher {
    pub tt: Arc<Table>,
    /// Extra searchers that share the table, one per extra thread.
    helpers: Vec<Searcher>,
    pub evaluator: Evaluator,
    pub controller: Option<Arc<Controller>>,
    pub recorder: Option<Recorder>,
    pub stop: Arc<AtomicBool>,
    history: Box<[[[i32; 64]; 64]; 2]>,
    killers: [[Move; 2]; MAX_PLY + 2],
    evals: [i32; MAX_PLY + 2],
    acc: Vec<Accumulator>,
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
            recorder: None,
            stop: Arc::new(AtomicBool::new(false)),
            history: Box::new([[[0; 64]; 64]; 2]),
            killers: [[Move::NONE; 2]; MAX_PLY + 2],
            evals: [0; MAX_PLY + 2],
            acc: vec![Accumulator::default(); MAX_PLY + 2],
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
        *self.history = [[[0; 64]; 64]; 2];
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
        info: impl FnMut(&Report),
    ) -> Report {
        self.tt.new_search();
        let mut helpers = std::mem::take(&mut self.helpers);
        let done = Arc::new(AtomicBool::new(false));
        let report = std::thread::scope(|scope| {
            for h in &mut helpers {
                h.evaluator = self.evaluator.clone();
                h.controller = self.controller.clone();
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
        self.limits = limits;
        self.nodes = 0;
        self.seldepth = 0;
        self.aborted = false;
        self.killers = [[Move::NONE; 2]; MAX_PLY + 2];
        for h in self.history.iter_mut().flatten().flatten() {
            *h /= 2;
        }
        self.keys = history.to_vec();
        self.keys.push(board.hash);
        if let Some(net) = self.evaluator.network() {
            self.acc[0] = net.refresh(board);
            self.line[0] = *board;
            self.ready[0] = true;
        }

        let mut report = Report::default();
        let Some(&first) = board.legal_moves().first() else { return report };
        report.best = first;
        let max_depth = self.limits.depth.unwrap_or(100).clamp(1, 100);
        for depth in 1..=max_depth {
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
            if self.limits.soft.is_some_and(|t| report.time >= t * 3 / 5) {
                break;
            }
            if is_mate(score) && MATE - score.abs() <= depth / 2 && self.limits.depth.is_none() {
                break;
            }
        }
        report
    }

    fn aspiration(&mut self, board: &Board, depth: i32, prev: i32) -> i32 {
        let mut delta = 20;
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
            delta *= 3;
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
        let out_of_time = self.nodes & 1023 == 0
            && (self.stop.load(Ordering::Relaxed)
                || self.limits.hard.is_some_and(|t| self.start.elapsed() >= t));
        self.aborted = out_of_nodes || out_of_time;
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
        // Accumulators are brought up to date only when a score is needed.
        if let Evaluator::Nnue(net) = &self.evaluator {
            let known = (0..=ply).rev().find(|&p| self.ready[p]).expect("the root is ready");
            for p in known + 1..=ply {
                let (prev, next) = self.acc.split_at_mut(p);
                net.update(&prev[p - 1], &self.line[p - 1], &self.line[p], &mut next[0]);
                self.ready[p] = true;
            }
        }
        let mut e = self.evaluator.evaluate(board, &self.acc[ply]);
        e.score = e.score * (200 - board.halfmove.min(100) as i32) / 200;
        e
    }

    fn enter(&mut self, new: &Board, ply: usize) {
        self.nodes += 1;
        self.keys.push(new.hash);
        self.line[ply + 1] = *new;
        self.ready[ply + 1] = false;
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

        let entry = self.tt.get(board.hash);
        if let Some(e) = entry {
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

        let eval = if in_check {
            Eval { score: alpha.clamp(-MAX_EVAL, MAX_EVAL), uncertainty: 0 }
        } else {
            self.evaluate(board, ply)
        };
        self.evals[ply] = if in_check { -INF } else { eval.score };
        let improving = !in_check && ply >= 2 && eval.score > self.evals[ply - 2];

        if !pv_node && !in_check && !is_mate(beta) {
            // Margins widen with uncertainty: prune only when the score is trustworthy.
            let margin = 75 * (depth - improving as i32) + eval.uncertainty / 2;
            if depth <= 7 && eval.score - margin >= beta {
                return eval.score;
            }
            if depth <= 3 && eval.score + 220 * depth + eval.uncertainty < alpha {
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
                let r = 3 + depth / 4 + ((eval.score - beta) / 200).min(3);
                let mut next = *board;
                next.make_null();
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
        if tt_move.is_none() && depth >= 5 {
            depth -= 1;
        }

        let moves = board.legal_moves();
        if moves.is_empty() {
            return if in_check { -MATE + ply as i32 } else { 0 };
        }
        let us = board.stm.idx();
        let killers = self.killers[ply];
        let mut picker = Picker::new(&moves, |m| self.order(board, m, tt_move, &killers));
        let original_alpha = alpha;
        let (mut best, mut best_move) = (-INF, Move::NONE);
        let mut tried: Vec<Move> = Vec::new();
        let mut index = 0;

        while let Some(m) = picker.next() {
            let quiet = m.is_quiet();
            let mut next = *board;
            next.make_move(m);
            let gives_check = next.in_check();

            if ply > 0 && best > -MATE_BOUND && !in_check && !gives_check {
                if quiet {
                    let count = (3 + depth * depth) / if improving { 1 } else { 2 };
                    if depth <= 6 && index as i32 > count {
                        continue;
                    }
                    if depth <= 6
                        && !pv_node
                        && eval.score + 90 + 90 * depth + eval.uncertainty <= alpha
                    {
                        continue;
                    }
                }
                let limit = if quiet { -50 * depth } else { -90 * depth };
                if depth <= 6 && !board.see_ge(m, limit) {
                    continue;
                }
            }

            self.enter(&next, ply);
            let new_depth = depth - 1;
            let mut s;
            if index == 0 {
                s = -self.negamax(&next, -beta, -alpha, new_depth, ply + 1, !pv_node && !cut_node);
            } else {
                let mut r = 0;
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
                        history: self.history[us][m.from().idx()][m.to().idx()],
                        margin: eval.score - alpha,
                        uncertainty: eval.uncertainty,
                    };
                    r = match &self.controller {
                        Some(c) if depth >= controller::MIN_DEPTH => c.reduction(&ctx),
                        _ => ctx.baseline(),
                    }
                    .clamp(0, new_depth - 1);
                    self.record(&ctx, &next, alpha, new_depth, ply);
                }
                s = -self.negamax(&next, -alpha - 1, -alpha, new_depth - r, ply + 1, true);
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
                            self.reward(us, ply, m, &tried, depth);
                        }
                        break;
                    }
                }
            }
            if quiet {
                tried.push(m);
            }
        }

        let bound = if best >= beta {
            Bound::Lower
        } else if best > original_alpha {
            Bound::Exact
        } else {
            Bound::Upper
        };
        self.tt.put(board.hash, best_move, to_tt(best, ply), depth, bound);
        best
    }

    /// Occasionally searches a move to full depth to learn what it was worth.
    fn record(&mut self, ctx: &Context, next: &Board, alpha: i32, depth: i32, ply: usize) {
        if self.shadow || ctx.depth < controller::MIN_DEPTH || is_mate(alpha) {
            return;
        }
        let Some(rec) = &mut self.recorder else { return };
        if rec.rng.below(rec.rate) != 0 {
            return;
        }
        self.shadow = true;
        let s = -self.negamax(next, -alpha - 1, -alpha, depth, ply + 1, !ctx.cut_node);
        self.shadow = false;
        if !self.aborted {
            let sample = Sample { features: ctx.features(), changed: s > alpha };
            self.recorder.as_mut().expect("recorder is set").samples.push(sample);
        }
    }

    fn reward(&mut self, us: usize, ply: usize, m: Move, tried: &[Move], depth: i32) {
        if self.killers[ply][0] != m {
            // The null-move marker must survive until its search returns.
            if self.killers[ply][0] != NULL_MARK {
                self.killers[ply][1] = self.killers[ply][0];
                self.killers[ply][0] = m;
            } else {
                self.killers[ply][1] = m;
            }
        }
        let bonus = (depth * depth * 16).min(1600);
        let changes = tried.iter().map(|&q| (q, -bonus)).chain([(m, bonus)]);
        for (q, delta) in changes {
            let h = &mut self.history[us][q.from().idx()][q.to().idx()];
            *h += delta - *h * bonus / HISTORY_MAX;
        }
    }

    fn order(&self, board: &Board, m: Move, tt_move: Move, killers: &[Move; 2]) -> i32 {
        if m == tt_move {
            return 1 << 30;
        }
        if !m.is_quiet() {
            let victim = board.kind_at(m.to()).map_or(0, |k| k.idx() as i32);
            let victim = if m.is_castle() { 0 } else { victim };
            let attacker = board.kind_at(m.from()).map_or(0, |k| k.idx() as i32);
            let promo = m.promotion().map_or(0, |k| k.idx() as i32 * 10);
            let base = if board.see_ge(m, 0) { 1 << 20 } else { -(1 << 20) };
            return base + victim * 16 + promo - attacker;
        }
        if m == killers[0] {
            return 100_001;
        }
        if m == killers[1] {
            return 100_000;
        }
        self.history[board.stm.idx()][m.from().idx()][m.to().idx()]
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
        let mut picker = Picker::new(&moves, |m| self.order(board, m, tt_move, &killers));
        let mut best_move = Move::NONE;
        while let Some(m) = picker.next() {
            if !in_check {
                let gain =
                    [100, 320, 330, 500, 950, 0][board.kind_at(m.to()).map_or(0, |k| k.idx())];
                if m.promotion().is_none() && stand + gain + 180 <= alpha {
                    continue;
                }
                if !board.see_ge(m, 0) {
                    continue;
                }
            }
            let mut next = *board;
            next.make_move(m);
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
