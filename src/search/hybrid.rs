//! A best-first tree on top of alpha-beta (experiment, `TreeNodes` > 0).
//!
//! A small tree is grown by PUCT, as in Monte Carlo tree search; each new leaf
//! is judged by a short alpha-beta search instead of a network alone. Tactics
//! stay with alpha-beta, and the tree decides where the time goes. A few
//! hundred leaves a second is slow enough for a transformer to guide the tree
//! later; for now the leaf searches' own scores stand in for its policy.
use super::*;

const NONE: usize = usize::MAX;
/// How much the tree explores against its current favourite.
const EXPLORE: f32 = 1.0;
/// Share of each prior that goes to the leaf search's own best move.
const BEST_SHARE: f32 = 0.4;
/// Centipawns that change a prior by a factor of e.
const TEMPERATURE: f32 = 60.0;
/// A backed-up value is this much minimax, the rest the average of the visits.
const MINIMAX: f32 = 0.5;

struct Node {
    board: Board,
    mv: Move,
    parent: usize,
    children: std::ops::Range<usize>,
    prior: f32,
    visits: u32,
    /// Sum of visit values, and the current value, for the side to move here.
    sum: f32,
    value: f32,
    terminal: bool,
}

impl Node {
    fn new(board: Board, mv: Move, parent: usize, prior: f32) -> Self {
        let (visits, sum, value, terminal) = (0, 0.0, 0.5, false);
        Node { board, mv, parent, children: 0..0, prior, visits, sum, value, terminal }
    }
}

fn chance(score: i32) -> f32 {
    1.0 / (1.0 + (-score as f32 / 200.0).exp())
}

fn centipawns(chance: f32) -> i32 {
    let p = chance.clamp(0.001, 0.999);
    (200.0 * (p / (1.0 - p)).ln()) as i32
}

impl Searcher {
    pub(super) fn grow_tree(
        &mut self,
        board: &Board,
        history: &[u64],
        limits: Limits,
        mut info: impl FnMut(&Report),
    ) -> Report {
        let start = Instant::now();
        let soft = limits.soft.or(limits.hard).unwrap_or(Duration::MAX);
        // A plain search first: forced moves and mates need no tree, and its
        // table entries feed the leaf searches.
        let warm = Limits { soft: Some(soft / 10), hard: Some(soft / 5), ..limits.clone() };
        let first = self.run(board, history, warm, &mut info);
        let mut nodes = first.nodes;
        if is_mate(first.score) || board.legal_moves().len() < 2 {
            let used = start.elapsed();
            if board.legal_moves().len() < 2 || first.score > 0 {
                return first;
            }
            let rest = Limits { soft: Some(soft.saturating_sub(used)), ..limits };
            return self.run(board, history, rest, info);
        }
        let mut tree = vec![Node::new(*board, Move::NONE, NONE, 1.0)];
        self.visit(&mut tree, 0, history, &first);
        let mut leaves = 0u64;
        while start.elapsed() < soft && !self.stop.load(Ordering::Relaxed) {
            let (mut at, mut path) = (0, history.to_vec());
            while !tree[at].children.is_empty() {
                path.push(tree[at].board.hash);
                at = Self::pick(&tree, at);
            }
            if tree[at].terminal {
                let v = tree[at].value;
                Self::back_up(&mut tree, at, v);
                continue;
            }
            let leaf = tree[at].board;
            self.keys = path.clone();
            self.keys.push(leaf.hash);
            if self.is_draw(&leaf) {
                tree[at].terminal = true;
                Self::back_up(&mut tree, at, 0.5);
                continue;
            }
            let short =
                Limits { nodes: Some(self.tree_nodes), hard: limits.hard, ..Default::default() };
            let found = self.run(&leaf, &path, short, |_| {});
            nodes += found.nodes;
            leaves += 1;
            self.visit(&mut tree, at, &path, &found);
        }
        // The most visited move, as in Monte Carlo tree search.
        let best = tree[0]
            .children
            .clone()
            .max_by(|&a, &b| {
                let key = |n: &Node| (n.visits, -n.value);
                key(&tree[a]).partial_cmp(&key(&tree[b])).unwrap()
            })
            .expect("the root has moves");
        let (mut pv, mut at) = (Vec::new(), best);
        loop {
            pv.push(tree[at].mv);
            match tree[at].children.clone().max_by_key(|&c| tree[c].visits) {
                Some(c) if tree[c].visits > 0 => at = c,
                _ => break,
            }
        }
        let report = Report {
            best: tree[best].mv,
            score: centipawns(1.0 - tree[best].value),
            depth: first.depth,
            seldepth: leaves as usize,
            nodes,
            time: start.elapsed(),
            pv,
            multipv: 1,
            ..Default::default()
        };
        info(&report);
        report
    }

    fn pick(tree: &[Node], at: usize) -> usize {
        let node = &tree[at];
        let scale = EXPLORE * (node.visits as f32).sqrt();
        // Moves not tried yet are assumed a little worse than the position.
        let unseen = node.value - 0.05;
        let worth = |c: usize| {
            let n = &tree[c];
            let q = if n.visits == 0 { unseen } else { 1.0 - n.value };
            q + scale * n.prior / (1.0 + n.visits as f32)
        };
        node.children.clone().max_by(|&a, &b| worth(a).total_cmp(&worth(b))).expect("has moves")
    }

    /// Opens a node with the result of its alpha-beta search.
    fn visit(&mut self, tree: &mut Vec<Node>, at: usize, _path: &[u64], found: &Report) {
        let board = tree[at].board;
        let moves = board.legal_moves();
        if moves.is_empty() {
            tree[at].terminal = true;
            return Self::back_up(tree, at, if board.in_check() { 0.0 } else { 0.5 });
        }
        let from = tree.len();
        let mut weights = Vec::with_capacity(moves.len());
        for &m in moves.iter() {
            let mut next = board;
            next.make_move(m);
            // What the leaf search left in the table about this move, if anything.
            let s = match self.tt.get(next.hash) {
                Some(e) => -from_tt(e.score as i32, 1),
                None => found.score - 150,
            };
            let s = s.min(found.score);
            weights.push(((s - found.score) as f32 / TEMPERATURE).max(-8.0).exp());
            tree.push(Node::new(next, m, at, 0.0));
        }
        let total: f32 = weights.iter().sum();
        for (i, w) in weights.into_iter().enumerate() {
            let own = (tree[from + i].mv == found.best) as i32 as f32;
            tree[from + i].prior = BEST_SHARE * own + (1.0 - BEST_SHARE) * w / total;
        }
        tree[at].children = from..tree.len();
        Self::back_up(tree, at, chance(found.score));
    }

    fn back_up(tree: &mut [Node], mut at: usize, mut v: f32) {
        loop {
            tree[at].visits += 1;
            tree[at].sum += v;
            let average = tree[at].sum / tree[at].visits as f32;
            let best = tree[at]
                .children
                .clone()
                .filter(|&c| tree[c].visits > 0)
                .map(|c| 1.0 - tree[c].value)
                .fold(f32::NAN, f32::max);
            tree[at].value =
                if best.is_nan() { average } else { MINIMAX * best + (1.0 - MINIMAX) * average };
            if tree[at].parent == NONE {
                return;
            }
            at = tree[at].parent;
            v = 1.0 - v;
        }
    }
}
