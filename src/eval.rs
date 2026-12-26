//! Evaluation. Every evaluator returns a score *and* how uncertain it is, so
//! that search can prune less where the score cannot be trusted.
use crate::attacks;
use crate::board::Board;
use crate::nnue::{Accumulator, Network};
use crate::types::*;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Eval {
    /// Centipawns from the side to move.
    pub score: i32,
    /// Expected absolute error in centipawns.
    pub uncertainty: i32,
}

pub const MAX_EVAL: i32 = 20_000;

#[derive(Clone)]
pub enum Evaluator {
    Classic,
    Nnue(Arc<Network>),
}

impl Evaluator {
    /// The trained network that ships with the engine.
    pub fn builtin() -> Self {
        let net = Network::from_bytes(include_bytes!("../nets/stardust.nnue"));
        Evaluator::Nnue(Arc::new(net.expect("the built-in network is valid")))
    }
    pub fn network(&self) -> Option<&Network> {
        match self {
            Evaluator::Classic => None,
            Evaluator::Nnue(n) => Some(n),
        }
    }
    pub fn evaluate(&self, board: &Board, acc: &Accumulator) -> Eval {
        match self {
            Evaluator::Classic => classic(board),
            Evaluator::Nnue(net) => net.evaluate(acc, board),
        }
    }
    /// Whether the network can look at a position a second time.
    pub fn looks_twice(&self) -> bool {
        self.network().is_some_and(|n| n.second.is_some())
    }
    /// The score without the uncertainty, which is cheaper.
    pub fn score(&self, board: &Board, acc: &Accumulator) -> i32 {
        match self {
            Evaluator::Classic => classic(board).score,
            Evaluator::Nnue(net) => net.score(acc, board),
        }
    }
}

const MG_VALUE: [i32; 6] = [85, 330, 350, 490, 1000, 0];
const EG_VALUE: [i32; 6] = [115, 300, 325, 540, 960, 0];
const PHASE: [i32; 6] = [0, 1, 1, 2, 4, 0];
const MAX_PHASE: i32 = 24;
const MOBILITY: [(i32, i32); 6] = [(0, 0), (4, 4), (5, 5), (2, 4), (1, 3), (0, 0)];
const PASSED: [(i32, i32); 8] =
    [(0, 0), (0, 8), (2, 12), (8, 28), (22, 55), (50, 100), (90, 165), (0, 0)];
const KING_ATTACK: [i32; 6] = [0, 12, 10, 16, 24, 0];
const FILE_A: u64 = 0x0101_0101_0101_0101;

/// 0 at the corner, 6 in the centre.
fn centrality(sq: Square) -> i32 {
    let axis = |x: u8| x.min(7 - x) as i32;
    axis(sq.file()) + axis(sq.rank())
}

fn square_bonus(kind: Kind, c: Color, sq: Square) -> (i32, i32) {
    let center = centrality(sq);
    let rank = c.rel_rank(sq.rank()) as i32;
    let file = sq.file() as i32;
    match kind {
        Kind::Pawn => {
            let middle = if (2..=5).contains(&file) { (rank - 1) * 4 + center } else { 0 };
            (middle + rank - 4, rank * 4 - 8)
        }
        Kind::Knight => (center * 8 - 26 - if rank == 0 { 8 } else { 0 }, center * 6 - 20),
        Kind::Bishop => (center * 4 - 10 - if rank == 0 { 8 } else { 0 }, center * 3 - 8),
        Kind::Rook => {
            let seventh = if rank == 6 { 14 } else { 0 };
            (seventh + file.min(7 - file) * 3 - 5, seventh)
        }
        Kind::Queen => (center - 2, center * 5 - 14),
        Kind::King => {
            let shelter = [22, -8, -35, -55, -70, -80, -90, -100][rank as usize];
            let corner = [14, 24, 4, -10][file.min(7 - file) as usize];
            (shelter + corner, center * 9 - 26)
        }
    }
}

struct SideEval {
    mg: i32,
    eg: i32,
    phase: i32,
    pressure: i32,
    hanging: i32,
}

fn pawn_attacks(board: &Board, c: Color) -> u64 {
    Squares(board.bb(c, Kind::Pawn)).fold(0, |a, sq| a | attacks::pawn(c, sq))
}

fn side(board: &Board, c: Color, our_pawn_att: u64, their_pawn_att: u64) -> SideEval {
    let mut e = SideEval { mg: 0, eg: 0, phase: 0, pressure: 0, hanging: 0 };
    let pawns = board.bb(c, Kind::Pawn);
    let their_pawns = board.bb(!c, Kind::Pawn);
    let safe = !their_pawn_att & !board.color(c);
    let their_king = board.king(!c);
    let zone = attacks::king(their_king) | their_king.bb();
    let mut attackers = 0;
    for kind in Kind::ALL {
        for sq in Squares(board.bb(c, kind)) {
            let (mg, eg) = square_bonus(kind, c, sq);
            e.mg += MG_VALUE[kind.idx()] + mg;
            e.eg += EG_VALUE[kind.idx()] + eg;
            e.phase += PHASE[kind.idx()];
            if kind == Kind::Pawn {
                pawn_terms(&mut e, c, sq, pawns, their_pawns, our_pawn_att);
                continue;
            }
            if kind != Kind::King {
                let att = attacks::piece(kind, sq, board.occ());
                let n = (att & safe).count_ones() as i32;
                let (m, g) = MOBILITY[kind.idx()];
                e.mg += (n - 6) * m;
                e.eg += (n - 6) * g;
                let hits = (att & zone).count_ones() as i32;
                if hits > 0 {
                    attackers += 1;
                    e.pressure += KING_ATTACK[kind.idx()] * hits;
                }
                if their_pawn_att & sq.bb() != 0 {
                    e.hanging += 1;
                }
            }
            if kind == Kind::Rook {
                let file = FILE_A << sq.file();
                if file & pawns == 0 {
                    e.mg += if file & their_pawns == 0 { 28 } else { 12 };
                    e.eg += 8;
                }
            }
        }
    }
    if board.bb(c, Kind::Bishop).count_ones() >= 2 {
        e.mg += 28;
        e.eg += 48;
    }
    if attackers < 2 {
        e.pressure = 0;
    }
    e.mg += e.pressure * attackers.min(5) / 4;
    let king = board.king(c);
    let shield = attacks::king(king) & pawns;
    e.mg += (shield.count_ones() as i32).min(3) * 10;
    e
}

fn pawn_terms(e: &mut SideEval, c: Color, sq: Square, ours: u64, theirs: u64, support: u64) {
    let file = FILE_A << sq.file();
    let mut neighbours = 0;
    if sq.file() > 0 {
        neighbours |= file >> 1;
    }
    if sq.file() < 7 {
        neighbours |= file << 1;
    }
    let ahead = match c {
        Color::White => (!0u64).checked_shl(8 * (sq.rank() as u32 + 1)).unwrap_or(0),
        Color::Black => (1u64 << (8 * sq.rank())) - 1,
    };
    if theirs & ahead & (file | neighbours) == 0 {
        let (mg, eg) = PASSED[c.rel_rank(sq.rank()) as usize];
        e.mg += mg;
        e.eg += eg;
        if support & sq.bb() != 0 {
            e.eg += 12;
        }
    }
    if ours & ahead & file != 0 {
        e.mg -= 8;
        e.eg -= 20;
    }
    if ours & neighbours == 0 {
        e.mg -= 11;
        e.eg -= 13;
    }
}

/// Hand-written evaluation used until a network is loaded.
pub fn classic(board: &Board) -> Eval {
    let us = board.stm;
    let (our_pa, their_pa) = (pawn_attacks(board, us), pawn_attacks(board, !us));
    let a = side(board, us, our_pa, their_pa);
    let b = side(board, !us, their_pa, our_pa);
    let phase = (a.phase + b.phase).min(MAX_PHASE);
    let mut score =
        ((a.mg - b.mg + 14) * phase + (a.eg - b.eg + 6) * (MAX_PHASE - phase)) / MAX_PHASE;
    // Without pawns a small edge is rarely enough to win.
    let ahead = if score > 0 { us } else { !us };
    if board.bb(ahead, Kind::Pawn) == 0 && (a.mg - b.mg).abs() < 400 {
        score /= 4;
    }
    // Tension, loose pieces and king attacks make a static score unreliable.
    let uncertainty =
        25 + 35 * a.hanging + 20 * b.hanging + (a.pressure + b.pressure) * phase / (4 * MAX_PHASE);
    Eval { score: score.clamp(-MAX_EVAL, MAX_EVAL), uncertainty: uncertainty.min(300) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn eval(fen: &str) -> i32 {
        classic(&Board::from_fen(fen).unwrap()).score
    }

    #[test]
    fn symmetric_for_mirrored_positions() {
        let w = eval("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 1");
        let b = eval("rnbqkb1r/pppp1ppp/5n2/4p3/4P3/2N5/PPPP1PPP/R1BQKBNR b KQkq - 0 1");
        assert_eq!(w, b);
    }

    #[test]
    fn material_counts() {
        assert!(eval("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1") > 700);
        assert!(eval("4k3/8/8/8/8/8/P7/4K3 b - - 0 1") < -50);
    }
}
