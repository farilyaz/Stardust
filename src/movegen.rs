//! Fully legal move generation from check and pin masks.
use crate::attacks;
use crate::board::{Board, KING_SIDE};
use crate::types::*;

impl Board {
    pub fn legal_moves(&self) -> MoveList {
        let mut list = MoveList::default();
        self.generate(&mut list, false);
        list
    }
    /// Captures and promotions only; used by quiescence search.
    pub fn noisy_moves(&self) -> MoveList {
        let mut list = MoveList::default();
        self.generate(&mut list, true);
        list
    }
    /// Parses UCI notation, accepting either castling spelling.
    pub fn parse_uci(&self, s: &str) -> Option<Move> {
        let moves = self.legal_moves();
        let found = moves.iter().find(|m| m.uci(self.chess960) == s);
        found.or_else(|| moves.iter().find(|m| m.is_castle() && m.uci(true) == s)).copied()
    }

    /// Adds the legal moves to `list`, or only captures and promotions if `noisy`.
    pub fn generate(&self, list: &mut MoveList, noisy: bool) {
        let (us, them) = (self.stm, !self.stm);
        let (ours, theirs, occ) = (self.color(us), self.color(them), self.occ());
        let ksq = self.king(us);
        let checkers = self.checkers();
        let wanted = if noisy { theirs } else { !ours };

        for to in Squares(attacks::king(ksq) & wanted) {
            if self.attackers_to(to, occ ^ ksq.bb()) & theirs == 0 {
                list.push(Move::new(ksq, to, capture_flag(theirs, to)));
            }
        }
        if checkers.count_ones() > 1 {
            return;
        }
        let check_mask = if checkers == 0 {
            !0
        } else {
            checkers | attacks::between(ksq, Square(checkers.trailing_zeros() as u8))
        };
        let pinned = self.pinned(ksq);
        let mask_for = |from: Square| {
            if pinned & from.bb() != 0 {
                check_mask & attacks::line(ksq, from)
            } else {
                check_mask
            }
        };

        for kind in [Kind::Knight, Kind::Bishop, Kind::Rook, Kind::Queen] {
            for from in Squares(self.bb(us, kind)) {
                for to in Squares(attacks::piece(kind, from, occ) & wanted & mask_for(from)) {
                    list.push(Move::new(from, to, capture_flag(theirs, to)));
                }
            }
        }
        for from in Squares(self.bb(us, Kind::Pawn)) {
            self.pawn_moves(list, from, mask_for(from), noisy);
        }
        if !noisy && checkers == 0 {
            for side in 0..2 {
                self.castle(list, ksq, side, pinned);
            }
        }
    }

    fn pinned(&self, ksq: Square) -> Bitboard {
        let (us, them) = (self.stm, !self.stm);
        let queens = self.bb(them, Kind::Queen);
        let theirs = self.color(them);
        let snipers = (attacks::rook(ksq, theirs) & (self.bb(them, Kind::Rook) | queens))
            | (attacks::bishop(ksq, theirs) & (self.bb(them, Kind::Bishop) | queens));
        Squares(snipers)
            .map(|s| attacks::between(ksq, s) & self.color(us))
            .filter(|b| b.count_ones() == 1)
            .fold(0, |acc, b| acc | b)
    }

    fn pawn_moves(&self, list: &mut MoveList, from: Square, mask: Bitboard, noisy: bool) {
        let (us, occ) = (self.stm, self.occ());
        let theirs = self.color(!us);
        let forward = |sq: Square| match us {
            Color::White => Square(sq.0 + 8),
            Color::Black => Square(sq.0 - 8),
        };
        let promoting = us.rel_rank(from.rank()) == 6;
        let mut add = |to: Square, flag: u16| {
            if promoting {
                for k in Kind::PROMOTIONS {
                    list.push(Move::new(from, to, flag | Move::PROMO | (k as u16 - 1)));
                }
            } else {
                list.push(Move::new(from, to, flag));
            }
        };
        for to in Squares(attacks::pawn(us, from) & theirs & mask) {
            add(to, Move::CAPTURE);
        }
        let one = forward(from);
        if occ & one.bb() == 0 {
            if mask & one.bb() != 0 && (promoting || !noisy) {
                add(one, Move::QUIET);
            }
            if !noisy && us.rel_rank(from.rank()) == 1 {
                let two = forward(one);
                if occ & two.bb() == 0 && mask & two.bb() != 0 {
                    add(two, Move::DOUBLE);
                }
            }
        }
        if let Some(ep) = self.ep {
            if attacks::pawn(us, from) & ep.bb() != 0 && self.ep_capture_ok(from, ep) {
                add(ep, Move::EP);
            }
        }
    }

    fn castle(&self, list: &mut MoveList, ksq: Square, side: usize, pinned: Bitboard) {
        let us = self.stm;
        let Some(rook) = self.castling[us.idx()][side] else { return };
        let (kf, rf) = if side == KING_SIDE { (6, 5) } else { (2, 3) };
        let king_to = Square::new(kf, ksq.rank());
        let rook_to = Square::new(rf, ksq.rank());
        let king_path = attacks::between(ksq, king_to) | king_to.bb();
        let rook_path = attacks::between(rook, rook_to) | rook_to.bb();
        let others = self.occ() ^ ksq.bb() ^ rook.bb();
        // In Chess960 the castling rook itself may shield the king.
        if (king_path | rook_path) & others != 0 || pinned & rook.bb() != 0 {
            return;
        }
        let safe = Squares(king_path)
            .all(|s| self.attackers_to(s, self.occ() ^ ksq.bb()) & self.color(!us) == 0);
        if safe {
            list.push(Move::new(ksq, rook, Move::CASTLE));
        }
    }
}

fn capture_flag(theirs: Bitboard, to: Square) -> u16 {
    if theirs & to.bb() != 0 {
        Move::CAPTURE
    } else {
        Move::QUIET
    }
}

/// Counts leaf positions; compared with published values to prove correctness.
pub fn perft(board: &Board, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let moves = board.legal_moves();
    if depth == 1 {
        return moves.len() as u64;
    }
    moves
        .iter()
        .map(|&m| {
            let mut next = *board;
            next.make_move(m);
            perft(&next, depth - 1)
        })
        .sum()
}
