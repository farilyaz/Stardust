//! Fully legal move generation from check and pin masks.
use crate::attacks;
use crate::board::{Board, KING_SIDE};
use crate::types::*;

impl Board {
    pub fn legal_moves(&self) -> MoveList {
        let mut list = MoveList::default();
        self.generate::<false>(&mut list);
        list
    }
    /// Captures and promotions only; used by quiescence search.
    pub fn noisy_moves(&self) -> MoveList {
        let mut list = MoveList::default();
        self.generate::<true>(&mut list);
        list
    }
    /// Parses UCI notation, accepting either castling spelling.
    pub fn parse_uci(&self, s: &str) -> Option<Move> {
        let moves = self.legal_moves();
        let found = moves.iter().find(|m| m.uci(self.chess960) == s);
        found.or_else(|| moves.iter().find(|m| m.is_castle() && m.uci(true) == s)).copied()
    }

    /// Adds the legal moves to `list`, or only captures and promotions if `NOISY`.
    pub fn generate<const NOISY: bool>(&self, list: &mut MoveList) {
        let (us, them) = (self.stm, !self.stm);
        let (ours, theirs, occ) = (self.color(us), self.color(them), self.occ());
        let ksq = self.king(us);
        let checkers = self.checkers();
        let wanted = if NOISY { theirs } else { !ours };

        let mut safe = attacks::king(ksq) & wanted;
        for to in Squares(safe) {
            if self.unsafe_for_king(to, occ ^ ksq.bb()) {
                safe ^= to.bb();
            }
        }
        list.push_all(ksq, safe, theirs);
        if several(checkers) {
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
                let to = attacks::piece(kind, from, occ) & wanted & mask_for(from);
                list.push_all(from, to, theirs);
            }
        }
        for from in Squares(self.bb(us, Kind::Pawn)) {
            self.pawn_moves::<NOISY>(list, from, mask_for(from));
        }
        if !NOISY && checkers == 0 {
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
            .filter(|&b| !several(b))
            .fold(0, |acc, b| acc | b)
    }

    #[inline(always)]
    fn pawn_moves<const NOISY: bool>(&self, list: &mut MoveList, from: Square, mask: Bitboard) {
        let (us, occ) = (self.stm, self.occ());
        let theirs = self.color(!us);
        let forward = |sq: Square| match us {
            Color::White => Square((sq.0 + 8) & 63),
            Color::Black => Square(sq.0.wrapping_sub(8) & 63),
        };
        let one = forward(from);
        let captures = attacks::pawn(us, from) & theirs & mask;
        let free = occ & one.bb() == 0;
        if us.rel_rank(from.rank()) == 6 {
            let mut add = |to: Square, flag: u16| {
                for k in Kind::PROMOTIONS {
                    list.push(Move::new(from, to, flag | Move::PROMO | (k as u16 - 1)));
                }
            };
            Squares(captures).for_each(|to| add(to, Move::CAPTURE));
            if free && mask & one.bb() != 0 {
                add(one, Move::QUIET);
            }
            return;
        }
        // Without branches: which of these moves exist is too hard to guess.
        let first = Square((captures.trailing_zeros() & 63) as u8);
        let second = Square((captures.leading_zeros() ^ 63) as u8 & 63);
        list.push_if(Move::new(from, first, Move::CAPTURE), captures != 0);
        list.push_if(Move::new(from, second, Move::CAPTURE), several(captures));
        if !NOISY {
            let two = forward(one);
            let start = us.rel_rank(from.rank()) == 1;
            let far = start & free & (occ & two.bb() == 0) & (mask & two.bb() != 0);
            list.push_if(Move::new(from, one, Move::QUIET), free & (mask & one.bb() != 0));
            list.push_if(Move::new(from, two, Move::DOUBLE), far);
        }
        if let Some(ep) = self.ep {
            if attacks::pawn(us, from) & ep.bb() != 0 && self.ep_capture_ok(from, ep) {
                list.push(Move::new(from, ep, Move::EP));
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
        let safe = Squares(king_path).all(|s| !self.unsafe_for_king(s, self.occ() ^ ksq.bb()));
        if safe {
            list.push(Move::new(ksq, rook, Move::CASTLE));
        }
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
