//! Game-level helpers for the website: notation and results.
use crate::board::Board;
use crate::types::*;

/// Standard algebraic notation, e.g. `Nbd7+`.
pub fn san(board: &Board, m: Move) -> String {
    let mut s = String::new();
    let (from, to) = (m.from(), m.to());
    if m.is_castle() {
        s += if to.file() > from.file() { "O-O" } else { "O-O-O" };
    } else {
        let kind = board.kind_at(from).unwrap_or(Kind::Pawn);
        if kind == Kind::Pawn {
            if m.is_capture() {
                s.push((b'a' + from.file()) as char);
            }
        } else {
            s.push(kind.letter().to_ascii_uppercase());
            let moves = board.legal_moves();
            let rivals: Vec<Square> = moves
                .iter()
                .filter(|o| o.to() == to && o.from() != from && !o.is_castle())
                .map(|o| o.from())
                .filter(|&sq| board.kind_at(sq) == Some(kind))
                .collect();
            if !rivals.is_empty() {
                let same_file = rivals.iter().any(|r| r.file() == from.file());
                let same_rank = rivals.iter().any(|r| r.rank() == from.rank());
                let name = from.to_string();
                s += match (same_file, same_rank) {
                    (false, _) => &name[..1],
                    (true, false) => &name[1..],
                    (true, true) => &name,
                };
            }
        }
        if m.is_capture() {
            s.push('x');
        }
        s += &to.to_string();
        if let Some(p) = m.promotion() {
            s.push('=');
            s.push(p.letter().to_ascii_uppercase());
        }
    }
    let mut next = *board;
    next.make_move(m);
    if next.in_check() {
        s.push(if next.legal_moves().is_empty() { '#' } else { '+' });
    }
    s
}

/// `keys` holds the hashes of all earlier positions.
pub fn status(board: &Board, keys: &[u64]) -> &'static str {
    if board.legal_moves().is_empty() {
        return if board.in_check() { "checkmate" } else { "stalemate" };
    }
    if board.insufficient_material() {
        "material"
    } else if board.halfmove >= 100 {
        "fifty"
    } else if keys.iter().filter(|&&k| k == board.hash).count() >= 2 {
        "repetition"
    } else {
        "playing"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn notation() {
        for (fen, uci, want) in [
            (crate::board::START_FEN, "g1f3", "Nf3"),
            ("4k3/8/8/8/8/8/8/R3K2R w KQ - 0 1", "e1g1", "O-O"),
            ("6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1", "a1a8", "Ra8#"),
            ("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8q", "a8=Q+"),
            ("4k3/8/8/R7/8/8/8/R3K3 w - - 0 1", "a1a3", "R1a3"),
            ("4k3/8/8/8/8/5N2/8/1N2K3 w - - 0 1", "b1d2", "Nbd2"),
            ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6", "exd6"),
        ] {
            let b = Board::from_fen(fen).unwrap();
            assert_eq!(san(&b, b.parse_uci(uci).unwrap()), want);
        }
    }
}
