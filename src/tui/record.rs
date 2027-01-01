//! A game with its moves, and reading and writing PGN.
use crate::board::{Board, START_FEN};
use crate::game;
use crate::types::*;

pub struct Ply {
    pub mv: Move,
    pub san: String,
    /// In pawns, for White, where the game's file has one.
    pub score: Option<f32>,
}

pub struct Record {
    pub event: String,
    pub date: String,
    pub white: String,
    pub black: String,
    /// "1-0", "0-1", "1/2-1/2", or empty while it goes on.
    pub result: String,
    /// Why, when the board does not show it.
    pub reason: String,
    pub plies: Vec<Ply>,
    /// The position before each move, and the last one.
    pub boards: Vec<Board>,
}

/// A move without its decoration, so that `Nxf3+` is also found as `Nf3`.
fn plain(s: &str) -> String {
    let castles = s.starts_with("0-0");
    s.chars()
        .map(|c| if castles && c == '0' { 'O' } else { c })
        .filter(|c| !"+#!?x=".contains(*c))
        .collect()
}

/// Finds the move a person means: `Nf3`, `nf3`, `g1f3`, `e8=Q`.
pub fn find(board: &Board, text: &str) -> Option<Move> {
    let text = plain(text.trim());
    if text.is_empty() {
        return None;
    }
    let moves = board.legal_moves();
    let named: Vec<(Move, String)> =
        moves.iter().map(|&m| (m, plain(&game::san(board, m)))).collect();
    if let Some((m, _)) = named.iter().find(|(_, s)| *s == text) {
        return Some(*m);
    }
    let low = text.to_lowercase();
    if let Some(m) = moves.iter().find(|m| m.uci(false) == low) {
        return Some(*m);
    }
    let mut same = named.iter().filter(|(_, s)| s.to_lowercase() == low);
    same.next().filter(|_| same.next().is_none()).map(|(m, _)| *m)
}

impl Record {
    pub fn new(board: Board) -> Self {
        Record {
            event: String::new(),
            date: String::new(),
            white: "White".into(),
            black: "Black".into(),
            result: String::new(),
            reason: String::new(),
            plies: Vec::new(),
            boards: vec![board],
        }
    }

    pub fn play(&mut self, m: Move, score: Option<f32>) {
        let mut b = self.boards[self.plies.len()];
        self.plies.push(Ply { mv: m, san: game::san(&b, m), score });
        b.make_move(m);
        self.boards.push(b);
    }

    /// Takes back everything after the first `n` moves.
    pub fn cut(&mut self, n: usize) {
        self.plies.truncate(n);
        self.boards.truncate(n + 1);
        self.result.clear();
        self.reason.clear();
    }

    /// How the last position ends the game: see `game::status`.
    pub fn status(&self) -> &'static str {
        let (last, before) = self.boards.split_last().unwrap();
        game::status(last, &before.iter().map(|b| b.hash).collect::<Vec<_>>())
    }

    /// Fills in the result once the board decides it.
    pub fn judge(&mut self) {
        let reason = match self.status() {
            "playing" => return,
            "checkmate" => "by checkmate",
            "stalemate" => "by stalemate",
            "material" => "too few pieces to mate",
            "fifty" => "fifty quiet moves",
            _ => "the same position three times",
        };
        self.reason = reason.into();
        let white_moves = self.boards.last().unwrap().stm == Color::White;
        self.result = match (reason, white_moves) {
            ("by checkmate", true) => "0-1",
            ("by checkmate", false) => "1-0",
            _ => "1/2-1/2",
        }
        .into();
    }

    pub fn from_pgn(text: &str) -> Result<Self, String> {
        let mut r = Record::new(Board::startpos());
        let mut body = String::new();
        let (mut termination, mut result) = (String::new(), String::new());
        for line in text.lines() {
            let line = line.trim();
            if line.starts_with('[') && line.ends_with(']') {
                if !body.trim().is_empty() {
                    break; // the next game of the file
                }
                let (key, rest) = line[1..line.len() - 1].split_once(' ').unwrap_or_default();
                let value = rest.trim().trim_matches('"').to_string();
                match key {
                    "Event" => r.event = value,
                    "Date" => r.date = value.replace(".??", ""),
                    "White" => r.white = value,
                    "Black" => r.black = value,
                    "Result" => result = value,
                    "Termination" => termination = value,
                    "FEN" => r.boards = vec![Board::from_fen(&value)?],
                    _ => {}
                }
            } else if !line.starts_with('%') {
                body.push_str(line.split(';').next().unwrap());
                body.push(' ');
            }
        }
        let (mut comment, mut depth, mut word) = (false, 0, String::new());
        let mut note = String::new();
        for c in body.chars().chain([' ']) {
            if comment {
                if c == '}' {
                    comment = false;
                    // "+0.93 ..." as engines write it, or Lichess's "[%eval 0.93]".
                    let note = note.split("[%eval").last().unwrap().trim_start();
                    let score = note.split([' ', '/', ']', ',']).next().unwrap().parse();
                    if let (Some(p), Ok(v), 0) = (r.plies.last_mut(), score, depth) {
                        p.score = Some(v);
                    }
                } else {
                    note.push(c);
                }
                continue;
            }
            if !c.is_whitespace() && !"{()".contains(c) {
                word.push(c);
                continue;
            }
            let token = std::mem::take(&mut word);
            let token = token.trim_start_matches(|c: char| c.is_ascii_digit() || c == '.');
            // What is left of "1-0" after its number, and "$3" marks, are not moves.
            if depth == 0 && token.starts_with(|c: char| c.is_ascii_alphabetic()) {
                let m = find(r.boards.last().unwrap(), token);
                let m = m.ok_or(format!("move {} is not legal: {token}", r.plies.len() / 2 + 1))?;
                r.play(m, None);
            }
            match c {
                '{' => {
                    comment = true;
                    note.clear();
                }
                '(' => depth += 1,
                ')' => depth -= 1,
                _ => {}
            }
        }
        r.judge();
        if r.result.is_empty() && result != "*" {
            r.result = result;
            r.reason = match termination.as_str() {
                "adjudication" => "both engines agreed",
                "time forfeit" => "on time",
                "resignation" => "by resignation",
                _ => "",
            }
            .into();
        }
        Ok(r)
    }

    pub fn to_pgn(&self) -> String {
        let result = if self.result.is_empty() { "*" } else { &self.result };
        let date = if self.date.is_empty() { "????.??.??" } else { &self.date };
        let event = if self.event.is_empty() { "Stardust in the terminal" } else { &self.event };
        let mut s = String::new();
        for (key, value) in [
            ("Event", event),
            ("Date", date),
            ("White", &self.white),
            ("Black", &self.black),
            ("Result", result),
        ] {
            s += &format!("[{key} \"{value}\"]\n");
        }
        let start = self.boards[0].fen();
        if start != START_FEN {
            s += &format!("[SetUp \"1\"]\n[FEN \"{start}\"]\n");
        }
        s.push('\n');
        let mut line = String::new();
        for (i, p) in self.plies.iter().enumerate() {
            let b = &self.boards[i];
            let mut word = match (b.stm, i) {
                (Color::White, _) => format!("{}. {}", b.fullmove, p.san),
                (_, 0) => format!("{}... {}", b.fullmove, p.san),
                _ => p.san.clone(),
            };
            if let Some(v) = p.score {
                word += &format!(" {{{v:+.2}}}");
            }
            if line.len() + word.len() > 78 {
                s += &format!("{}\n", line.trim_end());
                line.clear();
            }
            line += &word;
            line.push(' ');
        }
        s + &line + result + "\n"
    }

    /// The name of the opening played up to move `n`.
    pub fn opening(&self, n: usize) -> &'static str {
        if self.boards[0].fen() != START_FEN {
            return "";
        }
        let played: Vec<String> = self.plies[..n].iter().map(|p| plain(&p.san)).collect();
        let mut best = (0, "");
        for line in include_str!("openings.txt").lines() {
            let (name, moves) = line.split_once(": ").unwrap();
            let moves: Vec<String> = moves.split(' ').map(plain).collect();
            if moves.len() > best.0 && played.starts_with(&moves) {
                best = (moves.len(), name);
            }
        }
        best.1
    }
}

pub const LIBRARY: [&str; 7] = [
    include_str!("games/stockfish-19.pgn"),
    include_str!("games/berserk-13.pgn"),
    include_str!("games/viridithas-15.pgn"),
    include_str!("games/deep-blue.pgn"),
    include_str!("games/century.pgn"),
    include_str!("games/opera.pgn"),
    include_str!("games/immortal.pgn"),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn library_reads_and_writes() {
        for (text, plies) in LIBRARY.iter().zip([163, 122, 162, 37, 82, 33, 45]) {
            let r = Record::from_pgn(text).unwrap();
            assert_eq!(r.plies.len(), plies, "{}", r.black);
            assert!(!r.result.is_empty());
            let again = Record::from_pgn(&r.to_pgn()).unwrap();
            assert_eq!(again.boards.last().unwrap().fen(), r.boards.last().unwrap().fen());
            assert_eq!((again.result, again.plies[3].score), (r.result, r.plies[3].score));
        }
    }

    #[test]
    fn finds_what_people_type() {
        let b = Board::startpos();
        for text in ["Nf3", "nf3", "g1f3", "Nf3!?"] {
            assert_eq!(find(&b, text).unwrap().uci(false), "g1f3");
        }
        assert!(find(&b, "Nf6").is_none() && find(&b, "").is_none());
        // A small b is the pawn when both could be meant.
        let b = Board::from_fen("4k3/8/8/2p5/1P6/B7/8/4K3 w - - 0 1").unwrap();
        assert_eq!(find(&b, "bxc5").unwrap().uci(false), "b4c5");
    }

    #[test]
    fn names_openings() {
        let pgn = "1. e4 {[%eval 0.3]} e5 (1... c5 2. Nf3) 2. Nf3 $1 Nc6 3. Bb5 a6 *";
        let r = Record::from_pgn(pgn).unwrap();
        assert_eq!(r.opening(6), "Ruy Lopez, Morphy Defence");
        assert_eq!(r.opening(1), "King's Pawn Game");
        assert!(r.result.is_empty() && r.plies[0].score == Some(0.3));
    }
}
