//! The board, a line with the moves, and a prompt.
use super::canvas::{Bit, Canvas, Look, Piece, Scene};
use super::png;
use super::record::{find, Record, LIBRARY};
use super::sound::Sound;
use super::term::{Cell, Key, Pictures, Style, Term};
use super::theme::{mix, Rgb, THEMES};
use super::train::{self, Task};
use crate::board::Board;
use crate::types::*;
use std::time::{Duration, Instant};

/// Seconds between moves when a game plays itself.
const SPEEDS: [f64; 8] = [2.5, 1.6, 1.0, 0.65, 0.4, 0.25, 0.15, 0.09];

/// Each command, what it takes, and what it does.
const COMMANDS: [(&str, &str, &str); 30] = [
    ("new", "[5+3]", "new game, with clocks if given"),
    ("960", "[0-959]", "new game with shuffled pieces"),
    ("continue", "", "the game you left last time"),
    ("undo", "", "take a move back"),
    ("flip", "[auto]", "turn the board; auto: each move"),
    ("puzzle", "[n]", "mate in two"),
    ("guess", "<n>", "find the winner's moves in a game"),
    ("find", "", "click the named squares, 30 s"),
    ("hint", "", "which piece, in a puzzle or guess"),
    ("stop", "", "leave a puzzle or guess"),
    ("threats", "", "show pieces that can be won"),
    ("blind", "", "hide the pieces"),
    ("mark", "<e4|e2e4>", "a square or arrow, or right drag"),
    ("games", "", "list famous games"),
    ("watch", "<n>", "play one of them"),
    ("speed", "<1-8>", "how fast it plays"),
    ("moves", "", "the whole game"),
    ("open", "<file>", "read a pgn"),
    ("save", "<file>", "write a pgn"),
    ("picture", "[file]", "write the board as a png"),
    ("pgn", "", "copy the game"),
    ("fen", "[fen]", "copy or set the position"),
    ("info", "", "players, opening, material"),
    ("theme", "[name]", "colours"),
    ("pieces", "", "shaded or flat"),
    ("sound", "", "on or off"),
    ("resign", "", ""),
    ("draw", "", ""),
    ("help", "", ""),
    ("quit", "", ""),
];

/// How long one board fades into the next, and how long the pieces take to arrive.
const FADE: f64 = 0.4;
const ARRIVE: f64 = 0.45;

struct Motion {
    start: f64,
    time: f64,
    /// The position the pieces move over, and the squares they left.
    base: usize,
    moves: Vec<(Piece, Square, Square)>,
    /// What is taken, where, and by a piece from where.
    takes: Option<(Piece, Square, Square)>,
}

/// Where the board is and how large a square is, in characters.
#[derive(Default, Clone, Copy)]
struct Layout {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    /// The line with the moves; the prompt is under it.
    line: usize,
}

/// Lines shown in place of the board.
struct Page {
    lines: Vec<String>,
    games: bool,
    /// The first line shown.
    top: usize,
}

struct App {
    game: Record,
    at: usize,
    page: Option<Page>,
    flip: bool,
    theme: usize,
    picked: Option<Square>,
    /// A piece held by the mouse, and the character it is over.
    drag: Option<(Square, usize, usize)>,
    /// Which pieces a pawn may become.
    promote: Vec<Move>,
    input: String,
    past: Vec<String>,
    /// Which line of the past the prompt shows.
    recall: usize,
    note: String,
    auto: bool,
    speed: usize,
    next: f64,
    motion: Option<Motion>,
    bits: Vec<Bit>,
    /// Pieces taken since the last frame: what, where, and from where it was hit.
    fresh: Vec<(Piece, Square, Square)>,
    /// When the king falls, and whether it has.
    ending: Option<f64>,
    fell: bool,
    clock: Option<([f64; 2], f64)>,
    sound: Sound,
    place: Layout,
    quit: bool,
    copied: Option<String>,
    look: Look,
    /// The theme on the screen, and the one it came from since when.
    wears: usize,
    fade: Option<(usize, f64)>,
    /// When the pieces came onto the board.
    arrived: f64,
    /// The square chosen with the keys.
    cursor: Option<Square>,
    marks: Vec<(Square, Square)>,
    mark_from: Option<Square>,
    threats: bool,
    blind: bool,
    /// Turn the board to whoever moves.
    turning: bool,
    task: Option<Task>,
    /// The other side's move in a task, and when it comes.
    answer: Option<(Move, f64)>,
    puzzle: usize,
    /// Whether the game is worth keeping for the next time.
    own: bool,
}

/// The folder for the last game and the settings.
fn folder() -> Option<std::path::PathBuf> {
    let set = |name: &str| std::env::var_os(name).filter(|v| !v.is_empty());
    let base = set("XDG_STATE_HOME").map(std::path::PathBuf::from);
    let base = base.or_else(|| set("HOME").map(|h| std::path::Path::new(&h).join(".local/state")));
    base.map(|b| b.join("stardust"))
}

fn layout(cols: usize, rows: usize, cell: Option<(f32, f32)>, pictures: bool) -> Option<Layout> {
    (1..=8).rev().filter(|&h| pictures || h != 7).find_map(|h| {
        let tall = cell.filter(|_| pictures).map_or(2.0, |(x, y)| y / x);
        let w = (h as f32 * tall).round() as usize;
        // The board, its letters, the moves and the prompt.
        let need = 8 * h + 3;
        (8 * w + 4 <= cols && need <= rows).then(|| {
            let spare = rows - need;
            let y = (spare >= 2) as usize;
            Layout { x: 3, y, w, h, line: y + 8 * h + 1 + (spare >= 1) as usize }
        })
    })
}

/// Writes a file, never over an existing one.
fn new_file(path: &str, data: &[u8]) -> Result<(), String> {
    let file = std::fs::OpenOptions::new().write(true).create_new(true).open(path);
    file.and_then(|mut f| std::io::Write::write_all(&mut f, data)).map_err(|e| match e.kind() {
        std::io::ErrorKind::AlreadyExists => "exists already".into(),
        _ => e.to_string(),
    })
}

fn named(text: &str) -> Option<Square> {
    match text.as_bytes() {
        &[f @ b'a'..=b'h', r @ b'1'..=b'8'] => Some(Square::new(f - b'a', r - b'1')),
        _ => None,
    }
}

fn squares() -> impl Iterator<Item = Square> {
    (0..64).map(|i| Square::new(i % 8, i / 8))
}

fn shared_start(names: &[&str]) -> String {
    let Some((first, rest)) = names.split_first() else { return String::new() };
    let same = |(i, c): &(usize, char)| rest.iter().all(|n| n[*i..].starts_with(*c));
    first.char_indices().take_while(same).map(|(_, c)| c).collect()
}

impl App {
    fn new(theme: usize) -> Self {
        App {
            game: Record::new(Board::startpos()),
            at: 0,
            page: None,
            flip: false,
            theme,
            picked: None,
            drag: None,
            promote: Vec::new(),
            input: String::new(),
            past: Vec::new(),
            recall: 0,
            note: String::new(),
            auto: false,
            speed: 3,
            next: 0.0,
            motion: None,
            bits: Vec::new(),
            fresh: Vec::new(),
            ending: None,
            fell: false,
            clock: None,
            sound: Sound::new(),
            place: Layout::default(),
            quit: false,
            copied: None,
            look: Look::Shaded,
            wears: theme,
            fade: None,
            arrived: 0.0,
            cursor: None,
            marks: Vec::new(),
            mark_from: None,
            threats: false,
            blind: false,
            turning: false,
            task: None,
            answer: None,
            puzzle: 0,
            own: true,
        }
    }

    // ---- What stays for the next time

    fn remember(&mut self) {
        let text = folder().and_then(|d| std::fs::read_to_string(d.join("settings")).ok());
        for line in text.iter().flat_map(|t| t.lines()) {
            match line.split_once(' ') {
                Some(("theme", name)) => {
                    self.theme = THEMES.iter().position(|t| t.name == name).unwrap_or(self.theme)
                }
                Some(("pieces", "flat")) => self.look = Look::Flat,
                Some(("puzzle", n)) => self.puzzle = n.parse().unwrap_or(0),
                _ => {}
            }
        }
    }

    fn keep(&self) -> std::io::Result<()> {
        let Some(dir) = folder() else { return Ok(()) };
        std::fs::create_dir_all(&dir)?;
        let look = if self.look == Look::Flat { "flat" } else { "shaded" };
        let theme = THEMES[self.theme].name;
        let text = format!("theme {theme}\npieces {look}\npuzzle {}\n", self.puzzle);
        std::fs::write(dir.join("settings"), text)?;
        if self.own && !self.game.plies.is_empty() {
            std::fs::write(dir.join("last.pgn"), self.game.to_pgn())?;
        }
        Ok(())
    }

    /// The theme chosen, or the one being typed.
    fn theme_shown(&self) -> usize {
        let typed = self.input.strip_prefix("theme ").map(str::trim).filter(|t| !t.is_empty());
        typed.and_then(|t| THEMES.iter().position(|x| x.name.starts_with(t))).unwrap_or(self.theme)
    }

    fn board(&self) -> &Board {
        &self.game.boards[self.at]
    }

    fn say(&mut self, text: impl Into<String>) {
        self.note = text.into();
    }

    /// Column and row as shown, from the top left.
    fn spot(&self, sq: Square) -> (i32, i32) {
        let (x, y) = (sq.file() as i32, 7 - sq.rank() as i32);
        if self.flip {
            (7 - x, 7 - y)
        } else {
            (x, y)
        }
    }

    fn shown(&self, sq: Square) -> usize {
        let (x, y) = self.spot(sq);
        (y * 8 + x) as usize
    }

    /// The square under a character.
    fn under(&self, x: usize, y: usize) -> Option<Square> {
        let p = self.place;
        if p.w == 0 || x < p.x || y < p.y || self.page.is_some() {
            return None;
        }
        let (f, r) = ((x - p.x) / p.w, (y - p.y) / p.h);
        (f < 8 && r < 8).then(|| {
            let (f, r) = (f as u8, r as u8);
            if self.flip {
                Square::new(7 - f, r)
            } else {
                Square::new(f, 7 - r)
            }
        })
    }

    // ---- Moving through a game

    fn glide(&mut self, base: usize, mv: Move, back: bool, time: f64, now: f64) {
        self.land(now);
        let before = self.game.boards[base];
        let (from, to) = (mv.from(), mv.to());
        let us = before.stm;
        let mut moves = Vec::new();
        if mv.is_castle() {
            let king_side = to.file() > from.file();
            let at = |file| Square::new(file, from.rank());
            let (k, r) = if king_side { (at(6), at(5)) } else { (at(2), at(3)) };
            moves.extend([((us, Kind::Rook), to, r), ((us, Kind::King), from, k)]);
        } else if let Some(p) = before.piece_at(from) {
            moves.push((p, from, to));
        }
        let takes = mv.is_capture().then(|| {
            let sq = if mv.is_ep() { Square::new(to.file(), from.rank()) } else { to };
            before.piece_at(sq).map(|p| (p, sq, from))
        });
        if back {
            moves.iter_mut().for_each(|m| (m.1, m.2) = (m.2, m.1));
        }
        let takes = takes.flatten().filter(|_| !back);
        self.motion = Some(Motion { start: now, time, base, moves, takes });
        if time == 0.0 {
            self.land(now);
        }
    }

    /// The pieces on their way arrive.
    fn land(&mut self, now: f64) {
        let Some(m) = self.motion.take() else { return };
        self.fresh.extend(m.takes);
        self.sound.play(m.takes.is_some(), now);
    }

    fn go(&mut self, n: usize, now: f64) {
        let n = n.min(self.game.plies.len());
        let time = if self.auto { (SPEEDS[self.speed] * 0.7).min(0.18) } else { 0.14 };
        if n == self.at + 1 {
            self.glide(self.at, self.game.plies[self.at].mv, false, time, now);
        } else if n + 1 == self.at {
            self.glide(n, self.game.plies[n].mv, true, time, now);
        } else if n != self.at {
            self.motion = None;
            self.bits.clear();
        } else {
            return;
        }
        self.at = n;
        self.picked = None;
        self.fell = false;
        let over = n > 0 && n == self.game.plies.len() && !self.game.result.is_empty();
        self.ending = over.then_some(now + time + 0.3);
    }

    /// A person plays `mv` on the position shown.
    fn play(&mut self, mv: Move, glide: bool, now: f64) {
        self.marks.clear();
        if self.task.is_some() {
            return self.attempt(mv, glide, now);
        }
        self.make(mv, glide, now);
    }

    /// A move in a puzzle or a guessed game.
    fn attempt(&mut self, mv: Move, glide: bool, now: f64) {
        self.picked = None;
        if self.answer.is_some() {
            return;
        }
        let name = crate::game::san(self.board(), mv);
        let board = *self.board();
        match &mut self.task {
            Some(Task::Puzzle { left, .. }) => {
                if !train::solves(&board, mv, *left) {
                    let left = *left;
                    return self.say(format!("{name}: no mate in {left}"));
                }
                *left -= 1;
                let left = *left;
                self.make(mv, glide, now);
                if left == 0 || !self.game.result.is_empty() {
                    self.task = None;
                } else {
                    let reply = train::defend(self.board(), left);
                    self.answer = reply.map(|m| (m, now + 0.6));
                    self.say("yes, and now?");
                }
            }
            Some(Task::Guess { found, asked, missed, .. }) => {
                let right = self.game.plies[self.at].mv == mv;
                if !right && !*missed {
                    *missed = true;
                    return self.say(format!("not {name}, one more try"));
                }
                *asked += 1;
                *found += (right && !*missed) as usize;
                *missed = false;
                let text = match right {
                    true => format!("yes  {found}/{asked}"),
                    false => {
                        format!("{} was played  {found}/{asked}", self.game.plies[self.at].san)
                    }
                };
                self.go(self.at + 1, now);
                self.say(text);
                self.follow(now);
            }
            _ => {}
        }
    }

    /// In a guessed game, the other side's move comes by itself.
    fn follow(&mut self, now: f64) {
        let Some(Task::Guess { side, found, asked, .. }) = self.task else { return };
        if self.at == self.game.plies.len() {
            self.task = None;
            self.ending = None;
            self.fell = true;
            self.say(format!("{} found {found} of {asked}", self.game.result));
        } else if self.board().stm != side {
            self.answer = Some((self.game.plies[self.at].mv, now + 0.7));
        }
    }

    fn make(&mut self, mv: Move, glide: bool, now: f64) {
        if self.at < self.game.plies.len() {
            self.game.cut(self.at);
        } else if !self.game.result.is_empty() {
            return self.say("game over: new, or undo");
        }
        let us = self.board().stm.idx();
        if let Some((time, step)) = &mut self.clock {
            if !self.game.plies.is_empty() {
                time[us] += *step;
            }
        }
        self.auto = false;
        self.fell = false;
        self.game.play(mv, None);
        self.game.judge();
        self.glide(self.at, mv, false, if glide { 0.14 } else { 0.0 }, now);
        self.at += 1;
        self.picked = None;
        self.ending = (!self.game.result.is_empty()).then_some(now + 0.45);
    }

    /// Plays from one square to another, asking first which piece a pawn becomes.
    fn try_move(&mut self, from: Square, to: Square, glide: bool, now: f64) -> bool {
        let moves = self.board().legal_moves();
        let fits = |m: &&Move| {
            m.from() == from
                && (m.to() == to
                    || (m.is_castle()
                        && to == Square::new(if m.to().file() > 4 { 6 } else { 2 }, from.rank())))
        };
        let found: Vec<Move> = moves.iter().filter(fits).copied().collect();
        // In Chess960 the king may also simply step there; its rook's square always castles.
        let found = match found.iter().find(|m| !m.is_castle()) {
            Some(&step) if found.iter().any(|m| m.is_castle()) => vec![step],
            _ => found,
        };
        match found[..] {
            [] => return false,
            [m] => self.play(m, glide, now),
            _ => self.promote = found,
        }
        true
    }

    fn start(&mut self, game: Record, auto: bool, now: f64) {
        self.game = game;
        self.at = 0;
        (self.motion, self.ending, self.picked, self.clock) = (None, None, None, None);
        self.fell = false;
        self.flip = false;
        (self.task, self.answer, self.own) = (None, None, !auto);
        self.marks.clear();
        self.arrived = now;
        self.bits.clear();
        self.auto = auto;
        self.next = now + 0.8;
    }

    fn end(&mut self, result: &str, reason: &str, now: f64) {
        if self.at < self.game.plies.len() || !self.game.result.is_empty() {
            return self.say("this game has its result already");
        }
        self.game.result = result.into();
        self.game.reason = reason.into();
        self.ending = Some(now);
    }

    fn undo(&mut self, now: f64) {
        if self.at == 0 {
            return;
        }
        let at = self.at - 1;
        self.auto = false;
        self.go(at, now);
        self.game.cut(at);
        self.ending = None;
    }

    // ---- The prompt

    /// The legal moves whose name starts like this.
    fn fitting(&self, typed: &str) -> Vec<Move> {
        // "Nd4" also finds Nxd4, but "Nx" finds only what takes.
        let takes = typed.contains('x');
        let plain = |s: &str| if takes { s.to_string() } else { s.replace('x', "") };
        let (board, low) = (self.board(), typed.to_lowercase());
        let named: Vec<(Move, String)> =
            board.legal_moves().iter().map(|&m| (m, plain(&crate::game::san(board, m)))).collect();
        let pick = |fits: &dyn Fn(&(Move, String)) -> bool| -> Vec<Move> {
            named.iter().filter(|n| fits(n)).map(|n| n.0).collect()
        };
        // As written first: a small b is a pawn, a large one the bishop.
        let exact = pick(&|n| n.1.starts_with(typed));
        if !exact.is_empty() {
            return exact;
        }
        pick(&|n| n.1.to_lowercase().starts_with(&low) || n.0.uci(false).starts_with(&low))
    }

    /// The commands that start like the first word.
    fn commands(word: &str) -> Vec<(&'static str, &'static str)> {
        let fits = COMMANDS.iter().filter(|c| word.len() > 1 && c.0.starts_with(word));
        fits.map(|c| (c.0, c.1)).collect()
    }

    /// What would complete the line, shown faintly after it.
    fn hint(&self) -> String {
        if self.input.is_empty() {
            let new = self.game.plies.is_empty() && self.past.is_empty() && self.page.is_none();
            return if new { "e4, or help".into() } else { String::new() };
        }
        if let Some(name) = self.input.strip_prefix("theme ").filter(|t| !t.is_empty()) {
            let full = THEMES.iter().map(|t| t.name).find(|n| n.starts_with(name));
            return full.map_or(String::new(), |f| f[name.len()..].to_string());
        }
        if let [(name, takes)] = Self::commands(self.input.trim_end())[..] {
            let rest = &name[self.input.trim_end().len()..];
            let gap = if takes.is_empty() || self.input.ends_with(' ') { "" } else { " " };
            return format!("{rest}{gap}{takes}");
        }
        String::new()
    }

    fn enter(&mut self, now: f64) {
        let typed = std::mem::take(&mut self.input).trim().to_string();
        self.page = None;
        if typed.is_empty() {
            return;
        }
        if self.past.last() != Some(&typed) {
            self.past.push(typed.clone());
        }
        self.recall = self.past.len();
        let line = typed.trim_start_matches('/');
        let (word, rest) = line.split_once(' ').unwrap_or((line, ""));
        let known = COMMANDS.iter().find(|c| c.0 == word).map(|c| c.0);
        let mut could = Vec::new();
        if known.is_none() {
            // The start of a move is enough when only one goes on like that.
            if line.len() > 1 {
                could = self.fitting(line);
            }
            let only = could.first().copied().filter(|_| could.len() == 1);
            if let Some(m) = find(self.board(), line).or(only) {
                return self.play(m, true, now);
            }
        }
        match (known, &Self::commands(word)[..]) {
            (Some(name), _) | (None, &[(name, _)]) => self.run(name, rest.trim(), now),
            _ if !could.is_empty() => {
                let name = |m: &Move| crate::game::san(self.board(), *m);
                let names: Vec<String> = could.iter().map(name).collect();
                self.say(format!("{typed}: {}?", names.join(" or ")));
            }
            _ => self.say(format!("{typed}: not a legal move or command")),
        }
    }

    fn run(&mut self, name: &str, rest: &str, now: f64) {
        let path = match rest.strip_prefix("~/") {
            Some(r) => format!("{}/{r}", std::env::var("HOME").unwrap_or_default()),
            None => rest.to_string(),
        };
        match name {
            "new" => {
                let (a, b) = rest.split_once('+').unwrap_or((rest, "0"));
                let clock = match (a.trim().parse::<f64>(), b.trim().parse::<f64>()) {
                    _ if rest.is_empty() => None,
                    (Ok(a), Ok(b)) if a > 0.0 && a <= 600.0 && (0.0..=600.0).contains(&b) => {
                        Some(([a * 60.0; 2], b))
                    }
                    _ => return self.say("new 5+3: five minutes, three seconds a move"),
                };
                self.start(Record::new(Board::startpos()), false, now);
                self.clock = clock;
            }
            "960" => {
                let number = rest.parse().ok().filter(|n| *n < 960);
                if number.is_none() && !rest.is_empty() {
                    return self.say("960 takes a number from 0 to 959");
                }
                let number = number.unwrap_or_else(|| train::chance(960));
                self.start(Record::new(train::start_position(number)), false, now);
                self.say(format!("position {number}"));
            }
            "continue" => {
                let text = folder().map(|d| std::fs::read_to_string(d.join("last.pgn")));
                match text.and_then(|t| Record::from_pgn(&t.ok()?).ok()) {
                    Some(g) => {
                        self.start(g, false, now);
                        self.at = self.game.plies.len();
                    }
                    None => self.say("no game left from last time"),
                }
            }
            "puzzle" => {
                let all = train::puzzles();
                let number = match rest.parse::<usize>() {
                    Ok(n) if (1..=all.len()).contains(&n) => n,
                    _ if rest.is_empty() => self.puzzle % all.len() + 1,
                    _ => return self.say(format!("puzzle 1 to {}", all.len())),
                };
                self.start(Record::new(Board::from_fen(all[number - 1]).unwrap()), false, now);
                (self.puzzle, self.own) = (number, false);
                self.flip = self.board().stm == Color::Black;
                self.task = Some(Task::Puzzle { number, left: 2 });
            }
            "guess" => match rest.parse::<usize>() {
                Ok(n) if (1..=LIBRARY.len()).contains(&n) => {
                    self.start(Record::from_pgn(LIBRARY[n - 1]).unwrap(), false, now);
                    let side = if self.game.result == "0-1" { Color::Black } else { Color::White };
                    self.own = false;
                    self.flip = side == Color::Black;
                    // The opening is known; the guessing starts after it.
                    self.at = 12.min(self.game.plies.len() - 1);
                    self.task = Some(Task::Guess { side, found: 0, asked: 0, missed: false });
                    self.follow(now);
                }
                _ => self.say(format!("guess 1 to {}, see games", LIBRARY.len())),
            },
            "find" => {
                self.start(Record::new(Board::startpos()), false, now);
                self.own = false;
                let want = Square::new(train::chance(8) as u8, train::chance(64) as u8 / 8);
                self.task = Some(Task::Find { want, hits: 0, until: now + 30.0 });
            }
            "hint" => {
                let board = self.board();
                let right = match &self.task {
                    _ if self.answer.is_some() => None,
                    Some(Task::Puzzle { left, .. }) => {
                        let moves = board.legal_moves();
                        moves.iter().copied().find(|&m| train::solves(board, m, *left))
                    }
                    Some(Task::Guess { .. }) => Some(self.game.plies[self.at].mv),
                    _ => return self.say("hint works in puzzle and guess"),
                };
                self.marks.extend(right.map(|m| (m.from(), m.from())));
            }
            "stop" => {
                (self.task, self.answer) = (None, None);
                self.auto = false;
            }
            "threats" => self.threats = !self.threats,
            "blind" => self.blind = !self.blind,
            "mark" => {
                let squares: Option<Vec<Square>> = (rest.len().is_multiple_of(2)
                    && rest.is_ascii())
                .then(|| (0..rest.len() / 2).map(|i| &rest[2 * i..2 * i + 2]))
                .and_then(|parts| parts.map(named).collect());
                match squares.as_deref() {
                    Some(&[a]) => self.mark(a, a),
                    Some(&[a, z]) => self.mark(a, z),
                    _ if rest.is_empty() => self.marks.clear(),
                    _ => self.say("mark e4 or mark e2e4"),
                }
            }
            "moves" => {
                let moves = self.moves(usize::MAX / 4);
                let mut lines = Vec::new();
                let mut line = String::new();
                for (word, _) in &moves {
                    let first = word.contains('.') || Some(word) == moves.last().map(|m| &m.0);
                    if first && line.len() >= 22 * 2 {
                        lines.push(std::mem::take(&mut line));
                    } else if first {
                        line = format!("{line:<0$}", line.len().div_ceil(22) * 22);
                    }
                    line += word;
                    line.push(' ');
                }
                lines.push(line);
                self.page = Some(Page { lines, games: false, top: 0 });
            }
            "undo" if self.task.is_some() => self.say("stop first"),
            "undo" => self.undo(now),
            "flip" if rest == "auto" => {
                self.turning = !self.turning;
                self.say(if self.turning { "turns with each move" } else { "stays as it is" });
            }
            "flip" => self.flip = !self.flip,
            "picture" => {
                let name = if rest.is_empty() {
                    let free =
                        |n: &usize| !std::path::Path::new(&format!("board-{n}.png")).exists();
                    format!("board-{}.png", (1..).find(free).unwrap())
                } else {
                    path.clone()
                };
                match new_file(&name, &self.picture(now)) {
                    Ok(()) => self.say(format!("wrote {name}")),
                    Err(e) => self.say(format!("{name}: {e}")),
                }
            }
            "pieces" => {
                self.look = if self.look == Look::Flat { Look::Shaded } else { Look::Flat };
            }
            "games" => {
                let lines = LIBRARY.iter().enumerate().map(|(i, text)| {
                    let g = Record::from_pgn(text).unwrap();
                    let last = |name: &str| name.split(" and ").next().unwrap().to_string();
                    let names = format!("{} - {}", last(&g.white), last(&g.black));
                    format!("{}  {names:<38} {:>7}  {}", i + 1, g.result, &g.date[..4])
                });
                self.page = Some(Page { lines: lines.collect(), games: true, top: 0 });
            }
            "watch" => match rest.parse::<usize>() {
                Ok(n) if (1..=LIBRARY.len()).contains(&n) => {
                    self.start(Record::from_pgn(LIBRARY[n - 1]).unwrap(), true, now);
                }
                _ => self.say(format!("watch 1 to {}, see games", LIBRARY.len())),
            },
            "speed" => match rest.parse::<usize>() {
                Ok(n) if (1..=SPEEDS.len()).contains(&n) => self.speed = n - 1,
                _ => self.say(format!("speed is {}, from 1 to 8", self.speed + 1)),
            },
            "open" | "save" if rest.is_empty() => self.say(format!("{name} which file?")),
            "open" => {
                let read = std::fs::read(&path).map_err(|e| e.to_string());
                match read.and_then(|b| Record::from_pgn(&String::from_utf8_lossy(&b))) {
                    Ok(g) => self.start(g, true, now),
                    Err(e) => self.say(format!("{rest}: {e}")),
                }
            }
            "save" => match new_file(&path, self.game.to_pgn().as_bytes()) {
                Ok(()) => self.say(format!("wrote {rest}")),
                Err(e) => self.say(format!("{rest}: {e}")),
            },
            "pgn" => {
                self.copied = Some(self.game.to_pgn());
                self.say("copied pgn");
            }
            "fen" if rest.is_empty() => {
                let fen = self.board().fen();
                self.say(fen.clone());
                self.copied = Some(fen);
            }
            "fen" => match Board::from_fen(rest) {
                Ok(b) => self.start(Record::new(b), false, now),
                Err(e) => self.say(format!("not a position: {e}")),
            },
            "info" => {
                let g = &self.game;
                let worth = |k: Kind| [1, 3, 3, 5, 9, 0][k as usize];
                let lead: i32 = squares()
                    .filter_map(|sq| self.board().piece_at(sq))
                    .map(|(c, k)| if c == Color::White { worth(k) } else { -worth(k) })
                    .sum();
                let mut parts = vec![format!("{} - {}", g.white, g.black)];
                parts.extend(Some(g.opening(self.at).to_string()).filter(|o| !o.is_empty()));
                parts.push(format!("material {lead:+}"));
                let score = self.at.checked_sub(1).and_then(|i| g.plies[i].score);
                parts.extend(score.map(|v| format!("score {v:+.2}")));
                self.say(parts.join(", "));
            }
            "theme" => {
                self.theme = match THEMES.iter().position(|t| t.name == rest) {
                    Some(i) => i,
                    None if rest.is_empty() => (self.theme + 1) % THEMES.len(),
                    None => {
                        return self.say(format!("themes: {}", THEMES.map(|t| t.name).join(" ")))
                    }
                };
                self.say(format!("theme {}", THEMES[self.theme].name));
            }
            "sound" => {
                self.sound.switch();
                self.say(if self.sound.on { "sound on" } else { "sound off" });
            }
            "resign" => {
                let white = self.board().stm == Color::White;
                self.end(if white { "0-1" } else { "1-0" }, "by resignation", now);
            }
            "draw" => self.end("1/2-1/2", "by agreement", now),
            "help" => {
                let mut lines = vec!["e4 Nf3 O-O g1f3   a move, or use the mouse".to_string()];
                for (name, takes, what) in COMMANDS.iter().filter(|c| !c.2.is_empty()) {
                    lines.push(format!("{:<17} {what}", format!("{name} {takes}")));
                }
                lines.push("resign draw quit".into());
                lines.push("← → step   space play   ↑ ↓ history".into());
                lines.push("tab: complete, or move with the arrow keys".into());
                self.page = Some(Page { lines, games: false, top: 0 });
            }
            _ => self.quit = true,
        }
    }

    // ---- Keys and mouse

    fn mark(&mut self, a: Square, z: Square) {
        match self.marks.iter().position(|m| *m == (a, z)) {
            Some(i) => drop(self.marks.remove(i)),
            None => self.marks.push((a, z)),
        }
    }

    /// A click on a square, or Enter with the keys.
    fn touch(&mut self, sq: Square, now: f64) {
        if let Some(Task::Find { want, hits, .. }) = &mut self.task {
            if sq != *want {
                let name = sq.to_string();
                return self.say(format!("that was {name}"));
            }
            *hits += 1;
            let old = *want;
            while *want == old {
                *want = Square::new(train::chance(8) as u8, train::chance(64) as u8 / 8);
            }
            return;
        }
        if let Some(from) = self.picked.filter(|&p| p != sq) {
            if self.try_move(from, sq, true, now) {
                self.picked = None;
                return;
            }
        }
        let ours = self.board().piece_at(sq).is_some_and(|p| p.0 == self.board().stm);
        // A second click puts the piece down again.
        self.picked = Some(sq).filter(|_| ours && self.picked != Some(sq));
    }

    fn key(&mut self, key: Key, now: f64) {
        if key == Key::Quit {
            self.quit = true;
            return;
        }
        if !matches!(key, Key::Release(..) | Key::Drag(..)) {
            self.note.clear();
        }
        if !self.promote.is_empty() {
            let kind = match key {
                Key::Char('q' | 'Q') | Key::Enter => Kind::Queen,
                Key::Char('r' | 'R') => Kind::Rook,
                Key::Char('b' | 'B') => Kind::Bishop,
                Key::Char('n' | 'N') => Kind::Knight,
                Key::Esc | Key::Back | Key::Press(..) => return self.promote.clear(),
                _ => return,
            };
            let moves = std::mem::take(&mut self.promote);
            if let Some(m) = moves.iter().find(|m| m.promotion() == Some(kind)) {
                self.play(*m, true, now);
            }
            return;
        }
        let empty = self.input.is_empty();
        if let Some(page) = &mut self.page {
            let most = page.lines.len().saturating_sub(self.place.line - self.place.y);
            match key {
                Key::Up | Key::Wheel(-1) => return page.top = page.top.max(1) - 1,
                Key::Down | Key::Wheel(_) => return page.top = (page.top + 1).min(most),
                _ => {}
            }
        }
        if let Some(sq) = self.cursor.filter(|_| empty && self.page.is_none()) {
            let (dx, dy) = match key {
                Key::Up => (0, 1),
                Key::Down => (0, -1),
                Key::Left => (-1, 0),
                Key::Right => (1, 0),
                Key::Enter | Key::Char(' ') => return self.touch(sq, now),
                _ => (0, 0),
            };
            if (dx, dy) != (0, 0) {
                let turn = if self.flip { -1 } else { 1 };
                let step = |v: u8, d: i32| (v as i32 + d * turn).clamp(0, 7) as u8;
                self.cursor = Some(Square::new(step(sq.file(), dx), step(sq.rank(), dy)));
                return;
            }
        }
        let stepping = matches!(
            key,
            Key::Left | Key::Right | Key::Home | Key::End | Key::Wheel(_) | Key::Char(' ')
        );
        if stepping && self.task.is_some() && (empty || key != Key::Char(' ')) {
            return;
        }
        match key {
            Key::MarkFrom(x, y) => self.mark_from = self.under(x, y),
            Key::MarkTo(x, y) => {
                if let (Some(a), Some(z)) = (self.mark_from.take(), self.under(x, y)) {
                    self.mark(a, z);
                }
            }
            Key::Tab if empty => {
                let home = Square::new(4, if self.board().stm == Color::White { 1 } else { 6 });
                self.cursor = if self.cursor.is_some() { None } else { Some(home) };
            }
            Key::Tab if self.input.starts_with("theme ") => self.input += &self.hint(),
            Key::Char(' ') if empty => {
                self.page = None;
                self.auto = !self.auto && !self.game.plies.is_empty();
                self.next = now;
                if self.auto && self.at == self.game.plies.len() {
                    self.go(0, now);
                    self.next = now + 0.6;
                }
            }
            Key::Char(c @ ('+' | '=' | '-')) if empty => {
                let up = c != '-';
                self.speed = if up { self.speed + 1 } else { self.speed.max(1) - 1 };
                self.speed = self.speed.min(SPEEDS.len() - 1);
                self.say(format!("speed {}", self.speed + 1));
            }
            Key::Char(c) if self.input.len() < 120 => {
                self.input.push(c);
                self.picked = None;
            }
            Key::Back => {
                self.input.pop();
            }
            Key::Wipe => self.input.clear(),
            Key::Enter => self.enter(now),
            Key::Tab => {
                let names: Vec<&str> = Self::commands(&self.input).iter().map(|c| c.0).collect();
                let more = shared_start(&names);
                if more.len() > self.input.len() {
                    self.input = more;
                } else if names.len() > 1 {
                    self.say(names.join("  "));
                }
            }
            Key::Up | Key::Down => {
                let last = self.past.len();
                self.recall = if key == Key::Up {
                    self.recall.max(1) - 1
                } else {
                    (self.recall + 1).min(last)
                };
                self.input = self.past.get(self.recall).cloned().unwrap_or_default();
            }
            Key::Left | Key::Wheel(-1) => {
                self.auto = false;
                self.go(self.at.max(1) - 1, now);
            }
            Key::Right | Key::Wheel(_) => {
                self.auto = false;
                self.go(self.at + 1, now);
            }
            Key::Home => {
                self.auto = false;
                self.go(0, now);
            }
            Key::End => {
                self.auto = false;
                self.go(self.game.plies.len(), now);
            }
            Key::Esc => {
                self.input.clear();
                (self.picked, self.page, self.cursor) = (None, None, None);
                self.marks.clear();
            }
            Key::Press(_, y) if self.page.is_some() => {
                let games = self.page.take().is_some_and(|p| p.games);
                let row = (y + 1).saturating_sub(self.place.y);
                if games && (1..=LIBRARY.len()).contains(&row) {
                    self.run("watch", &row.to_string(), now);
                }
            }
            Key::Press(x, y) => {
                if let Some(sq) = self.under(x, y) {
                    self.touch(sq, now);
                }
            }
            Key::Drag(x, y) => {
                if let Some(sq) = self.picked {
                    if self.drag.is_some() || self.under(x, y) != Some(sq) {
                        self.drag = Some((sq, x, y));
                    }
                }
            }
            Key::Release(x, y) => {
                if let Some((from, ..)) = self.drag.take() {
                    self.picked = None;
                    if let Some(to) = self.under(x, y).filter(|&to| to != from) {
                        if !self.try_move(from, to, false, now) {
                            self.say("not a legal move");
                        }
                    }
                }
            }
            _ => {}
        }
    }

    // ---- Time

    fn tick(&mut self, now: f64, passed: f64, canvas: &Canvas) {
        if self.motion.as_ref().is_some_and(|m| now >= m.start + m.time) {
            self.land(now);
        }
        let shown = self.theme_shown();
        if shown != self.wears {
            self.fade = Some((std::mem::replace(&mut self.wears, shown), now));
        }
        self.fade = self.fade.filter(|f| now < f.1 + FADE);
        if let Some((mv, _)) = self.answer.filter(|a| now >= a.1 && self.motion.is_none()) {
            self.answer = None;
            if matches!(self.task, Some(Task::Guess { .. })) {
                let note = std::mem::take(&mut self.note);
                self.go(self.at + 1, now);
                self.say(note);
                self.follow(now);
            } else {
                self.make(mv, true, now);
            }
        }
        if let Some(Task::Find { hits, until, .. }) = self.task {
            if now >= until {
                self.task = None;
                self.say(format!("{hits} squares in 30 s"));
            }
        }
        if self.turning && self.motion.is_none() && self.task.is_none() {
            self.flip = self.board().stm == Color::Black;
        }
        let (n, theme) = (canvas.n as i32, &THEMES[self.wears]);
        for (piece, sq, from) in std::mem::take(&mut self.fresh) {
            let ((x, y), (fx, fy)) = (self.spot(sq), self.spot(from));
            let push = [(x - fx) as f32, (y - fy) as f32];
            self.bits.extend(canvas.smash(theme, piece, (x * n, y * n), push, now));
        }
        self.bits.retain(|b| !b.gone(now));
        if self.auto && now >= self.next {
            if self.at < self.game.plies.len() {
                self.go(self.at + 1, now);
                self.next = now + SPEEDS[self.speed];
            } else {
                self.auto = false;
            }
        }
        if self.ending.is_some_and(|t| now >= t) && self.motion.is_none() {
            self.ending = None;
            self.fell = true;
            if let Some(king) = self.fallen() {
                let (x, y) = self.spot(king);
                let piece = (self.loser().unwrap(), Kind::King);
                self.bits.extend(canvas.smash(theme, piece, (x * n, y * n), [0.0; 2], now));
            }
            self.say(format!("{} {}", self.game.result, self.game.reason).trim());
        }
        let running = self.game.result.is_empty() && !self.game.plies.is_empty();
        if let (Some((time, _)), true) = (&mut self.clock, running) {
            let board = self.game.boards.last().unwrap();
            let us = board.stm;
            time[us.idx()] -= passed;
            if time[us.idx()] <= 0.0 {
                time[us.idx()] = 0.0;
                // A bare king cannot win on time.
                let bare = squares()
                    .filter_map(|sq| board.piece_at(sq))
                    .all(|(c, k)| c == us || k == Kind::King);
                let result = match us {
                    _ if bare => "1/2-1/2",
                    Color::White => "0-1",
                    Color::Black => "1-0",
                };
                self.at = self.game.plies.len();
                self.end(result, "on time", now);
            }
        }
    }

    fn loser(&self) -> Option<Color> {
        match self.game.result.as_str() {
            "1-0" => Some(Color::Black),
            "0-1" => Some(Color::White),
            _ => None,
        }
    }

    /// The square of a king that has fallen.
    fn fallen(&self) -> Option<Square> {
        self.loser().filter(|_| self.fell).map(|c| self.board().king(c))
    }

    /// How long until the next frame is needed.
    fn wait(&self, now: f64) -> f64 {
        let busy = self.motion.is_some() || !self.bits.is_empty() || !self.fresh.is_empty();
        if busy || self.fade.is_some() || now < self.arrived + ARRIVE {
            return 1.0 / 30.0;
        }
        let mut wait: f64 = 0.25;
        if self.auto {
            wait = wait.min(self.next - now);
        }
        if let Some((_, t)) = self.answer {
            wait = wait.min(t - now);
        }
        if let Some(t) = self.ending {
            wait = wait.min(t - now);
        }
        wait.max(0.005)
    }

    // ---- Drawing

    fn scene(&self, n: i32, now: f64) -> Scene {
        let mut s = Scene::default();
        let moving = self.motion.as_ref();
        let (base, left): (&Board, Vec<Square>) = match moving {
            Some(m) => (&self.game.boards[m.base], m.moves.iter().map(|m| m.1).collect()),
            None => (self.board(), Vec::new()),
        };
        // Going back, what had been taken is there again at once; the mover stands at its goal.
        let back = moving.is_some_and(|m| m.base == self.at);
        let gone = moving.filter(|_| back).map(|m| m.moves.iter().map(|m| m.2).collect::<Vec<_>>());
        let held = self.drag.map(|d| d.0);
        for sq in squares() {
            let away = match &gone {
                Some(g) => g.contains(&sq),
                None => left.contains(&sq),
            };
            if away || held == Some(sq) || self.fallen() == Some(sq) {
                continue;
            }
            if let Some(p) = base.piece_at(sq) {
                let (x, y) = self.spot(sq);
                // At the start the pieces come in from their own side, one file after another.
                let late = (now - self.arrived - 0.02 * x as f64) / (ARRIVE - 0.14);
                let far = (1.0 - late.clamp(0.0, 1.0)).powi(2) as f32 * 2.5 * n as f32;
                let from = if y < 4 { -far } else { far }.round() as i32;
                s.pieces.push((p, x * n, y * n + from));
            }
        }
        if let Some(m) = moving {
            let u = ((now - m.start) / m.time).clamp(0.0, 1.0) as f32;
            let u = u * u * (3.0 - 2.0 * u);
            for &(piece, a, z) in &m.moves {
                let ((ax, ay), (zx, zy)) = (self.spot(a), self.spot(z));
                let at = |a: i32, z: i32| a * n + ((z - a) as f32 * n as f32 * u).round() as i32;
                s.pieces.push((piece, at(ax, zx), at(ay, zy)));
            }
        }
        if let Some((sq, x, y)) = self.drag {
            if let Some(piece) = self.board().piece_at(sq) {
                let p = self.place;
                let at = |v: usize, from: usize, size: usize| {
                    let v = (v as f32 + 0.5 - from as f32) / size as f32 - 0.5;
                    (v.clamp(-0.5, 7.5) * n as f32).round() as i32
                };
                s.pieces.push((piece, at(x, p.x, p.w), at(y, p.y, p.h)));
            }
        }
        if let Some(ply) = self.at.checked_sub(1).map(|i| &self.game.plies[i]) {
            s.last = vec![self.shown(ply.mv.from()), self.target(ply.mv)];
        }
        let b = self.board();
        s.check = (b.in_check() && moving.is_none()).then(|| self.shown(b.king(b.stm)));
        s.picked = self.picked.map(|p| self.shown(p));
        if let Some(from) = self.picked {
            let moves = b.legal_moves();
            let ours = moves.iter().filter(|m| m.from() == from);
            s.dots.extend(ours.map(|&m| (self.target(m), m.is_capture())));
        } else if !self.input.is_empty() && Self::commands(&self.input).is_empty() {
            let moves = self.fitting(&self.input);
            s.dots.extend(moves.iter().map(|&m| (self.target(m), m.is_capture())));
        }
        s.marks = self.marks.iter().map(|m| (self.shown(m.0), self.shown(m.1))).collect();
        s.cursor = self.cursor.map(|c| self.shown(c));
        if self.threats && moving.is_none() {
            let mut other = *b;
            other.stm = !other.stm;
            let loose = b.hanging() | other.hanging();
            s.loose = Squares(loose).map(|sq| self.shown(sq)).collect();
        }
        if self.blind {
            s.pieces.clear();
        }
        if matches!(self.task, Some(Task::Find { .. })) {
            s.pieces.clear();
        }
        s
    }

    fn target(&self, m: Move) -> usize {
        let file = if m.to().file() > m.from().file() { 6 } else { 2 };
        self.shown(if m.is_castle() { Square::new(file, m.from().rank()) } else { m.to() })
    }

    /// The moves around the one shown, as many as fit.
    fn moves(&self, room: usize) -> Vec<(String, bool)> {
        let mut words: Vec<(String, bool)> = Vec::new();
        // What comes next stays hidden from somebody who guesses it.
        let guess = matches!(self.task, Some(Task::Guess { .. }));
        let known = if guess { self.at } else { self.game.plies.len() };
        for (i, p) in self.game.plies.iter().take(known).enumerate() {
            let b = &self.game.boards[i];
            let word = match (b.stm, i) {
                (Color::White, _) => format!("{}.{}", b.fullmove, p.san),
                (_, 0) => format!("{}...{}", b.fullmove, p.san),
                _ => p.san.clone(),
            };
            words.push((word, i + 1 == self.at));
        }
        if !self.game.result.is_empty() && !guess {
            words.push((self.game.result.clone(), false));
        }
        let size = |w: &(String, bool)| w.0.chars().count() + 1;
        // Two thirds for what was played, if more follows.
        let now = if self.at == known { words.len() } else { self.at };
        let (mut a, mut z, mut used) = (now, now, 0);
        let before = if now < words.len() { room * 2 / 3 } else { room };
        while a > 0 && used + size(&words[a - 1]) <= before {
            a -= 1;
            used += size(&words[a]);
        }
        while z < words.len() && used + size(&words[z]) <= room {
            used += size(&words[z]);
            z += 1;
        }
        words.drain(a..z).collect()
    }

    /// The edge around the board, which carries its letters.
    fn edge(&self, t: &mut Term, c: Rgb) {
        let p = self.place;
        let (left, right) = (p.x - 2, p.x + 8 * p.w + 2);
        for y in p.y..=p.y + 8 * p.h {
            for x in (left..right).filter(|&x| x < t.cols) {
                if y == p.y + 8 * p.h || x < p.x || x >= p.x + 8 * p.w {
                    t.grid[y * t.cols + x] =
                        Cell { ch: ' ', fg: None, bg: Some(c), style: Style::Plain };
                }
            }
        }
        if p.y > 0 {
            for x in left..right {
                t.put(x, p.y - 1, "▄", Some(c), Style::Plain);
            }
        }
    }

    /// The board as a picture of its own, with an edge around it.
    fn picture(&self, now: f64) -> Vec<u8> {
        const K: usize = 8;
        const EDGE: usize = 6;
        let (mut canvas, theme) = (Canvas::new(16), &THEMES[self.theme]);
        canvas.look = self.look;
        canvas.draw(theme, &self.scene(16, now.max(self.arrived + ARRIVE)), &[], now);
        let size = 128 + 2 * EDGE;
        let dot = |x: usize, y: usize| match (x.checked_sub(EDGE), y.checked_sub(EDGE)) {
            (Some(x), Some(y)) if x < 128 && y < 128 => canvas.px[y * 128 + x],
            _ => theme.frame.unwrap_or(theme.squares[1]),
        };
        let big: Vec<Rgb> =
            (0..size * size * K * K).map(|i| dot(i % (size * K) / K, i / (size * K) / K)).collect();
        png::encode(size * K, size * K, big.chunks(size * K))
    }

    fn draw(&self, t: &mut Term, canvas: &mut Canvas, now: f64) {
        let p = self.place;
        t.wipe();
        if let Some(page) = &self.page {
            t.hide();
            for (i, line) in page.lines.iter().skip(page.top).take(p.line - p.y).enumerate() {
                t.put(1, p.y + i, line, None, Style::Plain);
            }
        } else {
            let theme = &THEMES[self.wears];
            let scene = self.scene(canvas.n as i32, now);
            canvas.look = self.look;
            let old = self.fade.map(|(old, since)| {
                canvas.draw(&THEMES[old], &scene, &self.bits, now);
                (canvas.px.clone(), (now - since) / FADE)
            });
            canvas.draw(theme, &scene, &self.bits, now);
            if let Some((old, done)) = old {
                // The new board sweeps in from the top left corner.
                let wide = 8 * canvas.n;
                let edge = (done * 2.0 * wide as f64) as usize;
                for (i, c) in old.into_iter().enumerate() {
                    if i % wide + i / wide > edge {
                        canvas.px[i] = c;
                    }
                }
            }
            t.board(canvas, p.x, p.y, p.w, p.h);
            if !canvas.drawn(theme) {
                for &((side, kind), x, y) in &scene.pieces {
                    let n = canvas.n as i32;
                    let (x, y) = ((x + n / 2).div_euclid(n), (y + n / 2).div_euclid(n));
                    let (x, y) = (x.clamp(0, 7) as usize, y.clamp(0, 7) as usize);
                    let (full, line) =
                        (["♟", "♞", "♝", "♜", "♛", "♚"], ["♙", "♘", "♗", "♖", "♕", "♔"]);
                    let white = side == Color::White;
                    let (shape, color) = match (x + y) % 2 {
                        _ if !theme.open() => (full, Some(theme.ink(side))),
                        // As in a book on paint, and its negative on the terminal's ground.
                        0 => (if white { line } else { full }, Some([0; 3])),
                        _ => (if white { full } else { line }, None),
                    };
                    let shape = shape[kind as usize];
                    let (x, y) = (p.x + x * p.w + (p.w - 1) / 2, p.y + y * p.h + (p.h - 1) / 2);
                    t.put(x, y, shape, color, Style::Plain);
                }
            }
            if let Some(frame) = theme.frame {
                self.edge(t, frame);
            }
            let ink = theme.frame.map(|f| mix(f, [255; 3], 0.6));
            let style = if ink.is_some() { Style::Plain } else { Style::Dim };
            for i in 0..8 {
                let at = |v: usize| if self.flip { 7 - v } else { v } as u8;
                let file = ((b'a' + at(i)) as char).to_string();
                let rank = ((b'8' - at(i)) as char).to_string();
                if matches!(self.task, Some(Task::Find { .. })) {
                    break;
                }
                t.put(p.x + i * p.w + (p.w - 1) / 2, p.y + 8 * p.h, &file, ink, style);
                t.put(1, p.y + i * p.h + (p.h - 1) / 2, &rank, ink, style);
            }
        }
        // The moves, or what the last command said.
        let mut room = (8 * p.w + 2).max(40).min(t.cols - 2);
        if let Some((time, _)) = self.clock {
            let show = |s: f64| {
                let tenths = (s * 10.0).ceil() as u64;
                match tenths {
                    0..200 => format!("{}.{}", tenths / 10, tenths % 10),
                    _ => format!("{}:{:02}", s.ceil() as u64 / 60, s.ceil() as u64 % 60),
                }
            };
            let texts = time.map(show);
            let wide = texts[0].len() + texts[1].len() + 2;
            room = room.saturating_sub(wide);
            let style = |c: Color| {
                let on = self.game.boards.last().unwrap().stm == c;
                if on && self.game.result.is_empty() {
                    Style::Bold
                } else {
                    Style::Dim
                }
            };
            let x = t.put(1 + room, p.line, &texts[0], None, style(Color::White));
            t.put(x + 2, p.line, &texts[1], None, style(Color::Black));
            room -= 2.min(room);
        }
        if self.note.is_empty() {
            let mut x = 1;
            for (word, this) in self.moves(room) {
                let style = if this { Style::Bold } else { Style::Dim };
                x = t.put(x, p.line, &word, None, style) + 1;
            }
        } else {
            let most = if self.clock.is_some() { room } else { t.cols - 2 };
            let note: String = self.note.chars().take(most).collect();
            t.put(1, p.line, &note, None, Style::Plain);
        }
        let number;
        let prompt = match self.board().stm {
            _ if !self.promote.is_empty() => "promote to q r b n> ",
            _ if self.fell => "over> ",
            _ if self.task.is_some() => {
                number = match self.task.as_ref().unwrap() {
                    Task::Puzzle { number, left } => format!("puzzle {number}, mate in {left}> "),
                    Task::Guess { side: Color::White, .. } => "white played> ".into(),
                    Task::Guess { .. } => "black played> ".into(),
                    Task::Find { want, until, .. } => {
                        format!("{want}? {:.0} s> ", (until - now).max(0.0).ceil())
                    }
                };
                &number
            }
            Color::White => "white> ",
            Color::Black => "black> ",
        };
        let x = t.put(1, p.line + 1, prompt, None, Style::Plain);
        // A long line shows its end.
        let count = self.input.chars().count();
        let room = t.cols.saturating_sub(x + 1);
        let tail: String = self.input.chars().skip(count.saturating_sub(room)).collect();
        let x = t.put(x, p.line + 1, &tail, None, Style::Plain);
        t.cursor = (x.min(t.cols - 1), p.line + 1);
        if self.promote.is_empty() {
            t.put(x, p.line + 1, &self.hint(), None, Style::Dim);
        }
    }
}

pub fn run(look: &str, chosen: &str, file: &str, fen: &str) -> Result<(), String> {
    let pictures = match look {
        "" => None,
        "blocks" => Some(Pictures::None),
        "iterm" => Some(Pictures::Iterm),
        "kitty" => Some(Pictures::Kitty),
        _ => return Err("--look is blocks, iterm or kitty".into()),
    };
    let names = THEMES.map(|t| t.name);
    let theme = match names.iter().position(|n| *n == chosen) {
        None if !chosen.is_empty() => {
            return Err(format!("--theme is one of {}", names.join(", ")))
        }
        found => found.unwrap_or(0),
    };
    let mut app = App::new(theme);
    app.remember();
    if let Some(i) = names.iter().position(|n| *n == chosen) {
        app.theme = i;
    }
    app.wears = app.theme;
    if !file.is_empty() {
        let bytes = std::fs::read(file).map_err(|e| format!("{file}: {e}"))?;
        app.start(Record::from_pgn(&String::from_utf8_lossy(&bytes))?, true, 0.0);
    } else if !fen.is_empty() {
        app.start(Record::new(Board::from_fen(fen)?), false, 0.0);
    }
    let mut t = Term::open(pictures)?;
    let clock = Instant::now();
    let mut canvas = Canvas::new(16);
    let mut before = 0.0;
    let mut first = true;
    while !app.quit {
        let now = clock.elapsed().as_secs_f64();
        if t.measure() || first {
            first = false;
            t.clear();
            let pictures = t.pictures != Pictures::None;
            app.place = layout(t.cols, t.rows, t.cell, pictures).unwrap_or_default();
            let n = if pictures { 16 } else { 2 * app.place.h };
            if n != canvas.n && n > 0 {
                canvas = Canvas::new(n);
                app.bits.clear();
            }
        }
        if app.place.w == 0 {
            t.wipe();
            t.put(0, 0, "window too small", None, Style::Plain);
            t.flush();
            app.quit = t.read(Duration::from_millis(250)).contains(&Key::Quit);
            continue;
        }
        app.tick(now, now - before, &canvas);
        before = now;
        app.draw(&mut t, &mut canvas, now);
        if let Some(text) = app.copied.take() {
            t.copy(&text);
        }
        t.flush();
        let spent = clock.elapsed().as_secs_f64() - now;
        let wait = (app.wait(now) - spent).max(0.001);
        for key in t.read(Duration::from_secs_f64(wait)) {
            app.key(key, clock.elapsed().as_secs_f64());
        }
    }
    drop(t);
    app.keep().map_err(|e| format!("could not keep the settings: {e}"))
}
