//! The board, a line with the moves, and a prompt.
use super::brain::{chance, score_text, Brain, Job, View, Word};
use super::canvas::{small, Bit, Canvas, Look, Piece, Scene, FINE};
use super::png;
use super::record::{find, Record, LIBRARY};
use super::sound::Sound;
use super::term::{Cell, Key, Pictures, Style, Term};
use super::theme::{mix, Rgb, CLEAR, THEMES};
use super::train::{self, Task};
use crate::board::Board;
use crate::eval::Evaluator;
use crate::types::*;
use std::collections::HashMap;
use std::time::{Duration, Instant};

/// Seconds between moves when a game plays itself.
const SPEEDS: [f64; 8] = [2.5, 1.6, 1.0, 0.65, 0.4, 0.25, 0.15, 0.09];

/// Each command, what it takes, and what it does, under the headings of the help page.
type Command = (&'static str, &'static str, &'static str);
const COMMANDS: [(&str, &[Command]); 5] = [
    (
        "play",
        &[
            ("new", "[5+3]", "new game, with clocks if given"),
            ("side", "<white|both>", "yours; both: two people"),
            ("960", "[0-959]", "new game, shuffled pieces"),
            ("continue", "", "the game you left last time"),
            ("undo", "", "take a move back"),
            ("resign", "", "give up"),
            ("draw", "", "call it even"),
            ("hint", "", "show a good move"),
            ("info", "", "players, opening, material"),
        ],
    ),
    (
        "train",
        &[
            ("practice", "", "choose what to practise"),
            ("puzzle", "[n]", "mate in two"),
            ("daily", "", "today's puzzle"),
            ("guess", "<n>", "find the winner's moves"),
            ("find", "", "click the named squares, 30 s"),
            ("endgame", "[1-8]", "win it against Stardust"),
            ("opening", "[name]", "play on from an opening"),
            ("stats", "", "your results so far"),
            ("stop", "", "leave a puzzle or guess"),
            ("blind", "", "hide the pieces"),
            ("threats", "", "show pieces that can be won"),
        ],
    ),
    (
        "engine",
        &[
            ("analyze", "", "let it think on, with lines"),
            ("bar", "", "who is winning: show or hide"),
            ("review", "", "find the mistakes in a game"),
            ("share", "", "copy your result, to post"),
            ("demo", "", "watch it play itself"),
            ("talk", "", "its remarks: on or off"),
        ],
    ),
    (
        "games",
        &[
            ("games", "", "famous ones, to watch"),
            ("watch", "<n>", "play one of them"),
            ("speed", "<1-8>", "how fast it plays"),
            ("moves", "", "the whole game"),
            ("open", "<file>", "read a pgn"),
            ("save", "<file>", "write a pgn"),
            ("pgn", "", "copy the game"),
            ("fen", "[fen]", "copy or set the position"),
        ],
    ),
    (
        "board",
        &[
            ("theme", "[name]", "choose the board"),
            ("pieces", "", "shaded or flat"),
            ("flip", "[auto]", "turn it; auto: each move"),
            ("mark", "<e4|e2e4>", "a square or an arrow"),
            ("picture", "[file]", "write it as a png"),
            ("sound", "", "on or off"),
            ("help", "[all]", "the main things, or all"),
            ("quit", "", "or ctrl-c"),
        ],
    ),
];

/// The keys, for the help page.
const KEYS: [(&str, &str); 7] = [
    ("e4 Nf3 O-O g1f3", "a move, or use the mouse"),
    ("← →", "step through the game"),
    ("space", "play it, or stop"),
    ("↑ ↓", "what you typed before"),
    ("tab", "complete, or move by arrow keys"),
    ("ctrl-t", "next theme"),
    ("right drag", "draw an arrow"),
];

/// What most people need.
const SHORT: [(&str, &[(&str, &str)]); 4] = [
    (
        "play",
        &[
            ("e4", "make a move, or click the pieces"),
            ("new", "start again; new 5+3 adds clocks"),
            ("side black", "play the other side; both: two people"),
            ("undo", "take your move back"),
            ("hint", "show a good move"),
        ],
    ),
    (
        "look",
        &[
            ("← →", "step through the game"),
            ("analyze", "see what the engine thinks"),
            ("review", "find the mistakes after a game"),
        ],
    ),
    ("learn", &[("practice", "puzzles, endgames, openings"), ("games", "watch famous games")]),
    (
        "board",
        &[
            ("theme", "change the colours"),
            ("flip", "turn the board"),
            ("quit", "leave; continue brings the game back"),
        ],
    ),
];

/// The openings worth starting from: their names and moves.
fn openings() -> impl Iterator<Item = (&'static str, &'static str)> {
    let all = include_str!("openings.txt").lines().filter_map(|l| l.split_once(": "));
    all.filter(|o| o.1.split(' ').count() > 2)
}

fn short_help() -> Vec<Line> {
    let mut lines: Vec<Line> = Vec::new();
    for (title, rows) in SHORT {
        for (i, &(name, about)) in rows.iter().enumerate() {
            let title = if i == 0 { title } else { "" };
            lines.push(vec![
                (0, title.into(), Style::Dim),
                (8, name.into(), Style::Bold),
                (21, about.into(), Style::Plain),
            ]);
        }
        lines.push(Vec::new());
    }
    lines.push(vec![
        (8, "help all".into(), Style::Bold),
        (21, "every command".into(), Style::Plain),
    ]);
    lines
}

fn every_command() -> impl Iterator<Item = &'static Command> {
    COMMANDS.iter().flat_map(|group| group.1)
}

/// What can be clicked under the prompt.
const MENU: [&str; 7] = ["new", "theme", "hint", "undo", "analyze", "practice", "help"];

/// Won endgames to practise, for the side to move.
const ENDGAMES: [(&str, &str); 8] = [
    ("two rooks", "4k3/8/8/8/8/8/8/R3K2R w - - 0 1"),
    ("queen", "4k3/8/8/8/8/8/8/3QK3 w - - 0 1"),
    ("rook", "4k3/8/8/8/8/8/8/R3K3 w - - 0 1"),
    ("king and pawn", "4k3/8/4K3/4P3/8/8/8/8 w - - 0 1"),
    ("rook and pawn", "1K1k4/1P6/8/8/8/8/r7/2R5 w - - 0 1"),
    ("queen against rook", "8/8/8/3k4/3r4/8/8/3QK3 w - - 0 1"),
    ("two bishops", "4k3/8/8/8/8/8/8/2B1KB2 w - - 0 1"),
    ("bishop and knight", "4k3/8/8/8/8/8/8/2B1K1N1 w - - 0 1"),
];

/// How high the chart of the game is, in lines.
const CHART: usize = 3;

/// The engine's name here.
const ENGINE: &str = env!("ENGINE_NAME");

/// What Stardust says: when it takes a queen, sees a blunder, is mated, and wins.
const REMARKS: [[&str; 4]; 4] = [
    ["thanks for the queen", "i'll look after her", "was that on purpose?", "yoink"],
    ["hm. are you sure?", "interesting. bold, even", "i saw that", "undo is free, you know"],
    [
        "ok. well played",
        "i blame my training data",
        "again. now.",
        "my evaluation was fine until it wasn't",
    ],
    ["good game", "same time tomorrow?", "type review, it helps", "the knights send their regards"],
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
    /// Where the column beside the board starts, if there is room for one.
    side: Option<usize>,
    /// Whether there is room for the bar that shows who is winning, and for the menu.
    bar: bool,
    menu: bool,
}

/// How wide the column beside the board is, and the gap before it.
const SIDE: usize = 26;
const GAP: usize = 4;

/// Words on a line, each from its own column.
type Line = Vec<(usize, String, Style)>;

/// Lines shown in place of the board.
struct Page {
    lines: Vec<Line>,
    /// The chosen line, on a page to choose from.
    chosen: Option<usize>,
    /// The command each of its lines runs; a title has none.
    picks: Vec<String>,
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
    /// While a theme is being chosen: what it was before.
    choosing: Option<usize>,
    brain: Option<Brain>,
    /// What it is thinking about: a move or not, and the position.
    busy: Option<(bool, u64)>,
    /// What it thinks of each position, and which ones it is done with.
    views: HashMap<u64, View>,
    judged: std::collections::HashSet<u64>,
    /// The side Stardust plays in this game, and the one you chose for new games.
    rival: Option<Color>,
    you: Option<Color>,
    /// Stardust plays both sides.
    demo: bool,
    /// Its move, and when it is played.
    reply: Option<(u64, Move, f64)>,
    asked: f64,
    analyzing: bool,
    reviewing: bool,
    reviewed: bool,
    bar: bool,
    talk: bool,
    /// How high the bar stands, from 0 for Black to 1 for White.
    tilt: f32,
    sound: Sound,
    place: Layout,
    /// Columns of the window.
    wide: usize,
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
    /// Games against Stardust won, drawn and lost, and puzzles solved.
    tallies: [usize; 4],
    counted: bool,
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
    (1..=9).rev().find_map(|h| {
        let tall = cell.filter(|_| pictures).map_or(2.0, |(x, y)| y / x);
        let w = (h as f32 * tall).round() as usize;
        // The board, its letters, the moves and the prompt.
        let need = 8 * h + 3;
        (8 * w + 4 <= cols && need <= rows).then(|| {
            let spare = rows - need;
            let (menu, y, gap) = (spare >= 1, (spare >= 2) as usize, (spare >= 3) as usize);
            let bar = 8 * w + 7 <= cols;
            let x = if bar { 6 } else { 3 };
            let side = x + 8 * w + GAP;
            let side = (h > 1 && side + SIDE <= cols).then_some(side);
            Layout { x, y, w, h, line: y + 8 * h + 1 + gap, side, bar, menu }
        })
    })
}

fn clock_text(s: f64) -> String {
    let tenths = (s * 10.0).ceil() as u64;
    match tenths {
        0..200 => format!("{}.{}", tenths / 10, tenths % 10),
        _ => format!("{}:{:02}", s.ceil() as u64 / 60, s.ceil() as u64 % 60),
    }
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
            choosing: None,
            brain: None,
            busy: None,
            views: HashMap::new(),
            judged: Default::default(),
            rival: Some(Color::Black),
            you: Some(Color::White),
            demo: false,
            reply: None,
            asked: 0.0,
            analyzing: false,
            reviewing: false,
            reviewed: false,
            bar: true,
            talk: true,
            tilt: 0.5,
            sound: Sound::new(),
            place: Layout::default(),
            wide: 0,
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
            tallies: [0; 4],
            counted: false,
            own: true,
        }
    }

    // ---- What stays for the next time

    fn remember(&mut self) {
        let text = folder().and_then(|d| std::fs::read_to_string(d.join("settings")).ok());
        for line in text.iter().flat_map(|t| t.lines()) {
            match line.split_once(' ') {
                Some(("board", name)) => {
                    self.theme = THEMES.iter().position(|t| t.name == name).unwrap_or(self.theme)
                }
                Some(("pieces", "flat")) => self.look = Look::Flat,
                Some(("puzzle", n)) => self.puzzle = n.parse().unwrap_or(0),
                Some(("tallies", all)) => {
                    let mut all = all.split(' ').map(|v| v.parse().unwrap_or(0));
                    self.tallies = std::array::from_fn(|_| all.next().unwrap_or(0));
                }
                Some(("bar", on)) => self.bar = on == "on",
                Some(("talk", on)) => self.talk = on == "on",
                _ => {}
            }
        }
    }

    fn keep(&self) -> std::io::Result<()> {
        let Some(dir) = folder() else { return Ok(()) };
        std::fs::create_dir_all(&dir)?;
        let look = if self.look == Look::Flat { "flat" } else { "shaded" };
        let theme = THEMES[self.theme].name;
        let on = |b: bool| if b { "on" } else { "off" };
        let [won, drawn, lost, solved] = self.tallies;
        let text = format!(
            "board {theme}\npieces {look}\npuzzle {}\ntallies {won} {drawn} {lost} {solved}\nbar {}\ntalk {}\n",
            self.puzzle,
            on(self.bar),
            on(self.talk)
        );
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
        if self.rival == Some(self.board().stm) || self.demo {
            return self.say("that is Stardust's move");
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
                    self.tallies[3] += 1;
                    self.say(format!("solved. {} so far", self.tallies[3]));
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
        (self.reviewed, self.reviewing) = (false, false);
        self.game.play(mv, None);
        self.game.judge();
        self.glide(self.at, mv, false, if glide { 0.14 } else { 0.0 }, now);
        self.at += 1;
        self.picked = None;
        self.ending = (!self.game.result.is_empty()).then_some(now + 0.45);
        self.tally();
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
        (self.fell, self.counted) = (false, false);
        self.flip = false;
        (self.task, self.answer, self.own) = (None, None, !auto);
        (self.rival, self.demo, self.reply) = (None, false, None);
        (self.analyzing, self.reviewing, self.reviewed) = (false, false, false);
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
        self.tally();
    }

    fn undo(&mut self, now: f64) {
        if self.at == 0 {
            return;
        }
        // Against Stardust, back to your own move.
        let yours = |at: usize| self.rival.is_none_or(|r| self.game.boards[at].stm != r);
        let at = (0..self.at).rev().find(|&at| yours(at));
        let Some(at) = at else { return };
        self.auto = false;
        self.demo = false;
        self.reply = None;
        self.go(at, now);
        self.game.cut(at);
        self.ending = None;
        (self.reviewed, self.reviewing) = (false, false);
    }

    // ---- The engine

    /// Seats the players of a new game: you on the side you chose, Stardust on the other.
    fn seat(&mut self) {
        self.rival = self.you.map(|c| !c);
        self.name_players();
        self.flip = self.rival == Some(Color::White);
    }

    fn name_players(&mut self) {
        let Some(rival) = self.rival else { return };
        let engine = ENGINE.to_string();
        let (white, black) =
            if rival == Color::White { (engine, "You".into()) } else { ("You".into(), engine) };
        (self.game.white, self.game.black) = (white, black);
    }

    /// Whether Stardust has to move in the position shown.
    fn to_reply(&self) -> bool {
        let last = self.at == self.game.plies.len() && self.game.result.is_empty();
        last && self.task.is_none() && (self.demo || self.rival == Some(self.board().stm))
    }

    /// Hears what the engine has found, and gives it what comes next.
    fn think(&mut self, now: f64) {
        let Some(brain) = self.brain.take() else { return };
        while let Ok(word) = brain.words.try_recv() {
            match word {
                Word::View(hash, view) => drop(self.views.insert(hash, view)),
                Word::Played(hash, m) => {
                    let after = if self.demo { 0.9 } else { 0.5 };
                    self.reply = Some((hash, m, now.max(self.asked + after)));
                }
                Word::Done(hash) => {
                    self.judged.insert(hash);
                    self.busy = self.busy.filter(|b| b.1 != hash);
                }
            }
        }
        let here = self.board().hash;
        if let Some((hash, m, at)) = self.reply {
            if hash != here || !self.to_reply() {
                self.reply = None;
            } else if now >= at && self.motion.is_none() && self.drag.is_none() {
                self.reply = None;
                self.remark(m);
                self.make(m, true, now);
            }
        }
        // What to think about now: the position, and whether to move in it.
        let keys = |at: usize| self.game.boards[..at].iter().map(|b| b.hash).collect();
        let over = |at: usize| self.game.boards[at].legal_moves().is_empty();
        let unseen = |at: &usize| !self.judged.contains(&self.game.boards[*at].hash) && !over(*at);
        let hidden = self.task.is_some();
        let (at, job) = if self.reply.is_some() || (hidden && !self.reviewing) {
            (self.at, None)
        } else if self.to_reply() {
            let us = self.board().stm.idx();
            let ms = |s: f64| (s * 1000.0) as u64;
            let clock = self.clock.map(|(time, step)| (ms(time[us]), ms(step)));
            (self.at, Some(Job::Move(clock)))
        } else if self.reviewing {
            let next = (0..self.game.boards.len()).find(unseen);
            (next.unwrap_or(0), next.map(|_| Job::Judge(200)))
        } else if self.analyzing && !over(self.at) {
            (self.at, Some(Job::Analyze))
        } else if self.bar && unseen(&self.at) {
            (self.at, Some(Job::Judge(500)))
        } else {
            (self.at, None)
        };
        let want = job.as_ref().map(|j| (matches!(j, Job::Move(_)), self.game.boards[at].hash));
        if let (Some(job), true) = (job, want != self.busy) {
            brain.ask(&self.game.boards[at], keys(at), job);
            self.asked = now;
        } else if want.is_none() && self.busy.is_some() {
            brain.rest();
        }
        self.busy = want;
        self.brain = Some(brain);
        if self.reviewing {
            let all = self.game.boards.len();
            let left = (0..all)
                .filter(|at| want.is_some() && !self.judged.contains(&self.game.boards[*at].hash))
                .count();
            if want.is_none() {
                (self.reviewing, self.reviewed) = (false, true);
                self.say(self.verdict());
            } else {
                self.say(format!("reviewing {}/{all}", all - left));
            }
        }
        let goal = self.chance_at(self.at).unwrap_or(self.tilt);
        let way = goal - self.tilt;
        self.tilt = if way.abs() < 0.004 { goal } else { self.tilt + way * 0.2 };
    }

    /// White's chance at a place in the game, where it is known.
    fn chance_at(&self, at: usize) -> Option<f32> {
        let board = &self.game.boards[at];
        if board.legal_moves().is_empty() {
            let lost = if board.stm == Color::White { 0.0 } else { 1.0 };
            return Some(if board.in_check() { lost } else { 0.5 });
        }
        self.views.get(&board.hash).map(|v| chance(v.score))
    }

    /// How much of its chances a move gave away: 0 fine, 1 careless, 2 a mistake, 3 a blunder.
    fn grade(&self, ply: usize) -> usize {
        let (Some(a), Some(z)) = (self.chance_at(ply), self.chance_at(ply + 1)) else { return 0 };
        let white = self.game.boards[ply].stm == Color::White;
        let lost = if white { a - z } else { z - a };
        [0.08, 0.15, 0.25].iter().filter(|&&much| lost >= much).count()
    }

    fn verdict(&self) -> String {
        let count = |side: Color, grade: usize| {
            let plies = 0..self.game.plies.len();
            plies.filter(|&i| self.game.boards[i].stm == side && self.grade(i) == grade).count()
        };
        let text = |side: Color, name: &str| {
            format!("{name} {} mistakes, {} blunders", count(side, 2), count(side, 3))
        };
        format!("{}; {}", text(Color::White, "white"), text(Color::Black, "black"))
    }

    /// The result in a few lines to post, a square for each of your moves.
    fn result_to_share(&self) -> String {
        let you = self.rival.map_or(Color::White, |r| !r);
        let mine: Vec<usize> =
            (0..self.game.plies.len()).filter(|&i| self.game.boards[i].stm == you).collect();
        let squares: Vec<&str> =
            mine.iter().map(|&i| ["🟩", "🟨", "🟧", "🟥"][self.grade(i)]).collect();
        let rows: Vec<String> = squares.chunks(10).map(|row| row.concat()).collect();
        let how = match (self.game.result.as_str(), you) {
            ("1-0", Color::White) | ("0-1", Color::Black) => "beat",
            ("1/2-1/2", _) => "drew with",
            ("", _) => "am playing",
            _ => "lost to",
        };
        let moves = mine.len();
        format!(
            "i {how} stardust in {moves} moves, in my terminal\n{}\nstardustchess.online",
            rows.join("\n")
        )
    }

    /// Now and then, Stardust has something to say about its move `m`.
    fn remark(&mut self, m: Move) {
        if !self.talk || self.demo {
            return;
        }
        let queen = self.board().piece_at(m.to()).is_some_and(|p| p.1 == Kind::Queen);
        let blunder = self.at > 0 && self.grade(self.at - 1) == 3;
        let kind = match () {
            _ if queen && m.is_capture() => 0,
            _ if blunder => 1,
            _ => return,
        };
        self.say(REMARKS[kind][train::chance(4)]);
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
        let fits = every_command().filter(|c| word.len() > 1 && c.0.starts_with(word));
        fits.map(|c| (c.0, c.1)).collect()
    }

    /// What would complete the line, shown faintly after it.
    fn hint(&self) -> String {
        if self.input.is_empty() {
            let new = self.game.plies.is_empty() && self.past.is_empty() && self.page.is_none();
            return if new { "type a move like e4, or click".into() } else { String::new() };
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
        let known = every_command().find(|c| c.0 == word).map(|c| c.0);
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
            _ if could.len() == 4
                && could.iter().all(|m| {
                    m.promotion().is_some()
                        && (m.from(), m.to()) == (could[0].from(), could[0].to())
                }) =>
            {
                self.promote = could;
            }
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
                self.seat();
                self.clock = clock;
            }
            "960" => {
                let number = rest.parse().ok().filter(|n| *n < 960);
                if number.is_none() && !rest.is_empty() {
                    return self.say("960 takes a number from 0 to 959");
                }
                let number = number.unwrap_or_else(|| train::chance(960));
                self.start(Record::new(train::start_position(number)), false, now);
                self.seat();
                self.say(format!("position {number}"));
            }
            "continue" => {
                let text = folder().map(|d| std::fs::read_to_string(d.join("last.pgn")));
                match text.and_then(|t| Record::from_pgn(&t.ok()?).ok()) {
                    Some(g) => {
                        self.start(g, false, now);
                        self.at = self.game.plies.len();
                        // Against Stardust it goes on against Stardust.
                        for (name, side) in [(0, Color::White), (1, Color::Black)] {
                            let name = [&self.game.white, &self.game.black][name];
                            if name.starts_with("Stardust") {
                                self.rival = Some(side);
                                self.flip = side == Color::White;
                            }
                        }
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
            "practice" => self.page = Some(self.practice()),
            "endgame" => match rest.parse::<usize>() {
                Ok(n) if (1..=ENDGAMES.len()).contains(&n) => {
                    let (what, fen) = ENDGAMES[n - 1];
                    self.start(Record::new(Board::from_fen(fen).unwrap()), false, now);
                    (self.rival, self.own) = (Some(Color::Black), false);
                    self.name_players();
                    self.say(format!("{what}: white wins. show it"));
                }
                _ => self.say(format!("endgame 1 to {}, see practice", ENDGAMES.len())),
            },
            "opening" => {
                let want = rest.to_lowercase();
                let all = include_str!("openings.txt").lines().filter_map(|l| l.split_once(": "));
                let found = all.filter(|o| o.0.to_lowercase().contains(&want));
                // The plainest of those that fit: the one with the fewest moves.
                let best = found.min_by_key(|o| (o.0.to_lowercase() != want, o.1.len()));
                let Some((_, moves)) = best.filter(|_| !want.is_empty()) else {
                    return self.say("opening sicilian, and so on; see practice");
                };
                self.start(Record::from_pgn(moves).unwrap(), false, now);
                self.at = self.game.plies.len();
                self.seat();
            }
            "stats" => {
                let [won, drawn, lost, solved] = self.tallies;
                self.say(format!(
                    "against stardust {won} won, {drawn} drawn, {lost} lost; {solved} puzzles solved"
                ));
            }
            "side" => {
                self.you = match rest {
                    "white" | "w" => Some(Color::White),
                    "black" | "b" => Some(Color::Black),
                    "both" => None,
                    _ => return self.say("side white, side black, or side both for two people"),
                };
                if self.game.plies.is_empty() {
                    (self.game.white, self.game.black) = ("White".into(), "Black".into());
                    self.seat();
                } else {
                    self.say("from the next game on: type new");
                }
            }
            "daily" => {
                let now_ = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH);
                let day = now_.map_or(0, |d| d.as_secs() / 86_400) as usize;
                let (mine, number) = (self.puzzle, day % train::puzzles().len() + 1);
                self.run("puzzle", &number.to_string(), now);
                self.puzzle = mine;
                self.say("today's puzzle: mate in two");
            }
            "analyze" => {
                self.analyzing = !self.analyzing;
                // Having thought about a position for a moment is not enough then.
                self.judged.clear();
            }
            "bar" => self.bar = !self.bar,
            "talk" => {
                self.talk = !self.talk;
                self.say(if self.talk { "ok, i'll talk" } else { "..." });
            }
            "review" if self.game.plies.is_empty() => self.say("play a game first, or watch one"),
            "review" if self.task.is_some() => self.say("stop first"),
            "review" => (self.reviewing, self.demo, self.auto) = (true, false, false),
            "share" if !self.reviewed => self.say("review first, then share"),
            "share" => {
                self.copied = Some(self.result_to_share());
                self.say("copied: paste it anywhere");
            }
            "demo" => {
                self.start(Record::new(Board::startpos()), false, now);
                (self.demo, self.own) = (true, false);
                let name = ENGINE.to_string();
                (self.game.white, self.game.black) = (name.clone(), name);
            }
            "hint" if self.task.is_none() => match self.views.get(&self.board().hash) {
                _ if self.to_reply() => self.say("it is not your move"),
                Some(v) if !v.best.is_none() => {
                    let m = v.best;
                    self.marks = vec![(m.from(), m.to())];
                }
                _ => self.say("thinking, ask again in a moment"),
            },
            "hint" => {
                let board = self.board();
                let right = match &self.task {
                    _ if self.answer.is_some() => None,
                    Some(Task::Puzzle { left, .. }) => {
                        let moves = board.legal_moves();
                        moves.iter().copied().find(|&m| train::solves(board, m, *left))
                    }
                    Some(Task::Guess { .. }) => Some(self.game.plies[self.at].mv),
                    _ => return,
                };
                self.marks.extend(right.map(|m| (m.from(), m.from())));
            }
            "stop" => {
                (self.task, self.answer) = (None, None);
                (self.auto, self.demo, self.reviewing) = (false, false, false);
                self.analyzing = false;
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
                let mut lines: Vec<String> = Vec::new();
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
                let lines = lines.into_iter().map(|l| vec![(0, l, Style::Plain)]).collect();
                self.page = Some(Page { lines, chosen: None, picks: Vec::new(), top: 0 });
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
                    vec![
                        (2, (i + 1).to_string(), Style::Dim),
                        (5, last(&g.white), Style::Plain),
                        (22, last(&g.black), Style::Plain),
                        (42, g.result.clone(), Style::Dim),
                        (51, g.date[..4].to_string(), Style::Dim),
                    ]
                });
                let lines: Vec<Line> = lines.collect();
                let picks = (1..=lines.len()).map(|n| format!("watch {n}")).collect();
                self.page = Some(Page { lines, chosen: Some(0), picks, top: 0 });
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
                Ok(b) => {
                    self.start(Record::new(b), false, now);
                    self.seat();
                }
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
            "theme" => match THEMES.iter().position(|t| t.name == rest) {
                Some(i) => {
                    self.theme = i;
                    self.say(format!("theme {rest}"));
                }
                None => {
                    self.choosing = Some(self.theme);
                    if !rest.is_empty() {
                        self.say(format!("no theme {rest}, but these"));
                    }
                }
            },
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
                let lines = if rest == "all" { self.help() } else { short_help() };
                self.page = Some(Page { lines, chosen: None, picks: Vec::new(), top: 0 });
            }
            _ => self.quit = true,
        }
    }

    /// The help page: one column, or two where they fit.
    fn help(&self) -> Vec<Line> {
        const WIDE: usize = 52;
        let part = |title: &str, rows: Vec<(String, &str)>| -> Vec<Line> {
            let mut lines = vec![vec![(0, title.to_string(), Style::Bold)]];
            let row = |(a, b): (String, &str)| {
                vec![(0, a, Style::Plain), (18, b.to_string(), Style::Dim)]
            };
            lines.extend(rows.into_iter().map(row));
            lines.push(Vec::new());
            lines
        };
        let keys = part("keys", KEYS.iter().map(|k| (k.0.to_string(), k.1)).collect());
        let [play, train, engine, games, board] = COMMANDS.map(|(title, list)| {
            part(title, list.iter().map(|c| (format!("{} {}", c.0, c.1), c.2)).collect())
        });
        let (left, right) = ([keys, play, train].concat(), [engine, games, board].concat());
        if self.wide < 2 * WIDE {
            return [left, right].concat();
        }
        let mut lines = left;
        for (line, more) in lines.iter_mut().zip(right) {
            line.extend(more.into_iter().map(|(x, text, style)| (x + WIDE, text, style)));
        }
        lines
    }

    /// Where the lines of the page start, and how many are seen at once.
    fn page_place(&self, page: &Page) -> (usize, usize) {
        let ends = page.lines.iter().flatten().map(|w| w.0 + w.1.chars().count());
        let free = self.wide.saturating_sub(ends.max().unwrap_or(0));
        // Above the prompt, or further left when that leaves too little room.
        (self.place.x.min(free).max(1), self.place.line - self.place.y - 1)
    }

    /// Runs the chosen line of a page.
    fn take(&mut self, page: Page, i: usize, now: f64) {
        let (name, rest) = page.picks[i].split_once(' ').unwrap_or((&page.picks[i], ""));
        self.run(name, rest, now);
    }

    /// What there is to practise.
    fn practice(&self) -> Page {
        let all = train::puzzles().len();
        let title = |text: &str| (vec![(0, text.to_string(), Style::Dim)], String::new());
        let line = |text: &str, pick: String| (vec![(2, text.to_string(), Style::Plain)], pick);
        let puzzle = format!("mate in two, puzzle {} of {all}", self.puzzle % all + 1);
        let mut rows = vec![
            title("puzzles"),
            line(&puzzle, "puzzle".into()),
            line("today's puzzle", "daily".into()),
            line("find the squares, 30 seconds", "find".into()),
            title(""),
            title("endgames to win against Stardust"),
        ];
        for (i, (name, _)) in ENDGAMES.iter().enumerate() {
            rows.push(line(name, format!("endgame {}", i + 1)));
        }
        rows.extend([title(""), title("openings to play on from")]);
        for name in openings().map(|o| o.0) {
            rows.push(line(name, format!("opening {name}")));
        }
        let (lines, picks) = rows.into_iter().unzip();
        Page { lines, chosen: Some(1), picks, top: 0 }
    }

    /// Counts the result of a whole game against Stardust, once.
    fn tally(&mut self) {
        let Some(rival) = self.rival.filter(|_| !self.counted) else { return };
        if self.game.boards[0].occ().count_ones() < 32 {
            return;
        }
        let place = match (self.game.result.as_str(), rival) {
            ("1-0", Color::Black) | ("0-1", Color::White) => 0,
            ("1/2-1/2", _) => 1,
            ("1-0" | "0-1", _) => 2,
            _ => return,
        };
        self.tallies[place] += 1;
        self.counted = true;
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
                Key::Press(x, y) => {
                    let hit = self.under(x, y).map(|sq| self.shown(sq));
                    match self.offers().iter().find(|o| Some(o.0) == hit) {
                        Some(offer) => offer.1,
                        None => return self.promote.clear(),
                    }
                }
                Key::Esc | Key::Back => return self.promote.clear(),
                _ => return,
            };
            let moves = std::mem::take(&mut self.promote);
            if let Some(m) = moves.iter().find(|m| m.promotion() == Some(kind)) {
                self.play(*m, true, now);
            }
            return;
        }
        let empty = self.input.is_empty();
        if let Some(old) = self.choosing {
            let (now_at, count) = (self.theme, THEMES.len());
            let to = match key {
                Key::Up | Key::Left | Key::Wheel(-1) => now_at.max(1) - 1,
                Key::Down | Key::Right | Key::Wheel(_) => (now_at + 1).min(count - 1),
                Key::Home => 0,
                Key::End => count - 1,
                Key::Press(x, y) if self.choice_at(x, y).is_some() => self.choice_at(x, y).unwrap(),
                Key::Esc => old,
                _ => now_at,
            };
            self.theme = to;
            match key {
                Key::Enter | Key::Esc | Key::Char(' ') => self.choosing = None,
                Key::Press(x, y) if self.choice_at(x, y).is_none() => self.choosing = None,
                // Somebody who types goes on with what is shown.
                Key::Char(_) | Key::Tab | Key::Theme => {
                    self.choosing = None;
                    self.key(key, now);
                }
                _ => {}
            }
            return;
        }
        if let Some(mut page) = self.page.take() {
            let most = page.lines.len().saturating_sub(self.page_place(&page).1);
            let step: i32 = match key {
                Key::Up | Key::Wheel(-1) => -1,
                Key::Down | Key::Wheel(_) => 1,
                _ => 0,
            };
            if let Some(i) = page.chosen {
                let line = |i: &i32| page.picks.get(*i as usize).is_some_and(|p| !p.is_empty());
                let next = (1..4).map(|k| i as i32 + k * step).find(line);
                let i = next.map_or(i, |i| i as usize);
                page.chosen = Some(i);
                // The chosen line, and a title above it, stay in sight.
                let room = self.page_place(&page).1.max(1);
                page.top = page.top.clamp((i + 1).saturating_sub(room), i.saturating_sub(1));
                if key == Key::Enter && empty {
                    return self.take(page, i, now);
                }
            } else {
                page.top = (page.top as i32 + step).clamp(0, most as i32) as usize;
            }
            self.page = Some(page);
            if step != 0 {
                return;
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
            Key::Theme => {
                self.theme = (self.theme + 1) % THEMES.len();
                self.say(format!("theme {}", THEMES[self.theme].name));
            }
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
                let page = self.page.take().unwrap();
                let row = y.checked_sub(self.place.y).map(|row| row + page.top);
                let pick = |i: &usize| page.picks.get(*i).is_some_and(|p| !p.is_empty());
                if let Some(i) = row.filter(pick) {
                    self.take(page, i, now);
                }
            }
            Key::Press(x, y) if self.menu_at(x, y).is_some() => {
                self.input.clear();
                self.run(self.menu_at(x, y).unwrap(), "", now);
            }
            Key::Press(x, y) if self.page.is_none() && self.chart_at(x, y).is_some() => {
                self.auto = false;
                self.go(self.chart_at(x, y).unwrap(), now);
            }
            Key::Press(x, y) if self.task.is_none() && self.ply_at(x, y).is_some() => {
                self.auto = false;
                self.go(self.ply_at(x, y).unwrap(), now);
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
        self.think(now);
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
            let mut text = format!("{} {}", self.game.result, self.game.reason).trim().to_string();
            if let (Some(rival), Some(loser), true) = (self.rival, self.loser(), self.talk) {
                let kind = if rival == loser { 2 } else { 3 };
                text += &format!(". {}", REMARKS[kind][train::chance(4)]);
            }
            self.say(text);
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
        if self.busy.is_some() {
            wait = wait.min(0.08);
        }
        if let Some((_, _, t)) = self.reply {
            wait = wait.min(t - now);
        }
        let goal = self.chance_at(self.at).unwrap_or(self.tilt);
        if self.bar && goal != self.tilt {
            wait = wait.min(0.04);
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
        for (sq, kind) in self.offers() {
            let (x, y) = ((sq % 8) as i32 * n, (sq / 8) as i32 * n);
            s.pieces.retain(|p| (p.1, p.2) != (x, y));
            s.pieces.push(((self.board().stm, kind), x, y));
            s.offers.push(sq);
        }
        if matches!(self.task, Some(Task::Find { .. })) {
            s.pieces.clear();
        }
        s
    }

    /// What a pawn may become, on the squares from its goal inwards.
    fn offers(&self) -> Vec<(usize, Kind)> {
        let Some(goal) = self.promote.first().map(|&m| self.target(m)) else { return Vec::new() };
        let kinds = [Kind::Queen, Kind::Rook, Kind::Bishop, Kind::Knight];
        let at = |i: usize| if goal < 8 { goal + 8 * i } else { goal - 8 * i };
        kinds.iter().enumerate().map(|(i, &k)| (at(i), k)).collect()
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

    // ---- The column beside the board

    /// How many rows of the column the engine has.
    fn engine_rows(&self) -> usize {
        match () {
            _ if self.task.is_some() => 0,
            _ if self.analyzing => 4,
            _ => self.bar as usize,
        }
    }

    /// Rows of the column for the moves: the first one, and how many.
    fn rows(&self) -> (usize, usize) {
        let engine = self.engine_rows();
        let chart = if self.charted() { CHART + 1 } else { 0 };
        (self.place.y + 3, 8 * self.place.h - 6 - engine - (engine > 0) as usize - chart)
    }

    /// Whether the column has room for a chart of the game, and the game is long enough.
    fn charted(&self) -> bool {
        self.place.h > 2 && self.bar && self.task.is_none() && self.game.plies.len() > 3
    }

    /// The first line of the chart, and its first column.
    fn chart_place(&self) -> Option<(usize, usize)> {
        let x = self.place.side.filter(|_| self.charted())?;
        let (top, room) = self.rows();
        Some((x, top + room + 1))
    }

    /// The ply that a column of the chart stands for.
    fn charted_ply(&self, column: usize) -> usize {
        (column * self.game.plies.len() + (SIDE - 1) / 2) / (SIDE - 1)
    }

    /// Who was winning through the game: White's part is light, and the move shown is marked.
    fn chart(&self, t: &mut Term, (x, y): (usize, usize)) {
        let mut all = Vec::new();
        for ply in 0..=self.game.plies.len() {
            let chance = self.chance_at(ply).or(all.last().copied()).unwrap_or(0.5);
            all.push(chance);
        }
        let off = |c: usize| self.charted_ply(c).abs_diff(self.at);
        let here = (0..SIDE).map(off).min();
        for c in 0..SIDE {
            let full = (all[self.charted_ply(c)] * (8 * CHART) as f32).round() as usize;
            let on = here == Some(off(c));
            let (low, high): (Rgb, Rgb) =
                if on { ([255, 190, 70], [150, 104, 30]) } else { ([222; 3], [64; 3]) };
            for row in 0..CHART {
                let part = full.saturating_sub(8 * (CHART - 1 - row)).min(8);
                let ch = [' ', '▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'][part];
                t.grid[(y + row) * t.cols + x + c] =
                    Cell { ch, fg: Some(low), bg: Some(high), style: Style::Plain };
            }
        }
    }

    /// The ply under a character of the chart.
    fn chart_at(&self, x: usize, y: usize) -> Option<usize> {
        let (left, top) = self.chart_place()?;
        let on = (left..left + SIDE).contains(&x) && (top..top + CHART).contains(&y);
        on.then(|| self.charted_ply(x - left))
    }

    /// The moves in the column: column, row, text, and the ply after it.
    fn column(&self) -> Vec<(usize, usize, String, usize)> {
        let Some(x) = self.place.side else { return Vec::new() };
        let (top, room) = self.rows();
        let guess = matches!(self.task, Some(Task::Guess { .. }));
        let known = if guess { self.at } else { self.game.plies.len() };
        let first = &self.game.boards[0];
        let odd = (first.stm == Color::Black) as usize;
        let total = if known == 0 { 0 } else { (known + odd).div_ceil(2) };
        let here = (self.at + odd).saturating_sub(1) / 2;
        // The move shown stays in the middle, once there is something after it.
        let from = (here + room / 2 + 1).min(total).saturating_sub(room);
        let mut out = Vec::new();
        for i in 0..known {
            let (row, black) = ((i + odd) / 2, (i + odd) % 2);
            if (from..from + room).contains(&row) {
                let mut san = self.game.plies[i].san.clone();
                if self.reviewed {
                    san += ["", "?!", "?", "??"][self.grade(i)];
                }
                out.push((x + 5 + 10 * black, top + row - from, san, i + 1));
            }
        }
        if odd == 1 && from == 0 && known > 0 {
            out.push((x + 5, top, "...".into(), usize::MAX));
        }
        for row in from..total.min(from + room) {
            let number = format!("{:>3}", first.fullmove as usize + row);
            out.push((x, top + row - from, number, usize::MAX));
        }
        out
    }

    /// The ply whose move is under a character.
    fn ply_at(&self, x: usize, y: usize) -> Option<usize> {
        let on = |w: &&(usize, usize, String, usize)| {
            w.1 == y && (w.0..w.0 + 9).contains(&x) && w.3 != usize::MAX
        };
        self.column().iter().find(on).map(|w| w.3)
    }

    /// The lines that the column shows while something is chosen: the first, and how many.
    fn choices(&self) -> (usize, usize) {
        let (at, count) = (self.theme, THEMES.len());
        let room = (8 * self.place.h).min(count);
        ((at + 1).saturating_sub(room / 2 + 1).min(count - room), room)
    }

    fn choice_at(&self, x: usize, y: usize) -> Option<usize> {
        let (from, room) = self.choices();
        let row = y.checked_sub(self.place.y).filter(|&r| r < room)?;
        self.place.side.filter(|&s| x >= s).map(|_| from + row)
    }

    /// The word of the menu under a character.
    fn menu_at(&self, x: usize, y: usize) -> Option<&'static str> {
        if !self.place.menu || y != self.place.line + 2 || self.page.is_some() {
            return None;
        }
        let mut at = self.place.x;
        MENU.into_iter().find(|word| {
            let on = (at..at + word.len()).contains(&x);
            at += word.len() + 2;
            on
        })
    }

    /// What a side has more of than the other, and by how much it leads.
    fn lead(&self, side: Color) -> String {
        let mut count = [[0i32; 6]; 2];
        for (c, k) in squares().filter_map(|sq| self.board().piece_at(sq)) {
            count[c.idx()][k as usize] += 1;
        }
        let (us, them) = (count[side.idx()], count[(!side).idx()]);
        let worth = [1, 3, 3, 5, 9, 0];
        let lead: i32 = (0..6).map(|k| worth[k] * (us[k] - them[k])).sum();
        let mut text: String = (0..5)
            .flat_map(|k| (0..us[k] - them[k]).map(move |_| ["♙ ", "♘ ", "♗ ", "♖ ", "♕ "][k]))
            .collect();
        if lead > 0 {
            text += &format!("+{lead}");
        }
        text
    }

    /// The players, their clocks, and the moves between them.
    fn beside(&self, t: &mut Term, x: usize) {
        let p = self.place;
        if self.choosing.is_some() {
            let (from, room) = self.choices();
            for (i, theme) in THEMES.iter().enumerate().skip(from).take(room) {
                let y = p.y + i - from;
                let on = i == self.theme;
                t.put(x, y, if on { ">" } else { " " }, None, Style::Bold);
                let style = if on { Style::Bold } else { Style::Dim };
                for (k, &c) in theme.squares.iter().enumerate() {
                    for d in 0..2 {
                        t.grid[y * t.cols + x + 2 + 2 * k + d].bg = Some(c).filter(|&c| c != CLEAR);
                    }
                }
                t.put(x + 8, y, theme.name, None, style);
            }
            return;
        }
        let g = &self.game;
        for side in [Color::White, Color::Black] {
            let low = (side == Color::White) != self.flip;
            let (y, inner) = if low { (p.y + 8 * p.h - 1, -1) } else { (p.y, 1) };
            let on = self.board().stm == side && !self.fell;
            let style = if on { Style::Bold } else { Style::Dim };
            let name = if side == Color::White { &g.white } else { &g.black };
            let name = match name.as_str() {
                "White" | "Black" | "You" => name.to_lowercase(),
                _ => name.replace("Stardust", "stardust"),
            };
            let time = self.clock.map_or(String::new(), |c| clock_text(c.0[side.idx()]));
            let name: String = name.chars().take(SIDE - time.len() - 1).collect();
            t.put(x, y, &name, None, style);
            t.put(x + SIDE - time.len(), y, &time, None, style);
            t.put(x, (y as i32 + inner) as usize, &self.lead(side), None, Style::Dim);
        }
        for (x, y, text, ply) in self.column() {
            t.put(x, y, &text, None, if ply == self.at { Style::Bold } else { Style::Dim });
        }
        if let Some(place) = self.chart_place() {
            self.chart(t, place);
        }
        let rows = self.engine_rows();
        let y = p.y + 8 * p.h - 3 - rows;
        let Some(view) = self.views.get(&self.board().hash).filter(|_| rows > 0) else {
            if rows > 0 && self.busy.is_some() {
                t.put(x, y, "thinking", None, Style::Dim);
            }
            return;
        };
        let speed = match view.speed {
            0..10_000 => String::new(),
            n => format!("  {:.1}M/s", n as f32 / 1e6),
        };
        let at = t.put(x, y, &score_text(view.score), None, Style::Plain);
        t.put(at + 2, y, &format!("depth {}{speed}", view.depth), None, Style::Dim);
        for (i, (score, line)) in view.lines.iter().take(rows - 1).enumerate() {
            let text: String = format!("{:<6} {line}", score_text(*score));
            let text: String = text.chars().take(SIDE).collect();
            t.put(x, y + 1 + i, &text, None, Style::Dim);
        }
    }

    /// The bar that shows who is winning: White's part grows from White's side.
    fn winning(&self, t: &mut Term) {
        const LIGHT: Rgb = [236; 3];
        const DARK: Rgb = [74; 3];
        let p = self.place;
        let share = if self.flip { 1.0 - self.tilt } else { self.tilt };
        let (low, high) = if self.flip { (DARK, LIGHT) } else { (LIGHT, DARK) };
        let full = (share * (64 * p.h) as f32).round() as usize;
        for row in 0..8 * p.h {
            let part = full.saturating_sub(8 * (8 * p.h - 1 - row)).min(8);
            let ch = [' ', '▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'][part];
            for x in p.x - 5..p.x - 3 {
                t.grid[(p.y + row) * t.cols + x] =
                    Cell { ch, fg: Some(low), bg: Some(high), style: Style::Plain };
            }
        }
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
        const K: usize = 4;
        const EDGE: usize = 10;
        const WIDE: usize = 8 * FINE;
        let (mut canvas, theme) = (Canvas::picture(false), &THEMES[self.theme]);
        canvas.look = self.look;
        canvas.draw(theme, &self.scene(FINE as i32, now.max(self.arrived + ARRIVE)), &[], now);
        let size = WIDE + 2 * EDGE;
        let dot = |x: usize, y: usize| match (x.checked_sub(EDGE), y.checked_sub(EDGE)) {
            (Some(x), Some(y)) if x < WIDE && y < WIDE => canvas.px[y * WIDE + x],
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
            let (x, room) = self.page_place(page);
            for (i, line) in page.lines.iter().enumerate().skip(page.top).take(room) {
                let y = p.y + i - page.top;
                let on = page.chosen == Some(i);
                for (at, text, style) in line {
                    t.put(x + at, y, text, None, if on { Style::Bold } else { *style });
                }
                if on {
                    t.put(x, y, ">", None, Style::Bold);
                }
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
            if !canvas.drawn() {
                for &((side, kind), x, y) in &scene.pieces {
                    let n = canvas.n as i32;
                    let (x, y) = ((x + n / 2).div_euclid(n), (y + n / 2).div_euclid(n));
                    let (x, y) = (x.clamp(0, 7) as usize, y.clamp(0, 7) as usize);
                    let shape = ["♟", "♞", "♝", "♜", "♛", "♚"][kind as usize];
                    let (x, y) = (p.x + x * p.w + (p.w - 1) / 2, p.y + y * p.h + (p.h - 1) / 2);
                    t.put(x, y, shape, Some(theme.soft(side)[0]), Style::Plain);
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
                t.put(p.x - 2, p.y + i * p.h + (p.h - 1) / 2, &rank, ink, style);
            }
            if let Some(x) = p.side {
                self.beside(t, x);
            }
            if p.bar && self.bar && self.task.is_none() {
                self.winning(t);
            }
        }
        // The moves, or what the last command said.
        let mut room = (8 * p.w).max(40).min(t.cols - p.x - 1);
        let beside = p.side.is_some() && self.page.is_none();
        if let Some((time, _)) = self.clock.filter(|_| !beside) {
            let texts = time.map(clock_text);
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
            let x = t.put(p.x + room, p.line, &texts[0], None, style(Color::White));
            t.put(x + 2, p.line, &texts[1], None, style(Color::Black));
            room -= 2.min(room);
        }
        let more = self.page.as_ref().is_some_and(|page| {
            page.chosen.is_none() && page.top + self.page_place(page).1 < page.lines.len()
        });
        if !self.note.is_empty() {
            let clock = self.clock.is_some() && !beside;
            let most = if clock { room } else { t.cols - 2 };
            let note: String = self.note.chars().take(most).collect();
            // A long one starts further left.
            let x = p.x.min(t.cols - 1 - note.chars().count().min(t.cols - 2));
            t.put(x, p.line, &note, None, Style::Plain);
        } else if self.choosing.is_some() && !beside {
            let name = THEMES[self.theme].name;
            t.put(p.x, p.line, &format!("< {name} >"), None, Style::Bold);
        } else if more {
            t.put(p.x, p.line, "↓ more", None, Style::Dim);
        } else if self.page.is_some() {
        } else if beside {
            let name: String = self.game.opening(self.at).chars().take(room).collect();
            t.put(p.x, p.line, &name, None, Style::Dim);
        } else {
            let mut x = p.x;
            for (word, this) in self.moves(room) {
                let style = if this { Style::Bold } else { Style::Dim };
                x = t.put(x, p.line, &word, None, style) + 1;
            }
        }
        let number;
        let prompt = match self.board().stm {
            _ if self.choosing.is_some() => "theme> ",
            _ if self.page.as_ref().is_some_and(|p| p.chosen.is_some()) => "choose> ",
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
        let x = t.put(p.x, p.line + 1, prompt, None, Style::Plain);
        // A long line shows its end.
        let count = self.input.chars().count();
        let room = t.cols.saturating_sub(x + 1);
        let tail: String = self.input.chars().skip(count.saturating_sub(room)).collect();
        let x = t.put(x, p.line + 1, &tail, None, Style::Plain);
        t.cursor = (x.min(t.cols - 1), p.line + 1);
        let pick = self.choosing.is_some()
            || self.page.as_ref().is_some_and(|p| p.chosen.is_some()) && self.input.is_empty();
        if pick {
            t.put(x, p.line + 1, "↑ ↓ to look, enter to take, esc to go back", None, Style::Dim);
        } else if self.promote.is_empty() {
            t.put(x, p.line + 1, &self.hint(), None, Style::Dim);
        }
        if p.menu && self.page.is_none() {
            let mut x = p.x;
            for word in MENU {
                if x + word.len() > t.cols {
                    break;
                }
                let on = word == "analyze" && self.analyzing;
                x = t.put(x, p.line + 2, word, None, if on { Style::Bold } else { Style::Dim }) + 2;
            }
        }
    }
}

/// How a game in the terminal starts.
#[derive(Default)]
pub struct Setup {
    /// How to draw: "blocks", "iterm", "kitty", or empty to ask the terminal.
    pub look: String,
    pub theme: String,
    pub open: String,
    pub fen: String,
    /// "white", "black" or "both".
    pub side: String,
    /// A command to begin with.
    pub first: String,
    pub threads: usize,
}

pub fn run(setup: Setup, evaluator: Evaluator) -> Result<(), String> {
    let (chosen, file, fen) = (&setup.theme, &setup.open, &setup.fen);
    let pictures = match setup.look.as_str() {
        "" => None,
        "blocks" => Some(Pictures::None),
        "iterm" => Some(Pictures::Iterm),
        "kitty" => Some(Pictures::Kitty),
        _ => return Err("--look is blocks, iterm or kitty".into()),
    };
    let names = THEMES.map(|t| t.name);
    let theme = match names.iter().position(|n| n == chosen) {
        None if !chosen.is_empty() => {
            return Err(format!("--theme is one of {}", names.join(", ")))
        }
        found => found.unwrap_or(0),
    };
    let mut app = App::new(theme);
    app.remember();
    if let Some(i) = names.iter().position(|n| n == chosen) {
        app.theme = i;
    }
    app.wears = app.theme;
    app.you = match setup.side.as_str() {
        "" | "white" => Some(Color::White),
        "black" => Some(Color::Black),
        "both" => None,
        _ => return Err("--side is white, black or both".into()),
    };
    app.seat();
    if !file.is_empty() {
        let bytes = std::fs::read(file).map_err(|e| format!("{file}: {e}"))?;
        app.start(Record::from_pgn(&String::from_utf8_lossy(&bytes))?, true, 0.0);
    } else if !fen.is_empty() {
        app.start(Record::new(Board::from_fen(fen)?), false, 0.0);
        app.seat();
    }
    let mut t = Term::open(pictures)?;
    app.brain = Some(Brain::new(evaluator, setup.threads.max(1)));
    if !setup.first.is_empty() {
        let (name, rest) = setup.first.split_once(' ').unwrap_or((&setup.first, ""));
        app.run(name, rest, 0.0);
    }
    let clock = Instant::now();
    let mut canvas = Canvas::picture(false);
    let mut before = 0.0;
    let mut first = true;
    while !app.quit {
        let now = clock.elapsed().as_secs_f64();
        if t.measure() || first {
            first = false;
            t.clear();
            let pictures = t.pictures != Pictures::None;
            app.wide = t.cols;
            app.place = layout(t.cols, t.rows, t.cell, pictures).unwrap_or_default();
            let h = app.place.h;
            if h > 0 && !canvas.fits(pictures, h) {
                canvas = if pictures { Canvas::picture(small(h)) } else { Canvas::text(h) };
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn there_is_something_to_practise() {
        for (name, fen) in ENDGAMES {
            let board = Board::from_fen(fen).unwrap();
            assert!(board.stm == Color::White && !board.legal_moves().is_empty(), "{name}");
        }
        for (name, moves) in openings() {
            let game = Record::from_pgn(moves).unwrap();
            assert!(game.result.is_empty() && game.plies.len() == moves.split(' ').count());
            assert_eq!(game.opening(game.plies.len()), name);
        }
        let page = App::new(0).practice();
        assert!(page.lines.len() == page.picks.len() && !page.picks[1].is_empty());
    }
}
