//! The screens: the board on the left, and a panel with the menu or the game on the right.
use super::canvas::{Canvas, Dust, Lettering, Mover, Piece, Still, Word};
use super::record::{find, Record, LIBRARY};
use super::sound::Sound;
use super::term::{Key, Pictures, Term};
use super::theme::{mix, Theme, THEMES};
use crate::board::Board;
use crate::types::*;
use std::time::{Duration, Instant};

const PANEL: usize = 38;
/// Seconds between moves when a game plays itself.
const SPEEDS: [f64; 8] = [2.5, 1.6, 1.0, 0.65, 0.4, 0.25, 0.15, 0.09];

const COMMANDS: [(&str, &str); 17] = [
    ("new", "a new game for two"),
    ("clock 5+3", "a new game with clocks"),
    ("games", "watch a famous game"),
    ("open game.pgn", "a game from a file"),
    ("save game.pgn", "this game to a file"),
    ("copy", "this game to the clipboard"),
    ("fen", "copy, or set up, a position"),
    ("flip", "turn the board round"),
    ("undo", "take the last move back"),
    ("theme", "next look"),
    ("speed 4", "how fast games play, 1 to 8"),
    ("sound", "wooden taps on or off"),
    ("resign", "the side to move gives up"),
    ("draw", "both sides agree"),
    ("help", "keys"),
    ("menu", "back to the start"),
    ("quit", ""),
];

const HELP: [(&str, &str); 11] = [
    ("Nf3  g1f3", "type a move, then Enter"),
    ("mouse", "click or drag a piece"),
    ("← →", "step through the game"),
    ("↑ ↓", "first and last move"),
    ("Space", "play the game by itself"),
    ("+ −", "faster, slower"),
    ("Tab", "next look"),
    ("/", "all commands"),
    ("Backspace", "take a move back"),
    ("Esc", "menu"),
    ("Ctrl-C", "quit"),
];

#[derive(Clone, PartialEq)]
enum Do {
    Resume,
    New(Option<(f64, f64)>),
    Games,
    Watch(usize),
    Look,
    Sound,
    Help,
    Promote(Move),
    Menu,
    Soon,
    Quit,
}

struct Item {
    name: String,
    note: String,
    act: Do,
}

struct List {
    title: &'static str,
    items: Vec<Item>,
    at: usize,
}

struct Motion {
    start: f64,
    time: f64,
    /// The position the pieces move over, and the squares they left.
    base: usize,
    moves: Vec<(Piece, Square, Square)>,
    /// What is taken, where, and by a piece from where.
    takes: Option<(Piece, Square, Square)>,
}

/// Where things are on the screen, in characters.
#[derive(Default, Clone, Copy)]
struct Layout {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    panel: usize,
    wide: usize,
}

struct App {
    game: Record,
    at: usize,
    /// The start screen, with a game playing behind the menu.
    home: bool,
    kept: Option<(Record, usize)>,
    list: Option<List>,
    help: bool,
    flip: bool,
    theme: usize,
    picked: Option<Square>,
    drag: Option<(Square, f32, f32)>,
    input: String,
    palette: usize,
    message: (String, f64),
    auto: bool,
    speed: usize,
    next: f64,
    motion: Option<Motion>,
    dust: Vec<Dust>,
    /// Pieces taken since the last frame: what, where, from where it was hit, and when.
    fresh: Vec<(Piece, Square, Square, f64)>,
    letters: Option<Lettering>,
    /// When the closing word starts.
    ending: Option<f64>,
    dim: f32,
    clock: Option<([f64; 2], f64)>,
    sound: Sound,
    place: Layout,
    /// Clickable rows: y, from x, to x, and what is there.
    spots: Vec<(usize, usize, usize, Spot)>,
    quit: bool,
    copied: Option<String>,
}

#[derive(Clone, Copy)]
enum Spot {
    Item(usize),
    Ply(usize),
    Command(usize),
}

fn layout(cols: usize, rows: usize, cell: Option<(f32, f32)>, pictures: bool) -> Option<Layout> {
    (2..=if pictures { 14 } else { 9 }).rev().find_map(|h| {
        let tall = cell.filter(|_| pictures).map_or(2.0, |(x, y)| y / x);
        let w = (h as f32 * tall).round() as usize;
        let (need, high) = (3 + 8 * w + 4 + PANEL, 8 * h + 2);
        (need < cols && high <= rows).then(|| {
            let wide = PANEL + (cols - need - 1).min(8);
            let x = (cols - need - (wide - PANEL)) / 2 + 3;
            Layout { x, y: (rows - high) / 2 + 1, w, h, panel: x + 8 * w + 4, wide }
        })
    })
}

fn item(name: &str, note: &str, act: Do) -> Item {
    Item { name: name.into(), note: note.into(), act }
}

impl App {
    fn new(theme: usize) -> Self {
        App {
            game: Record::from_pgn(LIBRARY[0]).unwrap(),
            at: 0,
            home: true,
            kept: None,
            list: None,
            help: false,
            flip: false,
            theme,
            picked: None,
            drag: None,
            input: String::new(),
            palette: 0,
            message: (String::new(), 0.0),
            auto: true,
            speed: 3,
            next: 2.2,
            motion: None,
            dust: Vec::new(),
            fresh: Vec::new(),
            letters: None,
            ending: None,
            dim: 1.0,
            clock: None,
            sound: Sound::new(),
            place: Layout::default(),
            spots: Vec::new(),
            quit: false,
            copied: None,
        }
    }

    fn board(&self) -> &Board {
        &self.game.boards[self.at]
    }

    fn say(&mut self, text: impl Into<String>, now: f64) {
        self.message = (text.into(), now + 4.0);
    }

    /// Column and row as shown, from the top left.
    fn spot(&self, sq: Square) -> (f32, f32) {
        let (x, y) = (sq.file() as f32, 7.0 - sq.rank() as f32);
        if self.flip {
            (7.0 - x, 7.0 - y)
        } else {
            (x, y)
        }
    }

    fn shown(&self, sq: Square) -> u8 {
        let (x, y) = self.spot(sq);
        (y * 8.0 + x) as u8
    }

    /// The square under a character.
    fn under(&self, x: usize, y: usize) -> Option<Square> {
        let p = self.place;
        if p.w == 0 || x < p.x || y < p.y {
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

    /// The pieces in the air arrive.
    fn land(&mut self, now: f64) {
        let Some(m) = self.motion.take() else { return };
        if let Some((piece, sq, from)) = m.takes {
            self.fresh.push((piece, sq, from, now));
        }
        if !self.home {
            self.sound.play(m.takes.is_some(), now);
        }
    }

    fn go(&mut self, n: usize, now: f64) {
        let n = n.min(self.game.plies.len());
        let time = if self.auto { (SPEEDS[self.speed] * 0.7).min(0.24) } else { 0.2 };
        if n == self.at + 1 {
            self.glide(self.at, self.game.plies[self.at].mv, false, time, now);
        } else if n + 1 == self.at {
            self.glide(n, self.game.plies[n].mv, true, time, now);
        } else if n != self.at {
            self.motion = None;
            self.dust.clear();
        }
        self.at = n;
        self.picked = None;
        if !self.home {
            self.letters = None;
        }
        let over = n > 0 && n == self.game.plies.len() && !self.game.result.is_empty();
        self.ending = (over && !self.home).then_some(now + time + 0.45);
    }

    /// A person plays `mv` on the position shown.
    fn play(&mut self, mv: Move, glide: bool, now: f64) {
        if self.at < self.game.plies.len() {
            self.game.cut(self.at);
        } else if !self.game.result.is_empty() {
            return self.say("The game is over. Try /new or /undo", now);
        }
        let us = self.board().stm.idx();
        if let Some((time, step)) = &mut self.clock {
            if !self.game.plies.is_empty() {
                time[us] += *step;
            }
        }
        self.auto = false;
        self.message.1 = 0.0;
        self.game.play(mv, None);
        self.game.judge();
        self.glide(self.at, mv, false, if glide { 0.2 } else { 0.0 }, now);
        self.at += 1;
        self.picked = None;
        self.letters = None;
        self.ending = (!self.game.result.is_empty()).then_some(now + 0.65);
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
        match found[..] {
            [] => return false,
            [m] => self.play(m, glide, now),
            _ => {
                let name = |m: &Move| match m.promotion() {
                    Some(Kind::Queen) => "Queen",
                    Some(Kind::Rook) => "Rook",
                    Some(Kind::Bishop) => "Bishop",
                    _ => "Knight",
                };
                let items = found.iter().map(|m| item(name(m), "", Do::Promote(*m))).collect();
                self.list = Some(List { title: "The pawn becomes a", items, at: 0 });
            }
        }
        true
    }

    fn start(&mut self, game: Record, auto: bool, now: f64) {
        self.game = game;
        (self.at, self.home, self.kept, self.list, self.help) = (0, false, None, None, false);
        (self.motion, self.letters, self.ending, self.picked) = (None, None, None, None);
        self.dust.clear();
        self.input.clear();
        self.clock = None;
        self.auto = auto;
        self.next = now + 1.0;
        self.message.1 = 0.0;
    }

    fn end(&mut self, result: &str, reason: &str, now: f64) {
        if self.at < self.game.plies.len() || !self.game.result.is_empty() {
            return self.say("This game has its result already", now);
        }
        self.game.result = result.into();
        self.game.reason = reason.into();
        self.ending = Some(now + 0.2);
    }

    // ---- Menus

    fn menu(&mut self, now: f64) {
        if !self.home {
            let demo = Record::from_pgn(LIBRARY[0]).unwrap();
            self.kept = Some((std::mem::replace(&mut self.game, demo), self.at));
            (self.at, self.home, self.auto, self.next) = (0, true, true, now + 2.2);
            (self.motion, self.letters, self.ending, self.picked) = (None, None, None, None);
            self.dust.clear();
            self.input.clear();
        }
        self.help = false;
        let mut items = Vec::new();
        if let Some((game, _)) = &self.kept {
            let note = format!("{} – {}", game.white, game.black);
            items.push(item("Back to the game", &note, Do::Resume));
        }
        let sound = if self.sound.on { "on" } else { "off" };
        items.extend([
            item("New game", "two players", Do::New(None)),
            item("New game with clocks", "5 min + 3 s", Do::New(Some((300.0, 3.0)))),
            item("Watch a game", "seven great ones", Do::Games),
            item("Play Stardust", "coming next", Do::Soon),
            item("Look", &format!("‹ {} ›", THEMES[self.theme].name), Do::Look),
            item("Sound", sound, Do::Sound),
            item("Help", "keys", Do::Help),
            item("Quit", "", Do::Quit),
        ]);
        let at = self.list.as_ref().filter(|l| l.title.is_empty()).map_or(0, |l| l.at);
        self.list = Some(List { title: "", at: at.min(items.len() - 1), items });
    }

    fn games(&mut self) {
        let items = LIBRARY
            .iter()
            .enumerate()
            .map(|(i, text)| {
                let g = Record::from_pgn(text).unwrap();
                let last = |name: &str| name.split(" and ").next().unwrap().to_string();
                item(
                    &format!("{} – {}", last(&g.white), last(&g.black)),
                    &format!(
                        "{}, {}",
                        g.event.replace("Blitz, 2 minutes + 1 second", "Blitz"),
                        &g.date[..4]
                    ),
                    Do::Watch(i),
                )
            })
            .collect();
        self.help = false;
        self.list = Some(List { title: "Watch a game", items, at: 0 });
    }

    fn act(&mut self, act: Do, now: f64) {
        match act {
            Do::Resume => {
                if let Some((game, at)) = self.kept.take() {
                    let clock = self.clock;
                    self.start(game, false, now);
                    (self.at, self.clock) = (at, clock);
                }
            }
            Do::New(clock) => {
                self.start(Record::new(Board::startpos()), false, now);
                self.clock = clock.map(|(time, step)| ([time; 2], step));
            }
            Do::Games => self.games(),
            Do::Watch(i) => {
                self.start(Record::from_pgn(LIBRARY[i]).unwrap(), true, now);
                self.flip = false;
            }
            Do::Look => {
                self.theme = (self.theme + 1) % THEMES.len();
                if self.home && self.list.as_ref().is_some_and(|l| l.title.is_empty()) {
                    self.menu(now);
                }
            }
            Do::Sound => {
                self.sound.on = !self.sound.on;
                if self.home {
                    self.menu(now);
                } else {
                    self.say(if self.sound.on { "Sound on" } else { "Sound off" }, now);
                }
            }
            Do::Help => self.help = true,
            Do::Promote(m) => {
                self.list = None;
                self.play(m, true, now);
            }
            Do::Menu => self.menu(now),
            Do::Soon => self.say("The engine moves in next", now),
            Do::Quit => self.quit = true,
        }
    }

    /// The commands that match what is typed after the slash.
    fn matching(&self) -> Vec<(&'static str, &'static str)> {
        let typed = self.input.trim_start_matches('/');
        let word = typed.split(' ').next().unwrap();
        COMMANDS
            .into_iter()
            .filter(|(name, _)| {
                let name = name.split(' ').next().unwrap();
                if typed.contains(' ') {
                    name == word
                } else {
                    name.starts_with(word)
                }
            })
            .collect()
    }

    fn command(&mut self, now: f64) {
        let typed = self.input.trim_start_matches('/').trim().to_string();
        let found = self.matching();
        let Some(&(chosen, _)) = found.get(self.palette.min(found.len().max(1) - 1)) else {
            self.input.clear();
            return self.say(format!("There is no /{typed}"), now);
        };
        let (word, rest) = typed.split_once(' ').unwrap_or((&typed, ""));
        let (name, example) = chosen.split_once(' ').unwrap_or((chosen, ""));
        // A command that wants something more, and was only picked from the list, waits for it.
        if word != name && !example.is_empty() {
            self.input = format!("/{name} ");
            return;
        }
        let rest = rest.trim();
        self.input.clear();
        self.palette = 0;
        let file = |rest: &str| match rest.strip_prefix("~/") {
            Some(r) => format!("{}/{r}", std::env::var("HOME").unwrap_or_default()),
            None => rest.to_string(),
        };
        match name {
            "new" => self.act(Do::New(None), now),
            "clock" => {
                let (a, b) =
                    rest.split_once('+').unwrap_or((if rest.is_empty() { "5" } else { rest }, "0"));
                match (a.trim().parse::<f64>(), b.trim().parse::<f64>()) {
                    (Ok(a), Ok(b)) if a > 0.0 && a <= 600.0 && (0.0..=600.0).contains(&b) => {
                        self.act(Do::New(Some((a * 60.0, b))), now)
                    }
                    _ => self.say("Like this: /clock 5+3", now),
                }
            }
            "games" => self.games(),
            "open" if rest.is_empty() => self.say("Like this: /open game.pgn", now),
            "open" => self.open(&file(rest), now),
            "save" => {
                let name = if rest.is_empty() { "game.pgn".into() } else { file(rest) };
                let text = self.game.to_pgn();
                // Never over somebody's existing file.
                let saved = std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&name)
                    .and_then(|mut f| std::io::Write::write_all(&mut f, text.as_bytes()));
                match saved {
                    Ok(()) => self.say(format!("Saved as {name}"), now),
                    Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                        self.say(format!("{name} exists already"), now)
                    }
                    Err(e) => self.say(format!("Could not save: {e}"), now),
                }
            }
            "copy" => {
                self.copied = Some(self.game.to_pgn());
                self.say("Game copied", now);
            }
            "fen" if rest.is_empty() => {
                self.copied = Some(self.board().fen());
                self.say("Position copied", now);
            }
            "fen" => match Board::from_fen(rest) {
                Ok(b) => self.start(Record::new(b), false, now),
                Err(e) => self.say(format!("Not a position: {e}"), now),
            },
            "flip" => self.flip = !self.flip,
            "undo" => self.undo(now),
            "theme" => match THEMES.iter().position(|t| t.name == rest) {
                Some(i) => self.theme = i,
                None => self.act(Do::Look, now),
            },
            "speed" => match rest.parse::<usize>() {
                Ok(n) if (1..=SPEEDS.len()).contains(&n) => self.speed = n - 1,
                _ => self.say("From 1, slow, to 8, fast", now),
            },
            "sound" => self.act(Do::Sound, now),
            "resign" => {
                let white = self.board().stm == Color::White;
                self.end(if white { "0-1" } else { "1-0" }, "by resignation", now);
            }
            "draw" => self.end("1/2-1/2", "by agreement", now),
            "help" => self.act(Do::Help, now),
            "menu" => self.act(Do::Menu, now),
            _ => self.quit = true,
        }
    }

    fn open(&mut self, path: &str, now: f64) {
        let read = std::fs::read(path).map_err(|e| e.to_string());
        match read.and_then(|b| Record::from_pgn(&String::from_utf8_lossy(&b))) {
            Ok(g) => self.start(g, true, now),
            Err(e) => self.say(format!("Could not open it: {e}"), now),
        }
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

    // ---- Keys and mouse

    fn key(&mut self, key: Key, now: f64) {
        if key == Key::Quit {
            self.quit = true;
            return;
        }
        if self.help {
            if !matches!(key, Key::Release(..) | Key::Drag(..)) {
                self.help = false;
            }
            return;
        }
        // The closing word leaves at the first touch.
        if !self.home && self.letters.is_some() && !matches!(key, Key::Release(..) | Key::Drag(..))
        {
            self.letters = None;
            if matches!(key, Key::Press(..) | Key::Enter | Key::Esc) {
                return;
            }
        }
        if let Key::Press(x, y) = key {
            let hit = self.spots.iter().find(|s| s.0 == y && (s.1..s.2).contains(&x));
            match hit.map(|s| s.3) {
                Some(Spot::Item(i)) => {
                    if let Some(l) = &mut self.list {
                        l.at = i;
                        let act = l.items[i].act.clone();
                        self.act(act, now);
                    }
                    return;
                }
                Some(Spot::Ply(n)) => {
                    self.auto = false;
                    return self.go(n, now);
                }
                Some(Spot::Command(i)) => {
                    self.palette = i;
                    return self.command(now);
                }
                None => {}
            }
        }
        if let Some(l) = &mut self.list {
            let n = l.items.len();
            match key {
                Key::Up | Key::Wheel(-1) => l.at = (l.at + n - 1) % n,
                Key::Down | Key::Wheel(_) | Key::Tab => l.at = (l.at + 1) % n,
                Key::Left if l.items[l.at].act == Do::Look => {
                    self.theme = (self.theme + THEMES.len() - 1) % THEMES.len();
                    self.menu(now);
                }
                Key::Right if l.items[l.at].act == Do::Look => self.act(Do::Look, now),
                Key::Enter | Key::Char(' ') => {
                    let act = l.items[l.at].act.clone();
                    self.act(act, now);
                }
                Key::Esc if self.home && l.title.is_empty() => self.act(Do::Resume, now),
                Key::Esc if self.home => self.menu(now),
                Key::Esc => self.list = None,
                _ => {}
            }
            return;
        }
        let commanding = self.input.starts_with('/');
        match key {
            Key::Char(' ') if self.input.is_empty() => {
                self.auto = !self.auto && !self.game.plies.is_empty();
                self.next = now;
                if self.auto && self.at == self.game.plies.len() {
                    self.go(0, now);
                    self.next = now + 0.6;
                }
            }
            Key::Char(c @ ('+' | '=' | '-')) if self.input.is_empty() => {
                let up = c != '-';
                self.speed = if up { self.speed + 1 } else { self.speed.max(1) - 1 };
                self.speed = self.speed.min(SPEEDS.len() - 1);
                self.say(format!("Speed {} of {}", self.speed + 1, SPEEDS.len()), now);
            }
            Key::Char(c) if self.input.len() < 120 => {
                self.input.push(c);
                self.palette = 0;
                self.picked = None;
            }
            Key::Back if self.input.is_empty() => self.undo(now),
            Key::Back => {
                self.input.pop();
                self.palette = 0;
            }
            Key::Enter if commanding => self.command(now),
            Key::Enter if !self.input.is_empty() => {
                let typed = std::mem::take(&mut self.input);
                // The start of a move is enough when only one goes on like that.
                let could = self.fitting(&typed);
                let only = could.first().copied().filter(|_| could.len() == 1);
                match find(self.board(), &typed).or(only) {
                    Some(m) => self.play(m, true, now),
                    None => self.say(format!("{typed} is not a legal move here"), now),
                }
            }
            Key::Tab if commanding => {
                let found = self.matching();
                if let Some((name, _)) = found.get(self.palette) {
                    self.input = format!("/{}", name.split(' ').next().unwrap());
                }
            }
            Key::Tab => self.act(Do::Look, now),
            Key::Up if commanding => self.palette = self.palette.max(1) - 1,
            Key::Down if commanding => {
                self.palette = (self.palette + 1).min(self.matching().len().max(1) - 1)
            }
            Key::Left | Key::Wheel(-1) => {
                self.auto = false;
                self.go(self.at.max(1) - 1, now);
            }
            Key::Right | Key::Wheel(_) => {
                self.auto = false;
                self.go(self.at + 1, now);
            }
            Key::Up | Key::Home => {
                self.auto = false;
                self.go(0, now);
            }
            Key::Down | Key::End => {
                self.auto = false;
                self.go(self.game.plies.len(), now);
            }
            Key::Esc if !self.input.is_empty() => self.input.clear(),
            Key::Esc if self.picked.is_some() => self.picked = None,
            Key::Esc => self.menu(now),
            Key::Press(x, y) => {
                let Some(sq) = self.under(x, y) else { return };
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
            Key::Drag(x, y) => {
                if let Some(sq) = self.picked {
                    let p = self.place;
                    let at = |v: usize, from: usize, size: usize| {
                        (v as f32 + 0.5 - from as f32) / size as f32 - 0.5
                    };
                    let (x, y) = (at(x, p.x, p.w), at(y, p.y, p.h));
                    if self.drag.is_some() || self.under_shown(x, y) != Some(sq) {
                        self.drag = Some((sq, x.clamp(-0.5, 7.5), y.clamp(-0.5, 7.5)));
                    }
                }
            }
            Key::Release(x, y) => {
                if let Some((from, ..)) = self.drag.take() {
                    self.picked = None;
                    if let Some(to) = self.under(x, y).filter(|&to| to != from) {
                        if !self.try_move(from, to, false, now) {
                            self.say("That is not a legal move", now);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    fn under_shown(&self, x: f32, y: f32) -> Option<Square> {
        let (x, y) = ((x + 0.5).floor(), (y + 0.5).floor());
        ((0.0..8.0).contains(&x) && (0.0..8.0).contains(&y)).then(|| {
            let (f, r) = (x as u8, y as u8);
            if self.flip {
                Square::new(7 - f, r)
            } else {
                Square::new(f, 7 - r)
            }
        })
    }

    // ---- Time

    fn tick(&mut self, now: f64, passed: f64, canvas: &Canvas) {
        if self.motion.as_ref().is_some_and(|m| now >= m.start + m.time) {
            self.land(now);
        }
        for (piece, sq, from, born) in std::mem::take(&mut self.fresh) {
            let ((x, y), (fx, fy)) = (self.spot(sq), self.spot(from));
            self.dust.push(canvas.crumble(piece, x, y, [x - fx, y - fy], born));
        }
        self.dust.retain(|d| !d.done(now));
        if self.auto && now >= self.next {
            if self.at < self.game.plies.len() {
                self.go(self.at + 1, now);
                self.next = now + SPEEDS[if self.home { 2 } else { self.speed }];
                if self.home && self.at == self.game.plies.len() {
                    self.next = now + 3.0;
                }
            } else if self.home {
                self.go(0, now);
                self.next = now + 1.5;
            } else {
                self.auto = false;
            }
        }
        if self.home && self.letters.is_none() {
            self.letters = Some(canvas.letter(Word::Stardust, &[], now));
        }
        if self.ending.is_some_and(|t| now >= t) && self.motion.is_none() {
            self.ending = None;
            let from: Vec<_> = self
                .fallen()
                .iter()
                .map(|&(p, sq)| {
                    let (x, y) = self.spot(sq);
                    (p, x, y)
                })
                .collect();
            self.letters = Some(canvas.letter(self.closing(), &from, now));
        }
        let over = !self.game.result.is_empty() || self.game.plies.is_empty() || self.home;
        if let (Some((time, _)), false) = (&mut self.clock, over) {
            let us = self.game.boards.last().unwrap().stm;
            time[us.idx()] -= passed;
            if time[us.idx()] <= 0.0 {
                time[us.idx()] = 0.0;
                self.at = self.game.plies.len();
                self.end(if us == Color::White { "0-1" } else { "1-0" }, "on time", now);
            }
        }
        let goal = if self.letters.is_some() {
            if self.home {
                0.85
            } else {
                1.0
            }
        } else {
            0.0
        };
        self.dim += (goal - self.dim) * (1.0 - (-7.0 * passed as f32).exp());
        if (self.dim - goal).abs() < 0.005 {
            self.dim = goal;
        }
    }

    fn closing(&self) -> Word {
        match (self.game.reason.as_str(), self.game.result.as_str()) {
            ("by checkmate", _) => Word::Checkmate,
            ("by stalemate", _) => Word::Stalemate,
            (_, "1-0") => Word::White,
            (_, "0-1") => Word::Black,
            _ => Word::Draw,
        }
    }

    /// Whose kings turn to dust at the end.
    fn fallen(&self) -> Vec<(Piece, Square)> {
        let b = self.board();
        let kings = match self.game.result.as_str() {
            "1-0" => vec![Color::Black],
            "0-1" => vec![Color::White],
            _ => vec![Color::White, Color::Black],
        };
        kings.into_iter().map(|c| ((c, Kind::King), b.king(c))).collect()
    }

    /// Whether something on the board moves.
    fn busy(&self, now: f64) -> bool {
        self.motion.is_some()
            || !self.dust.is_empty()
            || !matches!(self.dim, 0.0 | 0.85 | 1.0)
            || self.letters.as_ref().is_some_and(|l| !l.done(now))
    }

    /// How long until the next frame is needed.
    fn wait(&self, now: f64, pictures: bool) -> f64 {
        let busy = self.busy(now);
        let mut wait: f64 = if busy { 1.0 / if pictures { 30.0 } else { 60.0 } } else { 0.4 };
        if self.auto {
            wait = wait.min(self.next - now);
        }
        if let Some(t) = self.ending {
            wait = wait.min(t - now);
        }
        if self.clock.is_some() && !self.home {
            wait = wait.min(0.1);
        }
        wait.max(0.002)
    }

    // ---- Drawing

    fn still(&self) -> Still {
        let base = self.motion.as_ref().map_or(self.at, |m| m.base);
        let b = match &self.motion {
            Some(_) => &self.game.boards[base.min(self.game.boards.len() - 1)],
            None => self.board(),
        };
        let mut pieces = [None; 64];
        for i in 0..64 {
            let sq = Square(i);
            pieces[self.shown(sq) as usize] = b.piece_at(sq);
        }
        let mut lift = |sq: Square| pieces[self.shown(sq) as usize] = None;
        if let Some(m) = &self.motion {
            // Forward, pieces leave where they stood; backward, they return to where they are
            // already shown.
            let back = m.base == self.at;
            m.moves.iter().for_each(|&(_, a, z)| lift(if back { z } else { a }));
        }
        if let Some((sq, ..)) = self.drag {
            lift(sq);
        }
        if !self.home && self.letters.is_some() {
            self.fallen().iter().for_each(|&(_, sq)| lift(sq));
        }
        let mut hot = Vec::new();
        if self.at > 0 && self.at <= self.game.plies.len() {
            let m = self.game.plies[self.at - 1].mv;
            hot.extend([(self.shown(m.from()), 0.28), (self.shown(m.to()), 0.42)]);
        }
        let mut dots = Vec::new();
        let board = self.board();
        if let Some(sq) = self.picked {
            hot.push((self.shown(sq), 0.6));
            for m in board.legal_moves().iter().filter(|m| m.from() == sq) {
                dots.push((self.target(*m), m.is_capture()));
            }
        } else if !self.input.is_empty() && !self.input.starts_with('/') {
            // As a move is typed, show the ones it could still be.
            dots.extend(
                self.fitting(&self.input).iter().map(|&m| (self.target(m), m.is_capture())),
            );
        }
        dots.sort();
        dots.dedup();
        let check = (board.in_check() && self.motion.is_none() && self.letters.is_none())
            .then(|| self.shown(board.king(board.stm)));
        Still { pieces, hot, dots, check, flip: self.flip }
    }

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

    fn target(&self, m: Move) -> u8 {
        let file = if m.to().file() > m.from().file() { 6 } else { 2 };
        self.shown(if m.is_castle() { Square::new(file, m.from().rank()) } else { m.to() })
    }

    fn movers(&self, now: f64) -> Vec<Mover> {
        let mut v = Vec::new();
        if let Some(m) = &self.motion {
            let u = ((now - m.start) / m.time).clamp(0.0, 1.0) as f32;
            let u = u * u * (3.0 - 2.0 * u);
            for &(piece, a, z) in &m.moves {
                let ((ax, ay), (zx, zy)) = (self.spot(a), self.spot(z));
                let (x, y) = (ax + (zx - ax) * u, ay + (zy - ay) * u);
                v.push(Mover { piece, x, y, lift: (std::f32::consts::PI * u).sin() });
            }
        }
        if let Some((sq, x, y)) = self.drag {
            if let Some(piece) = self.board().piece_at(sq) {
                v.push(Mover { piece, x, y, lift: 1.0 });
            }
        }
        v
    }

    fn draw(&mut self, t: &mut Term, canvas: &mut Canvas, now: f64) {
        let p = self.place;
        let look = &THEMES[self.theme];
        t.fill(0, 0, t.cols, t.rows, look.ground);
        let (still, movers) = (self.still(), self.movers(now));
        if t.pictures == Pictures::None && p.h < 4 {
            self.letters_board(t, &still, &movers, look);
        } else {
            canvas.draw(&still, &movers, &self.dust, self.letters.as_ref(), self.dim, now);
            t.board(canvas, p.x, p.y, p.w, p.h, self.busy(now));
        }
        for i in 0..8 {
            let (file, rank) = if self.flip { (7 - i, i + 1) } else { (i, 8 - i) };
            let name = (b'a' + file as u8) as char;
            let color = if self.home { look.faint } else { look.soft };
            t.put(p.x + i * p.w + p.w / 2, p.y + 8 * p.h, &name.to_string(), color, false, false);
            t.put(p.x - 2, p.y + i * p.h + p.h / 2, &rank.to_string(), color, false, false);
        }
        self.spots.clear();
        self.panel(t, look, now);
    }

    /// For small windows: the font's own chess pieces.
    fn letters_board(&self, t: &mut Term, still: &Still, movers: &[Mover], look: &Theme) {
        let p = self.place;
        let keep = 1.0 - 0.7 * self.dim;
        let mut pieces = still.pieces;
        for m in movers {
            let (x, y) = (m.x.round().clamp(0.0, 7.0), m.y.round().clamp(0.0, 7.0));
            pieces[(y * 8.0 + x) as usize] = Some(m.piece);
        }
        for (i, piece) in pieces.iter().enumerate() {
            let light = (i % 8 + i / 8) % 2 == 0;
            let mut bg = if light { look.light } else { look.dark };
            // Mid-dark squares, so that both white and black letters stand out.
            bg = mix(bg, [0; 3], if light { 0.32 } else { 0.18 });
            for &(_, k) in still.hot.iter().filter(|h| h.0 as usize == i) {
                bg = mix(bg, look.hot, k);
            }
            if still.check == Some(i as u8) {
                bg = mix(bg, [214, 52, 38], 0.7);
            }
            let dot = still.dots.iter().find(|d| d.0 as usize == i);
            if dot.is_some_and(|d| d.1) {
                bg = mix(bg, look.accent, 0.5);
            }
            bg = mix(look.ground, bg, keep);
            let (x, y) = (p.x + i % 8 * p.w, p.y + i / 8 * p.h);
            t.fill(x, y, p.w, p.h, bg);
            let (x, y) = (x + (p.w - 1) / 2, y + (p.h - 1) / 2);
            if let Some((c, k)) = piece {
                let ink = if *c == Color::White { look.white[1] } else { look.black[0] };
                let ch = ['♟', '♞', '♝', '♜', '♛', '♚'][k.idx()];
                t.put(x, y, &ch.to_string(), mix(look.ground, ink, keep.max(0.5)), true, false);
            } else if dot.is_some() {
                t.put(x, y, "•", mix(look.dark, [0; 3], 0.65), true, false);
            }
        }
    }

    fn panel(&mut self, t: &mut Term, look: &Theme, now: f64) {
        let p = self.place;
        let (x, w, top, bottom) = (p.panel, p.wide, p.y, p.y + 8 * p.h);
        let roomy = bottom - top >= 24;
        let gap = roomy as usize;
        let right = |t: &mut Term, y: usize, text: &str, color, bold| {
            t.put(x + w - text.chars().count().min(w), y, text, color, bold, false);
        };
        let rule = |t: &mut Term, y: usize| t.put(x, y, &"─".repeat(w), look.raised, false, false);
        t.put(x, top, "S T A R D U S T", look.ink, true, false);
        let corner = if self.home { "chess".into() } else { format!("{} look", look.name) };
        t.put(x + w - corner.chars().count(), top, &corner, look.faint, false, true);
        rule(t, top + 1);

        // From the bottom: hints, what is typed, and news.
        let last = bottom - 1;
        let hint = if self.help {
            "any key goes back"
        } else if self.list.is_some() {
            let back =
                !self.home || self.kept.is_some() || !self.list.as_ref().unwrap().title.is_empty();
            if back {
                "↑ ↓ choose   Enter go   Esc back"
            } else {
                "↑ ↓ choose   Enter go"
            }
        } else if self.input.starts_with('/') {
            "↑ ↓ choose   Enter run   Esc close"
        } else {
            "← → browse   Space play   / commands"
        };
        let hint: String = hint.chars().take(w).collect();
        t.put(x, last, &hint, look.faint, false, false);
        let mut foot = last - 1 - gap;
        let open = self.list.is_none() && !self.help;
        if open {
            t.fill(x, foot, w, 1, look.raised);
            t.put(x + 1, foot, "›", look.accent, true, false);
            let room = w - 5;
            let skip = self.input.chars().count().saturating_sub(room);
            let shown: String = self.input.chars().skip(skip).collect();
            if shown.is_empty() {
                t.put(x + 3, foot, "▏", look.accent, false, false);
                t.put(x + 4, foot, "type a move, or / for more", look.faint, false, true);
            } else {
                t.put(x + 3, foot, &shown, look.ink, false, false);
                t.put(x + 3 + shown.chars().count(), foot, "▏", look.accent, false, false);
            }
            foot -= 1 + gap;
        }
        if now < self.message.1 {
            let text: String = self.message.0.chars().take(w).collect();
            t.put(x, foot, &text, look.accent, false, true);
        } else if open {
            let (text, color) = self.news(look);
            t.put(x, foot, &text.chars().take(w).collect::<String>(), color, false, true);
        }
        let end = foot - gap; // the free part is from `y` up to here
        let mut y = top + 2 + gap;

        if self.help {
            for (key, what) in HELP.iter().take(end - y) {
                t.put(x, y, key, look.accent, false, false);
                t.put(x + 12, y, what, look.soft, false, false);
                y += 1;
            }
            return;
        }
        if let Some(l) = &self.list {
            if !l.title.is_empty() {
                t.put(x, y, l.title, look.soft, false, true);
                y += 1 + gap;
            }
            // Long notes go below their name if there is room, else each entry has one line.
            let two = l.title == "Watch a game" && end - y >= 2 * l.items.len();
            let step = if two {
                2 + (end - y >= 3 * l.items.len()) as usize
            } else {
                1 + (end - y >= 2 * l.items.len()) as usize
            };
            for (i, it) in l.items.iter().enumerate() {
                let y = y + i * step;
                if y + two as usize >= end {
                    break;
                }
                let (on, soon) = (i == l.at, it.act == Do::Soon);
                if on {
                    t.fill(x, y, w, 1 + two as usize, look.raised);
                    t.put(x, y, "▌", look.accent, false, false);
                }
                let color = match (on, soon) {
                    (_, true) => look.faint,
                    (true, _) => look.ink,
                    _ => look.soft,
                };
                t.put(x + 2, y, &it.name.chars().take(w - 2).collect::<String>(), color, on, false);
                let faint = if on { look.accent } else { look.faint };
                let used = it.name.chars().count() + 4;
                if two {
                    t.put(
                        x + 2,
                        y + 1,
                        &it.note.chars().take(w - 3).collect::<String>(),
                        faint,
                        false,
                        true,
                    );
                } else if used < w {
                    let note: String = it.note.chars().take(w - used).collect();
                    t.put(x + w - 1 - note.chars().count(), y, &note, faint, false, true);
                }
                for row in y..=y + two as usize {
                    self.spots.push((row, x, x + w, Spot::Item(i)));
                }
            }
            return;
        }

        // Players, the one at the top of the board first.
        let (upper, lower) =
            if self.flip { (Color::White, Color::Black) } else { (Color::Black, Color::White) };
        self.player(t, look, y, upper);
        self.player(t, look, end - 1, lower);
        y += 1 + gap;
        let mut end = end - 1 - gap;
        let scored = self.game.plies.iter().filter(|p| p.score.is_some()).count() > 1;
        if scored && end > y + 6 {
            let high = if roomy { 3 } else { 2 };
            end -= high;
            self.graph(t, look, end, high);
            end -= gap;
        }
        if self.input.starts_with('/') {
            let found = self.matching();
            let room = end - y;
            let first = (self.palette + 1).saturating_sub(room);
            for (row, (i, (name, what))) in
                found.iter().enumerate().skip(first).take(room).enumerate()
            {
                let (y, on) = (y + row, i == self.palette);
                if on {
                    t.fill(x, y, w, 1, look.raised);
                }
                let (word, rest) = name.split_once(' ').unwrap_or((name, ""));
                t.put(
                    x + 1,
                    y,
                    &format!("/{word}"),
                    if on { look.ink } else { look.soft },
                    on,
                    false,
                );
                t.put(x + 3 + word.len(), y, rest, look.faint, false, true);
                if 20 + what.len() < w + 7 {
                    right(t, y, what, if on { look.accent } else { look.faint }, false);
                }
                self.spots.push((y, x, x + w, Spot::Command(i)));
            }
            return;
        }
        // Moves, in the middle around the one shown.
        let first = self.game.boards[0];
        let shift = (first.stm == Color::Black) as usize;
        let rows = (self.game.plies.len() + shift).div_ceil(2);
        let room = end - y;
        let here = (self.at.max(1) - 1 + shift) / 2;
        let from = here.saturating_sub(room / 2).min(rows.saturating_sub(room));
        for row in from..rows.min(from + room) {
            let y = y + row - from;
            let number = format!("{:>3}", first.fullmove as usize + row);
            t.put(x, y, &number, look.faint, false, false);
            for side in 0..2 {
                let Some(i) = (row * 2 + side).checked_sub(shift) else {
                    t.put(x + 6, y, "…", look.faint, false, false);
                    continue;
                };
                let Some(ply) = self.game.plies.get(i) else { continue };
                let (cx, on) = (x + 5 + side * 12, i + 1 == self.at);
                if on {
                    t.fill(cx, y, 10, 1, look.raised);
                }
                let color = match i + 1 {
                    _ if on => look.accent,
                    n if n < self.at => look.ink,
                    _ => look.soft,
                };
                t.put(cx + 1, y, &ply.san, color, on, false);
                self.spots.push((y, cx, cx + 10, Spot::Ply(i + 1)));
            }
        }
        if rows == 0 {
            let first = "No moves yet. Take a piece with the";
            t.put(x, y, first, look.faint, false, false);
            t.put(x, y + 1, "mouse, or type one such as e4.", look.faint, false, false);
        }
    }

    fn news(&self, look: &Theme) -> (String, super::theme::Rgb) {
        let g = &self.game;
        let last = self.at == g.plies.len();
        if last && !g.result.is_empty() {
            let result = g.result.replace("1/2", "½").replace('-', "–");
            let dot = if g.reason.is_empty() { "" } else { ", " };
            return (format!("{result}{dot}{}", g.reason), look.accent);
        }
        let b = self.board();
        if b.in_check() {
            return ("Check".into(), look.accent);
        }
        match g.opening(self.at) {
            "" => {
                let side = if b.stm == Color::White { "White" } else { "Black" };
                (format!("{side} to move"), look.soft)
            }
            name => (name.into(), look.soft),
        }
    }

    fn player(&self, t: &mut Term, look: &Theme, y: usize, side: Color) {
        let (x, w, b) = (self.place.panel, self.place.wide, self.board());
        let turn = b.stm == side && self.game.result.is_empty();
        let name = if side == Color::White { &self.game.white } else { &self.game.black };
        let name: String = name.chars().take(w - 14).collect();
        let disc = if side == Color::White {
            look.white[1]
        } else {
            mix(look.black[1], look.ground, 0.55)
        };
        t.put(x, y, "●", disc, false, false);
        t.put(x + 2, y, &name, if turn { look.ink } else { look.soft }, turn, false);
        let mut free = w;
        if let Some((time, _)) = self.clock {
            let left = time[side.idx()];
            let text = if left < 20.0 {
                format!("{left:.1}")
            } else {
                format!("{}:{:02}", left.ceil() as u64 / 60, left.ceil() as u64 % 60)
            };
            free -= text.len() + 2;
            let color = match (turn, left < 20.0) {
                (true, true) => [232, 92, 70],
                (true, false) => look.ink,
                _ => look.soft,
            };
            t.put(x + w - text.len(), y, &text, color, turn, false);
        }
        // What this side has taken, and by how much it leads.
        let start = &self.game.boards[0];
        let left = |b: &Board, c: Color, k: Kind| b.bb(c, k).count_ones() as i32;
        let them = if side == Color::White { Color::Black } else { Color::White };
        let mut taken = String::new();
        let mut lead = 0;
        for (k, worth) in Kind::ALL.into_iter().zip([1, 3, 3, 5, 9, 0]).rev() {
            let gone = (left(start, them, k) - left(b, them, k)).max(0) as usize;
            taken.extend(std::iter::repeat_n(['♟', '♞', '♝', '♜', '♛', '♚'][k.idx()], gone));
            lead += worth * (left(b, side, k) - left(b, them, k));
        }
        if lead > 0 {
            taken += &format!(" +{lead}");
        }
        let room = free.saturating_sub(name.chars().count() + 4);
        let skip = taken.chars().count().saturating_sub(room);
        let taken: String = taken.chars().skip(skip).collect();
        t.put(x + free - taken.chars().count(), y, &taken, look.soft, false, false);
    }

    /// White's share of the chances through the game, from the scores in its file.
    fn graph(&self, t: &mut Term, look: &Theme, y: usize, high: usize) {
        const BARS: [char; 9] = [' ', '▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
        let (x, w, n) = (self.place.panel, self.place.wide - 7, self.game.plies.len());
        t.fill(x, y, w, high, mix(look.ground, look.raised, 0.6));
        for i in 0..w {
            let ply = i * (n - 1) / (w - 1).max(1);
            let Some(score) = self.game.plies[..=ply].iter().rev().find_map(|p| p.score) else {
                continue;
            };
            let level = (0.5 + 0.5 * (score / 5.0).tanh()) * (high * 8) as f32;
            let done = ply < self.at;
            let color = if done { look.ink } else { mix(look.ground, look.faint, 0.55) };
            for row in 0..high {
                let part = (level - (row * 8) as f32).round().clamp(0.0, 8.0) as usize;
                t.put(x + i, y + high - 1 - row, &BARS[part].to_string(), color, false, false);
            }
        }
        if let Some(v) = self.game.plies[..self.at].iter().rev().find_map(|p| p.score) {
            let text = if v.abs() > 100.0 { "won".into() } else { format!("{v:+.1}") };
            let at = x + self.place.wide - text.chars().count();
            t.put(at, y + high / 2, &text, look.accent, true, false);
        }
    }
}

/// Runs until the person quits. `look` is "blocks", "iterm", "kitty", or "" to find out.
pub fn run(look: &str, theme: &str, file: &str, fen: &str) -> Result<(), String> {
    let pictures = match look {
        "" => None,
        "blocks" => Some(Pictures::None),
        "iterm" => Some(Pictures::Iterm),
        "kitty" => Some(Pictures::Kitty),
        _ => return Err("--look is blocks, iterm or kitty".into()),
    };
    let names = THEMES.map(|t| t.name);
    let theme = match names.iter().position(|n| *n == theme) {
        None if !theme.is_empty() => return Err(format!("--theme is one of {}", names.join(", "))),
        found => found.unwrap_or(0),
    };
    let mut app = App::new(theme);
    if !file.is_empty() {
        let bytes = std::fs::read(file).map_err(|e| format!("{file}: {e}"))?;
        app.start(Record::from_pgn(&String::from_utf8_lossy(&bytes))?, true, 0.0);
    } else if !fen.is_empty() {
        app.start(Record::new(Board::from_fen(fen)?), false, 0.0);
    } else {
        app.menu(0.0);
    }
    let mut t = Term::open(pictures)?;
    let clock = Instant::now();
    let mut canvas: Option<(Canvas, usize, usize)> = None;
    let mut before = 0.0;
    let mut first = true;
    while !app.quit {
        let now = clock.elapsed().as_secs_f64();
        let pictures = t.pictures != Pictures::None;
        if t.measure() || first {
            first = false;
            canvas = None;
            t.clear(THEMES[app.theme].ground);
            app.place = layout(t.cols, t.rows, t.cell, pictures).unwrap_or_default();
        }
        let p = app.place;
        if p.w == 0 {
            let ground = THEMES[app.theme].ground;
            t.fill(0, 0, t.cols, t.rows, ground);
            let text = "Please make this window bigger: 78 by 18 at least";
            t.put(1, t.rows / 2, text, THEMES[app.theme].ink, false, false);
            t.flush();
            app.quit = t.read(Duration::from_millis(300)).contains(&Key::Quit);
            continue;
        }
        // Dust that is in the air keeps its place when only the colours change.
        if canvas.as_ref().is_none_or(|c| (c.1, c.2) != (app.theme, p.h)) {
            let (s, cell) = if pictures { (112, (2, 2)) } else { (16 * p.h, (4, 8)) };
            canvas = Some((Canvas::new(s, cell, &THEMES[app.theme]), app.theme, p.h));
        }
        let board = &mut canvas.as_mut().unwrap().0;
        app.tick(now, now - before, board);
        before = now;
        app.draw(&mut t, board, now);
        if let Some(text) = app.copied.take() {
            t.copy(&text);
        }
        t.flush();
        let spent = clock.elapsed().as_secs_f64() - now;
        let wait = if t.rough() { 0.02 } else { app.wait(now, pictures) };
        let wait = (wait - spent).max(0.001);
        for key in t.read(Duration::from_secs_f64(wait)) {
            app.key(key, clock.elapsed().as_secs_f64());
        }
    }
    Ok(())
}
