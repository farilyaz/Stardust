//! Matches against other engines: a UCI client, a referee and the live match
//! shown on the website.
use crate::board::{Board, START_FEN};
use crate::eval::Evaluator;
use crate::game;
use crate::search::{mate_in, Limits, Searcher, DEFAULT_MOVE_OVERHEAD_MS};
use crate::selfplay::{book_opening, Tally};
use crate::types::*;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Another engine, running as its own process.
pub struct UciEngine {
    child: Child,
    input: ChildStdin,
    lines: Receiver<String>,
    name: String,
}

impl UciEngine {
    pub fn start(path: &Path, options: &[(String, String)]) -> Result<Self, String> {
        let mut child = Command::new(path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("{}: {e}", path.display()))?;
        let input = child.stdin.take().expect("stdin is piped");
        let output = child.stdout.take().expect("stdout is piped");
        let (tx, lines) = channel();
        std::thread::spawn(move || {
            for line in BufReader::new(output).lines().map_while(Result::ok) {
                if tx.send(line).is_err() {
                    break;
                }
            }
        });
        let name = path.file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned());
        let mut e = UciEngine { child, input, lines, name };
        let patience = Duration::from_secs(20);
        e.send("uci")?;
        e.wait_for("uciok", patience)?;
        for (name, value) in options {
            e.send(&format!("setoption name {name} value {value}"))?;
        }
        e.send("isready")?;
        // A network that failed to load must not pass for another one.
        let replies = e.wait_for("readyok", patience)?;
        let failed = replies.iter().find(|l| {
            let l = l.to_lowercase();
            l.contains("string error") || l.contains("no such option")
        });
        match failed {
            Some(line) => Err(format!("{}: {line}", path.display())),
            None => Ok(e),
        }
    }

    fn send(&mut self, line: &str) -> Result<(), String> {
        writeln!(self.input, "{line}")
            .and_then(|_| self.input.flush())
            .map_err(|_| "engine has stopped".to_string())
    }

    /// Returns all lines up to and including the one starting with `word`.
    fn wait_for(&mut self, word: &str, patience: Duration) -> Result<Vec<String>, String> {
        let deadline = Instant::now() + patience;
        let mut seen = Vec::new();
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            let line = self.lines.recv_timeout(left).map_err(|e| match e {
                RecvTimeoutError::Timeout => format!("no {word} in time"),
                RecvTimeoutError::Disconnected => "engine has stopped".to_string(),
            })?;
            let found = line.split_whitespace().next() == Some(word);
            seen.push(line);
            if found {
                return Ok(seen);
            }
        }
    }

    fn best(&mut self, g: &Record, limit: Limit) -> Result<(Move, Option<Score>), String> {
        let moves: Vec<String> = g.moves.iter().map(|m| m.uci(g.board.chess960)).collect();
        self.send(&format!("position fen {} moves {}", g.start.fen(), moves.join(" ")))?;
        self.send(&match limit {
            Limit::Time(ms) => format!("go movetime {ms}"),
            Limit::Nodes(n) => format!("go nodes {n}"),
            Limit::Clock(_, inc, per) => {
                let [w, b] = g.clocks;
                let to_go = g.moves_to_go(per).map_or(String::new(), |n| format!(" movestogo {n}"));
                format!("go wtime {w} btime {b} winc {inc} binc {inc}{to_go}")
            }
        })?;
        let wait = match limit {
            Limit::Time(ms) => Duration::from_millis(ms + 5000),
            Limit::Nodes(_) => Duration::from_secs(120),
            Limit::Clock(..) => Duration::from_millis(g.clocks[g.board.stm.idx()] + 5000),
        };
        let lines = self.wait_for("bestmove", wait)?;
        let uci = lines.last().and_then(|l| l.split_whitespace().nth(1)).unwrap_or("");
        let m = g.board.parse_uci(uci).ok_or(format!("illegal move {uci}"))?;
        // STARDUST_SEARCH_LOG=file keeps each engine's last search report per move.
        if let Ok(path) = std::env::var("STARDUST_SEARCH_LOG") {
            if let Some(info) =
                lines.iter().rev().find(|l| l.contains(" depth ") && l.contains(" nodes "))
            {
                if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path)
                {
                    let _ = writeln!(f, "{}\t{info}", self.name);
                }
            }
        }
        Ok((m, lines.iter().rev().find_map(|l| parse_score(l))))
    }

    fn new_game(&mut self) -> Result<(), String> {
        self.send("ucinewgame")?;
        self.send("isready")?;
        self.wait_for("readyok", Duration::from_secs(20)).map(|_| ())
    }
}

impl Drop for UciEngine {
    fn drop(&mut self) {
        let _ = self.send("quit");
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// From the side to move.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Score {
    Cp(i32),
    Mate(i32),
}

impl Score {
    fn from_search(score: i32) -> Self {
        mate_in(score).map_or(Score::Cp(score), Score::Mate)
    }
    fn cp(self) -> i32 {
        match self {
            Score::Cp(c) => c,
            Score::Mate(n) => 10_000 * n.signum(),
        }
    }
    fn for_side(self, c: Color) -> Self {
        match (self, c) {
            (s, Color::White) => s,
            (Score::Cp(x), _) => Score::Cp(-x),
            (Score::Mate(x), _) => Score::Mate(-x),
        }
    }
}

fn parse_score(line: &str) -> Option<Score> {
    let mut words = line.split_whitespace().skip_while(|w| *w != "score").skip(1);
    match (words.next()?, words.next()?.parse().ok()?) {
        ("cp", x) => Some(Score::Cp(x)),
        ("mate", x) => Some(Score::Mate(x)),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Limit {
    Time(u64),
    Nodes(u64),
    /// A clock for each side: starting time and increment in milliseconds, and after how
    /// many moves the starting time is added again (0: never). CCRL plays 40 moves in 15 minutes.
    Clock(u64, u64, u64),
}

impl Limit {
    /// Reads seconds plus increment, such as `60+0.6`, or moves in a time, such as `40/900`.
    pub fn parse_clock(text: &str) -> Result<Self, String> {
        let bad = || format!("bad time control: {text}");
        let (per, rest) = text.split_once('/').unwrap_or(("0", text));
        let (base, inc) = rest.split_once('+').unwrap_or((rest, "0"));
        let ms = |x: &str| x.parse::<f64>().map(|s| (s * 1000.0) as u64).map_err(|_| bad());
        let per = per.parse().map_err(|_| bad())?;
        if text.contains('/') && per == 0 {
            return Err(bad());
        }
        Ok(Limit::Clock(ms(base)?, ms(inc)?, per))
    }
}

pub enum Player {
    Internal(Box<Searcher>),
    External(UciEngine),
}

impl Player {
    fn best(&mut self, g: &Record, limit: Limit) -> Result<(Move, Option<Score>), String> {
        match self {
            Player::External(e) => e.best(g, limit),
            Player::Internal(s) => {
                let limits = match limit {
                    // The whole budget, as the other engine will use it all too.
                    Limit::Time(ms) => Limits {
                        hard: Some(Duration::from_millis(ms.saturating_sub(5).max(1))),
                        ..Default::default()
                    },
                    Limit::Nodes(n) => Limits { nodes: Some(n), ..Default::default() },
                    Limit::Clock(_, inc, per) => Limits::clock(
                        g.clocks[g.board.stm.idx()],
                        inc,
                        g.moves_to_go(per),
                        DEFAULT_MOVE_OVERHEAD_MS,
                    ),
                };
                let r = s.search(&g.board, &g.keys, limits, |_| {});
                Ok((r.best, Some(Score::from_search(r.score))))
            }
        }
    }
    fn new_game(&mut self) -> Result<(), String> {
        match self {
            Player::External(e) => e.new_game(),
            Player::Internal(s) => {
                s.clear();
                Ok(())
            }
        }
    }
}

/// A game in progress.
struct Record {
    start: Board,
    board: Board,
    keys: Vec<u64>,
    moves: Vec<Move>,
    /// Time left for White and Black, in milliseconds, in clock games.
    clocks: [u64; 2],
}

impl Record {
    /// Moves the side to move must still make before its clock gets the starting time again.
    fn moves_to_go(&self, per: u64) -> Option<u64> {
        (per > 0).then(|| per - (self.moves.len() / 2) as u64 % per)
    }
}

/// Plays one game, white first in `players`. Returns White's result and why,
/// or None if `on_move` stopped it. A crash, an illegal move or no answer is an error,
/// with the side at fault.
fn play(
    start: Board,
    players: [&mut Player; 2],
    limit: Limit,
    adjudicate: bool,
    mut on_move: impl FnMut(Move, Option<Score>) -> bool,
) -> Result<Option<(f32, &'static str)>, (Color, String)> {
    let base = if let Limit::Clock(base, ..) = limit { base } else { 0 };
    let mut g =
        Record { start, board: start, keys: Vec::new(), moves: Vec::new(), clocks: [base; 2] };
    let mut decisive = 0;
    loop {
        match game::status(&g.board, &g.keys) {
            "playing" if g.moves.len() < 500 => {}
            "playing" => return Ok(Some((0.5, "move limit"))),
            "checkmate" => {
                let white_won = g.board.stm == Color::Black;
                return Ok(Some((f32::from(white_won), "checkmate")));
            }
            why => return Ok(Some((0.5, why))),
        }
        let side = g.board.stm;
        let started = Instant::now();
        let (m, score) = players[side.idx()].best(&g, limit).map_err(|e| (side, e))?;
        if let Limit::Clock(base, inc, per) = limit {
            let refill = if g.moves_to_go(per) == Some(1) { base } else { 0 };
            let used = started.elapsed().as_millis() as u64;
            let left = &mut g.clocks[side.idx()];
            // A little slack for the time it takes to pass messages.
            if used > *left + 10 {
                return Ok(Some((f32::from(side == Color::Black), "time forfeit")));
            }
            *left = left.saturating_sub(used) + inc + refill;
        }
        let score = score.map(|s| s.for_side(side));
        // Both sides must agree for several moves before the game is called.
        decisive = match score.map_or(0, Score::cp) {
            s if s > 1200 => 1.max(decisive + 1),
            s if s < -1200 => (-1).min(decisive - 1),
            _ => 0,
        };
        if adjudicate && i32::abs(decisive) >= 8 {
            return Ok(Some((if decisive > 0 { 1.0 } else { 0.0 }, "adjudication")));
        }
        g.keys.push(g.board.hash);
        g.board.make_move(m);
        g.moves.push(m);
        if !on_move(m, score) {
            return Ok(None);
        }
    }
}

/// How to start an engine: a program and its UCI options.
#[derive(Clone)]
pub struct Spec {
    pub path: PathBuf,
    pub options: Vec<(String, String)>,
}

impl Spec {
    /// Options look like `Threads=1,UCI_Elo=2000`.
    pub fn parse(path: &str, options: &str) -> Self {
        let pairs = options.split(',').filter_map(|o| o.split_once('='));
        Spec {
            path: path.into(),
            options: pairs.map(|(k, v)| (k.trim().into(), v.trim().into())).collect(),
        }
    }
}

pub struct VersusOptions {
    pub pairs: usize,
    pub limit: Limit,
    pub threads: usize,
    pub seed: u64,
    /// Openings to play in turn instead of the built-in book.
    pub book: Option<Vec<Board>>,
    pub elo0: f64,
    pub elo1: f64,
    /// Appends every finished game here as PGN, with each engine's score.
    pub pgn: Option<String>,
}

fn spec_name(s: &Spec) -> String {
    let file = s.path.file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned());
    let shown: Vec<String> = s
        .options
        .iter()
        .filter(|(k, _)| !k.ends_with("File") && k != "Hash")
        .map(|(k, v)| format!("{k}={v}"))
        .collect();
    if shown.is_empty() {
        file
    } else {
        format!("{file} ({})", shown.join(", "))
    }
}

/// One game as PGN. `scores` are White's view, in centipawns.
fn pgn(
    names: [&str; 2],
    start: &Board,
    moves: &[(Move, Option<Score>)],
    white: f32,
    reason: &str,
    limit: Limit,
) -> String {
    let result = match white {
        w if w > 0.75 => "1-0",
        w if w < 0.25 => "0-1",
        _ => "1/2-1/2",
    };
    let tc = match limit {
        Limit::Clock(base, inc, per) => {
            let per = if per > 0 { format!("{per}/") } else { String::new() };
            let inc = if inc > 0 { format!("+{}", inc as f64 / 1000.0) } else { String::new() };
            format!("{per}{}{inc}", base as f64 / 1000.0)
        }
        Limit::Time(ms) => format!("{}/move", ms as f64 / 1000.0),
        Limit::Nodes(n) => format!("{n} nodes"),
    };
    let mut out = format!(
        "[Event \"Stardust versus\"]\n[White \"{}\"]\n[Black \"{}\"]\n[Result \"{result}\"]\n\
         [TimeControl \"{tc}\"]\n[Termination \"{reason}\"]\n[SetUp \"1\"]\n[FEN \"{}\"]\n\n",
        names[0],
        names[1],
        start.fen()
    );
    let mut board = *start;
    for (i, &(m, score)) in moves.iter().enumerate() {
        if board.stm == Color::White {
            out += &format!("{}. ", board.fullmove);
        } else if i == 0 {
            out += &format!("{}... ", board.fullmove);
        }
        out += &game::san(&board, m);
        if let Some(s) = score {
            out += &match s {
                Score::Cp(c) => format!(" {{{:+.2}}}", c as f64 / 100.0),
                Score::Mate(n) => format!(" {{#{n}}}"),
            };
        }
        out.push(' ');
        board.make_move(m);
    }
    out + result + "\n\n"
}

/// A program that fails this often is broken, and the match stops.
const MAX_FAULTS: usize = 10;

/// Paired games between two programs until SPRT decides or pairs run out.
pub fn versus(a: &Spec, b: &Spec, o: &VersusOptions) -> Result<Tally, String> {
    // With fixed nodes an opening always gives the same game, so repeats would only make
    // the error margin look smaller than it is.
    let openings = o.book.as_ref().map_or(crate::selfplay::book_len(), Vec::len);
    if matches!(o.limit, Limit::Nodes(_)) {
        crate::selfplay::enough_openings(o.pairs, openings)?;
    }
    let (next, done) = (AtomicUsize::new(0), AtomicBool::new(false));
    let tally = Mutex::new(Tally::default());
    // Games lost by a crash, an illegal move or no answer, for each program.
    let faults = Mutex::new([0usize; 2]);
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..o.threads as u64)
            .map(|_| {
                let (next, done, tally, faults) = (&next, &done, &tally, &faults);
                scope.spawn(move || -> Result<(), String> {
                    let mut pa = Player::External(UciEngine::start(&a.path, &a.options)?);
                    let mut pb = Player::External(UciEngine::start(&b.path, &b.options)?);
                    while !done.load(Ordering::Relaxed) {
                        let pair = next.fetch_add(1, Ordering::Relaxed);
                        if pair >= o.pairs {
                            break;
                        }
                        let n = pair + o.seed as usize;
                        let opening = match &o.book {
                            Some(book) => book[n % book.len()],
                            None => book_opening(n),
                        };
                        let mut results = [0.0; 2];
                        for (r, a_white) in results.iter_mut().zip([true, false]) {
                            pa.new_game()?;
                            pb.new_game()?;
                            let players =
                                if a_white { [&mut pa, &mut pb] } else { [&mut pb, &mut pa] };
                            let mut moves = Vec::new();
                            let played = play(opening, players, o.limit, true, |m, score| {
                                moves.push((m, score));
                                true
                            });
                            let (white, reason) = match played {
                                Ok(end) => end.expect("nothing stops the game"),
                                // The program at fault loses this game and is started afresh;
                                // the match and its results go on, unless it keeps failing.
                                Err((side, why)) => {
                                    let first = (side == Color::White) == a_white;
                                    let spec = if first { a } else { b };
                                    let n = {
                                        let mut f = faults.lock().unwrap();
                                        f[!first as usize] += 1;
                                        f[!first as usize]
                                    };
                                    eprintln!("\n{} loses a game: {why}", spec_name(spec));
                                    if n >= MAX_FAULTS {
                                        return Err(format!(
                                            "{} failed {n} times",
                                            spec_name(spec)
                                        ));
                                    }
                                    let fresh = UciEngine::start(&spec.path, &spec.options)?;
                                    *(if first { &mut pa } else { &mut pb }) =
                                        Player::External(fresh);
                                    (f32::from(side == Color::Black), "engine failed")
                                }
                            };
                            if let Some(path) = &o.pgn {
                                let (na, nb) = (spec_name(a), spec_name(b));
                                let names = if a_white { [&na, &nb] } else { [&nb, &na] };
                                let text = pgn(
                                    names.map(|s| s.as_str()),
                                    &opening,
                                    &moves,
                                    white,
                                    reason,
                                    o.limit,
                                );
                                let file = std::fs::OpenOptions::new()
                                    .create(true)
                                    .append(true)
                                    .open(path);
                                file.and_then(|mut f| f.write_all(text.as_bytes()))
                                    .map_err(|e| format!("{path}: {e}"))?;
                            }
                            *r = if a_white { white } else { 1.0 - white };
                        }
                        let mut t = tally.lock().unwrap();
                        if done.load(Ordering::Relaxed) {
                            break; // the verdict is already in
                        }
                        t.add(results);
                        let (elo, err) = t.elo();
                        let llr = t.llr(o.elo0, o.elo1);
                        eprint!(
                            "\r+{} ={} -{}  elo {elo:.1} +/- {err:.1}  llr {llr:.2}   ",
                            t.wins, t.draws, t.losses
                        );
                        if llr.abs() >= (0.95f64 / 0.05).ln() {
                            done.store(true, Ordering::Relaxed);
                        }
                    }
                    Ok(())
                })
            })
            .collect();
        // Every thread finishes before one that failed ends the match, so nothing is lost.
        let ends: Vec<_> =
            workers.into_iter().map(|w| w.join().expect("worker panicked")).collect();
        ends.into_iter().collect::<Result<(), String>>()
    })?;
    eprintln!();
    for (spec, n) in [a, b].into_iter().zip(*faults.lock().unwrap()).filter(|(_, n)| *n > 0) {
        println!("{}: {n} games lost by a crash, an illegal move or no answer", spec_name(spec));
    }
    let t = *tally.lock().unwrap();
    Ok(t)
}

// ---- The website's arena ----

/// An opponent the website may choose. Visitors never supply a path.
#[derive(Clone)]
pub struct Opponent {
    pub id: String,
    pub name: String,
    pub note: String,
    /// CCRL 40/15 rating on one CPU, when there is one.
    pub rating: Option<u32>,
    /// None is Stardust's own first version, with the hand-written evaluation.
    pub spec: Option<Spec>,
}

fn find_program(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH").unwrap_or_default();
    std::env::split_paths(&path)
        .chain(["/opt/homebrew/bin", "/usr/local/bin", "/usr/games"].map(PathBuf::from))
        .map(|dir| dir.join(name))
        .find(|p| p.is_file())
}

/// Engines found on this computer, plus any given on the command line.
pub fn find_opponents(extra: &[String]) -> Vec<Opponent> {
    // The strongest engines, at full strength. Ratings are CCRL 40/15 on one
    // CPU (list of 14 December 2026), as the Arena gives every engine one thread.
    let known = [
        ("stockfish", "Stockfish", Some(3628), "Stockfish 19, the strongest engine in the world"),
        ("reckless", "Reckless", Some(3621), "Reckless 0.9.0"),
        ("plentychess", "PlentyChess", Some(3617), "PlentyChess 8.0.0"),
        ("viridithas", "Viridithas", Some(3610), "Viridithas 20.0.0"),
        ("stormphrax", "Stormphrax", Some(3607), "Stormphrax 8.0.0"),
        ("obsidian", "Obsidian", Some(3605), "Obsidian 16.0"),
        ("berserk", "Berserk", Some(3601), "Berserk 14"),
        ("lc0", "Leela", Some(3323), "Leela Chess Zero (Lc0) on the CPU; rating of Lc0 0.28.2, its newest one-CPU CCRL entry"),
    ];
    let mut list = Vec::new();
    for (id, name, rating, note) in known {
        if let Some(path) = find_program(id) {
            list.push(Opponent {
                id: id.into(),
                name: name.into(),
                note: note.into(),
                rating,
                spec: Some(Spec { path, options: vec![("Threads".into(), "1".into())] }),
            });
        }
    }
    // The benchmark Stardust beats: Stockfish held to 3190 on its own scale.
    if let Some(path) = find_program("stockfish") {
        let at = list.iter().position(|o| o.id == "stockfish").map_or(0, |i| i + 1);
        list.insert(at, Opponent {
            id: "stockfish-3190".into(),
            name: "Stockfish".into(),
            note: "Stockfish 19 limited to 3190 on its own Elo scale, the level Stardust beat by +134".into(),
            rating: Some(3190),
            spec: Some(Spec {
                path,
                options: vec![
                    ("Threads".into(), "1".into()),
                    ("UCI_LimitStrength".into(), "true".into()),
                    ("UCI_Elo".into(), "3190".into()),
                ],
            }),
        });
    }
    for (i, p) in extra.iter().enumerate() {
        let path = PathBuf::from(p);
        let name = path.file_stem().map_or("Engine".into(), |s| s.to_string_lossy().into_owned());
        list.push(Opponent {
            id: format!("extra-{i}"),
            name,
            note: "Added on the command line".into(),
            rating: None,
            spec: Some(Spec { path, options: Vec::new() }),
        });
    }
    list
}

#[derive(Clone, Default)]
struct Finished {
    start: String,
    moves: Vec<String>,
    stardust_white: bool,
    /// Points for Stardust.
    points: f32,
    reason: String,
}

#[derive(Default)]
struct Live {
    running: bool,
    opponent: String,
    ms: u64,
    total: usize,
    start: String,
    moves: Vec<String>,
    scores: Vec<Option<Score>>,
    stardust_white: bool,
    games: Vec<Finished>,
    error: Option<String>,
}

#[derive(Clone)]
pub struct Arena {
    live: Arc<Mutex<Live>>,
    cancel: Arc<AtomicBool>,
    pub opponents: Arc<Vec<Opponent>>,
    template: Arc<dyn Fn() -> Searcher + Send + Sync>,
}

impl Arena {
    pub fn new(
        opponents: Vec<Opponent>,
        template: impl Fn() -> Searcher + Send + Sync + 'static,
    ) -> Self {
        Arena {
            live: Arc::new(Mutex::new(Live {
                start: START_FEN.into(),
                stardust_white: true,
                ..Default::default()
            })),
            cancel: Arc::default(),
            opponents: Arc::new(opponents),
            template: Arc::new(template),
        }
    }

    /// `body` holds the opponent's id, milliseconds per move and game count.
    pub fn start(&self, body: &str) -> Result<(), String> {
        let words: Vec<&str> = body.split_whitespace().collect();
        let [id, ms, games] = words[..] else { return Err("expected: opponent ms games".into()) };
        let opponent =
            self.opponents.iter().find(|o| o.id == id).ok_or("unknown opponent")?.clone();
        let ms: u64 = ms.parse().map_err(|_| "bad time")?;
        let games: usize = games.parse().map_err(|_| "bad game count")?;
        let (ms, games) = (ms.clamp(50, 60_000), games.clamp(1, 100));
        {
            let mut l = self.live.lock().unwrap();
            if l.running {
                return Err("a match is already running".into());
            }
            *l = Live {
                running: true,
                opponent: opponent.id.clone(),
                ms,
                total: games,
                start: START_FEN.into(),
                stardust_white: true,
                ..Default::default()
            };
        }
        self.cancel.store(false, Ordering::Relaxed);
        let arena = self.clone();
        std::thread::spawn(move || {
            let result = arena.run(&opponent, ms, games);
            let mut l = arena.live.lock().unwrap();
            l.running = false;
            l.error = result.err();
        });
        Ok(())
    }

    pub fn stop(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }

    fn run(&self, opponent: &Opponent, ms: u64, games: usize) -> Result<(), String> {
        let mut us = Player::Internal(Box::new((self.template)()));
        let mut them = match &opponent.spec {
            Some(spec) => Player::External(UciEngine::start(&spec.path, &spec.options)?),
            None => Player::Internal(Box::new(Searcher::new(64, Evaluator::Classic))),
        };
        let seed = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(1, |d| d.as_nanos() as u64);
        let mut opening = Board::startpos();
        for n in 0..games {
            let white = n % 2 == 0;
            // Each opening is played once with either colour.
            if white {
                opening = book_opening(seed as usize % 1000 + n / 2);
            }
            us.new_game()?;
            them.new_game()?;
            {
                let mut l = self.live.lock().unwrap();
                l.start = opening.fen();
                l.moves.clear();
                l.scores.clear();
                l.stardust_white = white;
            }
            let players = if white { [&mut us, &mut them] } else { [&mut them, &mut us] };
            let outcome = play(opening, players, Limit::Time(ms), false, |m, score| {
                let mut l = self.live.lock().unwrap();
                l.moves.push(m.uci(false));
                l.scores.push(score);
                !self.cancel.load(Ordering::Relaxed)
            })
            .map_err(|(_, why)| why)?;
            let Some((result, reason)) = outcome else { return Ok(()) };
            let mut l = self.live.lock().unwrap();
            let done = Finished {
                start: l.start.clone(),
                moves: l.moves.clone(),
                stardust_white: white,
                points: if white { result } else { 1.0 - result },
                reason: reason.into(),
            };
            l.games.push(done);
            drop(l);
            if self.cancel.load(Ordering::Relaxed) {
                return Ok(());
            }
            // Time to see the final position.
            std::thread::sleep(Duration::from_millis(2500));
        }
        Ok(())
    }

    /// The live match as JSON. Engine names come from this computer.
    pub fn state(&self) -> String {
        use crate::play::quote;
        let l = self.live.lock().unwrap();
        let score = |s: &Option<Score>| match s {
            Some(Score::Cp(c)) => format!("{{\"score\":{c},\"mate\":null}}"),
            Some(Score::Mate(m)) => format!("{{\"score\":0,\"mate\":{m}}}"),
            None => "null".into(),
        };
        let game = |g: &Finished| {
            format!(
                "{{\"start\":{},\"moves\":{},\"white\":{},\"points\":{},\"reason\":{}}}",
                quote(&g.start),
                quote(&g.moves.join(" ")),
                g.stardust_white,
                g.points,
                quote(&g.reason)
            )
        };
        let opponents: Vec<String> = self
            .opponents
            .iter()
            .map(|o| {
                let (id, name, note) = (quote(&o.id), quote(&o.name), quote(&o.note));
                let rating = o.rating.map_or("null".into(), |r| r.to_string());
                format!("{{\"id\":{id},\"name\":{name},\"note\":{note},\"rating\":{rating}}}")
            })
            .collect();
        format!(
            "{{\"running\":{},\"opponent\":{},\"ms\":{},\"total\":{},\"start\":{},\"moves\":{},\
             \"white\":{},\"score\":{},\"error\":{},\"games\":[{}],\"opponents\":[{}]}}",
            l.running,
            quote(&l.opponent),
            l.ms,
            l.total,
            quote(&l.start),
            quote(&l.moves.join(" ")),
            l.stardust_white,
            l.scores.last().map_or("null".into(), score),
            l.error.as_ref().map_or("null".into(), |e| quote(e)),
            l.games.iter().map(game).collect::<Vec<_>>().join(","),
            opponents.join(",")
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_clocks_and_counts_moves_to_go() {
        assert!(matches!(Limit::parse_clock("60+0.6"), Ok(Limit::Clock(60_000, 600, 0))));
        assert!(matches!(Limit::parse_clock("40/900"), Ok(Limit::Clock(900_000, 0, 40))));
        assert!(Limit::parse_clock("0/900").is_err() && Limit::parse_clock("x").is_err());
        let board = Board::startpos();
        let mut g =
            Record { start: board, board, keys: vec![], moves: vec![], clocks: [900_000; 2] };
        assert_eq!((g.moves_to_go(40), g.moves_to_go(0)), (Some(40), None));
        g.moves = vec![Move::NONE; 78]; // 39 moves each: White's 40th is next
        assert_eq!(g.moves_to_go(40), Some(1));
        g.moves.push(Move::NONE);
        assert_eq!(g.moves_to_go(40), Some(1)); // and Black's 40th
        g.moves.push(Move::NONE);
        assert_eq!(g.moves_to_go(40), Some(40));
    }

    #[test]
    fn reads_scores_and_options() {
        assert_eq!(parse_score("info depth 9 score cp -31 nodes 5"), Some(Score::Cp(-31)));
        assert_eq!(parse_score("info score mate 3 pv e2e4"), Some(Score::Mate(3)));
        assert_eq!(parse_score("info string hello"), None);
        assert_eq!(Score::Mate(3).for_side(Color::Black), Score::Mate(-3));
        let s = Spec::parse("x", "Threads=1, UCI_Elo=2000");
        assert_eq!(s.options[1], ("UCI_Elo".into(), "2000".into()));
    }

    #[test]
    fn parses_empty_options() {
        assert!(Spec::parse("engine", "").options.is_empty());
    }

    #[test]
    fn trims_whitespace_around_commas_and_equals() {
        let spec = Spec::parse("engine", " Threads = 1 , UCI_Elo = 2000 ");
        assert_eq!(
            spec.options,
            [("Threads".to_owned(), "1".to_owned()), ("UCI_Elo".to_owned(), "2000".to_owned())]
        );
    }

    #[test]
    fn ignores_segments_without_equals() {
        let spec = Spec::parse("engine", ",invalid,Threads=1,, ,missing value,");
        assert_eq!(spec.options, [("Threads".to_owned(), "1".to_owned())]);
    }

    #[test]
    fn keeps_duplicate_options_in_order() {
        let spec = Spec::parse("engine", "Threads=1,Ponder=false,Threads=4");
        assert_eq!(
            spec.options,
            [
                ("Threads".to_owned(), "1".to_owned()),
                ("Ponder".to_owned(), "false".to_owned()),
                ("Threads".to_owned(), "4".to_owned()),
            ]
        );
    }

    #[test]
    fn spec_name_shows_filename_and_visible_options() {
        let spec = Spec::parse(
            "engines/bin/engine.exe",
            "Hash=256,Threads=1,EvalFile=net.nnue,UCI_Elo=2000,BookFile=book.bin",
        );
        assert_eq!(spec_name(&spec), "engine.exe (Threads=1, UCI_Elo=2000)");
    }

    #[test]
    fn spec_name_shows_only_filename_when_all_options_are_hidden() {
        let spec = Spec::parse("engines/bin/engine.exe", "Hash=256,EvalFile=net.nnue");
        assert_eq!(spec_name(&spec), "engine.exe");
    }

    #[test]
    fn plays_a_short_game() {
        let mut a = Player::Internal(Box::new(Searcher::new(1, Evaluator::Classic)));
        let mut b = Player::Internal(Box::new(Searcher::new(1, Evaluator::Classic)));
        let start = Board::from_fen("7k/5Q2/8/8/8/8/8/K7 w - - 0 1").unwrap();
        let end = play(start, [&mut a, &mut b], Limit::Nodes(20_000), false, |_, _| true);
        assert_eq!(end.unwrap(), Some((1.0, "checkmate")));
    }
}
