//! The command line: the commands with their help, and the small ones themselves.
//! `COMMANDS` is the one list that help, the check of the options and shell completion read.
use crate::{CliResult, Options};
use stardust::arena::{find_opponents, Opponent};
use stardust::board::{Board, START_FEN};
use stardust::eval::Evaluator;
use stardust::game;
use stardust::movegen::perft;
use stardust::search::{Limits, Report, Searcher};
use stardust::tui::brain::{chance, line, score_text};
use stardust::tui::record::{find, Record};
use stardust::types::*;
use std::io::IsTerminal;
use std::time::Instant;

/// An option: its name, what follows it (nothing for a switch), and what it does.
type Opt = (&'static str, &'static str, &'static str);

pub struct Command {
    pub name: &'static str,
    pub takes: &'static str,
    pub about: &'static str,
    /// Empty for the research commands, which check their own.
    pub options: &'static [Opt],
    pub example: &'static str,
}

const NET: Opt = ("net", "<file>", "another network, or classic for none");
const THREADS: Opt = ("threads", "<n>", "processor threads");
const JSON: Opt = ("json", "", "for programs to read");
const MOVES: Opt = ("moves", "<moves>", "moves played first, as \"e4 e5 Nf3\"");
const BOARD: [Opt; 5] = [
    ("theme", "<name>", "the board's colours, such as contrast or slate"),
    ("side", "<side>", "yours: white, black, or both for two people"),
    ("look", "<how>", "blocks, iterm or kitty; by itself it finds out"),
    THREADS,
    NET,
];

const fn cmd(
    name: &'static str,
    takes: &'static str,
    about: &'static str,
    options: &'static [Opt],
    example: &'static str,
) -> Command {
    Command { name, takes, about, options, example }
}

pub const COMMANDS: [(&str, &[Command]); 4] = [
    (
        "play",
        &[
            cmd(
                "play",
                "",
                "a board in this terminal, against Stardust",
                &[
                    BOARD[0],
                    BOARD[1],
                    BOARD[2],
                    BOARD[3],
                    BOARD[4],
                    ("open", "<file>", "a pgn to begin with"),
                    ("fen", "<fen>", "a position to begin with"),
                ],
                "play --side black --theme wood",
            ),
            cmd("puzzle", "[n]", "mate in two", &BOARD, "puzzle 12"),
            cmd("daily", "", "today's puzzle", &BOARD, "daily"),
            cmd("watch", "[n]", "a famous game", &BOARD, "watch 4"),
            cmd("demo", "", "Stardust against itself", &BOARD, "demo"),
        ],
    ),
    (
        "positions",
        &[
            cmd(
                "analyze",
                "[fen]",
                "think about a position",
                &[
                    ("time", "<seconds>", "how long, 3 by itself"),
                    ("depth", "<n>", "stop at this depth instead"),
                    ("nodes", "<n>", "stop after this many positions instead"),
                    ("lines", "<n>", "the n best moves"),
                    MOVES,
                    THREADS,
                    ("hash", "<mb>", "memory, 256 by itself"),
                    NET,
                    JSON,
                ],
                "analyze --moves \"e4 e5 Nf3\" --lines 3",
            ),
            cmd(
                "eval",
                "[fen]",
                "what the network says, without searching",
                &[MOVES, NET, JSON],
                "eval \"8/8/8/4k3/8/8/4P3/4K3 w - - 0 1\"",
            ),
            cmd("show", "[fen]", "draw a position", &[MOVES], "show --moves \"e4 c5\""),
            cmd("moves", "[fen]", "every legal move", &[MOVES, JSON], "moves"),
            cmd(
                "review",
                "<file.pgn>",
                "find the mistakes in a game",
                &[("time", "<seconds>", "for each move, 0.2 by itself"), THREADS, NET, JSON],
                "review game.pgn",
            ),
        ],
    ),
    (
        "testing",
        &[
            cmd("check", "", "is this build right? takes a second", &[NET], "check"),
            cmd("doctor", "", "this computer, this terminal, and what was found", &[], "doctor"),
            cmd(
                "bench",
                "",
                "speed, and a number that changes when the search does",
                &[NET, JSON],
                "bench",
            ),
            cmd("perft", "<depth> [fen]", "count the legal move sequences", &[], "perft 5"),
            cmd(
                "epd",
                "<file>",
                "solve a file of test positions",
                &[
                    ("file", "<file>", "the same"),
                    ("movetime", "<ms>", "for each, 1000 by itself"),
                    THREADS,
                    NET,
                ],
                "epd positions.epd --movetime 500",
            ),
            cmd("engines", "", "the other engines found here", &[JSON], "engines"),
            cmd(
                "versus",
                "<engine> [engine]",
                "a match against another engine",
                &[
                    ("games", "<n>", "how many, 10 by itself"),
                    ("time", "<seconds>", "for each move, 0.1 by itself"),
                    ("tc", "<10+0.1>", "clocks instead"),
                    ("nodes", "<n>", "positions for each move instead"),
                    THREADS,
                    ("pgn", "<file>", "save the games"),
                    ("book", "<file>", "other openings"),
                    ("options", "<A=1,B=2>", "settings of the other engine"),
                    ("a", "<path>", "one program"),
                    ("a-options", "<A=1,B=2>", "its settings"),
                    ("b", "<path>", "the other program"),
                    ("b-options", "<A=1,B=2>", "its settings"),
                    ("pairs", "<n>", "pairs of games"),
                    ("movetime", "<ms>", "for each move"),
                    ("seed", "<n>", "for the choice of openings"),
                    ("elo0", "<elo>", "stop early: what it must not be"),
                    ("elo1", "<elo>", "stop early: what it should be"),
                ],
                "versus stockfish-3190 --games 20 --tc 10+0.1",
            ),
        ],
    ),
    (
        "programs",
        &[
            cmd("uci", "", "talk to a chess program", &[], "uci"),
            cmd(
                "serve",
                "",
                "play in a browser",
                &[
                    ("port", "<n>", "8080 by itself"),
                    ("engines", "<a,b>", "more opponents for the Arena"),
                    THREADS,
                    NET,
                ],
                "serve",
            ),
            cmd(
                "completions",
                "<shell>",
                "let zsh, bash or fish finish the words",
                &[],
                "completions zsh",
            ),
            cmd("help", "[command]", "the main things, all, or one command", &[], "help versus"),
            cmd("version", "", "which version this is", &[], "version"),
        ],
    ),
];

pub fn command(name: &str) -> Option<&'static Command> {
    COMMANDS.iter().flat_map(|g| g.1).find(|c| c.name == name)
}

/// The number of letters to change, add or take away between two words.
fn apart(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, c) in a.chars().enumerate() {
        let mut corner = std::mem::replace(&mut row[0], i + 1);
        for j in 0..b.len() {
            let change = corner + (c != b[j]) as usize;
            corner = row[j + 1];
            row[j + 1] = change.min(corner + 1).min(row[j] + 1);
        }
    }
    row[b.len()]
}

/// The word somebody probably meant.
fn meant<'a>(word: &str, words: impl Iterator<Item = &'a str>) -> String {
    let near = words.map(|w| (apart(word, w), w)).min().filter(|n| n.0 <= 1 + word.len() / 4);
    near.map_or(String::new(), |n| format!(", did you mean {}?", n.1))
}

pub fn unknown(name: &str) -> String {
    let names = COMMANDS.iter().flat_map(|g| g.1).map(|c| c.name);
    format!("there is no command {name}{}\ntype: stardust help", meant(name, names))
}

/// Refuses options the command does not have.
pub fn check_options(c: &Command, o: &Options) -> CliResult {
    for key in o.map.keys().map(String::as_str) {
        if !c.options.iter().any(|p| p.0 == key) {
            let near = meant(key, c.options.iter().map(|p| p.0));
            return Err(format!("{} has no --{key}{near}\ntype: stardust help {}", c.name, c.name));
        }
    }
    if c.takes.is_empty() && !o.words.is_empty() {
        return Err(format!("{} takes no {}", c.name, o.words.join(" ")));
    }
    Ok(())
}

fn bold(text: &str) -> String {
    match std::io::stdout().is_terminal() {
        true => format!("\x1b[1m{text}\x1b[0m"),
        false => text.into(),
    }
}

pub fn help(name: Option<&str>) -> CliResult {
    let Some(name) = name else {
        println!("{}, a chess engine\n", env!("ENGINE_NAME"));
        for (what, about) in [
            ("stardust", "play, here in the terminal"),
            ("stardust analyze \"<fen>\"", "think about a position"),
            ("stardust review game.pgn", "find the mistakes in a game"),
            ("stardust versus stockfish", "a match against another engine"),
            ("stardust check", "test this build"),
            ("stardust uci", "for chess programs"),
        ] {
            println!("  {what:<28}{about}");
        }
        println!("\nstardust help all          every command");
        println!("stardust help <command>    its options");
        return Ok(());
    };
    if name == "all" {
        for (group, commands) in COMMANDS {
            println!("{}", bold(group));
            for c in commands {
                println!("  {:<28}{}", format!("{} {}", c.name, c.takes), c.about);
            }
            println!();
        }
        println!("stardust help research lists the commands for training");
        return Ok(());
    }
    if name == "research" {
        println!("{}", crate::RESEARCH);
        return Ok(());
    }
    let c = command(name).ok_or_else(|| unknown(name))?;
    println!("{}: {}\n", bold(&format!("stardust {} {}", c.name, c.takes)), c.about);
    for (option, takes, about) in c.options {
        println!("  {:<26}{about}", format!("--{option} {takes}"));
    }
    println!("{}stardust {}", if c.options.is_empty() { "" } else { "\n" }, c.example);
    Ok(())
}

pub fn completions(shell: &str) -> CliResult {
    let all = || COMMANDS.iter().flat_map(|g| g.1);
    let names: Vec<&str> = all().map(|c| c.name).collect();
    let flags = |c: &Command| {
        let flags: Vec<String> = c.options.iter().map(|o| format!("--{}", o.0)).collect();
        flags.join(" ")
    };
    match shell {
        "zsh" => {
            println!("#compdef stardust\n_stardust() {{\n  local -a commands=(");
            for c in all() {
                println!("    '{}:{}'", c.name, c.about.replace('\'', "'\\''"));
            }
            println!("  )\n  if (( CURRENT == 2 )); then _describe command commands; return; fi");
            println!("  case $words[2] in");
            for c in all().filter(|c| !c.options.is_empty()) {
                println!("    {}) compadd -- {} ;;", c.name, flags(c));
            }
            println!("  esac\n  _files\n}}\ncompdef _stardust stardust");
        }
        "bash" => {
            println!("_stardust() {{\n  local word=${{COMP_WORDS[COMP_CWORD]}} list");
            println!(
                "  case $COMP_CWORD:${{COMP_WORDS[1]}} in\n    1:*) list=\"{}\" ;;",
                names.join(" ")
            );
            for c in all().filter(|c| !c.options.is_empty()) {
                println!("    *:{}) list=\"{}\" ;;", c.name, flags(c));
            }
            println!("  esac\n  COMPREPLY=($(compgen -W \"$list\" -- \"$word\"))\n}}");
            println!("complete -o default -F _stardust stardust");
        }
        "fish" => {
            for c in all() {
                let about = c.about.replace('\'', "\\'");
                println!(
                    "complete -c stardust -n __fish_use_subcommand -a {} -d '{about}'",
                    c.name
                );
                for (option, takes, about) in c.options {
                    let value = if takes.is_empty() { "" } else { " -r" };
                    let about = about.replace('\'', "\\'");
                    println!(
                        "complete -c stardust -n '__fish_seen_subcommand_from {}' -l {option}{value} -d '{about}'",
                        c.name
                    );
                }
            }
        }
        _ => return Err("which shell? stardust completions zsh, bash or fish".into()),
    }
    Ok(())
}

// ---- Positions

/// The position a command is about: a FEN in the words, and moves played from there.
fn position(o: &Options) -> Result<(Board, Vec<u64>), String> {
    let fen = o.words.join(" ");
    let mut board = match fen.as_str() {
        "" | "startpos" => Board::startpos(),
        fen => Board::from_fen(fen)?,
    };
    let mut keys = Vec::new();
    for word in o.text("moves", "").split_whitespace() {
        let word = word.trim_start_matches(|c: char| c.is_ascii_digit() || c == '.');
        if word.is_empty() {
            continue;
        }
        let m = find(&board, word).ok_or_else(|| format!("{word} is not a legal move there"))?;
        keys.push(board.hash);
        board.make_move(m);
    }
    Ok((board, keys))
}

fn json(text: &str) -> String {
    let safe: Vec<String> = text
        .chars()
        .map(|c| match c {
            '"' | '\\' => format!("\\{c}"),
            c if c < ' ' => format!("\\u{:04x}", c as u32),
            c => c.to_string(),
        })
        .collect();
    format!("\"{}\"", safe.concat())
}

fn list(words: impl Iterator<Item = String>) -> String {
    format!("[{}]", words.collect::<Vec<_>>().join(","))
}

fn seconds(o: &Options, default: f64) -> Result<u64, String> {
    let s: f64 = o.get("time", default)?;
    if !(s > 0.0 && s < 1e7) {
        return Err("--time is in seconds, and more than 0".into());
    }
    Ok((s * 1000.0) as u64)
}

fn searcher(o: &Options) -> Result<Searcher, String> {
    let hash: usize = o.get("hash", 256)?;
    let mut s = Searcher::new(hash.clamp(1, 1 << 20), o.evaluator("net")?);
    s.set_threads(o.get("threads", 1usize)?.clamp(1, 1024));
    Ok(s)
}

fn over(board: &Board) -> Option<&'static str> {
    board.legal_moves().is_empty().then(|| match board.in_check() {
        true => "checkmate",
        false => "stalemate",
    })
}

pub fn analyze(o: &Options) -> CliResult {
    let (board, keys) = position(o)?;
    if let Some(end) = over(&board) {
        return Err(format!("nothing to think about: {end}"));
    }
    let limits = match (o.get("depth", 0i32)?, o.get("nodes", 0u64)?) {
        (0, 0) => Limits::movetime(seconds(o, 3.0)?),
        (depth, nodes) => Limits {
            depth: (depth > 0).then_some(depth),
            nodes: (nodes > 0).then_some(nodes),
            ..Default::default()
        },
    };
    let mut engine = searcher(o)?;
    engine.multipv = o.get("lines", 1usize)?.clamp(1, 64);
    let (as_json, sign) = (o.has("json"), if board.stm == Color::White { 1 } else { -1 });
    if !as_json {
        println!("depth   score    time   nodes  line, scores are White's");
    }
    let mut last: Vec<Report> = Vec::new();
    let best = engine.search(&board, &keys, limits, |r| {
        if r.multipv <= 1 {
            last.clear();
        }
        last.push(r.clone());
        if !as_json {
            let nodes = match r.nodes {
                n @ 0..10_000 => n.to_string(),
                n @ 10_000..10_000_000 => format!("{}k", n / 1000),
                n => format!("{:.1}M", n as f64 / 1e6),
            };
            println!(
                "{:>5} {:>7} {:>6.1}s {nodes:>7}  {}",
                r.depth,
                score_text(sign * r.score),
                r.time.as_secs_f64(),
                line(&board, &r.pv, 12)
            );
        }
    });
    if as_json {
        let lines = last.iter().map(|r| {
            let pv = r.pv.iter().map(|m| json(&m.uci(board.chess960)));
            let mate = stardust::search::mate_in(sign * r.score);
            let score = match mate {
                Some(n) => format!("\"mate\":{n}"),
                None => format!("\"cp\":{}", sign * r.score),
            };
            format!("{{{score},\"pv\":{}}}", list(pv))
        });
        println!(
            "{{\"fen\":{},\"best\":{},\"san\":{},\"depth\":{},\"nodes\":{},\"ms\":{},\"lines\":{}}}",
            json(&board.fen()),
            json(&best.best.uci(board.chess960)),
            json(&game::san(&board, best.best)),
            best.depth,
            best.nodes,
            best.time.as_millis(),
            list(lines)
        );
    } else {
        println!("\nbest {}", game::san(&board, best.best));
    }
    Ok(())
}

/// The score without a search, White's, and how unsure the network is of it.
fn look(evaluator: &Evaluator, board: &Board) -> (i32, i32) {
    let e = match evaluator.network() {
        Some(net) => net.evaluate(&net.refresh(board), board),
        None => stardust::eval::classic(board),
    };
    (if board.stm == Color::White { e.score } else { -e.score }, e.uncertainty)
}

pub fn eval(o: &Options) -> CliResult {
    let (board, _) = position(o)?;
    let (score, unsure) = look(&o.evaluator("net")?, &board);
    if o.has("json") {
        println!("{{\"fen\":{},\"cp\":{score},\"uncertainty\":{unsure}}}", json(&board.fen()));
    } else {
        let more = match unsure {
            0 => String::new(),
            n => format!(", unsure by {:.2}", n as f32 / 100.0),
        };
        println!("{:+.2} for White{more}", score as f32 / 100.0);
        if board.in_check() {
            println!("in check, where a score without a search means little");
        }
    }
    Ok(())
}

pub fn show(o: &Options) -> CliResult {
    let (board, _) = position(o)?;
    let color = std::io::stdout().is_terminal();
    for rank in (0..8).rev() {
        print!("{} ", rank + 1);
        for file in 0..8 {
            let piece = board.piece_at(Square::new(file, rank));
            let dark = (file + rank) % 2 == 0;
            if color {
                let ch = piece.map_or(' ', |p| ['♟', '♞', '♝', '♜', '♛', '♚'][p.1 as usize]);
                let ink = if piece.is_some_and(|p| p.0 == Color::White) { "97" } else { "30" };
                let ground = if dark { "48;5;103" } else { "48;5;152" };
                print!("\x1b[{ground};{ink}m {ch} \x1b[0m");
            } else {
                let ch = piece.map_or('.', |p| {
                    let ch = ['p', 'n', 'b', 'r', 'q', 'k'][p.1 as usize];
                    if p.0 == Color::White {
                        ch.to_ascii_uppercase()
                    } else {
                        ch
                    }
                });
                print!("{ch} ");
            }
        }
        println!();
    }
    println!("  {}", if color { " a  b  c  d  e  f  g  h" } else { "a b c d e f g h" });
    let side = if board.stm == Color::White { "White" } else { "Black" };
    println!("\n{}", board.fen());
    match over(&board) {
        Some(end) => println!("{end}"),
        None => println!("{side} to move, {} legal moves", board.legal_moves().len()),
    }
    Ok(())
}

pub fn moves(o: &Options) -> CliResult {
    let (board, _) = position(o)?;
    let legal = board.legal_moves();
    if o.has("json") {
        let each = legal.iter().map(|&m| {
            let (uci, san) = (m.uci(board.chess960), game::san(&board, m));
            format!("{{\"uci\":{},\"san\":{}}}", json(&uci), json(&san))
        });
        println!("{}", list(each));
    } else {
        let names: Vec<String> = legal.iter().map(|&m| game::san(&board, m)).collect();
        for row in names.chunks(8) {
            println!("{}", row.iter().map(|n| format!("{n:<8}")).collect::<String>().trim_end());
        }
        println!("{} moves", names.len());
    }
    Ok(())
}

pub fn review(o: &Options) -> CliResult {
    let file = o.words.join(" ");
    if file.is_empty() {
        return Err("which game? stardust review game.pgn".into());
    }
    let text = std::fs::read_to_string(&file).map_err(|e| format!("cannot read {file}: {e}"))?;
    let g = Record::from_pgn(&text)?;
    if g.plies.is_empty() {
        return Err(format!("{file} has no moves"));
    }
    let limits = Limits::movetime(seconds(o, 0.2)?);
    let mut engine = searcher(o)?;
    let as_json = o.has("json");
    if !as_json {
        println!("{} - {}  {}\n", g.white, g.black, g.result);
    }
    let keys: Vec<u64> = g.boards.iter().map(|b| b.hash).collect();
    // What White can expect before each move, and the move that should be played.
    let mut judge = |at: usize| {
        let b = &g.boards[at];
        let sign = if b.stm == Color::White { 1 } else { -1 };
        match over(b) {
            Some("checkmate") => (if sign == 1 { 0.0 } else { 1.0 }, 0, Move::NONE),
            Some(_) => (0.5, 0, Move::NONE),
            None => {
                let r = engine.search(b, &keys[..at], limits.clone(), |_| {});
                (chance(sign * r.score), sign * r.score, r.best)
            }
        }
    };
    let (mut before, mut lost, mut made) = (judge(0), [0.0f32; 2], [0usize; 2]);
    let mut bad = [[0usize; 2]; 2];
    let mut found = Vec::new();
    for (i, ply) in g.plies.iter().enumerate() {
        let (b, after) = (&g.boards[i], judge(i + 1));
        let white = b.stm == Color::White;
        let gave = if white { before.0 - after.0 } else { after.0 - before.0 }.max(0.0);
        let side = !white as usize;
        lost[side] += gave;
        made[side] += 1;
        if gave >= 0.15 && ply.mv != before.2 {
            let blunder = gave >= 0.25;
            bad[side][blunder as usize] += 1;
            let number = format!("{}{}", b.fullmove, if white { "." } else { "..." });
            let better = game::san(b, before.2);
            found.push(format!(
                "{{\"ply\":{},\"move\":{},\"better\":{},\"blunder\":{blunder}}}",
                i + 1,
                json(&ply.san),
                json(&better)
            ));
            if !as_json {
                let played = format!("{}{}", ply.san, if blunder { "??" } else { "?" });
                let (was, now) = (score_text(before.1), score_text(after.1));
                println!("{number:>6} {played:<10} {was:>6} to {now:<6}  better {better}");
            }
        }
        before = after;
    }
    let share = |side: usize| 100.0 * lost[side] / made[side].max(1) as f32;
    if as_json {
        println!(
            "{{\"white\":{},\"black\":{},\"lost_per_move\":[{:.2},{:.2}],\"mistakes\":{}}}",
            json(&g.white),
            json(&g.black),
            share(0),
            share(1),
            list(found.into_iter())
        );
    } else {
        for (side, name) in [&g.white, &g.black].into_iter().enumerate() {
            let [mistakes, blunders] = bad[side];
            println!(
                "\n{name}: {mistakes} mistakes, {blunders} blunders, {:.1}% of the chances lost a move",
                share(side)
            );
        }
    }
    Ok(())
}

// ---- Testing

/// Whether this build works: the rules, the search, and a whole game.
pub fn check(o: &Options) -> CliResult {
    let mut wrong = 0;
    let mut say = |what: &str, good: bool, more: String| {
        wrong += !good as usize;
        println!("{}  {what:<22}{more}", if good { "ok   " } else { "WRONG" });
    };
    // Known counts: https://www.chessprogramming.org/Perft_Results
    let counts = [
        (START_FEN, 5, 4_865_609),
        ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 4, 4_085_603),
        ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 5, 674_624),
        ("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 4, 422_333),
        ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 4, 2_103_487),
        ("r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", 4, 3_894_594),
    ];
    let start = Instant::now();
    let right = counts.iter().filter(|c| perft(&Board::from_fen(c.0).unwrap(), c.1) == c.2).count();
    let all = counts.len();
    let took = start.elapsed().as_secs_f64();
    say("rules of chess", right == all, format!("{right} of {all} move counts, {took:.1} s"));
    let evaluator = o.evaluator("net")?;
    let level = look(&evaluator, &Board::startpos()).0;
    let queen =
        Board::from_fen("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1").unwrap();
    let ahead = look(&evaluator, &queen).0;
    let sane = level.abs() < 100 && ahead > 400;
    say("network", sane, format!("start {level:+}, a queen up {ahead:+}"));
    let mut engine = Searcher::new(16, evaluator);
    let (mut solved, mut nodes) = (0, 0);
    let start = Instant::now();
    let puzzles = stardust::tui::train::puzzles();
    let some = puzzles.len().min(20);
    for fen in &puzzles[..some] {
        engine.clear();
        let limits = Limits { depth: Some(8), ..Default::default() };
        let r = engine.search(&Board::from_fen(fen)?, &[], limits, |_| {});
        solved += (stardust::search::mate_in(r.score) == Some(2)) as usize;
        nodes += r.nodes;
    }
    let speed = nodes as f64 / start.elapsed().as_secs_f64() / 1e6;
    say("search", solved == some, format!("{solved} of {some} mates in two, {speed:.2}M/s"));
    // A whole game against itself, every move checked.
    let (mut board, mut keys, mut legal) = (Board::startpos(), Vec::new(), true);
    while keys.len() < 200 && game::status(&board, &keys) == "playing" {
        let limits = Limits { nodes: Some(2000), ..Default::default() };
        let m = engine.search(&board, &keys, limits, |_| {}).best;
        if !board.legal_moves().contains(&m) {
            legal = false;
            break;
        }
        keys.push(board.hash);
        board.make_move(m);
    }
    say("a game with itself", legal, format!("{} legal moves", keys.len()));
    match wrong {
        0 => {
            println!("\nthis build is fine");
            Ok(())
        }
        n => {
            Err(format!("{n} checks failed; please report it with the output of: stardust doctor"))
        }
    }
}

pub fn version() -> String {
    format!("{} ({} {})", env!("ENGINE_NAME"), std::env::consts::OS, std::env::consts::ARCH)
}

pub fn doctor() -> CliResult {
    let row = |what: &str, text: String| println!("{what:<10}{text}");
    row("version", version());
    row("program", std::env::current_exe().map_or("?".into(), |p| p.display().to_string()));
    let size = Evaluator::builtin().network().map_or(0, |n| n.hidden);
    row("network", format!("built in, {size} neurons"));
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut engine = Searcher::new(16, Evaluator::builtin());
    let r = engine.search(&Board::startpos(), &[], Limits::movetime(1000), |_| {});
    let speed = r.nodes as f64 / r.time.as_secs_f64() / 1e6;
    row("computer", format!("{cores} threads, {speed:.2}M positions/s on one"));
    if cfg!(debug_assertions) {
        row("", "a build for debugging, slower than a release".into());
    }
    let env = |name: &str| std::env::var(name).unwrap_or_default();
    let (program, kind) = (env("TERM_PROGRAM"), env("TERM"));
    let colors = match env("COLORTERM").as_str() {
        "truecolor" | "24bit" => "all colours",
        _ => "256 colours",
    };
    let name = [program, kind].into_iter().find(|n| !n.is_empty());
    row("terminal", name.map_or("none".into(), |name| format!("{name}, {colors}")));
    let names: Vec<String> = find_opponents(&[]).into_iter().map(|e| e.id).collect();
    let found = if names.is_empty() { "none found".into() } else { names.join(", ") };
    row("engines", found);
    Ok(())
}

pub fn engines(o: &Options) -> CliResult {
    let found = find_opponents(&[]);
    let path =
        |e: &Opponent| e.spec.as_ref().map_or(String::new(), |s| s.path.display().to_string());
    if o.has("json") {
        let each = found
            .iter()
            .map(|e| format!("{{\"name\":{},\"path\":{}}}", json(&e.id), json(&path(e))));
        println!("{}", list(each));
    } else if found.is_empty() {
        println!("none found. Any UCI engine works: stardust versus path/to/engine");
    } else {
        for e in &found {
            println!("{:<16}{}", e.id, path(e));
        }
        println!("\nstardust versus {} --games 10", found[0].id);
    }
    Ok(())
}
