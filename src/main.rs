use stardust::arena::{self, Arena, Limit, Spec, VersusOptions};
use stardust::board::{Board, START_FEN};
use stardust::eval::Evaluator;
use stardust::game;
use stardust::movegen::perft;
use stardust::nnue::Network;
use stardust::search::{Limits, Searcher};
use stardust::selfplay::{self, DataOptions, MatchOptions, Player, Tally};
use stardust::train;
use std::collections::HashMap;
#[cfg(unix)]
use std::io::IsTerminal;
use std::sync::Arc;
use std::time::Instant;

mod cli;

/// The commands for training and measuring Stardust.
const RESEARCH: &str = "stardust <command> [--option value ...]
  gen-positions       NNUE data: --out (.bin for binary) --games --nodes --threads --seed --net
                      --syzygy (tablebase folder: ends games early)
  score-games         score fen|result lines from standard input with Stardust's search:
                      --out --nodes --threads --net (quiet positions, binary)
  blame               the position each search took its score from, for fen|score lines from
                      standard input: --out --nodes --threads --net
  convert             text positions to binary: --data (- for standard input) --out
  compare-nets        how two networks differ on --count self-play positions: static scores and
                      the move each picks at --depth (--a --b --seed --csv)
  train-nnue          --data --out --hidden --epochs --threads --kings flat|buckets
  nnue-loss           loss of --net on the first --count positions of --data (.bin)
  nnue-eval           score and uncertainty from --net for each FEN on standard input
  attack-pairs        count active and changed attack inputs: --positions
  attack-pairs-list   list attack inputs for both sides: --positions
  inputs              count active and changed network inputs: --positions
  inputs-list         list network inputs for both sides: --positions --wide yes|no
  pruning-slopes      measure pruning weights: --book --nudge --hours --out
                      --nodes --threads --seed --net --syzygy
  match               Stardust against itself: --pairs --movetime (ms) or --nodes --threads
                      --seed --elo0 --elo1 --a-net --b-net";

type CliResult = Result<(), String>;

pub fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let rest = args.get(1..).unwrap_or(&[]);
    let first = args.first().map(String::as_str);
    let result = match first {
        // A person in a terminal gets the board, a chess program gets the engine.
        #[cfg(unix)]
        None if std::io::stdin().is_terminal() && std::io::stdout().is_terminal() => {
            board(&Options::default(), String::new())
        }
        None => {
            stardust::uci::run();
            Ok(())
        }
        Some("help" | "--help" | "-h") => cli::help(args.get(1).map(String::as_str)),
        Some("version" | "--version" | "-V") => {
            println!("{}", cli::version());
            Ok(())
        }
        Some(name) if rest.iter().any(|a| a == "--help" || a == "-h") => cli::help(Some(name)),
        Some("uci") => {
            stardust::uci::run();
            Ok(())
        }
        Some("perft") => run_perft(rest),
        // The board's own options work without the word play.
        #[cfg(unix)]
        Some(option) if option.starts_with("--") => {
            Options::parse(&args).and_then(|o| run("play", &o))
        }
        Some(cmd) => Options::parse(rest).and_then(|o| run(cmd, &o)),
    };
    if let Err(e) = result {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

#[derive(Default)]
struct Options {
    map: HashMap<String, String>,
    /// What stands there without a `--name`.
    words: Vec<String>,
}

impl Options {
    /// Reads `--name value`, `--name=value` and the switches that take no value.
    fn parse(args: &[String]) -> Result<Self, String> {
        let mut o = Options::default();
        let mut args = args.iter();
        while let Some(arg) = args.next() {
            let Some(name) = arg.strip_prefix("--") else {
                o.words.push(arg.clone());
                continue;
            };
            let (name, value) = match name.split_once('=') {
                Some((name, value)) => (name, value.to_string()),
                None if name == "json" => (name, "yes".into()),
                None => {
                    (name, args.next().ok_or_else(|| format!("--{name} needs a value"))?.clone())
                }
            };
            o.map.insert(name.into(), value);
        }
        Ok(o)
    }
    fn has(&self, key: &str) -> bool {
        self.map.contains_key(key)
    }
    fn get<T: std::str::FromStr>(&self, key: &str, default: T) -> Result<T, String> {
        match self.map.get(key) {
            None => Ok(default),
            Some(v) => v.parse().map_err(|_| format!("bad value for --{key}")),
        }
    }
    fn text(&self, key: &str, default: &str) -> String {
        self.map.get(key).cloned().unwrap_or(default.into())
    }
    fn evaluator(&self, key: &str) -> Result<Evaluator, String> {
        match self.map.get(key) {
            None => Ok(Evaluator::builtin()),
            Some(name) if name == "classic" => Ok(Evaluator::Classic),
            Some(path) => Network::load(path).map(|n| Evaluator::Nnue(Arc::new(n))),
        }
    }
    fn player(&self, name: &str) -> Result<Player, String> {
        Ok(Player { evaluator: self.evaluator(&format!("{name}-net"))? })
    }
}

/// The board in the terminal, with a command to begin with.
#[cfg(unix)]
fn board(o: &Options, first: String) -> CliResult {
    stardust::tui::run(
        stardust::tui::Setup {
            look: o.text("look", ""),
            theme: o.text("theme", ""),
            open: o.text("open", ""),
            fen: o.text("fen", ""),
            side: o.text("side", ""),
            level: o.map.get("level").map(|_| o.get("level", 0)).transpose()?,
            first,
            threads: o.get("threads", 1)?,
        },
        o.evaluator("net")?,
    )
}

fn run(cmd: &str, o: &Options) -> CliResult {
    match cli::command(cmd) {
        Some(c) => cli::check_options(c, o)?,
        None if !o.words.is_empty() && RESEARCH.contains(&format!("\n  {cmd} ")) => {
            return Err(format!("expected --option value, found {}", o.words.join(" ")));
        }
        None => {}
    }
    let threads = o.get("threads", 4usize)?.max(1);
    let data = |out: &str| -> Result<DataOptions, String> {
        // Tablebases end self-play games early once few pieces are left.
        if let Some(path) = o.map.get("syzygy") {
            stardust::syzygy::init(path)?;
        }
        Ok(DataOptions {
            output: o.text("out", out),
            games: o.get("games", 100)?,
            nodes: o.get("nodes", 5000)?,
            seed: o.get("seed", 1)?,
            evaluator: o.evaluator("net")?,
            threads,
        })
    };
    match cmd {
        #[cfg(unix)]
        "play" => board(o, String::new()),
        #[cfg(unix)]
        "watch" if o.words.is_empty() => board(o, "games".into()),
        #[cfg(unix)]
        "puzzle" | "daily" | "watch" | "demo" => {
            board(o, format!("{cmd} {}", o.words.join(" ")).trim().into())
        }
        #[cfg(not(unix))]
        "play" | "puzzle" | "daily" | "watch" | "demo" => {
            Err("the board does not work on Windows yet: use stardust serve".into())
        }
        "analyze" => cli::analyze(o),
        "eval" => cli::eval(o),
        "show" => cli::show(o),
        "moves" => cli::moves(o),
        "review" => cli::review(o),
        "check" => cli::check(o),
        "doctor" => cli::doctor(),
        "engines" => cli::engines(o),
        "completions" => cli::completions(&o.words.concat()),
        "serve" => {
            let evaluator = o.evaluator("net")?;
            let build = move || Searcher::new(64, evaluator.clone());
            let mut player = build();
            player.set_threads(threads);
            let extra: Vec<String> = o
                .text("engines", "")
                .split(',')
                .filter(|e| !e.is_empty())
                .map(Into::into)
                .collect();
            let arena = Arena::new(arena::find_opponents(&extra), build);
            stardust::server::serve(o.get("port", 8080)?, player, arena)
        }
        "gen-positions" => {
            selfplay::generate_positions(&data("positions.txt")?).map_err(|e| e.to_string())
        }
        "blame" => stardust::blame::run(
            &o.text("out", "blame.txt"),
            o.get("nodes", 5000)?,
            threads,
            &o.evaluator("net")?,
        )
        .map_err(|e| e.to_string()),
        "score-games" => selfplay::score_games(&data("scored.bin")?).map_err(|e| e.to_string()),
        "convert" => {
            train::convert(&o.text("data", "positions.txt"), &o.text("out", "positions.bin"))
        }
        "pruning-slopes" => {
            let book = selfplay::load_book(&o.text("book", "books/fair.txt"))?;
            let (nudge, hours) = (o.get("nudge", 2.0)?, o.get("hours", 1.0)?);
            selfplay::pruning_slopes(&data("slopes.txt")?, &book, nudge, hours)
                .map_err(|e| e.to_string())
        }
        // stardust arrange --net IN --out OUT: the same v5 network, its neurons in a faster order.
        "arrange" => {
            let path = o.text("net", "nets/stardust.nnue");
            let evaluator = o.evaluator("net")?;
            let mut s = Searcher::new(16, evaluator);
            let mut boards = Vec::new();
            for start in selfplay::load_book(&o.text("book", "books/level.txt"))?.iter().step_by(27)
            {
                let (mut board, mut keys) = (*start, Vec::new());
                for _ in 0..60 {
                    let limits = Limits { nodes: Some(500), ..Default::default() };
                    let best = s.search(&board, &keys, limits, |_| {}).best;
                    if best.is_none() {
                        break;
                    }
                    keys.push(board.hash);
                    board.make_move(best);
                    boards.push(board);
                }
            }
            let net = stardust::nnue::Network::load(&path)?.arranged(&boards)?;
            let out = o.text("out", "arranged.nnue");
            println!("{out}: ordered by {} positions", boards.len());
            std::fs::write(&out, net.to_bytes()).map_err(|e| format!("{out}: {e}"))
        }
        "duel" => {
            let book = selfplay::load_book(&o.text("book", "books/fair.txt"))?;
            let theirs = o.map.get("theirs").map(|s| s.as_str());
            stardust::fresh::duel::duel(
                &data("duel.txt")?,
                &book,
                &o.text("ours", ""),
                theirs,
                &o.text("limit", ""),
            )
        }
        "fresh" => stardust::fresh::uci::run(o.evaluator("net")?),
        "weigh" => {
            use stardust::fresh::weigh;
            let files = o.text("data", "own.txt");
            let files: Vec<&str> = files.split(',').collect();
            let rows = weigh::read(&files, o.get("every", 1)?)?;
            if o.has("silence") {
                let Evaluator::Nnue(net) = o.evaluator("net")? else {
                    return Err("needs a network".into());
                };
                weigh::silence(&net, &rows);
            } else {
                weigh::explain(&rows);
            }
            Ok(())
        }
        "own-games" => {
            let book = selfplay::load_book(&o.text("book", "books/natural.txt"))?;
            stardust::fresh::probe::games(&data("own.txt")?, &book)
        }
        "nudge" => {
            let book = selfplay::load_book(&o.text("book", "books/fair.txt"))?;
            let plan = o.text("plan", "tools/lab/steps.txt");
            let text = std::fs::read_to_string(&plan).map_err(|e| format!("{plan}: {e}"))?;
            stardust::fresh::duel::nudge(&data("nudge.txt")?, &book, &text, &o.text("ours", ""))
        }
        "fresh-bench" => {
            let book = selfplay::load_book(&o.text("book", "books/natural.txt"))?;
            let some: Vec<Board> = book.iter().step_by(book.len() / 12).copied().collect();
            let ours = (!o.has("first")).then(|| o.text("ours", ""));
            stardust::fresh::duel::bench(
                &o.evaluator("net")?,
                o.get("nodes", 40_000)?,
                &some,
                ours.as_deref(),
            )
        }
        "mix" => {
            let book = selfplay::load_book(&o.text("book", "books/fair.txt"))?;
            let plan = o.text("plan", "plan.txt");
            let text = std::fs::read_to_string(&plan).map_err(|e| format!("{plan}: {e}"))?;
            selfplay::mix(&data("mix.txt")?, &book, &text, o.get("often", 0.5)?)
        }
        #[cfg(feature = "audit")]
        "audit" => {
            let book = selfplay::load_book(&o.text("book", "books/natural.txt"))?;
            let (count, nodes) = (o.get("games", 60usize)?, o.get("nodes", 50_000u64)?);
            let mut s = Searcher::new(16, o.evaluator("net")?);
            s.audit.on = true;
            for start in book.iter().step_by((book.len() / count).max(1)).take(count) {
                // A little into the game: the engine's own moves, one search each.
                let (mut board, mut keys) = (*start, Vec::new());
                s.clear();
                for _ in 0..o.get("plies", 30)? {
                    let limits = Limits { nodes: Some(nodes), ..Default::default() };
                    let best = s.search(&board, &keys, limits, |_| {}).best;
                    if best.is_none() {
                        break;
                    }
                    keys.push(board.hash);
                    board.make_move(best);
                }
            }
            s.audit.report();
            Ok(())
        }
        "train-nnue" => train::train_nnue(
            &o.text("data", "positions.txt"),
            &o.text("out", "stardust.nnue"),
            o.get("hidden", 128usize)?.clamp(1, 4096),
            match o.text("kings", "flat").as_str() {
                "flat" => stardust::nnue::FLAT,
                "buckets" => stardust::nnue::KING_LAYOUT,
                other => return Err(format!("--kings is flat or buckets, not {other}")),
            },
            o.get("epochs", 10)?,
            threads,
        ),
        "nnue-loss" => {
            let net = o.text("net", "stardust.nnue");
            let loss = train::nnue_loss(
                &net,
                &o.text("data", "positions.bin"),
                o.get("count", 200_000)?,
                threads,
            )?;
            println!("loss {loss:.5}");
            Ok(())
        }
        // How many attack inputs positions switch on and moves change: src/pairs.rs.
        "attack-pairs" => stardust::pairs::measure(&o.text("positions", "books/fair.txt")),
        // The same for every input of the v5 network: src/inputs.rs.
        "inputs" => stardust::inputs::measure(&o.text("positions", "books/natural.txt")),
        "inputs-list" => stardust::inputs::print(
            &o.text("positions", "books/natural.txt"),
            o.text("wide", "no") == "yes",
        ),
        "attack-pairs-list" => stardust::pairs::print(&o.text("positions", "books/fair.txt")),
        "nnue-eval" => {
            // Static evaluation of each FEN on standard input (`fen` or `fen|...`):
            // score and uncertainty in centipawns, from the side to move.
            let net = Network::load(&o.text("net", "nets/stardust.nnue"))?;
            for line in std::io::stdin().lines().map_while(Result::ok) {
                let fen = line.split('|').next().unwrap_or("").trim();
                match Board::from_fen(fen) {
                    Ok(board) => {
                        let e = net.evaluate(&net.refresh(&board), &board);
                        println!("{} {}", e.score, e.uncertainty);
                    }
                    Err(e) => println!("error {e}"),
                }
            }
            Ok(())
        }
        "versus" => {
            let found = arena::find_opponents(&[]);
            let own =
                || std::env::current_exe().map_or("stardust".into(), |p| p.display().to_string());
            // A name from `stardust engines`, this program, or a path.
            let spec = |name: &str, options: &str| -> Result<Spec, String> {
                if let Some(s) = found.iter().find(|e| e.id == name).and_then(|e| e.spec.as_ref()) {
                    let mut options = Spec::parse(name, options).options;
                    options.splice(0..0, s.options.iter().cloned());
                    return Ok(Spec { path: s.path.clone(), options });
                }
                let path = if name == "stardust" { own() } else { name.to_string() };
                let known = path.contains(['/', '\\']) && !std::path::Path::new(&path).is_file();
                if known {
                    return Err(format!("there is no program {path}"));
                }
                Ok(Spec::parse(&path, options))
            };
            let (a, b) = match &o.words[..] {
                [] if o.has("a") || o.has("b") => {
                    (o.text("a", "stardust"), o.text("b", "stardust"))
                }
                [] => return Err("against which engine? stardust engines lists them".into()),
                [b] => (o.text("a", "stardust"), b.clone()),
                [a, b] => (a.clone(), b.clone()),
                _ => return Err("a match has two engines".into()),
            };
            let a = spec(&a, &o.text("a-options", ""))?;
            let b = spec(&b, &o.text("b-options", &o.text("options", "")))?;
            let limit = match (o.get("nodes", 0u64)?, o.map.get("tc")) {
                (n, _) if n > 0 => Limit::Nodes(n),
                (_, Some(tc)) => Limit::parse_clock(tc)?,
                _ if o.has("time") => {
                    Limit::Time((o.get("time", 0.1f64)? * 1000.0).max(1.0) as u64)
                }
                _ if o.words.is_empty() => Limit::Time(o.get("movetime", 50)?),
                _ => Limit::Time(o.get("movetime", 100)?),
            };
            let (pairs, threads) = match o.words.is_empty() {
                true => (100, threads),
                false => (o.get("games", 10usize)?.div_ceil(2), o.get("threads", 1)?),
            };
            let options = VersusOptions {
                pairs: o.get("pairs", pairs)?,
                limit,
                threads,
                seed: o.get("seed", 1)?,
                book: o.map.get("book").map(|p| selfplay::load_book(p)).transpose()?,
                elo0: o.get("elo0", 0.0)?,
                elo1: o.get("elo1", 10.0)?,
                pgn: o.map.get("pgn").cloned(),
            };
            let t = arena::versus(&a, &b, &options)?;
            report(&t, options.elo0, options.elo1);
            Ok(())
        }
        "match" => {
            let limits = match o.get("nodes", 0u64)? {
                0 => Limits::movetime(o.get("movetime", 50)?),
                n => Limits { nodes: Some(n), ..Default::default() },
            };
            let pairs = o.get("pairs", 100)?;
            let book = o.map.get("book").map(|p| selfplay::load_book(p)).transpose()?;
            if limits.nodes.is_some() {
                let openings = book.as_ref().map_or(selfplay::book_len(), Vec::len);
                selfplay::enough_openings(pairs, openings)?;
            }
            let options = MatchOptions {
                pairs,
                book,
                limits,
                threads,
                seed: o.get("seed", 1)?,
                elo0: o.get("elo0", 0.0)?,
                elo1: o.get("elo1", 10.0)?,
            };
            let t = selfplay::run_match(&o.player("a")?, &o.player("b")?, &options);
            report(&t, options.elo0, options.elo1);
            Ok(())
        }
        "bench" => bench(o),
        "epd" => run_epd(cmd, o),
        "compare-nets" => compare_nets(o),
        _ => Err(cli::unknown(cmd)),
    }
}

fn report(t: &Tally, elo0: f64, elo1: f64) {
    let (elo, err) = t.elo();
    let llr = t.llr(elo0, elo1);
    let verdict = match llr {
        l if l >= 2.944 => format!("passed, {elo1:+} Elo fits far better than {elo0:+}"),
        l if l <= -2.944 => format!("failed, {elo0:+} Elo fits far better than {elo1:+}"),
        _ => "undecided".to_string(),
    };
    println!("wins {} draws {} losses {}", t.wins, t.draws, t.losses);
    let [p0, p1, p2, p3, p4] = t.pairs;
    println!("pairs scoring 0, 1/2, 1, 3/2, 2: {p0} {p1} {p2} {p3} {p4}");
    println!("elo {elo:.1} +/- {err:.1} (95%, from the pair scores), llr {llr:.2}: {verdict}");
}

fn run_perft(args: &[String]) -> CliResult {
    let depth: u32 = match args.first() {
        None => 5,
        Some(value) => value.parse().map_err(|_| format!("perft: bad depth {value}"))?,
    };
    let fen = if args.len() > 1 { args[1..].join(" ") } else { START_FEN.into() };
    let board = Board::from_fen(&fen)?;
    let start = Instant::now();
    let mut total = 0;
    if depth > 0 {
        for &m in board.legal_moves().iter() {
            let mut next = board;
            next.make_move(m);
            let n = perft(&next, depth - 1);
            println!("{}: {n}", m.uci(board.chess960));
            total += n;
        }
    }
    let secs = start.elapsed().as_secs_f64();
    println!("\n{total} nodes in {secs:.3}s ({:.0} Mnps)", total as f64 / secs / 1e6);
    Ok(())
}

fn run_epd(_cmd: &str, o: &Options) -> CliResult {
    let file = o.text("file", &o.words.join(" "));
    if file.is_empty() {
        return Err("file is required".into());
    }
    let movetime: u64 = o.get("movetime", 1000)?;
    let threads: usize = o.get("threads", 1)?;

    let content = std::fs::read_to_string(&file).map_err(|e| format!("cannot read {file}: {e}"))?;
    let lines = content.lines();
    let mut solved = 0usize;
    let mut total = 0usize;

    let mut searcher = Searcher::new(64, o.evaluator("net")?);
    searcher.set_threads(threads);

    for line in lines {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        // EPD: four FEN fields (optionally the two move counters), then operations
        // separated by semicolons, such as `bm Nf3 Nc3; id "WAC.001";`.
        let tokens: Vec<&str> = line.split_whitespace().collect();
        if tokens.len() < 4 {
            println!("skipping line with fewer than 4 fields");
            continue;
        }
        let counters = tokens.len() >= 6 && tokens[4..6].iter().all(|t| t.parse::<u32>().is_ok());
        let fields = if counters { 6 } else { 4 };
        let fen = if counters { tokens[..6].join(" ") } else { tokens[..4].join(" ") + " 0 1" };
        let board = Board::from_fen(&fen)?;
        let ops = tokens[fields..].join(" ");
        let best_moves: Vec<String> = ops
            .split(';')
            .filter_map(|op| op.trim().strip_prefix("bm "))
            .flat_map(|m| m.split_whitespace().map(str::to_string).collect::<Vec<_>>())
            .collect();
        let ep_bm = (!best_moves.is_empty()).then(|| best_moves.join(" "));

        // Each position is independent: forget what the previous ones left behind.
        searcher.clear();
        let limits = Limits::movetime(movetime);

        // Search
        let report = searcher.search(&board, &[], limits, |_| {});

        let best_move_uci = report.best.uci(board.chess960);
        let best_move_san = game::san(&board, report.best);

        // Check if best move matches bm
        // SAN may carry a check mark the suite leaves out, or the other way round.
        let plain = |m: &str| m.trim_end_matches(['+', '#', '!', '?']).to_string();
        let passed =
            best_moves.iter().any(|bm| plain(bm) == plain(&best_move_san) || *bm == best_move_uci);

        total += 1;
        if passed {
            solved += 1;
        }

        let status = if passed { "PASS" } else { "FAIL" };
        println!(
            "{}: {} (bm={}, found={}) [{}]",
            total,
            status,
            ep_bm.as_deref().unwrap_or(""),
            best_move_san,
            best_move_uci
        );
    }

    println!("\nsolved {solved} / {total}");
    Ok(())
}

/// Fixed-depth searches: a speed check and a fingerprint of search behaviour.
fn bench(o: &Options) -> CliResult {
    let evaluator = o.evaluator("net")?;
    const FENS: [&str; 6] = [
        START_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "4rrk1/pp1n3p/3q2pQ/2p1pb2/2PP4/2P3N1/P2B2PP/4RRK1 b - - 7 19",
    ];
    let start = Instant::now();
    let mut nodes = 0;
    for fen in FENS {
        let board = Board::from_fen(fen).expect("bench FEN is valid");
        let mut s = Searcher::new(16, evaluator.clone());
        let limits = Limits { depth: Some(12), ..Default::default() };
        nodes += s.search(&board, &[], limits, |_| {}).nodes;
    }
    let secs = start.elapsed().as_secs_f64();
    let nps = nodes as f64 / secs;
    match o.has("json") {
        true => println!("{{\"nodes\":{nodes},\"nps\":{nps:.0}}}"),
        false => println!("{nodes} nodes {nps:.0} nps"),
    }
    Ok(())
}

/// How differently two evaluation networks see the same positions: their static
/// scores, and the move a search with each picks at a fixed depth.
fn compare_nets(o: &Options) -> Result<(), String> {
    let load = |key: &str| -> Result<std::sync::Arc<Network>, String> {
        Ok(std::sync::Arc::new(Network::load(&o.get(key, String::new())?)?))
    };
    let (a, b) = (load("a")?, load("b")?);
    let depth = o.get("depth", 10i32)?;
    let count = o.get("count", 1000usize)?;
    let mut rng = stardust::types::Rng(o.get("seed", 1u64)?.wrapping_mul(0x9E37_79B9) | 1);
    let mut csv = match o.map.get("csv") {
        Some(path) => {
            Some(std::io::BufWriter::new(std::fs::File::create(path).map_err(|e| e.to_string())?))
        }
        None => None,
    };
    let mut player = Searcher::new(16, Evaluator::Nnue(b.clone()));
    let (mut sa, mut sb) = (
        Searcher::new(16, Evaluator::Nnue(a.clone())),
        Searcher::new(16, Evaluator::Nnue(b.clone())),
    );
    let (mut diffs, mut xs, mut ys) = (Vec::new(), Vec::new(), Vec::new());
    let (mut same_move, mut same_ply, mut searched) = (0usize, 0usize, 0usize);
    while xs.len() < count {
        let mut board = selfplay::random_opening(&mut rng, &mut player, 300);
        let plies = rng.below(80);
        for _ in 0..plies {
            let fast = Limits { nodes: Some(2000), ..Default::default() };
            let best = player.search(&board, &[], fast, |_| {}).best;
            if best == stardust::types::Move::NONE {
                break;
            }
            board.make_move(best);
        }
        if board.legal_moves().is_empty() || board.in_check() {
            continue;
        }
        let x = a.evaluate(&a.refresh(&board), &board).score;
        let y = b.evaluate(&b.refresh(&board), &board).score;
        if let Some(f) = csv.as_mut() {
            use std::io::Write;
            writeln!(f, "{x},{y},{}", board.fen()).map_err(|e| e.to_string())?;
        }
        xs.push(x as f64);
        ys.push(y as f64);
        diffs.push((x - y).abs());
        if depth > 0 && xs.len() % 4 == 0 {
            sa.clear();
            sb.clear();
            let limits = || Limits { depth: Some(depth), ..Default::default() };
            let ma = sa.search(&board, &[], limits(), |_| {}).best;
            let mb = sb.search(&board, &[], limits(), |_| {}).best;
            sb.clear();
            let deeper = Limits { depth: Some(depth + 1), ..Default::default() };
            let mb1 = sb.search(&board, &[], deeper, |_| {}).best;
            same_move += (ma == mb) as usize;
            same_ply += (mb == mb1) as usize;
            searched += 1;
        }
    }
    let n = xs.len() as f64;
    let (mx, my) = (xs.iter().sum::<f64>() / n, ys.iter().sum::<f64>() / n);
    let cov: f64 = xs.iter().zip(&ys).map(|(x, y)| (x - mx) * (y - my)).sum();
    let vx: f64 = xs.iter().map(|x| (x - mx).powi(2)).sum();
    let vy: f64 = ys.iter().map(|y| (y - my).powi(2)).sum();
    diffs.sort_unstable();
    let share = |cp: i32| diffs.iter().filter(|&&d| d <= cp).count() as f64 / n * 100.0;
    let sign = xs.iter().zip(&ys).filter(|(x, y)| x.abs() >= 50.0 || y.abs() >= 50.0);
    let (agree, decided) =
        sign.fold((0, 0), |(a, d), (x, y)| (a + (x.signum() == y.signum()) as usize, d + 1));
    println!("{} positions: correlation {:.3}, mean |difference| {:.1} cp, median {} cp, 90th percentile {} cp",
        xs.len(), cov / (vx * vy).sqrt(), diffs.iter().sum::<i32>() as f64 / n, diffs[diffs.len() / 2], diffs[diffs.len() * 9 / 10]);
    println!("within 25 cp {:.1}%, within 50 cp {:.1}%, within 100 cp {:.1}%; same side ahead where either says 50+ cp: {:.1}% of {decided}",
        share(25), share(50), share(100), agree as f64 / decided.max(1) as f64 * 100.0);
    if searched > 0 {
        let pct = |k: usize| k as f64 / searched as f64 * 100.0;
        println!(
            "same move at depth {depth}: {same_move} of {searched} ({:.1}%); --b at depth {depth} and {}: {:.1}%",
            pct(same_move),
            depth + 1,
            pct(same_ply)
        );
    }
    Ok(())
}
