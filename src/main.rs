use stardust::arena::{self, Arena, Limit, Spec, VersusOptions};
use stardust::board::{Board, START_FEN};
use stardust::eval::Evaluator;
use stardust::game;
use stardust::movegen::perft;
use stardust::nnue::Network;
use stardust::pruning::Pruning;
use stardust::search::{Limits, Searcher};
use stardust::selfplay::{self, DataOptions, MatchOptions, Player, Tally};
use stardust::train;
use stardust::worth::Worth;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

const USAGE: &str = "usage: stardust [command] [--option value ...]
  uci                 talk to a chess GUI (default)
  serve               play in a browser: --port --net --threads
                      --engines path,path (extra Arena opponents)
  bench               fixed search benchmark
  perft <depth> [fen] count legal move sequences
  gen-positions       NNUE data: --out (.bin for binary) --games --nodes --threads --seed --net
                      --syzygy (tablebase folder: ends games early)
  score-games         score fen|result lines from standard input with Stardust's search:
                      --out --nodes --threads --net (quiet positions, binary)
  convert             text positions to binary: --data (- for standard input) --out
  worth-eval          search-worthiness probability of --fen with --worth
  gen-worth           search-worthiness labels: --out --count --depth --shallow --seed --threads --net
  train-nnue          --data --out --hidden --epochs --threads --kings flat|buckets
  nnue-loss           loss of --net on the first --count positions of --data (.bin)
  learn-pruning       as gen-positions, plus --rate; --games counts pairs
                      (--net classic is the hand-written evaluation)
  match               --pairs --movetime (ms) or --nodes --threads --seed --elo0 --elo1
                      --a-net --b-net
  versus              two UCI programs: --a --a-options --b --b-options, rest as above;
                      --tc 10+0.1 plays with clocks instead; --pgn FILE saves the games
                      (options look like Threads=1,UCI_Elo=2000)";

type CliResult = Result<(), String>;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let rest = args.get(1..).unwrap_or(&[]);
    let result = match args.first().map(String::as_str) {
        None | Some("uci") => {
            stardust::uci::run();
            Ok(())
        }
        Some("bench") => {
            bench();
            Ok(())
        }
        Some("perft") => run_perft(rest),
        Some(cmd) => Options::parse(rest).and_then(|o| run(cmd, &o)),
    };
    if let Err(e) = result {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

struct Options(HashMap<String, String>);

impl Options {
    fn parse(args: &[String]) -> Result<Self, String> {
        let mut map = HashMap::new();
        for pair in args.chunks(2) {
            match pair {
                [k, v] if k.starts_with("--") => map.insert(k[2..].to_string(), v.clone()),
                _ => return Err(format!("expected --option value, found {}", pair.join(" "))),
            };
        }
        Ok(Options(map))
    }
    fn get<T: std::str::FromStr>(&self, key: &str, default: T) -> Result<T, String> {
        match self.0.get(key) {
            None => Ok(default),
            Some(v) => v.parse().map_err(|_| format!("bad value for --{key}")),
        }
    }
    fn text(&self, key: &str, default: &str) -> String {
        self.0.get(key).cloned().unwrap_or(default.into())
    }
    fn evaluator(&self, key: &str) -> Result<Evaluator, String> {
        match self.0.get(key) {
            None => Ok(Evaluator::builtin()),
            Some(name) if name == "classic" => Ok(Evaluator::Classic),
            Some(path) => Network::load(path).map(|n| Evaluator::Nnue(Arc::new(n))),
        }
    }
    fn player(&self, name: &str) -> Result<Player, String> {
        Ok(Player { evaluator: self.evaluator(&format!("{name}-net"))? })
    }
}

fn run(cmd: &str, o: &Options) -> CliResult {
    let threads = o.get("threads", 4usize)?.max(1);
    let data = |out: &str| -> Result<DataOptions, String> {
        // Tablebases end self-play games early once few pieces are left.
        if let Some(path) = o.0.get("syzygy") {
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
        "score-games" => selfplay::score_games(&data("scored.bin")?).map_err(|e| e.to_string()),
        "convert" => {
            train::convert(&o.text("data", "positions.txt"), &o.text("out", "positions.bin"))
        }
        "gen-worth" => stardust::worth::generate(
            &o.text("out", "worth.bin"),
            o.get("count", 1000usize)?,
            o.get("depth", 16)?,
            o.get("shallow", 6)?,
            o.get("seed", 1)?,
            o.get("threads", 1usize)?,
            o.evaluator("net")?,
        )
        .map_err(|e| e.to_string()),
        "worth-eval" => {
            let w = stardust::worth::Worth::load(&o.text("worth", "stardust.worth"))?;
            let board = stardust::board::Board::from_fen(
                &o.text("fen", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
            )?;
            let acc = match &w.own {
                Some(own) => own.ft.refresh(&board),
                None => o.evaluator("net")?.network().ok_or("needs an NNUE")?.refresh(&board),
            };
            let p = w.probability(&acc, &board);
            println!("{p:.6} {:?}", w.judge(p));
            Ok(())
        }
        "learn-pruning" => {
            let rate = o.get("rate", 0.008)?;
            selfplay::learn_pruning(&data("stardust.prune")?, Pruning::builtin(), rate)
                .map_err(|e| e.to_string())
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
        "versus" => {
            let spec = |name: &str| {
                let options = o.text(&format!("{name}-options"), "");
                Spec::parse(&o.text(name, "stardust"), &options)
            };
            let limit = match (o.get("nodes", 0u64)?, o.0.get("tc")) {
                (n, _) if n > 0 => Limit::Nodes(n),
                // Seconds plus increment, such as 10+0.1.
                (_, Some(tc)) => {
                    let (base, inc) = tc.split_once('+').unwrap_or((tc, "0"));
                    let ms = |x: &str| x.parse::<f64>().map(|s| (s * 1000.0) as u64);
                    Limit::Clock(
                        ms(base).map_err(|_| "bad --tc")?,
                        ms(inc).map_err(|_| "bad --tc")?,
                    )
                }
                _ => Limit::Time(o.get("movetime", 50)?),
            };
            let options = VersusOptions {
                pairs: o.get("pairs", 100)?,
                limit,
                threads,
                seed: o.get("seed", 1)?,
                elo0: o.get("elo0", 0.0)?,
                elo1: o.get("elo1", 10.0)?,
                pgn: o.0.get("pgn").cloned(),
            };
            let t = arena::versus(&spec("a"), &spec("b"), &options)?;
            report(&t, options.elo0, options.elo1);
            Ok(())
        }
        "match" => {
            let limits = match o.get("nodes", 0u64)? {
                0 => Limits::movetime(o.get("movetime", 50)?),
                n => Limits { nodes: Some(n), ..Default::default() },
            };
            let options = MatchOptions {
                pairs: o.get("pairs", 100)?,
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
        "epd" => run_epd(cmd, o),
        _ => Err(format!("unknown command {cmd}\n{USAGE}")),
    }
}

fn report(t: &Tally, elo0: f64, elo1: f64) {
    let (elo, err) = t.elo();
    let llr = t.llr(elo0, elo1);
    let verdict = match llr {
        l if l >= 2.944 => "stronger (SPRT passed)",
        l if l <= -2.944 => "not stronger (SPRT failed)",
        _ => "inconclusive",
    };
    println!("wins {} draws {} losses {}", t.wins, t.draws, t.losses);
    println!("elo {elo:.1} +/- {err:.1}, llr {llr:.2}: {verdict}");
}

fn run_perft(args: &[String]) -> CliResult {
    let depth: u32 = args.first().and_then(|d| d.parse().ok()).unwrap_or(5);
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
    let file = o.text("file", "");
    if file.is_empty() {
        return Err("file is required".into());
    }
    let movetime: u64 = o.get("movetime", 1000)?;
    let threads: usize = o.get("threads", 1)?;
    let worth_file = o.text("worth", "");
    let worth_model =
        if !worth_file.is_empty() { Some(Arc::new(Worth::load(&worth_file)?)) } else { None };

    let content = std::fs::read_to_string(&file).map_err(|e| format!("cannot read {file}: {e}"))?;
    let lines = content.lines();
    let mut solved = 0usize;
    let mut total = 0usize;

    let evaluator = Evaluator::builtin();

    for line in lines {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        let tokens: Vec<&str> = line.split_whitespace().collect();
        // FEN is first 6 tokens
        if tokens.len() < 6 {
            println!("skipping line with fewer than 6 tokens");
            continue;
        }
        let fen = tokens[..6].join(" ");
        let ops = &tokens[6..];
        let board = Board::from_fen(&fen)?;

        // Parse operations: bm <move>
        let mut ep_bm: Option<String> = None;
        let mut i = 0;
        while i + 1 < ops.len() {
            let key = ops[i];
            let value = ops[i + 1];
            if key == "bm" {
                ep_bm = Some(value.to_string());
            }
            i += 2;
        }

        // Set up searcher
        let mut searcher = Searcher::new(64, evaluator.clone());
        searcher.set_threads(threads);
        if let Some(ref w) = worth_model {
            searcher.worth = Some(w.clone());
        }
        let limits = Limits::movetime(movetime);

        // Search
        let report = searcher.search(&board, &[], limits, |_| {});

        let best_move_uci = report.best.uci(board.chess960);
        let best_move_san = game::san(&board, report.best);

        // Check if best move matches bm
        let mut passed = false;
        if let Some(ref bm) = ep_bm {
            // Compare SAN
            if best_move_san == *bm {
                passed = true;
            } else {
                // Try UCI comparison as fallback
                if best_move_uci == *bm {
                    passed = true;
                }
            }
        }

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
fn bench() {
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
        let mut s = Searcher::new(16, Evaluator::builtin());
        let limits = Limits { depth: Some(12), ..Default::default() };
        nodes += s.search(&board, &[], limits, |_| {}).nodes;
    }
    let secs = start.elapsed().as_secs_f64();
    println!("{nodes} nodes {:.0} nps", nodes as f64 / secs);
}
