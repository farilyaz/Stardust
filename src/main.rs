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
  blame               the position each search took its score from, for fen|score lines from
                      standard input: --out --nodes --threads --net
  convert             text positions to binary: --data (- for standard input) --out
  worth-eval          search-worthiness probability of --fen with --worth (version 4: --depth --margin --uncertainty)
  depth-check         nodes and time to --depth with and without --worth, and agreement with a
                      search --extra plies deeper, on --count self-play positions (--seed --net)
  compare-nets        how two networks differ on --count self-play positions: static scores and
                      the move each picks at --depth (--a --b --seed --csv)
  gen-worth           search-worthiness labels: --out --count --depth --shallow --seed --threads --tree --decide (4: move labels; 2, 3: older node labels) --worth (champion pruner for the games and --tree positions) --net
  train-nnue          --data --out --hidden --epochs --threads --kings flat|buckets
  nnue-loss           loss of --net on the first --count positions of --data (.bin)
  learn-pruning       as gen-positions, plus --rate; --games counts pairs
                      (--net classic is the hand-written evaluation)
  match               --pairs --movetime (ms) or --nodes --threads --seed --elo0 --elo1
                      --a-net --b-net
  versus              two UCI programs: --a --a-options --b --b-options, rest as above;
                      --tc 10+0.1 plays with clocks instead; --pgn FILE saves the games;
                      --book FILE plays other openings (books/varied.txt)
                      (options look like Threads=1,UCI_Elo=2000)";

type CliResult = Result<(), String>;

pub fn main() {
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
        "gen-worth" => stardust::worth::generate(
            &o.text("out", "worth.bin"),
            o.get("count", 1000usize)?,
            o.get("depth", 16)?,
            o.get("shallow", 6)?,
            o.get("seed", 1)?,
            o.get("threads", 1usize)?,
            o.get("tree", 75usize)?,
            o.get("decide", 0usize)?,
            o.evaluator("net")?,
            match o.text("worth", "").as_str() {
                "" => None,
                path => Some(std::sync::Arc::new(stardust::worth::Worth::load(path)?)),
            },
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
            if let (true, Some(own)) = (w.decides, &w.own) {
                // Version 4: both outputs, in the context given.
                let context = stardust::worth::context(
                    o.get("depth", 6)?,
                    o.get("margin", 0)?,
                    o.get("uncertainty", 0)?,
                );
                let [worthy, safe] = w.probabilities(&own.first(&acc, &board), &context);
                let verdict = w.decide(&own.first(&acc, &board), &context);
                println!("worthy {worthy:.6} safe {safe:.6} {verdict:?}");
                return Ok(());
            }
            let p = w.probability(&acc, &board);
            println!("{p:.6} {:?}", w.judge(p));
            Ok(())
        }
        "learn-pruning" => {
            let rate = o.get("rate", 0.008)?;
            selfplay::learn_pruning(&data("stardust.prune")?, Pruning::builtin(), rate)
                .map_err(|e| e.to_string())
        }
        "pruning-slopes" => {
            let book = selfplay::load_book(&o.text("book", "books/varied.txt"))?;
            let (nudge, hours) = (o.get("nudge", 2.0)?, o.get("hours", 1.0)?);
            selfplay::pruning_slopes(&data("slopes.txt")?, &book, nudge, hours)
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
        // Mentor's opinion of each FEN on standard input, after the position as a training
        // record in hexadecimal, for lab/check_mentor.py; without a file, random weights.
        "mentor-eval" => {
            let net = match o.text("mentor", "").as_str() {
                "" => {
                    let data = stardust::mentor::Mentor::random(
                        o.get("width", 128)?,
                        o.get("blocks", 4)?,
                        o.get("heads", 8)?,
                    );
                    let save = o.text("save", "");
                    if !save.is_empty() {
                        std::fs::write(&save, &data).map_err(|e| format!("{save}: {e}"))?;
                    }
                    stardust::mentor::Mentor::from_bytes(&data)?
                }
                path => stardust::mentor::Mentor::load(path)?,
            };
            let (mut n, start) = (0, std::time::Instant::now());
            for line in std::io::stdin().lines() {
                let line = line.map_err(|e| e.to_string())?;
                let fen = line.split('|').next().unwrap_or("").trim();
                let board = stardust::board::Board::from_fen(fen)?;
                let (score, error) = net.evaluate(&board);
                n += 1;
                if let Some(r) = train::record(&board, 0, 0.5) {
                    let hex: String = r.iter().map(|b| format!("{b:02x}")).collect();
                    println!("{hex} {score:.4} {error:.4}");
                }
            }
            let us = start.elapsed().as_secs_f64() * 1e6 / f64::from(n.max(1));
            eprintln!("{}: {us:.0} microseconds a position", net.describe());
            Ok(())
        }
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
                book: o.0.get("book").map(|p| selfplay::load_book(p)).transpose()?,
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
        "depth-check" => depth_check(o),
        "compare-nets" => compare_nets(o),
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
    let [p0, p1, p2, p3, p4] = t.pairs;
    println!("pairs scoring 0, 1/2, 1, 3/2, 2: {p0} {p1} {p2} {p3} {p4}");
    println!("elo {elo:.1} +/- {err:.1} (95%, from the pair scores), llr {llr:.2}: {verdict}");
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
        stardust::variant::apply(&mut s);
        let limits = Limits { depth: Some(12), ..Default::default() };
        nodes += s.search(&board, &[], limits, |_| {}).nodes;
    }
    let secs = start.elapsed().as_secs_f64();
    println!("{nodes} nodes {:.0} nps", nodes as f64 / secs);
}

/// Does a search-worthiness model buy depth? Each position is searched to the
/// same depth with and without it, and once more without it a few plies
/// deeper as a reference for the move.
fn depth_check(o: &Options) -> Result<(), String> {
    let worth = std::sync::Arc::new(stardust::worth::Worth::load(&o.get("worth", String::new())?)?);
    let depth = o.get("depth", 14i32)?;
    let extra = o.get("extra", 3i32)?;
    let count = o.get("count", 40usize)?;
    let mode = o.get("mode", 0u8)?;
    let random = o.get("random", 400u64)?;
    let prune_depth = o.get("prune-depth", 4i32)?;
    let mut rng = stardust::types::Rng(o.get("seed", 1u64)?.wrapping_mul(0x9E37_79B9) | 1);
    let evaluator = match o.0.get("net") {
        Some(path) => Evaluator::Nnue(std::sync::Arc::new(Network::load(path)?)),
        None => Evaluator::builtin(),
    };
    let mut player = Searcher::new(16, evaluator.clone());
    let search = |board: &Board, d: i32, model: bool| {
        let mut s = Searcher::new(64, evaluator.clone());
        if model {
            s.worth = Some(worth.clone());
            s.worth_mode = mode;
            s.worth_random = random;
            s.worth_prune_depth = prune_depth;
        }
        let start = Instant::now();
        let r = s.search(board, &[], Limits { depth: Some(d), ..Default::default() }, |_| {});
        (r.nodes, start.elapsed().as_secs_f64(), r.best)
    };
    let (mut n0, mut n1, mut t0, mut t1, mut agree0, mut agree1, mut done) =
        (0, 0, 0.0, 0.0, 0, 0, 0);
    // One ply less without the model: the cheap way to save nodes, to compare with.
    let (mut n_less, mut t_less, mut agree_less) = (0, 0.0, 0);
    while done < count {
        let mut board = selfplay::random_opening(&mut rng, &mut player, 300);
        let plies = 4 + rng.below(50);
        for _ in 0..plies {
            let fast = Limits { nodes: Some(3000), ..Default::default() };
            let best = player.search(&board, &[], fast, |_| {}).best;
            if best == stardust::types::Move::NONE {
                break;
            }
            board.make_move(best);
        }
        if board.legal_moves().is_empty() {
            continue;
        }
        let (a, ta, ma) = search(&board, depth, false);
        let (b, tb, mb) = search(&board, depth, true);
        let (c, tc, mc) = search(&board, depth - 1, false);
        let (_, _, reference) = search(&board, depth + extra, false);
        n_less += c;
        t_less += tc;
        agree_less += (mc == reference) as usize;
        n0 += a;
        n1 += b;
        t0 += ta;
        t1 += tb;
        agree0 += (ma == reference) as usize;
        agree1 += (mb == reference) as usize;
        done += 1;
    }
    println!(
        "depth {depth}, {count} positions: nodes {:.3}x, time {:.3}x with the model; \
         same move as depth {}: {agree0} without, {agree1} with",
        n1 as f64 / n0 as f64,
        t1 / t0,
        depth + extra
    );
    println!(
        "  one ply less without the model: nodes {:.3}x, time {:.3}x; same move {agree_less}",
        n_less as f64 / n0 as f64,
        t_less / t0
    );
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
    let mut csv = match o.0.get("csv") {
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
