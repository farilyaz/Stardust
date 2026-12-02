use stardust::board::{Board, START_FEN};
use stardust::movegen::perft;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("perft") => run_perft(&args[1..]),
        _ => eprintln!("usage: stardust perft <depth> [fen]"),
    }
}

fn run_perft(args: &[String]) {
    let depth: u32 = args.first().and_then(|d| d.parse().ok()).unwrap_or(5);
    let fen = if args.len() > 1 { args[1..].join(" ") } else { START_FEN.into() };
    let board = match Board::from_fen(&fen) {
        Ok(b) => b,
        Err(e) => return eprintln!("invalid FEN: {e}"),
    };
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
}
