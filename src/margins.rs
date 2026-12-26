//! How far a search's score lies from the static score, for setting the pruning margins from
//! measurement (RESEARCH-V4.md): one line a position.
use crate::eval::Evaluator;
use crate::search::{is_mate, Limits, Searcher};
use crate::types::*;
use std::io::Write;

/// Reads positions (`fen` or `fen|...`), plays up to three random moves on each, as a search
/// does, and writes the static score, the expected error, the number of pieces and the scores
/// of searches one ply deep, two plies, and so on.
pub fn run(input: &str, output: &str, depth: i32, seed: u64, e: &Evaluator) -> Result<(), String> {
    let net = e.network().ok_or("needs a network")?;
    let text = std::fs::read_to_string(input).map_err(|e| format!("{input}: {e}"))?;
    let file = std::fs::File::create(output).map_err(|e| format!("{output}: {e}"))?;
    let mut out = std::io::BufWriter::new(file);
    let mut searcher = Searcher::new(8, e.clone());
    let mut rng = Rng(seed);
    for line in text.lines() {
        let fen = line.split('|').next().unwrap_or("").trim();
        let Ok(mut board) = crate::board::Board::from_fen(fen) else { continue };
        for _ in 0..rng.below(4) {
            let moves = board.legal_moves();
            if !moves.is_empty() {
                board.make_move(moves[rng.below(moves.len())]);
            }
        }
        if board.in_check() || board.legal_moves().is_empty() {
            continue;
        }
        let still = net.evaluate(&net.refresh(&board), &board);
        searcher.clear();
        let mut scores = Vec::new();
        let limits = Limits { depth: Some(depth), ..Default::default() };
        searcher.search(&board, &[], limits, |r| scores.push(r.score));
        if scores.len() < depth as usize || scores.iter().any(|&s| is_mate(s)) {
            continue;
        }
        let scores: Vec<String> = scores.iter().map(|s| s.to_string()).collect();
        let pieces = board.occ().count_ones();
        writeln!(out, "{} {} {pieces} {}", still.score, still.uncertainty, scores.join(" "))
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}
