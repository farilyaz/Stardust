//! Data for a search-worthiness model: does searching this position deeper
//! change its score? Positions come from fast self-play games. Each is searched
//! from an empty table to a fixed depth, and the score at every iteration is
//! kept, so a model can learn which positions hide something (a sacrifice, a
//! defence) and which are settled, whether quiet, won or lost.
//!
//! Output, one line per position: FEN, static score, the network's predicted
//! error, then the search score at depths 1 to `depth`, all for the side to move.
use crate::board::Board;
use crate::eval::Evaluator;
use crate::search::{Limits, Searcher};
use crate::selfplay::random_opening;
use crate::types::Rng;
use std::io::Write;

pub fn generate(
    out: &str,
    positions: usize,
    depth: i32,
    seed: u64,
    evaluator: Evaluator,
) -> std::io::Result<()> {
    let mut file = std::io::BufWriter::new(std::fs::File::create(out)?);
    let mut rng = Rng(seed);
    let mut player = Searcher::new(16, evaluator.clone());
    let mut probe = Searcher::new(16, evaluator.clone());
    let mut done = 0;
    while done < positions {
        let mut board = random_opening(&mut rng, &mut player, 300);
        for ply in 0..160 {
            if board.legal_moves().is_empty()
                || board.halfmove >= 100
                || board.insufficient_material()
            {
                break;
            }
            if ply % 3 == 0 && !board.in_check() {
                write_sample(&mut file, &board, &mut probe, depth, &evaluator)?;
                done += 1;
                if done % 500 == 0 {
                    file.flush()?;
                    eprintln!("{done} positions");
                }
            }
            let fast = Limits { nodes: Some(3000), ..Default::default() };
            let best = player.search(&board, &[], fast, |_| {}).best;
            board.make_move(best);
        }
    }
    file.flush()
}

fn write_sample(
    file: &mut impl Write,
    board: &Board,
    probe: &mut Searcher,
    depth: i32,
    evaluator: &Evaluator,
) -> std::io::Result<()> {
    let (mut score, mut error) = (0, 0);
    if let Some(net) = evaluator.network() {
        let e = net.evaluate(&net.refresh(board), board);
        (score, error) = (e.score, e.uncertainty);
    }
    probe.clear();
    let mut scores = Vec::new();
    let limits = Limits { depth: Some(depth), ..Default::default() };
    probe.search(board, &[], limits, |r| scores.push(r.score));
    let scores: Vec<String> = scores.iter().map(|s| s.to_string()).collect();
    writeln!(file, "{},{score},{error},{}", board.fen(), scores.join(","))
}
