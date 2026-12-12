use stardust::board::Board;
use stardust::eval::Evaluator;
use stardust::search::{mate_in, Limits, Report, Searcher};
use std::time::Duration;

fn go(fen: &str, depth: i32) -> (Board, Report) {
    let board = Board::from_fen(fen).unwrap();
    let mut s = Searcher::new(8, Evaluator::Classic);
    let limits = Limits { depth: Some(depth), ..Default::default() };
    let r = s.search(&board, &[], limits, |_| {});
    (board, r)
}

#[test]
fn finds_mates() {
    let (b, r) = go("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1", 4);
    assert_eq!((r.best, mate_in(r.score)), (b.parse_uci("a1a8").unwrap(), Some(1)));
    let (_, r) = go("r2qkb1r/pp2nppp/3p4/2pNN1B1/2BnP3/3P4/PPP2PPP/R2bK2R w KQkq - 1 1", 8);
    assert_eq!(mate_in(r.score), Some(2));
}

#[test]
fn wins_material_and_handles_terminal_positions() {
    let (b, r) = go("4k3/8/8/3q4/8/4N3/8/4K3 w - - 0 1", 6);
    assert_eq!(r.best, b.parse_uci("e3d5").unwrap());
    let (_, r) = go("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", 5);
    assert!(r.best.is_none());
}

#[test]
fn sees_repetition_as_a_draw() {
    // A winning position in which every move repeats an earlier one.
    let board = Board::from_fen("7k/8/8/8/8/8/8/KQ6 w - - 90 100").unwrap();
    let mut history = vec![0; 5];
    for &m in board.legal_moves().iter() {
        let mut next = board;
        next.make_move(m);
        history.splice(0..0, [next.hash, 0]);
    }
    let mut s = Searcher::new(8, Evaluator::Classic);
    let limits = Limits { depth: Some(3), ..Default::default() };
    assert_eq!(s.search(&board, &history, limits.clone(), |_| {}).score, 0);
    s.clear();
    assert!(s.search(&board, &[], limits, |_| {}).score > 300);
}

#[test]
fn clock_respects_move_overhead() {
    // Default overhead (30 ms) is the historic behaviour.
    let standard = Limits::clock(2000, 0, None, 30);
    assert_eq!(standard.hard, Some(Duration::from_millis(234)));
    // A larger reserve leaves less time to search with.
    let reserved = Limits::clock(2000, 0, None, 500);
    assert!(reserved.soft < standard.soft && reserved.hard < standard.hard);
    // No reserve uses the full clock.
    let unreserved = Limits::clock(2000, 0, None, 0);
    assert!(unreserved.hard > standard.hard);
    // An overhead beyond the remaining time still yields a minimal budget.
    assert_eq!(Limits::clock(100, 0, None, 5000).hard, Some(Duration::from_millis(1)));
}

#[test]
fn respects_node_limit() {
    let mut s = Searcher::new(8, Evaluator::Classic);
    let limits = Limits { nodes: Some(5000), ..Default::default() };
    let r = s.search(&Board::startpos(), &[], limits, |_| {});
    assert!(r.nodes <= 5001 && !r.best.is_none());
}
