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
    // Seen once before, a position may still come again; seen twice, it is a draw.
    assert!(s.search(&board, &history, limits.clone(), |_| {}).score > 300);
    history.splice(0..0, history.clone());
    s.clear();
    assert_eq!(s.search(&board, &history, limits.clone(), |_| {}).score, 0);
    s.clear();
    assert!(s.search(&board, &[], limits, |_| {}).score > 300);
}

#[test]
fn clock_respects_move_overhead() {
    // Default overhead (30 ms) is the historic behaviour.
    let standard = Limits::clock(2000, 0, None, 30);
    assert_eq!(standard.hard, Some(Duration::from_millis(345)));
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
fn looks_at_every_move_even_without_time() {
    // The queen hangs and the first legal moves listed are poor: no time is no excuse.
    let board = Board::from_fen("4k3/8/8/3q4/8/4N3/8/4K3 w - - 0 1").unwrap();
    let mut s = Searcher::new(8, Evaluator::Classic);
    s.stop.store(true, std::sync::atomic::Ordering::Relaxed);
    let limits =
        Limits { soft: Some(Duration::ZERO), hard: Some(Duration::ZERO), ..Default::default() };
    assert_eq!(s.search(&board, &[], limits, |_| {}).best, board.parse_uci("e3d5").unwrap());
}

#[test]
fn a_forced_move_takes_little_time() {
    let board = Board::from_fen("k7/8/1K6/8/8/8/8/1R6 b - - 0 1").unwrap();
    assert_eq!(board.legal_moves().len(), 1);
    let mut s = Searcher::new(8, Evaluator::Classic);
    let r = s.search(&board, &[], Limits::clock(600_000, 0, None, 30), |_| {});
    assert!(r.time < Duration::from_secs(5), "{:?}", r.time);
}

#[test]
fn respects_node_limit() {
    let mut s = Searcher::new(8, Evaluator::Classic);
    let limits = Limits { nodes: Some(5000), ..Default::default() };
    let r = s.search(&Board::startpos(), &[], limits, |_| {});
    assert!(r.nodes <= 5001 && !r.best.is_none());
}

#[test]
fn searchmoves_restricts_the_root() {
    // Winning the queen with e3d5 is best, but only the king moves may be searched.
    let board = Board::from_fen("4k3/8/8/3q4/8/4N3/8/4K3 w - - 0 1").unwrap();
    let allowed: Vec<_> = ["e1f1", "e1f2"].iter().map(|m| board.parse_uci(m).unwrap()).collect();
    let mut s = Searcher::new(8, Evaluator::Classic);
    let limits = Limits { depth: Some(6), searchmoves: allowed.clone(), ..Default::default() };
    let r = s.search(&board, &[], limits, |_| {});
    assert!(allowed.contains(&r.best), "best move {:?} is not in searchmoves", r.best);
}

#[test]
fn stops_once_the_requested_mate_is_found() {
    let board =
        Board::from_fen("r2qkb1r/pp2nppp/3p4/2pNN1B1/2BnP3/3P4/PPP2PPP/R2bK2R w KQkq - 1 1")
            .unwrap();
    let mut s = Searcher::new(8, Evaluator::Classic);
    let limits = Limits { mate: Some(2), ..Default::default() };
    let r = s.search(&board, &[], limits, |_| {});
    assert_eq!(mate_in(r.score), Some(2));
    assert!(r.depth < 20, "search went on to depth {} after finding the mate", r.depth);
}

/// Searches with `lines` MultiPV lines and returns the last depth's lines, and the result.
fn multipv(fen: &str, lines: usize, depth: i32) -> (Board, Vec<Report>, Report) {
    let board = Board::from_fen(fen).unwrap();
    let mut s = Searcher::new(8, Evaluator::Classic);
    s.multipv = lines;
    let mut seen = Vec::new();
    let limits = Limits { depth: Some(depth), ..Default::default() };
    let r = s.search(&board, &[], limits, |r| seen.push(r.clone()));
    seen.retain(|l| l.depth == depth);
    (board, seen, r)
}

#[test]
fn multipv_reports_ranked_distinct_lines() {
    let (_, lines, r) = multipv("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 3, 6);
    assert_eq!(lines.iter().map(|l| l.multipv).collect::<Vec<_>>(), [1, 2, 3]);
    let firsts: Vec<_> = lines.iter().map(|l| l.pv[0]).collect();
    assert!(firsts[0] != firsts[1] && firsts[1] != firsts[2] && firsts[0] != firsts[2]);
    assert!(lines.iter().all(|l| l.best == l.pv[0]));
    assert!(lines.windows(2).all(|w| w[0].score >= w[1].score));
    assert_eq!((r.best, r.score), (lines[0].best, lines[0].score));
}

#[test]
fn multipv_second_line_leaves_out_the_best_move() {
    // Only Nxd5 wins the queen: the second line must be something else, and worse.
    let (b, lines, r) = multipv("4k3/8/8/3q4/8/4N3/8/4K3 w - - 0 1", 2, 6);
    let take = b.parse_uci("e3d5").unwrap();
    assert_eq!((r.best, lines.len()), (take, 2));
    assert!(lines[1].best != take && lines[1].score < lines[0].score - 500);
}

#[test]
fn multipv_stops_at_the_number_of_legal_moves() {
    // The king has three moves; asking for ten lines gives three.
    let (_, lines, _) = multipv("7k/8/8/8/8/8/8/K7 w - - 0 1", 10, 4);
    assert_eq!(lines.iter().map(|l| l.multipv).collect::<Vec<_>>(), [1, 2, 3]);
}

#[test]
fn multipv_lines_come_from_searchmoves_only() {
    let board = Board::startpos();
    let allowed: Vec<_> = ["a2a3", "h2h3"].iter().map(|m| board.parse_uci(m).unwrap()).collect();
    let mut s = Searcher::new(8, Evaluator::Classic);
    s.multipv = 4;
    let mut seen = Vec::new();
    let limits = Limits { depth: Some(5), searchmoves: allowed.clone(), ..Default::default() };
    s.search(&board, &[], limits, |r| seen.push(r.clone()));
    seen.retain(|l| l.depth == 5);
    assert_eq!(seen.len(), 2);
    assert!(seen.iter().all(|l| allowed.contains(&l.best)));
}

/// `stardust epd` solves every position with one searcher, cleared in between.
#[test]
fn a_cleared_searcher_searches_like_a_new_one() {
    let fens = [
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    ];
    let mut reused = Searcher::new(4, Evaluator::builtin());
    for fen in fens {
        let board = Board::from_fen(fen).unwrap();
        let limits = || Limits { depth: Some(7), ..Default::default() };
        let fresh = Searcher::new(4, Evaluator::builtin()).search(&board, &[], limits(), |_| {});
        reused.clear();
        let again = reused.search(&board, &[], limits(), |_| {});
        assert_eq!((again.best, again.score, again.nodes), (fresh.best, fresh.score, fresh.nodes));
    }
}
