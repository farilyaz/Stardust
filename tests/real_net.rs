//! Checks that a network's quick updates give exactly what starting afresh gives, through the
//! search itself. With NET=path the check runs on that network, else on the built-in one.
use stardust::board::Board;
use stardust::eval::Evaluator;
use stardust::nnue::{Accumulator, Network, RefreshCache};
use stardust::types::Rng;
use std::sync::Arc;

#[test]
fn quick_updates_equal_a_fresh_start() {
    let net = match std::env::var("NET") {
        Ok(path) => Evaluator::Nnue(Arc::new(Network::load(&path).unwrap())),
        Err(_) => Evaluator::builtin(),
    };
    let Some(net) = net.network() else { return };
    let mut rng = Rng(11);
    let starts = [
        stardust::board::START_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/PPPk4/8/8/8/8/4Kppp/8 w - - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "bqnb1rkr/pp3ppp/3ppn2/2p5/5P2/P2P4/NPP1P1PP/BQ1BNRKR w HFhf - 2 9",
    ];
    let (mut seen, mut special) = (0, 0);
    for game in 0..60 {
        let mut board = Board::from_fen(starts[game % starts.len()]).unwrap();
        let mut cache = RefreshCache::default();
        let mut acc = net.refresh(&board);
        for _ in 0..80 {
            let moves = board.legal_moves();
            if moves.is_empty() {
                break;
            }
            let odd: Vec<_> = moves
                .iter()
                .copied()
                .filter(|m| m.is_castle() || m.is_ep() || m.promotion().is_some())
                .collect();
            let m = if odd.is_empty() || rng.below(3) == 0 {
                moves[rng.below(moves.len())]
            } else {
                special += 1;
                odd[rng.below(odd.len())]
            };
            let mut next = board;
            next.make_move(m);
            let mut quick = Accumulator::default();
            net.update(&acc, &board, &next, &mut quick, &mut cache);
            let (a, b) = (net.evaluate(&quick, &next), net.evaluate(&net.refresh(&next), &next));
            assert_eq!((a.score, a.uncertainty), (b.score, b.uncertainty), "{}", next.fen());
            (acc, board) = (quick, next);
            seen += 1;
        }
    }
    assert!(seen > 2000 && special > 100, "{seen} {special}");
}
