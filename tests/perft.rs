use stardust::board::{Board, START_FEN};
use stardust::movegen::perft;
use std::process::{Command, Output};

const CASES: &[(&str, &[u64])] = &[
    (START_FEN, &[20, 400, 8902, 197_281, 4_865_609]),
    (
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        &[48, 2039, 97_862, 4_085_603],
    ),
    ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", &[14, 191, 2812, 43_238, 674_624]),
    ("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", &[6, 264, 9467, 422_333]),
    ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", &[44, 1486, 62_379, 2_103_487]),
    (
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        &[46, 2079, 89_890, 3_894_594],
    ),
    // Chess960
    (
        "bqnb1rkr/pp3ppp/3ppn2/2p5/5P2/P2P4/NPP1P1PP/BQ1BNRKR w HFhf - 2 9",
        &[21, 528, 12_189, 326_672],
    ),
];

#[test]
fn perft_matches_published_counts() {
    for (fen, counts) in CASES {
        let board = Board::from_fen(fen).unwrap();
        for (i, &n) in counts.iter().enumerate() {
            assert_eq!(perft(&board, i as u32 + 1), n, "{fen} depth {}", i + 1);
        }
    }
}

fn perft_cli(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_stardust")).arg("perft").args(args).output().unwrap()
}

#[test]
fn perft_cli_rejects_bad_depths() {
    for depth in ["abc", "-1", "4294967296"] {
        let out = perft_cli(&[depth]);
        assert_eq!(out.status.code(), Some(1), "{depth}");
        assert!(out.stdout.is_empty(), "{depth}");
        let error = String::from_utf8_lossy(&out.stderr);
        assert!(error.contains(&format!("perft: bad depth {depth}")), "{error}");
    }
}

#[test]
fn perft_cli_accepts_default_depth_zero_and_a_fen() {
    let (fen, counts) = CASES[1];
    for (args, nodes) in [(&[][..], 4_865_609), (&["0"], 0), (&["2", fen], counts[1])] {
        let out = perft_cli(args);
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let text = String::from_utf8_lossy(&out.stdout);
        assert!(text.contains(&format!("\n{nodes} nodes ")), "{text}");
    }
}

fn check_consistency(board: &Board, depth: u32) {
    assert_eq!(board.hash, board.compute_hash(), "{}", board.fen());
    let reparsed = Board::from_fen(&board.fen()).unwrap();
    assert_eq!(reparsed.hash, board.hash, "{}", board.fen());
    let moves = board.legal_moves();
    let noisy = board.noisy_moves();
    let expected = moves.iter().filter(|m| !m.is_quiet()).count();
    assert_eq!(noisy.len(), expected, "{}", board.fen());
    if depth > 0 {
        for &m in moves.iter() {
            let mut next = *board;
            next.make_move(m);
            check_consistency(&next, depth - 1);
        }
    }
}

#[test]
fn incremental_state_matches_rebuilt_state() {
    for (fen, _) in CASES {
        check_consistency(&Board::from_fen(fen).unwrap(), 2);
    }
}

#[test]
fn rejects_bad_fens() {
    for fen in [
        "",
        "8/8/8/8/8/8/8/8 w - - 0 1",
        "k7/8/8/8/8/8/8/K6R w K - 0 1 x",
        "k6R/8/8/8/8/8/8/K7 w - - 0 1",
        "QQQQQQQQ/QQQQ4/k7/8/8/8/8/K7 w - - 0 1",
        "9/8/8/8/8/8/8/8 w - -",
        "4k3/8/8/8/8/8/8/P3K3 w - - 0 1",
    ] {
        // The third case is valid apart from an ignored trailing field.
        assert_eq!(Board::from_fen(fen).is_ok(), fen.ends_with('x'), "{fen}");
    }
}

#[test]
fn static_exchange() {
    for (fen, mv, ok) in [
        ("4k3/8/3p4/4p3/8/5N2/8/4K3 w - - 0 1", "f3e5", false),
        ("4k3/8/8/4p3/8/5N2/8/4K3 w - - 0 1", "f3e5", true),
        ("4k3/8/3p4/4p3/3P4/5N2/8/4K3 w - - 0 1", "d4e5", true),
        ("4k3/4r3/8/4p3/8/8/4R3/4RK2 w - - 0 1", "e2e5", true),
    ] {
        let b = Board::from_fen(fen).unwrap();
        assert_eq!(b.see_ge(b.parse_uci(mv).unwrap(), 0), ok, "{fen} {mv}");
    }
}
