//! Are the network's mistakes shared within one search tree? Writes, for positions met inside
//! searches, the final layers, the score, and what deeper searches of that position say.
use crate::eval::Evaluator;
use crate::nnue::{NOTE, NOTING, WIDE};
use crate::search::{is_mate, Limits, Searcher};
use std::io::Write;

const DEPTHS: [i32; 5] = [1, 2, 4, 6, 8];

pub fn run(
    net: Evaluator,
    out: &str,
    roots: usize,
    skip: usize,
    root_nodes: u64,
    label_nodes: u64,
    keep: usize,
) -> Result<(), String> {
    let book = crate::selfplay::load_book("books/natural.txt")?;
    let mut file = std::io::BufWriter::new(std::fs::File::create(out).map_err(|e| e.to_string())?);
    let mut wide = std::io::BufWriter::new(std::fs::File::create(format!("{out}.wide")).map_err(|e| e.to_string())?);
    let mut player = Searcher::new(16, net.clone());
    let mut judge = Searcher::new(4, net.clone());
    let nodes = |n| Limits { nodes: Some(n), ..Default::default() };
    for i in skip..skip + roots {
        player.clear();
        player.keep = 0;
        let mut board = book[(i * 37) % book.len()];
        let mut keys = vec![];
        for _ in 0..4 + (i * 29) % 70 {
            if board.legal_moves().is_empty() || board.halfmove > 60 {
                break;
            }
            let m = player.search(&board, &keys, nodes(3000), |_| {}).best;
            keys.push(board.hash);
            board.make_move(m);
        }
        if board.legal_moves().len() < 3 || board.in_check() {
            continue;
        }
        player.keep = keep;
        player.forget_met();
        let report = player.search(&board, &keys, nodes(root_nodes), |_| {});
        if report.score.abs() > 600 {
            continue;
        }
        for m in std::mem::take(&mut player.met) {
            let Some(network) = net.network() else { return Err("needs a network".into()) };
            let acc = network.refresh(&m.board);
            NOTING.with(|n| n.set(true));
            let e = network.evaluate(&acc, &m.board);
            NOTING.with(|n| n.set(false));
            judge.clear();
            let mut at = [i32::MAX; DEPTHS.len()];
            let end = judge.search(&m.board, &[], nodes(label_nodes), |r| {
                if let Some(k) = DEPTHS.iter().position(|&d| d == r.depth) {
                    at[k] = r.score
                }
            });
            if is_mate(end.score) || end.score.abs() > 2000 {
                continue;
            }
            let quiet = m.board.kind_at(end.best.to()).is_none();
            WIDE.with(|w| wide.write_all(&w.borrow()).unwrap());
            NOTE.with(|n| {
                let (b, f) = &*n.borrow();
                let head = [
                    i as i32,
                    *b as i32,
                    m.board.stm.idx() as i32,
                    m.ply as i32,
                    m.depth,
                    m.beta,
                    m.group as u32 as i32,
                    m.correction,
                    e.score,
                    e.uncertainty,
                    end.score,
                    end.depth,
                    quiet as i32,
                    at[0],
                    at[1],
                    at[2],
                    at[3],
                    at[4],
                    f.len() as i32,
                ];
                for v in head {
                    file.write_all(&v.to_le_bytes()).unwrap()
                }
                for v in f {
                    file.write_all(&v.to_le_bytes()).unwrap()
                }
            });
        }
        file.flush().unwrap();
        eprintln!("root {i} score {} depth {}", report.score, report.depth);
    }
    Ok(())
}

/// Can one look at a position score all its quiet moves? For each move: where it goes, its
/// history, the network's score after it, and (for the first positions) a small search after it.
pub fn moves(
    net: Evaluator,
    out: &str,
    roots: usize,
    skip: usize,
    keep: usize,
    labelled: usize,
) -> Result<(), String> {
    let book = crate::selfplay::load_book("books/natural.txt")?;
    let mut file = std::io::BufWriter::new(std::fs::File::create(out).map_err(|e| e.to_string())?);
    let mut wide = std::io::BufWriter::new(
        std::fs::File::create(format!("{out}.wide")).map_err(|e| e.to_string())?,
    );
    let mut player = Searcher::new(16, net.clone());
    let mut judge = Searcher::new(1, net.clone());
    let network = net.network().ok_or("needs a network")?;
    let nodes = |n| Limits { nodes: Some(n), ..Default::default() };
    for i in skip..skip + roots {
        player.clear();
        player.keep = 0;
        let mut board = book[(i * 37) % book.len()];
        let mut keys = vec![];
        for _ in 0..4 + (i * 29) % 70 {
            if board.legal_moves().is_empty() || board.halfmove > 60 {
                break;
            }
            let m = player.search(&board, &keys, nodes(3000), |_| {}).best;
            keys.push(board.hash);
            board.make_move(m);
        }
        if board.legal_moves().len() < 3 || board.in_check() {
            continue;
        }
        player.keep = keep;
        player.forget_met();
        let report = player.search(&board, &keys, nodes(150_000), |_| {});
        if report.score.abs() > 600 {
            continue;
        }
        for (k, m) in std::mem::take(&mut player.met).into_iter().enumerate() {
            let b = &m.board;
            let acc = network.refresh(b);
            NOTING.with(|n| n.set(true));
            let e = network.evaluate(&acc, b);
            NOTING.with(|n| n.set(false));
            let (stack, f) = NOTE.with(|n| n.borrow().clone());
            if e.score.abs() > 1200 || m.quiets.is_empty() {
                continue;
            }
            let mirror = crate::nnue::mirrored(b, b.stm);
            let view =
                |s: usize| (if b.stm.idx() == 0 { s } else { s ^ 56 }) ^ if mirror { 7 } else { 0 };
            let mut head = vec![
                i as i32,
                stack as i32,
                m.depth,
                m.beta,
                m.correction,
                e.score,
                e.uncertainty,
                m.quiets.len() as i32,
            ];
            head.extend(f.iter().map(|x| x.to_bits() as i32));
            WIDE.with(|w| wide.write_all(&w.borrow()).unwrap());
            for &(mv, history) in &m.quiets {
                let mut next = *b;
                next.make_move(mv);
                let after = -network.evaluate(&network.refresh(&next), &next).score;
                let search = if k < labelled {
                    judge.tt.clear();
                    -judge.search(&next, &[], nodes(300), |_| {}).score
                } else {
                    i32::MAX
                };
                let kind = b.kind_at(mv.from()).map_or(0, |k| k.idx());
                head.extend([
                    (kind * 64 + view(mv.to().idx())) as i32,
                    (kind * 64 + view(mv.from().idx())) as i32,
                    history,
                    after,
                    search,
                    next.in_check() as i32
                        + 2 * lesser(b, mv.from(), kind) as i32
                        + 4 * lesser(&next, mv.to(), kind) as i32,
                ]);
            }
            for v in head {
                file.write_all(&v.to_le_bytes()).unwrap()
            }
        }
        file.flush().unwrap();
        eprintln!("root {i}");
    }
    Ok(())
}

/// Whether an enemy piece worth less than `kind` attacks `sq`, seen from `b`.
fn lesser(b: &crate::board::Board, sq: crate::types::Square, kind: usize) -> bool {
    use crate::types::{Color, Kind};
    let us = b.piece_at(sq).map_or(Color::White, |(c, _)| c);
    let all = b.color(Color::White) | b.color(Color::Black);
    let hit = |k: Kind| match k {
        Kind::Pawn => crate::attacks::pawn(us, sq),
        Kind::Knight => crate::attacks::knight(sq),
        Kind::Bishop => crate::attacks::bishop(sq, all),
        Kind::Rook => crate::attacks::rook(sq, all),
        _ => 0,
    } & b.bb(!us, k) != 0;
    let worth = [0, 1, 1, 2, 3, 4];
    [Kind::Pawn, Kind::Knight, Kind::Bishop, Kind::Rook]
        .into_iter()
        .any(|k| worth[k.idx()] < worth[kind] && hit(k))
}

/// Endgames of five pieces or fewer that our own games reach: how often does the network, alone
/// or with a search but without tables, know who wins?
pub fn endgames(net: Evaluator, tables: &str, games: usize, skip: usize) -> Result<(), String> {
    let book = crate::selfplay::load_book("books/varied.txt")?;
    let mut s = Searcher::new(16, net.clone());
    let nodes = |n| Limits { nodes: Some(n), ..Default::default() };
    let mut found = vec![];
    let (mut plies, mut reached) = (0, 0);
    for i in skip..skip + games {
        s.clear();
        let mut b = book[(i * 37) % book.len()];
        let mut keys = vec![];
        for ply in 0..240 {
            let men = (b.color(crate::types::Color::White) | b.color(crate::types::Color::Black))
                .count_ones();
            if b.legal_moves().is_empty() || b.halfmove >= 100 || men <= 3 {
                break;
            }
            if men <= 5 {
                reached += 1;
                plies += ply;
                found.push(b);
                break;
            }
            let m = s.search(&b, &keys, nodes(1500), |_| {}).best;
            keys.push(b.hash);
            b.make_move(m);
        }
    }
    let network = net.network().ok_or("needs a network")?;
    let mut rows = vec![];
    for b in &found {
        if b.in_check() {
            continue;
        }
        s.clear();
        let e = network.evaluate(&network.refresh(b), b).score;
        let a = s.search(b, &[], nodes(4_000), |_| {}).score;
        s.clear();
        let d = s.search(b, &[], nodes(100_000), |_| {}).score;
        rows.push((*b, e, a, d));
    }
    crate::syzygy::init(tables);
    use crate::syzygy::Wdl;
    let mut count = [[0usize; 4]; 3];
    for (b, e, a, d) in rows {
        let Some(w) = crate::syzygy::probe_wdl(&b) else { continue };
        let truth = match w {
            Wdl::Win => 1,
            Wdl::Loss => -1,
            _ => 0,
        };
        for (k, v) in [e, a, d].into_iter().enumerate() {
            let say = if v > 120 {
                1
            } else if v < -120 {
                -1
            } else {
                0
            };
            count[k][0] += 1;
            count[k][1] += (say == truth) as usize;
            count[k][2] += (truth == 0 && say != 0) as usize;
            count[k][3] += (truth != 0 && say != truth) as usize;
        }
    }
    println!("games {games}, reached five pieces {reached}, at ply {}", plies / reached.max(1));
    for (n, c) in ["network alone", "4,000 positions", "100,000 positions"].iter().zip(count) {
        println!(
            "{n}: right {} of {}, a draw called won or lost {}, a win or loss missed {}",
            c[1], c[0], c[2], c[3]
        );
    }
    Ok(())
}

/// How many usable lessons one ordinary search leaves in its table, and how true they are.
pub fn harvest(net: Evaluator, roots: usize) -> Result<(), String> {
    use crate::tt::Bound;
    let book = crate::selfplay::load_book("books/natural.txt")?;
    let mut s = Searcher::new(64, net.clone());
    let mut judge = Searcher::new(8, net.clone());
    let nodes = |n| Limits { nodes: Some(n), ..Default::default() };
    let (mut seen, mut time, mut searched) = (0, 0.0, 0);
    let network = net.network().ok_or("needs a network")?;
    // by depth group: lessons, true ones, lessons that correct the network, true ones of those
    let mut c = [[0usize; 5]; 4];
    for i in 0..roots {
        s.clear();
        s.keep = 0;
        let mut b = book[(i * 41 + 3) % book.len()];
        for _ in 0..4 + (i * 29) % 60 {
            if b.legal_moves().len() < 2 {
                break;
            }
            let m = s.search(&b, &[], nodes(2000), |_| {}).best;
            b.make_move(m);
        }
        s.clear();
        s.keep = 3000;
        s.forget_met();
        let t = std::time::Instant::now();
        searched += s.search(&b, &[], nodes(300_000), |_| {}).nodes;
        time += t.elapsed().as_secs_f64();
        seen += s.met_seen;
        for m in std::mem::take(&mut s.met) {
            let Some(e) = s.tt.get(m.board.hash) else { continue };
            let d = e.depth as i32;
            if d < 2 || (e.score as i32).abs() > 1500 || e.bound == Bound::None {
                continue;
            }
            let g = match d {
                2..=3 => 0,
                4..=5 => 1,
                6..=7 => 2,
                _ => 3,
            };
            c[g][0] += 1;
            if c[g][0] > 2500 {
                continue;
            }
            judge.clear();
            let end = judge.search(&m.board, &[], nodes(20_000), |_| {}).score;
            let now = network.evaluate(&network.refresh(&m.board), &m.board).score;
            let v = e.score as i32;
            let holds = |x: i32, slack: i32| match e.bound {
                Bound::Lower => x >= v - slack,
                Bound::Upper => x <= v + slack,
                _ => (x - v).abs() <= 2 * slack,
            };
            c[g][1] += 1;
            c[g][2] += holds(end, 15) as usize;
            if !holds(now, 15) {
                c[g][3] += 1;
                c[g][4] += holds(end, 15) as usize
            }
        }
    }
    println!(
        "{:.0} thousand positions a second, {:.0} thousand evaluated inside the tree",
        searched as f64 / time / 1e3,
        seen as f64 / time / 1e3
    );
    let total = (roots * 3000) as f64;
    for (n, c) in ["depth 2-3", "depth 4-5", "depth 6-7", "depth 8+"].iter().zip(c) {
        println!("{n}: {:.2}% of evaluated nodes ({:.0} a second); confirmed by a 20,000-position search {:.1}% of {}; the network disagrees with {} of them, and is then wrong {:.1}%",
            100.0 * c[0] as f64 / total, c[0] as f64 / total * seen as f64 / time, 100.0 * c[2] as f64 / c[1].max(1) as f64, c[1], c[3], 100.0 * c[4] as f64 / c[3].max(1) as f64);
    }
    Ok(())
}

/// How often each rule that skips work is wrong, judged by a full search of a sample.
pub fn risks(net: Evaluator, roots: usize, budget: u64, rate: u64) -> Result<(), String> {
    let book = crate::selfplay::load_book("books/natural.txt")?;
    let mut s = Searcher::new(64, net);
    let nodes = |n| Limits { nodes: Some(n), ..Default::default() };
    println!("rule,depth,doubt,wrong,r,improving,index,gap,root");
    for i in 0..roots {
        s.clear();
        s.keep = 0;
        s.risk = 0;
        let mut b = book[(i * 53 + 11) % book.len()];
        for _ in 0..4 + (i * 29) % 60 {
            if b.legal_moves().len() < 2 {
                break;
            }
            let m = s.search(&b, &[], nodes(2000), |_| {}).best;
            b.make_move(m);
        }
        s.clear();
        s.risk = rate;
        s.search(&b, &[], nodes(budget), |_| {});
        for r in std::mem::take(&mut s.risks) {
            println!("{},{i}", r.map(|x| x.to_string()).join(","));
        }
    }
    Ok(())
}

/// Every position of the games in a PGN with starting positions, one line each.
pub fn games(path: &str) -> Result<(), String> {
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let (mut white, mut black, mut result, mut fen) =
        (String::new(), String::new(), String::new(), String::new());
    let mut game = 0;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix('[') {
            let v = rest.split('"').nth(1).unwrap_or("").to_string();
            match rest.split(' ').next() {
                Some("White") => white = v,
                Some("Black") => black = v,
                Some("Result") => result = v,
                Some("FEN") => fen = v,
                _ => {}
            }
            continue;
        }
        if line.trim().is_empty() {
            continue;
        }
        game += 1;
        let mut b = crate::board::Board::from_fen(&fen)?;
        let short = |n: &str| n.split(' ').next().unwrap_or("").to_string();
        let mut words = line.split_whitespace().peekable();
        while let Some(w) = words.next() {
            if w.ends_with('.') || w.starts_with('{') || w.contains("1-0") || w.contains("0-1") || w.contains("1/2") || w == "*" {
                continue;
            }
            let clean = |x: &str| x.trim_end_matches(['+', '#']).to_string();
            let Some(&m) = b.legal_moves().iter().find(|&&m| clean(&crate::game::san(&b, m)) == clean(w)) else {
                eprintln!("game {game}: {w} not found");
                break;
            };
            let score = words.peek().filter(|x| x.starts_with('{')).map_or("", |x| x.trim_matches(['{', '}']));
            println!("{game}\t{}\t{}\t{result}\t{}\t{score}\t{w}", short(&white), short(&black), b.fen());
            b.make_move(m);
        }
        println!("{game}\t{}\t{}\t{result}\t{}\t\tend", short(&white), short(&black), b.fen());
    }
    Ok(())
}
