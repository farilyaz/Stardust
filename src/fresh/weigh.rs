//! Which inputs matter? Two measurements on the engine's own games (`probe.rs`):
//! how much worse the network gets without a family of its inputs, and how much of its remaining
//! error each possible new input explains.
use super::inputs::family_rows;
use super::state::State;
use crate::attacks;
use crate::board::Board;
use crate::nnue::{Accumulator, Aligned, Network};
use crate::types::*;

const KING: usize = 5;
/// A score of this much is about 73% of the points.
const SCALE: f64 = 200.0;
fn share(score: i32) -> f64 {
    1.0 / (1.0 + (-score as f64 / SCALE).exp())
}

pub struct Row {
    game: u64,
    board: Board,
    search: i32,
    network: i32,
    doubt: i32,
    result: f64,
}

impl Row {
    /// The network's score as the search takes it: less after many moves without a capture.
    fn taken(&self) -> i32 {
        self.network * (200 - self.board.halfmove.min(100) as i32) / 200
    }
}

pub fn read(files: &[&str], every: usize) -> Result<Vec<Row>, String> {
    let mut rows = Vec::new();
    for file in files {
        let text = std::fs::read_to_string(file).map_err(|e| format!("{file}: {e}"))?;
        for line in text.lines().step_by(every.max(1)) {
            let p: Vec<&str> = line.split('|').collect();
            let [game, fen, search, network, doubt, result] = p[..] else { continue };
            let n = |t: &str| t.parse::<i32>().map_err(|e| format!("{line}: {e}"));
            rows.push(Row {
                game: game.parse().map_err(|e| format!("{line}: {e}"))?,
                board: Board::from_fen(fen)?,
                search: n(search)?,
                network: n(network)?,
                doubt: n(doubt)?,
                result: result.parse().map_err(|e| format!("{line}: {e}"))?,
            });
        }
    }
    Ok(rows)
}

/// Silences each family of inputs in turn: its rows are replaced by what they add on average in
/// positions with the same set of small layers.
pub fn silence(net: &Network, rows: &[Row]) {
    let h = net.hidden;
    let names = super::inputs::FAMILIES;
    let parts: Vec<_> = rows.iter().map(|r| family_rows(&State::new(&r.board))).collect();
    let (n, stacks) = (names.len(), 32);
    let mut mean = vec![0f64; n * stacks * 2 * h];
    let mut count = vec![0f64; stacks];
    let sum_of = |rows: &[u32], out: &mut [i32]| {
        out.fill(0);
        for &x in rows {
            net.add_row(x as usize, out);
        }
    };
    let mut part = vec![0i32; h];
    // By the side to move first.
    for (r, lists) in rows.iter().zip(&parts) {
        let s = State::new(&r.board);
        let stack = super::inputs::stack(&s);
        count[stack] += 1.0;
        for (f, sides) in lists.iter().enumerate() {
            for v in 0..2 {
                sum_of(&sides[s.us() ^ v], &mut part);
                let at = ((f * stacks + stack) * 2 + v) * h;
                mean[at..][..h].iter_mut().zip(&part).for_each(|(m, &x)| *m += x as f64);
            }
        }
    }
    let error = |score: i32, r: &Row| {
        let taken = score * (200 - r.board.halfmove.min(100) as i32) / 200;
        (share(taken) - share(r.search)).powi(2)
    };
    let mut whole = 0.0;
    let mut worse = vec![(0.0, 0.0, 0.0); n];
    let mut acc = Accumulator(Aligned::zeros(2 * h));
    for (r, lists) in rows.iter().zip(&parts) {
        let s = State::new(&r.board);
        let stack = super::inputs::stack(&s);
        let mut all = vec![0i32; 2 * h];
        let mut each = vec![0i32; n * 2 * h];
        for v in 0..2 {
            let side = s.us() ^ v;
            all[v * h..][..h].iter_mut().zip(&net.feature_biases).for_each(|(a, &x)| *a = x as i32);
            for f in 0..n {
                let out = &mut each[(f * 2 + v) * h..][..h];
                sum_of(&lists[f][side], out);
                if f < super::inputs::WHOLE {
                    all[v * h..][..h].iter_mut().zip(&*out).for_each(|(a, &x)| *a += x);
                }
            }
        }
        let base = net_error(net, &s, stack, &all, &mut acc);
        assert_eq!(base, r.network, "{}", r.board.fen());
        let e0 = error(base, r);
        whole += e0;
        for f in 0..n {
            let mut without = all.clone();
            for v in 0..2 {
                let m = &mean[((f * stacks + stack) * 2 + v) * h..][..h];
                let out = &each[(f * 2 + v) * h..][..h];
                for i in 0..h {
                    without[v * h + i] += (m[i] / count[stack]).round() as i32 - out[i];
                }
            }
            let score = net_error(net, &s, stack, &without, &mut acc);
            let more = error(score, r) - e0;
            worse[f].0 += more;
            worse[f].1 += more * more;
            worse[f].2 += (score - base).abs() as f64;
        }
    }
    let m = rows.len() as f64;
    println!("{} positions; the network's squared error {:.6}", rows.len(), whole / m);
    println!("{:26} {:>8} {:>18} {:>12}", "without", "rows on", "error more", "score moves");
    for (f, name) in names.iter().enumerate() {
        let on: usize = parts.iter().map(|p| p[f][0].len() + p[f][1].len()).sum();
        let (a, b, c) = worse[f];
        let sd = ((b / m - (a / m).powi(2)) / m).sqrt();
        println!(
            "{name:26} {:8.2} {:+9.1}% ± {:4.1}% {:12.0}",
            on as f64 / m / 2.0,
            100.0 * a / whole,
            196.0 * sd * m / whole,
            c / m
        );
    }
}

fn net_error(net: &Network, s: &State, stack: usize, sums: &[i32], acc: &mut Accumulator) -> i32 {
    let h = net.hidden;
    // The accumulator is by colour, the sums by who moves.
    for v in 0..2 {
        let to = &mut acc.0[(s.us() ^ v) * h..][..h];
        to.iter_mut()
            .zip(&sums[v * h..][..h])
            .for_each(|(a, &x)| *a = x.clamp(i16::MIN as i32, i16::MAX as i32) as i16);
    }
    net.judge(acc, Color::ALL[s.us()], stack).score
}

/// Features that are on, by number, with their value.
#[derive(Default)]
struct List {
    on: Vec<(u32, f32)>,
    /// Name and first number of each group, filled once.
    groups: Vec<(&'static str, u32)>,
    next: u32,
}

impl List {
    /// Begins a group of `n` features.
    fn group(&mut self, name: &'static str, n: u32) -> u32 {
        let first = self.next;
        self.groups.push((name, first));
        self.next += n;
        first
    }
    fn put(&mut self, at: u32, value: f32) {
        if value != 0.0 {
            self.on.push((at, value));
        }
    }
}

/// What might be worth telling the network, seen from the side to move.
fn candidates(r: &Row, out: &mut List) {
    out.on.clear();
    out.groups.clear();
    out.next = 0;
    let s = State::new(&r.board);
    let (us, them) = (s.us(), 1 - s.us());
    let occ = s.occ();
    let count = |b: Bitboard| b.count_ones() as f32;
    let flip = |side: usize| (56 * side as u8) ^ if s.king(side).file() >= 4 { 7 } else { 0 };
    let sides = [us, them];
    let all = [s.all_seen(us), s.all_seen(them)];
    // What the network says itself, and the kind of position: always there.
    let at = out.group("base", 16);
    let p = share(r.taken()) as f32;
    let q = 2.0 * p - 1.0;
    let d = r.doubt as f32 / 100.0;
    let phase = occ.count_ones() as f32 / 32.0;
    let base =
        [1.0, q, q * q, q * q * q, d, d * q, d * d, phase, phase * q, phase * phase, d * phase];
    base.iter().enumerate().for_each(|(i, &x)| out.put(at + i as u32, x));

    let at = out.group("moves since a capture", 3);
    let clock = s.rule50 as f32 / 50.0;
    out.put(at, clock);
    out.put(at + 1, clock * q);

    let at = out.group("best capture now", 6);
    let mut list = MoveList::default();
    s.moves::<true>(&mut list);
    for (i, least) in [1, 100, 200, 300, 500, 800].into_iter().enumerate() {
        out.put(at + i as u32, list.iter().any(|&m| s.wins(m, least)) as u8 as f32);
    }

    let at = out.group("free squares of each kind", 20);
    for (v, &side) in sides.iter().enumerate() {
        let cheaper = s.seen[1 - side];
        let bad = [0, cheaper[0], cheaper[0] | cheaper[1], cheaper[0] | cheaper[1] | cheaper[2]];
        for sq in Squares(s.sides[side] & !s.kinds[0] & !s.kinds[KING]) {
            let kind = s.kind_on(sq);
            let tier = [0, 1, 1, 2, 3][kind];
            let free = count(s.reach[sq.idx()] & !s.sides[side] & !bad[tier]);
            out.put(at + (v * 5 + kind) as u32, free / 8.0);
            out.put(at + (10 + v * 5 + kind) as u32, (free < 2.0) as u8 as f32);
        }
    }

    let at = out.group("control of empty squares", 192);
    for sq in Squares(!occ) {
        let (a, b) = (all[0] & sq.bb() != 0, all[1] & sq.bb() != 0);
        let state = match (a, b) {
            (true, false) => 0,
            (false, true) => 1,
            (true, true) => 2,
            _ => continue,
        };
        out.put(at + state * 64 + (sq.0 ^ flip(us)) as u32, 1.0);
    }

    let at = out.group("the same by cheapest piece", 640);
    for (v, &side) in sides.iter().enumerate() {
        let mut left = !occ;
        for tier in 0..5 {
            for sq in Squares(left & s.seen[side][tier]) {
                out.put(at + ((v * 5 + tier) * 64) as u32 + (sq.0 ^ flip(side)) as u32, 1.0);
            }
            left &= !s.seen[side][tier];
        }
    }

    let at = out.group("around the king", 40);
    for (v, &side) in sides.iter().enumerate() {
        let king = s.king(1 - side);
        let ring = attacks::king(king);
        let first = at + (v * 20) as u32;
        for tier in 0..4 {
            out.put(first + tier as u32, count(ring & s.seen[side][tier]) / 4.0);
        }
        let held = s.seen[1 - side][..4].iter().fold(0, |a, b| a | b);
        out.put(first + 4, count(ring & s.all_seen(side) & !held) / 4.0);
        let escape = ring & !s.sides[1 - side] & !s.all_seen(side);
        out.put(first + 5, count(escape) / 4.0);
        out.put(first + 6, (escape == 0) as u8 as f32);
        let attackers = Squares(s.sides[side] & !s.kinds[KING])
            .filter(|sq| s.reach[sq.idx()] & ring != 0)
            .count();
        out.put(first + 7 + attackers.min(6) as u32, 1.0);
    }

    let at = out.group("safe checks", 16);
    for (v, &side) in sides.iter().enumerate() {
        let king = s.king(1 - side);
        let safe = !s.all_seen(1 - side) & !s.sides[side];
        let (slant, line) = (attacks::bishop(king, occ), attacks::rook(king, occ));
        let from = [0, attacks::knight(king), slant, line, slant | line];
        for kind in 1..5 {
            let reach = Squares(s.of(side, kind)).fold(0, |a, sq| a | s.reach[sq.idx()]);
            let checks = reach & from[kind] & safe;
            out.put(at + (v * 8 + kind - 1) as u32, (checks != 0) as u8 as f32);
            out.put(at + (v * 8 + 3 + kind) as u32, count(checks) / 2.0);
        }
    }

    let at = out.group("pins and blocked lines", 60);
    for (v, &side) in sides.iter().enumerate() {
        // A piece of either side that alone stands between a slider and a king, queen or rook.
        for sq in Squares(s.sides[side] & (s.kinds[2] | s.kinds[3] | s.kinds[4])) {
            let kind = s.kind_on(sq);
            let see = |occ: Bitboard| match kind {
                2 => attacks::bishop(sq, occ),
                3 => attacks::rook(sq, occ),
                _ => attacks::bishop(sq, occ) | attacks::rook(sq, occ),
            };
            let aims = s.sides[1 - side] & (s.kinds[KING] | s.kinds[4] | s.kinds[3]);
            for block in Squares(s.reach[sq.idx()] & occ) {
                for aim in Squares(see(occ & !block.bb()) & !s.reach[sq.idx()] & aims) {
                    if attacks::between(sq, aim) & block.bb() == 0 {
                        continue;
                    }
                    let own = (block.bb() & s.sides[side] != 0) as usize;
                    let what = [0, 0, 0, 0, 1, 2][s.kind_on(aim)];
                    let by = s.kind_on(block).min(4);
                    out.put(at + (((v * 2 + own) * 3 + what) * 5 + by) as u32, 1.0);
                }
            }
        }
    }

    let at = out.group("forks within one move", 8);
    for (v, &side) in sides.iter().enumerate() {
        let worth = s.sides[1 - side] & (s.kinds[3] | s.kinds[4] | s.kinds[KING]);
        let safe = !s.all_seen(1 - side) & !s.sides[side];
        let knights = Squares(s.of(side, 1)).fold(0, |a, sq| a | s.reach[sq.idx()]);
        let forks = Squares(knights & safe).filter(|&to| count(attacks::knight(to) & worth) >= 2.0);
        out.put(at + (v * 4) as u32, forks.count().min(1) as f32);
        let up = |b: Bitboard| if side == 0 { b << 8 } else { b >> 8 };
        let pushes = up(s.of(side, 0)) & !occ & !s.seen[1 - side][0];
        let c = Color::ALL[side];
        let big = s.sides[1 - side] & !s.kinds[0] & !s.kinds[KING];
        let hits = Squares(pushes).map(|to| count(attacks::pawn(c, to) & big));
        let (one, two) = hits.fold((0.0, 0.0), |(a, b), n| {
            (a + (n >= 1.0) as u8 as f32, b + (n >= 2.0) as u8 as f32)
        });
        out.put(at + (v * 4 + 1) as u32, one);
        out.put(at + (v * 4 + 2) as u32, two);
    }

    let at = out.group("one piece guards two", 4);
    for (v, &side) in sides.iter().enumerate() {
        let attacked = s.sides[side] & s.all_seen(1 - side) & !s.kinds[KING];
        for sq in Squares(s.sides[side]) {
            let held = Squares(s.reach[sq.idx()] & attacked).filter(|t| {
                !Squares(s.sides[side] & !sq.bb()).any(|o| s.reach[o.idx()] & t.bb() != 0)
            });
            if held.count() >= 2 {
                out.put(at + (v * 2) as u32, 1.0);
            }
        }
    }

    let at = out.group("how passed pawns stand", 112);
    for (v, &side) in sides.iter().enumerate() {
        let c = Color::ALL[side];
        let theirs = s.of(1 - side, 0);
        for sq in Squares(s.of(side, 0)) {
            let rank = c.rel_rank(sq.rank()) as usize;
            let file = sq.file() as i32;
            let ahead = |f: i32| -> Bitboard {
                (0..8u8)
                    .filter(|&k| c.rel_rank(k) as usize > rank && (0..8).contains(&f))
                    .fold(0, |a, k| a | 1u64 << (k * 8 + f as u8))
            };
            if (ahead(file - 1) | ahead(file) | ahead(file + 1)) & theirs != 0 {
                continue;
            }
            let path = ahead(file);
            let stop = if side == 0 { sq.bb() << 8 } else { sq.bb() >> 8 };
            let end = Square(if side == 0 { 56 + sq.file() } else { sq.file() });
            let far = |k: Square| {
                (k.file().abs_diff(end.file())).max(k.rank().abs_diff(end.rank())) as f32 / 7.0
            };
            let facts = [
                1.0,
                (stop & occ != 0) as u8 as f32,
                (path & occ == 0) as u8 as f32,
                (path & s.all_seen(1 - side) == 0) as u8 as f32,
                (s.all_seen(side) & sq.bb() != 0) as u8 as f32,
                far(s.king(side)),
                far(s.king(1 - side)),
                (s.occ() & !s.kinds[0] & !s.kinds[KING] & s.sides[1 - side] == 0) as u8 as f32,
            ];
            for (i, x) in facts.into_iter().enumerate() {
                out.put(at + ((v * 7 + rank.min(6)) * 8 + i) as u32, x);
            }
        }
    }

    let at = out.group("weak and doubled pawns", 12);
    for (v, &side) in sides.iter().enumerate() {
        let pawns = s.of(side, 0);
        let file = |f: i32| if (0..8).contains(&f) { 0x0101_0101_0101_0101u64 << f } else { 0 };
        for sq in Squares(pawns) {
            let f = sq.file() as i32;
            let alone = (file(f - 1) | file(f + 1)) & pawns == 0;
            let first = at + (v * 6) as u32;
            out.put(first, alone as u8 as f32);
            out.put(first + 1, (count(file(f) & pawns) > 1.0) as u8 as f32);
            out.put(first + 2, (alone && file(f) & s.of(1 - side, 0) == 0) as u8 as f32);
            out.put(first + 3, (s.all_seen(side) & sq.bb() == 0) as u8 as f32);
        }
    }

    let at = out.group("the verdicts again", 20);
    for (v, &side) in sides.iter().enumerate() {
        let [lost, even] = super::inputs::verdicts(&s)[side];
        for kind in 0..5 {
            out.put(at + (v * 10 + kind) as u32, count(lost & s.kinds[kind]));
            out.put(at + (v * 10 + 5 + kind) as u32, count(even & s.kinds[kind]));
        }
    }
}

/// Solves a x = b for a symmetric positive a.
fn solve(mut a: Vec<f64>, mut b: Vec<f64>) -> Vec<f64> {
    let n = b.len();
    for i in 0..n {
        for j in 0..=i {
            let (x, y) = a.split_at(i * n);
            let dot = |r: &[f64], s: &[f64]| -> f64 { r.iter().zip(s).map(|(p, q)| p * q).sum() };
            let left = if i == j { dot(&y[..j], &y[..j]) } else { dot(&y[..j], &x[j * n..][..j]) };
            let v = a[i * n + j] - left;
            a[i * n + j] = if i == j { v.max(1e-12).sqrt() } else { v / a[j * n + j] };
        }
    }
    for i in 0..n {
        let left: f64 = (0..i).map(|j| a[i * n + j] * b[j]).sum();
        b[i] = (b[i] - left) / a[i * n + i];
    }
    for i in (0..n).rev() {
        let left: f64 = (i + 1..n).map(|j| a[j * n + i] * b[j]).sum();
        b[i] = (b[i] - left) / a[i * n + i];
    }
    b
}

/// How much of the network's error (against the search, and against the game's result) a linear fit
/// with each group explains beyond the base, on games the fit has not seen.
pub fn explain(rows: &[Row]) {
    const FOLDS: usize = 8;
    let mut list = List::default();
    candidates(&rows[0], &mut list);
    let (n, groups) = (list.next as usize, list.groups.clone());
    // Sums of products for each fold: features with features, and with the two targets.
    let mut xx = vec![vec![0f64; n * n]; FOLDS];
    let mut xy = vec![[vec![0f64; n], vec![0f64; n]]; FOLDS];
    let mut yy = vec![[0f64; 2]; FOLDS];
    for r in rows {
        candidates(r, &mut list);
        list.on.sort_by_key(|x| x.0);
        // One entry for each feature.
        list.on.dedup_by(|b, a| {
            let same = a.0 == b.0;
            if same {
                a.1 += b.1;
            }
            same
        });
        let fold = (r.game as usize * 7 + r.game as usize / 1_000_000) % FOLDS;
        let p = share(r.taken());
        let ys = [share(r.search) - p, r.result - p];
        for (i, &(a, x)) in list.on.iter().enumerate() {
            let row = &mut xx[fold][a as usize * n..][..n];
            for &(b, y) in &list.on[..=i] {
                row[b as usize] += (x * y) as f64;
            }
            for (k, y) in ys.iter().enumerate() {
                xy[fold][k][a as usize] += x as f64 * y;
            }
        }
        for (k, y) in ys.iter().enumerate() {
            yy[fold][k] += y * y;
        }
    }
    for m in &mut xx {
        for i in 0..n {
            for j in 0..i {
                m[j * n + i] = m[i * n + j];
            }
        }
    }
    let end = |g: usize| groups.get(g + 1).map_or(n, |x| x.1 as usize);
    let of = |gs: &[usize]| -> Vec<usize> {
        gs.iter().flat_map(|&g| groups[g].1 as usize..end(g)).collect()
    };
    // Error left in each fold, for one target.
    let left = |pick: &[usize], k: usize| -> Vec<f64> {
        let m = pick.len();
        (0..FOLDS)
            .map(|hold| {
                let (mut a, mut b) = (vec![0f64; m * m], vec![0f64; m]);
                for f in (0..FOLDS).filter(|&f| f != hold) {
                    for (i, &p) in pick.iter().enumerate() {
                        b[i] += xy[f][k][p];
                        for (j, &q) in pick.iter().enumerate() {
                            a[i * m + j] += xx[f][p * n + q];
                        }
                    }
                }
                for i in 0..m {
                    a[i * m + i] += 30.0;
                }
                let w = solve(a, b);
                let mut e = yy[hold][k];
                for (i, &p) in pick.iter().enumerate() {
                    e -= 2.0 * w[i] * xy[hold][k][p];
                    for (j, &q) in pick.iter().enumerate() {
                        e += w[i] * w[j] * xx[hold][p * n + q];
                    }
                }
                e
            })
            .collect()
    };
    let compare = |a: &[f64], b: &[f64]| -> (f64, f64) {
        let d: Vec<f64> = a.iter().zip(b).map(|(a, b)| 100.0 * (a - b) / a).collect();
        let m = d.iter().sum::<f64>() / FOLDS as f64;
        let v = d.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (FOLDS - 1) as f64;
        (m, 2.36 * (v / FOLDS as f64).sqrt())
    };
    println!("{} positions, {n} features, {FOLDS} parts by game", rows.len());
    for k in 0..2 {
        let what = ["the search", "the game's result"][k];
        let total: f64 = yy.iter().map(|y| y[k]).sum();
        let base = left(&of(&[0]), k);
        let everything: Vec<usize> = (0..groups.len()).collect();
        let all = left(&of(&everything), k);
        let sum = |x: &[f64]| x.iter().sum::<f64>();
        println!(
            "\nAgainst {what}: error {:.6}; base leaves {:.3}%, all groups {:.3}%",
            total / rows.len() as f64,
            100.0 * sum(&base) / total,
            100.0 * sum(&all) / total
        );
        println!("{:28} {:>20} {:>24}", "group", "alone explains", "missed if left out");
        for g in 1..groups.len() {
            let (a, b) = compare(&base, &left(&of(&[0, g]), k));
            let rest: Vec<usize> = everything.iter().copied().filter(|&x| x != g).collect();
            let (c, d) = compare(&left(&of(&rest), k), &all);
            println!("{:28} {a:+9.3}% ± {b:.3}% {c:+13.3}% ± {d:.3}%", groups[g].0);
        }
    }
}
