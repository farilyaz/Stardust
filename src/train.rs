//! Trainers. Plain CPU code with hand-written gradients, so the whole engine
//! builds and trains with nothing but a Rust toolchain.
use crate::board::Board;
use crate::controller::{Controller, HIDDEN, INPUTS, OPTIONS, OUTPUTS};
use crate::nnue::{
    bucket, feature, king_buckets, mirrored, Network, BUCKETS, FEATURES, QA, QB, SCALE,
};
use crate::selfplay::SAMPLE_BYTES;
use crate::types::*;
use std::io::BufRead;

struct Adam {
    m: Vec<f32>,
    v: Vec<f32>,
    t: i32,
}

impl Adam {
    fn new(n: usize) -> Self {
        Adam { m: vec![0.0; n], v: vec![0.0; n], t: 0 }
    }
    fn step(&mut self, w: &mut [f32], g: &[f32], lr: f32) {
        self.t += 1;
        let (c1, c2) = (1.0 - 0.9f32.powi(self.t), 1.0 - 0.999f32.powi(self.t));
        for i in 0..w.len() {
            self.m[i] = 0.9 * self.m[i] + 0.1 * g[i];
            self.v[i] = 0.999 * self.v[i] + 0.001 * g[i] * g[i];
            w[i] -= lr * (self.m[i] / c1) / ((self.v[i] / c2).sqrt() + 1e-8);
        }
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn shuffle<T>(v: &mut [T], rng: &mut Rng) {
    for i in (1..v.len()).rev() {
        v.swap(i, rng.below(i + 1));
    }
}

/// Averages `grad` over a batch, splitting the work across threads. `grad`
/// adds to the gradient and returns the loss of one sample.
fn batch_gradient<T: Sync>(
    batch: &[T],
    size: usize,
    threads: usize,
    grad: impl Fn(&T, &mut [f32]) -> f32 + Sync,
) -> (Vec<f32>, f32) {
    let chunk = batch.len().div_ceil(threads.max(1));
    let mut parts = std::thread::scope(|s| {
        let handles: Vec<_> = batch
            .chunks(chunk)
            .map(|c| {
                let grad = &grad;
                s.spawn(move || {
                    let mut g = vec![0.0; size];
                    let loss: f32 = c.iter().map(|x| grad(x, &mut g)).sum();
                    (g, loss)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().expect("trainer panicked")).collect::<Vec<_>>()
    });
    let (mut g, mut loss) = parts.pop().expect("batch is not empty");
    for (g2, l2) in parts {
        loss += l2;
        g.iter_mut().zip(g2).for_each(|(a, b)| *a += b);
    }
    let n = batch.len() as f32;
    g.iter_mut().for_each(|x| *x /= n);
    (g, loss / n)
}

fn read(path: &str) -> Result<Vec<u8>, String> {
    std::fs::read(path).map_err(|e| format!("{path}: {e}"))
}

// ---- Controller ----

/// Features, the option tried, the work it took, the pawns it missed and how
/// much the work counts. Saving half of a large search beats half of a tiny one.
type Trial = ([f32; INPUTS], usize, f32, f32, f32);

/// Misses are rare, so their loss would otherwise hardly count.
const RISK_LOSS: f32 = 20.0;

fn controller_gradient(c: &Controller, trial: &Trial, g: &mut [f32]) -> f32 {
    let (x, option, work, missed, weight) = trial;
    let hidden = c.hidden(x);
    let (w, z) = (c.output(&hidden, 2 * option), c.output(&hidden, 2 * option + 1));
    let risk = missed.min(1.0);
    let bias = INPUTS * HIDDEN;
    for (i, d) in
        [(2 * option, weight * (w - work)), (2 * option + 1, RISK_LOSS * (sigmoid(z) - risk))]
    {
        let out = bias + HIDDEN + i * (HIDDEN + 1);
        g[out + HIDDEN] += d;
        for (h, &a) in hidden.iter().enumerate() {
            if a > 0.0 {
                g[out + h] += d * a;
                let back = d * c.w[out + h];
                g[bias + h] += back;
                for i in 0..INPUTS {
                    g[h * INPUTS + i] += back * x[i];
                }
            }
        }
    }
    let log_loss = z.max(0.0) - z * risk + (-z.abs()).exp().ln_1p();
    weight * (w - work) * (w - work) / 2.0 + RISK_LOSS * log_loss
}

/// `penalty` is how many full searches it is worth to avoid missing a pawn.
pub fn train_controller(
    data: &str,
    output: &str,
    epochs: usize,
    threads: usize,
    penalty: f32,
) -> Result<(), String> {
    let bytes = read(data)?;
    let mut rows: Vec<Trial> = Vec::with_capacity(bytes.len() / SAMPLE_BYTES);
    let mut tally = [[0.0f64; 4]; OPTIONS.len()];
    for row in bytes.chunks_exact(SAMPLE_BYTES) {
        let mut v = row.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap()));
        let x = std::array::from_fn(|_| v.next().unwrap());
        let option = v.next().unwrap() as usize;
        let (work, missed) = (v.next().unwrap(), v.next().unwrap());
        let t = tally.get_mut(option).ok_or("bad sample")?;
        let hit = f64::from(missed > 0.0);
        for (t, x) in t.iter_mut().zip([1.0, work as f64, hit, missed as f64]) {
            *t += x;
        }
        let size = v.next().unwrap().min(5000.0);
        rows.push((x, option, work, missed, size));
    }
    if rows.len() < 100 {
        return Err("not enough samples".into());
    }
    let mean = rows.iter().map(|r| r.4 as f64).sum::<f64>() / rows.len() as f64;
    rows.iter_mut().for_each(|r| r.4 /= mean as f32);
    println!("{} samples, {mean:.0} nodes each", rows.len());
    for (change, [n, work, hits, missed]) in OPTIONS.iter().zip(tally) {
        println!(
            "reduction {change:+}: work {:.3}, misses {:.3}%, pawns missed {:.5}",
            work / n,
            100.0 * hits / n,
            missed / n
        );
    }
    let mut rng = Rng(1);
    // Split by game order, so one game never lands on both sides.
    let held_out = rows.len() / 10;
    let (test, train) = rows.split_at_mut(held_out);
    let n = Controller::weight_count();
    let mut w: Vec<f32> = (0..n).map(|_| (rng.unit() - 0.5) * 0.5).collect();
    for i in (1..OUTPUTS).step_by(2) {
        w[INPUTS * HIDDEN + HIDDEN + i * (HIDDEN + 1) + HIDDEN] = -5.0;
    }
    w.push(penalty);
    let mut c = Controller { w };
    let mut adam = Adam::new(n);
    for epoch in 1..=epochs {
        shuffle(train, &mut rng);
        let lr = 0.002 * (1.0 - 0.95 * (epoch - 1) as f32 / epochs as f32);
        for batch in train.chunks(1024) {
            let (g, _) = batch_gradient(batch, n, 1, |s, g| controller_gradient(&c, s, g));
            adam.step(&mut c.w[..n], &g, lr);
        }
        let (_, loss) = batch_gradient(test, n, threads, |s, g| controller_gradient(&c, s, g));
        println!("epoch {epoch}: held-out loss {loss:.4}");
    }
    // On held-out trials of the option it would pick, the cost it would pay,
    // and what always following the formula pays.
    let (mut chosen, mut usual) = ([(0.0f64, 0usize); OPTIONS.len()], (0.0f64, 0usize));
    for (x, option, work, missed, weight) in test.iter() {
        let y = weight * work + penalty * missed.min(1.0);
        let hidden = c.hidden(x);
        let cost = |o| c.cost(&hidden, o);
        let best = (1..OPTIONS.len()).fold(0, |b, o| if cost(o) < cost(b) { o } else { b });
        if best == *option {
            chosen[best] = (chosen[best].0 + y as f64, chosen[best].1 + 1);
        }
        if *option == 0 {
            usual = (usual.0 + y as f64, usual.1 + 1);
        }
    }
    let sum: f64 = chosen.iter().map(|c| c.0).sum();
    let count: usize = chosen.iter().map(|c| c.1).sum();
    println!(
        "held-out cost {:.4} (formula {:.4}); picks {:?}",
        sum / count.max(1) as f64,
        usual.0 / usual.1.max(1) as f64,
        chosen.map(|c| c.1)
    );
    let c = Controller::new(c.w)?;
    std::fs::write(output, c.to_bytes()).map_err(|e| format!("{output}: {e}"))
}

// ---- NNUE ----

/// Kept small, because millions of them are in memory at once.
#[derive(Clone)]
struct Position {
    /// Squares and then pieces in that order, two to a byte, as features of
    /// the side to move.
    squares: u64,
    pieces: [u8; 16],
    /// Turns its squares into the opponent's.
    flip: u8,
    bucket: u8,
    /// Search score in network units, and game result, for the side to move.
    score: f32,
    result: f32,
}

impl Position {
    /// Features seen by the side to move and by the opponent, and how many,
    /// with each side's king bucket from `kings` (see `nnue::king_slot`).
    fn features(&self, kings: &[u8; 32]) -> ([[u16; 32]; 2], usize) {
        let (mut out, mut n) = ([[0; 32]; 2], 0);
        let slot = |sq: usize| kings[sq / 8 * 4 + sq % 8] as usize * FEATURES;
        let mut base = [0, 0];
        for sq in Squares(self.squares) {
            let piece = (self.pieces[n / 2] >> (4 * (n % 2)) & 15) as usize;
            out[0][n] = (piece * 64 + sq.idx()) as u16;
            out[1][n] = ((piece + 6) % 12 * 64 + (sq.idx() ^ self.flip as usize)) as u16;
            match piece {
                5 => base[0] = slot(sq.idx()),
                11 => base[1] = slot(sq.idx() ^ self.flip as usize),
                _ => {}
            }
            n += 1;
        }
        for side in 0..2 {
            out[side][..n].iter_mut().for_each(|f| *f += base[side] as u16);
        }
        (out, n)
    }
}

fn parse_position(line: &str) -> Option<Position> {
    let mut parts = line.split('|');
    let board = Board::from_fen(parts.next()?).ok()?;
    let score: i32 = parts.next()?.parse().ok()?;
    let result: f32 = parts.next()?.parse().ok()?;
    position(&board, score, result)
}

/// Bytes in one position of a binary data file.
pub const RECORD: usize = 32;

/// A position for training: score and result are from White's point of view.
pub fn record(board: &Board, score: i32, result: f32) -> Option<[u8; RECORD]> {
    let p = position(board, score, result)?;
    let mut out = [0; RECORD];
    out[..8].copy_from_slice(&p.squares.to_le_bytes());
    out[8..24].copy_from_slice(&p.pieces);
    out[24] = p.flip;
    out[25] = p.bucket;
    let score = (p.score * SCALE as f32).round().clamp(-32_000.0, 32_000.0) as i16;
    out[26..28].copy_from_slice(&score.to_le_bytes());
    out[28] = (p.result * 2.0).round() as u8;
    Some(out)
}

fn read_record(b: &[u8]) -> Position {
    Position {
        squares: u64::from_le_bytes(b[..8].try_into().unwrap()),
        pieces: b[8..24].try_into().unwrap(),
        flip: b[24],
        bucket: b[25],
        score: i16::from_le_bytes([b[26], b[27]]) as f32 / SCALE as f32,
        result: b[28] as f32 / 2.0,
    }
}

fn position(board: &Board, score: i32, result: f32) -> Option<Position> {
    let (mut score, mut result) = (score as f32, result);
    if board.stm == Color::Black {
        score = -score;
        result = 1.0 - result;
    }
    let seen = |v: Color, c: Color, k: Kind, sq: Square| feature(v, mirrored(board, v), c, k, sq);
    let (mut list, mut flip) = (Vec::with_capacity(32), 0);
    for sq in Squares(board.occ()) {
        let (c, k) = board.piece_at(sq)?;
        let own = seen(board.stm, c, k, sq);
        flip = (own ^ seen(!board.stm, c, k, sq)) % 64;
        list.push((own % 64, own / 64));
    }
    list.sort_unstable();
    let mut p = Position {
        squares: 0,
        pieces: [0; 16],
        flip: flip as u8,
        bucket: bucket(board) as u8,
        score: score / SCALE as f32,
        result,
    };
    for (n, (sq, piece)) in list.into_iter().take(32).enumerate() {
        p.squares |= 1 << sq;
        p.pieces[n / 2] |= (piece as u8) << (4 * (n % 2));
    }
    Some(p)
}

/// Weights in one vector: features, feature biases, then for each bucket the
/// output weights and the output biases.
struct FloatNet {
    h: usize,
    kings: [u8; 32],
    w: Vec<f32>,
}

impl FloatNet {
    fn rows(kings: &[u8; 32]) -> usize {
        FEATURES * king_buckets(kings)
    }

    fn size(h: usize, kings: &[u8; 32]) -> usize {
        Self::rows(kings) * h + h + BUCKETS * (4 * h + 2)
    }

    fn gradient(&self, p: &Position, g: &mut [f32]) -> f32 {
        let h = self.h;
        let bias = Self::rows(&self.kings) * h;
        let out = bias + h + p.bucket as usize * (4 * h + 2);
        let (feats, count) = p.features(&self.kings);
        let feats = feats.each_ref().map(|f| &f[..count]);
        let mut acc = vec![0.0; 2 * h];
        for (half, feats) in acc.chunks_exact_mut(h).zip(feats) {
            half.copy_from_slice(&self.w[bias..bias + h]);
            for &f in feats {
                let row = &self.w[f as usize * h..][..h];
                half.iter_mut().zip(row).for_each(|(a, w)| *a += w);
            }
        }
        let active: Vec<f32> = acc.iter().map(|a| a.clamp(0.0, 1.0)).collect();
        let output = |o: usize| {
            let row = &self.w[out + o * 2 * h..][..2 * h];
            let sum: f32 = active.iter().zip(row).map(|(a, w)| a * a * w).sum();
            sum + self.w[out + 4 * h + o]
        };
        let (x, u) = (output(0), output(1));
        let target = 0.9 * sigmoid(p.score) + 0.1 * p.result;
        let guess = sigmoid(x);
        // The second output learns how wrong the first one is.
        let error = (x - p.score).abs().min(1.0);
        const U: f32 = 0.05;
        let d = [2.0 * (guess - target) * guess * (1.0 - guess), 2.0 * U * (u - error)];
        for o in 0..2 {
            g[out + 4 * h + o] += d[o];
            for i in 0..2 * h {
                g[out + o * 2 * h + i] += d[o] * active[i] * active[i];
            }
        }
        for (half, feats) in feats.into_iter().enumerate() {
            let back: Vec<f32> = (0..h)
                .map(|j| {
                    let i = half * h + j;
                    if acc[i] <= 0.0 || acc[i] >= 1.0 {
                        return 0.0;
                    }
                    let row = |o: usize| self.w[out + o * 2 * h + i];
                    2.0 * acc[i] * (d[0] * row(0) + d[1] * row(1))
                })
                .collect();
            for start in feats.iter().map(|&f| f as usize * h).chain([bias]) {
                g[start..start + h].iter_mut().zip(&back).for_each(|(a, b)| *a += b);
            }
        }
        (guess - target).powi(2) + U * (u - error).powi(2)
    }

    fn quantize(&self) -> Network {
        let h = self.h;
        let short = |r: std::ops::Range<usize>, q: i32| -> Vec<i16> {
            self.w[r].iter().map(|x| (x * q as f32).round() as i16).collect()
        };
        let bias = Self::rows(&self.kings) * h;
        let out = bias + h;
        let step = 4 * h + 2;
        let start = |b: usize| out + b * step;
        Network {
            hidden: h,
            kings: self.kings,
            feature_weights: short(0..bias, QA),
            feature_biases: short(bias..out, QA),
            output_weights: (0..BUCKETS)
                .flat_map(|b| short(start(b)..start(b) + 4 * h, QB))
                .collect(),
            output_biases: (0..BUCKETS)
                .flat_map(|b| [start(b) + 4 * h, start(b) + 4 * h + 1])
                .map(|i| (self.w[i] * (QA * QB) as f32).round() as i32)
                .collect(),
            stack: None,
        }
    }
}

/// `data` may name several files, separated by commas.
/// Positions held in memory at once from a binary file.
const CHUNK: usize = 12_000_000;
/// Positions kept out of training to measure progress.
const HELD_OUT: usize = 200_000;

/// Reads data in pieces small enough to fit in memory. Text files are read
/// whole; binary files (`.bin`) a chunk at a time.
fn for_each_chunk(
    paths: &[&str],
    mut each: impl FnMut(Vec<Position>) -> Result<(), String>,
) -> Result<(), String> {
    for path in paths {
        let mut file = std::fs::File::open(path).map_err(|e| format!("{path}: {e}"))?;
        if !path.ends_with(".bin") {
            let lines = std::io::BufReader::new(file).lines().map_while(Result::ok);
            each(lines.filter_map(|l| parse_position(&l)).collect())?;
            continue;
        }
        let mut bytes = vec![0; CHUNK * RECORD];
        loop {
            let n = read_full(&mut file, &mut bytes).map_err(|e| format!("{path}: {e}"))?;
            if n < RECORD {
                break;
            }
            each(bytes[..n - n % RECORD].chunks_exact(RECORD).map(read_record).collect())?;
        }
    }
    Ok(())
}

fn read_full(file: &mut std::fs::File, buf: &mut [u8]) -> std::io::Result<usize> {
    use std::io::Read;
    let mut n = 0;
    while n < buf.len() {
        match file.read(&mut buf[n..])? {
            0 => break,
            k => n += k,
        }
    }
    Ok(n)
}

/// Rewrites text data as binary. Lines are `fen|score|result`, with an optional
/// fourth field, the best move in UCI form. With it, positions in check or whose
/// best move is a capture or promotion are left out, as `gen-positions` does,
/// since only quiet positions have a meaningful static score. `-` reads standard input.
pub fn convert(input: &str, output: &str) -> Result<(), String> {
    use std::io::Write;
    let file: Box<dyn std::io::Read> = match input {
        "-" => Box::new(std::io::stdin()),
        _ => Box::new(std::fs::File::open(input).map_err(|e| format!("{input}: {e}"))?),
    };
    let out = std::fs::File::create(output).map_err(|e| format!("{output}: {e}"))?;
    let mut out = std::io::BufWriter::new(out);
    let mut n = 0;
    for line in std::io::BufReader::with_capacity(1 << 20, file).lines().map_while(Result::ok) {
        let mut parts = line.split('|');
        let parsed = (|| {
            let board = Board::from_fen(parts.next()?).ok()?;
            let (score, result) = (parts.next()?.parse().ok()?, parts.next()?.parse().ok()?);
            if let Some(best) = parts.next() {
                if board.in_check() || !board.parse_uci(best.trim())?.is_quiet() {
                    return None;
                }
            }
            record(&board, score, result)
        })();
        if let Some(r) = parsed {
            out.write_all(&r).map_err(|e| e.to_string())?;
            n += 1;
        }
    }
    out.flush().map_err(|e| e.to_string())?;
    println!("{n} positions");
    Ok(())
}

/// Loss of a saved network on the first positions of a binary file, measured
/// the way `train-nnue` measures it. Checks networks trained elsewhere.
pub fn nnue_loss(net: &str, data: &str, count: usize, threads: usize) -> Result<f32, String> {
    let q = Network::load(net)?;
    if q.stack.is_some() {
        return Err("version 4 networks are measured by the Python trainer".into());
    }
    let (h, kings) = (q.hidden, q.kings);
    let mut w = Vec::with_capacity(FloatNet::size(h, &kings));
    w.extend(q.feature_weights.iter().chain(&q.feature_biases).map(|&x| x as f32 / QA as f32));
    for b in 0..BUCKETS {
        w.extend(q.output_weights[b * 4 * h..][..4 * h].iter().map(|&x| x as f32 / QB as f32));
        w.extend(q.output_biases[b * 2..][..2].iter().map(|&x| x as f32 / (QA * QB) as f32));
    }
    let net = FloatNet { h, kings, w };
    let mut file = std::fs::File::open(data).map_err(|e| format!("{data}: {e}"))?;
    let mut bytes = vec![0; count * RECORD];
    let n = read_full(&mut file, &mut bytes).map_err(|e| format!("{data}: {e}"))? / RECORD;
    if n == 0 {
        return Err("no positions".into());
    }
    let test: Vec<Position> = bytes[..n * RECORD].chunks_exact(RECORD).map(read_record).collect();
    let size = FloatNet::size(h, &kings);
    let (_, loss) = batch_gradient(&test, size, threads, |p, g| net.gradient(p, g));
    Ok(loss)
}

/// `data` may name several files, separated by commas. The held-out positions
/// come from the start of the first file.
pub fn train_nnue(
    data: &str,
    output: &str,
    hidden: usize,
    kings: [u8; 32],
    epochs: usize,
    threads: usize,
) -> Result<(), String> {
    let paths: Vec<&str> = data.split(',').collect();
    let mut total = 0;
    for path in &paths {
        let size = std::fs::metadata(path).map_err(|e| format!("{path}: {e}"))?.len() as usize;
        total += if path.ends_with(".bin") {
            size / RECORD
        } else {
            let file = std::fs::File::open(path).map_err(|e| format!("{path}: {e}"))?;
            std::io::BufReader::new(file).lines().count()
        };
    }
    if total < 100 {
        return Err("not enough positions".into());
    }
    // Small data sets keep a fortieth back. One game never lands on both sides,
    // except the one that crosses the boundary.
    let held_out = HELD_OUT.min(total / 40 + 1);
    let mut test = Vec::new();
    println!("about {} positions, {held_out} held out", total - held_out);

    let mut rng = Rng(1);
    let n = FloatNet::size(hidden, &kings);
    let rows = FloatNet::rows(&kings);
    let spread = |i: usize| if i < rows * hidden { 0.2 } else { 0.1 };
    let w = (0..n).map(|i| (rng.unit() - 0.5) * spread(i)).collect();
    let mut net = FloatNet { h: hidden, kings, w };
    let mut adam = Adam::new(n);
    for epoch in 1..=epochs {
        // Cosine decay.
        let done = (epoch - 1) as f32 / epochs as f32;
        let lr = 0.00003 + 0.001 * (1.0 + (done * std::f32::consts::PI).cos()) / 2.0;
        let mut first = true;
        for_each_chunk(&paths, |mut chunk| {
            let skip = if first { held_out.min(chunk.len()) } else { 0 };
            if first && test.is_empty() {
                test = chunk[..skip].to_vec();
            }
            first = false;
            let train = &mut chunk[skip..];
            shuffle(train, &mut rng);
            for batch in train.chunks(4096) {
                let (g, _) = batch_gradient(batch, n, threads, |p, g| net.gradient(p, g));
                adam.step(&mut net.w, &g, lr);
                // Keeps quantised values inside 16 bits.
                net.w.iter_mut().for_each(|x| *x = x.clamp(-1.98, 1.98));
            }
            Ok(())
        })?;
        let (_, loss) = batch_gradient(&test, n, threads, |p, g| net.gradient(p, g));
        println!("epoch {epoch}: held-out loss {loss:.5}");
        std::fs::write(output, net.quantize().to_bytes()).map_err(|e| format!("{output}: {e}"))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nnue::{king_slot, KING_LAYOUT};

    /// Compares an analytic gradient with finite differences.
    fn check(w: &[f32], mut loss: impl FnMut(&[f32], &mut [f32]) -> f32, skip: usize) {
        let mut g = vec![0.0; w.len()];
        loss(w, &mut g);
        for i in (0..w.len()).step_by(skip).filter(|&i| g[i].abs() > 1e-3).take(60) {
            let mut scratch = vec![0.0; w.len()];
            let mut at = |dx: f32| {
                let mut w2 = w.to_vec();
                w2[i] += dx;
                loss(&w2, &mut scratch)
            };
            let numeric = (at(2e-3) - at(-2e-3)) / 4e-3;
            assert!((numeric - g[i]).abs() < 0.05 * g[i].abs() + 2e-3, "{i}: {numeric} {}", g[i]);
        }
    }

    #[test]
    fn controller_gradient_is_correct() {
        let mut rng = Rng(5);
        let w: Vec<f32> = (0..Controller::weight_count()).map(|_| rng.unit() - 0.5).collect();
        let sample = (std::array::from_fn(|_| rng.unit()), 2, 1.0, 0.4, 1.5);
        check(&w, |w, g| controller_gradient(&Controller { w: w.to_vec() }, &sample, g), 1);
    }

    #[test]
    fn quantised_network_matches_float_network() {
        let mut rng = Rng(9);
        let (h, kings) = (8, KING_LAYOUT);
        let w = (0..FloatNet::size(h, &kings)).map(|_| rng.unit() * 0.4 - 0.15).collect();
        let net = FloatNet { h, kings, w };
        let fen = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1";
        let board = Board::from_fen(fen).unwrap();
        let q = net.quantize();
        let quantised = q.evaluate(&q.refresh(&board), &board).score as f32 / SCALE as f32;
        // With a sure-loss target the output bias gradient reveals the output.
        let mut p = parse_position(&format!("{fen}|0|0")).unwrap();
        p.score = quantised;
        let i = FloatNet::rows(&kings) * h + h + p.bucket as usize * (4 * h + 2) + 4 * h;
        p.result = sigmoid(quantised);
        let mut g = vec![0.0; FloatNet::size(h, &kings)];
        net.gradient(&p, &mut g);
        assert!(g[i].abs() < 0.02);
    }

    #[test]
    fn small_positions_keep_their_features() {
        for fen in [
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "1k6/8/8/8/8/8/5p2/6K1 w - - 0 1",
        ] {
            let board = Board::from_fen(fen).unwrap();
            let p = parse_position(&format!("{fen}|0|0")).unwrap();
            let (found, n) = p.features(&KING_LAYOUT);
            for (view, found) in [board.stm, !board.stm].into_iter().zip(found) {
                let mirror = mirrored(&board, view);
                let base = KING_LAYOUT[king_slot(&board, view)] as usize * FEATURES;
                let mut want: Vec<u16> = Squares(board.occ())
                    .map(|sq| {
                        let (c, k) = board.piece_at(sq).unwrap();
                        (base + feature(view, mirror, c, k, sq)) as u16
                    })
                    .collect();
                let mut found = found[..n].to_vec();
                want.sort_unstable();
                found.sort_unstable();
                assert_eq!(found, want, "{fen}");
            }
        }
    }

    #[test]
    fn binary_records_match_text() {
        let fen = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1";
        let board = Board::from_fen(fen).unwrap();
        let text = parse_position(&format!("{fen}|-150|1")).unwrap();
        let binary = read_record(&record(&board, -150, 1.0).unwrap());
        assert_eq!(text.features(&KING_LAYOUT), binary.features(&KING_LAYOUT));
        assert_eq!((text.flip, text.bucket), (binary.flip, binary.bucket));
        assert_eq!((text.score, text.result), (binary.score, binary.result));
        assert_eq!((binary.score * SCALE as f32, binary.result), (150.0, 0.0));
    }

    #[test]
    fn nnue_gradient_is_correct() {
        let mut rng = Rng(9);
        let (h, kings) = (4, KING_LAYOUT);
        let w: Vec<f32> = (0..FloatNet::size(h, &kings)).map(|_| rng.unit() * 0.3 - 0.13).collect();
        let p = parse_position(
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1|-150|0",
        )
        .unwrap();
        // The uncertainty target is a constant by design, so keep it saturated.
        let p = Position { score: 9.0, ..p };
        check(&w, |w, g| FloatNet { h, kings, w: w.to_vec() }.gradient(&p, g), 1);
    }
}
