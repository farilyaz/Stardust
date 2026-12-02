//! Trainers. Plain CPU code with hand-written gradients, so the whole engine
//! builds and trains with nothing but a Rust toolchain.
use crate::board::Board;
use crate::controller::{Controller, HIDDEN, INPUTS};
use crate::nnue::{bucket, feature, mirrored, Network, BUCKETS, FEATURES, QA, QB, SCALE};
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

/// Features, label and the slot of the usual log-odds.
type Decision = ([f32; INPUTS], f32, usize);

fn controller_gradient(c: &Controller, (x, y, _): &Decision, g: &mut [f32]) -> f32 {
    let z = c.logit(x);
    let d = sigmoid(z) - y;
    let (bias, out) = (INPUTS * HIDDEN, INPUTS * HIDDEN + HIDDEN);
    g[out + HIDDEN] += d;
    for h in 0..HIDDEN {
        let row = h * INPUTS;
        let a: f32 = (0..INPUTS).map(|i| c.w[row + i] * x[i]).sum::<f32>() + c.w[bias + h];
        if a > 0.0 {
            g[out + h] += d * a;
            let back = d * c.w[out + h];
            g[bias + h] += back;
            for i in 0..INPUTS {
                g[row + i] += back * x[i];
            }
        }
    }
    z.max(0.0) - z * y + (-z.abs()).exp().ln_1p()
}

pub fn train_controller(
    data: &str,
    output: &str,
    epochs: usize,
    threads: usize,
) -> Result<(), String> {
    let bytes = read(data)?;
    let mut rows: Vec<Decision> = bytes
        .chunks_exact(SAMPLE_BYTES)
        .map(|row| {
            let mut v = row.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap()));
            let x = std::array::from_fn(|_| v.next().unwrap());
            let slot = v.next().unwrap() as usize;
            (x, v.next().unwrap(), slot)
        })
        .collect();
    if rows.len() < 100 {
        return Err("not enough samples".into());
    }
    let mut rng = Rng(1);
    // Split by game order, so one game never lands on both sides.
    let held_out = rows.len() / 10;
    let (test, train) = rows.split_at_mut(held_out);
    let rate = train.iter().map(|r| r.1).sum::<f32>() / train.len() as f32;
    let entropy = -(rate * rate.ln() + (1.0 - rate) * (1.0 - rate).ln());
    println!("{} samples, {:.2}% change the decision", train.len() + test.len(), rate * 100.0);
    println!("loss to beat (constant guess): {entropy:.4}");

    let n = Controller::weight_count();
    let mut w: Vec<f32> = (0..n).map(|_| (rng.unit() - 0.5) * 0.5).collect();
    w[n - 1] = (rate / (1.0 - rate)).ln();
    let mut c = Controller { w };
    let mut adam = Adam::new(n);
    for epoch in 1..=epochs {
        shuffle(train, &mut rng);
        let lr = 0.003 * (1.0 - 0.9 * (epoch - 1) as f32 / epochs as f32);
        for batch in train.chunks(512) {
            let (g, _) = batch_gradient(batch, n, 1, |s, g| controller_gradient(&c, s, g));
            adam.step(&mut c.w, &g, lr);
        }
        let (_, loss) = batch_gradient(test, n, threads, |s, g| controller_gradient(&c, s, g));
        println!("epoch {epoch}: held-out loss {loss:.4}");
    }
    // The average log-odds for each depth and move count. Rare slots fall back
    // on the overall average.
    let size = Controller::table_size();
    let (mut sum, mut count) = (vec![0.0f64; size], vec![0.0f64; size]);
    let mut all = 0.0f64;
    for (x, _, slot) in train.iter() {
        let z = c.logit(x) as f64;
        let i = slot.checked_sub(n).filter(|&i| i < size).ok_or("bad sample")?;
        sum[i] += z;
        count[i] += 1.0;
        all += z;
    }
    let all = all / train.len() as f64;
    c.w.extend((0..size).map(|i| ((sum[i] + all * 50.0) / (count[i] + 50.0)) as f32));
    let c = Controller::new(c.w)?;
    std::fs::write(output, c.to_bytes()).map_err(|e| format!("{output}: {e}"))
}

// ---- NNUE ----

/// At most 32 pieces, as feature indices seen by the side to move and by the
/// opponent.
struct Position {
    features: [[u16; 32]; 2],
    pieces: u8,
    bucket: u8,
    /// Search score in network units, and game result, for the side to move.
    score: f32,
    result: f32,
}

fn parse_position(line: &str) -> Option<Position> {
    let mut parts = line.split('|');
    let board = Board::from_fen(parts.next()?).ok()?;
    let mut score: f32 = parts.next()?.parse().ok()?;
    let mut result: f32 = parts.next()?.parse().ok()?;
    if board.stm == Color::Black {
        score = -score;
        result = 1.0 - result;
    }
    let view = |v: Color| {
        let (mut out, mirror) = ([0; 32], mirrored(&board, v));
        for (slot, sq) in out.iter_mut().zip(Squares(board.occ())) {
            let (c, k) = board.piece_at(sq).expect("square is occupied");
            *slot = feature(v, mirror, c, k, sq) as u16;
        }
        out
    };
    let features = [view(board.stm), view(!board.stm)];
    let pieces = board.occ().count_ones() as u8;
    let bucket = bucket(&board) as u8;
    Some(Position { features, pieces, bucket, score: score / SCALE as f32, result })
}

/// Weights in one vector: features, feature biases, then for each bucket the
/// output weights and the output biases.
struct FloatNet {
    h: usize,
    w: Vec<f32>,
}

impl FloatNet {
    fn size(h: usize) -> usize {
        FEATURES * h + h + BUCKETS * (4 * h + 2)
    }

    fn gradient(&self, p: &Position, g: &mut [f32]) -> f32 {
        let h = self.h;
        let bias = FEATURES * h;
        let out = bias + h + p.bucket as usize * (4 * h + 2);
        let feats = p.features.each_ref().map(|f| &f[..p.pieces as usize]);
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
        let (bias, out) = (FEATURES * h, FEATURES * h + h);
        let step = 4 * h + 2;
        let start = |b: usize| out + b * step;
        Network {
            hidden: h,
            feature_weights: short(0..bias, QA),
            feature_biases: short(bias..out, QA),
            output_weights: (0..BUCKETS)
                .flat_map(|b| short(start(b)..start(b) + 4 * h, QB))
                .collect(),
            output_biases: (0..BUCKETS)
                .flat_map(|b| [start(b) + 4 * h, start(b) + 4 * h + 1])
                .map(|i| (self.w[i] * (QA * QB) as f32).round() as i32)
                .collect(),
        }
    }
}

/// `data` may name several files, separated by commas.
pub fn train_nnue(
    data: &str,
    output: &str,
    hidden: usize,
    epochs: usize,
    threads: usize,
) -> Result<(), String> {
    let mut rows: Vec<Position> = Vec::new();
    for path in data.split(',') {
        let file = std::fs::File::open(path).map_err(|e| format!("{path}: {e}"))?;
        let lines = std::io::BufReader::new(file).lines().map_while(Result::ok);
        rows.extend(lines.filter_map(|l| parse_position(&l)));
    }
    if rows.len() < 100 {
        return Err("not enough positions".into());
    }
    let mut rng = Rng(1);
    // Split by game order, so one game never lands on both sides.
    let held_out = rows.len() / 40 + 1;
    let (test, train) = rows.split_at_mut(held_out);
    println!("{} positions, {} held out", train.len(), test.len());

    let n = FloatNet::size(hidden);
    let spread = |i: usize| if i < FEATURES * hidden { 0.2 } else { 0.1 };
    let w = (0..n).map(|i| (rng.unit() - 0.5) * spread(i)).collect();
    let mut net = FloatNet { h: hidden, w };
    let mut adam = Adam::new(n);
    for epoch in 1..=epochs {
        shuffle(train, &mut rng);
        // Cosine decay.
        let done = (epoch - 1) as f32 / epochs as f32;
        let lr = 0.00003 + 0.001 * (1.0 + (done * std::f32::consts::PI).cos()) / 2.0;
        for batch in train.chunks(4096) {
            let (g, _) = batch_gradient(batch, n, threads, |p, g| net.gradient(p, g));
            adam.step(&mut net.w, &g, lr);
            // Keeps quantised values inside 16 bits.
            net.w.iter_mut().for_each(|x| *x = x.clamp(-1.98, 1.98));
        }
        let (_, loss) = batch_gradient(test, n, threads, |p, g| net.gradient(p, g));
        println!("epoch {epoch}: held-out loss {loss:.5}");
        std::fs::write(output, net.quantize().to_bytes()).map_err(|e| format!("{output}: {e}"))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let sample = (std::array::from_fn(|_| rng.unit()), 1.0, 0);
        check(&w, |w, g| controller_gradient(&Controller { w: w.to_vec() }, &sample, g), 1);
    }

    #[test]
    fn quantised_network_matches_float_network() {
        let mut rng = Rng(9);
        let h = 8;
        let w = (0..FloatNet::size(h)).map(|_| rng.unit() * 0.4 - 0.15).collect();
        let net = FloatNet { h, w };
        let fen = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1";
        let board = Board::from_fen(fen).unwrap();
        let q = net.quantize();
        let quantised = q.evaluate(&q.refresh(&board), &board).score as f32 / SCALE as f32;
        // With a sure-loss target the output bias gradient reveals the output.
        let mut p = parse_position(&format!("{fen}|0|0")).unwrap();
        p.score = quantised;
        let i = FEATURES * h + h + p.bucket as usize * (4 * h + 2) + 4 * h;
        p.result = sigmoid(quantised);
        let mut g = vec![0.0; FloatNet::size(h)];
        net.gradient(&p, &mut g);
        assert!(g[i].abs() < 0.02);
    }

    #[test]
    fn nnue_gradient_is_correct() {
        let mut rng = Rng(9);
        let h = 4;
        let w: Vec<f32> = (0..FloatNet::size(h)).map(|_| rng.unit() * 0.3 - 0.13).collect();
        let p = parse_position(
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1|-150|0",
        )
        .unwrap();
        // The uncertainty target is a constant by design, so keep it saturated.
        let p = Position { score: 9.0, ..p };
        check(&w, |w, g| FloatNet { h, w: w.to_vec() }.gradient(&p, g), 1);
    }
}
