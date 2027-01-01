//! Draws the board as a picture: lit wood, carved pieces, and dust where pieces were taken.
use super::theme::{mix, Rgb, Theme};
use crate::types::{Color, Kind, Rng};

/// See tools/bake_art.py.
static ART: &[u8] = include_bytes!("art.bin");
const ART_SIZE: usize = 128;
pub type Piece = (Color, Kind);

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Word {
    Stardust,
    Checkmate,
    Stalemate,
    Draw,
    White,
    Black,
}

/// What stands still on the board. Squares count from the top left as shown.
#[derive(Clone, PartialEq)]
pub struct Still {
    pub pieces: [Option<Piece>; 64],
    pub hot: Vec<(u8, f32)>,
    /// Where the chosen piece can go, and whether it takes something there.
    pub dots: Vec<(u8, bool)>,
    pub check: Option<u8>,
    pub flip: bool,
}

/// A piece in the air; positions are in squares from the board's top left corner.
pub struct Mover {
    pub piece: Piece,
    pub x: f32,
    pub y: f32,
    pub lift: f32,
}

struct Sprite {
    px: Vec<[f32; 4]>,
    shadow: Vec<f32>,
}

#[derive(Clone)]
struct Grain {
    at: [f32; 2],
    go: [f32; 2],
    color: Rgb,
    life: f32,
    delay: f32,
    bend: [f32; 2],
}

pub struct Dust {
    born: f64,
    grains: Vec<Grain>,
}

pub struct Lettering {
    born: f64,
    word: Word,
    grains: Vec<Grain>,
}

pub struct Canvas {
    /// Pixels along one square's side.
    pub s: usize,
    pub px: Vec<Rgb>,
    still: Vec<Rgb>,
    drawn: Option<Still>,
    wood: Vec<Rgb>,
    sprites: Vec<Sprite>,
    ink: Rgb,
    hot: Rgb,
    dark: Rgb,
    /// Side of a grain of dust in pixels.
    grain: (usize, usize),
}

fn noise(rng: &mut Rng) -> f32 {
    ((0..6).map(|_| rng.unit()).sum::<f32>() - 3.0) * 1.4
}

fn plane(piece: usize, which: usize, x: f32, y: f32) -> f32 {
    let base = (piece * 3 + which) * ART_SIZE * ART_SIZE;
    let x = x.clamp(0.0, ART_SIZE as f32 - 1.001);
    let y = y.clamp(0.0, ART_SIZE as f32 - 1.001);
    let (i, j) = (x as usize, y as usize);
    let (u, v) = (x - i as f32, y - j as f32);
    let at = |i: usize, j: usize| ART[base + j * ART_SIZE + i] as f32 / 255.0;
    (at(i, j) * (1.0 - u) + at(i + 1, j) * u) * (1.0 - v)
        + (at(i, j + 1) * (1.0 - u) + at(i + 1, j + 1) * u) * v
}

fn mask(word: Word) -> (usize, usize, &'static [u8]) {
    let mut at = 36 * ART_SIZE * ART_SIZE;
    for k in 0.. {
        let size = |o: usize| u16::from_le_bytes([ART[at + o], ART[at + o + 1]]) as usize;
        let (w, h) = (size(0), size(2));
        if k == word as usize {
            return (w, h, &ART[at + 4..at + 4 + w * h]);
        }
        at += 4 + w * h;
    }
    unreachable!()
}

fn blur(a: &mut [f32], n: usize, r: usize) {
    let mut line = vec![0.0; n];
    for _ in 0..2 {
        for (step, stride) in [(1, n), (n, 1)] {
            for l in 0..n {
                for (i, v) in line.iter_mut().enumerate() {
                    *v = a[l * stride + i * step];
                }
                for i in 0..n {
                    let (lo, hi) = (i.saturating_sub(r), (i + r).min(n - 1));
                    a[l * stride + i * step] =
                        line[lo..=hi].iter().sum::<f32>() / (2 * r + 1) as f32;
                }
            }
        }
    }
}

fn index(p: Piece) -> usize {
    p.0.idx() * 6 + p.1.idx()
}

impl Canvas {
    /// `cell` is the size of a dot the screen can show, in pixels, so that dust is never finer.
    pub fn new(s: usize, cell: (usize, usize), t: &Theme) -> Self {
        let n = 8 * s;
        let mut c = Canvas {
            s,
            px: vec![[0; 3]; n * n],
            still: vec![[0; 3]; n * n],
            drawn: None,
            wood: vec![[0; 3]; n * n],
            sprites: Vec::new(),
            ink: t.ink,
            hot: t.hot,
            dark: mix(t.dark, [0; 3], 0.65),
            grain: (cell.0.max(s / 60).max(1), cell.1.max(s / 60).max(1)),
        };
        c.wood(t);
        for side in [&t.white, &t.black] {
            for _ in 0..6 {
                c.sprites.push(Self::sprite(
                    c.sprites.len(),
                    s,
                    side,
                    c.sprites.len() < 6,
                    cell.1 > 2,
                ));
            }
        }
        c
    }

    /// A piece at its size on the board, with a border of half a square for its shadow.
    fn sprite(piece: usize, s: usize, colors: &[Rgb; 2], white: bool, coarse: bool) -> Sprite {
        let n = 2 * s;
        let (size, samples) = (s as f32 * 0.95, 3);
        let scale = ART_SIZE as f32 / size;
        let off = s as f32 / 2.0 + (s as f32 - size) / 2.0;
        let mut px = vec![[0.0; 4]; n * n];
        for (i, p) in px.iter_mut().enumerate() {
            let (x, y) = ((i % n) as f32 - off, (i / n) as f32 - off);
            if x < -1.0 || y < -1.0 || x > size || y > size {
                continue;
            }
            for k in 0..samples * samples {
                let sub = |k: usize| (k as f32 + 0.5) / samples as f32;
                let (u, v) =
                    ((x + sub(k % samples)) * scale - 0.5, (y + sub(k / samples)) * scale - 0.5);
                let a = plane(piece, 0, u, v);
                let line = plane(piece, 1, u, v);
                let light = plane(piece, 2, u, v) * 2.0 - 0.5;
                let lit = (0.62 + 0.5 * (light - 0.3)).clamp(0.35, 1.12);
                let shine = (light - 0.86).clamp(0.0, 1.0).powf(1.3) * 2.2;
                // Coarse dots lose fine lines and deep shade, so they get a plainer piece.
                let (line, lit, shine) = match (coarse, white) {
                    (true, true) => (0.4 + 0.6 * line, 0.5 + 0.55 * lit, 0.0),
                    (true, false) => (0.7 * line, lit, shine * 0.5),
                    _ => (line, lit, shine),
                };
                let (lit, shine) =
                    if white { (lit, shine * 60.0) } else { (lit * 1.12, shine * 95.0) };
                for c in 0..3 {
                    let (lo, hi) = (colors[0][c] as f32, colors[1][c] as f32);
                    p[c] += a * ((lo + (hi - lo) * line) * lit + shine).min(255.0);
                }
                p[3] += a;
            }
            if p[3] > 0.0 {
                let a = p[3];
                p.iter_mut().take(3).for_each(|c| *c /= a);
                p[3] = a / (samples * samples) as f32;
            }
        }
        let mut shadow: Vec<f32> = px.iter().map(|p| p[3]).collect();
        blur(&mut shadow, n, (s / 22).max(1));
        if coarse {
            shadow.iter_mut().for_each(|a| *a *= 0.5);
        }
        Sprite { px, shadow }
    }

    fn wood(&mut self, t: &Theme) {
        let (s, n) = (self.s, 8 * self.s);
        for sq in 0..64 {
            let light = (sq % 8 + sq / 8) % 2 == 0;
            let base = if light { t.light } else { t.dark };
            // Without fine outlines, white pieces need more contrast to stand out.
            let coarse = self.grain.1 > 4;
            let base = mix(
                base,
                [0; 3],
                if !coarse {
                    0.0
                } else if light {
                    0.2
                } else {
                    0.1
                },
            );
            let mut rng = Rng(sq as u64 * 7919 + 17);
            // Fine grain: soft streaks, turned square by square.
            let mut streaks = vec![0.0f32; s * s];
            for line in 0..s {
                let (mut v, edge) = (noise(&mut rng), noise(&mut rng));
                for i in 0..s {
                    v = v * 0.97 + 0.24 * 0.5 * noise(&mut rng);
                    streaks[line * s + i] = v + edge * 0.6;
                }
            }
            let depth = t.grain * if light { 0.022 } else { 0.045 };
            for y in 0..s {
                for x in 0..s {
                    let along = (sq / 8 * 3 + sq % 8) % 2 == 0;
                    let g = streaks[if along { y * s + x } else { x * s + y }];
                    let (bx, by) = (sq % 8 * s + x, sq / 8 * s + y);
                    let far = (bx as f32 / n as f32 - 0.22).hypot(by as f32 / n as f32 - 0.18);
                    let k = (1.07 - 0.21 * far) * (1.0 + depth * g);
                    self.wood[by * n + bx] = base.map(|c| (c as f32 * k).clamp(0.0, 255.0) as u8);
                }
            }
        }
    }

    fn stamp(buf: &mut [Rgb], s: usize, sprite: &Sprite, x: f32, y: f32, lift: f32) {
        let n = 8 * s as i32;
        let w = 2 * s as i32;
        let half = s as f32 / 2.0;
        let scale = 1.0 + 0.10 * lift;
        let (px, py) = (x * s as f32 - half, y * s as f32 - half);
        let sample = |x: i32, y: i32, ox: f32, oy: f32| {
            // From a point of the picture back to the sprite, grown about its middle.
            let mid = s as f32;
            let u = (x as f32 - ox - mid) / scale + mid;
            let v = (y as f32 - oy - mid) / scale + mid;
            (u >= 0.0 && v >= 0.0 && u < w as f32 - 1.0 && v < w as f32 - 1.0).then_some((u, v))
        };
        let unit = s as f32 / 100.0;
        let drop = (px + (4.0 + 10.0 * lift) * unit, py + (6.0 + 14.0 * lift) * unit);
        let raise = (px, py - 5.0 * lift * unit);
        for (pass, (ox, oy)) in [drop, raise].into_iter().enumerate() {
            let (x0, y0) = (ox as i32 - 2, oy as i32 - 2);
            for y in y0.max(0)..(y0 + w + 4 + s as i32 / 5).min(n) {
                for x in x0.max(0)..(x0 + w + 4 + s as i32 / 5).min(n) {
                    let Some((u, v)) = sample(x, y, ox, oy) else { continue };
                    let out = &mut buf[(y * n + x) as usize];
                    if pass == 0 {
                        let a = sprite.shadow[v as usize * w as usize + u as usize];
                        if a > 0.004 {
                            *out = mix(*out, [16, 10, 8], a * (0.60 - 0.15 * lift));
                        }
                        continue;
                    }
                    let (i, j) = (u as usize, v as usize);
                    let (fu, fv) = (u - i as f32, v - j as f32);
                    let at = |i: usize, j: usize| sprite.px[j * w as usize + i];
                    let near = [
                        (at(i, j), (1.0 - fu) * (1.0 - fv)),
                        (at(i + 1, j), fu * (1.0 - fv)),
                        (at(i, j + 1), (1.0 - fu) * fv),
                        (at(i + 1, j + 1), fu * fv),
                    ];
                    let a: f32 = near.iter().map(|(p, k)| p[3] * k).sum();
                    if a > 0.004 {
                        for (c, o) in out.iter_mut().enumerate() {
                            let v: f32 = near.iter().map(|(p, k)| p[c] * p[3] * k).sum();
                            *o = (*o as f32 * (1.0 - a) + v).clamp(0.0, 255.0) as u8;
                        }
                    }
                }
            }
        }
    }

    fn redraw_still(&mut self, v: &Still) {
        let (s, n) = (self.s, 8 * self.s);
        self.still.copy_from_slice(&self.wood);
        let r = s as f32;
        let mut tint = |sq: u8, color: Rgb, how: &dyn Fn(f32, f32) -> f32| {
            let (bx, by) = (sq as usize % 8 * s, sq as usize / 8 * s);
            for y in 0..s {
                for x in 0..s {
                    let k = how((x as f32 + 0.5) / r - 0.5, (y as f32 + 0.5) / r - 0.5);
                    if k > 0.0 {
                        let p = &mut self.still[(by + y) * n + bx + x];
                        *p = mix(*p, color, k.min(1.0));
                    }
                }
            }
        };
        for &(sq, k) in &v.hot {
            tint(sq, self.hot, &|_, _| k);
        }
        if let Some(sq) = v.check {
            tint(sq, [214, 52, 38], &|x, y| 0.95 - 1.15 * x.hypot(y));
        }
        for &(sq, takes) in &v.dots {
            let edge = |d: f32| (d * r + 0.5).clamp(0.0, 1.0);
            if takes {
                tint(sq, self.dark, &|x, y| {
                    0.55 * edge(x.hypot(y) - 0.42) * edge(0.49 - x.hypot(y))
                });
            } else {
                tint(sq, self.dark, &|x, y| 0.55 * edge(0.14 - x.hypot(y)));
            }
        }
        for (i, p) in v.pieces.iter().enumerate() {
            if let Some(p) = p {
                let (x, y) = ((i % 8) as f32, (i / 8) as f32);
                Self::stamp(&mut self.still, s, &self.sprites[index(*p)], x, y, 0.0);
            }
        }
        self.drawn = Some(v.clone());
    }

    /// Draws one frame. `dim` from 0 to 1 darkens the board beneath lettering.
    pub fn draw(
        &mut self,
        still: &Still,
        movers: &[Mover],
        dust: &[Dust],
        letters: Option<&Lettering>,
        dim: f32,
        now: f64,
    ) {
        if self.drawn.as_ref() != Some(still) {
            self.redraw_still(still);
        }
        self.px.copy_from_slice(&self.still);
        for m in movers {
            let sprite = &self.sprites[index(m.piece)];
            Self::stamp(&mut self.px, self.s, sprite, m.x, m.y, m.lift);
        }
        for d in dust {
            let t = (now - d.born) as f32;
            let slow = (1.0 - (-3.2 * t).exp()) / 3.2;
            for g in &d.grains {
                let fade = (1.0 - t / g.life).max(0.0).powf(0.8);
                let (x, y) = (g.at[0] + g.go[0] * slow, g.at[1] + g.go[1] * slow + 0.26 * t * t);
                self.speck(x, y, g.color, fade);
            }
        }
        if dim > 0.0 {
            let keep = ((1.0 - 0.78 * dim) * 256.0) as u32;
            self.px.iter_mut().flatten().for_each(|c| *c = ((*c as u32 * keep) >> 8) as u8);
        }
        if let Some(l) = letters {
            self.letters(l, (now - l.born) as f32);
        }
    }

    fn speck(&mut self, x: f32, y: f32, color: Rgb, a: f32) {
        let (s, n) = (self.s as f32, 8 * self.s);
        if a < 0.02 || x < 0.0 || y < 0.0 {
            return;
        }
        // Grains sit on the grid of dots that the screen can show.
        let (gw, gh) = self.grain;
        let (i, j) = ((x * s) as usize / gw * gw, (y * s) as usize / gh * gh);
        if i + gw <= n && j + gh <= n {
            for y in j..j + gh {
                for p in &mut self.px[y * n + i..y * n + i + gw] {
                    *p = mix(*p, color, a);
                }
            }
        }
    }

    fn letters(&mut self, l: &Lettering, t: f32) {
        let solid = ((t - Lettering::TIME + 0.45) / 0.4).clamp(0.0, 1.0);
        if solid < 1.0 {
            for g in &l.grains {
                let w = ((t - g.delay) / 0.95).clamp(0.0, 1.0);
                let w = w * w * w * (w * (6.0 * w - 15.0) + 10.0);
                let arc = (std::f32::consts::PI * w).sin();
                let x = g.at[0] + (g.go[0] - g.at[0]) * w + g.bend[0] * arc;
                let y = g.at[1] + (g.go[1] - g.at[1]) * w + g.bend[1] * arc;
                let a = if t < g.delay { g.life } else { 0.95 };
                self.speck(x, y, mix(g.color, self.ink, w), a * (1.0 - solid));
            }
        }
        if solid > 0.0 {
            let (w, h, m) = mask(l.word);
            let (n, k) = (8 * self.s, Lettering::scale(w) * self.s as f32);
            let (x0, y0) =
                (n as f32 / 2.0 - w as f32 * k / 2.0, n as f32 / 2.0 - h as f32 * k / 2.0);
            let steps = (1.0 / k).ceil().clamp(1.0, 4.0) as usize;
            for y in y0 as usize..((y0 + h as f32 * k) as usize + 1).min(n) {
                for x in x0.max(0.0) as usize..((x0 + w as f32 * k) as usize + 1).min(n) {
                    let mut a = 0.0;
                    for q in 0..steps * steps {
                        let sub = |q: usize| (q as f32 + 0.5) / steps as f32;
                        let u = (x as f32 + sub(q % steps) - x0) / k - 0.5;
                        let v = (y as f32 + sub(q / steps) - y0) / k - 0.5;
                        if u >= 0.0 && v >= 0.0 && u + 1.0 < w as f32 && v + 1.0 < h as f32 {
                            let (i, j) = (v as usize * w + u as usize, (u.fract(), v.fract()));
                            let at = |i: usize| m[i] as f32;
                            a += (at(i) * (1.0 - j.0) + at(i + 1) * j.0) * (1.0 - j.1)
                                + (at(i + w) * (1.0 - j.0) + at(i + w + 1) * j.0) * j.1;
                        }
                    }
                    let a = a / (255 * steps * steps) as f32;
                    let p = &mut self.px[y * n + x];
                    *p = mix(*p, self.ink, a * solid);
                }
            }
        }
    }

    /// Random points of a piece standing at (x, y), with their colours.
    fn scrape(&self, p: Piece, x: f32, y: f32, count: usize, rng: &mut Rng) -> Vec<Grain> {
        let (s, n) = (self.s, 2 * self.s);
        let sprite = &self.sprites[index(p)];
        let solid: Vec<usize> = (0..n * n).filter(|&i| sprite.px[i][3] > 0.55).collect();
        let point = |rng: &mut Rng| {
            let i = solid[rng.below(solid.len())];
            let p = sprite.px[i];
            Grain {
                at: [
                    x + ((i % n) as f32 + rng.unit()) / s as f32 - 0.5,
                    y + ((i / n) as f32 + rng.unit()) / s as f32 - 0.5,
                ],
                go: [0.0; 2],
                color: [p[0] as u8, p[1] as u8, p[2] as u8],
                life: 1.0,
                delay: 0.0,
                bend: [0.0; 2],
            }
        };
        (0..count).map(|_| point(rng)).collect()
    }

    fn count(&self, fine: usize) -> usize {
        // Fewer grains where each one is bigger.
        (fine * self.s * self.s / (2500 * self.grain.0 * self.grain.1)).clamp(fine / 12, fine)
    }

    /// The piece at (x, y) crumbles, blown along `push`.
    pub fn crumble(&self, p: Piece, x: f32, y: f32, push: [f32; 2], now: f64) -> Dust {
        let mut rng = Rng((now * 1e6) as u64 | 1);
        let mut grains = self.scrape(p, x, y, self.count(1500), &mut rng);
        let len = push[0].hypot(push[1]).max(0.01);
        for g in &mut grains {
            let power = -(rng.unit().max(1e-3) * rng.unit().max(1e-3)).ln() * 0.75;
            for i in 0..2 {
                let out = g.at[i] - [x, y][i] - 0.5;
                g.go[i] = out * 2.0 + push[i] / len * power + noise(&mut rng) * 0.35;
            }
            g.go[1] -= 0.25;
            g.life = 0.55 + 0.8 * rng.unit();
        }
        Dust { born: now, grains }
    }

    /// A word made of the dust of `from`, or of dust drifting in from the edges.
    pub fn letter(&self, word: Word, from: &[(Piece, f32, f32)], now: f64) -> Lettering {
        let mut rng = Rng((now * 1e6) as u64 | 1);
        let total = self.count(26000);
        let mut grains: Vec<Grain> = from
            .iter()
            .flat_map(|&(p, x, y)| self.scrape(p, x, y, total / from.len(), &mut rng))
            .collect();
        while from.is_empty() && grains.len() < total {
            let at = [rng.unit() * 8.0, rng.unit() * 8.0];
            grains.push(Grain {
                at,
                go: at,
                color: mix(self.ink, self.hot, rng.unit()),
                life: 0.0,
                delay: 0.0,
                bend: [0.0; 2],
            });
        }
        let (w, h, m) = mask(word);
        let k = Lettering::scale(w);
        let inked: Vec<usize> = (0..w * h).filter(|&i| m[i] > 110).collect();
        let mut goals: Vec<[f32; 2]> = (0..grains.len())
            .map(|_| {
                let i = inked[rng.below(inked.len())];
                let x = ((i % w) as f32 + rng.unit() - w as f32 / 2.0) * k + 4.0;
                [x, ((i / w) as f32 + rng.unit() - h as f32 / 2.0) * k + 4.0]
            })
            .collect();
        // Left goes to left, roughly, so that the cloud sweeps instead of crossing itself.
        let mut blur = |v: f32| ((v + noise(&mut rng) * 0.6) * 1000.0) as i32;
        goals.sort_by_cached_key(|g| blur(g[0]));
        grains.sort_by_cached_key(|g| blur(g.at[0]));
        for (g, goal) in grains.iter_mut().zip(goals) {
            g.go = goal;
            g.delay = 0.38 * rng.unit() + 0.22 * (goal[0] / 8.0).clamp(0.0, 1.0);
            g.bend = [noise(&mut rng) * 0.7, noise(&mut rng) * 0.95 - 0.7];
        }
        Lettering { born: now, word, grains }
    }
}

impl Dust {
    pub fn done(&self, now: f64) -> bool {
        now - self.born > 1.4
    }
}

impl Lettering {
    /// Seconds until the word stands.
    pub const TIME: f32 = 1.6;
    /// Squares per pixel of the mask: words share a height, and the longest fits the board.
    fn scale(width: usize) -> f32 {
        (7.3 / width as f32).min(0.0125)
    }
    pub fn done(&self, now: f64) -> bool {
        (now - self.born) as f32 > Self::TIME
    }
}
