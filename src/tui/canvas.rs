//! The board as pixel art: squares of `n` by `n` dots, and pieces drawn by hand for each `n`.
use super::theme::{mix, Ground, Rgb, Theme, ALARM, CLEAR};
use crate::types::*;
use std::collections::HashMap;

pub type Piece = (Color, Kind);

/// Arrows and marked squares.
const MARK: Rgb = [240, 128, 48];

fn light(c: Rgb) -> bool {
    c.iter().map(|&v| v as u32).sum::<u32>() > 330
}

/// A dot of a taken piece, flying off.
pub struct Bit {
    at: [f32; 2],
    speed: [f32; 2],
    color: Rgb,
    born: f64,
    life: f64,
}

/// What the board shows. Squares count from the top left, places are in dots.
#[derive(Default)]
pub struct Scene {
    pub pieces: Vec<(Piece, i32, i32)>,
    pub last: Vec<usize>,
    pub picked: Option<usize>,
    pub check: Option<usize>,
    /// Where a piece may go, and whether it takes there.
    pub dots: Vec<(usize, bool)>,
    /// Squares and arrows somebody marked; an arrow onto its own square is a marked square.
    pub marks: Vec<(usize, usize)>,
    /// Pieces that can be won.
    pub loose: Vec<usize>,
    /// The square chosen with the keys.
    pub cursor: Option<usize>,
    /// Squares that show what a pawn may become.
    pub offers: Vec<usize>,
}

/// How the pieces are drawn.
#[derive(Clone, Copy, PartialEq, Default)]
pub enum Look {
    #[default]
    Shaded,
    Flat,
}

pub struct Canvas {
    /// Dots along a square.
    pub n: usize,
    pub px: Vec<Rgb>,
    /// For each kind of piece, rows of '#', 'd', 'm', 'w' and '.'.
    sprites: Vec<Vec<u8>>,
    pub look: Look,
    /// The empty board of each theme, drawn once.
    floor: HashMap<&'static str, Vec<Rgb>>,
}

/// A number that looks random but is always the same for the same place.
fn noise(x: usize, y: usize) -> u32 {
    let h = (x as u32).wrapping_mul(0x9E37_79B1) ^ (y as u32).wrapping_mul(0x85EB_CA77);
    let h = (h ^ (h >> 15)).wrapping_mul(0xC2B2_AE3D);
    h ^ (h >> 13)
}

/// Smooth noise from 0 to 1, with hills `size` dots wide.
fn hills(x: usize, y: usize, size: usize) -> f32 {
    let at = |i: usize, j: usize| (noise(x / size + i, y / size + j) % 1000) as f32 / 1000.0;
    let (u, v) = ((x % size) as f32 / size as f32, (y % size) as f32 / size as f32);
    let (u, v) = (u * u * (3.0 - 2.0 * u), v * v * (3.0 - 2.0 * v));
    (at(0, 0) * (1.0 - u) + at(1, 0) * u) * (1.0 - v) + (at(0, 1) * (1.0 - u) + at(1, 1) * u) * v
}

/// How strongly the ground is marked at a dot, as if every square had 16 dots a side.
fn grain(ground: Ground, dark: bool, sq: usize, i: usize, j: usize) -> f32 {
    let (x, y) = (sq % 8 * 16 + i, sq / 8 * 16 + j);
    match ground {
        Ground::Flat => 0.0,
        Ground::Wood => {
            // Every square is its own plank: long lines that bend a little.
            let bend = (hills(x + sq * 40, y / 3, 9) * 3.0) as usize;
            let line = noise(sq, (j + bend) / 2) % 10;
            [0.26, 0.14, 0.07].get(line as usize).copied().unwrap_or(0.0)
        }
        Ground::Waves => {
            let (row, along) = (y / 4, x + noise(y / 4, 3) as usize % 16);
            let crest = [1, 0, 0, 1, 2, 2, 2, 2][along % 8] == y % 4;
            match crest && noise(along / 8, row) % 100 < 45 {
                true if dark => 0.34,
                true => 0.5,
                false => 0.0,
            }
        }
    }
}

/// Whether squares of `n` dots have the slim pieces, drawn for block characters.
fn slim(n: usize) -> bool {
    matches!(n, 8 | 12 | 16 | 20)
}

/// The pieces for squares of `n` dots.
fn sprites(n: usize) -> Vec<Vec<u8>> {
    if n < 8 {
        return Vec::new();
    }
    let names = ["pawn", "knight", "bishop", "rook", "queen", "king"];
    let text = include_str!("pieces.txt");
    let rows = |title: String, count: usize| -> Vec<&[u8]> {
        text.lines().skip_while(|l| *l != title).skip(1).take(count).map(str::as_bytes).collect()
    };
    let find = |name: &&str| {
        let mut sprite = vec![b'.'; n * n];
        if slim(n) {
            let art = rows(format!("slim {n} {name}"), n / 2);
            for (i, dot) in sprite.iter_mut().enumerate() {
                let (x, y) = (i % n, i / n / 2);
                *dot = art[y][x];
            }
            return sprite;
        }
        // The others have square dots, and lie in the middle of their square.
        let size = if (24..32).contains(&n) { 12 } else { 16 };
        let scale = n / size;
        let pad = (n - size * scale) / 2;
        let art = rows(format!("{size} {name}"), size);
        for y in 0..size * scale {
            for x in 0..size * scale {
                sprite[(y + pad) * n + pad + x] = art[y / scale][x / scale];
            }
        }
        sprite
    };
    names.iter().map(find).collect()
}

impl Canvas {
    pub fn new(n: usize) -> Self {
        Canvas {
            n,
            px: vec![[0; 3]; 64 * n * n],
            sprites: sprites(n),
            look: Look::Shaded,
            floor: HashMap::new(),
        }
    }

    /// Whether there is room for drawn pieces.
    pub fn drawn(&self) -> bool {
        !self.sprites.is_empty()
    }

    fn color(&self, t: &Theme, (side, kind): Piece, i: usize) -> Option<Rgb> {
        let shades = &t.sides[side.idx()];
        let black = (side == Color::Black) as usize;
        Some(match self.sprites[kind as usize][i] {
            b'.' => return None,
            b'#' => shades[0],
            _ if self.look == Look::Flat => shades[3 - black],
            b'd' => shades[1],
            b'm' => shades[2],
            b'w' => shades[3],
            _ => return None,
        })
    }

    /// An empty square's colour at a dot.
    fn floor(&self, t: &Theme, sq: usize, i: usize, j: usize) -> Rgb {
        let n = self.n;
        let dark = (sq / 8 + sq % 8) % 2;
        let down = (sq / 8 * n + j) as f32 / (8 * n - 1) as f32;
        // In a few steps rather than smoothly, with a ragged edge between them.
        let ragged = if (i + j).is_multiple_of(2) { 0.25 } else { -0.25 };
        let down = ((down * 24.0 + ragged).round() / 24.0).clamp(0.0, 1.0);
        if t.squares[dark] == CLEAR {
            return CLEAR;
        }
        let base = mix(t.squares[dark], t.low[dark], down);
        if n < 8 {
            // Too small for anything but the colour.
            return base;
        }
        mix(
            base,
            t.fleck,
            grain(
                t.ground,
                dark == 1,
                sq,
                i * 16 / n,
                if slim(n) { j / 2 * 2 } else { j } * 16 / n,
            )
            .min(1.0),
        )
    }

    pub fn draw(&mut self, t: &Theme, scene: &Scene, bits: &[Bit], now: f64) {
        let n = self.n;
        if !self.floor.contains_key(t.name) {
            let at = |p: usize| {
                let (x, y) = (p % (8 * n), p / (8 * n));
                self.floor(t, y / n * 8 + x / n, x % n, y % n)
            };
            let floor = (0..64 * n * n).map(at).collect();
            self.floor.insert(t.name, floor);
        }
        let ground = &self.floor[t.name];
        for sq in 0..64 {
            let mut tint: Vec<(Rgb, f32)> = Vec::new();
            if n < 8 {
                // Without lines around them, both sides must stand out from the square.
                tint.push(([20; 3], 0.25));
            }
            if scene.last.contains(&sq) {
                tint.push((t.hot, 0.5));
            }
            if scene.picked == Some(sq) {
                tint.push((t.hot, 0.8));
            }
            if scene.marks.contains(&(sq, sq)) {
                tint.push((MARK, 0.55));
            }
            if scene.check == Some(sq) {
                tint.push((ALARM, 0.7));
            }
            if scene.offers.contains(&sq) {
                tint = vec![(t.hot, 0.9)];
            }
            let dot = scene.dots.iter().find(|d| d.0 == sq);
            if n < 8 && dot.is_some_and(|d| d.1) {
                tint.push((ALARM, 0.45));
            }
            for j in 0..n {
                for i in 0..n {
                    let (a, z) = (i.min(j), i.max(j));
                    let floor = ground[(sq / 8 * n + j) * 8 * n + sq % 8 * n + i];
                    let open = floor == CLEAR;
                    let base = match tint.last() {
                        // There is nothing to mix with.
                        Some(&(to, _)) if open => mix(to, [0; 3], 0.15),
                        _ => tint.iter().fold(floor, |c, &(to, much)| mix(c, to, much)),
                    };
                    let mark = match base {
                        CLEAR => [128; 3],
                        _ => mix(base, if light(base) { [0; 3] } else { [255; 3] }, 0.4),
                    };
                    let mut c = match () {
                        _ if t.frame.is_none() => base,
                        _ if !slim(n) && a == 0 => mix(base, [255; 3], 0.16),
                        _ if !slim(n) && z == n - 1 => mix(base, [0; 3], 0.08),
                        _ => base,
                    };
                    // How far from the middle, and from the nearest corner.
                    let off = |v: usize| (2 * v + 1).abs_diff(n);
                    let edge = |v: usize| v.min(n - 1 - v);
                    let marked = match dot {
                        Some((_, true)) => n >= 8 && edge(i) + edge(j) < n / 4,
                        Some(_) => {
                            // Round, where there are enough dots for it.
                            let near = off(i).max(off(j)) < (n / 3).max(2);
                            near && (n < 12 || off(i) + off(j) < n / 2)
                        }
                        None => false,
                    };
                    if marked {
                        c = mark;
                    }
                    let corner = edge(i).min(edge(j)) < (n / 8).max(1)
                        && edge(i).max(edge(j)) < (n / 3).max(2);
                    if corner && scene.loose.contains(&sq) {
                        c = ALARM;
                    }
                    if corner && scene.cursor == Some(sq) {
                        c = match base {
                            _ if t.open() => t.hot,
                            _ if light(base) => [16, 20, 32],
                            _ => [255; 3],
                        };
                    }
                    self.px[(sq / 8 * n + j) * 8 * n + sq % 8 * n + i] = c;
                }
            }
        }
        if self.drawn() {
            if !slim(n) && t.frame.is_some() {
                // A short shadow to the right.
                for &((_, kind), x, y) in &scene.pieces {
                    for i in 0..n * n {
                        if self.sprites[kind as usize][i] == b'.' {
                            continue;
                        }
                        self.shade(x + (i % n) as i32 + 1, y + (i / n) as i32, [0; 3], 0.28);
                    }
                }
            }
            for &(piece, x, y) in &scene.pieces {
                for i in 0..n * n {
                    let (x, y) = (x + (i % n) as i32, y + (i / n) as i32);
                    let c = match slim(n) {
                        true => self.slim(t, piece, i, self.at(x, y)),
                        false => self.color(t, piece, i),
                    };
                    if let Some(c) = c {
                        self.dot(x, y, c);
                    }
                }
            }
        }
        for &(a, z) in scene.marks.iter().filter(|m| m.0 != m.1) {
            self.arrow(a, z);
        }
        for b in bits {
            let u = (now - b.born) as f32;
            let fall = 5.0 * n as f32 * u * u;
            let at = [b.at[0] + b.speed[0] * u, b.at[1] + b.speed[1] * u + fall];
            self.dot(at[0].round() as i32, at[1].round() as i32, b.color);
        }
    }

    /// A dot of a slim piece: one colour inside and the same border everywhere. A character
    /// has only two colours, so where one shows the square too, the piece is all border there.
    fn slim(&self, t: &Theme, (side, kind): Piece, i: usize, under: Option<Rgb>) -> Option<Rgb> {
        let (n, sprite) = (self.n, &self.sprites[kind as usize]);
        let [line, _, body, bright] = t.sides[side.idx()];
        let fill = if side == Color::White { bright } else { body };
        if n == 8 && sprite[i] != b'.' {
            // No room for a border.
            return Some(if under == Some(fill) { mix(fill, line, 0.35) } else { fill });
        }
        match sprite[i] {
            b'.' => return None,
            b'#' | b'x' => return Some(line),
            _ => {}
        }
        let (x, y) = (i % n / 2 * 2, i / n / 4 * 4);
        let edge = (0..8).any(|k| sprite[(y + k / 2) * n + x + k % 2] == b'.');
        Some(if edge && under != Some(fill) { line } else { fill })
    }

    fn at(&self, x: i32, y: i32) -> Option<Rgb> {
        let wide = 8 * self.n as i32;
        let inside = (0..wide).contains(&x) && (0..wide).contains(&y);
        inside.then(|| self.px[(y * wide + x) as usize])
    }

    fn dot(&mut self, x: i32, y: i32, c: Rgb) {
        let wide = 8 * self.n as i32;
        if (0..wide).contains(&x) && (0..wide).contains(&y) {
            self.px[(y * wide + x) as usize] = c;
        }
    }

    fn shade(&mut self, x: i32, y: i32, c: Rgb, much: f32) {
        let wide = 8 * self.n as i32;
        if (0..wide).contains(&x) && (0..wide).contains(&y) {
            let p = &mut self.px[(y * wide + x) as usize];
            *p = if *p == CLEAR { c } else { mix(*p, c, much) };
        }
    }

    /// An arrow from the middle of one square to the middle of another.
    fn arrow(&mut self, from: usize, to: usize) {
        let n = self.n as f32;
        let middle = |sq: usize| [(sq % 8) as f32 + 0.5, (sq / 8) as f32 + 0.5].map(|v| v * n);
        let (a, z) = (middle(from), middle(to));
        let long = (z[0] - a[0]).hypot(z[1] - a[1]);
        let way = [(z[0] - a[0]) / long, (z[1] - a[1]) / long];
        let (head, thick) = (n * 0.45, (n / 14.0).max(0.7));
        for y in 0..8 * self.n as i32 {
            for x in 0..8 * self.n as i32 {
                let d = [x as f32 + 0.5 - a[0], y as f32 + 0.5 - a[1]];
                let along = d[0] * way[0] + d[1] * way[1];
                let off = (d[0] * way[1] - d[1] * way[0]).abs();
                let shaft = along > n * 0.3 && along <= long - head && off <= thick;
                let tip = along > long - head && along <= long && off <= (long - along) * 0.75;
                if shaft || tip {
                    self.shade(x, y, MARK, 0.85);
                }
            }
        }
    }

    /// Breaks a piece at (x, y) into its dots, pushed along `push`.
    pub fn smash(
        &self,
        t: &Theme,
        piece: Piece,
        (x, y): (i32, i32),
        push: [f32; 2],
        now: f64,
    ) -> Vec<Bit> {
        if !self.drawn() {
            return Vec::new();
        }
        let n = self.n;
        let mut rng = Rng(7 + (x * 131 + y) as u64);
        let long = push[0].hypot(push[1]).max(1.0);
        let mut throw = |p: f32| (rng.unit() - 0.5 + 0.9 * p / long) * 2.4 * n as f32;
        let dots = (0..n * n).filter_map(|i| {
            let color = self.color(t, piece, i)?;
            Some(Bit {
                at: [(x + (i % n) as i32) as f32, (y + (i / n) as i32) as f32],
                speed: [throw(push[0]), throw(push[1]) - 1.2 * n as f32],
                color,
                born: now,
                life: 0.25 + 0.45 * ((i * 7919) % 97) as f64 / 97.0,
            })
        });
        dots.collect()
    }
}

impl Bit {
    pub fn gone(&self, now: f64) -> bool {
        now > self.born + self.life
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_size_has_every_piece() {
        for n in [8, 12, 16, 18, 20, 24, 28, 32, 36] {
            let c = Canvas::new(n);
            assert!(c.sprites.len() == 6 && c.sprites.iter().all(|s| s.len() == n * n), "{n}");
        }
        assert!(!Canvas::new(4).drawn());
    }
}
