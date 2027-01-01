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

/// Whether the height `of` a place crosses a multiple of `step` here: a line without gaps.
fn border(x: usize, y: usize, of: impl Fn(usize, usize) -> f32, step: f32) -> bool {
    let band = |x, y| (of(x, y) / step).floor();
    band(x, y) != band(x + 1, y) || band(x, y) != band(x, y + 1)
}

/// How strongly the ground is marked at a dot, as if every square had 16 dots a side.
fn grain(ground: Ground, dark: bool, sq: usize, i: usize, j: usize) -> f32 {
    let (x, y) = (sq % 8 * 16 + i, sq / 8 * 16 + j);
    // A small shape, at a place of its own in every quarter of a square.
    let shape = |rows: [&[u8]; 3], odds: u32| {
        let spot = noise(x / 8 + 31, y / 8 + 7);
        let (a, b) = ((spot >> 4) as usize % 6, (spot >> 9) as usize % 6);
        let (u, v) = ((x % 8).wrapping_sub(a), (y % 8).wrapping_sub(b));
        spot % 100 < odds && u < 3 && v < 3 && rows[v].get(u) == Some(&b'#')
    };
    let strong = |yes: bool, v: f32| if yes { v } else { 0.0 };
    match ground {
        Ground::Flat => 0.0,
        Ground::Wood => {
            // Every square is its own plank: long lines that bend a little.
            let bend = (hills(x + sq * 40, y / 3, 9) * 3.0) as usize;
            let line = noise(sq, (j + bend) / 2) % 10;
            [0.26, 0.14, 0.07].get(line as usize).copied().unwrap_or(0.0)
        }
        Ground::Dither => strong((x + y) % 2 == 0 && y % 16 >= 12, 0.10),
        Ground::Waves => {
            let (row, along) = (y / 4, x + noise(y / 4, 3) as usize % 16);
            let crest = [1, 0, 0, 1, 2, 2, 2, 2][along % 8] == y % 4;
            strong(crest && noise(along / 8, row) % 100 < 45, if dark { 0.34 } else { 0.5 })
        }
        Ground::Grass => strong(shape([b"#.#", b"#.#", b".#."], 42), 0.34),
        Ground::Petals => strong(dark && shape([b".##", b"##.", b"#.."], 30), 0.42),
        Ground::Marble => {
            let line =
                border(x, y, |x, y| x as f32 * 0.5 + y as f32 * 0.8 + 34.0 * hills(x, y, 21), 19.0);
            strong(line, if dark { 0.42 } else { 0.6 }) + 0.12 * hills(x, y, 13)
        }
        Ground::Cracks => {
            let heat = |x, y| x as f32 * 0.9 - y as f32 * 0.5 + 64.0 + 46.0 * hills(x, y, 17);
            strong(dark && border(x, y, heat, 27.0), 0.45 + 0.5 * hills(x, y, 11))
        }
        Ground::Stars => {
            let star = noise(x, y) % 1000;
            strong(star < 9, 0.9) + strong((9..30).contains(&star), 0.32)
        }
        Ground::Frost => strong((i + 2 * j + sq * 5) % 21 < 2 && hills(x, y, 9) > 0.5, 0.6),
        Ground::Dots => strong(dark && x % 2 == 0 && y % 2 == 0, 0.22),
        Ground::Brick => {
            let (row, shift) = (j / 4, (j / 4 % 2) * 4);
            let seam = j % 4 == 3 || (i + shift) % 8 == 7;
            let tone = noise(sq * 8 + row, (i + shift) / 8) % 4;
            if seam {
                0.34
            } else {
                tone as f32 * 0.04
            }
        }
        Ground::Grid => strong(i == 0 || j == 0, 0.75),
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
            _ if self.n == 8 => t.ink(side),
            _ if slim(self.n) => {
                let fill = t.ink(side);
                let rim = if fill == shades[0] { shades[3] } else { shades[0] };
                return self.bordered(kind, i, false, fill, rim);
            }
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
                        _ if t.ground == Ground::Grid || t.frame.is_none() => base,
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
                    let c = match t.open() {
                        true => self.printed(piece, i, self.at(x, y)),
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

    /// A dot of a piece on an open board: white or black, always with a border.
    fn printed(&self, (side, kind): Piece, i: usize, under: Option<Rgb>) -> Option<Rgb> {
        const GREY: Rgb = [136; 3];
        let (fill, line) =
            if side == Color::White { ([255; 3], [0; 3]) } else { ([0; 3], [255; 3]) };
        // The border is grey where the other colour would not show.
        let hidden = if side == Color::White { CLEAR } else { [255; 3] };
        let rim = if under? == hidden { GREY } else { line };
        if self.n == 8 {
            // No room for a border: grey where the piece would not show.
            let hidden = under? == fill || (under? == CLEAR && side == Color::Black);
            let grey = if side == Color::White { [168; 3] } else { [112; 3] };
            let solid = self.sprites[kind as usize][i] != b'.';
            return solid.then_some(if hidden { grey } else { fill });
        }
        if slim(self.n) {
            return self.bordered(kind, i, under? == fill, fill, rim);
        }
        match self.sprites[kind as usize][i] {
            b'.' => None,
            _ if self.outer(kind, i) => Some(rim),
            b'#' => Some(line),
            _ => Some(fill),
        }
    }

    /// A dot of a slim piece. A character has only two colours, so where one shows the square
    /// and the piece, the piece is all border there, unless it has the square's colour.
    fn bordered(&self, kind: Kind, i: usize, same: bool, fill: Rgb, rim: Rgb) -> Option<Rgb> {
        let (n, sprite) = (self.n, &self.sprites[kind as usize]);
        match sprite[i] {
            b'.' => return None,
            b'#' | b'x' => return Some(rim),
            _ => {}
        }
        let (x, y) = (i % n / 2 * 2, i / n / 4 * 4);
        let edge = (0..8).any(|k| sprite[(y + k / 2) * n + x + k % 2] == b'.');
        Some(if edge && !same { rim } else { fill })
    }

    /// Whether a dot of a piece lies on its rim.
    fn outer(&self, kind: Kind, i: usize) -> bool {
        let (n, sprite) = (self.n as i32, &self.sprites[kind as usize]);
        let thick = if n < 24 { 1 } else { 2 };
        let (x, y) = (i as i32 % n, i as i32 / n);
        let out = |x: i32, y: i32| {
            let inside = (0..n).contains(&x) && (0..n).contains(&y);
            !inside || sprite[(y * n + x) as usize] == b'.'
        };
        [(-thick, 0), (thick, 0), (0, -thick), (0, thick)].iter().any(|d| out(x + d.0, y + d.1))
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
