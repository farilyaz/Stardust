//! The board as pixel art: squares of `n` by `n` dots, and pieces drawn by hand for each `n`.
use super::theme::{mix, Rgb, Theme, ALARM};
use crate::types::*;

pub type Piece = (Color, Kind);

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
}

pub struct Canvas {
    /// Dots along a square.
    pub n: usize,
    pub px: Vec<Rgb>,
    /// For each kind of piece, rows of '#', 'd', 'm', 'w' and '.'.
    sprites: Vec<Vec<u8>>,
}

fn sprites(n: usize) -> Vec<Vec<u8>> {
    let names = ["pawn", "knight", "bishop", "rook", "queen", "king"];
    let text = include_str!("pieces.txt");
    let find = |name: &&str| {
        let mut lines = text.lines().skip_while(|l| *l != format!("{n} {name}")).skip(1);
        lines.by_ref().take(n).flat_map(str::bytes).collect::<Vec<u8>>()
    };
    names.iter().map(find).filter(|s| !s.is_empty()).collect()
}

impl Canvas {
    pub fn new(n: usize) -> Self {
        Canvas { n, px: vec![[0; 3]; 64 * n * n], sprites: sprites(n) }
    }

    /// Whether there is room for drawn pieces.
    pub fn drawn(&self) -> bool {
        !self.sprites.is_empty()
    }

    fn color(&self, t: &Theme, (side, kind): Piece, i: usize) -> Option<Rgb> {
        let shades = &t.sides[side.idx()];
        Some(match self.sprites[kind as usize][i] {
            b'#' => shades[0],
            b'd' => shades[1],
            b'm' => shades[2],
            // The smallest pieces are all one colour: the side's extreme.
            b'w' if self.n < 8 && side == Color::Black => shades[0],
            b'w' => shades[3],
            _ => return None,
        })
    }

    pub fn draw(&mut self, t: &Theme, scene: &Scene, bits: &[Bit], now: f64) {
        let n = self.n;
        for sq in 0..64 {
            let dark = (sq / 8 + sq % 8) % 2;
            let mut base = t.squares[dark];
            if n < 8 {
                // Without lines around them, both sides must stand out from the square.
                base = mix(base, [20; 3], 0.25);
            }
            if scene.last.contains(&sq) {
                base = mix(base, t.hot, 0.5);
            }
            if scene.picked == Some(sq) {
                base = mix(base, t.hot, 0.8);
            }
            if scene.check == Some(sq) {
                base = mix(base, ALARM, 0.7);
            }
            let dot = scene.dots.iter().find(|d| d.0 == sq);
            if n < 8 && dot.is_some_and(|d| d.1) {
                base = mix(base, ALARM, 0.45);
            }
            let (bright, dim) = (mix(base, [255; 3], 0.16), mix(base, [0; 3], 0.08));
            let mark = mix(base, [0; 3], 0.4);
            for j in 0..n {
                for i in 0..n {
                    let (a, z) = (i.min(j), i.max(j));
                    let mut c = match () {
                        _ if n >= 12 && a == 0 => bright,
                        _ if n >= 12 && z == n - 1 => dim,
                        _ => base,
                    };
                    // How far from the middle, and from the nearest corner.
                    let off = |v: usize| (2 * v + 1).abs_diff(n);
                    let edge = |v: usize| v.min(n - 1 - v);
                    let marked = match dot {
                        Some((_, true)) => n >= 8 && edge(i) + edge(j) < n / 4,
                        Some(_) => off(i).max(off(j)) < (n / 4).max(2),
                        None => false,
                    };
                    if marked {
                        c = mark;
                    }
                    self.px[(sq / 8 * n + j) * 8 * n + sq % 8 * n + i] = c;
                }
            }
        }
        if self.drawn() {
            for &(piece, x, y) in &scene.pieces {
                for i in 0..n * n {
                    if let Some(c) = self.color(t, piece, i) {
                        self.dot(x + (i % n) as i32, y + (i / n) as i32, c);
                    }
                }
            }
        }
        for b in bits {
            let u = (now - b.born) as f32;
            let fall = 5.0 * n as f32 * u * u;
            let at = [b.at[0] + b.speed[0] * u, b.at[1] + b.speed[1] * u + fall];
            self.dot(at[0].round() as i32, at[1].round() as i32, b.color);
        }
    }

    fn dot(&mut self, x: i32, y: i32, c: Rgb) {
        let wide = 8 * self.n as i32;
        if (0..wide).contains(&x) && (0..wide).contains(&y) {
            self.px[(y * wide + x) as usize] = c;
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
        for n in [6, 8, 10, 12, 16] {
            let c = Canvas::new(n);
            assert!(c.sprites.len() == 6 && c.sprites.iter().all(|s| s.len() == n * n), "{n}");
        }
        assert!(!Canvas::new(4).drawn());
    }
}
