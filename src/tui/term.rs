//! The terminal: raw mode, keys and mouse, a grid of characters, and the board as pictures
//! (iTerm2's or kitty's way) or as block characters.
use super::canvas::Canvas;
use super::png;
use super::theme::Rgb;
use std::fmt::Write as _;
use std::io::{Read, Write};
use std::process::{Command, Stdio};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError};
use std::time::Duration;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Pictures {
    None,
    Iterm,
    Kitty,
}

#[derive(Clone, PartialEq, Debug)]
pub enum Key {
    Char(char),
    Enter,
    Back,
    Esc,
    Tab,
    Up,
    Down,
    Left,
    Right,
    Home,
    End,
    Quit,
    Press(usize, usize),
    Drag(usize, usize),
    Release(usize, usize),
    Wheel(i32),
    /// The terminal's name, and whether it shows kitty's pictures.
    Name(String),
    KittyPictures,
    /// The last of its answers.
    Answered,
}

#[derive(Clone, Copy, PartialEq)]
pub struct Cell {
    pub ch: char,
    pub fg: Rgb,
    pub bg: Rgb,
    pub bold: bool,
    pub italic: bool,
}

/// A cell that a picture covers.
const PICTURE: char = '\0';

pub struct Term {
    saved: String,
    keys: Receiver<Vec<u8>>,
    pending: Vec<u8>,
    pub cols: usize,
    pub rows: usize,
    /// One character's width and height, when the terminal says.
    pub cell: Option<(f32, f32)>,
    pub pictures: Pictures,
    pub grid: Vec<Cell>,
    shown: Vec<Cell>,
    tiles: Vec<Vec<Rgb>>,
    /// Squares shown with less detail while much was moving.
    rough: [bool; 64],
    out: String,
}

const ENTER: &str = "\x1b[?1049h\x1b[?25l\x1b[?1002h\x1b[?1006h";
const LEAVE: &str = "\x1b[?1006l\x1b[?1002l\x1b[?25h\x1b[0m\x1b[?1049l";

fn stty(args: &[&str]) -> Option<String> {
    let out = Command::new("stty").args(args).stdin(Stdio::inherit()).output().ok()?;
    out.status.success().then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

#[repr(C)]
#[derive(Default)]
struct WinSize {
    rows: u16,
    cols: u16,
    x: u16,
    y: u16,
}

extern "C" {
    fn ioctl(fd: i32, request: std::ffi::c_ulong, ...) -> i32;
}

fn window() -> Option<WinSize> {
    const ASK: std::ffi::c_ulong = if cfg!(target_os = "linux") { 0x5413 } else { 0x4008_7468 };
    let mut w = WinSize::default();
    // SAFETY: TIOCGWINSZ fills one `winsize`, which WinSize matches field by field.
    let ok = unsafe { ioctl(1, ASK, &mut w as *mut WinSize) } == 0;
    (ok && w.rows > 0 && w.cols > 0).then_some(w)
}

fn restore(saved: &str) {
    let mut out = std::io::stdout();
    let _ = out.write_all(LEAVE.as_bytes());
    let _ = out.flush();
    stty(&[saved]);
}

impl Drop for Term {
    fn drop(&mut self) {
        if self.pictures == Pictures::Kitty {
            self.out += "\x1b_Ga=d,d=A,q=2\x1b\\";
            self.send();
        }
        restore(&self.saved);
    }
}

impl Term {
    pub fn open(pictures: Option<Pictures>) -> Result<Self, String> {
        let saved = stty(&["-g"]).filter(|s| !s.is_empty());
        let (Some(saved), Some(_)) = (saved, window()) else {
            return Err("this needs a terminal window".into());
        };
        stty(&["raw", "-echo"]);
        let (tell, keys) = channel();
        std::thread::spawn(move || {
            let mut buf = [0; 4096];
            while let Ok(n @ 1..) = std::io::stdin().read(&mut buf) {
                if tell.send(buf[..n].to_vec()).is_err() {
                    break;
                }
            }
        });
        // A crash must not leave the shell unusable.
        let (usual, settings) = (std::panic::take_hook(), saved.clone());
        std::panic::set_hook(Box::new(move |info| {
            restore(&settings);
            usual(info);
        }));
        let mut t = Term {
            saved,
            keys,
            pending: Vec::new(),
            cols: 0,
            rows: 0,
            cell: None,
            pictures: Pictures::None,
            grid: Vec::new(),
            shown: Vec::new(),
            tiles: Vec::new(),
            rough: [false; 64],
            out: ENTER.into(),
        };
        // Its name; whether it shows kitty's pictures; and a question every terminal answers.
        t.out += "\x1b[>q\x1b_Gi=31,s=1,v=1,a=q,t=d,f=24;AAAA\x1b\\\x1b[c";
        t.send();
        t.pictures = pictures.unwrap_or_else(|| t.ask());
        t.measure();
        Ok(t)
    }

    fn ask(&mut self) -> Pictures {
        let mut found = Pictures::None;
        for _ in 0..40 {
            for key in self.read(Duration::from_millis(20)) {
                match key {
                    Key::Name(n) if n.starts_with("iTerm2") || n.starts_with("WezTerm") => {
                        found = Pictures::Iterm;
                    }
                    Key::KittyPictures if found == Pictures::None => found = Pictures::Kitty,
                    Key::Answered => return found,
                    _ => {}
                }
            }
        }
        found
    }

    /// Notices a resized window. True if everything must be laid out again.
    pub fn measure(&mut self) -> bool {
        let Some(w) = window() else { return false };
        let size = (w.cols as usize, w.rows as usize);
        if size == (self.cols, self.rows) {
            return false;
        }
        (self.cols, self.rows) = size;
        self.cell = (w.x > 0 && w.y > 0)
            .then(|| (w.x as f32 / w.cols as f32, w.y as f32 / w.rows as f32))
            .filter(|(x, y)| (1.5..3.0).contains(&(y / x)));
        true
    }

    /// Forgets what is on the screen, so that all of it is drawn again.
    pub fn clear(&mut self, bg: Rgb) {
        let cell = Cell { ch: ' ', fg: bg, bg, bold: false, italic: false };
        self.grid = vec![cell; self.cols * self.rows];
        self.shown.clear();
        self.tiles.clear();
        self.rough = [false; 64];
        if self.pictures == Pictures::Kitty {
            self.out += "\x1b_Ga=d,d=A,q=2\x1b\\";
        }
    }

    /// Keys pressed within `wait`.
    pub fn read(&mut self, wait: Duration) -> Vec<Key> {
        // The rest of an escape sequence follows at once, or it was the Esc key.
        let rest = Duration::from_millis(25);
        match self.keys.recv_timeout(if self.pending.is_empty() { wait } else { rest }) {
            Ok(bytes) => self.pending.extend(bytes),
            Err(RecvTimeoutError::Disconnected) => return vec![Key::Quit],
            Err(RecvTimeoutError::Timeout) => {
                // Half an escape sequence that never went on was the Esc key.
                let lone = self.pending == [27];
                self.pending.clear();
                return if lone { vec![Key::Esc] } else { Vec::new() };
            }
        }
        while let Ok(bytes) = self.keys.try_recv() {
            self.pending.extend(bytes);
        }
        let mut keys = Vec::new();
        let mut at = 0;
        while let Some((used, key)) = parse(&self.pending[at..]) {
            at += used;
            keys.extend(key);
        }
        self.pending.drain(..at);
        keys
    }

    pub fn put(&mut self, x: usize, y: usize, text: &str, fg: Rgb, bold: bool, italic: bool) {
        for (x, ch) in (x..self.cols).zip(text.chars()) {
            if let Some(c) = self.grid.get_mut(y * self.cols + x) {
                *c = Cell { ch, fg, bg: c.bg, bold, italic };
            }
        }
    }

    pub fn fill(&mut self, x: usize, y: usize, w: usize, h: usize, bg: Rgb) {
        for y in y..(y + h).min(self.rows) {
            for x in x..(x + w).min(self.cols) {
                self.grid[y * self.cols + x] =
                    Cell { ch: ' ', fg: bg, bg, bold: false, italic: false };
            }
        }
    }

    /// Shows the board with its top left corner at (x, y), each square `w` by `h` characters.
    pub fn board(&mut self, c: &Canvas, x: usize, y: usize, w: usize, h: usize, busy: bool) {
        if self.pictures == Pictures::None {
            return self.blocks(c, x, y, w, h);
        }
        for y in y..y + 8 * h {
            self.grid[y * self.cols + x..][..8 * w].iter_mut().for_each(|c| c.ch = PICTURE);
        }
        let (s, n) = (c.s, 8 * c.s);
        let fresh = self.tiles.len() != 64;
        if fresh {
            self.tiles = vec![Vec::new(); 64];
        }
        let mut changed = Vec::new();
        for t in 0..64 {
            let row = |j: usize| &c.px[(t / 8 * s + j) * n + t % 8 * s..][..s];
            let old = &self.tiles[t];
            if old.len() != s * s || (0..s).any(|j| row(j) != &old[j * s..(j + 1) * s]) {
                self.tiles[t] = (0..s).flat_map(row).copied().collect();
                changed.push(t);
            }
        }
        // While most of the board changes, half the detail keeps it smooth; once it rests, the
        // whole detail follows.
        let rough = busy && changed.len() > 20;
        if !busy {
            changed.extend((0..64).filter(|&t| self.rough[t]));
            changed.sort();
            changed.dedup();
        }
        for t in changed {
            let tile = &self.tiles[t];
            self.rough[t] = rough;
            let png = if rough {
                let half: Vec<Rgb> = (0..s * s / 4)
                    .map(|i| {
                        let at = i / (s / 2) * 2 * s + i % (s / 2) * 2;
                        let four = [tile[at], tile[at + 1], tile[at + s], tile[at + s + 1]];
                        std::array::from_fn(|c| {
                            (four.iter().map(|p| p[c] as u32).sum::<u32>() / 4) as u8
                        })
                    })
                    .collect();
                png::encode(s / 2, s / 2, half.chunks(s / 2))
            } else {
                png::encode(s, s, tile.chunks(s))
            };
            let (cx, cy) = (x + t % 8 * w + 1, y + t / 8 * h + 1);
            let _ = write!(self.out, "\x1b[{cy};{cx}H");
            let data = png::base64(&png);
            if self.pictures == Pictures::Iterm {
                let _ = write!(
                    self.out,
                    "\x1b]1337;File=inline=1;size={};width={w};height={h};\
                     preserveAspectRatio=0;doNotMoveCursor=1:{data}\x07",
                    png.len()
                );
                continue;
            }
            let parts = data.len().div_ceil(4096);
            for i in 0..parts {
                let more = (i + 1 < parts) as u8;
                if i == 0 {
                    let id = t + 1;
                    let _ = write!(
                        self.out,
                        "\x1b_Ga=T,f=100,i={id},p=1,c={w},r={h},C=1,q=2,m={more};"
                    );
                } else {
                    let _ = write!(self.out, "\x1b_Gm={more};");
                }
                self.out += &data[i * 4096..((i + 1) * 4096).min(data.len())];
                self.out += "\x1b\\";
            }
        }
    }

    /// Whether some squares still wait for their full detail.
    pub fn rough(&self) -> bool {
        self.rough.contains(&true)
    }

    /// Each character shows four dots in two colours: the split that loses least.
    fn blocks(&mut self, c: &Canvas, x: usize, y: usize, w: usize, h: usize) {
        const SHAPES: [char; 8] = [' ', '▘', '▝', '▀', '▖', '▌', '▞', '▛'];
        let n = 8 * c.s;
        let (dw, dh) = (c.s / (2 * w), c.s / (2 * h));
        for cy in 0..8 * h {
            for cx in 0..8 * w {
                let dots: [[f32; 3]; 4] = std::array::from_fn(|k| {
                    let (px, py) = ((cx * 2 + k % 2) * dw, (cy * 2 + k / 2) * dh);
                    let mut sum = [0u32; 3];
                    for row in c.px[py * n..].chunks(n).take(dh) {
                        for p in &row[px..px + dw] {
                            (0..3).for_each(|i| sum[i] += p[i] as u32);
                        }
                    }
                    sum.map(|v| v as f32 / (dw * dh) as f32)
                });
                let mut best = (f32::MAX, 0, [[0.0; 3]; 2]);
                for shape in 0..8usize {
                    let (mut mean, mut count) = ([[0.0f32; 3]; 2], [0.0f32; 2]);
                    for (k, d) in dots.iter().enumerate() {
                        let side = shape >> k & 1;
                        count[side] += 1.0;
                        (0..3).for_each(|i| mean[side][i] += d[i]);
                    }
                    for (m, c) in mean.iter_mut().zip(count) {
                        m.iter_mut().for_each(|v| *v /= c.max(1.0));
                    }
                    let loss: f32 = dots
                        .iter()
                        .enumerate()
                        .map(|(k, d)| {
                            let m = mean[shape >> k & 1];
                            (0..3).map(|i| (d[i] - m[i]).powi(2)).sum::<f32>()
                        })
                        .sum();
                    if loss + 0.5 < best.0 {
                        best = (loss, shape, mean);
                    }
                }
                let [bg, fg] = best.2.map(|m| m.map(|v| (v + 0.5) as u8));
                let fg = if best.1 == 0 { bg } else { fg };
                self.grid[(y + cy) * self.cols + x + cx] =
                    Cell { ch: SHAPES[best.1], fg, bg, bold: false, italic: false };
            }
        }
    }

    /// Sends what changed since the last time.
    pub fn flush(&mut self) {
        let pictures = std::mem::take(&mut self.out);
        // Everything between these two marks appears at once.
        self.out += "\x1b[?2026h";
        let mut pen: Option<Cell> = None;
        let fresh = self.shown.len() != self.grid.len();
        for y in 0..self.rows {
            let mut at = usize::MAX;
            for x in 0..self.cols {
                let i = y * self.cols + x;
                let c = self.grid[i];
                if c.ch == PICTURE || (!fresh && self.shown[i] == c) {
                    continue;
                }
                if at != x {
                    let _ = write!(self.out, "\x1b[{};{}H", y + 1, x + 1);
                }
                let style = |c: &Cell| (c.bold, c.italic);
                if pen.as_ref().map(style) != Some(style(&c)) {
                    self.out += "\x1b[0";
                    self.out += if c.bold { ";1" } else { "" };
                    self.out += if c.italic { ";3m" } else { "m" };
                    pen = None;
                }
                if pen.map(|p| p.fg) != Some(c.fg) {
                    let _ = write!(self.out, "\x1b[38;2;{};{};{}m", c.fg[0], c.fg[1], c.fg[2]);
                }
                if pen.map(|p| p.bg) != Some(c.bg) {
                    let _ = write!(self.out, "\x1b[48;2;{};{};{}m", c.bg[0], c.bg[1], c.bg[2]);
                }
                self.out.push(c.ch);
                pen = Some(c);
                at = x + 1;
            }
        }
        self.shown.clone_from(&self.grid);
        self.out += &pictures;
        self.out += "\x1b[?2026l";
        self.send();
    }

    /// Puts text on the clipboard.
    pub fn copy(&mut self, text: &str) {
        let _ = write!(self.out, "\x1b]52;c;{}\x07", png::base64(text.as_bytes()));
    }

    fn send(&mut self) {
        let mut out = std::io::stdout().lock();
        let _ = out.write_all(self.out.as_bytes());
        let _ = out.flush();
        self.out.clear();
    }
}

/// The first key in `b` and its length; None if it is not complete.
fn parse(b: &[u8]) -> Option<(usize, Option<Key>)> {
    let until =
        |end: &[u8]| b.windows(end.len()).skip(2).position(|w| w == end).map(|i| i + 2 + end.len());
    Some(match *b.first()? {
        3 => (1, Some(Key::Quit)),
        13 | 10 => (1, Some(Key::Enter)),
        9 => (1, Some(Key::Tab)),
        127 | 8 => (1, Some(Key::Back)),
        27 => match *b.get(1)? {
            b'[' | b'O' => {
                let end = b.iter().skip(2).position(|c| (0x40..0x7f).contains(c))? + 2;
                let body = std::str::from_utf8(&b[2..end]).unwrap_or("");
                (end + 1, sequence(body, b[end]))
            }
            b'P' => {
                let end = until(b"\x1b\\")?;
                let name = String::from_utf8_lossy(&b[2..end - 2]).replace(">|", "");
                (end, Some(Key::Name(name)))
            }
            b'_' => {
                let end = until(b"\x1b\\")?;
                let ok = b[..end].windows(3).any(|w| w == b";OK");
                (end, ok.then_some(Key::KittyPictures))
            }
            b']' => (until(b"\x07").or_else(|| until(b"\x1b\\"))?, None),
            27 => (1, Some(Key::Esc)),
            _ => (2, None),
        },
        0..32 => (1, None),
        first => {
            let len = match first {
                0..0xC0 => 1,
                0xC0..0xE0 => 2,
                0xE0..0xF0 => 3,
                _ => 4,
            };
            let text = std::str::from_utf8(b.get(..len)?).unwrap_or("");
            (len, text.chars().next().map(Key::Char))
        }
    })
}

fn sequence(body: &str, end: u8) -> Option<Key> {
    Some(match end {
        b'A' => Key::Up,
        b'B' => Key::Down,
        b'C' => Key::Right,
        b'D' => Key::Left,
        b'H' => Key::Home,
        b'F' => Key::End,
        b'~' => match body {
            "1" | "7" => Key::Home,
            "4" | "8" => Key::End,
            _ => return None,
        },
        b'c' => Key::Answered,
        b'M' | b'm' => {
            let mut v = body.strip_prefix('<')?.split(';').map(|v| v.parse::<usize>());
            let (button, x, y) = (v.next()?.ok()?, v.next()?.ok()?, v.next()?.ok()?);
            let (x, y) = (x.max(1) - 1, y.max(1) - 1);
            match button & !28 {
                64 => Key::Wheel(-1),
                65 => Key::Wheel(1),
                0 if end == b'm' => Key::Release(x, y),
                0 => Key::Press(x, y),
                32 => Key::Drag(x, y),
                _ => return None,
            }
        }
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys() {
        let all = |mut b: &[u8]| {
            let mut v = Vec::new();
            while let Some((n, k)) = parse(b) {
                b = &b[n..];
                v.extend(k);
            }
            (v, b.len())
        };
        assert_eq!(all(b"e4\r"), (vec![Key::Char('e'), Key::Char('4'), Key::Enter], 0));
        assert_eq!(all(b"\x1b[A\x1bOD\x1b["), (vec![Key::Up, Key::Left], 2));
        assert_eq!(all(b"\x1b[<0;5;7M\x1b[<65;1;1M"), (vec![Key::Press(4, 6), Key::Wheel(1)], 0));
        let answers = b"\x1bP>|iTerm2 3.5.5\x1b\\\x1b_Gi=31;OK\x1b\\\x1b[?64;1c";
        let name = Key::Name("iTerm2 3.5.5".into());
        assert_eq!(all(answers), (vec![name, Key::KittyPictures, Key::Answered], 0));
        assert_eq!(all("é".as_bytes()), (vec![Key::Char('é')], 0));
    }
}
