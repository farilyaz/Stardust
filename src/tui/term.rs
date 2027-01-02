//! The terminal: raw mode, keys and mouse, a grid of characters, and the board as pictures
//! (iTerm2's or kitty's way) or as block characters.
use super::canvas::Canvas;
use super::png;
use super::theme::{nearest, Rgb, CLEAR};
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
    /// Ctrl-U or Ctrl-W.
    Wipe,
    /// Ctrl-T.
    Theme,
    Press(usize, usize),
    Drag(usize, usize),
    Release(usize, usize),
    Wheel(i32),
    /// The right button goes down and up.
    MarkFrom(usize, usize),
    MarkTo(usize, usize),
    /// The terminal's name, and whether it shows kitty's pictures.
    Name(String),
    KittyPictures,
    /// The last of its answers.
    Answered,
}

#[derive(Clone, Copy, PartialEq, Default)]
pub enum Style {
    #[default]
    Plain,
    Bold,
    Dim,
    /// The two colours change places; this way the terminal's own can be the character.
    Swap,
}

/// Without a colour, the terminal's own shows.
#[derive(Clone, Copy, PartialEq)]
pub struct Cell {
    pub ch: char,
    pub fg: Option<Rgb>,
    pub bg: Option<Rgb>,
    pub style: Style,
}

const EMPTY: Cell = Cell { ch: ' ', fg: None, bg: None, style: Style::Plain };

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
    /// Whether it knows all colours, or only 256.
    deep: bool,
    /// Where the text cursor stands.
    pub cursor: (usize, usize),
    stood: (usize, usize),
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
            deep: true,
            cursor: (0, 0),
            stood: (0, 0),
            out: ENTER.into(),
        };
        // Its name; whether it shows kitty's pictures; and a question every terminal answers.
        t.out += "\x1b[>q\x1b_Gi=31,s=1,v=1,a=q,t=d,f=24;AAAA\x1b\\\x1b[c";
        t.send();
        t.pictures = pictures.unwrap_or_else(|| t.ask());
        t.deep = t.pictures != Pictures::None
            || std::env::var("COLORTERM").is_ok_and(|v| v == "truecolor" || v == "24bit");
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
    pub fn clear(&mut self) {
        self.grid = vec![EMPTY; self.cols * self.rows];
        self.shown.clear();
        self.hide();
    }

    /// Takes the pictures away.
    pub fn hide(&mut self) {
        if self.pictures == Pictures::Kitty && !self.tiles.is_empty() {
            self.out += "\x1b_Ga=d,d=A,q=2\x1b\\";
        }
        self.tiles.clear();
    }

    /// Empties the grid for the next frame.
    pub fn wipe(&mut self) {
        self.grid.fill(EMPTY);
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

    /// Writes over what is there, on the same ground. Gives the column after it.
    pub fn put(&mut self, x: usize, y: usize, text: &str, fg: Option<Rgb>, style: Style) -> usize {
        let mut at = x;
        for ch in text.chars().filter(|c| !c.is_control()) {
            if at < self.cols && y < self.rows {
                let c = &mut self.grid[y * self.cols + at];
                *c = Cell { ch, fg, bg: c.bg, style };
            }
            at += 1;
        }
        at
    }

    /// Shows the board with its top left corner at (x, y), each square `w` by `h` characters.
    pub fn board(&mut self, c: &Canvas, x: usize, y: usize, w: usize, h: usize) {
        let (n, wide) = (c.n, 8 * c.n);
        if self.pictures == Pictures::None {
            // Each character covers four dots by eight.
            for cy in 0..8 * h {
                for cx in 0..8 * w {
                    let at = |i: usize| c.px[(8 * cy + i / 4) * wide + 4 * cx + i % 4];
                    self.grid[(y + cy) * self.cols + x + cx] = block(std::array::from_fn(at));
                }
            }
            return;
        }
        for y in y..y + 8 * h {
            self.grid[y * self.cols + x..][..8 * w].iter_mut().for_each(|c| c.ch = PICTURE);
        }
        self.tiles.resize(64, Vec::new());
        for t in 0..64 {
            let row = |j: usize| &c.px[(t / 8 * n + j) * wide + t % 8 * n..][..n];
            let tile: Vec<Rgb> = (0..n).flat_map(row).copied().collect();
            if self.tiles[t] == tile {
                continue;
            }
            // Large dots stay sharp however the terminal scales the picture.
            const K: usize = 6;
            let big: Vec<Rgb> =
                (0..n * n * K * K).map(|i| tile[i / (n * K) / K * n + i % (n * K) / K]).collect();
            self.tiles[t] = tile;
            let png = png::encode(n * K, n * K, big.chunks(n * K));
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

    fn paint(&mut self, layer: u8, c: Option<Rgb>) {
        let _ = match c {
            None => write!(self.out, "\x1b[{layer}9m"),
            Some(c) if !self.deep => write!(self.out, "\x1b[{layer}8;5;{}m", nearest(c)),
            Some([r, g, b]) => write!(self.out, "\x1b[{layer}8;2;{r};{g};{b}m"),
        };
    }

    /// Sends what changed since the last time.
    pub fn flush(&mut self) {
        let fresh = self.shown.len() != self.grid.len();
        if self.out.is_empty() && !fresh && self.shown == self.grid && self.stood == self.cursor {
            return;
        }
        let pictures = std::mem::take(&mut self.out);
        // Everything between these two marks appears at once.
        self.out += "\x1b[?2026h\x1b[?25l";
        if fresh {
            // What clears the screen comes before the text.
            self.out += "\x1b[0m\x1b[2J";
        }
        let mut pen: Option<Cell> = None;
        for y in 0..self.rows {
            let mut at = usize::MAX;
            for x in 0..self.cols {
                let i = y * self.cols + x;
                let mut c = self.grid[i];
                if c.ch == PICTURE && !fresh && self.shown[i].ch != PICTURE {
                    // Old text would show through a picture with holes.
                    c = EMPTY;
                }
                if c.ch == PICTURE || (!fresh && self.shown[i] == c) {
                    continue;
                }
                if at != x {
                    let _ = write!(self.out, "\x1b[{};{}H", y + 1, x + 1);
                }
                if pen.map(|p| p.style) != Some(c.style) {
                    self.out += match c.style {
                        Style::Plain => "\x1b[0m",
                        Style::Bold => "\x1b[0;1m",
                        Style::Dim => "\x1b[0;2m",
                        Style::Swap => "\x1b[0;7m",
                    };
                    pen = Some(Cell { style: c.style, ..EMPTY });
                }
                if pen.map(|p| p.fg) != Some(c.fg) {
                    self.paint(3, c.fg);
                }
                if pen.map(|p| p.bg) != Some(c.bg) {
                    self.paint(4, c.bg);
                }
                self.out.push(c.ch);
                pen = Some(c);
                at = x + 1;
            }
        }
        self.shown.clone_from(&self.grid);
        self.out += &pictures;
        self.stood = self.cursor;
        let _ = write!(self.out, "\x1b[0m\x1b[{};{}H", self.cursor.1 + 1, self.cursor.0 + 1);
        self.out += "\x1b[?25h\x1b[?2026l";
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

/// Characters that split their place in two, the one that is its opposite if there is one, and
/// which of four by eight dots they fill: the top left dot is the lowest bit.
pub const SPLITS: [(char, u32, Option<char>); 15] = [
    ('▀', 0x0000_ffff, Some('▄')),
    ('▌', 0x3333_3333, Some('▐')),
    ('▘', 0x0000_3333, Some('▟')),
    ('▝', 0x0000_cccc, Some('▙')),
    ('▖', 0x3333_0000, Some('▜')),
    ('▗', 0xcccc_0000, Some('▛')),
    ('▚', 0xcccc_3333, Some('▞')),
    ('▎', 0x1111_1111, None),
    ('▊', 0x7777_7777, None),
    ('▁', 0xf000_0000, None),
    ('▂', 0xff00_0000, None),
    ('▃', 0xfff0_0000, None),
    ('▅', 0xffff_f000, None),
    ('▆', 0xffff_ff00, None),
    ('▇', 0xffff_fff0, None),
];

/// The character and its two colours that come nearest to these dots.
fn block(dots: [Rgb; 32]) -> Cell {
    let apart = |a: Rgb, b: Rgb| match (a, b) {
        _ if a == b => 0,
        (CLEAR, _) | (_, CLEAR) => 600,
        _ => (0..3).map(|i| a[i].abs_diff(b[i]) as u32).sum(),
    };
    let some = |c: Rgb| Some(c).filter(|&c| c != CLEAR);
    // The colours here, and which dots have them.
    let mut colors: Vec<(Rgb, u32)> = Vec::new();
    for (i, &d) in dots.iter().enumerate() {
        match colors.iter_mut().find(|c| c.0 == d) {
            Some(c) => c.1 |= 1 << i,
            None => colors.push((d, 1 << i)),
        }
    }
    // Of the dots in `mask`, the colour that is nearest to all of them, and how far off it is.
    let pick = |mask: u32| {
        let here = || colors.iter().filter(move |c| c.1 & mask != 0);
        let off =
            |c: Rgb| -> u32 { here().map(|d| apart(c, d.0) * (d.1 & mask).count_ones()).sum() };
        here().map(|c| (off(c.0), c.0)).min_by_key(|p| p.0).unwrap()
    };
    let (mut best, plain) = pick(!0);
    let mut cell = Cell { bg: some(plain), ..EMPTY };
    for (ch, mask, opposite) in SPLITS {
        if best == 0 {
            break;
        }
        let ((a, fg), (b, bg)) = (pick(mask), pick(!mask));
        if a + b >= best || fg == bg {
            continue;
        }
        best = a + b;
        cell = match opposite {
            _ if fg != CLEAR => Cell { ch, fg: Some(fg), bg: some(bg), style: Style::Plain },
            Some(ch) => Cell { ch, fg: Some(bg), bg: None, style: Style::Plain },
            None => Cell { ch, fg: Some(bg), bg: None, style: Style::Swap },
        };
    }
    cell
}

/// The first key in `b` and its length; None if it is not complete.
fn parse(b: &[u8]) -> Option<(usize, Option<Key>)> {
    let until =
        |end: &[u8]| b.windows(end.len()).skip(2).position(|w| w == end).map(|i| i + 2 + end.len());
    Some(match *b.first()? {
        3 | 4 => (1, Some(Key::Quit)),
        21 | 23 => (1, Some(Key::Wipe)),
        20 => (1, Some(Key::Theme)),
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
                2 if end == b'm' => Key::MarkTo(x, y),
                2 => Key::MarkFrom(x, y),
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
    fn blocks() {
        const RED: Rgb = [200, 0, 0];
        let rows =
            |n: usize, a: Rgb, b: Rgb| block(std::array::from_fn(|i| [b, a][(i / 4 < n) as usize]));
        assert!(rows(8, CLEAR, RED) == EMPTY);
        let half = rows(4, CLEAR, RED);
        assert!((half.ch, half.fg, half.bg) == ('▄', Some(RED), None));
        // A piece over the terminal's own ground, which only the background can be.
        let most = rows(6, RED, CLEAR);
        assert!((most.ch, most.fg, most.bg) == ('▂', Some(RED), None) && most.style == Style::Swap);
        let split = rows(5, [0; 3], RED);
        assert!((split.ch, split.fg, split.bg) == ('▃', Some(RED), Some([0; 3])));
    }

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
