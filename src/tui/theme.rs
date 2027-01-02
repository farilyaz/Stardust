//! Board and piece colours. Everything else uses the terminal's own.
use crate::types::Color;

pub type Rgb = [u8; 3];

/// What the squares are made of.
#[derive(Clone, Copy, PartialEq)]
pub enum Ground {
    Flat,
    Wood,
    Waves,
}

pub struct Theme {
    pub name: &'static str,
    /// Squares at the top of the board: light, dark.
    pub squares: [Rgb; 2],
    /// Squares at the bottom; those between fade from one to the other.
    pub low: [Rgb; 2],
    /// Each side's line, shade, body and light.
    pub sides: [[Rgb; 4]; 2],
    /// The last move.
    pub hot: Rgb,
    pub ground: Ground,
    /// The marks on the ground.
    pub fleck: Rgb,
    /// The edge around the board. Boards without one are plain: no relief and no shadows.
    pub frame: Option<Rgb>,
}

impl Theme {
    /// Whether some squares are left to the terminal.
    pub fn open(&self) -> bool {
        self.squares[1] == CLEAR
    }

    /// A side's colours where its pieces have no border: body, shade, and the line it stands on.
    pub fn soft(&self, side: Color) -> [Rgb; 3] {
        let [line, shade, body, bright] = self.sides[side.idx()];
        if side == Color::White {
            return [bright, mix(bright, shade, 0.4), mix(bright, shade, 0.8)];
        }
        // Dark, but not as dark as a terminal.
        let body = if self.open() { body } else { mix(shade, body, 0.25) };
        [body, mix(body, line, 0.25), mix(body, line, 0.5)]
    }

    /// A square that pieces without a border stand out from.
    pub fn softer(&self, c: Rgb, dark: bool) -> Rgb {
        const MOST: f32 = 190.0;
        let light = c.iter().map(|&v| v as f32).sum::<f32>() / 3.0;
        match c {
            CLEAR => c,
            _ if dark => mix(c, [0; 3], 0.14),
            _ if light > MOST => c.map(|v| (v as f32 * MOST / light) as u8),
            _ => c,
        }
    }
}

const fn rgb(v: u32) -> Rgb {
    [(v >> 16) as u8, (v >> 8) as u8, v as u8]
}

const fn four(v: [u32; 4]) -> [Rgb; 4] {
    [rgb(v[0]), rgb(v[1]), rgb(v[2]), rgb(v[3])]
}

pub const THEMES: [Theme; 6] = [
    // Only the light squares are painted. Black's pieces are grey, so that they and the border
    // show on paint and on a dark terminal.
    Theme {
        name: "contrast",
        squares: [rgb(0xffffff), CLEAR],
        low: [rgb(0xffffff), CLEAR],
        sides: [
            four([0x000000, 0xc4c4c4, 0xf0f0f0, 0xffffff]),
            four([0x000000, 0x484848, 0x747474, 0xaaaaaa]),
        ],
        hot: rgb(0xffc400),
        ground: Ground::Flat,
        fleck: rgb(0xffffff),
        frame: None,
    },
    Theme {
        name: "slate",
        squares: [rgb(0xe9ecef), rgb(0x8b93a3)],
        low: [rgb(0xe9ecef), rgb(0x8b93a3)],
        sides: [
            four([0x1f2433, 0x9aa7ba, 0xd3dbe6, 0xffffff]),
            four([0x0c0f18, 0x2b3242, 0x4a5467, 0x8d9ab0]),
        ],
        hot: rgb(0xe8c468),
        ground: Ground::Flat,
        fleck: rgb(0xffffff),
        frame: None,
    },
    Theme {
        name: "green",
        squares: [rgb(0xcdd9f5), rgb(0x3f9170)],
        low: [rgb(0xcdd9f5), rgb(0x3f9170)],
        sides: [
            four([0x1c2036, 0x7f95ad, 0xcfd9e2, 0xffffff]),
            four([0x050608, 0x2f3a38, 0x626866, 0xc9d0ce]),
        ],
        hot: rgb(0xf2d45c),
        ground: Ground::Flat,
        fleck: rgb(0xffffff),
        frame: Some(rgb(0x1f4a3a)),
    },
    Theme {
        name: "wood",
        squares: [rgb(0xe6cfa6), rgb(0xa8744a)],
        low: [rgb(0xe0c496), rgb(0x9c683e)],
        sides: [
            four([0x3a2418, 0xc2a078, 0xf0e0c0, 0xffffff]),
            four([0x160d0a, 0x3a2620, 0x5e4036, 0xa88470]),
        ],
        hot: rgb(0xf0b840),
        ground: Ground::Wood,
        fleck: rgb(0x5a3418),
        frame: Some(rgb(0x5a3520)),
    },
    Theme {
        name: "night",
        squares: [rgb(0x7c88b8), rgb(0x3c4470)],
        low: [rgb(0x7c88b8), rgb(0x3c4470)],
        sides: [
            four([0x181c34, 0x98a4cc, 0xdde4f8, 0xffffff]),
            four([0x06070f, 0x191d33, 0x2c3152, 0x6c78a8]),
        ],
        hot: rgb(0x58b8d8),
        ground: Ground::Flat,
        fleck: rgb(0xffffff),
        frame: Some(rgb(0x1c2142)),
    },
    Theme {
        name: "ocean",
        squares: [rgb(0xa8e0e4), rgb(0x3a9cc0)],
        low: [rgb(0x5cb4d0), rgb(0x1c5c94)],
        sides: [
            four([0x143a58, 0x9cc8d8, 0xe4f6f8, 0xffffff]),
            four([0x081428, 0x142c50, 0x244c78, 0x6ca4cc]),
        ],
        hot: rgb(0xffd27a),
        ground: Ground::Waves,
        fleck: rgb(0xffffff),
        frame: Some(rgb(0x12406c)),
    },
];

/// Stands for no colour at all: the terminal's own ground shows. No theme uses it otherwise.
pub const CLEAR: Rgb = [254, 0, 253];

pub const ALARM: Rgb = rgb(0xe0483c);

pub fn mix(a: Rgb, b: Rgb, t: f32) -> Rgb {
    std::array::from_fn(|i| (a[i] as f32 + (b[i] as f32 - a[i] as f32) * t + 0.5) as u8)
}

/// The nearest of the 256 colours that older terminals have.
pub fn nearest(c: Rgb) -> u8 {
    const STEPS: [i32; 6] = [0, 95, 135, 175, 215, 255];
    let c = c.map(i32::from);
    let far = |p: [i32; 3]| (0..3).map(|i| (p[i] - c[i]).pow(2)).sum::<i32>();
    let cube = c.map(|v| (0..6).min_by_key(|&i| (STEPS[i] - v).abs()).unwrap());
    let grey = ((c.iter().sum::<i32>() / 3 - 3) / 10).clamp(0, 23);
    if far([8 + 10 * grey; 3]) < far(cube.map(|i| STEPS[i])) {
        (232 + grey) as u8
    } else {
        (16 + 36 * cube[0] + 6 * cube[1] + cube[2]) as u8
    }
}
