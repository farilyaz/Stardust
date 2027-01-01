//! Board and piece colours. Everything else uses the terminal's own.
use crate::types::Color;

pub type Rgb = [u8; 3];

/// What the squares are made of.
#[derive(Clone, Copy, PartialEq)]
pub enum Ground {
    Flat,
    Wood,
    Dither,
    Waves,
    Grass,
    Petals,
    Marble,
    Cracks,
    Stars,
    Frost,
    Dots,
    Brick,
    Grid,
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

    /// One colour for a side's small pieces: of its line and its light, what stands out more
    /// from both kinds of squares.
    pub fn ink(&self, side: Color) -> Rgb {
        let light = |c: Rgb| c.iter().map(|&v| v as i32).sum::<i32>();
        let squares = [self.squares, self.low].concat();
        let far = |c: Rgb| squares.iter().map(|&s| (light(s) - light(c)).abs()).min();
        let [line, .., bright] = self.sides[side.idx()];
        if side == Color::White || far(bright) > far(line) {
            bright
        } else {
            line
        }
    }
}

const fn rgb(v: u32) -> Rgb {
    [(v >> 16) as u8, (v >> 8) as u8, v as u8]
}

const fn four(v: [u32; 4]) -> [Rgb; 4] {
    [rgb(v[0]), rgb(v[1]), rgb(v[2]), rgb(v[3])]
}

pub const THEMES: [Theme; 17] = [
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
    // Only the light squares are painted. Each side is the other's negative, so that both show
    // on paint and on any terminal's own ground.
    Theme {
        name: "contrast",
        squares: [rgb(0xffffff), CLEAR],
        low: [rgb(0xffffff), CLEAR],
        sides: [
            four([0x000000, 0xffffff, 0xffffff, 0xffffff]),
            four([0xffffff, 0x000000, 0x000000, 0x000000]),
        ],
        hot: rgb(0xffc400),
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
        name: "mono",
        squares: [rgb(0xd0d0d0), rgb(0x808080)],
        low: [rgb(0xd0d0d0), rgb(0x808080)],
        sides: [
            four([0x101010, 0xa8a8a8, 0xe4e4e4, 0xffffff]),
            four([0x000000, 0x202020, 0x3c3c3c, 0x909090]),
        ],
        hot: rgb(0xffffff),
        ground: Ground::Flat,
        fleck: rgb(0xffffff),
        frame: Some(rgb(0x303030)),
    },
    Theme {
        name: "dusk",
        squares: [rgb(0x8c6bb1), rgb(0x4b3b82)],
        low: [rgb(0xffc48a), rgb(0xe06a5e)],
        sides: [
            four([0x3a1a3c, 0xe8a89c, 0xffe3cc, 0xffffff]),
            four([0x140a24, 0x2e1a48, 0x4c2c66, 0xa070b0]),
        ],
        hot: rgb(0xffe066),
        ground: Ground::Dither,
        fleck: rgb(0xffffff),
        frame: Some(rgb(0x2c1c4c)),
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
    Theme {
        name: "meadow",
        squares: [rgb(0xcfe48c), rgb(0x7cb850)],
        low: [rgb(0xb8d878), rgb(0x5c9c44)],
        sides: [
            four([0x4a3420, 0xd0b890, 0xfff4dc, 0xffffff]),
            four([0x1c1420, 0x4a2c3c, 0x74445a, 0xc088a0]),
        ],
        hot: rgb(0xffe45c),
        ground: Ground::Grass,
        fleck: rgb(0x2c6428),
        frame: Some(rgb(0x3c6c30)),
    },
    Theme {
        name: "sakura",
        squares: [rgb(0xfff0f0), rgb(0xf0a8bc)],
        low: [rgb(0xffe4ea), rgb(0xe08cac)],
        sides: [
            four([0x5c2c48, 0xd8b0c4, 0xfff4f8, 0xffffff]),
            four([0x2a1024, 0x5c2448, 0x8c3c68, 0xd888b0]),
        ],
        hot: rgb(0xffd86c),
        ground: Ground::Petals,
        fleck: rgb(0xd84c80),
        frame: Some(rgb(0x8c3c60)),
    },
    Theme {
        name: "marble",
        squares: [rgb(0xf0ede6), rgb(0x4c5c58)],
        low: [rgb(0xf0ede6), rgb(0x3c4c48)],
        sides: [
            four([0x6c4c14, 0xd09c34, 0xf4cc5c, 0xfff4b8]),
            four([0x080a0c, 0x1c2428, 0x38444a, 0x90a0a8]),
        ],
        hot: rgb(0xe8b848),
        ground: Ground::Marble,
        fleck: rgb(0x9ca09c),
        frame: Some(rgb(0x23302d)),
    },
    Theme {
        name: "ember",
        squares: [rgb(0x6c5450), rgb(0x342a30)],
        low: [rgb(0x80504a), rgb(0x3a262a)],
        sides: [
            four([0x4c1c08, 0xe08428, 0xffc04c, 0xfff4c0]),
            four([0x0c0408, 0x581420, 0x982430, 0xf07858]),
        ],
        hot: rgb(0xff8c30),
        ground: Ground::Cracks,
        fleck: rgb(0xff6a1c),
        frame: Some(rgb(0x1c1418)),
    },
    Theme {
        name: "space",
        squares: [rgb(0x4c4880), rgb(0x1c1c44)],
        low: [rgb(0x6c4c90), rgb(0x281c50)],
        sides: [
            four([0x101030, 0x8cb4e8, 0xd4ecff, 0xffffff]),
            four([0x08040c, 0x7c2878, 0xc04ca0, 0xffa4d8]),
        ],
        hot: rgb(0x6cf0d8),
        ground: Ground::Stars,
        fleck: rgb(0xffffff),
        frame: Some(rgb(0x12102c)),
    },
    Theme {
        name: "frost",
        squares: [rgb(0xf4fbff), rgb(0xa4cce4)],
        low: [rgb(0xe0f0fa), rgb(0x84b4d8)],
        sides: [
            four([0x3c5c84, 0xa8c8e0, 0xe8f6ff, 0xffffff]),
            four([0x101c38, 0x243c6c, 0x3c60a0, 0x8cb8e8]),
        ],
        hot: rgb(0x7ce8e0),
        ground: Ground::Frost,
        fleck: rgb(0xffffff),
        frame: Some(rgb(0x4c7ca4)),
    },
    Theme {
        name: "handheld",
        squares: [rgb(0xc4d060), rgb(0x88a038)],
        low: [rgb(0xc4d060), rgb(0x88a038)],
        sides: [
            four([0x1c3418, 0x88a038, 0xdce878, 0xf0f8a8]),
            four([0x0c2010, 0x1c3c1c, 0x305c28, 0x789c38]),
        ],
        hot: rgb(0xf0f8a8),
        ground: Ground::Dots,
        fleck: rgb(0x1c3418),
        frame: Some(rgb(0x1c3418)),
    },
    Theme {
        name: "castle",
        squares: [rgb(0xc8c0b0), rgb(0x8c8478)],
        low: [rgb(0xb8b0a0), rgb(0x787068)],
        sides: [
            four([0x1c2c50, 0x5c80b8, 0xa0c0e8, 0xf0f8ff]),
            four([0x300c10, 0x701c24, 0xb03438, 0xf09080]),
        ],
        hot: rgb(0xf4c84c),
        ground: Ground::Brick,
        fleck: rgb(0x3c3830),
        frame: Some(rgb(0x3c3834)),
    },
    Theme {
        name: "neon",
        squares: [rgb(0x28243c), rgb(0x14121f)],
        low: [rgb(0x28243c), rgb(0x14121f)],
        sides: [
            four([0x00e0e8, 0x0a3c48, 0x105c68, 0xc0ffff]),
            four([0xff3ca0, 0x48103c, 0x6c1854, 0xffc8e8]),
        ],
        hot: rgb(0xf8f050),
        ground: Ground::Grid,
        fleck: rgb(0x6450a0),
        frame: Some(rgb(0x0c0a14)),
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
