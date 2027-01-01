//! Board and piece colours. Everything else uses the terminal's own.
pub type Rgb = [u8; 3];

pub struct Theme {
    pub name: &'static str,
    /// Squares: light, dark.
    pub squares: [Rgb; 2],
    /// Each side's line, shade, body and light.
    pub sides: [[Rgb; 4]; 2],
    /// The last move.
    pub hot: Rgb,
}

const fn rgb(v: u32) -> Rgb {
    [(v >> 16) as u8, (v >> 8) as u8, v as u8]
}

const fn four(v: [u32; 4]) -> [Rgb; 4] {
    [rgb(v[0]), rgb(v[1]), rgb(v[2]), rgb(v[3])]
}

const WHITE: [Rgb; 4] = four([0x1f2433, 0x9aa7ba, 0xd3dbe6, 0xffffff]);
const BLACK: [Rgb; 4] = four([0x0c0f18, 0x2b3242, 0x4a5467, 0x8d9ab0]);

pub const THEMES: [Theme; 5] = [
    Theme {
        name: "slate",
        squares: [rgb(0xe9ecef), rgb(0x8b93a3)],
        sides: [WHITE, BLACK],
        hot: rgb(0xe8c468),
    },
    Theme {
        name: "green",
        squares: [rgb(0xcdd9f5), rgb(0x3f9170)],
        sides: [
            four([0x1c2036, 0x7f95ad, 0xcfd9e2, 0xffffff]),
            four([0x050608, 0x2f3a38, 0x626866, 0xc9d0ce]),
        ],
        hot: rgb(0xf2d45c),
    },
    Theme {
        name: "wood",
        squares: [rgb(0xe6cfa6), rgb(0xa8744a)],
        sides: [
            four([0x3a2418, 0xc2a078, 0xf0e0c0, 0xffffff]),
            four([0x160d0a, 0x3a2620, 0x5e4036, 0xa88470]),
        ],
        hot: rgb(0xf0b840),
    },
    Theme {
        name: "night",
        squares: [rgb(0x7c88b8), rgb(0x3c4470)],
        sides: [
            four([0x181c34, 0x98a4cc, 0xdde4f8, 0xffffff]),
            four([0x06070f, 0x191d33, 0x2c3152, 0x6c78a8]),
        ],
        hot: rgb(0x58b8d8),
    },
    Theme {
        name: "mono",
        squares: [rgb(0xd0d0d0), rgb(0x808080)],
        sides: [
            four([0x101010, 0xa8a8a8, 0xe4e4e4, 0xffffff]),
            four([0x000000, 0x202020, 0x3c3c3c, 0x909090]),
        ],
        hot: rgb(0xffffff),
    },
];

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
