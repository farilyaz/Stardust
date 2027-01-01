//! Colours.
pub type Rgb = [u8; 3];

pub struct Theme {
    pub name: &'static str,
    /// Board squares.
    pub light: Rgb,
    pub dark: Rgb,
    /// How strongly the wood's grain shows.
    pub grain: f32,
    /// The last move and the selected piece.
    pub hot: Rgb,
    /// Each side's line and body colour.
    pub white: [Rgb; 2],
    pub black: [Rgb; 2],
    /// The screen around the board, and its text from strong to faint.
    pub ground: Rgb,
    pub raised: Rgb,
    pub ink: Rgb,
    pub soft: Rgb,
    pub faint: Rgb,
    pub accent: Rgb,
}

pub const THEMES: [Theme; 5] = [
    Theme {
        name: "sand",
        light: [214, 192, 154],
        dark: [128, 94, 66],
        grain: 1.0,
        hot: [250, 205, 120],
        white: [[70, 48, 32], [250, 239, 216]],
        black: [[40, 32, 30], [196, 178, 150]],
        ground: [20, 16, 14],
        raised: [40, 32, 27],
        ink: [244, 234, 214],
        soft: [168, 150, 124],
        faint: [104, 90, 74],
        accent: [240, 200, 130],
    },
    Theme {
        name: "ink",
        light: [176, 176, 176],
        dark: [98, 98, 98],
        grain: 0.0,
        hot: [255, 255, 255],
        white: [[24, 24, 24], [255, 255, 255]],
        black: [[22, 22, 22], [205, 205, 205]],
        ground: [10, 10, 10],
        raised: [34, 34, 34],
        ink: [245, 245, 245],
        soft: [160, 160, 160],
        faint: [92, 92, 92],
        accent: [255, 255, 255],
    },
    Theme {
        name: "midnight",
        light: [150, 166, 198],
        dark: [66, 82, 122],
        grain: 0.0,
        hot: [150, 222, 255],
        white: [[30, 38, 66], [244, 248, 255]],
        black: [[18, 20, 36], [160, 178, 220]],
        ground: [10, 13, 24],
        raised: [26, 33, 54],
        ink: [232, 240, 255],
        soft: [140, 156, 190],
        faint: [82, 96, 130],
        accent: [140, 212, 255],
    },
    Theme {
        name: "forest",
        light: [222, 218, 190],
        dark: [92, 122, 82],
        grain: 0.3,
        hot: [246, 226, 110],
        white: [[40, 50, 36], [254, 252, 240]],
        black: [[28, 32, 26], [184, 196, 168]],
        ground: [13, 18, 14],
        raised: [30, 40, 31],
        ink: [238, 242, 226],
        soft: [150, 166, 142],
        faint: [88, 104, 84],
        accent: [226, 212, 110],
    },
    Theme {
        name: "rose",
        light: [236, 212, 208],
        dark: [166, 104, 112],
        grain: 0.2,
        hot: [255, 226, 168],
        white: [[84, 40, 48], [255, 248, 244]],
        black: [[44, 24, 32], [222, 176, 180]],
        ground: [24, 14, 18],
        raised: [48, 29, 36],
        ink: [252, 236, 234],
        soft: [188, 152, 156],
        faint: [120, 88, 95],
        accent: [255, 196, 176],
    },
];

pub fn mix(a: Rgb, b: Rgb, t: f32) -> Rgb {
    std::array::from_fn(|i| (a[i] as f32 + (b[i] as f32 - a[i] as f32) * t + 0.5) as u8)
}
