//! The outlines of the pieces, on a square of 32 by 32, so that they can be drawn in any size.

/// Rows from `.0` to `.2` down, and half as wide as `.1` at the top and `.3` at the bottom.
type Turned = (f32, f32, f32, f32);

struct Shape {
    /// Middle, half width and half height.
    rounds: &'static [[f32; 4]],
    turned: &'static [Turned],
    corners: &'static [(f32, f32)],
    /// Where a dark line crosses the piece.
    seams: &'static [f32],
}

const SHAPES: [Shape; 6] = [
    Shape {
        rounds: &[[16.0, 11.3, 5.0, 4.6]],
        turned: &[
            (15.2, 5.6, 16.8, 5.6),
            (16.8, 2.6, 24.5, 5.4),
            (24.5, 5.2, 26.0, 6.2),
            (26.0, 7.4, 28.0, 7.4),
            (28.0, 8.2, 30.0, 8.2),
        ],
        corners: &[],
        seams: &[16.8, 26.0],
    },
    Shape {
        rounds: &[],
        turned: &[],
        corners: &[
            (9.5, 30.0),
            (7.0, 30.0),
            (7.0, 28.0),
            (8.0, 28.0),
            (8.0, 26.0),
            (9.2, 26.0),
            (10.0, 22.5),
            (13.0, 19.0),
            (15.2, 16.2),
            (15.0, 15.0),
            (12.5, 15.6),
            (10.6, 17.6),
            (8.6, 18.6),
            (6.2, 17.6),
            (4.8, 15.4),
            (5.6, 13.0),
            (8.6, 9.6),
            (9.8, 6.8),
            (11.0, 5.4),
            (11.0, 2.4),
            (13.4, 4.4),
            (15.2, 2.0),
            (16.6, 4.4),
            (20.6, 6.0),
            (23.6, 9.4),
            (25.2, 14.0),
            (25.4, 20.0),
            (24.6, 26.0),
            (25.4, 26.0),
            (25.4, 28.0),
            (26.4, 28.0),
            (26.4, 30.0),
        ],
        seams: &[25.4],
    },
    Shape {
        rounds: &[[16.0, 3.2, 1.6, 1.6], [16.0, 9.9, 5.4, 5.8]],
        turned: &[
            (15.2, 6.0, 16.8, 6.0),
            (16.8, 3.0, 24.5, 5.6),
            (24.5, 5.6, 26.0, 6.6),
            (26.0, 8.0, 28.0, 8.0),
            (28.0, 9.0, 30.0, 9.0),
        ],
        corners: &[],
        seams: &[16.8, 26.0],
    },
    Shape {
        rounds: &[],
        turned: &[
            (4.5, 7.8, 10.5, 7.8),
            (10.5, 7.8, 12.5, 5.6),
            (12.5, 5.6, 24.0, 6.2),
            (24.0, 7.2, 26.0, 7.8),
            (26.0, 8.6, 28.0, 8.6),
            (28.0, 9.6, 30.0, 9.6),
        ],
        corners: &[],
        seams: &[10.5, 26.0],
    },
    Shape {
        rounds: &[[16.0, 3.0, 1.7, 1.7], [3.8, 6.2, 1.6, 1.6], [28.2, 6.2, 1.6, 1.6]],
        turned: &[
            (16.0, 8.6, 18.5, 6.0),
            (18.5, 6.6, 20.0, 6.6),
            (20.0, 4.6, 24.5, 6.0),
            (24.5, 5.6, 26.0, 6.6),
            (26.0, 8.0, 28.0, 8.0),
            (28.0, 9.0, 30.0, 9.0),
        ],
        corners: &[
            (3.0, 6.0),
            (10.0, 12.6),
            (9.4, 4.4),
            (14.0, 11.4),
            (16.0, 2.6),
            (18.0, 11.4),
            (22.6, 4.4),
            (22.0, 12.6),
            (29.0, 6.0),
            (25.0, 17.0),
            (7.0, 17.0),
        ],
        seams: &[18.5, 26.0],
    },
    Shape {
        rounds: &[[10.6, 13.2, 5.4, 4.6], [21.4, 13.2, 5.4, 4.6]],
        turned: &[
            (1.5, 1.0, 8.0, 1.0),
            (3.2, 2.9, 5.2, 2.9),
            (8.0, 2.2, 15.0, 3.0),
            (14.0, 9.6, 19.0, 6.2),
            (19.0, 6.8, 20.4, 6.8),
            (20.4, 5.0, 24.5, 6.2),
            (24.5, 5.6, 26.0, 6.6),
            (26.0, 8.0, 28.0, 8.0),
            (28.0, 9.0, 30.0, 9.0),
        ],
        corners: &[],
        seams: &[19.0, 26.0],
    },
];

const KNIGHT: usize = 1;
const BISHOP: usize = 2;
const ROOK: usize = 3;

fn within(corners: &[(f32, f32)], x: f32, y: f32) -> bool {
    let mut inside = false;
    for (i, &(a, b)) in corners.iter().enumerate() {
        let (c, d) = corners[(i + corners.len() - 1) % corners.len()];
        if (b > y) != (d > y) && x < (c - a) * (y - b) / (d - b) + a {
            inside = !inside;
        }
    }
    inside
}

/// What a piece has at a place: how far right that is on its body, from -1 to 1, and whether a
/// dark line runs there. None beside the piece.
pub fn at(kind: usize, x: f32, y: f32) -> Option<(f32, bool)> {
    let shape = &SHAPES[kind];
    let mut body = None;
    for [cx, cy, rx, ry] in shape.rounds {
        if ((x - cx) / rx).powi(2) + ((y - cy) / ry).powi(2) < 1.0 {
            body = Some((x - cx) / rx);
        }
    }
    if within(shape.corners, x, y) {
        body = Some(match kind {
            KNIGHT if y < 14.0 => (x - 18.0) / 8.0,
            KNIGHT if y < 26.0 => (x - 17.5) / 9.0,
            KNIGHT => (x - 16.7) / 9.0,
            _ => (x - 16.0) / 10.0,
        });
    }
    for &(top, a, bottom, b) in shape.turned {
        let wide = a + (b - a) * (y - top) / (bottom - top);
        if (top..bottom).contains(&y) && (x - 16.0).abs() < wide {
            body = Some((x - 16.0) / wide);
        }
    }
    if kind == ROOK && y < 7.4 && (2.6..4.6).contains(&(x - 16.0).abs()) {
        return None;
    }
    let seam = shape.seams.iter().any(|s| (0.0..0.9).contains(&(y - s)));
    let own = match kind {
        KNIGHT => {
            let eye = (x - 12.6).powi(2) + (y - 9.6).powi(2) < 1.0;
            eye || (5.0..9.0).contains(&x) && (y - 16.4 + (x - 5.0) * 0.25).abs() < 0.45
        }
        BISHOP => (6.0..10.4).contains(&y) && (x - 17.2 + (y - 8.2) * 0.8).abs() < 0.75,
        _ => false,
    };
    body.map(|b| (b, seam || own))
}
