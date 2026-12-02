//! Attack tables. Slider attacks use magic bitboards found at startup from a
//! fixed seed.
use crate::types::*;
use std::sync::LazyLock;

const fn step(bb: Bitboard, df: i8, dr: i8) -> Bitboard {
    let sq = bb.trailing_zeros() as i8;
    let (f, r) = (sq % 8 + df, sq / 8 + dr);
    if f < 0 || f > 7 || r < 0 || r > 7 {
        0
    } else {
        1 << (r * 8 + f)
    }
}

const fn leaper(deltas: &[(i8, i8)]) -> [Bitboard; 64] {
    let mut table = [0; 64];
    let mut sq = 0;
    while sq < 64 {
        let mut i = 0;
        while i < deltas.len() {
            table[sq] |= step(1 << sq, deltas[i].0, deltas[i].1);
            i += 1;
        }
        sq += 1;
    }
    table
}

static KNIGHT: [Bitboard; 64] =
    leaper(&[(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)]);
static KING: [Bitboard; 64] =
    leaper(&[(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]);
static PAWN: [[Bitboard; 64]; 2] = [leaper(&[(-1, 1), (1, 1)]), leaper(&[(-1, -1), (1, -1)])];

const ROOK_DIRS: [(i8, i8); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
const BISHOP_DIRS: [(i8, i8); 4] = [(1, 1), (-1, 1), (1, -1), (-1, -1)];

fn slow_slider(sq: Square, occ: Bitboard, dirs: &[(i8, i8); 4]) -> Bitboard {
    let mut out = 0;
    for &(df, dr) in dirs {
        let mut bb = sq.bb();
        loop {
            bb = step(bb, df, dr);
            out |= bb;
            if bb == 0 || bb & occ != 0 {
                break;
            }
        }
    }
    out
}

#[derive(Clone, Copy, Default)]
struct Magic {
    mask: Bitboard,
    magic: u64,
    shift: u32,
    offset: usize,
}

struct Tables {
    rook: [Magic; 64],
    bishop: [Magic; 64],
    attacks: Vec<Bitboard>,
    between: [[Bitboard; 64]; 64],
    line: [[Bitboard; 64]; 64],
}

fn find_magic(sq: Square, dirs: &[(i8, i8); 4], rng: &mut Rng, attacks: &mut Vec<u64>) -> Magic {
    const FILES_AH: u64 = 0x8181_8181_8181_8181;
    const RANKS_18: u64 = 0xFF00_0000_0000_00FF;
    let file = 0x0101_0101_0101_0101u64 << sq.file();
    let rank = 0xFFu64 << (8 * sq.rank());
    let edges = (FILES_AH & !file) | (RANKS_18 & !rank);
    let mask = slow_slider(sq, 0, dirs) & !edges;
    let size = 1usize << mask.count_ones();
    let shift = 64 - mask.count_ones();

    let mut subsets = Vec::with_capacity(size);
    let mut sub = 0u64;
    loop {
        subsets.push((sub, slow_slider(sq, sub, dirs)));
        sub = sub.wrapping_sub(mask) & mask;
        if sub == 0 {
            break;
        }
    }
    loop {
        let magic = rng.next() & rng.next() & rng.next();
        // Slider attacks are never empty, so 0 marks an unused slot.
        let mut table = vec![0u64; size];
        let ok = subsets.iter().all(|&(occ, att)| {
            let slot = &mut table[(occ.wrapping_mul(magic) >> shift) as usize];
            let free = *slot == 0 || *slot == att;
            *slot = att;
            free
        });
        if ok {
            let offset = attacks.len();
            attacks.extend(table);
            return Magic { mask, magic, shift, offset };
        }
    }
}

static TABLES: LazyLock<Box<Tables>> = LazyLock::new(|| {
    let mut t = Box::new(Tables {
        rook: [Magic::default(); 64],
        bishop: [Magic::default(); 64],
        attacks: Vec::new(),
        between: [[0; 64]; 64],
        line: [[0; 64]; 64],
    });
    let mut rng = Rng(0x5354_4152_4455_5354);
    for i in 0..64 {
        t.rook[i] = find_magic(Square(i as u8), &ROOK_DIRS, &mut rng, &mut t.attacks);
        t.bishop[i] = find_magic(Square(i as u8), &BISHOP_DIRS, &mut rng, &mut t.attacks);
    }
    for a in (0..64).map(Square) {
        for b in (0..64).map(Square) {
            for dirs in [&ROOK_DIRS, &BISHOP_DIRS] {
                if a != b && slow_slider(a, 0, dirs) & b.bb() != 0 {
                    t.between[a.idx()][b.idx()] =
                        slow_slider(a, b.bb(), dirs) & slow_slider(b, a.bb(), dirs);
                    t.line[a.idx()][b.idx()] =
                        (slow_slider(a, 0, dirs) & slow_slider(b, 0, dirs)) | a.bb() | b.bb();
                }
            }
        }
    }
    t
});

pub fn knight(sq: Square) -> Bitboard {
    KNIGHT[sq.idx()]
}
pub fn king(sq: Square) -> Bitboard {
    KING[sq.idx()]
}
pub fn pawn(color: Color, sq: Square) -> Bitboard {
    PAWN[color.idx()][sq.idx()]
}
fn lookup(t: &Tables, m: &Magic, occ: Bitboard) -> Bitboard {
    t.attacks[m.offset + ((occ & m.mask).wrapping_mul(m.magic) >> m.shift) as usize]
}
pub fn rook(sq: Square, occ: Bitboard) -> Bitboard {
    let t = &**TABLES;
    lookup(t, &t.rook[sq.idx()], occ)
}
pub fn bishop(sq: Square, occ: Bitboard) -> Bitboard {
    let t = &**TABLES;
    lookup(t, &t.bishop[sq.idx()], occ)
}
pub fn queen(sq: Square, occ: Bitboard) -> Bitboard {
    rook(sq, occ) | bishop(sq, occ)
}
/// Attacks of any piece except a pawn.
pub fn piece(kind: Kind, sq: Square, occ: Bitboard) -> Bitboard {
    match kind {
        Kind::Knight => knight(sq),
        Kind::Bishop => bishop(sq, occ),
        Kind::Rook => rook(sq, occ),
        Kind::Queen => queen(sq, occ),
        Kind::King => king(sq),
        Kind::Pawn => unreachable!("pawn attacks depend on colour"),
    }
}
/// Squares strictly between two aligned squares.
pub fn between(a: Square, b: Square) -> Bitboard {
    TABLES.between[a.idx()][b.idx()]
}
/// The whole line through two aligned squares.
pub fn line(a: Square, b: Square) -> Bitboard {
    TABLES.line[a.idx()][b.idx()]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn magics_match_ray_walk() {
        let mut rng = Rng(7);
        for _ in 0..20_000 {
            let sq = Square(rng.below(64) as u8);
            let occ = rng.next() & rng.next();
            assert_eq!(rook(sq, occ), slow_slider(sq, occ, &ROOK_DIRS));
            assert_eq!(bishop(sq, occ), slow_slider(sq, occ, &BISHOP_DIRS));
        }
    }
}
