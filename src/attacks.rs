//! Attack tables, all worked out at compile time. Slider attacks use magic
//! bitboards.
use crate::types::*;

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

const fn slow_slider(sq: usize, occ: Bitboard, dirs: &[(i8, i8); 4]) -> Bitboard {
    let mut out = 0;
    let mut d = 0;
    while d < 4 {
        let mut bb = step(1 << sq, dirs[d].0, dirs[d].1);
        while bb != 0 {
            out |= bb;
            bb = if bb & occ != 0 { 0 } else { step(bb, dirs[d].0, dirs[d].1) };
        }
        d += 1;
    }
    out
}

#[derive(Clone, Copy)]
struct Magic {
    mask: Bitboard,
    magic: u64,
    shift: u32,
    offset: u32,
}

/// Multipliers that send every set of blockers on a square's lines to its own
/// slot, or to one with the same attacks. Found by trying random numbers.
const ROOK_MAGICS: [u64; 64] = [
    0x2080004008208011,
    0x044001E002441000,
    0x9200102200428048,
    0x0100085C21003000,
    0x2780040080480022,
    0x0200095200041008,
    0x3200008504020048,
    0x82000400904100E2,
    0x10408003E0400290,
    0xA000804000600083,
    0x222580801000A000,
    0x4010801000800800,
    0x0000804800040180,
    0x9000806A00800400,
    0x4104001804520190,
    0x0A00800141000080,
    0x2804288001804008,
    0x101C810021104002,
    0x4120410020030090,
    0x4091010020100008,
    0x8120110005000800,
    0x0420808002000400,
    0x00002C0002084110,
    0x4061020000408401,
    0x0040400280002481,
    0x0001A00040100040,
    0x4004A00280100080,
    0x0110001080800800,
    0x1824002480680080,
    0x00C00400802A0080,
    0x8410100400020819,
    0x8900008200104401,
    0x0A80002001401040,
    0x0000401080802001,
    0x0885910041002001,
    0x8101821800801002,
    0x8002800800800400,
    0x0020400C28012010,
    0x0014300184001802,
    0x4008800CC0801300,
    0x0860214000808000,
    0x0025201000C04000,
    0x01020080C4120020,
    0x0010001009010020,
    0x0001002800110004,
    0x8002001004020008,
    0x1101090608040090,
    0x8242024884220001,
    0x0000800100A15900,
    0x0205120021804200,
    0xF200402000110100,
    0x0042100028008180,
    0x0000080280140080,
    0x1012001005A81200,
    0x0238800200210080,
    0x80040401A3045200,
    0x02298000C7015021,
    0x0340008020409101,
    0x101082002010400A,
    0x1000500008610005,
    0x4832000410182002,
    0x01020028104C0142,
    0x8300408822113004,
    0x01890000A20880C9,
];
const BISHOP_MAGICS: [u64; 64] = [
    0x800408280100E20B,
    0xA30A1202640B0000,
    0x0442140110248040,
    0x0019040104040028,
    0x0104242002000002,
    0x0992084404004000,
    0x4010C45004100300,
    0x0010230310096000,
    0x004010A401480200,
    0x000005080204C600,
    0x010C500082034000,
    0x0000080A01200000,
    0x1810020210880180,
    0x0800420210048204,
    0x002C062110080528,
    0x0004208405015080,
    0x0020644008420084,
    0x0004CC1004018408,
    0x4010001800401820,
    0x0402000440110008,
    0x90040002020A0405,
    0x2001000201012900,
    0x2201820852105000,
    0x20A0410203009801,
    0x2108400060020200,
    0x0C0410AA60822180,
    0x1000820830040010,
    0x0024040028010810,
    0x248101102B004010,
    0x0008204082010080,
    0x4104008080C21002,
    0x09044113E2010700,
    0x8030020800505000,
    0x0018028803301100,
    0x1600804700100400,
    0x0000020080480181,
    0x001002002002008A,
    0x202048008184C040,
    0x101050810C00842C,
    0x080800C041008208,
    0x8400820842006008,
    0x0016009260208812,
    0x0482001404000A00,
    0x1000020204222200,
    0x0200102020826810,
    0x020400C182000100,
    0x0044040800401600,
    0x0008008782003080,
    0x8300841420242880,
    0x540201D504104800,
    0x0501130180900000,
    0x8020010042020200,
    0x0000F8420A820000,
    0x0090488308020600,
    0x00104202480E0002,
    0x00040400A2020500,
    0x1004610110300200,
    0x00000A0A00840505,
    0x8100000104250400,
    0x0850020040208800,
    0x4800006890020208,
    0x810080202C102480,
    0x0012502042548200,
    0x0002200C01020828,
];

/// One attack table for all rook or all bishop squares, and where to look in it.
const fn sliders<const N: usize>(
    magics: &[u64; 64],
    dirs: &[(i8, i8); 4],
) -> ([Magic; 64], [Bitboard; N]) {
    const FILES_AH: u64 = 0x8181_8181_8181_8181;
    const RANKS_18: u64 = 0xFF00_0000_0000_00FF;
    let mut squares = [Magic { mask: 0, magic: 0, shift: 0, offset: 0 }; 64];
    let mut attacks = [0; N];
    let (mut sq, mut offset) = (0, 0);
    while sq < 64 {
        let file = 0x0101_0101_0101_0101u64 << (sq % 8);
        let rank = 0xFFu64 << (sq / 8 * 8);
        let edges = (FILES_AH & !file) | (RANKS_18 & !rank);
        let mask = slow_slider(sq, 0, dirs) & !edges;
        let (magic, shift) = (magics[sq], 64 - mask.count_ones());
        squares[sq] = Magic { mask, magic, shift, offset: offset as u32 };
        let mut blockers = 0u64;
        loop {
            let slot = offset + (blockers.wrapping_mul(magic) >> shift) as usize;
            let reach = slow_slider(sq, blockers, dirs);
            // Attacks are never empty, so 0 marks an unused slot.
            assert!(attacks[slot] == 0 || attacks[slot] == reach);
            attacks[slot] = reach;
            blockers = blockers.wrapping_sub(mask) & mask;
            if blockers == 0 {
                break;
            }
        }
        offset += 1 << mask.count_ones();
        sq += 1;
    }
    (squares, attacks)
}

// Worked out by the compiler, so a lookup has nothing to check first.
#[allow(long_running_const_eval)]
static ROOK: ([Magic; 64], [Bitboard; 102_400]) = sliders(&ROOK_MAGICS, &ROOK_DIRS);
#[allow(long_running_const_eval)]
static BISHOP: ([Magic; 64], [Bitboard; 5_248]) = sliders(&BISHOP_MAGICS, &BISHOP_DIRS);

/// For every two aligned squares: the squares strictly between them, or the whole line.
const fn aligned(whole: bool) -> [[Bitboard; 64]; 64] {
    let mut table = [[0; 64]; 64];
    let mut i = 0;
    while i < 2 * 64 * 64 {
        let (dirs, a, b) =
            (if i % 2 == 0 { &ROOK_DIRS } else { &BISHOP_DIRS }, i / 128, i / 2 % 64);
        let (from_a, one, two) = (slow_slider(a, 0, dirs), 1u64 << a, 1u64 << b);
        if from_a & two != 0 {
            table[a][b] = if whole {
                (from_a & slow_slider(b, 0, dirs)) | one | two
            } else {
                slow_slider(a, two, dirs) & slow_slider(b, one, dirs)
            };
        }
        i += 1;
    }
    table
}

#[allow(long_running_const_eval)]
static BETWEEN: [[Bitboard; 64]; 64] = aligned(false);
#[allow(long_running_const_eval)]
static LINE: [[Bitboard; 64]; 64] = aligned(true);

pub fn knight(sq: Square) -> Bitboard {
    KNIGHT[sq.idx()]
}
pub fn king(sq: Square) -> Bitboard {
    KING[sq.idx()]
}
pub fn pawn(color: Color, sq: Square) -> Bitboard {
    PAWN[color.idx()][sq.idx()]
}
fn lookup(m: &Magic, attacks: &[Bitboard], occ: Bitboard) -> Bitboard {
    attacks[m.offset as usize + ((occ & m.mask).wrapping_mul(m.magic) >> m.shift) as usize]
}
pub fn rook(sq: Square, occ: Bitboard) -> Bitboard {
    lookup(&ROOK.0[sq.idx()], &ROOK.1, occ)
}
pub fn bishop(sq: Square, occ: Bitboard) -> Bitboard {
    lookup(&BISHOP.0[sq.idx()], &BISHOP.1, occ)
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
    BETWEEN[a.idx()][b.idx()]
}
/// The whole line through two aligned squares.
pub fn line(a: Square, b: Square) -> Bitboard {
    LINE[a.idx()][b.idx()]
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
            assert_eq!(rook(sq, occ), slow_slider(sq.idx(), occ, &ROOK_DIRS));
            assert_eq!(bishop(sq, occ), slow_slider(sq.idx(), occ, &BISHOP_DIRS));
        }
    }
}
