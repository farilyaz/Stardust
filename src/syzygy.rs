//! Syzygy endgame tablebases, probed through Fathom (MIT, in `fathom/`).
//!
//! With the files loaded, positions with few enough pieces are scored exactly:
//! inside the search by win, draw or loss, and at the root by the move that
//! keeps the best result while making progress (distance to zeroing, DTZ).
//! Builds without the `syzygy` feature, such as the web version, find nothing.
#![cfg_attr(not(feature = "syzygy"), allow(unused))]
use crate::board::Board;
use crate::types::{Color, Kind, Move};
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

/// Largest piece count the loaded files cover; 0 when none are loaded.
static LARGEST: AtomicU32 = AtomicU32::new(0);

/// Exact result for the side to move.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wdl {
    Loss,
    /// Lost, but the 50-move rule saves it.
    BlessedLoss,
    Draw,
    /// Won, but the 50-move rule spoils it.
    CursedWin,
    Win,
}

pub fn largest() -> u32 {
    LARGEST.load(Relaxed)
}

#[cfg(feature = "syzygy")]
mod ffi {
    use std::os::raw::{c_char, c_uint};
    extern "C" {
        pub static TB_LARGEST: c_uint;
        pub fn tb_init(path: *const c_char) -> bool;
        pub fn tb_free();
        pub fn tb_probe_wdl_impl(
            white: u64,
            black: u64,
            kings: u64,
            queens: u64,
            rooks: u64,
            bishops: u64,
            knights: u64,
            pawns: u64,
            ep: c_uint,
            turn: bool,
        ) -> c_uint;
        pub fn tb_probe_root_impl(
            white: u64,
            black: u64,
            kings: u64,
            queens: u64,
            rooks: u64,
            bishops: u64,
            knights: u64,
            pawns: u64,
            rule50: c_uint,
            ep: c_uint,
            turn: bool,
            results: *mut c_uint,
        ) -> c_uint;
    }
}

/// Loads the tables in `path` (directories separated by `:`, or `;` on
/// Windows); an empty path unloads them. Returns the largest piece count covered.
/// Not safe to call while a search is running.
#[cfg(feature = "syzygy")]
pub fn init(path: &str) -> Result<u32, String> {
    let c = std::ffi::CString::new(path).map_err(|_| "bad path".to_string())?;
    unsafe {
        if path.is_empty() {
            ffi::tb_free();
            LARGEST.store(0, Relaxed);
            return Ok(0);
        }
        if !ffi::tb_init(c.as_ptr()) {
            LARGEST.store(0, Relaxed);
            return Err(format!("could not load tablebases from {path}"));
        }
        let n = ffi::TB_LARGEST;
        LARGEST.store(n, Relaxed);
        Ok(n)
    }
}

#[cfg(not(feature = "syzygy"))]
pub fn init(path: &str) -> Result<u32, String> {
    if path.is_empty() {
        Ok(0)
    } else {
        Err("this build has no tablebase support".into())
    }
}

/// Bitboards in Fathom's order: white, black, kings, queens, rooks, bishops, knights, pawns.
#[cfg(feature = "syzygy")]
fn sets(b: &Board) -> [u64; 8] {
    let kind = |k: Kind| b.bb(Color::White, k) | b.bb(Color::Black, k);
    [
        b.color(Color::White),
        b.color(Color::Black),
        kind(Kind::King),
        kind(Kind::Queen),
        kind(Kind::Rook),
        kind(Kind::Bishop),
        kind(Kind::Knight),
        kind(Kind::Pawn),
    ]
}

/// Can `b` be looked up? Castling rights are never in the tables.
fn covered(b: &Board) -> bool {
    let n = largest();
    n > 0 && b.occ().count_ones() <= n && b.castling.iter().flatten().all(|c| c.is_none())
}

fn wdl_of(code: u32) -> Wdl {
    [Wdl::Loss, Wdl::BlessedLoss, Wdl::Draw, Wdl::CursedWin, Wdl::Win][(code & 0xF).min(4) as usize]
}

/// Win, draw or loss for the side to move. Only right after a capture or pawn
/// move (halfmove clock zero), where the 50-move count the tables assume holds.
#[cfg(feature = "syzygy")]
pub fn probe_wdl(b: &Board) -> Option<Wdl> {
    if b.halfmove != 0 || !covered(b) {
        return None;
    }
    let s = sets(b);
    let ep = b.ep.map_or(0, |sq| sq.0 as u32);
    let r = unsafe {
        ffi::tb_probe_wdl_impl(
            s[0],
            s[1],
            s[2],
            s[3],
            s[4],
            s[5],
            s[6],
            s[7],
            ep,
            b.stm == Color::White,
        )
    };
    (r != u32::MAX).then(|| wdl_of(r))
}

#[cfg(not(feature = "syzygy"))]
pub fn probe_wdl(_: &Board) -> Option<Wdl> {
    None
}

/// The best move by the tables, with its result and distance to zeroing.
#[cfg(feature = "syzygy")]
pub fn probe_root(b: &Board) -> Option<(Move, Wdl, u32)> {
    if !covered(b) {
        return None;
    }
    let s = sets(b);
    let ep = b.ep.map_or(0, |sq| sq.0 as u32);
    let r = unsafe {
        ffi::tb_probe_root_impl(
            s[0],
            s[1],
            s[2],
            s[3],
            s[4],
            s[5],
            s[6],
            s[7],
            b.halfmove as u32,
            ep,
            b.stm == Color::White,
            std::ptr::null_mut(),
        )
    };
    if r == u32::MAX || r == 0 || r == 2 {
        return None; // failed, or checkmate or stalemate: no move to play
    }
    let (from, to, promo) = (r >> 10 & 63, r >> 4 & 63, r >> 16 & 7);
    let promo = ["", "q", "r", "b", "n"][promo.min(4) as usize];
    let file = |sq: u32| (b'a' + (sq % 8) as u8) as char;
    let rank = |sq: u32| (b'1' + (sq / 8) as u8) as char;
    let uci = format!("{}{}{}{}{promo}", file(from), rank(from), file(to), rank(to));
    let m = b.parse_uci(&uci)?;
    Some((m, wdl_of(r), r >> 20))
}

#[cfg(not(feature = "syzygy"))]
pub fn probe_root(_: &Board) -> Option<(Move, Wdl, u32)> {
    None
}
