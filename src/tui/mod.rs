//! `stardust play`: a chess board in the terminal, to play against Stardust or each other, solve
//! puzzles, and watch and review games.
#[cfg(unix)]
mod app;
pub mod brain;
#[cfg(unix)]
mod canvas;
#[cfg(unix)]
mod png;
pub mod record;
#[cfg(unix)]
mod shapes;
#[cfg(unix)]
mod sound;
#[cfg(unix)]
mod term;
#[cfg(unix)]
mod theme;
pub mod train;

#[cfg(unix)]
pub use app::{run, Setup};
