//! `stardust play`: a chess board in the terminal. Interface only: it knows the rules, and two
//! people can play on it or watch games; the engine joins later.
mod app;
mod canvas;
mod png;
mod record;
mod sound;
mod term;
mod theme;

pub use app::run;
