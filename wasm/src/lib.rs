//! Stardust compiled for web browsers.
//!
//! The page writes a question to memory from `reserve`, calls `ask`, and reads
//! `answer_len` bytes of JSON from `answer_ptr`. There is one thread, so the
//! locks never wait.
use stardust::eval::Evaluator;
use stardust::play;
use stardust::search::Searcher;
use std::sync::{Mutex, OnceLock};

const HASH_MB: usize = 32;

static ENGINE: OnceLock<Mutex<Searcher>> = OnceLock::new();
static INPUT: Mutex<Vec<u8>> = Mutex::new(Vec::new());
static OUTPUT: Mutex<String> = Mutex::new(String::new());

/// Room for a question of `len` bytes.
#[no_mangle]
pub extern "C" fn reserve(len: usize) -> *mut u8 {
    let mut input = INPUT.lock().unwrap();
    *input = vec![0; len];
    input.as_mut_ptr()
}

/// The question's name on the first line, then the game. Returns whether it
/// could be answered.
#[no_mangle]
pub extern "C" fn ask() -> bool {
    let text = String::from_utf8_lossy(&INPUT.lock().unwrap()).into_owned();
    let (question, body) = text.split_once('\n').unwrap_or((&text, ""));
    let engine = ENGINE.get_or_init(|| Mutex::new(Searcher::new(HASH_MB, Evaluator::builtin())));
    let answer = play::answer(question, body, engine);
    let ok = answer.is_ok();
    *OUTPUT.lock().unwrap() = answer.unwrap_or_else(|e| play::error(&e));
    ok
}

#[no_mangle]
pub extern "C" fn answer_ptr() -> *const u8 {
    OUTPUT.lock().unwrap().as_ptr()
}

#[no_mangle]
pub extern "C" fn answer_len() -> usize {
    OUTPUT.lock().unwrap().len()
}
