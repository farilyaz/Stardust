//! Results of earlier searches, with what the network said about the position beside them, so that
//! a position costs one trip to memory and not two. Five entries fill a cache line.
//!
//! For one thread. Depths are kept in quarters of a ply.
use super::search::PLY;
use crate::types::Move;

pub const NONE: u8 = 0;
pub const UPPER: u8 = 1;
pub const LOWER: u8 = 2;
pub const EXACT: u8 = 3;

#[derive(Clone, Copy, Default)]
pub struct Entry {
    check: u16,
    pub mv: Move,
    pub score: i16,
    /// The network's score, and half its doubt.
    pub eval: i16,
    depth: u8,
    pub doubt: u8,
    /// Bound (2 bits), ever on or beside the main line (1), in use (1), age (4).
    meta: u8,
    /// More of the key.
    check2: u8,
}

impl Entry {
    #[inline(always)]
    pub fn bound(&self) -> u8 {
        self.meta & 3
    }
    #[inline(always)]
    pub fn main_line(&self) -> bool {
        self.meta & 4 != 0
    }
    #[inline(always)]
    pub fn depth(&self) -> i32 {
        self.depth as i32 * (PLY / 4)
    }
}

#[derive(Clone, Copy, Default)]
#[repr(align(64))]
struct Line([Entry; 5]);

pub struct Table {
    lines: Vec<Line>,
    age: u8,
}

impl Table {
    pub fn new(megabytes: usize) -> Self {
        let n = (megabytes.max(1) << 20) / size_of::<Line>();
        let mut lines = crate::tt::roomy(n);
        lines.resize(n, Line::default());
        Table { lines, age: 0 }
    }
    pub fn clear(&mut self) {
        self.lines.fill(Line::default());
        self.age = 0;
    }
    pub fn new_search(&mut self) {
        self.age = (self.age + 1) & 15;
    }
    /// The high bits of the key say where, the low ones are compared.
    #[inline(always)]
    fn at(&self, key: u64) -> usize {
        ((key as u128 * self.lines.len() as u128) >> 64) as usize
    }
    #[inline(always)]
    pub fn prefetch(&self, key: u64) {
        crate::tt::prefetch(&self.lines[self.at(key)]);
    }
    #[inline(always)]
    pub fn get(&self, key: u64) -> Option<Entry> {
        let (a, b) = (key as u16, (key >> 16) as u8);
        let line = &self.lines[self.at(key)].0;
        line.iter().find(|e| e.check == a && e.check2 == b && e.meta & 8 != 0).copied()
    }

    /// Permille of the table in use by this search.
    pub fn fill(&self) -> usize {
        let used = |e: &&Entry| e.meta & 8 != 0 && e.meta >> 4 == self.age;
        let some = &self.lines[..self.lines.len().min(200)];
        some.iter().flat_map(|l| &l.0).filter(used).count() * 1000 / (some.len() * 5)
    }

    /// Keeps only what the network said.
    pub fn note(&mut self, key: u64, said: (i32, i32)) {
        self.put(key, Move::NONE, 0, 0, NONE, false, said);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn put(
        &mut self,
        key: u64,
        mv: Move,
        score: i32,
        depth: i32,
        bound: u8,
        line: bool,
        (eval, doubt): (i32, i32),
    ) {
        let (a, b, age, at) = (key as u16, (key >> 16) as u8, self.age, self.at(key));
        let quarters = (depth / (PLY / 4)).clamp(0, 255) as u8;
        let mut target = 0;
        let mut worst = i32::MAX;
        let entries = &mut self.lines[at].0;
        for (i, e) in entries.iter().enumerate() {
            if e.check == a && e.check2 == b && e.meta & 8 != 0 {
                (target, worst) = (i, i32::MIN);
                break;
            }
            // An entry loses two plies of worth with every search since.
            let old = (age.wrapping_sub(e.meta >> 4) & 15) as i32;
            let worth = if e.meta & 8 == 0 { -10_000 } else { e.depth as i32 - 8 * old };
            if worth < worst {
                (target, worst) = (i, worth);
            }
        }
        let e = &mut entries[target];
        let same = worst == i32::MIN;
        if same && e.meta >> 4 == age && bound != EXACT && quarters as i32 + 12 < e.depth as i32 {
            return;
        }
        *e = Entry {
            check: a,
            check2: b,
            mv: if mv.is_none() && same { e.mv } else { mv },
            score: score as i16,
            eval: eval as i16,
            doubt: (doubt / 2).clamp(0, 255) as u8,
            depth: quarters,
            meta: bound | ((line || same && e.main_line()) as u8) << 2 | 8 | age << 4,
        };
    }
}
