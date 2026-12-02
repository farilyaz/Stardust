//! Transposition table.
use crate::types::Move;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Bound {
    #[default]
    None,
    Upper,
    Lower,
    Exact,
}

#[derive(Clone, Copy, Default)]
pub struct Entry {
    key: u64,
    pub mv: Move,
    pub score: i16,
    pub depth: u8,
    pub bound: Bound,
    age: u8,
}

pub struct Table {
    entries: Vec<Entry>,
    age: u8,
}

impl Table {
    pub fn new(megabytes: usize) -> Self {
        let wanted = megabytes.max(1) * 1024 * 1024 / std::mem::size_of::<Entry>();
        // Largest power of two that fits.
        let size = 1usize << wanted.ilog2();
        Table { entries: vec![Entry::default(); size], age: 0 }
    }
    pub fn clear(&mut self) {
        self.entries.fill(Entry::default());
        self.age = 0;
    }
    pub fn new_search(&mut self) {
        self.age = self.age.wrapping_add(1);
    }
    fn index(&self, key: u64) -> usize {
        key as usize & (self.entries.len() - 1)
    }
    pub fn get(&self, key: u64) -> Option<Entry> {
        let e = self.entries[self.index(key)];
        (e.key == key && e.bound != Bound::None).then_some(e)
    }
    pub fn put(&mut self, key: u64, mv: Move, score: i32, depth: i32, bound: Bound) {
        let (i, age) = (self.index(key), self.age);
        let e = &mut self.entries[i];
        let same = e.key == key;
        if same && e.age == age && bound != Bound::Exact && depth + 3 < e.depth as i32 {
            return;
        }
        if !same && e.age == age && e.bound == Bound::Exact && depth + 6 < e.depth as i32 {
            return;
        }
        let mv = if mv.is_none() && same { e.mv } else { mv };
        *e = Entry { key, mv, score: score as i16, depth: depth.max(0) as u8, bound, age };
    }
    /// Permille of sampled slots used by this search.
    pub fn fill(&self) -> usize {
        let n = self.entries.len().min(1000);
        let used = self.entries[..n]
            .iter()
            .filter(|e| e.bound != Bound::None && e.age == self.age)
            .count();
        used * 1000 / n
    }
}
