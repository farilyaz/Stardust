//! Transposition table, shared between search threads without locks.
use crate::types::Move;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering::Relaxed};

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Bound {
    #[default]
    None,
    Upper,
    Lower,
    Exact,
}

#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct Entry {
    pub mv: Move,
    pub score: i16,
    pub depth: u8,
    pub bound: Bound,
    age: u8,
}

impl Entry {
    fn pack(self) -> u64 {
        self.mv.0 as u64
            | (self.score as u16 as u64) << 16
            | (self.depth as u64) << 32
            | (self.bound as u64) << 40
            | (self.age as u64) << 48
    }
    fn unpack(x: u64) -> Self {
        let bound = [Bound::None, Bound::Upper, Bound::Lower, Bound::Exact][(x >> 40 & 3) as usize];
        Entry {
            mv: Move(x as u16),
            score: (x >> 16) as i16,
            depth: (x >> 32) as u8,
            bound,
            age: (x >> 48) as u8,
        }
    }
}

/// The key is stored XORed with the data, so a torn write never matches.
#[derive(Default)]
struct Slot {
    check: AtomicU64,
    data: AtomicU64,
}

pub struct Table {
    slots: Vec<Slot>,
    age: AtomicU8,
}

impl Table {
    pub fn new(megabytes: usize) -> Self {
        let wanted = megabytes.max(1) * 1024 * 1024 / std::mem::size_of::<Slot>();
        // Largest power of two that fits.
        let size = 1usize << wanted.ilog2();
        Table { slots: (0..size).map(|_| Slot::default()).collect(), age: AtomicU8::new(0) }
    }
    pub fn clear(&self) {
        for s in &self.slots {
            s.check.store(0, Relaxed);
            s.data.store(0, Relaxed);
        }
        self.age.store(0, Relaxed);
    }
    pub fn new_search(&self) {
        self.age.fetch_add(1, Relaxed);
    }
    fn slot(&self, key: u64) -> &Slot {
        &self.slots[key as usize & (self.slots.len() - 1)]
    }
    pub fn get(&self, key: u64) -> Option<Entry> {
        let s = self.slot(key);
        let data = s.data.load(Relaxed);
        let e = Entry::unpack(data);
        (s.check.load(Relaxed) ^ data == key && e.bound != Bound::None).then_some(e)
    }
    pub fn put(&self, key: u64, mv: Move, score: i32, depth: i32, bound: Bound) {
        let (s, age) = (self.slot(key), self.age.load(Relaxed));
        let data = s.data.load(Relaxed);
        let e = Entry::unpack(data);
        let same = s.check.load(Relaxed) ^ data == key;
        if same && e.age == age && bound != Bound::Exact && depth + 3 < e.depth as i32 {
            return;
        }
        if !same && e.age == age && e.bound == Bound::Exact && depth + 6 < e.depth as i32 {
            return;
        }
        let mv = if mv.is_none() && same { e.mv } else { mv };
        let new = Entry { mv, score: score as i16, depth: depth.max(0) as u8, bound, age }.pack();
        s.check.store(key ^ new, Relaxed);
        s.data.store(new, Relaxed);
    }
    /// Permille of sampled slots used by this search.
    pub fn fill(&self) -> usize {
        let n = self.slots.len().min(1000);
        let age = self.age.load(Relaxed);
        let used = self.slots[..n]
            .iter()
            .map(|s| Entry::unpack(s.data.load(Relaxed)))
            .filter(|e| e.bound != Bound::None && e.age == age)
            .count();
        used * 1000 / n
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entries_survive_packing() {
        let t = Table::new(1);
        for (score, bound) in [(-31_000, Bound::Upper), (250, Bound::Exact), (0, Bound::Lower)] {
            t.put(99, Move(0x4321), score, 33, bound);
            let e = t.get(99).unwrap();
            assert_eq!((e.mv, e.score as i32, e.depth, e.bound), (Move(0x4321), score, 33, bound));
            assert!(t.get(98).is_none());
        }
    }
}
