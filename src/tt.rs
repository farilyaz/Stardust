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
    /// Was this position ever on the main line, or next to it?
    pub main_line: bool,
    age: u8,
}

impl Entry {
    fn pack(self) -> u64 {
        self.mv.0 as u64
            | (self.score as u16 as u64) << 16
            | (self.depth as u64) << 32
            | (self.bound as u64) << 40
            | (self.main_line as u64) << 42
            | (self.age as u64) << 48
    }
    fn unpack(x: u64) -> Self {
        let bound = [Bound::None, Bound::Upper, Bound::Lower, Bound::Exact][(x >> 40 & 3) as usize];
        Entry {
            mv: Move(x as u16),
            score: (x >> 16) as i16,
            depth: (x >> 32) as u8,
            bound,
            main_line: x >> 42 & 1 != 0,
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

impl Slot {
    fn read(&self) -> (u64, Entry) {
        let data = self.data.load(Relaxed);
        (self.check.load(Relaxed) ^ data, Entry::unpack(data))
    }
}

/// Four slots filling one cache line, so a probe costs one memory access and a
/// new result can replace the least useful of four instead of whatever was there.
#[derive(Default)]
#[repr(align(64))]
struct Bucket([Slot; 4]);

pub struct Table {
    buckets: Vec<Bucket>,
    age: AtomicU8,
}

/// Asks the processor to fetch the cache line of `x` ahead of its use.
#[inline]
pub fn prefetch<T>(x: &T) {
    let _p = x as *const T;
    #[cfg(target_arch = "aarch64")]
    unsafe {
        std::arch::asm!("prfm pldl1keep, [{0}]", in(reg) _p, options(nostack, readonly, preserves_flags));
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
        _mm_prefetch(_p as *const i8, _MM_HINT_T0);
    }
}

/// An empty vector with room for `n`. On Linux a big one asks for 2 MB memory pages
/// before it is filled: with 4 KB pages, most reads of a large table must also look up
/// where its page is. Elsewhere, and if refused, it is an ordinary vector.
pub fn roomy<T>(n: usize) -> Vec<T> {
    let v = Vec::with_capacity(n);
    #[cfg(target_os = "linux")]
    {
        extern "C" {
            fn madvise(at: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
        }
        const HUGE: usize = 2 << 20;
        const MADV_HUGEPAGE: i32 = 14;
        let (from, bytes) = (v.as_ptr() as usize, n * std::mem::size_of::<T>());
        let (start, end) = (from.next_multiple_of(HUGE), (from + bytes) / HUGE * HUGE);
        if start < end {
            // SAFETY: whole pages inside the vector's own memory; the advice changes no contents.
            unsafe { madvise(start as *mut _, end - start, MADV_HUGEPAGE) };
        }
    }
    v
}

impl Table {
    pub fn new(megabytes: usize) -> Self {
        let wanted = (megabytes.max(1) * 1024 * 1024 / std::mem::size_of::<Bucket>()).max(1);
        // Largest power of two that fits.
        let size = 1usize << wanted.ilog2();
        let mut buckets = roomy(size);
        buckets.resize_with(size, Bucket::default);
        Table { buckets, age: AtomicU8::new(0) }
    }
    pub fn clear(&self) {
        for s in self.buckets.iter().flat_map(|b| &b.0) {
            s.check.store(0, Relaxed);
            s.data.store(0, Relaxed);
        }
        self.age.store(0, Relaxed);
    }
    pub fn new_search(&self) {
        self.age.fetch_add(1, Relaxed);
    }
    fn bucket(&self, key: u64) -> &Bucket {
        let i = key as usize & (self.buckets.len() - 1);
        // SAFETY: `new` makes the length a power of two, at least one, so `i` is below it.
        unsafe { self.buckets.get_unchecked(i) }
    }
    /// Starts loading the bucket for `key`, so a probe soon after finds it in cache.
    #[inline]
    pub fn prefetch(&self, key: u64) {
        prefetch(self.bucket(key));
    }
    pub fn get(&self, key: u64) -> Option<Entry> {
        // Unpacked only once the key fits: most probes find another position.
        self.bucket(key).0.iter().find_map(|s| {
            let data = s.data.load(Relaxed);
            (s.check.load(Relaxed) ^ data == key && data >> 40 & 3 != 0)
                .then(|| Entry::unpack(data))
        })
    }
    pub fn put(&self, key: u64, mv: Move, score: i32, depth: i32, bound: Bound) {
        self.put_line(key, mv, score, depth, bound, false);
    }
    /// `put`, saying whether the position is on the main line. Once it was, it stays marked.
    pub fn put_line(
        &self,
        key: u64,
        mv: Move,
        score: i32,
        depth: i32,
        bound: Bound,
        main_line: bool,
    ) {
        let (b, age) = (self.bucket(key), self.age.load(Relaxed));
        // The slot already holding this position, else the least useful one:
        // empty first, then entries from earlier searches, then the shallowest.
        let mut target = &b.0[0];
        let mut worst = i32::MAX;
        let mut same = false;
        for s in &b.0 {
            let (k, e) = s.read();
            if k == key && e.bound != Bound::None {
                (target, same) = (s, true);
                break;
            }
            let value = if e.bound == Bound::None {
                -1000
            } else {
                e.depth as i32 - if e.age == age { 0 } else { 256 }
            };
            if value < worst {
                (target, worst) = (s, value);
            }
        }
        let (_, e) = target.read();
        if same && e.age == age && bound != Bound::Exact && depth + 3 < e.depth as i32 {
            return;
        }
        let mv = if mv.is_none() && same { e.mv } else { mv };
        let main_line = main_line || same && e.main_line;
        let depth = depth.max(0) as u8;
        let new = Entry { mv, score: score as i16, depth, bound, main_line, age }.pack();
        target.check.store(key ^ new, Relaxed);
        target.data.store(new, Relaxed);
    }
    /// Permille of sampled slots used by this search.
    pub fn fill(&self) -> usize {
        let age = self.age.load(Relaxed);
        let slots = self.buckets.iter().take(250).flat_map(|b| &b.0);
        let (mut n, mut used) = (0, 0);
        for s in slots {
            let (_, e) = s.read();
            n += 1;
            used += (e.bound != Bound::None && e.age == age) as usize;
        }
        used * 1000 / n.max(1)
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

    #[test]
    fn buckets_keep_deep_entries() {
        let t = Table::new(1);
        let step = t.buckets.len() as u64; // keys that share a bucket
        t.put(5, Move(1), 10, 30, Bound::Exact);
        for i in 1..=8 {
            t.put(5 + i * step, Move(2), 0, 1, Bound::Lower);
        }
        assert_eq!(t.get(5).map(|e| e.depth), Some(30));
    }
}
