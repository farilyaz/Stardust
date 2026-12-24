use stardust::{board::Board, movegen::perft, types::Rng};
use std::{hint::black_box, time::Instant};
#[allow(dead_code)]
extern "C" {
    fn c_update(t: *mut i16, f: *const i16, a: *const i16, s: *const i16, u: *const i16);
    fn c_sums(v: *const i16, a: *const i16, b: *const i16, o: *mut i32);
    #[cfg(target_arch = "aarch64")] fn asm_update(t: *mut i16, f: *const i16, a: *const i16, s: *const i16, u: *const i16);
    #[cfg(target_arch = "aarch64")] fn asm_sums(v: *const i16, a: *const i16, b: *const i16, o: *mut i32);
}
#[inline(never)]
fn rust_update(to: &mut [i16], from: &[i16], a: &[i16], s: &[i16], t: &[i16]) {
    let h = 1024;
    let (to, from, a, s, t) = (&mut to[..h], &from[..h], &a[..h], &s[..h], &t[..h]);
    for i in 0..h { to[i] = from[i].wrapping_add(a[i]).wrapping_sub(s[i]).wrapping_sub(t[i]); }
}
#[inline(never)]
fn rust_sums(v: &[i16; 256], a: &[i16; 256], b: &[i16; 256]) -> [i32; 2] {
    let mut s = [0i32; 2];
    for i in 0..256 {
        let x = v[i].clamp(0, 255);
        s[0] += x.wrapping_mul(a[i]) as i32 * x as i32;
        s[1] += x.wrapping_mul(b[i]) as i32 * x as i32;
    }
    s
}
fn best(mut f: impl FnMut()) -> f64 {
    (0..25).map(|_| { let t = Instant::now(); for _ in 0..20_000 { f() } t.elapsed().as_nanos() as f64 / 20_000.0 }).fold(1e9, f64::min)
}
fn main() {
    let f = [("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 5), ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 4), ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 6), ("r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", 4)];
    let (mut b, mut n) = (1e9f64, 0);
    for _ in 0..7 { let t = Instant::now(); n = f.iter().map(|(p, d)| perft(&Board::from_fen(p).unwrap(), *d)).sum::<u64>(); b = b.min(t.elapsed().as_secs_f64()); }
    println!("Rust perft {n} positions, {:.1} million a second", n as f64 / b / 1e6);
    let mut r = Rng(1);
    let mut v = |lo: i32, hi: i32| (0..1024).map(|_| (lo + r.below((hi - lo) as usize) as i32) as i16).collect::<Vec<_>>();
    let (from, a, s, t, w0, w1) = (v(-300, 600), v(-200, 200), v(-200, 200), v(-200, 200), v(-127, 128), v(-127, 128));
    let (mut x, mut y) = (vec![0i16; 1024], vec![0i16; 1024]);
    let p = |z: &Vec<i16>| black_box(z.as_ptr());
    println!("update (ns): Rust {:.1}", best(|| rust_update(black_box(&mut x), black_box(&from), black_box(&a), black_box(&s), black_box(&t))));
    println!("update (ns): C    {:.1}", best(|| unsafe { c_update(black_box(y.as_mut_ptr()), p(&from), p(&a), p(&s), p(&t)) }));
    assert_eq!(x, y);
    #[cfg(target_arch = "aarch64")] { y.fill(0); println!("update (ns): asm  {:.1}", best(|| unsafe { asm_update(black_box(y.as_mut_ptr()), p(&from), p(&a), p(&s), p(&t)) })); assert_eq!(x, y); }
    let c = |z: &Vec<i16>| -> [i16; 256] { z[..256].try_into().unwrap() };
    let (vv, a0, b0) = (c(&from), c(&w0), c(&w1)); let mut o = [0i32; 2]; let mut want = [0; 2];
    println!("sums   (ns): Rust {:.1}", best(|| want = rust_sums(black_box(&vv), black_box(&a0), black_box(&b0))));
    println!("sums   (ns): C    {:.1}", best(|| unsafe { c_sums(black_box(vv.as_ptr()), black_box(a0.as_ptr()), black_box(b0.as_ptr()), o.as_mut_ptr()) }));
    assert_eq!(o, want);
    #[cfg(target_arch = "aarch64")] { o = [0; 2]; println!("sums   (ns): asm  {:.1}", best(|| unsafe { asm_sums(black_box(vv.as_ptr()), black_box(a0.as_ptr()), black_box(b0.as_ptr()), o.as_mut_ptr()) })); assert_eq!(o, want); }
}
