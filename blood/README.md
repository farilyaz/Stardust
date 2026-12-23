# Stardust in Blood

A one-thread port of the Rust engine to [Blood](https://github.com/anomalyco/blood) 0.0.19, to
compare the two languages. The Rust engine in `src/` stays the main one.

    cd blood
    blood build --opt 2 --lto full -o stardust
    STARDUST_NET=../nets/stardust.nnue ./stardust          # UCI
    STARDUST_NET=../nets/stardust.nnue ./stardust bench    # must print 694352 nodes, like Rust
    ./stardust perft                                       # 761234712 positions, like Rust

Left out: tablebases, more than one thread, MultiPV, pondering, `stop` during a search, Chess960,
training tools and StarWanderer. The FEN reader trusts its input more than the Rust one.

## Speed on an M2 Mac (23 December 2026)

Eight positions to depth 15, the same 9,459,281 nodes in both, seven alternating runs, start-up
subtracted, on a Mac that was also doing other work:

| | Rust | Blood |
|---|---|---|
| CPU cycles per node, median | 1842 | 1770 |
| CPU cycles per node, best | 1788 | 1730 |
| Instructions per node | 6198 | 7590 |

This compares two programs, not only two languages: the Blood port spells out its SIMD loops where
Rust leaves them to the compiler, and Rust prefetches the hash table, which Blood has no way to do.
With `--opt 2` alone, without `--lto full`, Blood's searches were slower than Rust's.

## Match against Rust

200 games at 5+0.05, one thread each, 32 MB hash: wins 33 draws 136 losses 31 for Blood,
+3.5 ± 27.7 Elo. No crashes, illegal moves or losses on time.
