#!/bin/bash
# Would Stardust be faster in C or assembly? The same move generator in C (perft.c), the two
# hottest network loops in C and ARM assembly, timed against the Rust ones; then whole
# engines, REFS, by nodes per second. Run from a checkout: lab/casm/run.sh REF...
set -u
here=$(cd "$(dirname "$0")" && pwd); cd "$here"; W=${W:-/tmp/casm}; mkdir -p $W
grep -m1 "model name" /proc/cpuinfo; echo "features: $(grep -m1 ^flags /proc/cpuinfo | tr ' ' '\n' | grep -E 'avx|vnni|bmi2' | tr '\n' ' ')"; cat /sys/kernel/mm/transparent_hugepage/enabled
export RUSTFLAGS="-C target-cpu=native"
cargo build --release -q; BIN=$here/target/release/casm
for cc in gcc clang; do command -v $cc >/dev/null && $cc -O3 -march=native -flto -w perft.c -o $W/perft-$cc; done
for i in 1 2 3; do for cc in gcc clang; do [ -x $W/perft-$cc ] && echo "$cc $($W/perft-$cc)"; done; $BIN; done
cd ../..
for ref in "$@"; do
  # REF:wide also lets the compiler use 512-bit registers in ordinary loops.
  case $ref in *:wide) export RUSTFLAGS="-C target-cpu=native -C target-feature=-prefer-256-bit" ;; *) export RUSTFLAGS="-C target-cpu=native" ;; esac
  git worktree add -f -q $W/$ref ${ref%:wide} && (cd $W/$ref && cargo test --release -q --lib nnue 2>&1 | grep "test result"; cargo build --release -q --bin stardust && cp target/release/stardust $W/engine-$ref && $W/engine-$ref bench | tail -1)
done
FEN="r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N2N2/PP2BPPP/R1BQ1RK1 w - - 0 9"
for hash in 16 256; do for i in $(seq ${ROUNDS:-9}); do for ref in "$@"; do
  nps=$( (printf "setoption name Hash value $hash\nposition fen $FEN\ngo movetime 8000\n"; sleep 8.6; echo quit) | $W/engine-$ref uci | grep -oE "nps [0-9]+" | tail -1 | cut -d' ' -f2)
  echo "$hash $ref $nps"; done; done; done > $W/nps.txt
python3 - $W/nps.txt "$@" <<'P'
import sys, statistics as s, collections
d = collections.defaultdict(list)
for l in open(sys.argv[1]):
    h, r, n = l.split(); d[h, r].append(int(n))
for h in ("16", "256"):
    base = s.median(d[h, sys.argv[2]])
    for r in sys.argv[2:]:
        m = s.median(d[h, r]); print(f"hash {h} {r}: median {m:,.0f} nodes a second, {100 * (m / base - 1):+.1f}% (range {min(d[h, r]):,} to {max(d[h, r]):,})")
P
