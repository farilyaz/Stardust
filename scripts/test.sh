#!/bin/sh
# Is a new network stronger than the built-in one? Paired games at 50 ms a move,
# stopping when the SPRT decides (gain of at least 0 vs at least 5 Elo).
#
#   scripts/test.sh new.nnue            # all cores; THREADS=4 to limit
#
# Install a winner with: cp new.nnue nets/stardust.nnue
set -e
cd "$(dirname "$0")/.."
NEW=${1:?usage: scripts/test.sh NEW.nnue}
THREADS=${THREADS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu)}
RUSTFLAGS="-C target-cpu=native" cargo build --release -q
./target/release/stardust match --a-net "$NEW" --b-net nets/stardust.nnue \
  --movetime 50 --pairs 3000 --threads "$THREADS" --elo0 0 --elo1 5 --seed "$(date +%s)"
