#!/bin/sh
# Strength check of the stack on all cores, stopping as soon as the SPRT decides
# (wide bounds). Games are slow by default and like CCRL's: 40 moves
# a minute, repeating, from level openings, 256 MB of hash. TC=40/900 is its real clock.
#
#   tools/quick.sh                          # this build against itself (a sanity check)
#   tools/quick.sh new.nnue                 # a new evaluation network vs the installed one
#   SF=3190 tools/quick.sh new.nnue         # against Stockfish at that Elo
#
# BASE=other.nnue picks another baseline; THREADS=4 limits the cores; TC=10+0.1
# changes the clock; MS=20 plays a fixed time per move instead, for a fast screen
# (never against Stockfish: its Elo setting plays far below 3190 in fast games).
set -e
if [ -n "$MS" ]; then LIMIT="--movetime $MS"; else LIMIT="--tc ${TC:-40/60}"; fi
cd "$(dirname "$0")/.."
NET=$(realpath "${1:-nets/stardust.nnue}")
BASE=$(realpath "${BASE:-nets/stardust.nnue}")
THREADS=${THREADS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu)}
RUSTFLAGS="${RUSTFLAGS:--C target-cpu=native}" cargo build --release -q
A="Threads=1,Hash=256,EvalFile=$NET"
if [ -n "$SF" ]; then
  B_BIN=$(command -v stockfish); B="Threads=1,Hash=256,UCI_LimitStrength=true,UCI_Elo=$SF"
else
  B_BIN=./target/release/stardust; B="Threads=1,Hash=256,EvalFile=$BASE"
fi
echo "A: stardust $A"
echo "B: $B_BIN $B"
./target/release/stardust versus --a ./target/release/stardust --a-options "$A" \
  --b "$B_BIN" --b-options "$B" $LIMIT --pairs 2000 --book books/level.txt \
  --threads "$THREADS" --elo0 -10 --elo1 10 --seed "$(date +%s)"
