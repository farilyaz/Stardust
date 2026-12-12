#!/bin/sh
# Strength check of the stack on all cores, stopping as soon as the SPRT decides
# (wide bounds). Games are slow by default, 60 seconds plus 0.6 a move, the time
# control Stockfish's Elo setting is calibrated at: long-game strength comes first.
#
#   scripts/quick.sh                          # installed net vs the archived 512
#   scripts/quick.sh new.nnue                 # a new evaluation network vs the 512
#   scripts/quick.sh new.nnue new.worth       # with a search-worthiness model
#   SF=3190 scripts/quick.sh new.nnue w.worth # against Stockfish at that Elo
#
# BASE=other.nnue picks another baseline; THREADS=4 limits the cores; TC=10+0.1
# changes the clock; MS=20 plays a fixed time per move instead, for a fast screen
# (never against Stockfish: its Elo setting plays far below 3190 in fast games).
set -e
if [ -n "$MS" ]; then LIMIT="--movetime $MS"; else LIMIT="--tc ${TC:-60+0.6}"; fi
cd "$(dirname "$0")/.."
NET=$(realpath "${1:-nets/stardust.nnue}")
WORTH=${2:+$(realpath "$2")}
BASE=$(realpath "${BASE:-nets/archive/stardust-512.nnue}")
THREADS=${THREADS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu)}
RUSTFLAGS="-C target-cpu=native" cargo build --release -q
A="Threads=1,EvalFile=$NET${WORTH:+,WorthFile=$WORTH}"
if [ -n "$SF" ]; then
  B_BIN=$(command -v stockfish); B="Threads=1,UCI_LimitStrength=true,UCI_Elo=$SF"
else
  B_BIN=./target/release/stardust; B="Threads=1,EvalFile=$BASE"
fi
echo "A: stardust $A"
echo "B: $B_BIN $B"
./target/release/stardust versus --a ./target/release/stardust --a-options "$A" \
  --b "$B_BIN" --b-options "$B" $LIMIT --pairs 2000 \
  --threads "$THREADS" --elo0 -10 --elo1 10 --seed "$(date +%s)"
