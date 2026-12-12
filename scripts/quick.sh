#!/bin/sh
# Quick strength check of the stack on all cores: fast games, stopping as soon as
# the SPRT decides (wide bounds, so it settles in minutes, not hours).
#
#   scripts/quick.sh                          # installed net vs the archived 512
#   scripts/quick.sh new.nnue                 # a new evaluation network vs the 512
#   scripts/quick.sh new.nnue new.worth       # with a search-worthiness model
#   SF=3190 scripts/quick.sh new.nnue w.worth # against Stockfish at that Elo
#
# BASE=other.nnue picks another baseline; THREADS=4 limits the cores; MS=50
# changes the time per move (default 20, or 200 against Stockfish, whose Elo
# setting plays far below its rating in very fast games).
set -e
MS=${MS:-${SF:+200}}; MS=${MS:-20}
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
  --b "$B_BIN" --b-options "$B" --movetime "$MS" --pairs 2000 \
  --threads "$THREADS" --elo0 -10 --elo1 10 --seed "$(date +%s)"
