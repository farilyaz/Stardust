#!/bin/sh
# Measures which way each of the 41 learned search settings should go for a network, by playing
# nudged settings against their exact opposites, and takes one careful step. Run it for every new
# network: settings learned with another one do not fit.
#
#   tools/tune.sh NETWORK HOURS       # all cores by default; THREADS=6 for fewer, NODES=20000 a move
#
# Files go to data/tune. Run it again to add games (each run takes other openings). The step is in
# data/tune/new.prune. Test that before it replaces nets/stardust.prune:
#   S=./target/release/stardust
#   $S versus --a $S --a-options EvalFile=NETWORK,PruningFile=data/tune/new.prune \
#     --b $S --b-options EvalFile=NETWORK --nodes 20000 --pairs 2600 --threads 8 --book books/level.txt
set -e
cd "$(dirname "$0")/.."
NET=$1 HOURS=$2
[ -f "$NET" ] && [ -n "$HOURS" ] || { sed -n 2,13p "$0"; exit 1; }
THREADS=${THREADS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu)}
RUSTFLAGS="${RUSTFLAGS:--C target-cpu=native}" cargo build --release -q
mkdir -p data/tune
SEED=$(date +%s)
./target/release/stardust pruning-slopes --net "$NET" --hours "$HOURS" --nodes "${NODES:-20000}" \
  --threads "$THREADS" --seed "$SEED" --nudge 2 --out "data/tune/slopes-$SEED.txt"
python3 tools/pruning_step.py nets/stardust.prune 2 0.5 data/tune/slopes-*.txt > data/tune/new.prune
