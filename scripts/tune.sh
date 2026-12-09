#!/bin/sh
# Retunes the 41 learned search settings for the current network, by playing
# nudged settings against their opposites. Run after installing a new network.
#
#   scripts/tune.sh 40000               # game pairs; all cores by default
#
# Writes data/tuned.prune. Test it before installing it as nets/stardust.prune:
#   S=./target/release/stardust
#   $S versus --a $S --a-options PruningFile=$PWD/data/tuned.prune --b $S \
#     --movetime 50 --pairs 3000 --threads 8 --elo0 0 --elo1 5
set -e
cd "$(dirname "$0")/.."
PAIRS=${1:-40000}
THREADS=${THREADS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu)}
RUSTFLAGS="-C target-cpu=native" cargo build --release -q
mkdir -p data
./target/release/stardust learn-pruning --out data/tuned.prune --games "$PAIRS" --nodes 6000 \
  --threads "$THREADS" --seed "$(date +%s)"
