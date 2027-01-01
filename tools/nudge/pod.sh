#!/bin/sh
# On a rented Linux machine: builds the engine, checks it against the known count, and runs.
#   THREADS=16 STAGE=700 CHUNK=160 CHECK=400 LAST=4 PROOF=1000 UNTIL=... sh tools/nudge/pod.sh
set -e
W=${W:-/workspace/nudge}
mkdir -p "$W"
cd "$(dirname "$0")/../.."
RUSTFLAGS="-C target-cpu=native" cargo build --release -q
cp target/release/stardust "$W/engine"
cp tools/nudge/run.py books/varied.txt "$W/"
cp books/natural.txt "$W/fresh.txt"
N=$W/v5.nnue
[ -e "$N" ] || { curl -fsSL -o "$N.part" https://github.com/farilyaz/Stardust/releases/download/starbreaker-5.0/starbreaker-5.nnue; mv "$N.part" "$N"; }
echo "db77279306c5562bebc7fc1cdc8e1ce3012b2754d340c86ec551beb0fb3a0934  $N" | sha256sum -c
"$W/engine" bench --net "$N" | tee "$W/bench.txt"
grep -q "^211556 nodes" "$W/bench.txt"
exec python3 "$W/run.py" "$N"
