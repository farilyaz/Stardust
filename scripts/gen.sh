#!/bin/sh
# Self-play training data on a rented CPU machine (or any Linux or Mac box).
#
#   scripts/gen.sh 300000000            # positions wanted; all cores by default
#   THREADS=60 NET=new.nnue scripts/gen.sh 50000000
#
# Writes data/gen-<seed>.bin in parts of about 25 million positions, so an
# interrupted run keeps what it made; run it again with the same SEED to add
# more parts. Downloads the 3-5 piece WDL tablebases (about 400 MB) once, which
# end games early. NET picks the network that plays (default: the built-in one).
set -e
cd "$(dirname "$0")/.."
WANT=${1:?usage: scripts/gen.sh POSITIONS}
THREADS=${THREADS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu)}
SEED=${SEED:-$(date +%s)}
NODES=${NODES:-5000}
PER_GAME=85   # quiet positions a game keeps, measured at 5000 nodes
PART=${PART:-25000000}   # positions per file
PRICE=${PRICE:-0.004}   # dollars per vCPU-hour, for the running cost estimate
BEGAN=$(date +%s)

RUSTFLAGS="-C target-cpu=native" cargo build --release -q
TB=data/syzygy
mkdir -p data "$TB"
if [ "$(ls "$TB" | grep -c 'rtbw$')" -lt 140 ]; then
  echo "downloading tablebases"
  base=https://tablebase.lichess.ovh/tables/standard/3-4-5-wdl/
  for f in $(curl -sL "$base" | grep -o 'href="[^"]*\.rtbw"' | sed 's/href="//;s/"//' | sort -u); do
    [ -s "$TB/$f" ] || { curl -sfL --retry 3 -o "$TB/$f.part" "$base$f" && mv "$TB/$f.part" "$TB/$f"; }
  done
fi

made=0
part=0
while [ "$made" -lt "$WANT" ]; do
  part=$((part + 1))
  out=data/gen-$SEED-$part.bin
  left=$((WANT - made))
  [ "$left" -gt "$PART" ] && left=$PART
  if [ -s "$out" ]; then
    made=$((made + $(wc -c < "$out") / 32))
    continue
  fi
  start=$(date +%s)
  ./target/release/stardust gen-positions --out "$out" --games $((left / PER_GAME + 1)) \
    --nodes "$NODES" --threads "$THREADS" --seed "$SEED$part" --syzygy "$TB" ${NET:+--net "$NET"} 2>/dev/null
  n=$(($(wc -c < "$out") / 32))
  made=$((made + n))
  secs=$(($(date +%s) - start + 1))
  cost=$(awk "BEGIN { printf \"%.2f\", ($(date +%s) - $BEGAN) / 3600 * $THREADS * $PRICE }")
  echo "$out: $n positions in ${secs}s ($((n * 3600 / secs / THREADS)) per thread-hour); $made of $WANT; about \$$cost of CPU so far"
done
