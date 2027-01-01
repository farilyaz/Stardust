#!/usr/bin/env bash
# One rented machine, two jobs: the processor plays the nudging games (tools/nudge/pod.sh), the card
# compares Muon with the present way of training (E18). Three small trainings of v5's design on the same
# positions: adam, muon, and adam with another seed, whose distance from the first is pure chance.
# END: when all must be finished, in seconds since 1970. Results in $W/result.txt and $W/out.
set -u
W=${W:-/workspace}; export PATH="$HOME/.cargo/bin:$PATH" RUSTFLAGS="-C target-cpu=native"
HERE=$(cd "$(dirname "$0")/../.." && pwd); cd "$HERE"
mkdir -p "$W/shards" "$W/out" "$W/checks"
say() { echo "$(date -u +%H:%M) $*" | tee -a "$W/result.txt"; }
cargo build --release -q && (cd tools/binpack-text && cargo build --release -q) || { say "no build"; exit 1; }
N=$(nproc); GAMES=${GAMES:-$((N > 8 ? N - 4 : N - 2))}
say "$N threads, $GAMES for games; $(nvidia-smi --query-gpu=name --format=csv,noheader)"
THREADS=$GAMES STAGE=${STAGE:-500} CHUNK=$((GAMES * 6)) CHECK=${CHECK:-200} LAST=${LAST:-9} PROOF=${PROOF:-1000} \
  UNTIL=$((END - ${PROOF_TIME:-1800})) W=$W/nudge setsid nohup sh tools/nudge/pod.sh > "$W/nudge.log" 2>&1 < /dev/null &
python3 -u tools/feed.py "$W/shards" --tools "$HERE" --held-out "$W/checks/test.bin" --keep 3 --window 1000 \
  --workers "${WORKERS:-4}" --stop-after "${SHARDS:-30}" > "$W/feed.log" 2>&1 || { say "no data: $(tail -1 "$W/feed.log")"; exit 1; }
say "data ready: $(tail -1 "$W/feed.log")"
python3 kaggle/pairs.py "$W/checks/test.bin" 2000 2>&1 | tail -1 | tee -a "$W/result.txt"
train() {  # name, positions, more options
  n=$1; p=$2; shift 2
  OMP_NUM_THREADS=2 python3 -u kaggle/train_gpu.py --arch nova --kings squares --hidden 1024 --l2 32 --l3 32 --lr 0.002 --batch 65536 \
    --watch "$W/shards/*.bin" --test "$W/checks/test.bin" --positions "$p" --epoch-positions "${EPOCH:-50000000}" --patience 100000 "$@" \
    --out "$W/out/$n.nnue" > "$W/out/$n.log" 2>&1 || say "$n ended early: $(tail -1 "$W/out/$n.log")"
  say "$n: $(grep '^epoch.*held-out loss' "$W/out/$n.log" | tail -1)"
}
# Ten million positions of each kind first: do both run, and how fast?
EPOCH=10000000 train try-muon 10000000 --muon; EPOCH=10000000 train try-adam 10000000
grep -q "Muon for" "$W/out/try-muon.log" || { say "Muon did not run"; exit 1; }
SPEED=$(grep -o '[0-9,]* positions a second' "$W/out/try-muon.log" | tail -1 | tr -d ', a-z')
LEFT=$((END - 300 - $(date +%s)))
P=$((SPEED * LEFT / 3 * 92 / 100)); [ $P -gt 1500000000 ] && P=1500000000
say "$SPEED positions a second, $LEFT seconds left: $P positions each"
train adam $P --seed 1; train muon $P --seed 1 --muon; train adam-2 $P --seed 2
say "trainings done"
