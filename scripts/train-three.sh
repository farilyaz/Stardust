#!/usr/bin/env bash
# Train the three architectures one after another on one rented GPU: Basic, Doubletake and
# Mentor, on the same positions and for the same hours. On a fresh Ubuntu machine with an
# NVIDIA card, a PyTorch image and 120 GB of disk:
#
#   curl -sSfL https://raw.githubusercontent.com/farilyaz/Stardust/lab/scripts/train-three.sh -o t.sh
#   PRICE=0.45 nohup bash t.sh > t.log 2>&1 &
#
# PRICE is dollars per hour, DOLLARS what each training may cost. Odd positions (stray*.bin
# from kaggle/stray.ipynb) go into $WORK/odd first; ODD_SHARE=0 trains without them.
# Safe to start again after a stop: finished parts are skipped, a training resumes.
# Networks end up in $WORK/out, and $WORK/result.txt has the summary. No keys are used.
main() {
set -u
PRICE=${PRICE:?dollars per hour, for example PRICE=0.45}
DOLLARS=${DOLLARS:-2.7}            # three of these, plus about an hour of preparation, is under 10
WORK=${WORK:-$HOME/three}
MONTHS=${MONTHS:-"jan feb mar apr may jun"}
KEEP=${KEEP:-6}                    # one position in this many: about 2 billion from six months
CONVERTERS=${CONVERTERS:-3}         # more would need over 120 GB for the downloads
ODD_SHARE=${ODD_SHARE:-0.1}
RUNS=${RUNS:-"basic doubletake mentor"}
MENTOR=${MENTOR:-0}                # its width; 0 picks the largest that sees MENTOR_MIN positions
MENTOR_MIN=${MENTOR_MIN:-600000000}
EPOCH=${EPOCH:-100000000}
BRANCH=${BRANCH:-lab}
HOURS=${HOURS:-$(python3 -c "print(round($DOLLARS / $PRICE, 2))")}
mkdir -p "$WORK/out" "$WORK/odd" && cd "$WORK" || exit 1
say() { echo "$(date -u +%H:%M) $*" | tee -a "$WORK/result.txt"; }
stop() { say "STOPPED: $*"; exit 1; }
SUDO=$([ "$(id -u)" = 0 ] || echo sudo)

say "$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo 'no NVIDIA card'), $(nproc) processors, $(df -Ph "$WORK" | awk 'NR==2 {print $4}') free; $HOURS h each at \$$PRICE an hour"
if [ ! -d Stardust ]; then
  $SUDO apt-get update -qq >/dev/null 2>&1
  $SUDO apt-get install -y -qq git curl build-essential python3-pip >/dev/null 2>&1
  command -v cargo >/dev/null || curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal -q >/dev/null 2>&1
  git clone -q --depth 1 -b "$BRANCH" https://github.com/farilyaz/Stardust || stop "no source"
fi
export PATH="$HOME/.cargo/bin:$PATH"
python3 -c "import torch, numpy" 2>/dev/null || pip install -q torch numpy || stop "PyTorch did not install"
cd Stardust || exit 1
export RUSTFLAGS="-C target-cpu=native"
cargo build --release -q && (cd tools/binpack-text && cargo build --release -q) || stop "Stardust did not build"

odd=$(ls "$WORK"/odd/*.bin 2>/dev/null | paste -sd, -)
extra=()
if [ "$ODD_SHARE" != 0 ]; then
  [ -n "$odd" ] || stop "no odd positions in $WORK/odd (or set ODD_SHARE=0)"
  extra=(--extra "$odd" --extra-share "$ODD_SHARE")
fi

# Every training must see the same positions, so all the data is made first.
if [ ! -e "$WORK/data-ready" ]; then
  say "preparing data"
  WORK="$WORK" MONTHS="$MONTHS" KEEP="$KEEP" CONVERTERS="$CONVERTERS" SCALE="${SCALE:-1000}" PREPARE=1 scripts/nova-overnight.sh
  [ "$(ls "$WORK"/shards/*.bin 2>/dev/null | wc -l)" -ge "${MIN_SHARDS:-60}" ] || stop "too little data; see $WORK/logs"
  touch "$WORK/data-ready"
fi
say "$(ls "$WORK"/shards/*.bin | wc -l) shards, $(du -ch "$WORK"/shards/*.bin | tail -1 | cut -f1)"

train() { # name, trainer options
  local name=$1; shift
  python3 kaggle/train_gpu.py --watch "$WORK/shards/*.bin" --epoch-positions "$EPOCH" --patience 1000 \
    ${extra[@]+"${extra[@]}"} --out "$WORK/out/$name" "$@" >> "$WORK/out/$name.log" 2>&1
}
# The transformer's batch and rate are its own, about 8 GB of GPU memory at any width;
# the other two share theirs.
mentor() { echo --arch mentor --hidden "$1" --batch "${MENTOR_BATCH:-$((1048576 / $1))}" --lr "${MENTOR_LR:-0.001}"; }

case " $RUNS " in *" mentor "*)
  [ -e "$WORK/mentor-width" ] && MENTOR=$(cat "$WORK/mentor-width")
  if [ "$MENTOR" = 0 ]; then
    MENTOR=128
    for w in 256 384; do
      rm -f "$WORK/out/speed-$w"*
      train "speed-$w" $(mentor $w) --hours "${SPEED_HOURS:-0.03}" || { say "mentor $w wide does not run"; break; }
      s=$(grep -oE "[0-9,]+ positions a second" "$WORK/out/speed-$w.log" | tail -1 | tr -dc 0-9)
      say "mentor $w wide: ${s:-0} positions a second"
      python3 -c "import sys; sys.exit(${s:-0} * 3600 * $HOURS < $MENTOR_MIN)" || break
      MENTOR=$w
    done
    rm -f "$WORK"/out/speed-*[0-9] "$WORK"/out/speed-*.pt
  fi
  echo "$MENTOR" > "$WORK/mentor-width"
  say "mentor will be $MENTOR wide";;
esac

for run in $RUNS; do
  [ -e "$WORK/out/$run.done" ] && continue
  case $run in
    basic) file=basic.nnue; opts="--hidden 1024 --init nets/stardust.nnue --lr ${LR:-0.0005} --batch ${BATCH:-16384}" ;;
    doubletake) file=doubletake.nnue; opts="--arch doubletake --hidden 1024 --init nets/doubletake.nnue --lr ${LR:-0.0005} --batch ${BATCH:-16384}" ;;
    mentor) file=mentor.weights; opts=$(mentor "$MENTOR") ;;
    *) stop "no such run: $run" ;;
  esac
  say "training $run for $HOURS h"
  train "$file" --hours "$HOURS" $opts || { say "$run FAILED: $(tail -1 "$WORK/out/$file.log")"; continue; }
  touch "$WORK/out/$run.done"
  say "$run: $(grep '^start' "$WORK/out/$file.log" | head -1); $(grep '^epoch.*best so far' "$WORK/out/$file.log" | tail -1)"
done
say "all done: copy $WORK/out, then DELETE this machine"
}
main < /dev/null
