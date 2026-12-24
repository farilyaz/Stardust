#!/usr/bin/env bash
# How much training a rented GPU gives for its price. About 30 minutes on a fresh
# Ubuntu machine with an NVIDIA card (pick a PyTorch image with the CUDA toolkit):
#
#   curl -sSfL https://raw.githubusercontent.com/farilyaz/Stardust/main/scripts/gpu-speed-test.sh | PRICE=0.45 bash
#
# PRICE is what the machine costs, in dollars per hour. Two measurements:
#   1. training Stardust's network: positions per second, against Kaggle's free T4
#   2. running a large Leela network, to score our own positions: positions per second
# Everything goes to $WORK/result.txt, printed at the end. No keys or accounts are used.
# Delete the machine afterwards: a stopped one may still cost money.
# In a function, so a piped script is read whole before anything runs.
main() {
set -u
PRICE=${PRICE:-0.45}
WORK=${WORK:-$HOME/speed-test}
POSITIONS=${POSITIONS:-20000000}   # training positions to convert
MEGABYTES=${MEGABYTES:-1500}       # how much of the Leela file to download
MINUTES=${MINUTES:-5}              # per training measurement
BRANCH=${BRANCH:-main}
LEELA=${LEELA:-1}                  # 0 skips the second measurement
T4=84000                           # positions per second on Kaggle's T4 (round 4: 100M in 1,190 s)
DATA=https://huggingface.co/datasets/xushawn/test80-bt4-relabel/resolve/main/test80-2024-02-feb-2tb7p.min-v2.v6.relabel-BT4-tf13tune-histfix.binpack
NET=https://storage.lczero.org/files/networks-contrib/big-transformers/BT4-1024x15x32h-swa-6147500.pb.gz
mkdir -p "$WORK" && cd "$WORK" || exit 1
say() { echo "$*" | tee -a "$WORK/result.txt"; }
stop() { say "STOPPED: $*"; exit 1; }
SUDO=$([ "$(id -u)" = 0 ] || echo sudo)
: > result.txt

say "$(date -u +%FT%TZ)  $(nproc) processors, $(free -g | awk '/Mem/ {print $2}') GB memory, $(df -h "$WORK" | awk 'NR==2 {print $4}') free"
say "$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || echo 'no NVIDIA card found')"

$SUDO apt-get update -qq >/dev/null 2>&1
$SUDO apt-get install -y -qq git curl build-essential python3-pip >/dev/null 2>&1
command -v cargo >/dev/null || curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal -q >/dev/null 2>&1
export PATH="$HOME/.cargo/bin:$PATH"
python3 -c "import torch, numpy" 2>/dev/null || pip install -q torch numpy || stop "PyTorch did not install"
[ -d Stardust ] || git clone -q --depth 1 -b "$BRANCH" https://github.com/farilyaz/Stardust || stop "no source"
(cd Stardust && cargo build --release -q && cd tools/binpack-text && cargo build --release -q) || stop "Stardust did not build"

start=$SECONDS
[ -s part.binpack ] || curl -sSfL --retry 5 -r 0-$((MEGABYTES * 1048576 - 1)) -o part.binpack "$DATA" || stop "download failed"
say "download: $((MEGABYTES / (SECONDS - start + 1))) MB per second"
start=$SECONDS
# The file is cut short, so the reader may complain at the end; what it printed is good.
Stardust/tools/binpack-text/target/release/binpack-text part.binpack --keep 4 --scale 1000 --limit "$POSITIONS" 2>/dev/null \
  | Stardust/target/release/stardust convert --data - --out train.bin >/dev/null
n=$(($(stat -c %s train.bin) / 32))
[ "$n" -gt 500000 ] || stop "only $n positions converted"
say "converting: $((n / (SECONDS - start + 1))) positions per second"

# The trainer prints how long each pass over the data took; the first also warms up.
measure() { # name, more trainer options
  local name=$1; shift
  rm -f "$name".nnue*
  python3 Stardust/kaggle/train_gpu.py --hidden 1024 --init Stardust/nets/stardust.nnue --data train.bin \
    --hours "$(python3 -c "print($MINUTES / 60)")" --patience 1000 --out "$name.nnue" "$@" > "$name.log" 2>&1 \
    || { say "$name: failed"; tail -5 "$name.log" | tee -a result.txt; return; }
  python3 - "$name" "$n" "$PRICE" "$T4" "$MINUTES" <<'PY' | tee -a result.txt
import re, sys
name, n, price, t4, minutes = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])
log = open(name + ".log").read()
times = [int(t) for t in re.findall(r"^epoch \d+: held-out.*?, (\d+) s", log, re.M)]
if len(times) < 3:
    sys.exit(print(f"{name}: too few passes to measure; raise MINUTES or lower POSITIONS") or 0)
times = times[1:-1]  # the last pass is cut off by the clock
speed = n * len(times) / max(sum(times), 1)
print(f"{name}: {speed:,.0f} positions per second, {speed / t4:.1f} times Kaggle's T4; "
      f"a billion positions take {1e9 / speed / 3600:.1f} h and cost ${1e9 / speed / 3600 * price:.2f}")
PY
}
measure batch-16k --batch 16384
measure batch-64k --batch 65536

if [ "$LEELA" = 1 ]; then
  say "Leela:"
  (
    set -e
    $SUDO apt-get install -y -qq ninja-build pkg-config zlib1g-dev libprotobuf-dev protobuf-compiler >/dev/null 2>&1
    pip install -q meson
    export PATH="$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
    command -v nvcc >/dev/null || { echo "no CUDA toolkit (nvcc) in this image"; exit 1; }
    [ -d lc0 ] || git clone -q --depth 1 -b release/0.33 --recurse-submodules https://github.com/LeelaChessZero/lc0
    cd lc0
    [ -x build/lc0 ] || { meson setup build --buildtype release -Dgtest=false -Dplain_cuda=true && ninja -C build lc0; }
    cd ..
    [ -s leela.pb.gz ] || curl -sSfL --retry 5 -o leela.pb.gz "$NET"
    lc0/build/lc0 backendbench --weights=leela.pb.gz --backend=cuda-fp16 --start-batch-size=64 --batch-step=64 --max-batch-size=512
  ) > leela.log 2>&1 && grep -iE "nps|batch" leela.log | tail -10 | tee -a result.txt \
    || { say "Leela part failed:"; tail -5 leela.log | tee -a result.txt; }
fi

echo; echo "===== result ====="; cat result.txt
echo "Now DELETE this machine (not just stop it)."
}
main < /dev/null
