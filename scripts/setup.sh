#!/bin/sh
# Prepares a fresh Linux box (Ubuntu or Debian) for training: build tools and
# Rust always, and Python with PyTorch when the box has an NVIDIA GPU.
#
#   git clone https://github.com/farilyaz/Stardust && cd Stardust && sh scripts/setup.sh
set -e
cd "$(dirname "$0")/.."
SUDO=$(command -v sudo >/dev/null && [ "$(id -u)" != 0 ] && echo sudo || true)
if command -v apt-get >/dev/null; then
  $SUDO apt-get update -qq
  $SUDO apt-get install -y -qq build-essential curl git python3-venv >/dev/null
fi
if ! command -v cargo >/dev/null && [ ! -x "$HOME/.cargo/bin/cargo" ]; then
  curl -sSf https://sh.rustup.rs | sh -s -- -y -q --profile minimal
fi
[ -f "$HOME/.cargo/env" ] && . "$HOME/.cargo/env"
RUSTFLAGS="-C target-cpu=native" cargo build --release -q
echo "built target/release/stardust"
if command -v nvidia-smi >/dev/null; then
  python3 -m venv .venv
  .venv/bin/pip install -q --upgrade pip
  .venv/bin/pip install -q torch numpy
  .venv/bin/python -c "import torch; print('PyTorch', torch.__version__, 'GPU:', torch.cuda.get_device_name(0))"
fi
echo "vCPUs: $(nproc)  memory: $(free -g 2>/dev/null | awk '/Mem/ {print $2 " GiB"}')"
