#!/bin/sh
# Builds web/stardust.wasm, which the static website runs in the browser.
# Needs: rustup target add wasm32-unknown-unknown
set -e
cd "$(dirname "$0")"
RUSTFLAGS="-C target-feature=+simd128 -C link-arg=-zstack-size=8388608 -C strip=symbols --remap-path-prefix=$HOME=" \
    cargo build --release --locked --target wasm32-unknown-unknown --target-dir ../target/wasm
cp ../target/wasm/wasm32-unknown-unknown/release/stardust_wasm.wasm ../web/stardust.wasm
