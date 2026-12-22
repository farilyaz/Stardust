#!/bin/sh
# Builds Stardust with profile-guided optimisation: the compiler lays the code out
# for what a real search does. Same moves and bench, 3-5% more speed on an M-series Mac.
# Needs an llvm-profdata at least as new as rustc's LLVM (`rustc -vV`): set PROFDATA,
# or install rustup's llvm-tools. The engine lands in target/pgo/release/stardust.
set -e
cd "$(dirname "$0")/.."
PROFDATA=${PROFDATA:-$(ls "$(rustc --print sysroot)"/lib/rustlib/*/bin/llvm-profdata \
  /opt/homebrew/opt/llvm/bin/llvm-profdata /opt/homebrew/opt/llvm@*/bin/llvm-profdata 2>/dev/null | head -1)}
[ -x "$PROFDATA" ] || { echo "no llvm-profdata found; set PROFDATA" >&2; exit 1; }
DIR=$PWD/target/pgo-data
rm -rf "$DIR" && mkdir -p "$DIR"
RUSTFLAGS="$RUSTFLAGS -Cprofile-generate=$DIR" CARGO_TARGET_DIR=target/pgo-gen \
  cargo build --release -j "${JOBS:-1}" --bin stardust
target/pgo-gen/release/stardust bench
"$PROFDATA" merge -o "$DIR/merged.profdata" "$DIR"/*.profraw
RUSTFLAGS="$RUSTFLAGS -Cprofile-use=$DIR/merged.profdata" CARGO_TARGET_DIR=target/pgo \
  cargo build --release -j "${JOBS:-1}" --bin stardust
target/pgo/release/stardust bench
