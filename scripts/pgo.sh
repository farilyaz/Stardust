#!/bin/sh
# Builds Stardust with profile-guided optimisation: the compiler lays the code out
# for what a real search does. Same moves and bench, 2-5% more speed on an M-series Mac.
# Needs an llvm-profdata at least as new as rustc's LLVM (`rustc -vV`): set PROFDATA,
# or run `rustup component add llvm-tools`. The engine lands in target/pgo/release/stardust.
set -e
cd "$(dirname "$0")/.."
ROOT=$PWD SYSROOT=$(rustc --print sysroot) EXE=
if command -v cygpath > /dev/null; then # Windows: rustc wants D:/ paths, the shell /d/
  ROOT=$(cygpath -m "$PWD") SYSROOT=$(cygpath -u "$SYSROOT") EXE=.exe
fi
PROFDATA=${PROFDATA:-$(ls "$SYSROOT"/lib/rustlib/*/bin/llvm-profdata$EXE \
  /opt/homebrew/opt/llvm/bin/llvm-profdata /opt/homebrew/opt/llvm@*/bin/llvm-profdata 2>/dev/null | head -1)}
[ -x "$PROFDATA" ] || { echo "no llvm-profdata found; set PROFDATA" >&2; exit 1; }
DIR=$ROOT/target/pgo-data
rm -rf "$DIR" && mkdir -p "$DIR"
RUSTFLAGS="$RUSTFLAGS -Cprofile-generate=$DIR" CARGO_TARGET_DIR=target/pgo-gen \
  cargo build --release --locked -j "${JOBS:-1}" --bin stardust
before=$(target/pgo-gen/release/stardust$EXE bench | tail -1)
"$PROFDATA" merge -o "$DIR/merged.profdata" "$DIR"/*.profraw
RUSTFLAGS="$RUSTFLAGS -Cprofile-use=$DIR/merged.profdata" CARGO_TARGET_DIR=target/pgo \
  cargo build --release --locked -j "${JOBS:-1}" --bin stardust
after=$(target/pgo/release/stardust$EXE bench | tail -1)
echo "$after"
# The profile may change the speed only, never the search.
[ "${before%% *}" = "${after%% *}" ] || { echo "bench changed: $before, then $after" >&2; exit 1; }
