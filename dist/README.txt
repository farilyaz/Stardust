Stardust VERSION
================

A UCI chess engine written from scratch in Rust, with a built-in NNUE
evaluator. Open source, MIT license (see LICENSE).

Homepage: https://github.com/farilyaz/Stardust
Play it online: https://stardustchess.online

Which file to use
-----------------
  windows-x86-64-avx2   any CPU with AVX2 (Intel Haswell / AMD Zen or newer): use this one
  windows-x86-64        older x86-64 CPUs (needs SSE4.2 and POPCNT)
  linux-x86-64-avx2     Linux, AVX2
  linux-x86-64          Linux, older CPUs
  linux-arm64           Linux on 64-bit ARM (Raspberry Pi 4/5, Graviton, ...)
  macos-arm64           Apple silicon Macs
  macos-x86-64          Intel Macs

Two engines come from the same code:
  stardust       hand-written pruning; fast, the one for bullet and rating lists
  starwanderer   the same engine with the learned move pruner built in
                 (experimental, currently weaker)
The per-platform archives (stardust-VERSION-<platform>.tar.gz or .zip) hold
both; the bare files and the windows/linux zips hold stardust only.

Each file is a single executable with the network built in: no other files
are needed. Load it in any UCI GUI (Arena, Cute Chess, Banksia, Fritz, ...).
Checksums for every file are in SHA256SUMS on the release page.

On Linux or macOS, one command installs both engines, built for your CPU:
  curl -fsSL https://raw.githubusercontent.com/farilyaz/Stardust/main/install.sh | sh

UCI options
-----------
  Hash          transposition table in MB, default 256 (1 to 65536)
  Threads       search threads, default 1 (up to 256)
  Ponder        think on the opponent's time, default off
  SyzygyPath    folder(s) with Syzygy tablebases, off by default
  UCI_Chess960  Fischer random chess
  EvalFile      another network file (optional; the built-in one is the default)

No opening book is built in. All time controls are supported: sudden death,
increments and repeating controls (moves to go).

Training data
-------------
The project uses Stardust self-play and Lichess games scored by Stardust.
For networks trained with public data from the Leela Chess Zero project
(ODbL 1.0), see the release notes for the specific network's data sources.
Thanks to the Leela Chess Zero project for making its training data available:
https://lczero.org/blog/2021/06/the-importance-of-open-data/

Stockfish's evaluations are not used in Stardust's training.
