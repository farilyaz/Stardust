# AGENTS.md

A guide for AI agents (and new contributors) working on Stardust. Read it before changing anything.

## What this is

Stardust is a chess engine written from scratch in Rust by one author, released under the MIT license. It is playable at <https://stardustchess.online>.

**The goal:** beat Stockfish at `UCI_Elo=3190`, then enter the CCRL and CEGT rating lists.

**The stack (the project's research focus; keep all work on it):**
1. **Evaluator:** a 1024-wide NNUE (`src/nnue.rs`, `nets/stardust.nnue`). Train it further on Kaggle (`kaggle/train.ipynb`, warm start from the installed file) until it beats the archived 512 network, then keep growing it as data allows.
2. **Search-worthiness model:** `src/worth.rs`. A small head on the evaluator's accumulator answers one question per position: does a deliberately deep search find much more here than the static score (a hidden sacrifice or defence)? Labels from `gen-worth` (self-play positions searched to depth 16 from an empty table), trained by `kaggle/train_worth.py` on Kaggle (`kaggle/worth.ipynb`). It starts strict: it only vetoes pruning in positions it flags (UCI `WorthFile`), and is allowed to prune more as it improves. The older per-move ranker (`src/ranker.rs`) lost −130 to −149 Elo and is kept only for comparison.

Older networks live in `nets/archive/` for comparison. Side experiments (root culling, probability depth, layer-stack networks, position volatility) were removed; don't revive them.

**Where it stands (December 2026):** about 3150 on Stockfish's `UCI_Elo` scale, with one thread at 200 ms per move: −45 ± 39 against `UCI_Elo=3190` (100 games) with the king-bucket network, up from −108 ± 53 before it. Full-strength Stockfish is roughly 500–600 Elo stronger. Stardust searches about 3× more nodes per second than Stockfish, but its evaluation is weaker. Evaluation quality is the main gap, not speed.

## Repository map

| Path | What it holds |
|---|---|
| `src/board.rs`, `movegen.rs`, `attacks.rs`, `types.rs` | Bitboards, magic sliders, fully legal move generation, FEN, Zobrist hashing, SEE. Supports Chess960. |
| `src/eval.rs` | The `Evaluator` enum: `Nnue` (default) or `Classic` (hand-written). Every evaluation returns a **score and an uncertainty**. |
| `src/nnue.rs` | The network: (768 × king buckets → 1024) × 2 perspectives → 8 piece-count buckets × 2 outputs (score, uncertainty). Incrementally updated, with a per-thread refresh cache for king moves that change bucket. File format v3 stores the king-bucket layout; The built-in network uses 8 king buckets; v2 files (one bucket) still load. |
| `src/search.rs` | Iterative-deepening PVS: aspiration windows, null move, ProbCut, singular extensions, late-move reductions, quiet and capture history, Lazy SMP threads, time management, pondering, Syzygy probing. The largest file. |
| `src/pruning.rs` | 41 learned weights that adjust the hand-written pruning and reduction rules. All zeros gives the plain rules. |
| `src/controller.rs` | A tiny network that picks reductions. Experimental and **off by default**, because no version has beaten `pruning.rs`. |
| `src/worth.rs` | The search-worthiness model (see the stack above): file format, inference on the accumulator, and `gen-worth` labelling. |
| `src/ranker.rs` | The search-worthiness network, Stardust's second model. One tiny network (15 → 16 → 1) shared by every late move predicts whether the move is still worth searching (labels from searches two plies deeper, `gen-ranks`), then picks the cheapest choice: search deeper, reduce, or skip. Checks, evasions and winning captures are never reduced further. Ships built in once `nets/stardust.rank` exists (it must win a match first); UCI `RankerFile` loads another, `none` turns it off. Trained by `kaggle/ranker.ipynb` and `train_ranker.py`. |
| `src/tt.rs` | Lock-free transposition table, with four slots per 64-byte bucket and XOR-checked entries, prefetched during `make_move`. |
| `src/syzygy.rs`, `fathom/`, `build.rs` | Syzygy tablebases through vendored Fathom (C, MIT), behind the `syzygy` Cargo feature, which is on by default. |
| `src/uci.rs` | UCI front end. Options: `Hash`, `Threads`, `Ponder`, `UCI_Chess960`, `EvalFile`, `PruningFile`, `ControllerFile`, `SyzygyPath`. |
| `src/selfplay.rs` | Engine-vs-engine games used for training data, `learn-pruning`, and the strength matches. Self-play games end once the result is clear, or by tablebase with `--syzygy`. |
| `src/train.rs` | CPU trainers with hand-written gradients (NNUE and controller), plus `convert` for text → binary data. |
| `src/arena.rs` | UCI client and referee for matches against outside engines (the `versus` command and the website's Arena tab). |
| `src/server.rs`, `play.rs`, `game.rs`, `clock.rs` | The local web server, and engine calls shared by the server and the browser build. |
| `src/main.rs` | CLI subcommands. Any unknown command prints the full list. |
| `nets/` | Built-in models, compiled into the binary with `include_bytes!` and `include_str!`: `stardust.nnue`, `stardust.prune`, `stardust.ctrl`. |
| `web/` | The static website (plain JS modules, no bundler). `web/stardust.wasm` is the browser engine and **is committed**. |
| `wasm/` | A separate crate that builds `web/stardust.wasm` without the `syzygy` feature. |
| `scripts/`, `TRAINING.md` | One script per phase of a training generation (`gen.sh`, `train.sh`, `test.sh`, `tune.sh`) for rented machines, and the budget plan. |
| `kaggle/` | Notebooks for free cloud compute: `generate.ipynb` (self-play data), `train.ipynb` and `train_gpu.py` (the main PyTorch trainer: king buckets with a shared factor, `--init` warm start), and `lichess.ipynb` (trains on the Lichess evaluation database), `ranker.ipynb` (move ranker). The engine reads format v3 only. |
| `tests/` | `perft.rs` checks move generation against published counts; `search.rs` holds search sanity tests. |
| `PAPER.md` | A working paper on the learned-pruning research: what was tried, what worked, what failed. |
| `data/` | Local scratch space (git-ignored): logs, training data, match scripts, and `limit.sh`. |

## Build, test, run

```bash
cargo build --release                 # target/release/stardust, a UCI engine
cargo test --release                  # unit, perft and search tests
cargo fmt                             # rustfmt.toml sets use_small_heuristics = "Max"
cargo run --release -- serve          # website with Arena at http://localhost:8080
./target/release/stardust bench       # fixed search benchmark
./wasm/build.sh                       # rebuild web/stardust.wasm (needs: rustup target add wasm32-unknown-unknown)
```

## How to judge a change

Playing strength is the only measure that counts.

- **Measure with matches.** Use paired games at equal time with fixed openings, and report `Elo ± margin`:
  - `stardust match` compares settings or networks inside one binary (`--a-net`, `--b-net` and similar flags).
  - `stardust versus --a X --b Y` plays any two UCI programs.
  - Small changes need 600+ games at 50 ms per move. Setting `--elo0` and `--elo1` equal (for example both 0) plays every game instead of stopping early with SPRT.
- **Other numbers don't prove anything.** Faster nodes per second, deeper reported depth, or a lower held-out training loss can all come with an Elo *loss*. Several pruning models with better held-out loss made the engine weaker. See PAPER.md.
- **Calibrating against Stockfish:** play `stockfish` with `UCI_LimitStrength=true,UCI_Elo=3000` (and 3190) at 200 ms per move, 100 games each.
- **Never train on Stockfish.** No Stockfish games or evaluations go into training. Stockfish is only an opponent. The Lichess evaluation database is the one outside data source in use.
- **Only replace a model in `nets/` after a match win.** That covers the network, pruning weights and controller. Keep the old file in git history.

## Constraints and preferences

- **No new dependencies.** Everything is written here. The only exceptions are Fathom (vendored C) and `cc`, which builds it. Ask before adding a crate.
- **Keep the author's machine under 20% CPU.**
  - Run matches with `--threads 1`.
  - `data/limit.sh` pauses node-limited jobs (`gen-positions`, `gen-decisions`, `learn-pruning`, `train-nnue`, `train-controller`) to stay inside that budget.
  - Heavy training belongs on Kaggle.
- **Git:** the author wants each finished change committed and pushed to `main` straight away. Website work sometimes happens on a separate branch (for example `website-dither`).
- **Rebuilding `web/stardust.wasm` changes the live site** on its next deploy, so ask before doing it.
- **Adding a web file:** the local server embeds every web file with `include_str!` in `src/server.rs`. A new file needs a route there too, or `serve` returns 404 for it.
- **The browser build** has one thread and no tablebases. Code shared with it (`play.rs`, `clock.rs`) must stay WASM-safe: no threads, no file system, use `crate::clock::Instant`, not `std::time::Instant`.
- **Style:**
  - Short, plain module doc comments (`//!`) that explain *why*.
  - Small functions, no unnecessary abstraction.
  - Keep `cargo test` and `cargo fmt` clean.

## History: what worked and what didn't

| Change | Result |
|---|---|
| NNUE vs hand-written evaluation | +395 ± 67 |
| 512-neuron network vs 256 | +42 ± 21, then +24 ± 22 on fresh openings |
| Learned pruning (26 weights) vs hand-written rules | +43 ± 20 |
| 12 more learned settings | +91 ± 20 |
| 3 more (ProbCut, capture history) | +23 ± 18, +26 ± 17 |
| 4 threads vs 1 | +195 ± 50 |
| Bucketed TT, prefetch, one-pass network output, Syzygy | +18 ± 18 |
| Retraining the 41 pruning weights (two more rounds) | −6 ± 17, −4 ± 19 (plateaued) |
| Controller v1 (picks reductions) vs formula | about 0 to −11 |
| Controller v2: wider options, built on the learned weights | **−40 ± 17**. Its held-out cost was worse than the formula's. The code is in `git stash` on the author's `main` checkout. |
| Most aggressive learned skip model | −105 |
| 8 king buckets, warm-started from the 512 network, 85M positions (45M fresh Kaggle self-play), trained on a Kaggle T4 with keep-best | **+56 ± 19** (592 games, SPRT passed). A first try on 43M positions overfit after one epoch. |

**The lesson:** learning from game results (nudged settings played against their opposites) worked. Predicting individual pruning decisions did not, because the signal is too noisy. The next big gain is expected from a stronger network, through more self-play generations or Lichess data, not from pruning tweaks.

## Open threads

- **Lichess network:** `kaggle/lichess.ipynb` trains `stardust-lichess-1024.nnue` on Lichess evaluations. It has not been run yet. Test it against `nets/stardust.nnue` (600+ games) and install it only if it wins.
- **Live site:** it still runs an older `web/stardust.wasm`, without the bucketed TT and prefetch speed-ups.
- **Engine-list releases (CCRL and CEGT):** `.github/workflows/release.yml` builds Windows, Linux and macOS (AVX2 and fallback). Pushing tag `v1.0.0` publishes the release; do it after the stack beats `UCI_Elo=3190`.
- **Iterated self-play:** play the best network → train a new one → match it → keep the winner, repeated on Kaggle with `kaggle/launch.py`. Generation 1 gave +56. Kaggle's free CPU notebooks make about 11M positions each in 11.5 hours, so run several at once; data, not GPU time, is the limit (a round trains in under an hour before held-out loss stops improving).
- **Retune the pruning weights for the new network** (`scripts/tune.sh`); they were tuned on the old one.
- **From PAPER.md:** repeat the key matches at 1000 ms per move, and try targeted verification of the leading root move.
