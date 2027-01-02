# AGENTS.md

A guide for AI agents and new contributors working on Stardust. Read it before changing anything.

## What this is

Stardust is a UCI chess engine written from scratch in Rust, released under the GNU GPL, version 3 (MIT up to 2.0.0). It also goes by **Starbreaker**, the name for its CCRL listing, because another engine there is already called Stardust. It is playable at <https://stardustchess.online>.

**The goal:** stand level with Stockfish at full strength, and rank high in every CCRL list. We submit to CCRL when Stardust is about top 20 in almost all settings.

**Where the work is (since 28 December 2026):**

- **v5 only.** The network with 150,210 inputs ([docs/NETWORK-5.md](docs/NETWORK-5.md)) finished training at 100 billion positions on 30 December. Its network file is over GitHub's 100 MB limit and is not in the repository: `STARDUST_NET=/path/to/v5.nnue cargo build --release` builds it in. No more work on versions 3 and 4.
- **`main`** has the code of v5 and the present search. Without `STARDUST_NET` a build has version 3's network inside.
- **The search stays as it is.** Work on it ended on 28 December by the author's decision.
- **StarWanderer**, the engine with a learned move pruner, is concluded and no longer in the code ([docs/archive/MOVE-PRUNER.md](docs/archive/MOVE-PRUNER.md)). Stardust's pruning is hand-written.
- **Data:** Leela Chess Zero's public positions with Leela's evaluations. Stockfish's evaluations and the Lichess evaluation database are never used for training or tuning.
- **Other engines are read for ideas only.** No code, tuned number, network or evaluation is copied from any of them, whatever their licence.

[docs/NOTES.md](docs/NOTES.md) has the present state and results, and is updated with every result, training, payment or decision.

## Repository map

| Path | What it holds |
|---|---|
| `src/board.rs`, `movegen.rs`, `attacks.rs`, `types.rs` | Bitboards, magic sliders, fully legal move generation, FEN, Zobrist hashing, SEE. Supports Chess960. |
| `src/eval.rs` | The `Evaluator` enum: `Nnue` (default) or `Classic` (hand-written). Every evaluation returns a **score and an uncertainty**. |
| `src/nnue.rs` | The network: (768 × king buckets → 1024) × 2 perspectives → 8 piece-count buckets × 2 outputs (score, uncertainty). Incrementally updated, with a per-thread refresh cache for king moves that change bucket. File format v3 stores the king-bucket layout; The built-in network uses 8 king buckets; v2 files (one bucket) still load. |
| `src/search.rs` | Iterative-deepening PVS: aspiration windows, null move, ProbCut, singular extensions, late-move reductions, quiet and capture history, four correction-history tables (pawn, each side's non-pawn pieces, last two moves), hindsight depth adjustment for reduced moves, Lazy SMP threads, time management, pondering, Syzygy probing. The largest file. |
| `src/knobs.rs` | Every setting of the newer search rules, with what it does. Option `Knobs`, variable `KNOBS`. `stardust mix` tests many at once; `src/audit.rs` (feature `audit`) counts how often each rule cuts wrongly. |
| `src/pruning.rs` | 41 learned weights that adjust the hand-written pruning and reduction rules. All zeros gives the plain rules. |
| `src/tt.rs` | Lock-free transposition table, with four slots per 64-byte bucket and XOR-checked entries, prefetched during `make_move`. |
| `src/syzygy.rs`, `fathom/`, `build.rs` | Syzygy tablebases through vendored Fathom (C, MIT), behind the `syzygy` Cargo feature, which is on by default. |
| `src/uci.rs` | UCI front end. Options: `Hash` (default 256 MB, as CCRL testers prefer), `Threads`, `MultiPV`, `Ponder`, `UCI_Chess960`, `EvalFile`, `PruningFile`, `Careful`, `SyzygyPath`. |
| `src/selfplay.rs` | Engine-vs-engine games used for training data, `pruning-slopes`, and the strength matches; `score-games` scores `fen\|result` lines (Lichess games) with Stardust's search. Self-play games end once the result is clear, or by tablebase with `--syzygy`. |
| `src/train.rs` | A CPU NNUE trainer with hand-written gradients (the real training is `kaggle/train_gpu.py`), plus `convert` for text → binary data. |
| `src/arena.rs` | UCI client and referee for matches against outside engines (the `versus` command and the website's Arena tab). `STARDUST_SEARCH_LOG=file` keeps each engine's last search report (depth, nodes) per move. |
| `src/server.rs`, `play.rs`, `game.rs`, `clock.rs` | The local web server, and engine calls shared by the server and the browser build. |
| `src/cli.rs` | The command line: one table, `COMMANDS`, that help, the option checks and shell completion read, and the small commands (`analyze`, `review`, `check`, `doctor`, ...). The research commands are in `src/main.rs`. |
| `src/tui/` | `stardust` or `stardust play`: a pixel-art board and a prompt in the terminal (macOS and Linux). `app.rs` has the game and the commands, `brain.rs` the engine on its own thread, `canvas.rs` draws the board, `shapes.rs` has the outlines of the pieces for any size, `pieces.txt` the small ones, drawn by hand for block characters, `term.rs` talks to the terminal (pictures for iTerm2, WezTerm, kitty and Ghostty; block characters elsewhere), `record.rs` holds games and PGN, `theme.rs` the boards, `train.rs` the puzzles. Settings and the last game are in `~/.local/state/stardust`. |
| `src/main.rs` | CLI subcommands. Any unknown command prints the full list. |
| `nets/` | Built-in models, compiled into the binary with `include_bytes!` and `include_str!`: `stardust.nnue`, `stardust.prune`. |
| `web/` | The static website (plain JS modules, no bundler). `web/stardust.wasm` is the browser engine (the rules and search, ~200 KB) and `web/stardust.nnue.gz` its network, loaded separately so the board works while it downloads; both **are committed**. |
| `wasm/` | A separate crate that builds `web/stardust.wasm` without the `syzygy` feature; `build.sh` also writes `web/stardust.nnue.gz`. |
| `tools/`, `docs/TRAINING.md` | `quick.sh`: the standard strength check (all cores, 60+0.6 by default, SPRT; `SF=3190` plays Stockfish's Elo setting). `tune.sh` retunes the 41 search settings for a network. Training runs on Kaggle only (TRAINING.md). |
| `kaggle/` | Notebooks for free cloud compute, started with `launch.py` (`gen`, `games`, `train`, `match`, `gauntlet`, `status`): `generate.ipynb` (self-play data), `games.ipynb` (Lichess human games scored by Stardust), `train.ipynb` and `train_gpu.py` (the PyTorch trainer: king buckets with a shared factor, `--init` warm start, shuffled streaming for data larger than half the RAM). |
| `tests/`, `.github/` | `perft.rs` checks move generation against published counts; `search.rs` holds search sanity tests. CI (`ci.yml`) runs on every push and pull request: fmt, clippy, tests, the wasm build, and an engine job (perft, a UCI game on a clock, bench, Python and notebooks parse). Both jobs must pass before a pull request merges; main cannot be force-pushed or deleted. `release.yml` builds Windows, Linux (AVX2 and x86-64-v2) and macOS binaries and publishes on a `v*` tag. |
| `docs/records/` | Kept match results, games against Stockfish (PGN and engine logs), move-quality reports and depth ladders, with an index. Add new ones here before deleting local copies. |
| `CHANGELOG.md`, `docs/SPENDING.md` | Every merged change with its measured gain, and every payment. **Update `CHANGELOG.md` in the same push as a merge, and `docs/SPENDING.md` before a payment (plan) and the same day after it (real cost and result).** Follow its rules for paid machines: it is the community's money |
| `data/` | Local scratch space (git-ignored): logs, training data, match scripts, and `limit.sh`. |
| `docs/` | Every note, indexed in [docs/README.md](docs/README.md). `PAPER.md` in the root is the paper. |

## Build, test, run

```bash
cargo build --release                 # target/release/stardust, a UCI engine
cargo build --profile quick           # seconds after a change; not for measuring
cargo test --release                  # unit, perft and search tests
cargo fmt                             # rustfmt.toml sets use_small_heuristics = "Max"
cargo run --release -- serve          # website with Arena at http://localhost:8080
./target/release/stardust bench       # fixed search benchmark
./wasm/build.sh                       # rebuild web/stardust.wasm and web/stardust.nnue.gz (needs: rustup target add wasm32-unknown-unknown)
```

## How to judge a change

Playing strength is the only measure that counts.

- **Measure with matches, long games first.** Strength at slow time controls is what the rating lists measure, so it comes first; fast games are only a screen.
  - `tools/quick.sh [NET]` is the standard check: all cores, 60 s + 0.6 s, SPRT with wide bounds. `SF=3190` plays Stockfish's Elo setting, `MS=20` a fast screen.
  - `stardust match` compares settings or networks inside one binary; `stardust versus --a X --b Y` plays any two UCI programs (`--tc 60+0.6` or `--movetime`). Setting `--elo0` and `--elo1` equal plays every game instead of stopping early.
  - Both report Elo with a 95% margin computed per game pair (pentanomial: 1.96 standard errors of the mean pair score), and print the pair counts. Paired games are correlated, so the margin can be much narrower than a per-game (trinomial) one for the same wins, draws and losses. The website's arena scoreboard uses the per-game margin.
- **Matches follow CCRL's conditions (since 2026-12-28).** `books/level.txt`, `--tc 40/60` (final check at CCRL's own `40/900`), 256 MB of hash, tables for up to five pieces, the AVX2 build, one core left free. `launch.py match`, `launch.py stockfish` and `tools/quick.sh` do this by default. Results before that date used 60+0.6 with 64 or 128 MB and either the 50-line book or the lopsided `varied.txt`: never mix the two in one comparison.
- **Openings come from the book.** `books/openings.txt` holds 50 well-known main lines (Ruy Lopez, Sicilians, French, Caro-Kann, Queen's Gambits, Indian defences, English, Réti and others), 8–10 plies each, all scoring between −0.1 and +0.8 pawns for White. Matches (`match`, `versus`, the live arena) and the learn-pruning tuner play them in turn, each pair with colours swapped; `--seed` sets where in the book a match starts. Until 2026-12-16 matches started from 8–9 random moves (rooks out early, rim knights, castling rights lost); results before then, including both full-Stockfish matches, come from those positions. Self-play data generation still uses random openings, for variety.
- **Other numbers don't prove anything.** Faster nodes per second, deeper reported depth, or a lower held-out training loss can all come with an Elo *loss*. Several pruning models with better held-out loss made the engine weaker. See PAPER.md.
- **Calibrating against Stockfish:** `UCI_LimitStrength=true,UCI_Elo=3190` at 60+0.6, never in fast games. Full strength is the next yardstick. Stockfish's Elo setting is rough; an anchored gauntlet against CCRL-rated engines is the citable number (issue #13).
- **Evaluations from Stardust or Leela only.** Leela's public training data may be used with its own evaluations; never Stockfish's evaluations (Stockfish is only an opponent). Lichess games are used only for their moves and results.
- **Only replace a model in `nets/` after a match win.** That covers the network and the pruning weights. Keep the old file in git history.

## Constraints and preferences

- **No new dependencies.** Everything is written here. The only exceptions are Fathom (vendored C) and `cc`, which builds it. Ask before adding a crate.
- **Compute:** heavy work (data, labels, training) belongs on Kaggle, which is the only cloud in use (5 CPU notebooks at once, 30 GPU hours a week; `data/selfplay-keeper.sh` keeps the slots filled). Strength tests may use all but one of the author's cores, with `nice`.
- **Git:** the author wants each finished change committed and pushed to `main` straight away (admins bypass the PR checks). Commit with explicit paths, never `git commit -a`. Website work sometimes happens on a separate branch (for example `website-dither`).
- **Releases:** binaries must embed the network, carry the version in the file name and UCI id, and include a Windows AVX2 exe; CCRL testers pick engines from release announcements on their forum, posted by the author.
- **Rebuilding `web/stardust.wasm` changes the live site** on its next deploy, so ask before doing it.
- **Adding a web file:** the local server embeds every web file with `include_str!` in `src/server.rs`. A new file needs a route there too, or `serve` returns 404 for it.
- **The browser build** has one thread and no tablebases. Code shared with it (`play.rs`, `clock.rs`) must stay WASM-safe: no threads, no file system, use `crate::clock::Instant`, not `std::time::Instant`.
- **Style:**
  - Short, plain module doc comments (`//!`) that explain *why*.
  - Small functions, no unnecessary abstraction.
  - Keep `cargo test` and `cargo fmt` clean.

## History

What worked and what did not, test by test: [docs/HISTORY.md](docs/HISTORY.md). Look there before trying an idea again.
