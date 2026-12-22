# AGENTS.md

A guide for AI agents (and new contributors) working on Stardust. Read it before changing anything.

## What this is

Stardust is a chess engine written from scratch in Rust by one author, released under the MIT license. It is playable at <https://stardustchess.online>.

**The goal:** a strong engine on the CCRL and CEGT rating lists, built on two learned models. Version 1.0.0 is released (GitHub Releases) and beats Stockfish's `UCI_Elo=3190` setting in long games; the next targets are a clearly higher rating and full-strength Stockfish.

**The stack (the project's research focus; keep all work on it):**
1. **Evaluator:** a 1024-wide NNUE (`src/nnue.rs`, `nets/stardust.nnue`). Train it further on Kaggle (`kaggle/train.ipynb`, warm start from the installed file) until it beats the archived 512 network, then keep growing it as data allows.
2. **Search-worthiness model, the move pruner: concluded (December 2026).** The experiments are over and the results are final for the papers; do not start new rounds. Stardust 1.0's hand-written pruning remains the engine. The code stays for reproducibility. `src/worth.rs`: It looks at the position after a candidate move and says **explore** or **prune**, nothing else: it does not score positions. Its own input layer (32 per side in the local gauge, 512 in the full model, updated incrementally; it starts as a copy of the evaluator's most important neurons) → 32 → 32 → 1 output, P(worth exploring). With `WorthMode=5` the search asks it about every move after the first at every non-root node (not when in check): a pruned move is not searched (never a check), an explored move is neither pruned nor reduced; the usual pruning still applies to the rest. `WorthMode=6` uses it *instead of* the move-count, futility, history and exchange pruning (late-move reductions remain).

   Labels: `gen-worth --decide 4`. Each self-play position (every 4th, not in check, |score| ≤ 1500) is searched to depth 16 (score V), then every legal move to depth 15 with a null window at V − 50 (`MOVE_MARGIN`; at most 4M nodes per move, else unlabelled). A move is *worth exploring* when it scores ≥ V − 50; about one move in eight is. Records hold the position after the move; byte 28 bit 1 = explore, bit 2 = capture, bit 4 = gives check; byte 31 = `0xE0 | depth`. `kaggle/train_worth.py` picks move labels first, writes a one-output model (`SDWORTH3` layout), and sets the prune threshold so at most `--dead-miss` of worth-exploring moves are pruned (`--grid` writes more versions). Rounds run on Kaggle (`kaggle/worth-round.ipynb`, `launch.py worth-round N`, `launch.py harvest SEED...`).

   **History: node-level verdicts (WorthMode 0–4, model `SDWORTH4`) failed and are kept only as a baseline.** They judged whole nodes (2–10 plies left, non-PV): worthy (no pruning) / dead (searched 1–2 plies shallower) / unsure, from the board plus depth, margin to alpha and evaluator error, on labels from `--decide 1`, `2` (harvested; biased: only ~5% of nodes are revisited, the stable ones) or `3` (probed in place). In `depth-check` every version did no better than random cuts (`--mode 3 --random N`) and worse than plain search one ply less, with unbiased labels, one cut per path (mode 1), late moves only (mode 2) or verified cuts (mode 4). See PAPER.md §6.3.

   **Two engines, never mixed (`src/variant.rs`):**
   - **Stardust** (`stardust`): **hand-written pruning only.** It never uses the learned move pruner. The dependable one for bullet and rating lists.
   - **StarWanderer** (`src/bin/starwanderer.rs`): **the learned move pruner only**, `nets/starwanderer.worth` built in with `WorthMode=6` by default: the hand-written move pruning (move count, futility, history, exchange) is off and the model alone decides which moves are searched.
   - Never describe StarWanderer as "Stardust's rules plus a model" (that is `WorthMode=5`, an experiment only), and never put the model into Stardust. Rounds test StarWanderer (mode 6) against Stardust. Keep Stardust independent of the experiment: nothing in the pruner work may change Stardust's search (bench 626277). When a round champion beats the current built-in pruner at 60+0.6, copy it to `nets/starwanderer.worth`. The current one is the local gauge trained on 107k labels, a placeholder.

   Tools: `stardust worth-eval` prints a position's probabilities; `stardust depth-check --worth M --mode N` measures nodes and agreement with a deeper search, with the one-ply-less reference; `stardust compare-nets` compares two evaluators; `scripts/worth-small.sh` trains a gauge model on one core. In Stardust it is loaded with UCI `WorthFile` and `WorthMode`; StarWanderer has one built in.

**Training data:** every position is scored by Stardust itself: self-play games, and Lichess human games searched by Stardust (`score-games`, `kaggle/games.ipynb`). From December 2026 the user chose to also train on **Leela Chess Zero's public training data with Leela's evaluations** (as Stockfish does), to reach billions of positions. Stockfish's evaluations and the Lichess evaluation database are still never used. The goal is a few billion positions for the 1024 network, which stays at 1024 until the data supports more. The "v6" Leela binpacks (Leela's scores; Stockfish searches were only used to drop about 9% of positions) are approved. **All training runs on Kaggle** (no other cloud): `python3 kaggle/launch.py nova HOURS ROUND` converts Leela months while the GPU trains (`scripts/nova-overnight.sh`, trainer `--watch`); round 2+ continues the previous round's network.

Older networks live in `nets/archive/` for comparison. Side experiments (root culling, probability depth, layer-stack networks, position volatility, the reduction controller, the old per-move ranker with hand-made features) were removed; don't revive them. The move pruner is a different design: it reads the position, learns from depth-16 move labels and never adds depth. Everything in the repository serves playing strength.

**Where it stands (December 2026), one thread each:**
- Against Stockfish `UCI_Elo=3190` at 60 s + 0.6 s: **+134 ± 59** (32 / 18 / 10). At 200 ms per move the same build scored −86 ± 49, and at 20 ms a misleading +83: Stockfish's Elo setting is calibrated at 60+0.6 and plays far below it in fast games, so never judge against it with fast games.
- Against full-strength Stockfish at 60+0.6: 0 wins, 3 draws, 7 losses (10 games).
- The installed 1024 network is still about 29 Elo behind the archived 512 in fast games.
- Search shape against full Stockfish (`STARDUST_SEARCH_LOG`): Stardust searches ~2× the nodes per second and ~2× the nodes per move, at the same median depth (17), but Stockfish's 90th-percentile depth is 26 against our 20. Its pruning and evaluation buy more depth per node. That gap is what the search-worthiness model targets.

## Repository map

| Path | What it holds |
|---|---|
| `src/board.rs`, `movegen.rs`, `attacks.rs`, `types.rs` | Bitboards, magic sliders, fully legal move generation, FEN, Zobrist hashing, SEE. Supports Chess960. |
| `src/eval.rs` | The `Evaluator` enum: `Nnue` (default) or `Classic` (hand-written). Every evaluation returns a **score and an uncertainty**. |
| `src/nnue.rs` | The network: (768 × king buckets → 1024) × 2 perspectives → 8 piece-count buckets × 2 outputs (score, uncertainty). Incrementally updated, with a per-thread refresh cache for king moves that change bucket. File format v3 stores the king-bucket layout; The built-in network uses 8 king buckets; v2 files (one bucket) still load. |
| `src/search.rs` | Iterative-deepening PVS: aspiration windows, null move, ProbCut, singular extensions, late-move reductions, quiet and capture history, four correction-history tables (pawn, each side's non-pawn pieces, last two moves), hindsight depth adjustment for reduced moves, the search-worthiness verdict, Lazy SMP threads, time management, pondering, Syzygy probing. The largest file. |
| `src/pruning.rs` | 41 learned weights that adjust the hand-written pruning and reduction rules. All zeros gives the plain rules. |
| `src/worth.rs` | The search-worthiness model (see the stack above): file format, inference on the accumulator, and `gen-worth` labelling. |
| `src/tt.rs` | Lock-free transposition table, with four slots per 64-byte bucket and XOR-checked entries, prefetched during `make_move`. |
| `src/syzygy.rs`, `fathom/`, `build.rs` | Syzygy tablebases through vendored Fathom (C, MIT), behind the `syzygy` Cargo feature, which is on by default. |
| `src/uci.rs` | UCI front end. Options: `Hash` (default 256 MB, as CCRL testers prefer), `Threads`, `MultiPV`, `Ponder`, `UCI_Chess960`, `EvalFile`, `PruningFile`, `WorthFile` (StarWanderer: unset is its built-in pruner, `none` turns it off), `WorthMode` (0–4 node-level, 5–6 move pruner; StarWanderer defaults to 5), `SyzygyPath`. |
| `src/selfplay.rs` | Engine-vs-engine games used for training data, `learn-pruning`, and the strength matches; `score-games` scores `fen\|result` lines (Lichess games) with Stardust's search. Self-play games end once the result is clear, or by tablebase with `--syzygy`. |
| `src/train.rs` | A CPU NNUE trainer with hand-written gradients (the real training is `kaggle/train_gpu.py`), plus `convert` for text → binary data. |
| `src/arena.rs` | UCI client and referee for matches against outside engines (the `versus` command and the website's Arena tab). `STARDUST_SEARCH_LOG=file` keeps each engine's last search report (depth, nodes) per move. |
| `src/server.rs`, `play.rs`, `game.rs`, `clock.rs` | The local web server, and engine calls shared by the server and the browser build. |
| `src/main.rs` | CLI subcommands. Any unknown command prints the full list. |
| `nets/` | Built-in models, compiled into the binary with `include_bytes!` and `include_str!`: `stardust.nnue`, `stardust.prune`. |
| `web/` | The static website (plain JS modules, no bundler). `web/stardust.wasm` is the browser engine (the rules and search, ~200 KB) and `web/stardust.nnue.gz` its network, loaded separately so the board works while it downloads; both **are committed**. |
| `wasm/` | A separate crate that builds `web/stardust.wasm` without the `syzygy` feature; `build.sh` also writes `web/stardust.nnue.gz`. |
| `ARCHITECTURE.md` | Nova, the SDNNUE05 evaluator: 16 king buckets, pairwise product, 16 output buckets, deep head with the uncertainty output; file format and phases (threat inputs next). The engine loads Nova and SDNNUE03 files alike. |
| `LEARNINGS.md` | What the top engines (Stockfish, Leela, Reckless, PlentyChess, Viridithas, Stormphrax and others) do: network sizes and inputs, training data, search techniques, what Stardust should adopt ranked by Elo per effort, and research directions for the paper. Read it before changing the evaluator or the search. |
| `scripts/`, `TRAINING.md` | `quick.sh`: the standard strength check (all cores, 60+0.6 by default, SPRT; `SF=3190` plays Stockfish's Elo setting). `tune.sh` retunes the 41 search settings. Training runs on Kaggle only (TRAINING.md). |
| `kaggle/` | Notebooks for free cloud compute, started with `launch.py` (`gen`, `games`, `worth`, `harvest`, `worth-round`, `worth-train`, `train`, `status`): `generate.ipynb` (self-play data), `games.ipynb` (Lichess human games scored by Stardust), `worth.ipynb`, `worth-round.ipynb` and `worth-train.ipynb` (search-worthiness labels, rounds and training), `train.ipynb` and `train_gpu.py` (the PyTorch trainer: king buckets with a shared factor, `--init` warm start, shuffled streaming for data larger than half the RAM). |
| `tests/`, `.github/` | `perft.rs` checks move generation against published counts; `search.rs` holds search sanity tests. CI (`ci.yml`) runs on every push and pull request: fmt, clippy, tests, the wasm build, and an engine job (perft, a UCI game on a clock, bench, Python and notebooks parse). Both jobs must pass before a pull request merges; main cannot be force-pushed or deleted. `release.yml` builds Windows, Linux (AVX2 and x86-64-v2) and macOS binaries and publishes on a `v*` tag. |
| `PAPER.md` | The working paper: the two-network architecture, and what was tried, what worked and what failed. |
| `data/` | Local scratch space (git-ignored): logs, training data, match scripts, and `limit.sh`. |

## Build, test, run

```bash
cargo build --release                 # target/release/stardust, a UCI engine
cargo test --release                  # unit, perft and search tests
cargo fmt                             # rustfmt.toml sets use_small_heuristics = "Max"
cargo run --release -- serve          # website with Arena at http://localhost:8080
./target/release/stardust bench       # fixed search benchmark
./wasm/build.sh                       # rebuild web/stardust.wasm and web/stardust.nnue.gz (needs: rustup target add wasm32-unknown-unknown)
```

## How to judge a change

Playing strength is the only measure that counts.

- **Measure with matches, long games first.** Strength at slow time controls is what the rating lists measure, so it comes first; fast games are only a screen.
  - `scripts/quick.sh [NET] [WORTH]` is the standard check: all cores, 60 s + 0.6 s, SPRT with wide bounds. `SF=3190` plays Stockfish's Elo setting, `MS=20` a fast screen.
  - `stardust match` compares settings or networks inside one binary; `stardust versus --a X --b Y` plays any two UCI programs (`--tc 60+0.6` or `--movetime`). Setting `--elo0` and `--elo1` equal plays every game instead of stopping early.
  - Both report Elo with a 95% margin computed per game pair (pentanomial: 1.96 standard errors of the mean pair score), and print the pair counts. Paired games are correlated, so the margin can be much narrower than a per-game (trinomial) one for the same wins, draws and losses. The website's arena scoreboard uses the per-game margin.
- **Openings come from the book.** `books/openings.txt` holds 50 well-known main lines (Ruy Lopez, Sicilians, French, Caro-Kann, Queen's Gambits, Indian defences, English, Réti and others), 8–10 plies each, all scoring between −0.1 and +0.8 pawns for White. Matches (`match`, `versus`, the live arena) and the learn-pruning tuner play them in turn, each pair with colours swapped; `--seed` sets where in the book a match starts. Until 2026-12-16 matches started from 8–9 random moves (rooks out early, rim knights, castling rights lost); results before then, including both full-Stockfish matches, come from those positions. Self-play data generation still uses random openings, for variety.
- **Other numbers don't prove anything.** Faster nodes per second, deeper reported depth, or a lower held-out training loss can all come with an Elo *loss*. Several pruning models with better held-out loss made the engine weaker. See PAPER.md.
- **Calibrating against Stockfish:** `UCI_LimitStrength=true,UCI_Elo=3190` at 60+0.6, never in fast games. Full strength is the next yardstick. Stockfish's Elo setting is rough; an anchored gauntlet against CCRL-rated engines is the citable number (issue #13).
- **Evaluations from Stardust or Leela only.** Leela's public training data may be used with its own evaluations; never Stockfish's evaluations (Stockfish is only an opponent). Lichess games are used only for their moves and results.
- **Only replace a model in `nets/` after a match win.** That covers the network, the search-worthiness model and the pruning weights. Keep the old file in git history.

## Constraints and preferences

- **No new dependencies.** Everything is written here. The only exceptions are Fathom (vendored C) and `cc`, which builds it. Ask before adding a crate.
- **Compute:** heavy work (data, labels, training) belongs on Kaggle, which is the only cloud in use (5 CPU notebooks at once, 30 GPU hours a week; `data/selfplay-keeper.sh` keeps the slots filled, search-worthiness labelling first). Strength tests may use all but one of the author's cores, with `nice`.
- **Git:** the author wants each finished change committed and pushed to `main` straight away (admins bypass the PR checks). Commit with explicit paths, never `git commit -a`. Website work sometimes happens on a separate branch (for example `website-dither`).
- **Releases:** binaries must embed the network, carry the version in the file name and UCI id, and include a Windows AVX2 exe; CCRL testers pick engines from release announcements on their forum, posted by the author.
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
| 1024-wide network vs the 512 (fast games) | −70 ± 32 early, −29 ± 27 after more training; still behind |
| Per-move search-worthiness ranker (hand-made features, local labels, added depth) | −149 and −130; reduce/skip only: −72 ± 29. Retired |
| Node-level search-worthiness verdicts (gauge model, 1M labels) | −45 ± 23 at 10+0.1; in depth checks no better than random cuts with any labels or cut rule. Retired in favour of the move pruner |
| Correction history (4 tables) | +2 ± 13 (1200 games), kept |
| Hindsight depth adjustment | +4 ± 13 (1200 games), kept |
| 1024 network vs Stockfish `UCI_Elo=3190`, 60+0.6 | **+134 ± 59** (60 games); −86 ± 49 at 200 ms |
| vs full-strength Stockfish, 60+0.6 | 0 / 3 / 7 (10 games) |
| Move pruner rounds 6 and 7 (mode 5, model on top of the rules) vs no model, 60+0.6 | −46 ± 66, −93 ± 68. Depth 13: 0.78× nodes, 0.95× time, but the depth-16 move in 30 of 40 vs 34 without; one ply less: 32 at 0.61× time |
| \|correction\|/2 added to the uncertainty in every margin (branch `corr-margins`) | −1.1 ± 11.4 (974 games, 60+0.6). Not merged |
| Continuation history at plies 4 and 6, half weight (branch `conthist-46`) | −1.1 ± 11.5 (976 games, 60+0.6). Not merged |
| Late-move reductions from the second move instead of the third (branch `lmr-second`) | +0.7 ± 9.0 (1,056 games, 60+0.6). Not merged |
| Good captures reduced too, by one ply less than quiets (branch `lmr-captures`) | +6.0 ± 10.0 (1,034 games), then **−8.0 ± 9.0** in a second match (1,092 games, +103 =861 −128, LLR −2.48). Together about −1: no gain. Not merged |
| Thinking time scaled by how much of the search went to the best move (branch `tm-effort`) | +8.5 ± 10.2 (1,026 games), then +5.6 ± 9.9 in a second match (996 games, +131 =750 −115). together +7.0 ± 7.6 over 2,022 games; a third match −2.7 ± 9.1 (1,014 games, +106 =794 −114). **All three: +3.8 ± 6.1 over 3,036 games**: at most a few Elo. Not merged |
| Thinking time scaled by the network's uncertainty at the root (branch `tm-unc`) | −6.9 ± 9.5 (1,060 games, 60+0.6). Not merged |
| Aspiration re-search one ply shallower after each fail-high (branch `asp-failhigh`; rook-up endgame reached depth 22 instead of 16) | −2.0 ± 9.4 (1,038 games, 60+0.6). Neutral: deeper in one endgame, no Elo. Not merged |
| LMR re-search a ply deeper/shallower by how far the reduced result beat alpha (branch `lmr-deeper`, bench −20%) | −4.0 ± 10.4 (1,054 games, 60+0.6). Not merged |
| One more ply of reduction when the node's earlier children failed high more than 3 times (branch `cutoff-count`, bench −19%) | **−20.0 ± 12.2** (712 games, 60+0.6, SPRT failed). Not merged |
| Quiescence stand-pat takes the stored search score when its bound is tighter (branch `qs-ttstand`, bench 648255) | **+0.3 ± 9.9** (1028 games, 60+0.6, +122 =785 −121, LLR −0.42). Neutral; not merged |
| In-game learning: a small per-game correction to the network's output, nudged towards deeper search scores (branch `adapt`, bench 803953) | **−2.4 ± 9.4** (1,014 games, 60+0.6, +119 =769 −126, LLR −1.06). No gain. Not merged |
| Search settings retuned on Kaggle for the round-2 network (40,000 nudged pairs at 6,000 nodes; quick 50 ms check +7.8 ± 14.6 before the 12 h limit; branch `v3-r2-tuned`, bench 516954) | **−12.5 ± 9.9** against the round-2 network with the current settings (60+0.6, LLR −2.95, SPRT failed). Gains at 6,000 nodes and 50 ms do not carry to long games. Not merged |
| Round-2 plain network (`v3-r2`, continues round 1 for 3 h on two more Leela months) against round 1 (`v3-r1`) | **+19.3 ± 10.5** (1,044 games, 60+0.6, +154 =794 −96, LLR 2.97, SPRT passed). Training still pays: round 1 was +106.9 against main, so round 2 is roughly +125 over main. Not merged yet: next is round 2 against main directly, then more rounds |
| Three changes queued 2026-12-21 at 60+0.6 against main (`c5d10b3`, bench 626277): `cut-negext` (TT move two plies shallower at expected cut nodes when not singular; bench 526344), `mat-scale` (score ×(234 + material)/312, 1× with all material to 0.75× bare; bench 574675), `ocb-draw` (score halved with opposite-coloured bishops and only pawns; bench 626274) | `mat-scale` +21.1 ± 11.0, LLR 2.99, SPRT passed: merged. `cut-negext` −8.1 ± 9.9 (+113 =784 −137, LLR −2.06) and `ocb-draw` +1.0 ± 8.3 (+102 =873 −99, LLR −0.42): neither passed before the 12 h limit, not merged |
| Round-2 network (`d69df72`) against main (`c5d10b3`) at 60+0.6 | +91.6 ± 25.5, LLR 2.95, SPRT passed. Second round and decisive: shipped together with `mat-scale` (bench 727646); combined check match (`4a3370d` against `c5d10b3`): +79.4 ± 23.3, LLR 2.97, SPRT passed. That is no higher than the network alone, so `mat-scale`, only tested on the old network, is being re-tested on the new one: main (`7147945c`) against main without it (`52e37c40`, branch `no-matscale`, bench 682361), running |
| Round 3, launched 2026-12-22: two 5 h GPU runs from round 2 (`stardust-v3-train-2`): plain `stardust-v3-train-3` and hard-example weighting `stardust-v3h-train-3` (`--hard 1.0`). Held-out Leela loss (start 0.00270): **plain 0.00256** after 17 epochs and 2.05B positions; hard-example 0.00267 at best. **The hard-example run is not a fair test:** its June download failed (1.60B positions, no June), and keep-best on the plain loss saved its epoch 2, five minutes in, so `v3-1024.nnue` there is nearly round 2. Its final weights are in `v3-1024.nnue.pt`. Both causes are fixed (downloads retry on every error; `--hard` keeps the latest epoch) | Plain round 3 (`089750a4`, branch `v3-r3`, bench 632009) against main (`bfbd5504`) at 60+0.6: running. No match for the hard-example network |
| Quiet history that knows whether the piece leaves or enters an attacked square, plus a pawn-structure history table, plus credit for the previous quiet move when the node fails low (branch `hist-plus`, `00f5f51a`, bench 774863, same speed) against main (`bfbd5504`) at 60+0.6 | Running |
| Positions once on the main line remembered in the hash table: one ply less late-move reduction and no reverse futility there (branch `tt-pv`, `ac797ca`, bench 768951, same speed) | Built and tested; waiting for a Kaggle slot |
| No blanket check extension (branch `no-checkext`, `1c36577b`, bench 493529): a side in check no longer gets an extra ply at every node. Tree to depth 16 over 14 game positions: 3.65M nodes against 4.96M (−26%) | Built and tested; waiting for a Kaggle slot |
| Upcoming repetition (branch `cycle`, `39b0f26f`, bench 514682): a side that can step back into a position from the current line has at least a draw. Checked exactly against the legal moves in random games. Tree to depth 16 over the same positions: 5.48M nodes against 4.96M (+11%), so the smaller bench is chance | Built and tested; waiting for a Kaggle slot |
| Uncertainty scale in the pruning margins, queued 2026-12-22 against main (`26b9ec4`, bench 727646). The round-2 network reports less uncertainty than the one the margins were tuned on (median 36 cp against 57 over 2,000 positions; its calibration is still good, Spearman 0.60 between uncertainty and error), so futility, reverse futility and razoring prune harder than tuned. `unc-x15` (×1.5, back to the old scale; bench 896810) and `unc-x07` (×0.7; bench 640488) | Running |
| Round-3 network (`v3-r3`, `089750a4`) vs Stockfish 19 `UCI_Elo=3190`, book, seed 2212, Mac, 1 thread, Syzygy | 60+0.6: **+4 =4 −0** (8 games; stopped early at the author's request, 2 short of the planned 10). 20+0.2: **+8 =2 −0** (10 games), but two of the wins were Stockfish time forfeits, one in a lost position (+4.7) and one in a level one (+0.2), so about 8.5/10 on the board |
| Round-3 network vs full-strength Stockfish 19, 20+0.2, same conditions | **+0 =7 −13** (20 games, −269 ± 90). As White +0 =7 −3, as Black +0 =0 −10. Median depth 17 vs 16, 2.2× Stockfish's nodes per second: equal depth, so the gap is evaluation and what gets pruned. Not comparable with the 60+0.6 rows below (faster clock, other openings) |
| Stardust 1.0 vs Stockfish `UCI_Elo=3190` from the book (lines 20–24), 60+0.6 | **+5 =4 −1** (10 games, about +147 ± 211); depth 25.2 vs 19.5 |
| Stardust 1.0 vs full-strength Stockfish from the book (lines 20–24), 60+0.6 | +0 =1 −9; median depth 20 vs 21, 90th percentile 24 vs 33 |
| Stardust 1.0 vs full-strength Stockfish from the 50-line book, 60+0.6 | **+0 =2 −18**; average depth 19.7 vs 24.8, 90th percentile 23 vs 29, selective depth 38.2 vs 36.2, 2.2× Stockfish's nodes per second. The random-opening result below flattered us |
| Stardust 1.0 vs full-strength Stockfish, 60+0.6, Syzygy, seed 1612 | **+1 =6 −13** (20 games): first win, as Black, ending in bishop and knight against a lone king (Stockfish saw mate in 14 against itself). Average depth 24.3 vs 34.7, selective depth 39.9 vs 36.7, 2.1× Stockfish's nodes per second |
| Nova round 1 vs full-strength Stockfish, same conditions | +0 =5 −15; average depth 19.5 vs 30.4, 1.36× Stockfish's speed. Nova beats the older networks head to head but loses about 5 plies to its slower evaluation |
| Nova round 1 (920M Leela positions, 8.5 h on a T4, warm start from the 1024's first layer) vs Stardust 1.0, 60+0.6 | **+24 =34 −16** in 74 games (about +38); held-out loss 0.00353; converted at score scale 550 (edge of the sweep), learning rate 0.0005. Nova evaluation is about 1.4× slower (295 vs 213 ns) |

**The lessons:** learning from game results (nudged settings played against their opposites) worked. Predicting individual pruning decisions, or each move's depth, did not: the per-move signal is too noisy and deepening blew up the tree. The node-level search-worthiness model did no better than random cuts (PAPER.md §6.3). The move pruner (a per-move explore-or-prune network labelled by depth-16 searches of every legal move) cut nodes but not time, and lost in games; the line is concluded. The current bet is the evaluator: the fast 1024 architecture trained on Leela data, plus ported search ideas. Stardust gains relative to its opponents as time grows, so long games are the measure.

## Open threads

The issue tracker on GitHub lists open work with what "done" means. The main threads:

- **Move pruner (StarWanderer): concluded, no new rounds.** For reference only: it was trained in rounds on Kaggle (`launch.py harvest`, `launch.py worth-round N`, move labels and `WorthMode=6`; rounds up to 7 used mode 5, the model on top of the rules); each round's `results.txt` has the depth check and the 60+0.6 results against the last champion and against no model. Locally, test a `.worth` with `stardust depth-check --worth model.worth --mode 6` first, then games at 60+0.6 with `WorthMode=6` against plain Stardust. Build it in only after it wins. Its first layer is cached by position hash; the pure inference cost is about 20% in endgames and close to nothing in middlegames.
- **Evaluator (Nova):** round 2 continues round 1 on all six Leela months, 1 in 4 (about 3B positions). Next: retune the 41 search settings for Nova, check its uncertainty output's calibration, then threat inputs (ARCHITECTURE.md phase 3). `stardust nnue-loss` does not read Nova files yet.
- **Where the depth gap is (measured 2026-12-19, `tools/depthnodes.py ENGINE 20 data/f8.txt`):** on 8 real positions Stockfish reaches depth 14/18/20 in 0.50M/1.76M/3.21M nodes, Stardust in 0.99M/3.48M/6.06M: a steady 1.9–2.0× at every depth, so our tree grows at the same rate as Stockfish's and our 2.2× speed cancels the factor. In games the median depth is nearly equal (19 vs 20 from book openings); the gap in *average* depth (19.7 vs 24.8) comes from simplified endgames where Stockfish reaches 30–245 plies. The main gap is therefore evaluation quality, then endgame search (our iteration cap is 100).
- **Narrower evaluator by neuron pruning (idea 23, started 2026-12-19):** over 1M positions (human games and self-play) no neuron of the 1024 network is dead, but activity is sparse: the median neuron is non-zero in 7.3% of positions, 378 in under 5%. Ranking neurons by expected |output contribution| and dropping the weakest (their mean folded into the biases, no fine-tuning) gives held-out loss 0.00400 (1024) → 0.00404 (960), 0.00409 (896), 0.00425 (768), 0.00468 (640), 0.00543 (512), with clearly higher nodes per second. Result at 60+0.6 against main: `prune-896` **failed SPRT, −23.0 ± 12.9 Elo over 620 games** (+51 =477 −92); the speed gain does not pay for the lost knowledge without fine-tuning. `prune-768`: −8.9 ± 9.9 over 1,060 games (+127 =779 −154, game limit reached, LLR −2.24): not stronger. Neither width is merged; fine-tuning a pruned net on Leela data is the only way left to test the idea. Tools: `tools/prune/neuron_use.py` (usage per neuron) and `tools/prune/prune_net.py` (writes pruned networks).
- **Where the search spends its nodes (2026-12-19, bench positions to depth 16, temporary counters):** 2.31M full-width nodes and 1.57M quiescence nodes (40%). Reverse futility ends 44% of full-width nodes; null move is tried at 145k and cuts 40% of those; razoring 95k; ProbCut 14k. 88% of beta cutoffs come from the first move. Of 1.11M reduced late moves only 1.1% beat alpha and are searched again; 47% of singular tests extend. The tree is already lean (with the 2× node factor and same growth rate as Stockfish above), so what remains are Stockfish-style details. Three branches, in 60+0.6 matches against main: `lmr-deeper` (the re-search after a reduced move beats alpha goes a ply deeper when it beat it by 40 + 2·depth, a ply shallower when by under 10; bench 498252), `cutoff-count` (one more ply of reduction when the node's earlier children failed high more than 3 times; bench 506435), `qs-ttstand` (quiescence stand-pat takes the stored search score when it is a tighter bound; bench 648255).
- **Is the uncertainty output calibrated? (2026-12-20, 1,967 `check.bin` positions, Leela scores):** yes, but mostly as a stand-in for the score's size. Round-2 plain network: mean |error| 25 / 38 / 66 / 292 cp by uncertainty quartile (rank correlation 0.60; the shipped network 0.58). But |eval| alone correlates 0.66 with the error, and uncertainty 0.74 with |eval|. Within fixed |eval| bands uncertainty still adds real information: 0.24 (|eval| < 50), 0.30 (50–150), 0.39 (150–400), 0.60 (> 400). So it can sharpen margins near balanced scores, where pruning decisions are made, but it is not a large untapped edge; the search already uses it in every margin.
- **In-game learning (branch `adapt`, started 2026-12-20; a new method, no GPU):** a second output layer on the network's 2,048 activations, trained during each game by the search itself. Every node searched 3+ plies deep whose result differs from its static score nudges the weights (normalised LMS); a 1/64 cp copy is read in the network's own output pass as a third output, so it costs almost nothing (bench speed equal to main; with learning off the search is identical to main). Unlike the hash-keyed correction tables, a lesson generalises to positions with similar activations. In bench the largest weights reach 1–2 cp. In a 60+0.6 match against main.
- **Transformer + search (started 2026-12-22, at the author's request: new methods, not more NNUE rounds).** Two designs:
  - *A transformer that corrects the fast network from high in the tree:* **weak, dropped as a first step.** Measured on 400,000 consecutive positions from 6,335 Leela games, round-3 network against the BT4 transformer's scores: the network's error at a quiet position explains 61% of its error variance 1 ply later, 30% at 4, 15% at 8, 9% at 12, 5% at 20. The search meets about 1,600 nodes a second with 12+ plies left, 4,000 with 10+. So even a perfect copy of BT4 there would remove only about a tenth of the error at the leaves (the game line stands in for the search tree here).
  - *A best-first tree over alpha-beta* (`src/search/hybrid.rs`, branch `tree-hybrid`, option `TreeNodes`): PUCT picks the line, a short alpha-beta search judges each new leaf. At 2,000 nodes a leaf it visits about 440 leaves a second, so a transformer giving policy and value there may take about 0.5 ms. The match without any transformer shows what the tree itself costs, which the transformer would have to win back: `tree-2000` (`c7eb2b21`) and `tree-10000` (`b00b6902`) against `v3-r3` (`089750a4`), waiting for Kaggle slots. Existence proof that a policy network and tree search work on a CPU: the Monty engine (AGPL: ideas only, no code).
- **Learned or hand-written pruning? (answered 2026-12-19 from our own results):** hand-written rules whose few settings are learned from game results, fed by learned signals (the network's uncertainty), beat a learned per-node or per-move decision. Every learned decider lost: per-move ranker −149/−130, node verdicts −45 and no better than random cuts, move pruner −46/−93. The reasons are structural: (1) the label (would a deeper search change the result?) depends on the bounds and the rest of the tree, so it is noisy and shifts once the model prunes; (2) the costs are lopsided: a wrong cut can lose a game, a wasted search costs a little time, and a classifier tuned on accuracy ignores that; (3) most of what our models learned was the margin to alpha, which the rules already use; (4) inference costs nodes. Stockfish works the same way: rules, with hundreds of settings tuned by game results (SPSA), and history tables as the online learning. So the learned part belongs in the settings (`selfplay::learn_pruning`, to be rerun for each new network) and in the inputs (uncertainty, correction), not in the decision.
- **Fast network on Leela data (v3, from 2026-12-19):** `launch.py v3 HOURS ROUND` trains the 1024 network in 3-hour chunks, each checked before the next. Chunk 1 (one month of Leela data, 1 in 4): held-out Leela loss 0.0085 → 0.0031; on `check.bin` 0.0214 → 0.0124; on our older self-play scores it rose 0.0040 → 0.0123, as expected when the target changes from our scores to Leela's. Net on branch `v3-r1`. At 60+0.6 against main it **passed SPRT at +106.9 ± 28.0 Elo over 242 games** (+90 =134 −18): one 3-hour chunk of Leela data is worth more than any search change so far. Not merged yet (it is chunk 1 of several); chunk 2 continues from it. A chunk's net is a checkpoint, never merged on one small win: the shipped net changes only after several chunks and a decisive long match.
- **Ideas tested 2026-12-19 (the user: test each idea, implement the ones worth anything):**
  - *Learned move ordering* (a policy from Leela's moves): **dropped after measuring.** The first move tried already causes 86–96% of beta cutoffs (bench positions; 89% at depth 1, 93–96% at depth 8–12), so at most about a tenth of cut nodes could gain.
  - *Uncertainty-steered pruning* (idea 30, half of it): **already in the engine.** Futility, reverse futility, razoring margins and the LMR formula all widen with the network's uncertainty.
  - *Thinking time by search effort* (branch `tm-effort`): stop sooner when the best move took nearly all the nodes, think longer when effort was spread. Queued for a 60+0.6 match.
  - *Thinking time by uncertainty* (idea 30, branch `tm-unc`): 0.85–1.3× the soft limit by the root's uncertainty (median 57 cp). Queued for a 60+0.6 match.
  - *Weight averaging* (idea 26): **in the trainer on main** (`--ema 0.9995`); each epoch the average or the last step, whichever scores better, is kept. It won 2 of 3 epochs in a local smoke test; first real use is v3 chunk 2.
  - *Threat inputs* (branch `threats`, SDNNUE06): one more 768-row table, shared by every king bucket, with a row for each piece *en prise*: attacked and undefended, or attacked by a cheaper piece; never kings. The engine and the trainer (`--threats`) compute the same set; with random threat weights they agree within 2 cp on all 2,000 test positions. A zero table gives identical search at 14% fewer nodes per second. (Every attacked piece cost 25%; en prise is sparser, about 0.6 pieces per position.) The A/B test: `stardust-v3-train-2` and `stardust-v3t-train-2` both continue chunk 1's network for 3 hours on the same months; they differ only in the threat table. Compare held-out loss, then a 60+0.6 match. **Round 2 results:** held-out Leela loss plain 0.00311 → 0.00299 (12 epochs), threats 0.00292 (9 epochs; the threat trainer is slower); on `check.bin` round 1 0.01243, plain round 2 0.01242, threats round 2 **0.01143** (8% lower). Branches `v3-r2` (bench 682361) and `v3t-r2` (bench 563013) played 60+0.6, threats against plain: **−11.6 ± 9.5 Elo, SPRT failed** (+98 =790 −132, 1,020 games). The 8% lower loss does not pay for 14% fewer nodes per second yet. The threats network stays on `v3t-r2`: making the threat update cheaper needs no new training, only a rematch of the same two networks.
  - *Data filtering* (idea 29): **already in place.** Leela's min-v2 files come filtered, and `binpack-text` drops positions in check and capture or promotion moves.
- **Data:** toward a billion positions from self-play and Stardust-scored Lichess games (issue #5).
- **Time management** for long games (issue #2).
- **Anchored rating** against CCRL-rated engines (issue #13) before announcing improvements.

## Ideas and propositions (not started)

Proposals only, recorded on 2026-12-16 at the author's request. **Do not implement any of these without the author's go-ahead.** The common thread: several tiny networks (about 128–256 neurons each) working together instead of one wide one. Accumulator updates cost in proportion to total width, so a team of tiny nets, of which only some are updated per move, can buy back depth.

| # | Idea | How it works | Speed | Why it might help |
|---|---|---|---|---|
| 1 | Phase specialists | One tiny net per kind of position (opening and middlegame, simplified middlegame, endgame), chosen by piece count; only the one in charge is evaluated and updated, refreshed when the phase changes | about 4–5× fewer updates than the 1024 | each net learns a narrower job; captures change the phase rarely along a line |
| 2 | Team by feature | Separate tiny nets for pieces, pawn structure and king safety (attacks on the king zone), outputs summed like classical terms | pawn net cached by pawn hash, nearly free | a learned version of the material / pawns / king-safety split |
| 3 | Disagreement as doubt | 2–3 tiny nets on the same inputs, trained apart; average them, use their spread as uncertainty in the margins | slower; use only where it decides search effort | deep-ensemble spread is a well-tested uncertainty estimate; compare with the uncertainty head and \|correction\| |
| 4 | Cascade | A tiny net everywhere; a second tiny net only near the search window or when the first is unsure | close to the tiny net's cost | spends evaluation effort only where it can change a decision |
| 5 | Gated mixture of experts | A very small gate net picks the top expert (or two) per position, instead of a fixed piece-count rule | close to one expert's cost if top-1 | lets the data decide the specialisation |
| 6 | Learned corrector | A tiny net trained on the main net's error (boosting), from material, pawns and king positions | cheap; can be cached | a learned form of correction history |
| 7 | Board-region nets with shared weights | One tiny net applied to each quadrant or king side, shared weights, outputs summed | small | weight sharing means more training signal per weight: data efficiency |
| 8 | Distil Nova into tiny nets | Use Nova as the teacher for the tiny nets | n/a (training only) | turns Nova's training into Elo without its slow head |
| 9 | Hard-example second net | Train net 2 mainly on positions net 1 gets most wrong (see issue #43), and add or route to it | as 4 or 5 | each net covers the other's blind spots |
| 10 | Endgame specialist for 8–12 pieces | A tiny net trained on positions near the tablebase range, with tablebase-derived labels where possible | as 1 | Syzygy covers 7 pieces and fewer; the step just above is where small engines misjudge |

First test, when the author asks for one: idea 1 (three 256-wide specialists on the Leela data) against the 1024 on held-out loss, nodes per second and depth on the same positions, then 60+0.6 games against Stardust 1.0.

### From other games

| # | Idea | Where it comes from | Chess version |
|---|---|---|---|
| 11 | N-tuple pattern tables | Logistello (Othello) and 2048 / Connect-4 programs: many small lookup tables, each indexed by the contents of a fixed group of squares, one set of tables per game stage | tables over pawn chains, king shelters and files, summed; a lookup is faster than any network and could be the "pieces team" of idea 2 |
| 12 | Learning from later positions (TD(λ)) | TD-Gammon (backgammon) | train each position towards the evaluation a few moves later in the game, mixed with the result, instead of the result alone |
| 13 | Auxiliary targets | KataGo (Go): ownership and final-score heads made training several times more data-efficient | predict which side controls each square, whether a pawn promotes, the material change over the next plies (issue #42) |
| 14 | Pessimistic leaf with several opponents | Pluribus (poker): leaves are valued against several continuation strategies, not one | score a quiet leaf as the minimum over two tiny nets (or the main net and a pessimistic one), at critical nodes only |
| 15 | Guaranteed structures | Hex programs' "virtual connections", proven before search | detect proven patterns (unstoppable passed pawn, known fortress, wrong-bishop draw) and return or clamp the score before searching |
| 16 | Exploiter training | AlphaStar's league (StarCraft): agents trained only to beat the main one | search for positions where our eval is most wrong (against a deeper search or Leela's score) and add them to training (issue #43) |
| 17 | Mate prover inside search | Shogi engines' df-pn mate search (issue #40) | a bounded proof-number probe at nodes with forcing moves |
| 18 | Solved data as the teacher | Chinook (checkers) endgame databases | train the endgame specialist on tablebase results (issue #44) |

### From large-model (LLM) work

| # | Idea | LLM origin | Chess version |
|---|---|---|---|
| 19 | Sparse mixture of experts with a balancing loss | MoE language models (top-1 or top-2 routing) | the gated team of idea 5, with a loss that keeps every expert in use |
| 20 | Speculative search | Speculative decoding: a small model drafts, the big one checks | a tiny net searches a few plies ahead to propose the best move and order moves; the main search verifies |
| 21 | Early exit | Mixture-of-depths and early-exit transformers | skip the hidden layers when the first output is already far outside the window |
| 22 | Very low-bit weights | BitNet-style 1.58-bit and int4 models; quantization-aware training | ternary or int4 first-layer weights: a smaller cache footprint and faster accumulator updates |
| 23 | Pruning dead neurons | Lottery-ticket and structured-pruning work | measure how often each of the 1024 neurons fires and drop the rarely used ones, then fine-tune: a narrower, faster net with the same loss |
| 24 | Low-rank adapters | LoRA | one shared base net plus a tiny low-rank adapter per phase: specialists at almost no extra size |
| 25 | Compute-optimal size | Chinchilla scaling laws; Jones (2021) on board games | a small sweep of widths against data size to pick the width our data can actually fill |
| 26 | Weight averaging | EMA, stochastic weight averaging, model soups | average the weights of the last epochs, or of runs started differently; free accuracy at no inference cost |
| 27 | Learning from comparisons | Preference learning (Bradley-Terry, as in RLHF reward models) | train on "after move A is better than after move B" pairs from searches, alongside scores |
| 28 | Self-supervised pretraining | BERT-style masked prediction | pretrain the first layer to predict hidden pieces in unlabelled positions, then fine-tune on scores: more data efficiency |
| 29 | Data quality over quantity | Filtering and deduplicating web data (issue #20) | drop duplicate, trivial and badly scored Leela positions before training |
| 30 | More thinking where it is hard | Test-time compute in reasoning models | spend extra time when the eval is uncertain or the best move keeps changing (issue #39) |

The ideas that would cost the least to test: 23 (drop rarely used neurons), 26 (weight averaging), 29 (data filtering) and 11 (pattern tables for pawns).
