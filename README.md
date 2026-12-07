<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/stardust-logo-white.png">
    <img src="assets/stardust-logo-black.png" alt="Stardust's logo, a spiral galaxy" width="200">
  </picture>
</p>

<h1 align="center">Stardust</h1>

<p align="center">A chess engine built from first principles, aiming for the top of the rating lists.</p>

<p align="center"><b><a href="https://stardust-rust.vercel.app">Play it in your browser</a></b></p>

---

Stardust is designed, written and tuned by one person, in Rust with no libraries: move generation, search, neural network, training and website. The long-term target is to compete with Stockfish, Reckless and Leela Chess Zero. It isn't there yet. [Measured results](#strength) are below.

## Latest

- **Neural network evaluation,** trained only on Stardust's own games and built in: +360 ± 50 Elo over the hand-written evaluation. The current network has 512 neurons per side, trained on a free Kaggle GPU, and beat the 256-neuron one by +42 ± 21 and +24 ± 22.
- **Plays in the browser.** The engine compiles to WebAssembly and runs on the visitor's computer.
- **Arena:** live matches against Stockfish and other engines on your computer.
- **Multi-threaded search:** 4 threads gain +195 ± 50 Elo over 1.
- **Learned search settings,** trained on the results of 110,000 of its own games and built in. The first 26 gained +43 ± 20 Elo over the hand-written settings at equal time; twelve more gained a further +91 ± 20, and three more (ProbCut and capture-history weighting) another +23 ± 18 and +26 ± 17.
- **New website:** game review with accuracy and move grades, side lines, premoves, time controls and board themes.

## Play

Online at [stardust-rust.vercel.app](https://stardust-rust.vercel.app), or at full strength and with the Arena on your computer, with [Rust](https://rustup.rs) installed:

```bash
cargo run --release -- serve
```

Then open <http://localhost:8080>.

- **Planning:** right-drag draws arrows (Shift and Alt change colour) and right-click marks squares.
- **Premoves:** move during Stardust's turn. Right-click cancels.
- **Review:** finished games get an accuracy score and a grade for every move, judged by Stardust. Any position can be explored without changing the game.
- **Arena:** finds Stockfish and several others when installed. `serve --engines path,path` adds more.

For a chess GUI, build with `cargo build --release` and add `target/release/stardust` as a UCI engine.

## How it works

- **Board:** bitboards, magic sliders and fully legal move generation, checked against published perft counts. Standard chess and Chess960.
- **Evaluation:** an NNUE network (768 inputs to 512 neurons per side, 8 output buckets by piece count, trained on its own games) that returns a score *and an uncertainty*. Pruning margins widen when the score is less certain. `EvalFile` loads another network, or `classic` for the hand-written evaluation.
- **Search:** alpha-beta (principal variation search) with a shared transposition table, quiescence, the usual pruning, ProbCut, singular extensions, quiet and capture history, and several threads (`Threads` option). The transposition table keeps four entries per cache line and replaces the least useful, and each entry is fetched while the move is still being made. With a clock it thinks longer when its best move keeps changing, and it can ponder on the opponent's time.
- **Endgame tablebases:** with `SyzygyPath` pointing at Syzygy files, positions with few enough pieces are scored exactly in the search, and in timed games the tables pick the move once the board is small enough. Probing uses [Fathom](https://github.com/jdart1/Fathom) (MIT, in `fathom/`). The web version leaves it out, since browsers cannot load the files. The 3–5 piece files (about 1 GB) are at [tablebase.lichess.ovh](https://tablebase.lichess.ovh/tables/standard/).
- **Learned search settings:** 41 weights decide how far late moves are reduced, where each skip rule draws its line, and a few other limits such as the aspiration window, quiescence pruning, ProbCut and how much capture history counts. They start as the hand-written rules, play games against the opposite random nudge, and move towards the winner. The weights are in `nets/stardust.prune`; `PruningFile` loads others, or `rules` for the hand-written settings.
- **Search controller:** an earlier experiment. A tiny network decides how deeply to search late moves, trained on reductions that were tried against a full search: how much work each saved, and what it missed. The weights are in `nets/stardust.ctrl`, loaded with `ControllerFile`. It is off by default because it has not yet made the engine stronger.

## Strength

Measured on an Apple M2. All matches are paired games of fixed length, and margins are 95%.

| Match | Settings | Games | Elo |
|---|---|---|---|
| 512-neuron network vs 256 | 50 ms/move | 600 | +42 ± 21 |
| Same, fresh openings | 50 ms/move | 600 | +24 ± 22 |
| 256-neuron network vs the one before | 50 ms/move | 400 | +55 ± 27 |
| Network vs hand-written evaluation | 50 ms/move | 300 | +395 ± 67 |
| 4 threads vs 1 | 100 ms/move | 120 | +195 ± 50 |
| Learned pruning vs hand-written settings | 50 ms/move | 600 | +43 ± 20 |
| 38 learned settings vs the first 26 | 50 ms/move | 600 | +91 ± 20 |
| Same | 200 ms/move | 300 | +62 ± 28 |
| 41 learned settings vs the 38 | 50 ms/move | 600 | +23 ± 18 |
| Same, fresh openings | 50 ms/move | 600 | +26 ± 17 |
| Capture history | 50 ms/move | 800 | +6 ± 17 |
| ProbCut, on top | 50 ms/move | 800 | −1 ± 16 |
| Time management by best-move stability | 8 s + 0.08 s clocks | 600 | +12 ± 17 |
| Search controller vs formula | 50 ms/move | 800 | +4 ± 17 |
| Earlier controller design vs formula | 50 ms/move | 1600 | −2 ± 12 |
| 256 network, vs Stockfish 19 limited to 3000 | 200 ms/move | 100 | +7 ± 56 |
| 256 network, vs Stockfish 19 limited to 3190 | 200 ms/move | 100 | −56 ± 66 |
| 512 network, vs Stockfish 19 limited to 3000 | 200 ms/move | 100 | −60 ± 54 |
| 512 network, vs Stockfish 19 limited to 3190 | 200 ms/move | 100 | −127 ± 46 |
| With 38 settings, vs Stockfish 19 limited to 3000 | 200 ms/move | 100 | −49 ± 52 |
| With 38 settings, vs Stockfish 19 limited to 3190 | 200 ms/move | 100 | −196 ± 60 |
| Before the 38 settings, vs Stockfish 19 limited to 2700 | 200 ms/move | 100 | +246 ± 82 |
| Before the 38 settings, vs Stockfish 19 limited to 3000 | 200 ms/move | 100 | −115 ± 54 |
| Before the 38 settings, vs Stockfish 19 limited to 3190 | 200 ms/move | 100 | −182 ± 51 |

The Stockfish results put Stardust near **3000 on Stockfish's `UCI_Elo` scale**, on one thread (about 3050 with the 256 network and 3000 with the 512 one; the two are within the margins, and the 512 network won its direct matches). This is approximate: that scale was not set at such fast time controls and is not a human or rating-list rating. Full-strength Stockfish is far stronger. The controller rows are the best of several settings tried (the second was a fresh test of a setting picked by an earlier one), and none showed a gain outside the margin. Stockfish is only an opponent; nothing in Stardust is trained on its games or evaluations.

## Training and testing

```bash
stardust gen-decisions --out d.bin --games 1000 --nodes 20000
stardust train-controller --data d.bin --out c.ctrl
stardust gen-positions --out p.txt --games 10000 --nodes 5000
stardust train-nnue --data p.txt --out n.nnue --hidden 128 --epochs 10
stardust nnue-loss --net n.nnue --data p.bin
stardust learn-pruning --out p.prune --games 30000 --nodes 6000 --threads 8
stardust match --pairs 1000 --movetime 50 --a-controller c.ctrl
```

`match` plays paired games at equal time and stops when SPRT reaches a verdict. Equal `--elo0` and `--elo1` play every game instead. `versus` does the same between any two UCI programs:

```bash
stardust versus --a target/release/stardust --b stockfish --b-options Threads=1,UCI_LimitStrength=true,UCI_Elo=3000 --movetime 200 --pairs 50 --threads 4 --elo0 0 --elo1 0
```

### Training on Kaggle

A laptop makes positions slowly, so `kaggle/` has two notebooks for Kaggle's free machines. [`generate.ipynb`](kaggle/generate.ipynb) runs self-play on the free CPUs for up to 12 hours a run, roughly 8 to 12 million positions each; several copies with different seeds can run at once. [`train.ipynb`](kaggle/train.ipynb) trains the network on a free GPU with [`train_gpu.py`](kaggle/train_gpu.py), a PyTorch version of `train-nnue` with the same network, loss and file format. Both can back up to a private Hugging Face repository (set `HF_REPO`, and add a write token as the Kaggle secret `HF_TOKEN`): generation uploads its positions in two-hour parts, and training uploads the network and a checkpoint after every epoch, then carries on from that checkpoint if a run is cut short. A resumed test run ended with a network identical to an uninterrupted one. The training notebook's last cell checks the saved file with `stardust nnue-loss`, which measures any network on the start of a binary data file the same way the Rust trainer does. On a test sample the two trainers reached a held-out loss of 0.0109 and 0.0119, and `nnue-loss` agreed with the PyTorch loss to within 0.0001.

## Hosting the website

`web/` is a static site, and `vercel.json` sets it up for Vercel with no build settings to change. The browser engine uses one thread and is somewhat weaker than the native program. The Arena starts other programs, so it stays with the local server.

After changing the engine or its network, rebuild `web/stardust.wasm` and commit it:

```bash
rustup target add wasm32-unknown-unknown
```

```bash
./wasm/build.sh
```

## Roadmap

- [x] Legal move generation, search and UCI support
- [x] Data generation, trainers and SPRT testing
- [x] Trained NNUE network
- [x] Multi-threaded search
- [x] Website, online and local, with game review
- [x] Arena for matches against other engines
- [x] First measurements against limited Stockfish
- [x] Learned pruning that beats the hand-written settings at equal time
- [ ] Benchmarks at longer time controls

## Contributing

Stardust is developed by a single author, and the work is part of their own research. To keep the code and results consistent, **pull requests from outside contributors are not accepted.**

You are welcome to:

- **Fork** the repository and build on it in your own copy
- **Open an issue** to report a bug or share an observation
- **Star** the project to follow its progress

The chess pieces on the website are the Cburnett set by Colin M. L. Burnett, used under the BSD license ([details](assets/PIECES-LICENSE.txt)). The Stockfish icon belongs to the [Stockfish project](https://stockfishchess.org) and marks that engine in the Arena; Stardust is not affiliated with it.
