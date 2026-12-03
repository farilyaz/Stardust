<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/stardust-logo-white.png">
    <img src="assets/stardust-logo-black.png" alt="Stardust's logo, a spiral galaxy" width="220">
  </picture>
</p>

<h1 align="center">Stardust</h1>

<p align="center">A chess engine built from first principles, aiming for the top of the rating lists.</p>

---

## About

Stardust is a chess engine designed, written and tuned by one person. Every part of it is built from the ground up: move generation, search, evaluation and time management. The goal is to understand what makes engines strong, not only to copy what already works.

The long-term target is to compete with the strongest engines in the world, including Stockfish, Reckless and Leela Chess Zero.

Stardust is in early development. Its measured strength is below, with the settings needed to repeat each test.

## Play

With [Rust](https://rustup.rs) installed:

```bash
cargo run --release -- serve
```

Then open <http://localhost:8080>. Right-drag draws planning arrows (Shift and Alt change colour) and right-click marks squares. Moves made on Stardust's turn become premoves (right-click cancels them). Finished games get an accuracy score and a move-by-move review, judged by Stardust itself, and any position can be explored in side lines that leave the game intact. For a chess GUI, build with `cargo build --release` and add `target/release/stardust` as a UCI engine.

## Website

`web/` also works as a static site, with the engine compiled to WebAssembly and running in each visitor's browser (one thread, somewhat weaker than the native program). The Arena needs the local server and is hidden there. `vercel.json` sets it up for Vercel: import the repository and deploy, with no build settings to change.

After changing the engine or its network, rebuild `web/stardust.wasm` and commit it:

```bash
rustup target add wasm32-unknown-unknown
```

```bash
./wasm/build.sh
```

## How it works

- **Board:** bitboards, magic sliders and fully legal move generation, checked against published perft counts. Standard chess and Chess960.
- **Evaluation:** an NNUE network trained on Stardust's own games, built into the program. `EvalFile` loads another one, or `classic` for the hand-written evaluation. Both return a score *and an uncertainty*. Pruning margins widen when the score is less certain.
- **Search:** alpha-beta (principal variation search) with a transposition table, quiescence, the usual pruning and multiple threads (`Threads` option).
- **Search controller:** the experiment at the heart of Stardust. Instead of a fixed formula, a tiny network (`ControllerFile` option) can decide how deeply to search late moves. It adjusts the usual formula, trained on reductions that were tried against a full search: how much work each saved, and what it missed. The trained weights are in `nets/stardust.ctrl`. It is off by default because it has not yet made the engine stronger.

## Strength

Measured on an Apple M2. All matches are paired games of fixed length, and margins are 95%.

| Match | Settings | Games | Elo |
|---|---|---|---|
| Network vs hand-written evaluation | 50 ms/move | 300 | +360 ± 50 |
| 4 threads vs 1 | 100 ms/move | 120 | +195 ± 50 |
| Search controller vs formula | 50 ms/move | 800 | +4 ± 17 |
| Earlier controller design vs formula | 50 ms/move | 1600 | −2 ± 12 |
| vs Stockfish 19 limited to 2400 | 200 ms/move | 100 | +531 ± 228 |
| vs Stockfish 19 limited to 2700 | 200 ms/move | 100 | +258 ± 77 |
| vs Stockfish 19 limited to 3000 | 200 ms/move | 100 | −96 ± 51 |
| vs Stockfish 19 limited to 3190 | 200 ms/move | 100 | −241 ± 62 |

The Stockfish results put Stardust near **2900 on Stockfish's `UCI_Elo` scale**, on one thread. This is approximate: that scale was not set at such fast time controls and is not a human or rating-list rating. Full-strength Stockfish is far stronger. The controller rows are the best of several settings tried (the second was a fresh test of a setting picked by an earlier one), and none showed a gain outside the margin. Stockfish is only an opponent; nothing in Stardust is trained on its games or evaluations.

## Arena

The Arena tab of the website plays live matches between Stardust and other engines on your computer. It finds Stockfish and several others when installed, and `serve --engines path,path` adds more.

## Training and testing

```bash
stardust gen-decisions --out d.bin --games 1000 --nodes 20000
stardust train-controller --data d.bin --out c.ctrl
stardust gen-positions --out p.txt --games 10000 --nodes 5000
stardust train-nnue --data p.txt --out n.nnue --hidden 128 --epochs 10
stardust match --pairs 1000 --movetime 50 --a-controller c.ctrl
```

`match` plays paired games at equal time and stops when SPRT reaches a verdict. Equal `--elo0` and `--elo1` play every game instead. `versus` does the same between any two UCI programs:

```bash
stardust versus --a target/release/stardust --b stockfish --b-options Threads=1,UCI_LimitStrength=true,UCI_Elo=3000 --movetime 200 --pairs 50 --threads 4 --elo0 0 --elo1 0
```

## Roadmap

- [x] Legal move generation covering the full rules of chess
- [x] Position evaluation and search
- [x] UCI support
- [x] Data generation, trainers and SPRT testing
- [x] Website for playing against the engine
- [x] Trained NNUE network
- [x] Arena for matches against other engines
- [ ] Search controller that beats the hand-written formula at equal time
- [x] Multi-threaded search
- [ ] Benchmarks against established engines under fixed hardware and time controls

## Contributing

Stardust is developed by a single author, and the work is part of their own research. To keep the code and results consistent, **pull requests from outside contributors are not accepted.**

You are welcome to:

- **Fork** the repository and build on it in your own copy
- **Open an issue** to report a bug or share an observation
- **Star** the project to follow its progress

The chess pieces on the website are the Cburnett set by Colin M. L. Burnett, used under the BSD license ([details](assets/PIECES-LICENSE.txt)). The Stockfish icon belongs to the [Stockfish project](https://stockfishchess.org) and marks that engine in the Arena; Stardust is not affiliated with it.
