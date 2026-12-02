<p align="center">
  <img src="assets/stardust-mascot.png" alt="Stardust's purple star mascot wearing a chess crown" width="220">
</p>

<h1 align="center">Stardust</h1>

<p align="center">A chess engine built from first principles, aiming for the top of the rating lists.</p>

---

## About

Stardust is a chess engine designed, written and tuned by one person. Every part of it is built from the ground up: move generation, search, evaluation and time management. The goal is to understand what makes engines strong, not only to copy what already works.

The long-term target is to compete with the strongest engines in the world, including Stockfish, Reckless and Leela Chess Zero.

Stardust is in early development and has no measured playing strength yet. Strength claims will be published only alongside reproducible test results.

## Play

With [Rust](https://rustup.rs) installed:

```bash
cargo run --release -- serve
```

Then open <http://localhost:8080>. Right-drag draws planning arrows (Shift and Alt change colour) and right-click marks squares. Moves made on Stardust's turn become premoves (right-click cancels them). Finished games get an accuracy score and a move-by-move review, judged by Stardust itself, and any position can be explored in side lines that leave the game intact. For a chess GUI, build with `cargo build --release` and add `target/release/stardust` as a UCI engine.

## How it works

- **Board:** bitboards, magic sliders and fully legal move generation, checked against published perft counts. Standard chess and Chess960.
- **Evaluation:** hand-written by default, or an NNUE network via the `EvalFile` option. Both return a score *and an uncertainty*. Pruning margins widen when the score is less certain.
- **Search:** alpha-beta (principal variation search) with a transposition table, quiescence and the usual pruning.
- **Search controller:** the experiment at the heart of Stardust. Instead of a fixed formula, a tiny network (`ControllerFile` option) can decide how deeply to search late moves. It learns from logged cases where a full-depth search did or did not change the decision.

No trained weights are included yet, so the engine currently uses the hand-written evaluation and reduction formula.

## Training and testing

```bash
stardust gen-decisions --out d.bin --games 1000 --nodes 20000
stardust train-controller --data d.bin --out c.ctrl
stardust gen-positions --out p.txt --games 10000 --nodes 5000
stardust train-nnue --data p.txt --out n.nnue --hidden 128 --epochs 10
stardust match --pairs 1000 --movetime 50 --a-controller c.ctrl
```

`match` plays paired games at equal time and stops when SPRT reaches a verdict.

## Roadmap

- [x] Legal move generation covering the full rules of chess
- [x] Position evaluation and search
- [x] UCI support
- [x] Data generation, trainers and SPRT testing
- [x] Website for playing against the engine
- [ ] Trained NNUE network
- [ ] Search controller that beats the hand-written formula at equal time
- [ ] Multi-threaded search
- [ ] Benchmarks against established engines under fixed hardware and time controls

## Contributing

Stardust is developed by a single author, and the work is part of their own research. To keep the code and results consistent, **pull requests from outside contributors are not accepted.**

You are welcome to:

- **Fork** the repository and build on it in your own copy
- **Open an issue** to report a bug or share an observation
- **Star** the project to follow its progress

The chess pieces on the website are the Cburnett set by Colin M. L. Burnett, used under the BSD license ([details](assets/PIECES-LICENSE.txt)).
