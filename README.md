<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/stardust-logo-white.png">
    <img src="assets/stardust-logo-black.png" alt="Stardust's logo, a spiral galaxy" width="140">
  </picture>
</p>

<h1 align="center">Stardust</h1>

<p align="center">
  A chess engine written from scratch in Rust.<br>
  <a href="https://stardustchess.online"><b>Play it in your browser</b></a> · <a href="PAPER.md">Paper</a> · <a href="CONTRIBUTING.md">Contribute</a>
</p>

---

Stardust is two neural networks working together:

- **The evaluator** (NNUE, 1024 neurons per side) scores each position and estimates its own error.
- **The search-worthiness network** looks at every move in the search tree and decides whether to search it deeper, reduce it, or skip it. It learns by comparing real search trees with deeper searches of the same positions.

Both are trained only on Stardust's own games. The goal: beat Stockfish at 3190 Elo, then enter the rating lists.

## Run it

Install [Rust](https://rustup.rs), then:

```bash
cargo run --release -- serve
```

Open <http://localhost:8080>. For a chess GUI, run `cargo build --release` and add `target/release/stardust` as a UCI engine.

## Learn more

- [AGENTS.md](AGENTS.md): a map of the code
- [TRAINING.md](TRAINING.md): train networks on Kaggle for free
- [PAPER.md](PAPER.md): the research and results

## License

[MIT](LICENSE). Pieces are the Cburnett set ([BSD](assets/PIECES-LICENSE.txt)); tablebase probing uses [Fathom](https://github.com/jdart1/Fathom) (MIT).
