<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/stardust-logo-white.png">
    <img src="assets/stardust-logo-black.png" alt="Stardust's logo, a spiral galaxy" width="140">
  </picture>
</p>

<h1 align="center">Stardust</h1>

<p align="center">
  A chess engine written from scratch in Rust.<br>
  <b><a href="https://stardustchess.online">Play it in your browser</a></b>
</p>

---

Stardust uses a small neural network to judge positions and a learned pruning system to decide which moves are worth searching deeply. It plays at roughly **3000 Elo** on Stockfish's strength scale. That isn't a human rating, and full-strength Stockfish is still far ahead.

## What's inside

- **Neural network evaluation (NNUE):** trained only on Stardust's own games. It also reports how sure it is, and the search looks harder where it's unsure.
- **Alpha-beta search:** with the usual pruning tricks and multiple threads.
- **Learned pruning:** 41 search settings tuned by self-play, worth about +160 Elo.
- **Endgame tablebases:** Syzygy files, loaded with `SyzygyPath`.
- **A website:** play, review your games, and watch it fight other engines in the Arena.

## Run it

Install [Rust](https://rustup.rs), then:

```bash
cargo run --release -- serve
```

Open <http://localhost:8080>. To use Stardust in a chess GUI, build it and add `target/release/stardust` as a UCI engine:

```bash
cargo build --release
```

## Contributing

Contributions are welcome: bug fixes, search ideas, training improvements, website features.

1. Open an issue first for anything big, so we can talk it through.
2. Run `cargo test` and `cargo fmt` before sending a pull request.
3. If your change affects playing strength, play your build against the current one and include the result:

   ```bash
   stardust versus --a ./new-stardust --b ./old-stardust --movetime 50 --pairs 500
   ```

[TRAINING.md](TRAINING.md) shows how to train a new generation for a few dollars, and [PAPER.md](PAPER.md) explains how the learned pruning works.

## License

[MIT](LICENSE). The chess pieces are the Cburnett set by Colin M. L. Burnett, under the BSD license ([details](assets/PIECES-LICENSE.txt)). Tablebase probing uses [Fathom](https://github.com/jdart1/Fathom), also MIT. The Stockfish icon in the Arena belongs to the [Stockfish project](https://stockfishchess.org); Stardust isn't affiliated with it.
