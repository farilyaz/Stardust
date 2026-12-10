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

Contributions are welcome, big or small. You don't need to be a chess expert: a lot of the work is plain Rust, data and web.

1. Open an issue first for anything big, so we can talk it through.
2. Run `cargo test` and `cargo fmt` before sending a pull request.
3. If your change affects playing strength, play your build against the current one and include the result:

   ```bash
   stardust versus --a ./new-stardust --b ./old-stardust --movetime 50 --pairs 500
   ```

   A change only goes in if it wins. Most ideas don't, and a well-measured "this didn't work" is a useful result too.

New to the code? [AGENTS.md](AGENTS.md) maps out every file and how the pieces fit together. [CONTRIBUTING.md](CONTRIBUTING.md) has the full guide, and everyone taking part follows the [Code of Conduct](CODE_OF_CONDUCT.md).

## Where to help

The goal is to beat Stockfish at its 3190 setting, then keep climbing. These are the open problems, roughly from most to least impact.

**Make it stronger**

- **Train on more games.** The network has only seen about 40 million positions; strong engines use billions. Anyone can add games for free: [TRAINING.md](TRAINING.md) shows how to run self-play and training on Kaggle's free CPUs and GPUs.
- **Test the king-bucketed network.** The engine and trainer support 8 king buckets (a separate set of weights for each king area). It costs about 4% speed, and whether the extra knowledge pays for that is still unmeasured.
- **Network size vs. speed.** A bigger network judges better but searches less deeply. Finding the sweet spot for Stardust is an open question.
- **Search ideas.** Better time management, more history tables, or retuning the 41 pruning settings after each new network (`scripts/tune.sh`).
- **The learned controller.** A small model that steers pruning per position. So far it loses 39.5 Elo to the hand-written formula ([PAPER.md](PAPER.md) has the numbers). Making it win is open research.

**Make it easier to use**

- **The website** (`web/`): analysis features, mobile polish, opening explorer, accessibility.
- **A Lichess bot account**, so anyone can play it there.
- **Rating lists:** prepare a release for CCRL and CEGT testing.

**Make it easier to work on**

- More tests, especially for search and the web server.
- Faster or clearer code: profile `stardust bench` and send what you find.
- Docs: anything that confused you is worth fixing for the next person.

Look for issues labeled [`good first issue`](https://github.com/farilyaz/Stardust/labels/good%20first%20issue) if you want a small place to start. If you like the project, a star helps others find it.

## License

[MIT](LICENSE). The chess pieces are the Cburnett set by Colin M. L. Burnett, under the BSD license ([details](assets/PIECES-LICENSE.txt)). Tablebase probing uses [Fathom](https://github.com/jdart1/Fathom), also MIT. The Stockfish icon in the Arena belongs to the [Stockfish project](https://stockfishchess.org); Stardust isn't affiliated with it.
