# Contributing to Stardust

Thanks for wanting to help. Stardust is a chess engine written from scratch in Rust, and contributions of every size are welcome. You don't need to be a chess expert: much of the work is plain Rust, data and web code.

By taking part, you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Ways to help

- **Report a bug.** Open an issue with what you did, what you expected, and what happened. A FEN or a list of moves makes chess bugs much easier to reproduce.
- **Suggest an idea.** Open an issue first for anything big, so we can talk it through before you spend time on it.
- **Fix something small.** Issues labeled [`good first issue`](https://github.com/farilyaz/Stardust/labels/good%20first%20issue) are a good place to start.
- **Donate compute.** Self-play and training run on Kaggle's free CPUs and GPUs. [TRAINING.md](TRAINING.md) shows how.
- **Improve the docs.** Anything that confused you is worth fixing for the next person.

The [Where to help](README.md#where-to-help) section of the README lists the bigger open problems.

## Getting set up

You need a recent stable [Rust](https://rustup.rs).

```bash
git clone https://github.com/farilyaz/Stardust.git
cd Stardust
cargo build --release                 # target/release/stardust, a UCI engine
cargo test --release                  # unit, perft and search tests
cargo run --release -- serve          # website with the Arena at http://localhost:8080
./target/release/stardust bench       # fixed search benchmark
```

New to the code? [AGENTS.md](AGENTS.md) maps out every file and how the pieces fit together, and [PAPER.md](PAPER.md) explains the research behind the search.

## Sending a pull request

1. Fork the repo and make a branch for your change.
2. Keep the change focused: one idea per pull request.
3. Run `cargo fmt` and `cargo test --release` and make sure both are clean.
4. Explain what you changed and why. If it affects playing strength, include a match result (see below).

### Changes that affect playing strength

Playing strength is the only measure that counts. Faster nodes per second, deeper search or lower training loss can all come with an Elo *loss*, so a search, evaluation or network change goes in only if it wins games.

Play your build against the current one and paste the final result line into your pull request:

```bash
stardust versus --a ./new-stardust --b ./old-stardust --movetime 50 --pairs 500
```

Small changes need 600+ games to be measured reliably. Most ideas don't pan out, and a well-measured "this didn't work" is still a useful result: say so in an issue so nobody repeats the experiment.

## Project rules

- **No new dependencies.** Everything is written here. Ask in an issue before adding a crate.
- **Never train on Stockfish.** No Stockfish games or evaluations go into training data. Stockfish is only an opponent.
- **Keep the browser build working.** Code shared with the website (`play.rs`, `clock.rs`) must stay WASM-safe: no threads, no file system, and use `crate::clock::Instant` instead of `std::time::Instant`.
- **Adding a web file?** Add a route for it in `src/server.rs`, or the local server returns 404.
- **Style:** small functions, no unnecessary abstraction, and short `//!` module comments that explain *why*.

## License

By contributing, you agree that your contributions are licensed under the [MIT License](LICENSE).
