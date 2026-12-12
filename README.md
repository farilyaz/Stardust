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
- **The search-worthiness network** looks at a position and decides whether more search could still find something the score misses, such as a hidden sacrifice, so the search does not prune it away.

Every training position is scored by Stardust itself, from its own games and from human games on Lichess. No other engine's evaluations are used.

## Strength

| Opponent | Time control | Games | Wins / draws / losses | Elo difference |
|---|---|---:|---|---:|
| Stockfish, `UCI_Elo` 3190 | 60 s + 0.6 s | 60 | 32 / 18 / 10 | **+134 ± 59** |

One thread each, December 2026. Stockfish's `UCI_Elo` setting is a rough yardstick, not a rating list, so this puts Stardust somewhere above 3190 on that scale; official ratings will come from CCRL and CEGT.

## Run it

Install [Rust](https://rustup.rs), then:

```bash
cargo run --release -- serve
```

Open <http://localhost:8080>. For a chess GUI, run `cargo build --release` and add `target/release/stardust` as a UCI engine, or download a build from [Releases](https://github.com/farilyaz/Stardust/releases). The network is built in; options are `Hash` (default 256 MB), `Threads` and `SyzygyPath`.

## Learn more

- [AGENTS.md](AGENTS.md): a map of the code
- [TRAINING.md](TRAINING.md): train networks on Kaggle for free
- [ROADMAP.md](ROADMAP.md): the checklist toward 3600+ and full-strength Stockfish
- [PAPER.md](PAPER.md): the research and results

## License

[MIT](LICENSE). Pieces are the Cburnett set ([BSD](assets/PIECES-LICENSE.txt)); tablebase probing uses [Fathom](https://github.com/jdart1/Fathom) (MIT).
