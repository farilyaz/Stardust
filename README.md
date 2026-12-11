<p align="center">
  <img src="web/galaxy.gif" alt="Stardust's logo, a spinning galaxy" width="160">
</p>

<h1 align="center">Stardust</h1>

<p align="center">
  A chess engine written from scratch in Rust.<br>
  <a href="https://stardustchess.online"><b>Play it in your browser</b></a> · <a href="PAPER.md">Paper</a> · <a href="CONTRIBUTING.md">Contribute</a>
</p>

---

Stardust judges positions with a neural network trained only on its own games, and uses a learned pruning system to decide which moves deserve a deeper look. It plays at roughly 3000 Elo on Stockfish's strength scale.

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
