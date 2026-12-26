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

One codebase builds two engines, so the project is never locked into one style of search:

| Engine | Pruning | For |
|:---|:---|:---|
| **Stardust** (`stardust`) | hand-written rules, tuned by self-play | speed: bullet, blitz, rating lists. The dependable one. |
| **StarWanderer** (`starwanderer`) | **a learned move pruner instead of** the hand-written move pruning | the research engine. Experimental: so far it is weaker than Stardust. |

Both use **the evaluator**, a neural network (NNUE, 1024 neurons per side) that scores each position and estimates its own error. StarWanderer adds **the search-worthiness network**, the move pruner: it looks at the position after each candidate move and answers yes or no, is this move worth exploring? Moves it rejects are not searched at all; moves it keeps, including sacrifices the evaluator scores badly, get the full search. It learns from what a depth-16 search says about every legal move ([paper](PAPER.md)). If the experiment fails, Stardust is unaffected.

The evaluator learns from Stardust's own games, from human games on Lichess scored by Stardust, and (from December 2026) from Leela Chess Zero's public training data with Leela's evaluations, as Stockfish's networks do. Stockfish's evaluations are never used.

## Strength

| Opponent | Time control | Games | Wins / draws / losses | Elo difference |
|---|---|---:|---|---:|
| Stockfish, `UCI_Elo` 3190 (played by version 1.0.0) | 60 s + 0.6 s | 60 | 32 / 18 / 10 | **+134 ± 59** |

One thread each, December 2026. Stockfish's `UCI_Elo` setting is a rough yardstick, not a rating list, so this puts Stardust somewhere above 3190 on that scale. Version 1.0.0 has been submitted to CCRL for an official rating.

The search-worthiness network is still being trained: it is not built into the release yet, and is used by StarWanderer (`WorthMode=6`, the model instead of the hand-written move pruning). New versions are trained and tested against each other every few hours ([TRAINING.md](TRAINING.md)).

## Releases

| Version | Date | Estimated Elo | Gain over the version before | Main changes |
|---|---|---:|---:|---|
| [**2.0.0**](https://github.com/farilyaz/Stardust/releases/tag/v2.0.0) | 26 December 2026 | about 3400 | **+152 ± 36** | Network trained on Leela Chess Zero's public data, a much faster engine, better use of its clock |
| [1.0.0](https://github.com/farilyaz/Stardust/releases/tag/v1.0.0) | 12 December 2026 | about 3320 | first release | 1,024-neuron network, hand-written pruning tuned by self-play |

**Gain** is measured: a match between the two versions at 60 s + 0.6 s, one thread each, with a 95% margin. It stopped as soon as it passed, so the true gain may be somewhat smaller.

**Estimated Elo** is a rough guess on the scale of Stockfish's `UCI_Elo` setting, not a rating-list number. For 1.0.0 it is 3190 plus the +134 ± 59 above. For 2.0.0 it counts only half of the measured gain, because gains against an engine's own older version usually shrink against other engines; it has not been measured directly yet. Every change is in the [changelog](CHANGELOG.md).

## Install

There are two engines, each a single executable with its networks built in:

- **`stardust`**: hand-written pruning. Fast; the one for bullet and rating lists.
- **`starwanderer`**: the same engine with the search-worthiness network built in and on. Experimental, and currently weaker.

Every method below installs both.

**Linux and macOS**, the right build for your CPU into `~/.local/bin`:

```bash
curl -fsSL https://raw.githubusercontent.com/farilyaz/Stardust/main/install.sh | sh
```

Set `STARDUST_ENGINES=stardust` (or `starwanderer`), `STARDUST_VERSION=v1.0.0` or `STARDUST_INSTALL_DIR=/usr/local/bin` before `sh` to change what goes where. Releases up to v1.0.0 have only `stardust`. The script checks the download against the release's `SHA256SUMS`.

**Cargo**, from source with [Rust](https://rustup.rs) 1.95 or newer:

```bash
cargo install --locked --git https://github.com/farilyaz/Stardust
```

Add `RUSTFLAGS="-C target-cpu=native"` in front for a faster build tuned to your CPU.

**Windows**, or by hand: download the archive for your platform, which holds both engines, from [Releases](https://github.com/farilyaz/Stardust/releases/latest). On x86-64, pick the `avx2` build if your CPU has AVX2 (most from 2015 on).

Check it works with `stardust bench` or `starwanderer bench`, which print the node count and speed.

Both engines build from the same source: `cargo build --release` makes `target/release/stardust` and `target/release/starwanderer`, and `cargo install` installs both. StarWanderer takes the same commands and options; `setoption name WorthMode value 0` makes it play exactly like Stardust (hand-written pruning, no model).

## Use it

Stardust speaks [UCI](https://backscattering.de/chess/uci/), so any chess GUI or program can drive it. Its options are `Hash` (MB, default 256), `Threads`, `Ponder`, `SyzygyPath` and `UCI_Chess960`.

- **GUIs** (Cute Chess, Arena, Banksia, En Croissant, Nibbler, ChessBase/Fritz): add a new UCI engine and pick the `stardust` or `starwanderer` executable (`which stardust` prints its path).
- **[python-chess](https://python-chess.readthedocs.io/en/latest/engine.html)**:

  ```python
  import chess, chess.engine

  with chess.engine.SimpleEngine.popen_uci("stardust") as engine:
      engine.configure({"Hash": 256, "Threads": 1})
      board = chess.Board()
      result = engine.play(board, chess.engine.Limit(time=1.0))
      info = engine.analyse(board, chess.engine.Limit(depth=16))
      print(result.move, info["score"])
  ```

- **[cutechess-cli](https://github.com/cutechess/cutechess)**:

  ```bash
  cutechess-cli -engine cmd=stardust name=Stardust -engine cmd=stockfish \
    -each proto=uci tc=60+0.6 option.Hash=256 -rounds 10 -games 2 -repeat -pgnout games.pgn
  ```

- **By hand**: run `stardust`, type `uci`, `position startpos moves e2e4`, `go movetime 1000`.

## Run it from source

Install [Rust](https://rustup.rs), then:

```bash
cargo run --release -- serve
```

Open <http://localhost:8080> to play it in your browser. `cargo build --release` puts the engines at `target/release/stardust` and `target/release/starwanderer`.

## Learn more

- [AGENTS.md](AGENTS.md): a map of the code
- [TRAINING.md](TRAINING.md): train networks on Kaggle for free
- [BRANCHES.md](BRANCHES.md): every branch, its result, and what they taught us together
- [ROADMAP.md](ROADMAP.md): the checklist toward 3600+ and full-strength Stockfish
- [PAPER.md](PAPER.md): the research and results
- [CHANGELOG.md](CHANGELOG.md): what changed, and how much stronger it got
- [SPENDING.md](SPENDING.md): where the community's money goes

## Support

The [$STARDUST coin on pump.fun](https://pump.fun/coin/6VUqHfZfeFt1aTf1neNcstCFktr1XrJG2Scv2AdJpump) helps pay for Stardust's training: GPU time and the other compute the networks need.

It is a community memecoin, not an investment product and not financial advice. Memecoins are highly volatile and can lose all their value. The engine is free and MIT-licensed either way.

## License

[MIT](LICENSE) for the engine. Pieces are the Cburnett set ([BSD](assets/PIECES-LICENSE.txt)); tablebase probing uses [Fathom](https://github.com/jdart1/Fathom) (MIT).

[Leela Chess Zero's public training data](https://lczero.org/blog/2021/06/the-importance-of-open-data/) is available under the Open Database License (ODbL 1.0). Thanks to the Leela Chess Zero project for making its training data available. The standalone [`binpack-text`](tools/binpack-text) converter uses the GPL-3.0 `sfbinpack` crate; it is not linked into the engine. See [Training](TRAINING.md#leela-data) for dataset and network release attribution.
