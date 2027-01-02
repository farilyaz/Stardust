<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/stardust-logo-white.png">
  <img src="assets/stardust-logo-black.png" alt="Stardust's logo, a spiral galaxy" width="88">
</picture>

<h1>Stardust</h1>

A free and strong UCI chess engine, written from scratch in Rust.
<br>
Also known as **Starbreaker**, its name for the CCRL rating lists.

**[Play it in your browser »](https://stardustchess.online)**

[Download](https://github.com/farilyaz/Stardust/releases/tag/starbreaker-5.0)
·
[Paper](PAPER.md)
·
[Documentation](docs/README.md)
·
[Report a bug](https://github.com/farilyaz/Stardust/issues/new/choose)

[![Build](https://img.shields.io/github/actions/workflow/status/farilyaz/Stardust/ci.yml?branch=main&style=for-the-badge&label=build)](https://github.com/farilyaz/Stardust/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-GPL--3.0-blue?style=for-the-badge)](LICENSE)
[![Release](https://img.shields.io/github/v/release/farilyaz/Stardust?style=for-the-badge&label=release)](https://github.com/farilyaz/Stardust/releases/latest)
[![Stars](https://img.shields.io/github/stars/farilyaz/Stardust?style=for-the-badge)](https://github.com/farilyaz/Stardust/stargazers)

</div>

## Overview

Stardust looks ahead with an alpha–beta search and judges positions with its own neural network. The network gives two answers: **who is better, and how sure it is.** Where it is unsure, the search looks more carefully.

Its newest version, **v5**, has finished its training on 100 billion positions. We estimate it at **about 3655 Elo in blitz** (3624 to 3689). That is our own estimate, from 100 games against ten rated engines at 2 min + 1 s. It is not an official CCRL rating.

![Estimated rating of version 5 as it trains](assets/paper/v5-strength.svg)

## Versions

| Version | Date | Elo (our estimates) | What is new |
|:---|:---|---:|:---|
| [**5**](https://github.com/farilyaz/Stardust/releases/tag/starbreaker-5.0) (newest, as Starbreaker 5.0) | 30 December 2026 | **about 3655**, blitz | 150,210 inputs: attacks, exchanges, pawns and material as well as pieces. The version for CCRL. Windows and Linux |
| 4 | ended, not released | below version 3 | Three compact networks with hidden layers |
| 3 | not released | about 3510, 40 moves a minute | Trained longer, with a new, leaner search |
| [**2.0.0**](https://github.com/farilyaz/Stardust/releases/tag/v2.0.0) (installer, Mac and ARM) | 26 December 2026 | about 3400 * | Trained on Leela Chess Zero's public data, much faster, better use of the clock |
| [1.0.0](https://github.com/farilyaz/Stardust/releases/tag/v1.0.0) | 12 December 2026 | about 3320 * | First release: 1,024 neurons, pruning tuned by self-play |

\* Rougher numbers on another scale, Stockfish's `UCI_Elo` setting, so compare them only loosely with versions 3 and 5. Measured directly, 2.0.0 beat 1.0.0 by +152 ± 36.

Every change is in the [changelog](CHANGELOG.md), and every result, failures included, in the [paper](PAPER.md).

## Install

**Version 5, Windows and Linux:** download the file for your processor from [Starbreaker 5.0](https://github.com/farilyaz/Stardust/releases/tag/starbreaker-5.0).

**Version 2.0.0, Linux and macOS**

```bash
curl -fsSL https://raw.githubusercontent.com/farilyaz/Stardust/main/install.sh | sh
```

**Version 2.0.0, Windows:** download it from [its release](https://github.com/farilyaz/Stardust/releases/latest).

**From source** (with version 3's network; [NOTES.md](docs/NOTES.md) says where version 5's is), with [Rust](https://rustup.rs) 1.95 or newer:

```bash
cargo install --locked --git https://github.com/farilyaz/Stardust stardust
```

## Use it

On macOS and Linux, a build from source has a board in the terminal:

```bash
stardust                                       # play; type help there
stardust analyze --moves "e4 e5 Nf3" --lines 3 # think about a position
stardust review game.pgn                       # find the mistakes in a game
stardust check                                 # is this build right?
stardust versus stockfish --games 10           # a match against another engine
stardust help all                              # everything else
```

In a chess program, Stardust speaks [UCI](https://backscattering.de/chess/uci/). Add the `stardust` program as a new engine in a chess GUI such as Cute Chess, Arena, Banksia, En Croissant, Nibbler or Fritz.

| Option | Default | Meaning |
|:---|---:|:---|
| `Hash` | 256 | Memory for remembered positions, in MB |
| `Threads` | 1 | Processor threads |
| `MultiPV` | 1 | How many best lines to show |
| `Move Overhead` | 30 ms | Time reserved per move to allow for lag (0 to 5000 ms) |
| `SyzygyPath` | none | Folder with [Syzygy endgame tables](docs/SYZYGY.md) |
| `Ponder` | off | Think on the opponent's time |
| `UCI_Chess960` | off | Fischer random chess |
| `EvalFile` | empty | NNUE network file (empty uses the built-in network, `classic` selects hand-written evaluation) |
| `PruningFile` | empty | Pruning weights file (empty uses the built-in weights, `rules` selects hand-written pruning) |
| `Careful` | off | Search with less aggressive pruning and reductions |
| `Clear Hash` | — | Button to clear the hash table and search history |

<details>
<summary>From Python, or in engine matches</summary>

With [python-chess](https://python-chess.readthedocs.io/en/latest/engine.html):

```python
import chess, chess.engine

with chess.engine.SimpleEngine.popen_uci("stardust") as engine:
    board = chess.Board()
    print(engine.play(board, chess.engine.Limit(time=1.0)).move)
```

With [cutechess-cli](https://github.com/cutechess/cutechess):

```bash
cutechess-cli -engine cmd=stardust name=Stardust -engine cmd=stockfish \
  -each proto=uci tc=40/60 option.Hash=256 -rounds 10 -games 2 -repeat -pgnout games.pgn
```

</details>

To run the website on your own computer, use `cargo run --release -- serve` and open http://localhost:8080. Pass options after `serve` to customize the local server:

```sh
cargo run --release -- serve --port 3000 --net nets/stardust.nnue --threads 4 --engines path/to/engine1,path/to/engine2
```

- `--port` (default `8080`): listen on a different port.
- `--net` (default built-in): path to an NNUE weights file, or `classic` for the hand-written evaluation.
- `--threads` (default `4`): number of search threads.
- `--engines path,path`: comma-separated UCI engines to add as Arena opponents.

## Contributing

People and AI agents are both welcome. Start with [CONTRIBUTING.md](CONTRIBUTING.md); [AGENTS.md](AGENTS.md) is a map of the code. Everyone who has helped is in [AUTHORS](AUTHORS).

## Support

The [$STARDUST coin on pump.fun](https://pump.fun/coin/6VUqHfZfeFt1aTf1neNcstCFktr1XrJG2Scv2AdJpump) helps pay for training. [Every dollar spent is listed](docs/SPENDING.md). It is a community memecoin, not an investment product and not financial advice. Memecoins are highly volatile and can lose all their value. The engine is free either way.

## License

Stardust is free software under the [GNU General Public License, version 3](LICENSE). You may use, change and share it. If you pass on a changed version, you must share its source code under the same license. Versions up to 2.0.0 were released under the [MIT license](docs/licenses/MIT-until-2.0.0.txt), and those copies stay under it.

Endgame tables are read through [Fathom](https://github.com/jdart1/Fathom) (MIT). The pieces are the Cburnett set ([BSD](docs/licenses/pieces-BSD.txt)).

## Acknowledgements

The networks are trained on [public data from the Leela Chess Zero project](https://lczero.org/blog/2021/06/the-importance-of-open-data/), available under the Open Database License (ODbL 1.0). Much of it was rescored with newer Leela networks and published by [xushawn](https://huggingface.co/xushawn) under the same license. Thank you both for sharing it. Stockfish's evaluations are never used for training.
