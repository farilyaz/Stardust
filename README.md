<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/stardust-logo-white.png">
    <img src="assets/stardust-logo-black.png" alt="Stardust's logo, a spiral galaxy" width="160">
  </picture>
</p>

<h1 align="center">Stardust</h1>

<p align="center">
  A chess engine written from scratch in Rust, with a neural network evaluation and learned search.<br>
  <b><a href="https://stardustchess.online">Play it in your browser</a></b> · <a href="PAPER.md">Paper</a> · <a href="#strength">Strength</a>
</p>

---

## Features

- **No dependencies.** Move generation, search, the neural network, its trainers and the website are all written here. The only outside code is [Fathom](https://github.com/jdart1/Fathom) (MIT), for tablebases.
- **NNUE evaluation:** 768 → 512×2 → 8 buckets, trained only on Stardust's own games. It returns a score *and* an uncertainty, and the search prunes less where the network is unsure.
- **Search:** principal variation search with:
  - quiescence search, singular extensions and ProbCut
  - quiet and capture history
  - multiple threads (Lazy SMP)
  - a cache-aligned transposition table with four entries per bucket
- **Learned pruning:** 41 search settings tuned from 110,000 self-play games. Together they gained about +160 Elo over the hand-written rules.
- **Syzygy tablebases** through `SyzygyPath`.
- **Website:** play, review games with accuracy grades, and watch Arena matches against other engines. The engine runs in the browser through WebAssembly.
- Standard chess and Chess960, UCI, pondering.

## Quick start

You need [Rust](https://rustup.rs).

```bash
cargo run --release -- serve
```

Then open <http://localhost:8080>. To use it in a chess GUI, build it and add `target/release/stardust` as a UCI engine:

```bash
cargo build --release
```

| UCI option | Default | Meaning |
|---|---|---|
| `Hash` | 64 | Transposition table size, in MB |
| `Threads` | 1 | Search threads |
| `SyzygyPath` | empty | Folder with Syzygy files ([3–5 piece files](https://tablebase.lichess.ovh/tables/standard/), about 1 GB) |
| `EvalFile` | built-in | Another network, or `classic` for the hand-written evaluation |
| `PruningFile` | built-in | Other search settings, or `rules` for the hand-written ones |
| `UCI_Chess960` | false | Chess960 |

## Strength

These are paired games on an Apple M2 using one thread, with 95% margins. The opponent is Stockfish 19 with `UCI_LimitStrength`, at 200 ms per move:

| Opponent | Games | Elo |
|---|---|---|
| Stockfish limited to 3000 | 100 | −52 ± 50 |
| Stockfish limited to 3190 | 100 | −108 ± 53 |

That puts Stardust at roughly **3000–3080 on Stockfish's `UCI_Elo` scale**. This is not a human or rating-list rating, and full-strength Stockfish is far stronger. Stardust is never trained on Stockfish's games or evaluations.

[PAPER.md](PAPER.md) describes the learned-pruning research and its measurements.

## Training

Everything is built into the binary:

```bash
stardust gen-positions --out p.txt --games 10000 --nodes 5000   # self-play data
stardust train-nnue --data p.txt --out n.nnue --hidden 512        # train a network
stardust learn-pruning --out p.prune --games 30000 --nodes 6000   # tune search settings
stardust match --pairs 1000 --movetime 50                         # SPRT test
stardust versus --a ./a --b stockfish --movetime 200 --pairs 50   # any two UCI engines
```

[`kaggle/`](kaggle) has notebooks that generate data and train on Kaggle's free CPUs and GPUs.

## Website

`web/` is a static site, deployed on Vercel. After changing the engine or its network, rebuild the browser engine and commit it:

```bash
./wasm/build.sh
```

The Arena launches other engines, so it works only with the local `serve`.

## Contributing

Stardust is a one-person research project, so **outside pull requests are not accepted**. Issues, forks and stars are welcome.

## License

[MIT](LICENSE). The chess pieces and Fathom keep their own licenses, listed below.

## Credits

- **Chess pieces:** the Cburnett set by Colin M. L. Burnett, under the BSD license ([details](assets/PIECES-LICENSE.txt)).
- **Tablebase probing:** [Fathom](https://github.com/jdart1/Fathom), MIT.
- **Stockfish icon:** belongs to the [Stockfish project](https://stockfishchess.org) and marks it in the Arena. Stardust is not affiliated with Stockfish.
