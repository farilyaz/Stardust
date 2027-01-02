# Changes

What changed in the engine, newest first. Elo is from matches at 60 s + 0.6 s against the version before, with 95% margins; a match that stops at a pass overstates its gain somewhat. "Same moves" means the search is identical and only faster. Ideas that were tried and dropped, with their results, are in [docs/HISTORY.md](docs/HISTORY.md); money is in [SPENDING.md](docs/SPENDING.md).

## After 2.0.0

### 2027-01-02

**Version 5 is 3 to 8% faster**, with the same moves. 88% of what its first small layer reads is zero, and the engine now skips most of that. The full engine, v5's benchmark, best of 12 runs on GitHub's build machines: AMD EPYC 7763 +4.1% and +3.0%, Intel Xeon 8573C +5.3%, AMD EPYC 9V45 +8.2%; 3% fewer cycles on an Apple M2. `stardust arrange --net IN --out OUT` also puts neurons that are often active side by side, which changes no score: then +8.1%, +7.8%, +8.9% and +6.6%, and 5% on the M2. The published network is not rearranged yet.

**The new search, second step: +18 Elo** (+5 to +31) against the first step below, 1,000 games at 10,000 positions a move, v5 on both sides, on openings that had no part in choosing it. With longer thinking, 40,000 positions a move: +24 (+4 to +44) in 300 games. Benchmark 163,249, from 166,475.

- Positions far above beta can be cut further from the end.
- Positions once on the main line are reduced less, and those where a cutoff is expected more.
- A position already above beta counts as improving.
- What the search learned about its own scoring errors gets 1.4 times the weight.

**A new search.** Against the one before, the same network on both sides:

| Network | Positions a move | Games | Elo |
|---|---:|---:|---|
| v5 | 10,000 | 518 | **+55** (+38 to +74) |
| v5 | 40,000 | 118 | **+38** (+7 to +70) |
| v3, in a plain build | 10,000 | 600 | **+31** (+12 to +51) |

Not yet tested in long games on a clock. Benchmark 166,475, from 228,498.

- Moves are skipped by the depth they would really get, and captures and second moves can be reduced too.
- Positions far above beta are cut up to 12 plies from the end, instead of 7; passing the turn is tried only where a cutoff is expected.
- Shallow cutoffs teach the move order more, and moves that lately refuted something get a bonus instead of always going first.
- Quiescence uses stored scores.
- `stardust mix` tests dozens of settings at once, and `stardust audit` (feature `audit`) counts how often each rule cuts wrongly. Every setting is in `src/knobs.rs`.

**Stardust in the terminal.** Typing `stardust` now opens a board; a chess program that starts it gets UCI as before. Same benchmark (228,498). The version is now 3.0.0, after the network a plain build has inside.

- **A board to play on**, against Stardust or between two people: pixel-art pieces, an evaluation bar, the engine's lines, hints, clocks, game review, a chart of the game, famous games and six boards. macOS and Linux.
- **Fine pieces at every size.** They are drawn from outlines, so pictures have almost twice as many dots as before and a border one dot wide. Where a terminal shows only characters, and in small windows, the pieces have no border but two soft tones, and the board uses characters that split into quarters and eighths.
- **Practice:** `practice` lists puzzles, eight won endgames to win against Stardust, and openings to play on from. `stats` counts your results.
- **Commands for testing:** `analyze`, `eval`, `show`, `moves`, `review`, `check`, `doctor`, `engines`, `completions`, and `versus stockfish --games 10` without the long options. `stardust help all` lists them; `--json` is there for programs. The old options still work.
- **Mistyped options are refused** in these commands instead of silently ignored.
- **`cargo build --profile quick`** rebuilds in seconds after a change. Use release builds to measure.
- **The install script works again.** It looked at GitHub's latest release, which became `starbreaker-5.0`, and stopped; now it takes the newest `v...` release.


A search for faults, with odd input, tiny clocks and broken programs on purpose. Same benchmark (228,498).

- **Fair openings only.** 80% of the openings in `books/varied.txt`, which most of our tests used, had one side more than half a pawn better. The book is gone. Matches now play `books/level.txt`: 2,685 openings that v5 and Stockfish 19 both call level. `tools/fair_book.py` makes, checks and cleans books. 92 lopsided lines were taken out of `books/natural.txt`.
- **A clock that cannot be read no longer means thinking forever.** `go wtime 220.5` did: fractions and huge numbers are now understood, and `movestogo 0` counts as not given.
- **No move without a look.** With next to no time left the engine could answer with the first legal move in the list. The first step of the search is now always finished; it takes about a millisecond.
- **A forced move is played almost at once** when there is a clock, and the time is kept for other moves.
- **Bishop and knight against a bare king is now won without tablebases.** v5 drew all five such endings it was given; the network does not know that only a corner of the bishop's colour will do. A small rule scores them by the distance to that corner: 35 of 36 won at 0.04 seconds a move, 12 of 12 at 0.12. With tablebases v5 won 130 of 130 won endings of 13 kinds, and needs no such rule.
- **Repetition as the rules have it.** A position seen once earlier in the game counted as a draw in the search; before the root it now takes two visits. +5.3 ± 9.8 Elo over 1,968 games at 10,000 positions a move: no measurable change.
- **Won tablebase endings are won in every mode.** The tables chose the move only when the engine had a clock and was not pondering. Otherwise it saw that many moves kept the win and could shuffle among them until the game was drawn: two bishops against a knight was not won while pondering. Now the tables choose in every search that has an end, and five test endings take the same 21 to 61 half-moves in all four modes.
- `match` and `versus` name the two Elo values they compared, instead of always saying "stronger" or "not stronger".
- Changing an option such as `MultiPV` or `Move Overhead` no longer empties the hash table, a new hash table no longer needs room beside the old one, unreadable text no longer ends the program, and the speed shown after pondering is right.
- `versus`: a program that crashes, plays an illegal move or gives no answer loses that game and is started again; before, the whole match and its results were lost. The faults are counted at the end.
- `match` takes `--book` and refuses to play the same opening twice at fixed nodes.
- **`learn-pruning` is gone.** It moved every setting after every pair of games, so chance alone carried them further than the games did. `tools/tune.sh NETWORK HOURS` now holds the settings still, measures which way each of the 41 should go (`pruning-slopes`), and takes one careful step. `pruning-slopes` also saves after every pair now; it used to drop up to 19 pairs at the end of a run.
- New tests: every book is legal and without repeats, and a network's quick updates equal a fresh start (`NET=file cargo test --release --test real_net` checks any network; v5 passes).

### 2026-12-31

- `stardust bench` now uses the evaluator chosen with `--net classic` or `--net FILE`. Without the option it still uses the built-in network.

### 2026-12-30

- **Version 5 is in `main`.** The engine can now play v5's network: 150,210 inputs, 1,024 neurons a side, two hidden layers ([docs/NETWORK-5.md](docs/NETWORK-5.md)). It was trained on 100 billion Leela positions. We estimate it at about 3655 (3624 to 3689) in blitz, from 100 games against ten rated engines; the newest numbers are in the [notes](docs/NOTES.md).
- The network's file (155 MB) is over GitHub's limit for a repository, so it is not here: a plain build still has version 3's network inside and plays exactly as before (benchmark 228,498). `STARDUST_NET=/path/to/v5.nnue cargo build --release` builds v5 in, and `EvalFile` loads it.
- Released for Windows and Linux as [**Starbreaker 5.0**](https://github.com/farilyaz/Stardust/releases/tag/starbreaker-5.0), the name for the CCRL lists. The install script still installs 2.0.0.
- The engine can also read 49,840 more inputs, for an experimental small network in training: which piece stands behind another on a line, and which pieces a king stands beside.
- Version 5's training code is in `kaggle/` and `tools/`.
- `versus` can referee Chess960: lines in a book that start with `960` are Chess960 positions, and `books/chess960.txt` has all 960 starts. Same moves.
- All games, match statistics and training curves of version 5 are in [docs/records/v5](docs/records/v5).

### 2026-12-29

- **Licence: the GNU GPL, version 3, instead of MIT.** Versions up to 2.0.0 stay under MIT. The engine plays the same.
- Stardust also goes by **Starbreaker**, its name for the CCRL lists.
- **StarWanderer is gone.** The experimental engine with a learned move pruner never beat Stardust, so its code, network and options (`WorthFile`, `WorthMode`, `WorthPruneDepth`) are removed; about 1,460 lines of Rust less. Stardust plays the same: 40 searches to depth 14 gave identical moves, scores and node counts. How it worked and where its code is: [docs/archive/MOVE-PRUNER.md](docs/archive/MOVE-PRUNER.md).
- Releases will include `linux-arm64-musl`, a static ARM build for Android and Alpine, asked for by Arzam18 ([issue 54](https://github.com/farilyaz/Stardust/issues/54)).
- Leftover scripts of ended work are gone: Nova and version 3 training on Kaggle, neuron pruning and the graphics card speed test. All are in commit `620c36e`.
- The repository is tidier: notes in `docs/`, scripts in `tools/`, one paper instead of two. The archived 512-neuron network is gone from `main`; it is in the tag `v2.0.0`.

### 2026-12-28

- **Attacked pieces no longer lost on paper only.** With few plies left the search skipped quiet moves before any move had held the position, so an attacked queen could count as lost because no retreat was tried. It now skips only once a move scores within 50 centipawns of the evaluation, tries retreats of hanging pieces first, and never reports less than the evaluation because of skipped moves. Expected score per 1,000 moves, 8,000 positions: **+2.0 ± 1.1 at 25,000 positions a move** and +0.3 ± 0.9, so no difference, at 100,000. Depth there is 16.05 against 15.73. Not played in games on a clock. The benchmark is now 228,498 positions, from 207,479. The `Careful` search and StarWanderer are unchanged.
- **A quarter fewer positions for the same depth.** Two new rules, each one ply less: when passing the turn falls short of beta by less than 80 centipawns, and at expected cut nodes whose stored search is at least four plies shallower. Depth 18 now takes 175,000 positions on average, against 235,000 before and 346,000 for Stockfish 19 (80 positions, one thread; each engine counts depth its own way). At 100,000 positions a move the search gets 0.9 plies deeper (15.78 against 14.86) and its moves are as good as before: +0.17 ± 0.92 in expected score per 1,000 moves, 8,000 positions, measured with the network before today's fix. **No gain in playing strength is claimed**; not played in games. The benchmark is now 207,479 positions, from 254,387. The `Careful` search and StarWanderer are unchanged.
- **v3's network saved without cutting its largest weights: +22.4 ± 10.1** (2,000 games at 30,000 positions a move, 1,000 different openings with both colours, `f86ad45a` with and without it; not yet played on a clock). The step that writes a trained network to a file cut first-layer weights at 1.98, though the largest is 3.83; 0.15% of them were damaged. Same training, no new cost. Same shape and speed: 2,059k against 1,948k positions a second, best of 6 on an M2. The built-in benchmark is now 254,387 positions, from 233,825.
- **Better use of a clock with a fixed number of moves, such as CCRL's 40 moves in 15 minutes.** The engine spent about twice as long on moves 36 to 40 as on the first five and left 6 to 7% unused. It now spreads the time evenly and leaves about 1% (one trial game at 40 moves in 20 seconds; its effect on strength is not measured yet). Clocks with an increment are unchanged. Same moves in the benchmark.
- **Our matches now follow CCRL's conditions**, by default: 40 moves a minute, repeating (`--tc 40/60`; its own clock is `40/900`), level openings, 256 MB of hash, endgame tables for up to five pieces, the AVX2 build and one processor core left free. A side more than 10 ms over its time now loses; before, 50 ms were forgiven.
- New book `books/natural.txt`: 1,000 lines grown from 50 well-known openings to 6 to 10 moves a side, 946 of them within half a pawn of level by our own evaluation. The book used since 23 December, `varied.txt`, is lopsided on purpose: White is at least half a pawn better in 649 of its 1,000 lines and Black in 162. It stays for tests that need fewer draws. Each opening is played with both colours, so earlier results are not biased towards one side, but they are not comparable with new ones.

### 2026-12-27

- **A much smaller search tree.** To finish depth 18 Stardust now needs 254,000 positions on average, against 629,000 before and 346,000 for Stockfish 19 (80 positions, one thread; each engine counts depth its own way). The built-in benchmark falls from 662,571 to 233,825. New: a stored result that already proves a move is good enough ends the node; repetitions are seen a move early; one ply less where the score stays flat; no extra ply in check; stronger cuts around the remembered best move; bolder shallow pruning of quiet moves. At equal positions the moves are about as good as before (−0.8 ± 2.0 in expected score per 1,000 moves, 1,500 positions), so **no gain in playing strength is claimed**: the point is room for deeper searches and slower, better networks. Not played in games yet; an earlier, similar tree lost slightly at 60 s + 0.6 s. The old tree: UCI option `Careful`. StarWanderer's search is unchanged.
- The new search rewritten without the switches used to try it out: about 530 lines fewer in the engine, and about 8% fewer cycles a position on an M2 together with cheaper hash lookups. Same moves.
- Network trained 10.8 hours longer (2.0 billion Leela-scored positions), with pruning settings moved half a step. The half step showed no gain in games (−8.0 ± 10.6).
- New tools: `tools/ladder.py` (positions needed for each depth next to a reference engine), `tools/fixed.py`, `tools/regret.py` (how good the picked moves are, judged by a deeper search).
- `versus` refuses a match at a fixed number of positions a move with more pairs than openings, because the extra games would be exact copies and make the result look surer than it is. Test tool only; the engine plays the same.

### 2026-12-26

- With several threads, the position count and speed shown during a search now include every thread. Before, only the main thread was counted, so the display was too low. The other threads were always working. Same moves with one thread.

## 2.0.0 (2026-12-26)

**Everything together against version 1.0.0: +151.6 ± 36.2** at 60 s + 0.6 s (`eaa4e8d6` against `ba5e482f`, SPRT passed, 25 December). The match stopped as soon as it passed, so the true gain may be somewhat smaller.

### 2026-12-25

- **All speedups of 24 and 25 December together: +54.0 ± 18.7.** They are:
  - Network output on Intel and AMD with a better instruction, and network values aligned in memory: 14 to 16% more positions a second there. Same moves.
  - Attack tables built at compile time, faster move picking and history lookups, hash entries loaded early, large memory pages on Linux: 17 to 21% more positions a second on Intel, 27% fewer cycles a position on an M2. Nearly the same moves.
- Added after that match, same moves: network output with byte instructions on M2 and later (6% fewer cycles a position), and faster move generation (about 1%).
- New tool `pruning-slopes`: measures which way each of the 41 search settings should go.

### 2026-12-24

- The other search limits narrowed to fit the Leela-trained networks' smaller scores: +14.3 ± 12.1 and +12.8 ± 11.7 in two matches.
- Pruning margins narrowed for the same reason: +14.6 ± 9.5 and +9.2 ± 11.5 in two matches.

### 2026-12-23

- Network round 3, trained 5 more hours on Leela data: +17.3 ± 9.8.
- Uses more of its clock: +16.3 ± 9.4.
- Material scaling removed again, because it hurt the newer network: the version with it lost by 9.7 ± 8.9.

### 2026-12-22

- Network round 2, the first shipped network trained on Leela data, together with material scaling: +79.4 ± 23.3.
- 10% more positions a second on an M-series Mac. Same moves.

### 2026-12-12 to 2026-12-21

- UCI: `MultiPV`, `go searchmoves`, `go mate`, `Clear Hash`, `Move Overhead`.
- Stardust (hand-written pruning) and StarWanderer (learned pruning) became two programs.
- Matches start from a book of known openings instead of random moves.

## 1.0.0 (2026-12-12)

First release.
