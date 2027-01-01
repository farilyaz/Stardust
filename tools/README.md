# Tools

Helper scripts for training, matches and checks. Run them from the repository root. The scripts that import `kaggle/train_gpu.py` need NumPy and PyTorch, and `study_games.py` needs python-chess. An `ENGINE` argument is the path of a UCI engine. Where it says `ENGINE[,Option=Value]...`, UCI options can follow it.

## Training and data

- [`feed.py`](feed.py): feeds a running training with positions it has not seen. Random pieces of the Leela-scored files on Hugging Face are downloaded, converted to a shard each with `binpack-text` and `stardust convert`, and the oldest shards deleted. `SHARDS/taken.txt` lets a restart go on where it was.
  `python3 tools/feed.py SHARDS --tools DIR [--window 60] [--workers 4] [--keep 6] [--seed 1] [--stop-after N]`
- [`train-v5.sh`](train-v5.sh): trains the v5 network ([NETWORK-5.md](../docs/NETWORK-5.md)) on one GPU, twice side by side: `full` with every input and `plain` without the exchange verdicts, fed by `feed.py`. Started again after a stop, it goes on where it was.
  `PRICE=0.34 MAX_DOLLARS=6 WORK=/workspace/v7 nohup bash tools/train-v5.sh &`
- [`spend-guard.sh`](spend-guard.sh): the spending limit that `train-v5.sh` reads in. It counts the paid minutes and ends the work at `MAX_DOLLARS`. When the work is over, on RunPod, it stops the machine `GRACE` minutes later. Not run on its own.
- [`binpack-text/`](binpack-text): a separate Rust crate, in its own workspace because it uses the GPL-3.0 `sfbinpack` crate. It turns Stockfish-format `.binpack` files (such as Leela-scored data) into `fen|score|result|move` lines for `stardust convert`. [`calibrate.sh`](binpack-text/calibrate.sh) finds the `--scale` where the installed network's loss is lowest. See [TRAINING.md](../docs/TRAINING.md).
  `cd tools/binpack-text && cargo build --release && cd ../..`, then `tools/binpack-text/calibrate.sh FILE.binpack [NET] [STARDUST]`
- [`train_speed.py`](train_speed.py): training speed of several network shapes on this machine's card, one after the other, on the same records.
  `python3 tools/train_speed.py RECORDS.bin [SECONDS]`
- [`step_compare.py`](step_compare.py): the old training step against a new one, with the same loss and gradients, and how long each takes. It pauses the running trainer `PID` while it measures. Its paths are those of the rented machine (`/workspace/...`).
  `python3 tools/step_compare.py PID`

## Books

- [`fair_book.py`](fair_book.py): makes, checks and cleans books of fair openings. Every opening in a book for matches must be level; `check` names those that are not. `books/level.txt` (2,685 openings on which v5 and Stockfish 19 agree) is for matches, `books/fair.txt` (v5's word alone) for tuning, where Stockfish may have no say.
  `OPTIONS="EvalFile=v5.nnue;Hash=32" python3 tools/fair_book.py check ENGINE books/level.txt`
- [`natural_book.py`](natural_book.py): a book of natural, level openings, as in `books/natural.txt`. Each line starts from an opening in `books/openings.txt`, is carried on to 6 to 10 moves a side, and is kept if a deeper search gives White between -40 and +60 centipawns.
  `python3 tools/natural_book.py ENGINE PER_LINE OUT [SEED]`

## Matches and ratings

- [`quick.sh`](quick.sh): the standard strength check. All cores, CCRL-like games (40 moves a minute, `books/level.txt`, 256 MB of hash), stopping as soon as the SPRT decides. `BASE` picks another baseline network, `THREADS` limits the cores, `TC` changes the clock, `MS` plays a fixed time a move for a fast screen, and `SF` plays Stockfish at that Elo.
  `tools/quick.sh new.nnue` or `SF=3190 tools/quick.sh new.nnue`
- [`v5_games.py`](v5_games.py): games of v5 copies against other engines on the rented machine, one game to a core, and a report of the results. Its paths are those of that machine (`/workspace/...`).
  `python3 tools/v5_games.py play DIR NET MINUTES foe:kind:pairs...` and `python3 tools/v5_games.py report DIR`
- [`performance.py`](performance.py): the rating at which v5's results against CCRL-rated engines are the most likely, with a 95% range from resampling pairs. `KIND` is `blitz` by default.
  `python3 tools/performance.py DIR [KIND]`
- [`record_v5.py`](record_v5.py): writes the games, results, ratings and training curves of version 5 and the small network into [docs/records/v5](../docs/records/v5).
  `python3 tools/record_v5.py GAMES OUT NAME=TRAINING-LOG [NAME=TRAINING-LOG ...]`
- [`study_games.py`](study_games.py): where games against other engines were won and lost: when each side saw it, depth and time by stage, clock left, and falls in v5's own score.
  `python3 tools/study_games.py DIR [KIND]`

## Search measurement and tuning

- [`fixed.py`](fixed.py): positions searched to finish a set depth, one thread, the same positions, and the ratio to the first engine.
  `python3 tools/fixed.py POSITIONS COUNT DEPTH ENGINE[,Option=Value]...`
- [`ladder.py`](ladder.py): positions needed to finish each depth next to a reference engine (the first one given), and the depth each engine reaches after a given number of positions.
  `python3 tools/ladder.py POSITIONS COUNT DEPTH REFERENCE ENGINE[,Option=Value]...`
- [`regret.py`](regret.py): how good the moves a search picks are. Both versions pick a move in the same positions, and where they differ a much deeper search judges both moves.
  `python3 tools/regret.py positions ENGINE --book books/fair.txt --count 4000 --out pos.txt`, then `pick NAME ENGINE pos.txt`, `judge ENGINE pos.txt --nodes 1000000` and `report pos.txt BASE`
- [`regret_tune.py`](regret_tune.py): tunes search settings by the moves they pick, with SPSA on paired positions, using `regret.py`'s judge. It sets them through a UCI option `Knobs`, which the present engine does not have.
  `python3 tools/regret_tune.py ENGINE JUDGE pos.txt params.txt --dir lab --hours 11 --nodes 50000`
- [`tune.sh`](tune.sh): measures which way each of the 41 learned search settings should go for a network, and takes one careful step. Run it for every new network. It was not run for v5 until January 2027.
  `tools/tune.sh v5.nnue 2`
- [`pruning_step.py`](pruning_step.py): new pruning weights from the files of `stardust pruning-slopes`, added up.
  `python3 tools/pruning_step.py nets/stardust.prune NUDGE STEP slopes*.txt > new.prune`

## Network and input checks

- [`inputs.py`](inputs.py): every input of `src/inputs.rs`, written a second time from its description, compared with the engine on the positions of a file. With `--wide yes` for the engine and a third argument `wide`, it checks the rows of `src/behind.rs` too.
  `stardust inputs-list --positions FENS > LIST`, then `python3 tools/inputs.py FENS LIST`
- [`attack_pairs.py`](attack_pairs.py): the same for the attack inputs of `src/pairs.rs`.
  `stardust attack-pairs-list --positions FENS > LIST`, then `python3 tools/attack_pairs.py FENS LIST`
- [`behind.py`](behind.py): the inputs of `src/behind.rs`, written a second time from its description. Used by `inputs.py`, not run on its own.
- [`big_check.py`](big_check.py): the trainer's inputs for `--kings squares`, compared piece by piece with a slow second version on random records.
  `python3 tools/big_check.py RECORDS.bin [N]`
- [`big_net_check.py`](big_net_check.py): the trainer's big network: its lookups and gradients against plain ones, and the saved file against the network it came from.
  `python3 tools/big_net_check.py RECORDS.bin`
- [`verify_big.py`](verify_big.py): whether the engine (`stardust nnue-eval`) and the trainer give a v5 network file the same scores.
  `python3 tools/verify_big.py ENGINE NETWORK RECORDS.bin [N]`
- [`byte_test.py`](byte_test.py): what storing the piece rows in one byte costs, as held-out loss, for a trained king-bucket network (`SDNNUE03`).
  `python3 tools/byte_test.py NETWORK RECORDS.bin [N]`
- [`as_big.py`](as_big.py): rewrites a small 768-row network as a v5 file with zeros in every new row, to time the new inputs. Both outputs score every position alike.
  `python3 tools/as_big.py SMALL.nnue BIG.nnue SAME-WEIGHTS-SMALL.nnue`

## Speed and builds

- [`pgo.sh`](pgo.sh): builds Stardust with profile-guided optimisation into `target/pgo/release/stardust`, and fails if the bench changes. Needs `llvm-profdata` (set `PROFDATA`, or `rustup component add llvm-tools`).
  `tools/pgo.sh`
- [`net_cost.py`](net_cost.py): times the same searches with several networks, best of three.
  `python3 tools/net_cost.py NODES FENS ENGINE[,ENGINE] NAME=FILE [NAME=FILE ...]`
- [`speed-cpu.py`](speed-cpu.py): positions searched per second of processor time against Stockfish, one thread each, first alone and then with a copy on every core. It reads its positions from `tools/visited-sample.txt`, which is not in the repository, and uses `/proc`, so it runs on Linux.
  `python3 tools/speed-cpu.py ENGINE STOCKFISH NET.nnue...`

## Attacks on the engine

`checks/` tries to break the program; run them all before a release. They found most of the faults mended on 2 January 2027. Each prints only what is wrong. Two need another engine as referee (`REFEREE=stockfish`).

- `python3 tools/checks/fuzz.py ENGINE`: odd input, tiny clocks, `stop` and new options in the middle of a search.
- `python3 tools/checks/truth.py ENGINE NET 9 1`: are the lines it prints legal, and the mates it announces real? Chess960 included.
- `python3 tools/checks/tables.py ENGINE NET SYZYGY_FOLDER`: no answer before `stop` or `ponderhit`; won endings are won in every mode.
- `python3 tools/checks/perft.py ENGINE 60 1`: the same legal moves as the referee in random positions, for 60 seconds.
- `python3 tools/checks/pgn.py GAMES.pgn`: is every saved move legal, and does each result fit the last position?
- `python3 tools/checks/state.py STATE.pt NET.nnue`: is every number in a network's file the one in its training state?
