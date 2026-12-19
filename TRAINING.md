# Training Stardust

Stardust has two learned models, and both train on Kaggle's free compute (5 CPU notebooks at a time, 30 GPU hours a week). `kaggle/launch.py` drives everything from your own machine with the [Kaggle CLI](https://github.com/Kaggle/kaggle-api):

```bash
pip install kaggle && kaggle auth login
python3 kaggle/launch.py status
```

Use a Kaggle account with notebook Internet access and GPU access for the
training runs. Run the examples from the repository root.

## Data rule

Training data has three sources: Stardust's self-play, Lichess games scored by Stardust's own search (`score-games`; Lichess supplies only positions and results), and, from December 2026, Leela Chess Zero's public training data with Leela's own evaluations, the data Stockfish's networks are trained on. Leela data is far larger and more varied than anything Stardust can generate on free compute. Stockfish's evaluations are never used.

## Score Lichess games

The [games notebook](kaggle/games.ipynb) streams one month of rated standard
games from the [Lichess open database](https://database.lichess.org) on a CPU.
A seed selects the month: `1` is January 2023, `2` is February 2023, and `13`
is January 2024. Only choose months already available in the database.

```bash
python3 kaggle/launch.py games 1 2
python3 kaggle/launch.py status
```

Each run feeds `FEN|result` lines to `stardust score-games`, which scores
positions using Stardust's own search. Lichess provides the games and results,
not the evaluations. Output parts are named `games-SEED-PART.bin`. Leave the
notebooks' outputs on Kaggle: `launch.py train` adds the completed `games`
and `gen` runs as notebook inputs for evaluation-network training.

To run the notebook manually, upload `kaggle/games.ipynb`, choose **Accelerator:
None**, turn **Internet** on, choose the `SEED` in the first code cell, and
select **Save Version → Save & Run All**. Use a new seed for a different month.

## Leela data

Leela-scored training files in Stockfish's `.binpack` format (for example
`xushawn/test80-bt4-relabel` or `vondele/linrock_relabel_1` on HuggingFace) become
Stardust records with `tools/binpack-text`, a separate program because the
`sfbinpack` crate it uses is GPL-3.0. It never goes into the engine:

```sh
cd tools/binpack-text && cargo build --release && cd ../..
tools/binpack-text/calibrate.sh month.binpack     # pick the scale with the lowest loss
tools/binpack-text/target/release/binpack-text --keep 4 --scale S month.binpack \
  | target/release/stardust convert --data - --out month.bin
```

It drops search-tree samples, positions without a score, the first 16 plies and
scores beyond 10000 raw units, and keeps one in `--keep` of the rest at random;
`convert` then drops positions in check and capture or promotion moves. One core
handles about 330,000 positions a second.

Calibrate every dataset: binpack scores are not centipawns, and the right
`--scale` differs between datasets (on nnue-pytorch's Stockfish-scored sample it
is about 450-500, not the 304 of Stockfish's own conversion). Wrong scales make
the targets too confident or too timid. Only Leela-scored files are used, never
Stockfish-scored ones (`nodes5000pv2_UHO`, `data_d9`, `dfrc_n5000`).

[Leela Chess Zero's data announcement](https://lczero.org/blog/2021/06/the-importance-of-open-data/)
links the ODbL 1.0 for the database and the Database Contents License for the
individual contents. Keep the ODbL and Leela Chess Zero attribution when
publishing converted datasets.

When releasing a network trained with this data, including a warm start from
a Leela-trained checkpoint, put the credit next to the network download or in
the release notes for the binary that embeds it. Name the actual data source
and link the Leela Chess Zero data notice. For example:

> This network was trained in part on public training data from the Leela
> Chess Zero project (ODbL 1.0):
> https://lczero.org/blog/2021/06/the-importance-of-open-data/

The research behind this is in the project's local notes
(`data/reports/NNUE training with Leela data.md`).

## Train the search-worthiness model: the move pruner (first priority)

This model is the project's main lever. It looks at the position after each
candidate move and says **explore** or **prune**: pruned moves are not searched,
explored moves get the full search. Its value is the depth it buys in the lines
that matter. It gets most of the CPU: one Kaggle slot runs rounds, the other
four label moves. It is a separate model and label format, not another source
of evaluation-network positions.

The model improves in **rounds** of about two hours, each judged against the last, so the hypothesis is tested several times a day:

1. **Label moves** ([labelling notebook](kaggle/worth.ipynb), `launch.py harvest SEED...`,
   2 hours on CPU). `stardust gen-worth --decide 4` takes every 4th position of
   fast self-play games (not in check, not already decided), searches it to
   depth 16 (score V), then searches every legal move to depth 15 with a null
   window at V − 50. A move is *worth exploring* when it scores at least V − 50,
   that is, when a deep search keeps it within half a pawn of the best move;
   about one move in eight is. The position's search fills the hash table, so
   each move's search is cheap: about 240,000 labels an hour per core in
   openings, fewer in complex middlegames (a move needing more than 4 million
   nodes is left unlabelled). Records hold the position after the move and are
   tagged `0xE0 | depth` in byte 31.
2. **Run a round** ([round notebook](kaggle/worth-round.ipynb),
   `launch.py worth-round N`). It labels for another half hour itself, trains on its
   own move labels and every finished harvest and earlier round (at most 30
   million, 15 minutes, starting from the champion), checks each version's nodes and agreement with a
   deeper search at depth 13 on 40 positions, one version per core (`stardust depth-check --mode 6`,
   which also prints plain search one ply less as the bar to beat), screens the
   threshold versions against no model at 10+0.1, then plays the best at 60+0.6
   against round N-1's champion and against no model, with `WorthMode=6` (StarWanderer: the model instead of the hand-written move pruning; rounds up to 7 used mode 5).
   `results.txt` has the results; `best.worth` is the champion after the round.

```bash
python3 kaggle/launch.py harvest 1 2 3
python3 kaggle/launch.py worth-round 1
# Later rounds, once the last one completes:
python3 kaggle/launch.py worth-round 2
```

**At least a million labels.** A round labels for 30 minutes, then on until it
has a million move labels in all (its own plus every earlier round's and
harvest's), for at most 90 minutes. With fewer it neither trains nor judges, and
the champion stays: nothing is concluded from small data.

**Evolution.** Each round builds on the last champion in two ways.
*Inheritance:* training starts from the champion's weights (`train_worth.py
--init`), not from the evaluator's neurons again. *Co-evolution:* the champion
plays the labelling games and picks half the labelled positions from inside its
own short searches (`gen-worth --worth CHAMPION --tree 50`), so each generation
learns about the positions its parent's search really reaches. The labels
themselves still come from the plain depth-16 search, never from the pruner.
Harvest notebooks attach the newest finished round for its champion. A round's
model becomes champion only if it beats no model (and the last champion).

**Thresholds.** `kaggle/train_worth.py` sets the prune threshold so that at
most `--dead-miss` of the worth-exploring moves are pruned, and the explore
threshold so that `--recall` of them are explored (0 turns explore off).
`--grid` writes more versions for games to choose from.

**A small local gauge.** `scripts/worth-small.sh` labels and trains a model
about 16 times smaller on this machine only, one core at a time: 32 neurons per
side instead of 512, then the same two hidden layers (32, 32) and one output
(about 225,000 weights against 3.6 million, a 409 KB file against 6.5 MB). It
answers quickly whether a label or threshold change helps at all before a
Kaggle round spends two hours on it.

**Earlier: node-level verdicts (retired).** The first designs judged whole
nodes, not moves: worthy (no pruning), dead (searched 1–2 plies shallower) or
unsure, with labels from `--decide 1` (one node per search), `2` (harvested
from iterative deepening; biased, because only about 5% of nodes are revisited
at both depths, the stable ones) and `3` (probed in place). In depth checks
every version did no better than cutting the same share of nodes at random,
and worse than plain search one ply less (PAPER.md §6.3). `WorthMode` 0 to 4
and the older label kinds still work, as a baseline.

For manual runs, turn **Internet** on in both notebooks. For `worth.ipynb`,
use **Accelerator: None** and change `SEED` for each label run. For
`worth-train.ipynb`, use **Accelerator: None** and add the completed labelling notebook
outputs as inputs before it starts; otherwise the notebook cannot find any
`worth-*.bin` files.

Download `stardust.worth` from the training notebook's output. The notebook
ends with a fast screening match; use the same evaluation network for both
engines to isolate the effect of the worth model in a local long-game test:

```bash
BASE=nets/stardust.nnue scripts/quick.sh nets/stardust.nnue stardust.worth
```

The candidate uses `WorthFile`; the baseline does not. The script defaults to
60 seconds plus 0.6 seconds per move. The default baseline in other invocations
is the archived 512-wide evaluation network.

## The NNUE evaluator

```bash
python3 kaggle/launch.py gen 1 2          # self-play positions (CPU)
python3 kaggle/launch.py games 1          # a month of strong Lichess games, scored by Stardust (CPU)
python3 kaggle/launch.py train 8          # continue the installed network on all data so far (GPU hours)
```

Training starts from `nets/stardust.nnue`, so every hour improves an engine that is already strong.

## Testing and installing

Long games decide. Fast games are only screens: a result at 20 ms has reversed at longer time controls before.

```bash
scripts/quick.sh new.nnue                       # vs the base network, 60+0.6, SPRT
BASE=nets/stardust.nnue scripts/quick.sh nets/stardust.nnue new.worth # isolate the worth model
SF=3190 scripts/quick.sh                        # vs Stockfish at UCI_Elo 3190
```

Install a winner as `nets/stardust.nnue` (or the worth file), commit and push. After a new network, `scripts/tune.sh` (or `launch.py tune`) retunes the 41 search settings in `nets/stardust.prune`.
