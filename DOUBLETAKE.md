# Doubletake: a network that knows when to look again

An experimental evaluator (file format `SDNNUE07`), built beside the installed
network, which stays the default until Doubletake beats it in long games.

## The idea

An alpha-beta search rarely needs a position's exact score. It asks whether the
score lies above beta, below alpha, or between them. A quick evaluation that
lands far outside the window has already answered; a slower, better one would
only confirm it. One that lands close to the window has not.

Stardust's network already predicts its own error. Doubletake uses that
prediction to decide where to spend time:

1. **The glance.** The installed network, on every position: a score `s` and its
   expected error `u`.
2. **The gate.** If `s` lies further than `k × u` outside the window, the glance
   is the answer. `k` is the UCI option `LookAgain`, in percent (100).
3. **The second look.** Otherwise a deeper network, with inputs the glance does
   not have, corrects both the score and the expected error.

Knowledge that is too slow for every position may then still pay for itself.
Threat inputs show the problem: evaluated on every position they lowered the
loss by 8% but made the engine 14% slower, and lost 11.6 ± 9.5 Elo.

## How often it looks twice

Counted in the installed engine's fixed benchmark (209,842 evaluations in the main
search and 186,186 in quiescence, not in check):

| k | 0.25 | 0.5 | 0.75 | 1 | 1.5 | 2 | 3 |
|---|---|---|---|---|---|---|---|
| main search | 8.5% | 16.3% | 25.0% | 33.4% | 49.7% | 63.6% | 76.7% |
| quiescence | 10.0% | 18.3% | 26.0% | 33.0% | 48.6% | 63.8% | 80.9% |

Up to k = 1.5 the share grows in proportion to k. Near the window, then, all
distances are about equally common, and a position's chance of a second look is
proportional to its `u`. Training uses this (below).

## The network

```
glance        768 x 8 king buckets -> 1024 per side -> 8 buckets x 2 outputs   (SDNNUE03, unchanged)

second look
  relations   every piece that attacks or defends another piece:
              attacker (12) x victim (12) x victim's square (64) = 9216 rows
              -> 128 per side, int8, summed from scratch (about 14 to 54 rows)
              -> pairwise product, 64 per side
  inputs      the glance's 2 x 1024 squared neurons, and the 2 x 64 above, int8 in 0..127
  head        2176 -> 16 (clipped, and clipped squared) -> 32 -> 2, one for each of the 8 buckets
  output      added to the glance's score and expected error
```

- The relations are never updated incrementally: positions that need only a
  glance pay nothing for them.
- The first layer is shared, so the second look starts from work already done.
- The last layer starts at zero, so an untrained Doubletake plays exactly like
  the network it was made from (tested, and checked over 5.9 million nodes).

A second look takes about 0.9 to 1.0 microseconds, a glance about 0.2 (Apple M2,
blank network, on a busy machine). Per node, the engine executes 22% more
instructions with k = 0.5, 36% more with k = 1, and 88% more when it always looks twice.

## Training

`kaggle/train_gpu.py --arch doubletake`, on Leela-scored positions.

- **Stage 1, `--freeze`:** the glance is not touched. Only the second look
  learns, so any gain is its own, and the old network remains inside the file
  bit for bit.
- **Stage 2:** both learn together, on the mean of their two losses.
- **Each position's second-look loss is weighted by `u`**, because that is how
  often search will ask about it.

`scripts/doubletake_check.py` compares the trainer with the engine on a
network with random weights before every run, and stops the run if they disagree.

## What would count as success

1. The second look's held-out loss is clearly below the glance's.
2. At equal nodes, Doubletake beats the installed network.
3. At 60+0.6 it passes an SPRT [0, 5]. Only this puts it in the engine.
4. The gate itself matters: gating on `u` beats a fixed margin that looks again
   equally often, and beats always looking twice. Without this the idea fails,
   even if the network is stronger.

## What is new and what is not

- *Lazy evaluation* is old: hand-written evaluations skipped their costly
  terms when the cheap ones lay outside the window by a fixed margin
  ([Chess Programming Wiki](https://www.chessprogramming.org/Lazy_Evaluation)).
- Stockfish has used a small and a big network, chosen by the size of the score
  or material balance, not by the window.
- Networks that stop early when they are confident are common in other fields.
- Not found in a first, short search of the literature: a gate that compares
  the search window with the *network's own predicted error* for that position,
  and training the second stage in proportion to how often that gate opens. A thorough
  search is needed before claiming this in the paper.

## Later

- A third level, consulted very rarely: a small transformer over the pieces.
- Training the second look on the positions that decided a wrong search result
  (`stardust blame`).
- A better question than "how large is the error": "how likely is the second
  look to change the answer".

## File format `SDNNUE07` (little endian)

| Field | Type |
|---|---|
| magic `SDNNUE07`, then an `SDNNUE03` file without its magic | |
| relation weights [9216][128] | i8, scale 255 |
| relation biases [128] | i16, scale 255 |
| L2 weights [8][2 x hidden + 128][16] | i8, scale 64 |
| L2 biases [8][16] | f32 |
| L3 weights [8][32][32], biases [8][32] | f32 |
| output weights [8][2][64], biases [8][2] | f32 |

`stardust second-look --net old.nnue --out new.nnue` makes a blank one.
