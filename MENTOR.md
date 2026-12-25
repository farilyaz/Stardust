# Mentor: a transformer that advises a fast network

**Status (2026-12-24): a first small training run, too small to decide (see below). No games yet.**

Stardust compares three evaluators:

| | What it is | State |
|---|---|---|
| **Basic** | the installed 1024 NNUE (`SDNNUE03`) | plays in the engine; the baseline for both others |
| **Doubletake** | the same network, with a second, deeper look where its own expected error matters (DOUBLETAKE.md) | trained once, weaker in games; to be retrained with off-game positions |
| **Mentor** | Basic everywhere, corrected by a transformer consulted at a few important nodes | this document |

## Idea

A transformer costs thousands of times more per position than an NNUE, so it cannot score every node of an alpha-beta search. But the NNUE's error is partly shared by neighbouring positions. So consult the transformer near the top of a subtree and carry its correction down:

    correction(node) = w(k) * (mentor(ancestor) - basic(ancestor)),   k = plies since the ancestor

added to the static evaluation, from the right side's view. Results are cached by position.

## The transformer

- One token per piece (piece and square), at most 32, from the side to move's view.
- Attention with a learned bias per head for "i attacks j" and "j attacks i".
- Output: the evaluation. Start at width 128, 4 layers, 8 heads: about 12 million multiply-adds a position (`lab/lab.py`, 22 pieces), against a few thousand for Basic. Consulted once per several thousand nodes it should cost roughly a tenth of the search time; that is an estimate to be measured.

## What is known

On 120,000 consecutive positions of Leela games, half of the games to fit `w`, half to score it, reduction of Basic's squared error:

| plies later | perfect mentor | Doubletake's second look as mentor |
|---|---|---|
| 1 | 22.7% | 2.1% |
| 2 | 21.4% | 3.1% |
| 4 | 11.7% | 1.6% |
| 8 | 6.3% | 1.0% |

So the mentor must be much more accurate than Doubletake. These are game positions: carrying a correction into the bad moves of a search tree is untested, and correction history already captures part of the effect.

## Steps, each a chance to stop

1. Train small transformers and a small NNUE on the same positions (`launch.py lab`). Stop if the transformer is not clearly more accurate.
2. Repeat the table above with that transformer. Stop if it carries little more than Doubletake does.
3. Put it in the search and play at equal nodes, then at 60+0.6. Only a win there justifies a larger one.
4. Train at full size on Leela data, and later on Stardust's own.

## First small run (`stardust-lab-2`, 2026-12-24)

Four million positions each, the same 100,000 held out, two Kaggle T4s:

| | held-out loss | multiply-adds a position | training time |
|---|---|---|---|
| small NNUE, 128 wide | 0.00322 | 1,280 | 17 s |
| small NNUE, 512 wide | 0.00319 | 5,120 | 30 s |
| transformer, 128 wide, 4 layers | 0.00310 | 12 million | 307 s |
| the same, seeing attacks | 0.00310 | 12 million | 336 s |
| 256 wide, 6 layers, seeing attacks | 0.00310 | 71 million | 1,075 s |

For scale, on 100,000 other positions made in nearly the same way (`lab/floor.py`): a constant guess scores 0.00465, counting pieces 0.00360, the installed network (billions of positions, possibly these too) 0.00246, and nothing can score below about 0.00054, because part of the target is the game's result.

So the transformers beat the wide small NNUE by about 3%, one seed, no error bars; neither their size nor seeing attacks made a difference, which suggests that data or training length is the limit. All are far behind the installed network. Step 1 is therefore **undecided**: repeat with at least 100 million positions before going on or stopping.

## Novelty

Leela Chess Zero evaluates with transformers inside a Monte Carlo tree search, and attention biased by board geometry is known (Chessformer, arXiv 2605.19091). One quick search found no engine that carries a transformer's correction through an alpha-beta subtree. That is not a literature review; do one before claiming novelty.

## Full training (from 2026-12-25)

The user chose to train all three architectures at once on a rented GPU, about $3 each, instead of
waiting for the free 100-million-position run. `scripts/train-three.sh` makes the data first, then
gives Basic, Doubletake (both looks trained together) and Mentor the same positions and hours, with
a share of odd positions, and reports each on the same held-out positions. Mentor
(`train_gpu.py --arch mentor`) is 128, 256 or 384 wide: the widest that still sees 600 million
positions in its hours, measured on the machine. It is saved as plain weights;
`python3 lab/export_mentor.py mentor.weights stardust.mentor` turns them into the engine's file.

## In the engine (branch `mentor`, 2026-12-25)

`src/mentor.rs` runs the transformer; the UCI option `MentorFile` turns it on. Without a file the engine is
unchanged (bench 597243). One question takes on an M2: 128 wide with 4 blocks 0.45 ms, 256 with 6 blocks 1.9 ms,
384 with 8 blocks 5.3 ms.

Asking at every node with 12 or more plies left already took 45% of the speed at 128 wide and 73% at 256. So
questions have a budget: only with at least `MentorDepth` (8) plies left, and at most one every `MentorEvery`
nodes (by default from the network's size: 7,500, 45,000 and 135,000). Measured cost at all three sizes: 7 to 13%
fewer nodes a second. The asked node takes `MentorWeight` (50) percent of Mentor's difference from the network's
score, and each ply below it `MentorFade` (90) percent of its parent's, with the sign turned. These two are guesses,
to be fitted with the trained network by the table above. `lab/check_mentor.py` compares the engine's numbers with
the trainer's.
