# Mentor: a transformer that advises a fast network

**Status (2026-12-24): design. Nothing here has been trained at size or played a game.**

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

## Novelty

Leela Chess Zero evaluates with transformers inside a Monte Carlo tree search, and attention biased by board geometry is known (Chessformer, arXiv 2605.19091). One quick search found no engine that carries a transformer's correction through an alpha-beta subtree. That is not a literature review; do one before claiming novelty.
