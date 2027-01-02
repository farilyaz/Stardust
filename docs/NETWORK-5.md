# The v5 network: design

Decided on 28 December 2026. Goal: the strongest network we can train, at most 200 MB, first for 10 billion positions, then for 500 billion or more while it keeps improving. It was trained from 28 to 30 December 2026 and stopped at 100 billion; results are in [EXPERIMENTS.md](EXPERIMENTS.md), and the code is in `main`. The text below is the design as decided, with measurements added since.

![The v5 network](../assets/paper/network-5.svg)

## Layout

Every side sees the board as its own: own pieces first, mirrored when its king stands on files e to h.

| Input | Rows | At one byte a weight | Origin |
|---|---|---|---|
| Piece on a square, for each king square and each of 4 classes of opposing material | 90,112 | 92.3 MB | King squares: Stockfish and others. Material classes: Triumviratus, then Stockfish 18 to 20, each with its own classes |
| Attack pairs: which piece attacks or protects which, from where to where (`src/pairs.rs`) | 54,236 | 55.5 MB | Known in most top engines; the numbering is ours |
| Exchange verdicts: on this square, this piece is lost, or its exchange is even | 1,280 | 1.3 MB | Our form, after our en-prise inputs of December. Relatives: Giraffe (2015) gave its network the cheapest attacker and defender of each square; Monty's move network marks each piece as attacked, defended or both |
| Pawn pairs on the same or neighbouring files, and passed pawns | 1,584 | 1.6 MB | Pawn pairs: Pawnocchio. Passed pawns: Triumviratus |
| Material of both sides as a whole | 2,998 | 3.1 MB | Proposed by lucario6607 for Stockfish in 2026 |
| **Total** | **150,210** | **153.8 MB** | |

Then 1,024 neurons a side, pairwise products, 32 neurons, 32 neurons, and two outputs: the score and **how wrong it may be**. The second steers our pruning and is ours. The small layers exist 32 times, chosen by the number of pieces and by who has a queen.

The exact numbering is at the top of `src/inputs.rs`; `tools/inputs.py` is a second version, alike on 5,000 positions. On average 64 rows are on for a side, and a legal move changes 10.7: 2.07 of the pieces, 6.03 attack pairs, 0.96 verdicts, 1.45 pawn pairs, 0.03 passed pawns, 0.14 material (1,000 positions; 5.1% of moves change the king square or material class instead, which recounts the piece rows).

## Which inputs earned their place

Tested on 4,886 positions not in check, where version 3's evaluation can be compared with a search of a million positions. How much more of its squared error does a simple linear fit explain with each addition (10-fold, neighbouring positions kept together, 95%)?

| Added | Explains more |
|---|---|
| Exchange verdicts (lost, even), over the score alone | **+1.49% ± 1.08%** |
| Value of the best capture, over the score alone | +2.40% ± 1.49% |
| Value of the best capture, over the verdicts | +1.21% ± 1.13% |
| Quiet forks one move away, over the verdicts | −0.01% ± 0.27% |
| Protected but attacked more often, over the verdicts | −0.13% ± 0.05% |
| Protected only by pinned pieces, over the verdicts | −0.02% ± 0.49% |
| One piece protecting several, over the verdicts | −0.13% ± 0.07% |

Quiet checks, trapped pieces and single quiet threats gave nothing either (−0.04% to −0.11% over the score, first test without margins). So the verdicts stay and the rest is left out. Limits: a linear fit; positions where our test versions disagreed about the move; the attack pairs may already carry part of what the verdicts say, which only the training test can show.

A larger test on 3 January 2027, with the finished network and 1.6 million positions, is in [EXPERIMENTS.md](EXPERIMENTS.md#which-inputs-matter-to-version-5-3-january-2027): version 5 uses all its families, attacks on queens and rooks least, and sees neither empty squares nor how long nothing has been captured.

## Speed so far, and how weights are stored

Same searches (40 of 40 alike), 50,000 positions each, Apple M2, zeros in the new rows, against the same weights without the new inputs (which also have 16 neurons in the first small layer instead of 32):

| Version | Time |
|---|---|
| First version | x2.54 to x2.57 |
| Rows fetched as soon as their numbers are known | **x2.26 to x2.29** |
| Also keeping a sum for each block of piece rows | x2.31: no gain, left out |

On 28 December the search for changed rows was rewritten: a move's changes are found once for both sides, pawn pairs only for pawns that changed, and attack numbers without branches. The same searches (40 of 40, 100,000 positions each, two runs) take **8% less time** than before it, measured on the M2 against the version in the last row. On a PC, finding and numbering the rows had cost more than adding them.

On a PC (i5-14600KF, one fast core, the 1 billion network) that saves 4 to 8%. Asking the processor early for only the first line of a row, not all 16, saves a further 8% there (three runs: x0.919, 0.919, 0.923) and nothing on the M2 (x1.008, 0.992, 1.000), with the same searches.

Also tried and left out: one update over several moves, passing over positions nobody asked for. It saves 0.3 to 1.1% if a position is worked out once a second line needs it, and costs 28 to 30% if it never is.

The 32 neurons cost about x1.21 of this (measured on another trained network). In real searches an update touches 15.2 rows a side, not the 10.7 of an average legal move: captures are searched more often, and 10% of updates change the block of piece rows. With all new rows in cache it would still be x2.22, so what remains is arithmetic, not waiting for memory.

Not worth building: guessing the score after a capture from the position before it plus the piece taken, to spare the network. Over 100 positions of 50,000 each the guess misses by 114 points on average; with a margin of 100 it would replace 3.9% of all network calls and be wrong about beta in 5.2% of those.

Piece rows are stored in steps of 8 (header byte 19 = 3): 27 to 28% of the first-layer weights of our trained networks do not fit one byte at step 1. Scores change by 5.6 points rms with steps of 8, and by 172 with weights cut at one byte (networks not trained for either).

## Why 1,024 neurons and not more

More inputs cost little: only the rows that change are read. More neurons make every row and every evaluation longer. Triumviratus measured −11% speed for 1,536 neurons and −20% for 2,048, against −7.5% for four times the piece rows. Stockfish went from 3,072 back to 1,024 when it added attack inputs.

## What the attack pairs cost (measured)

40 positions, 100,000 positions searched each, hash 64 MB, Apple M2, best of 3. The attack rows held zeros, so every version searched the same positions.

| Network | Neurons the attack rows reach | Million positions a second | Time |
|---|---|---|---|
| Main (v3) | none | 1.96 | ×1.00 |
| Main | 256 | 1.49 | ×1.32 |
| Main | 512 | 1.39 | ×1.42 |
| Main | 1,024 | 1.21 | ×1.62 |
| 1,024 → 16 → 32 | none | 1.56 | ×1.00 |
| 1,024 → 16 → 32 | 1,024 | 1.07 | ×1.46 |

- Half of the cost is there at 256 neurons already: finding the changed pairs and fetching their rows. That is what to make faster first.
- ×1.62 time is about 1.7 plies at our rate of growth (56,000 positions to depth 14, 175,000 to depth 18).
- The network must repay it. In our move check, four times the positions are worth about 7 per 1,000 moves, so ×1.62 costs about 2.5. Stockfish's search with its own network chose moves 6 (our judge) to 12 (its judge) per 1,000 better than ours at equal positions, and most of that gap is the network.
- Not measured yet: PC processors, and several copies running at once. Both are harder on a large table.

## A cheap first look (measured, for later)

If the score from the pieces alone is already far enough above the window, the attack rows need not be read. Our network's own expected error says what "far enough" is. Counted on the 122,000 evaluations of the bench: a distance of 2 expected errors would settle 18.5% of them, 3 would settle 8.6%. Useful, but not the main lever.

## Tested elsewhere and left out

- Pinned pieces, the squares around the king and safe squares: none beat a placebo of equal size (lucario6607, nettest pull request 1).
- Attacks through a piece (x-rays): used by Coda; gain not published.

## What could be new enough for a paper

1. The combination: verdicts next to full attack pairs, with a test of what each adds. The single parts are known or have relatives.
2. A network that states its own expected error, used by the pruning and by the first look.
3. An honest account of a small budget: strength against positions trained, and against speed.

## The first run: 10 billion positions

*What happened: the full network trains alone, because two at once learn fewer positions a second together than one. The author decided the same day to go on to 50 billion. The plan as written before the start:*

Two networks side by side on one card, the same except that one lacks the exchange verdicts. Their difference tests claim 1.

Before paying:

1. Engine and trainer give identical inputs and scores.
2. The speed on a PC processor is known, alone and with several copies running.
3. The whole script has run free on Kaggle, and the price per billion positions is measured.

**Success:** winning games at equal time against v3's network. Triumviratus's comparable network was still 86 Elo behind its own predecessor after 45 billion positions, so a loss after 10 billion would not end the plan. The slope decides: a checkpoint at 2.5, 5 and 10 billion, compared at equal positions and at equal time.
