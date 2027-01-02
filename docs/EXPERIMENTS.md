# Network experiments

Every network shape and training idea we have tried, what came out, and why we think so: version 4 first, everything before it in section 7. Failures stay in: they decide where the next money goes, and the paper will need them. Details and method are in [RESEARCH-V4.md](https://github.com/farilyaz/Stardust/blob/v4/RESEARCH-V4.md) on branch `v4`; search experiments are in [AGENTS.md](../AGENTS.md) and [BRANCHES.md](archive/BRANCHES.md); money is in [SPENDING.md](SPENDING.md).

**How to read it.** "Error" is the held-out loss on game positions no network trained on; lower is better. Errors are only comparable within one table, because the test positions differ. Margins are 95%. Games at a fixed number of positions a move ignore speed, so a slow network does better in them than on a clock. A shape marked *paused* lost under the conditions given; it was not trained long enough to say what it could become.


## Faults and speed, 2 January 2027

**How unfair were our openings?** v5's score after 100,000 positions, for every opening:

| Book | Openings | Average distance from level | Over 50 | Over 100 | Over 200 |
|---|---:|---:|---:|---:|---:|
| `varied.txt` (retired) | 1,000 | 75 centipawns | 80% | 16% | 1% |
| `natural.txt`, before cleaning | 1,000 | 16 | 4% | 0% | 0% |
| `openings.txt` (the Arena) | 50 | 11 | 0% | 0% | 0% |

Every opening was played with both colours, so earlier results lean to neither engine; but pairs that one colour won twice said nothing. One judge is not enough: of 4,000 openings that v5 called level to within 40 centipawns, Stockfish 19 put 14% more than 75 away. `books/level.txt` holds the 2,685 on which both agree.

**Speed ideas that change no move, v5's network, least processor time of several runs on an M2.** None is adopted.

| Idea | Middlegame | Endgame |
|---|---:|---:|
| Four times more remembered scores (16 MB a thread) | +1.1% | |
| Eight times more | +1.7% | |
| Update the first layer straight to the position wanted, leaving out those in between | −31% | |
| The same, but always through the parent position | −1.9% | −2.0% |

Leaving out the parent is slow because all its other moves then start from far away. 36% of v5's time goes into these updates: about 17 rows a side for a move, and full rebuilds are only 6% of the rows.

**Attacks that found nothing.** 248,654 random positions from ordinary and Chess960 games: the same legal moves and the same counts as Stockfish, 368 million moves in all. 3,620 printed lines of v5 with 1 and 3 threads: every move legal, every announced mate real. 8,850 moves of 64 saved games: all legal, all results right.

## Do the old search settings suit v5? (2 January 2027)

The 41 numbers in `nets/stardust.prune` bend the hand-written pruning rules. They were learned in December with version 3's network, and nobody had checked them with v5. v5 with them against v5 with the plain rules, 10,000 positions a move, `books/level.txt`:

| Games | Score for the 41 settings | Elo |
|---:|---|---:|
| 600 | +212 =316 −72 | +82.6 ± 18.3 |

They carry over well and stay. They are also worth a lot, so measuring them again for v5 is worthwhile; that is running.

**The nudging had a fault of its own.** After 4,000 games the largest effect among 18 dials was 1.3 standard errors, which chance alone gives. The script still moved seven dials, as anything beyond one error counted, and kept the new set although it scored −8.7 ± 20. Now a dial moves only beyond 2.5 errors, and the new set stays only if it scores better. The 4,000 games are kept: held still, the rounds add up.

## Is v5's file what was trained? (2 January 2027)

Saving faults once cost the compact networks 40.7 ± 19.5 Elo and version 3 22.4 ± 10.1, so v5's file was compared with its training state, number by number (`tools/checks/state.py`). All 154,939,104 numbers are equal after the intended rounding. There is no such fault in v5.

One thing stands out: **5.9% of the second layer's weights sit at their limit**, ±1.98, which is all a byte in steps of 1/64 can hold. Training wanted them larger. Whether a wider range helps (coarser steps, or a scale for each neuron) is open, and cheap to try in a small training.

## One night on a rented card (2 January 2027)

One RTX 4090 for about $1.01. Raw data in [records/2027-01-02-rented](records/2027-01-02-rented).

**Muon and a wider second layer (E18, E21).** Four trainings of v5's design, 1.5 billion positions each, the same data:

| Training | Error at the end | Error at its best |
|---|---:|---:|
| Adam, seed 1 | 0.00482 | 0.00481 |
| Adam, seed 2 | 0.00480 | 0.00477 |
| **Muon on the hidden layers, seed 1** | **0.00472** | **0.00472** |
| Adam, seed 1, second layer up to ±3.96 instead of ±1.98 | 0.00482 | 0.00481 |

- *Muon passes the mark set beforehand:* 1.9% below the two Adams, over four times the distance between them, about 1% slower. At each one's best point it is 1.5%, a little under twice the distance there, and it is one run. Games against the better Adam decide and are being played.
- *More room fails.* The same error as Adam with the same seed. That 5.9% of the weights sit at their limit does no measurable harm in a training this short; v5 itself trained 67 times longer.

**The 41 settings for v5 (E20).** 2,940 pairs at 20,000 positions a move from `books/fair.txt`, all settings nudged by 2 at once. The squared effects add up to 77 errors where chance gives 41 ± 9, so some are real; 8 lie beyond two errors, where chance gives 2. Most say that v5 wants to cut less. A half step along all 20 effects beyond one error, against the present settings, 20,000 positions a move: **+62 =328 −62, 0.0 ± 17.8 Elo** in 452 games before the machine's time was up. No gain shown; 2,000 more games follow.

## v5 while it trains (28 December 2026)

Every match with its depth and speed, every rating, all games and the training curve are in [records/v5](records/v5).

The v5 network ([design](NETWORK-5.md)) trains on one RTX 4090 towards 10 billion Leela positions at about 500,000 a second. Its copies are tested on the slow cores and two fast cores of the same machine, one game to a core, both engines of a game on that core.

**Against v3's network, both in the new search.** Equal positions means 30,000 a move.

| Copy | Test | Games | Result | Elo |
|---|---|---:|---|---:|
| 0.67 billion | equal positions | 200 | +61 =56 -83 | -38 ± 36 |
| 1 billion | equal positions | 400 | +141 =139 -120 | +18 ± 23 |
| 1 billion, and 100 million more in small steps | equal positions | 400 | +131 =140 -129 | +2 ± 21 |
| the same | 10 s + 0.1 s | 400 | +72 =128 -200 | -115 ± 22 |
| 1.33 billion | equal positions | 200 | +82 =47 -71 | +19 ± 35 |

Level at equal positions, clearly behind on a clock: v5 searched about 0.8 million positions a second there against 2.1 million, and 3 to 4 plies less deep. The 1.33 billion copy scored +53 =37 -30 (+67 ± 51) against the compact network of v4 at equal positions.

**Against ten rated engines.** The 2.5 billion copy, 2 minutes + 1 second (CCRL Blitz's clock, not adjusted to this processor), one thread, 256 MB, five-piece tables, the same five openings with both colours, ten games each:

| Opponent | CCRL Blitz | CCRL 40/15 | v5 |
|---|---:|---:|---|
| Stockfish 19 | 3793 | 3628 | +0 =5 -5 |
| Reckless 0.9.0 | 3770 | 3620 | +0 =6 -4 |
| Berserk 13 | 3725 | 3585 | +1 =4 -5 |
| Viridithas 15.0.0 | 3679 | 3567 | +1 =5 -4 |
| Berserk 9 | 3632 | 3510 | +2 =7 -1 |
| Velvet 7.3.0 | 3614 | 3503 | +1 =5 -4 |
| Stockfish 11 | 3564 | 3491 | +2 =7 -1 |
| Koivisto 6.0 | 3488 | 3403 | +2 =6 -2 |
| Marvin 6.3.0 | 3459 | 3403 | +3 =7 -0 |
| Rice 7.0.0 (without tables) | 3483 | 3399 | +1 =9 -0 |

43.5 of 100 points. The CCRL Blitz rating that fits best is 3570, with a 95% range of 3533 to 3607 from chance alone. This is an estimate, not a CCRL rating: other hardware, other openings, few games. Every opponent got the same five openings, and Stockfish 19 scores one of them 1.3 pawns and another 0.7 pawns better for White, so they were not all level. Each opening alone gives 3543 to 3601.

What the games show: v5 made 27.5 of 50 points as White and 16 of 50 as Black, and 21 of its 26 losses came as Black. In none of the 61 draws did it score itself 1.5 pawns ahead twice in a row, while in 12 the opponent did: the draws were mostly level games or ones it saved, not wins it let slip. In losses it reached a score of 1 pawn 12 moves later than the opponent, but in wins as well, so that is mostly the smaller scale of its scores and not blindness. In the games whose logs match move for move (54), its median search was about 1.1 million positions in the first 20 moves against 3.6 million for the opponents, in the same 3.9 seconds.

 Koivisto needed a one-byte fix for a crash with a table path.

**The 5 billion copy against the same ten engines**, same clock, openings and search, ten games each (Stockfish 19 and Reckless 12):

| Opponent | 5 billion | 2.5 billion, ten games |
|---|---|---|
| Stockfish 19 | +0 =7 -5 | +0 =5 -5 |
| Reckless 0.9.0 | +0 =7 -5 | +0 =6 -4 |
| Berserk 13 | +0 =7 -3 | +1 =4 -5 |
| Viridithas 15.0.0 | +1 =8 -1 | +1 =5 -4 |
| Berserk 9 | +1 =7 -2 | +2 =7 -1 |
| Velvet 7.3.0 | +0 =7 -3 | +1 =5 -4 |
| Stockfish 11 | +1 =8 -1 | +2 =7 -1 |
| Koivisto 6.0 | +2 =8 -0 | +2 =6 -2 |
| Marvin 6.3.0 | +4 =6 -0 | +3 =7 -0 |
| Rice 7.0.0 (without tables) | +2 =8 -0 | +1 =9 -0 |

+11 =73 -20. The CCRL Blitz rating that fits best is 3594 (3566 to 3620, chance alone). On the 100 games both copies played, it made 46.5 points against 43.5: better, but not proven by so few games. With the opponents' CCRL 40/15 ratings the same blitz games give 3484 (3458 to 3509); that is not a test at 40/15.

**The 10 billion network against the same ten engines**, same clock and search, ten games each (Viridithas and Velvet 12). It is the end of the first training, with its smallest steps behind it:

| Opponent | 10 billion | 5 billion, the same games |
|---|---|---|
| Stockfish 19 | +0 =6 -4 | +0 =6 -4 |
| Reckless 0.9.0 | +0 =8 -2 | +0 =6 -4 |
| Berserk 13 | +0 =8 -2 | +0 =7 -3 |
| Viridithas 15.0.0 | +1 =9 -2 | +1 =10 -1 |
| Berserk 9 | +1 =8 -1 | +1 =7 -2 |
| Velvet 7.3.0 | +1 =8 -3 | +1 =8 -3 |
| Stockfish 11 | +4 =5 -1 | +1 =8 -1 |
| Koivisto 6.0 | +4 =6 -0 | +2 =8 -0 |
| Marvin 6.3.0 | +4 =5 -1 | +4 =6 -0 |
| Rice 7.0.0 (without tables) | +4 =6 -0 | +2 =8 -0 |

+19 =69 -16, 53.5 of 104 points against 49 for the 5 billion copy. The CCRL Blitz rating that fits best is 3633 (3606 to 3659, chance alone; 3597 to 3659 when whole openings are drawn again). Median depth 30 against 25, with 0.5 against 1.5 million positions a second.

**The 5 billion copy at CCRL 40/15's clock** (40 moves in 15 minutes, not adjusted to this processor), stopped early to make room: in the 12 games whose openings were played with both colours +4 =4 -4 (Stockfish 19 +0 =2 -2, Berserk 13 +1 -1, Berserk 9 +1 =1, Stockfish 11 +1 =1, Koivisto 6 +1 -1). That fits 3541, with a range of 3444 to 3634: too few games to say much.

**The copy at 15.5 billion, caught in mid-training**, same engines, clock and search: +17 =63 -16 in 96 games, 48.5 points; the finished 10 billion network made 51 in the same games. CCRL Blitz estimate 3619 (3587 to 3653) against 3624 (3598 to 3648, 120 games by then). No gain seen, although its error on unseen positions was lower (0.00469 against 0.00473). Its learning rate was still 0.0002, five times that at the end of the 10 billion training.

**20 billion against 10 billion.** The training was brought to its end at 20 billion as well, so both networks are finished. Straight against each other, 30,000 positions a move, varied openings, 1,000 games: +345 =377 -278, **+23 ± 12 Elo** for 20 billion. Error on unseen positions 0.00456 against 0.00473. This is the network's judgement alone at a small number of positions; games on a clock follow.

With 220 games the 15.5 billion copy stands at 3612 (3591 to 3634), and exactly level with 10 billion on the 120 games both played (60.5 points each).

**20 billion against the ten rated engines**, CCRL Blitz's clock: +44 =162 -34 in 240 games, estimate **3637** (3616 to 3656). In the first 110 games it made +21 =70 -19 and the 10 billion network +19 =72 -19: one point more, too few games to show the +23 of the direct match. Median depth 29 against 25.

| Opponent | CCRL Blitz | v5 at 20 billion |
|:---|---:|:---:|
| Stockfish 19 | 3793 | +0 =15 -9 |
| Reckless 0.9.0 | 3770 | +0 =19 -5 |
| Berserk 13 | 3725 | +1 =16 -7 |
| Viridithas 15.0.0 | 3679 | +0 =19 -5 |
| Berserk 9 | 3632 | +3 =19 -2 |
| Velvet 7.3.0 | 3614 | +8 =15 -1 |
| Stockfish 11 | 3564 | +3 =18 -3 |
| Koivisto 6.0 | 3488 | +9 =14 -1 |
| Rice 7.0.0 | 3483 | +10 =14 -0 |
| Marvin 6.3.0 | 3459 | +10 =13 -1 |
| **All** | | **+44 =162 -34** |

With more games the earlier networks stand at 3598 (3570 to 3624, 124 games, 5 billion) and 3624 (3598 to 3648, 120 games, 10 billion).

**From 25 to 100 billion** (29 and 30 December), CCRL Blitz's clock, the same ten engines:

| Positions | Estimate | 95% range | Games | Result | Error on unseen positions |
|---:|---:|---|---:|---|---:|
| 25 billion | 3619 | 3597 to 3638 | 240 | +37 =165 −38 | |
| 30 billion | 3621 | 3593 to 3648 | 100 | +16 =68 −16 | |
| 40 billion | 3633 | 3617 to 3650 | 360 | +69 =234 −57 | |
| 50 billion, finished | 3643 | 3627 to 3657 | 440 | +80 =305 −55 | 0.00439 |
| 60 billion | 3642 | 3629 to 3655 | 600 | +114 =405 −81 | |
| 75 billion | 3640 | 3618 to 3664 | 160 | +29 =110 −21 | |
| 90 billion | 3638 | 3622 to 3654 | 380 | +64 =269 −47 | |
| **100 billion, finished** | **3655** | 3624 to 3689 | 100 | +22 =65 −13 | 0.00447 |

Between 20 and 100 billion positions the estimates run from 3619 to 3655 and their margins overlap: no gain on a clock is proven after 20 billion.

| Opponent | CCRL Blitz | v5 at 75 billion | v5 at 100 billion |
|:---|---:|:---:|:---:|
| Stockfish 19 | 3793 | +0 =8 −8 | +1 =6 −3 |
| Reckless 0.9.0 | 3770 | +0 =11 −5 | +0 =7 −3 |
| Berserk 13 | 3725 | +1 =12 −3 | +1 =7 −2 |
| Viridithas 15.0.0 | 3679 | +2 =11 −3 | +0 =8 −2 |
| Berserk 9 | 3632 | +2 =14 −0 | +3 =5 −2 |
| Velvet 7.3.0 | 3614 | +4 =11 −1 | +2 =7 −1 |
| Stockfish 11 | 3564 | +3 =12 −1 | +4 =6 −0 |
| Koivisto 6.0 | 3488 | +6 =10 −0 | +5 =5 −0 |
| Rice 7.0.0 | 3483 | +7 =9 −0 | +3 =7 −0 |
| Marvin 6.3.0 | 3459 | +4 =12 −0 | +3 =7 −0 |
| **All** | | **+29 =110 −21** | **+22 =65 −13** |

At 100 billion v5 beat Stockfish 19 at this clock for the first time (White, 92 moves, from an opening about 0.9 pawns in White's favour).

**Straight against its own 20 billion network**, 1,000 games each at 30,000 positions a move: 30 billion +24 ± 13, 40 billion +28 ± 13, 50 billion +43 ± 13. Against other engines on a clock the gain is much smaller. Games between copies of one engine overstate progress.

**Slower formats.** CCRL 40/15: about 3575 (3524 to 3628) at 30 billion, 50 games, five engines; 3514 (3470 to 3557) at 75 billion, 48 games, only against Stockfish 19 (+0 =9 −7), Reckless (+1 =11 −4) and Berserk 13 (+1 =11 −4). Different opponents, so the two are not a trend. CCRL 40/2, which is Chess960: 3832 at 60 billion, 3872 (3834 to 3909) at 75, 3872 (3823 to 3920) at 90 and 3850 (3800 to 3898) at 100 billion, 98 games each, so no gain there either; its scale is higher, with a leader at 4116. At 75 billion: Stockfish 19 +0 =6 −8, Reckless +0 =5 −9, Berserk 13 +0 =10 −4, Viridithas +1 =11 −2, Berserk 9 +4 =8 −2, Velvet +2 =11 −1, Marvin +6 =8 −0. At 100 billion: Stockfish 19 +0 =5 −9, Reckless +0 =6 −8, Berserk 13 +0 =7 −7, Viridithas +2 =9 −3, Berserk 9 +0 =11 −3, Velvet +2 =11 −1, Marvin +9 =5 −0.

**A small network with more inputs** (30 December, training): 704 neurons a side, hidden layers of 16 and 32, 200,050 inputs. The 49,840 new ones say which second piece stands behind the first on a line of a bishop, rook or queen, and which pieces a king stands beside. Engine, trainer and a separate reference agree. It searches about as many positions a second as v5 (332,000 against 346,000 on a loaded processor); the new inputs cost about 18%. Error 0.00521 after 4.0 billion positions, in the middle of its training.

**A wide network with fewer inputs** (30 December, queued): 2,048 neurons a side, hidden layers of 16, 32 and 32, and 99,292 inputs: pieces by king square and by whether the opponent has a queen (45,056), and attack pairs (54,236). Engine, trainer and a separate reference agree on the inputs of 2,000 positions; after a rehearsal of 90 million positions, engine and trainer differ by 0.25 centipawns on average. Speed before training, with the small network's weights spread over 2,048 neurons, in positions per second of processor time against v5, two rounds each on a busy machine: 0.91, 0.86, 0.91 and 0.86 on fast cores (about 12% slower), 0.74 and 0.81 on a slow core (about 23% slower). The trained network has to be timed again: its weights will differ, and this stand-in does not judge like the small network, because it lacks some of its inputs.

**What v5 still does not know.** Error of the score alone on 200,000 positions of each source (29 December, no error margins computed):

| Positions, scored by | 10 billion | 20 billion |
|---|---:|---:|
| Leela games of 2023/24, BT6 (what it trains on) | 0.00314 | 0.00301 |
| Our own held-out positions | 0.00352 | 0.00335 |
| Leela games of 2025/26 (T91), BT4 | 0.00181 | 0.00187 |
| Leela games of 2021/22 (T77, T78), BT4 | 0.00331 | 0.00341 |
| Leela games after a random move, BT6 | 0.00364 | 0.00355 |
| Inside Stockfish's searches, BT6 (measured only, not trained on) | 0.00573 | 0.00562 |
| Inside our searches, scored by v3 (a tenth of the training) | 0.00463 | 0.00463 |

- The second 10 billion helped where the training data comes from, by 4 to 5%, and not on older or newer Leela games.
- The tenth from inside searches carries the scores of v3's network, which v5 has long passed. About 337 million positions, each used about seven times so far; no progress on them.
- About a quarter of the prepared positions was deleted unseen while others were used twice (calculated from the window's size).

**Changes from 50 billion on:** 67 GB more of Leela's games (2021/22 and 2025/26), about 31 to 44 billion different usable positions; unused positions first; the feed waits when the network is away. Effect on playing strength not measured yet.

**The 10 billion network at CCRL 40/15's clock** was stopped after seven games: +2 =4 -1, six of them as White. Too few for a rating.

**A faster training step.** Adding up the first layer's rows as a sparse matrix product, one table instead of two, and updating the averaged weights every eighth step: 43.1 ms instead of 61.5 ms for 32,768 positions, 760,000 a second instead of 533,000 on an RTX 4090 with nothing else running. The gradients agree to 5e-7 before rounding. 16-bit arithmetic gave no gain. It is used from 10 billion positions on.

**What costs v5 its speed.** All its new inputs together make the same search take 2.6 times as long on this PC. Keeping their rows in the fastest memory changed nothing (2.60 to 2.58), so it is computing, not waiting. Asking the processor early for every line of a row cost more than it saved: asking for the first line only takes 8% less time. A quicker way to find the changed rows gave another 4 to 8%.

**Two trainings at once do not help.** One v5 network learns 504,000 positions a second on the card, two side by side 437,000 together.

**A cool-down is not worth it.** 100 million more positions in small steps lowered a copy's error by 0.1% on one test set and 2% on the other.

**The compact networks of v4 after 12 hours, on the clock** (40 moves a minute, stopped early, before the search fix of 28 December): against v3's network in the same search +6 =35 -13, +3 =29 -20 and +4 =27 -21; against Stockfish 19 +0 =14 -38, +0 =17 -35 and +0 =15 -37 (compact, 32 wide, 704 neurons). On Kaggle, at the same clock, against the whole of v3 with its old search (`1ae33b50` against `35935771`): -65.9 ± 21.7, -105.2 ± 28.6 and -107.1 ± 28.9, all three stopped as not stronger.

## Where it stands (27 December 2026)

| Idea | Verdict | Why |
|---|---|---|
| 10,240 neurons, 3-bit weights, 27 hidden layers | paused | 0.30 times Stockfish's speed on Intel, and loses to v3 at equal positions after a short training |
| 4,096 neurons, the same | paused | 0.50 times Stockfish's speed; not played |
| 1,024 neurons, ordinary weights, 27 hidden layers | paused | 0.55 times Stockfish's speed: the hidden layers were the cost, not the width |
| Fitting the 3-bit step sizes | dropped | no lower error, −30 ± 23 Elo |
| Stretching the 10,240 network's scores to v3's scale | dropped | clearly worse |
| Training on positions from inside searches | **kept** | +44 ± 26 Elo in one shape, +15 ± 26 in another |
| Two small hidden layers (compact) | **in training** | 1.3 to 1.6 times Stockfish's speed, but lost to a plain network after equal short training |

## 1. The 10,240-neuron network

**The idea.** A very wide first layer whose weights are whole numbers from −3 to 3 (three bits), so that every running sum fits in one byte. On top, a narrowing stack: 128, 64 and 32 neurons, with 12 gated layers at 64 and 12 at 32. Judging much better was meant to pay for being slower.

**Training.** One billion positions, about 1.4 hours on an RTX 4090. The two sizes saw the same positions:

| Error after | 125M | 500M | 1,000M |
|---|---:|---:|---:|
| 10,240 neurons | 0.00260 | 0.00237 | **0.00228** |
| 4,096 neurons | 0.00266 | 0.00244 | 0.00236 |

**Against v3's network, same engine and search** (rented Intel i5-14600KF):

| Match | Won, drawn, lost by the 10,240 network | Elo |
|---|---|---:|
| 30,000 positions a move each | 24, 35, 45 | −71 ± 39 |
| 30,000 against v3's 180,000, for v3's speed | 2, 30, 120 | about −360 |
| its scores stretched 1.4 times, 30,000 each | 27, 38, 103 | −169 ± 45 |

All three were stopped early, once the direction was clear, so the exact numbers are rough. Such short searches also make a speed gap count for more than it does in long games.

**It predicted better and played worse.** On 100,000 Leela positions its error was 0.00214 against v3's 0.00272 (it may have trained on some of them). On positions met inside searches the order turns round:

| Judge: a 40,000-position search by | 10,240 network, main search / quiescence | v3's network |
|---|---:|---:|
| v3's network | 1192 / 1103 | 903 / 828 |
| the 10,240 network itself | 852 / 731 | 680 / 646 |

Section 3 tests the cause.

**Speed: our own forecast was wrong.** An early shape measured about as fast as Stockfish on an Apple M2, and we said so. The deeper final shape was 0.6 to 0.7 times there, and **0.30 times on Intel**, where the later layers cost far more (section 4), and smaller caches may add to it. Three bits did not save multiplications, because an ordinary first layer has none: a move only adds and subtracts rows. They halve the bytes a neuron takes; ten times the neurons is still five times the work.

**What else went wrong**

- 27% of the first hidden layer's neurons ended silent for every position. Waking them every 500 steps, by raising their bias, kept 99 to 100% awake early in the next training, and 90% later on.
- 27% of the 3-bit neurons shrank to the smallest step size, and about half of all first-layer weights wanted to be larger than three steps, where they no longer learned. See section 2.

## 2. Fitting the 3-bit step sizes: no gain

Each 3-bit neuron has a step size, learned by its gradient. Since many ended stuck, we tried choosing the step that loses least of the neuron's weights, and letting weights beyond the limit keep learning. Applied to the finished 10,240 network, the share of the weights lost to rounding fell from 19.4% to 4.1%.

In training it did not help. Networks of 2,048 neurons, 160 million positions each, 400 games at 15,000 positions a move:

| | Error | Elo |
|---|---:|---:|
| learned steps (as before) | 0.00267 | |
| fitted steps | 0.00267 | **−30 ± 23** |

The change was taken back. The stuck steps are real, but they are not what made the wide network lose. The lesson: losing less of the weights is not the same as playing better.

## 3. Positions from inside the search: the first real gain

**Why.** Training positions come from games, without checks and without positions whose best move is a capture. A search asks about hanging pieces and half-finished exchanges all the time. Our networks with hidden layers had beaten plain ones by about 14% on game positions and lost to them in games (−35 ± 25, −61 ± 25).

**What.** `stardust gen-visited` starts searches from Leela game positions, samples what they visit, and scores each sample with a 2,000-position search by v3's network: 42 million positions, made on free Kaggle processors. They became 10% of the training. Same 2,048-neuron network as in section 2, 160 million game positions:

| | Error on 100,000 game positions | Error inside the search, main / quiescence | Elo, 400 games |
|---|---:|---:|---:|
| game positions only | 0.00255 | 1230 / 1170 | |
| with 10% from inside searches | 0.00275 | **782 / 728** | **+44 ± 26** |

Worse on calm positions, better where the search uses it, and stronger. **Error on game positions alone cannot choose a network.** Two cautions: v3's network scored both the added positions and the judge's searches, which flatters the error inside the search (the Elo does not depend on it); and the mixture saw 10% more positions. The games were short.

### Do hidden layers win once they have such positions? Not yet

Four networks, 160 million game positions each, with and without the extra 10%. 400 games a match at 15,000 positions a move:

| Network | Error inside the search, main / quiescence |
|---|---:|
| compact, 1,024 → 16 → 32 | 1194 / 1115 |
| compact, with search positions | 723 / 645 |
| plain, 1,024, no hidden layers | 1024 / 1002 |
| plain, with search positions | 706 / 691 |

| Match | Elo |
|---|---:|
| compact with search positions against compact without | +14.8 ± 26.0 |
| compact against plain | −13.9 ± 27.3 |
| **both with search positions: compact against plain** | **−43.7 ± 27.0** |

- The extra positions cut both networks' error inside the search by 30 to 40%. For the compact network the gain in games is not proven.
- **With equal training and equal positions a move, the plain network won, and it is also faster.** So search positions seem to help the plain network at least as much, though it was not played against its own version without them.
- This is a short training. Hidden layers may need longer; the long runs of section 6 test that. Until they win, the plain network with search positions is a serious candidate.

### A fault in saving: +40.7 ± 19.5 Elo without more training

Found on 28 December, before the halfway matches. The first layer is trained as the sum of two tables. Each may hold weights up to 1.98, so a sum can reach 3.96, but the trainer cut the sum at 1.98 when it wrote the network file. In the compact networks that damaged 0.7 to 0.9% of the first layer's weights after two and a half hours, and more with every hour. On positions from inside the search, compact's error was 0.0115 in the trainer and 0.0165 in the engine.

- **In games:** the same network saved whole against saved cut, +238 =194 −168 at 15,000 positions a move: **+40.7 ± 19.5**.
- **The training was not harmed:** checkpoints were never cut, so every network with a checkpoint can be written again (`scripts/resave.py`).
- **Earlier results it touches:** the compact networks in section 3 were tested cut, so their losses to the plain network are probably too large. They were not played again. The plain networks were cut too.
- **v3's network, 0.15% of its first layer cut, gained as well:** saved whole from its old checkpoint it won **+22.4 ± 10.1** against the file in use (+717 =695 −588, 2,000 games from 1,000 openings, 30,000 positions a move). Its error fell 7.6% on 50,000 held-out Leela positions, 1.5% on positions from inside searches. File: `nets/v3-whole.nnue` on branch `v3-whole`. Not yet played on a clock.
- **Why it was missed:** the check of saved against trained weights ran only on very short trial trainings, whose weights had not grown that large yet. It now has to run on the trained network too.

## 4. Speed against Stockfish 19 on Intel

Both engines built for the same i5-14600KF, one thread, 48 positions from inside searches, 200,000 positions each, while a training used the card and part of the processor. Two runs of the same v3 network differed by 6%.

| Network (first layer → hidden layers) | Positions a second | Against Stockfish 19 |
|---|---:|---:|
| v3: 1,024, none | about 2,170,000 | 2.1x |
| **1,024 → 16 → 32** | 1,633,000 | **1.6x** |
| **1,024 → 32 → 32**, products across the sides | 1,326,000 | **1.3x** |
| Stockfish 19 | 1,042,000 | 1.0x |
| 1,024 → 128 → 64 → 32, 24 gated layers | 559,000 | 0.55x |
| 4,096, 3 bits, the same layers | 512,000 | 0.50x |
| 10,240, 3 bits, the same layers | 308,000 | 0.30x |

**The rule from here on: the main network must be at least as fast as Stockfish on this kind of processor.** More positions a second is not strength by itself: v3 has twice Stockfish's and still loses to it.

## 5. Shapes compared earlier, on Kaggle

400 million positions each, all on the same data, one random start each, so differences of a percent or two mean little:

| Shape | Error |
|---|---:|
| 2,048, 32 and 32, four gated blocks | 0.00237 |
| 1,024 → 16 → 32 | 0.00239 |
| 1,024 → 32 → 32, products across the sides | 0.00240 |
| the same with four gated blocks (8 more layers) | 0.00240 |
| 768 → 16 → 32 | 0.00243 |
| 768 → 16 → 32, half the products across the sides | 0.00245 |
| 768 → 16 → 32 with king buckets | 0.00246 |
| 2,048 with 3-bit weights, four gated blocks | 0.00247 |
| 512, all products across the sides | 0.00248 |

- **Extra gated layers gained nothing at this length** and cost a lot of speed.
- 3-bit weights cost about 4% in error at the same size.
- Products across the two sides, the "clash", have not lowered the error so far.
- An earlier three-layer network was no better in games than a two-layer one (0 ± 46).

The first paid run's Doubletake (−20.0 ± 12.1 Elo) and Mentor (−45.5 ± 17.8) are in [SPENDING.md](SPENDING.md).

## 6. Running now: three compact networks

Side by side on one RTX 4090 for equal time, about 25 hours in all and at most $9: 2.4 billion Leela positions, and 10% from inside searches that the machine's idle processors keep adding to.

1. 1,024 → 16 → 32
2. 1,024 → 32 → 32, with products across the sides
3. 704 → 16 → 32 (704 rather than 700, because processors work in blocks of 32 or 64 neurons)

**Tests on the way,** with version 4's new search, at 6, 12 and 18 hours and at the end: equal positions against the same engine with its present network, then 40 moves a minute as at CCRL, against that engine and against Stockfish 19 at full strength (`scripts/stages.py`). At 12 hours also long matches on Kaggle against the complete v3.

**What decides:** the games of the finished networks. A lower error is not success.

### After 3.4 hours of training

Version 4 is the newest search with each network, played on 28 December beside the training, one thread, 256 MB, five-piece tables, level openings, both engines of a game on the same core. No game was lost on time. Won, drawn, lost for version 4:

| Network | Stockfish 19, 40 moves in 15 min | Stockfish 19, 40 in 2 min | Stockfish 19, 2 min + 1 s | Newest search with its own network, 40 in 2 min | the same, 2 min + 1 s |
|---|---|---|---|---|---|
| 1,024 → 16 → 32 | 0 1 1 | 1 1 5 | 1 2 5 | 0 3 2 | 1 5 0 |
| 1,024 → 32 → 32 | 0 0 1 | 0 2 4 | 0 4 4 | 0 4 2 | 2 2 2 |
| 704 → 16 → 32 | 0 1 0 | 0 2 4 | 0 3 4 | 1 3 2 | 0 3 3 |

Together against Stockfish 19 at full strength: **+2 =16 −28** (22%). Together against the present network with the same search: +4 =20 −11. Far too few games to rank the three. At equal positions (30,000 a move, about 300 to 350 games each, half an hour earlier) they stood at −85 ± 26, −98 ± 25 and −92 ± 30 against the present network. Games: [records/v4/hour-3-formats.pgn](records/v4/hour-3-formats.pgn).

**Two corrections, found on 28 December when these games were taken apart:**

- **The two wins came from a lopsided opening.** The 46 games against Stockfish used only four openings, repeated for every network, and one of them is nearly won for White (Stockfish expects 93%). Both wins, and four draws, came from having White there; the six games with Black there were all lost. The opening book had been called level by our own engine.
- **The engine on the rented machine had been built without AVX2,** the instructions the hidden layers are written for; Stockfish had all of them. The compact networks ran 20% to 35% slower than they should. Games at a fixed number of positions are not affected, nor are the matches on Kaggle, which are built with AVX2. The tests at 12 and 18 hours and at the end use the right build.

### What went wrong in those games

Stockfish 19 judged every position of the 46 games (250,000 positions each). It is the opponent's own judge, so this flatters Stockfish; about half of our 56 mistakes that were looked at again, longer, were no longer clear ones.

| Moves while the game was open | Version 4 | Stockfish 19 |
|---|---:|---:|
| Expected score lost per 1,000 moves | 9.5 | 1.6 |
| the same, first part (26 pieces or more) | 11.3 | 1.7 |
| the same, middle | 10.2 | 1.7 |
| the same, endgame (12 pieces or fewer) | 4.7 | 1.3 |
| the same, quiet moves | 10.2 | 1.8 |
| the same, captures | 5.9 | 0.5 |

- **More depth rarely helps.** Of 30 confirmed mistakes, played again with the networks of 3.4 hours, our engine avoided 10 with 250,000 positions, 12 with a million and 11 with four million, 12 plies deeper on average.
- **It sees trouble late.** In the 28 lost games its own score reached −1.5 a median of 8.5 moves after Stockfish's did.

Both point at the evaluation, as the exchange of networks in [SEARCH.md](SEARCH.md) does.

### After 10.4 hours of training

The same networks seven hours later, 200 games a line at 30,000 positions a move, `books/varied.txt`:

| Network | Against itself at 3.4 hours | Against v3's network (as first saved) | the same at 3.1 hours |
|---|---:|---:|---:|
| 1,024 → 16 → 32 | +24 ± 38 | −61 ± 34 | −85 ± 26 |
| 1,024 → 32 → 32 | +38 ± 37 | −87 ± 34 | −98 ± 25 |
| 704 → 16 → 32 | +21 ± 37 | −109 ± 40 | −92 ± 30 |

All three together gained about +28 ± 21 on their earlier selves. Then 40 moves a minute against Stockfish 19 at full strength, with main's newest search (b9a39e0), the new thinking time (`clock-2`) and AVX2, on slow cores of an i5-14600KF beside the training, 126 finished games from 21 openings, none lost on time:

| Network | Won, drawn, lost | Depth | Seconds a move | Positions a second | against Stockfish's speed |
|---|---|---:|---:|---:|---:|
| 1,024 → 16 → 32 | 1 13 28 | 27.9 | 1.44 | 608,000 | 0.95x |
| 1,024 → 32 → 32 | 0 10 32 | 25.8 | 1.44 | 487,000 | 0.76x |
| 704 → 16 → 32 | 0 11 31 | 27.9 | 1.43 | 730,000 | 1.14x |
| Stockfish 19 | 91 34 1 | 27.8 | 1.56 | 639,000 | 1.0x |

- **14% of the points, against 22% at 3.4 hours: mostly the openings.** Sorted by what Stockfish expects for our side at the start (1,000,000 positions):

  | Start for version 4 | 3.4 hours: won, drawn, lost | 10.4 hours: won, drawn, lost |
  |---|---|---|
  | good (65% or more) | 2 4 0 | 1 9 5 |
  | level | 0 12 22 (18%) | 0 25 71 (13%) |
  | bad (35% or less) | 0 0 6 | 0 0 15 |

  Every win so far began from a good start. From level openings 18% and 13% differ by less than their margins, and the older games were slower ones from three openings.
- **Depth is not comparable between the engines.** Where the game was open, version 4 reached depth 23 to 25 with 560,000 to 800,000 positions, Stockfish depth 21 with 530,000; but Stockfish's longest lines went 36 plies deep, ours 32 to 34. Both ran at about 430,000 to 640,000 positions a second there: these are the processor's slow cores.
- **On the processor's slow cores the speed lead over Stockfish is gone.** On a fast core of the same machine, in a short check during the training, the three were 1.5, 1.25 and 1.6 times as fast as Stockfish.
- Stockfish spends more on its first five moves (1.80 s against 1.40) and up to 14 s on one move; version 4 never more than 6.4 s.
- Games: [records/v4/hour-10-against-stockfish.pgn](records/v4/hour-10-against-stockfish.pgn); depth, positions, time and score of every move: `records/v4/hour-10-moves.tsv.gz`.

### After 12 hours: better on positions, weaker in games

Equal positions (30,000 a move), 800 games each, against version 3's network (an earlier copy, before the saving fault was fixed) in the same new search:

| Network | After 3.1 hours | After 12 hours |
|---|---|---|
| 1,024 → 16 → 32 | −85 ± 26 | −70 ± 18 |
| 1,024 → 32 → 32 | −98 ± 25 | −62 ± 17 |
| 704 → 16 → 32 | −92 ± 30 | −106 ± 19 |

On held-out positions the same networks judge **better** than version 3's (trainer's loss, lower is better; the positions from inside searches may overlap with their training data):

| Network | Leela's positions | Inside searches |
|---|---|---|
| Version 3's | 0.002340 | 0.023528 |
| 1,024 → 16 → 32 | 0.002253 | 0.010452 |
| 1,024 → 32 → 32 | 0.002260 | 0.010358 |
| 704 → 16 → 32 | 0.002303 | 0.011091 |

We suspected the search: its margins are tuned to version 3's network, and the new scores are about 15% smaller, with a larger expected error. So 1,024 → 16 → 32 played itself with one or both corrected, 800 games each:

| Correction | Elo |
|---|---|
| Scores × 1.18 | −12 ± 16 |
| Expected error × 0.8 | +2 ± 15 |
| Both | −16 ± 15 |

**No correction helped, so this is not the explanation.** Uncorrected, against the main branch's network in the newest search: −85 ± 22 (400 games). Differences that remain: version 3's network has separate weights for eight king zones, which these three lack; it saw more positions; and its learning rate had come down, while theirs is still high.

### More inputs: first measurements

The next network gets inputs for attack pairs: which piece attacks or protects which, and from where to where, 54,236 in all. The trainer computes them on the graphics card from the existing data; they match a separate reference program on 4,000 positions, from both sides. Speed at 1,024 neurons, measured while three trainings shared the card, so only the ratios count:

| Inputs | Positions a second |
|---|---|
| Pieces | 162,000 |
| Pieces by king zone | 156,000 |
| Pieces and attack pairs | 95,000 |
| Pieces by king zone and attack pairs | 93,000 |

`tools/feed.py` keeps a training supplied with new positions using little disk: about 477,000 a second beside the three trainings. The files it reads hold an estimated 30 billion usable positions. They are Leela Chess Zero games scored by Leela's BT6 and BT4 networks, published by xushawn on Hugging Face under the ODbL licence.

### Thinking time: +10.7 ± 8.5

Longer when the best move keeps changing, the score falls or other moves are hard to refute; shorter in decided games (branch `clock-2`). Against the old rules, same network and search, 40 moves a minute, 1,042 games: +143 =788 −111, none lost on time. The match was ended early for the test above, not because of its score. Not merged: it has to be repeated on another machine and at 60 s + 0.6 s.

### The hidden layers on Intel and AMD

With the processor's dot product (AVX-VNNI, one instruction for three; found when the engine starts to think) the same moves come faster. New against old speed, processor time, six runs each in turns, on a machine busy with training (95% margins):

| Network | Slow core | Two fast cores |
|---|---:|---:|
| 1,024 → 16 → 32 | 1.15 ± 0.02 | 1.04 ± 0.01, 1.04 ± 0.07 |
| 1,024 → 32 → 32 | 1.24 ± 0.03 | 1.05 ± 0.02, 1.03 ± 0.03 |

A first version was 5% slower on fast cores, because its sums were kept in memory instead of registers. Branch `x86-speed`. The games after 12 hours use it.

### A level opening book

`books/natural.txt` was checked with Stockfish 19 (200,000 positions an opening): 713 of 1,000 lie between −40 and +60 centipawns for White, 63 are above +100 and 12 below −100. [books/level.txt](../books/level.txt) holds the 713, from all 50 openings. Matches play each opening with both colours, so earlier results between two versions of our engine stay fair.

## 7. Everything before version 4

Elo at 60 s + 0.6 s against the version of that day unless said otherwise. **A range that includes zero shows no gain.** The commits, benches and game counts are in [HISTORY.md](HISTORY.md); [BRANCHES.md](archive/BRANCHES.md) lists all branches.

### Networks and training

| Experiment | Result | Kept? |
|---|---|---|
| A network instead of a hand-written evaluation | +395 ± 67 | yes |
| 512 neurons instead of 256 | +42 ± 21, then +24 ± 22 | yes |
| 8 king buckets, 85 million own positions | +56 ± 19. The first try, on 43 million, had overfitted after one pass | yes |
| 1,024 neurons instead of 512 | −70 ± 32, then −29 ± 27 in fast games after more training | yes, later, for long games |
| **Leela's data, round 1**, 3 hours | **+106.9 ± 28.0** | yes |
| Round 2 | +19.3 ± 10.5 over round 1 | yes |
| Round 3 | +17.3 ± 9.8 | yes, the network of 2.0.0 |
| Round 3 with hard examples weighted up | higher error, 0.00267 against 0.00256 | no |
| Round 4 | +5.8 ± 10.1 | no |
| Basic: 10.8 paid hours, 2.0 billion positions | +7.1 ± 11.8 | used as "v3" in this file |
| Threat inputs | 8% lower error, −11.6 ± 9.5 at 14% slower | no; to be tried again with hidden layers |
| Removing the least important neurons, to 896 and 768 | −23.0 ± 12.9 and −8.9 ± 9.9 | no |
| Learning during the game | −2.4 ± 9.4 | no |

### Hidden layers and other architectures

| Experiment | Result | What we think happened |
|---|---|---|
| **Nova**: two hidden layers, 920 million positions | won 24, drew 34, lost 16 against 1.0; 0, 5, 15 against full Stockfish | Set aside when the plain network gained from Leela's data, without a fair comparison. Its first layer was copied, which left 98.8% of its products at zero |
| **Doubletake**: a quick look everywhere, a deeper look where unsure | −20.0 ± 12.1 against Basic | About 27% slower. An early +33 came from repeated games |
| **Mentor**: a transformer asked at a few positions | −45.5 ± 17.8 against Basic | The lowest error of the three, and the weakest engine |
| **Tide and Wave**: a second, slow network that sees only pawns and kings | lowest held-out error (0.00239), among the highest inside the search | Not played; never earned its cost |
| Two hidden layers, 1,024, against plain, same training | −34.9 ± 24.6 at 40,000 positions a move | Judged badly inside the search (section 3) |
| The same with scores stretched or shrunk | −31 to −82 | Scale is not the cause |
| Two hidden layers, 512 | −60.5 ± 25.4 | |
| Three hidden layers against two | 0 ± 46 | |

### The learned move pruner (StarWanderer)

A second network that decided which moves deserve a search. **Concluded in December 2026: it never beat the hand-written rules.** Its code left `main` on 29 December; [MOVE-PRUNER.md](archive/MOVE-PRUNER.md) keeps how it worked, how it was trained and where the code is.

| Version | Result |
|---|---|
| A ranker of moves from hand-made features | −149 and −130; reductions only, −72 ± 29 |
| Verdicts on whole positions, 1 million labels | −45 ± 23 in fast games; no better than random cuts in depth checks |
| The model on top of the rules, rounds 6 and 7 | −46 ± 66 and −93 ± 68 |
| The model instead of the rules | weaker than Stardust; no decisive long match was played |

### Search

The gains: learned pruning settings (+43 ± 20, +91 ± 20 and about +25 in fast games), better use of the clock (+16.3 ± 9.4), and refitting margins to each new network (+14.6 ± 9.5, then +14.3 ± 12.1). About 30 other rules were played in long games and none held up; each is in [BRANCHES.md](archive/BRANCHES.md). Smaller trees lost every time (`trim-1` −15.3 ± 11.8, `trim-2` −17.6 ± 11.4, `cutoff-count` −20.0 ± 12.2, `blend` −22.7 ± 12.8). A best-first tree with our search at its leaves lost by 200 to 262.

### Speed and language

All the speedups of 25 December: +54.0 ± 18.7. The engine ported to Blood: +3.5 ± 27.7 in fast games, a comparison only. C was 16 to 20% faster than Rust at move generation, a few percent of the engine's time, so Rust stays.

### Against Stockfish

Version 1.0.0 scored +134 ± 59 against Stockfish limited to 3190. Against full strength, Basic's predecessor scored 0 wins, 18 draws and 32 losses in 50 games at 20 s + 0.2 s, while searching about twice as many positions a second. Speed alone does not close that gap.

### Headroom: what an idea could win, measured before building it (1 January 2027)

Version 5 at 100 billion positions, one core of a Mac, positions met inside its own searches. Fits were always tested on trees they had not seen. The code is on the branch `headroom`.

| Question | Answer |
|---|---|
| Are the network's errors shared within one search tree, so that it could be retuned for every move? | Hardly. Tuning to the tree removes 25% of the squared error, a fix learned from other trees 30%; among calm positions 2 to 3% |
| Does the last layer know what the search will find? | A linear readout removes 32% of the error, but a constant alone removes 19% and the doubt 28%. For the decision to cut it is worse than the plain score: 62% of positions against 66% at 2% errors |
| How good is the rule that cuts a position without searching it? | At 1% errors it settles 51% by the score alone, 59% with the doubt, 60% with the whole last layer, and 60% with a real one-ply search. Nearly nothing is left to win there |
| How well are quiet moves ranked? (the remembered move left out) | The best one is first in 23% by history, 24% with threats and 48% if every reply is evaluated; among the first three in 43, 45 and 76% |
| Can one evaluation rank all replies? | Not from the present layers: first in 26%, first three in 47%. Not tried yet: a network trained for it |
| Evaluating every reply at depth 8 or more, each counted as a position | Tree ×1.05 ± 0.08. In games at 15,000 positions a move, 600 each: −3.5 ± 16.1 for ordering only, +10.4 ± 16.1 with reductions. Level |
| How many lessons does a search leave in its table? | About 13,800 a second from depth 4 or more. A search of 20,000 positions confirms 86 to 92% of them; where the network disagrees, 81 to 86% |
| Would larger endgame tables help? | 88 endgames of five pieces from our own games: the network alone is right in 84, after 4,000 positions in 87, after 100,000 in all |

The judge is the engine itself with a longer search, so blind spots it shares with the network do not show.

**Second part, the same evening.** Raw data: [records/headroom](records/headroom).

| Question | Answer |
|---|---|
| Can a small, fast network keep up? | Version 3's network searches 2.6 times as many positions a second as version 5's on one Mac core (1,360,000 and 526,000; the 704-neuron network 665,000). At equal time, 52,000 positions a move against 20,000: +114 =126 −148, −30.5 ± 21.7, so slightly weaker. Short searches favour speed, so on a real clock it would probably do no better |
| What is twice the speed worth? | At 40,000 against 20,000 positions: +29 =27 −4, +154 ± 48. Stopped early because it was clear, so a little too high |
| Do stronger rivals show more mistakes? | Yes. In 1,680 blitz games, version 5's own score fell by 0.4 pawns or more between two of its moves 2.6 times in 100 moves against Stockfish 19 and 2.7 against Reckless, 0.5 to 0.7 against the three weakest |
| Would seven-piece tables win points? | No. 678 of those games reached seven pieces with a clear answer in the public tables; 677 ended as perfect play says, and the other favoured version 5 |
| Does a learned choice between small expert layers beat piece count? | Not shown. 36,000 positions: one expert chosen by a learned router has 17 to 23% more error than one chosen by piece count; all blended, 2 to 4% less. The router was not trained to choose only one |
| What does the wide layer know that the engine never asks? | Whether the best move is a capture: 0.87 (area under the curve) against 0.70 from score and doubt. About the size of its own errors it adds almost nothing to the doubt |

**Pruning errors on version 5**: 629,000 cuts from 60 searches of 600,000 positions, each searched fully afterwards. Counted anew, so compare only roughly with the table of 26 December in [SEARCH.md](SEARCH.md).

| Rule | 1–3 plies left | 4–6 | 7–9 | 10–16 |
|---|---:|---:|---:|---:|
| Reverse futility | 1.8% | 0.2% | 0.1% | |
| Null move | 2.6% | 1.2% | 0.4% | 0.2% |
| Quiet moves skipped by count | 6.2% | 0.4% | | |
| Skipped by history | 5.1% | 1.0% | | |
| Futility of quiet moves | 0.8% | 0.4% | | |
| Losing exchanges | 0.6% | 0.1% | | |
| Late moves reduced | 1.0% | 0.7% | 0.3% | 0.2% |

In almost every rule the mistakes sit close to the limit. For reverse futility, 62% of them are in the riskiest 5% of cuts. Trying more quiet moves near the limit left the tree no larger (×0.93 to depth 14, 50 positions), but shows no proven gain in games: +192 =223 −185, +4.1 ± 16.6 at 20,000 positions a move. A minimum margin for reverse futility cost ×1.26, one more ply off late moves from 7 plies on saved nothing (×1.01).

## Questioning everything (2 January 2027)

Every established part of the engine, asked whether it still deserves its place. Version 5 on an Apple M2 spends over 70% of its time in the network: adding changed rows 31%, the output layers 26%, finding which rows changed 15%. That decides what is worth rebuilding.

| Question | Answer so far |
|---|---|
| A faster board than bitboards? | Cannot matter much: moves, captures and boards are well under a tenth of the time. The attack inputs need the same bitboards |
| C or assembly instead of Rust? | C made moves 16 to 20% faster (December), a percent or two of the whole. The hot loops already use the processor's vector instructions directly |
| Is most of the output layer wasted? | **Yes.** 88% of its inputs are zero, 61% of groups of four, about 72% once neurons are sorted by habit. Skipping them by a list, without branches: 3 to 8% faster, up to 9% with sorting. Merged |
| Add two byte weights as one 16-bit number, without widening? | Exact, but slower on three of four PC machines (−3%, −3%, −1%, +2%, sorted network). Dropped. Processors like the i7-4770K widen only one register a cycle and might gain; not measured |
| Sum rows in single bytes? | No. Piece rows would fit, but 95% of the blocks of attack rows use weights above 63 |
| Is adding rows slow because of memory? | Partly. 16 rows take 276 ns a side from the nearest cache, 410 ns from 10,000 different rows, 662 ns from 100,000 |
| Does clearing unused room cost 4%, as the profiler says? | No: x1.001 cycles without it |
| Does memory between moves work? | Yes. Forgetting the move histories costs 62 ± 15 Elo and the table of results 80 ± 15; forgetting the score corrections shows no loss (+3 ± 15). 800 games |
| Which processor does CCRL mean? | An Intel i7-4770K, one thread for "1CPU" entries: 2 min + 1 s in Blitz, 40 moves in 15 min in 40/15, no pondering. It has AVX2 and nothing newer |

### A second engine, from scratch

Everything except the network was written again, on the branch [`fresh`](https://github.com/farilyaz/Stardust/tree/fresh/src/fresh): a board built around one map of all attacks, a table that keeps the network's answer beside the search result, a new search with every number a setting, clock and UCI. The moves, exchanges and network inputs are tested against the first engine on random games. Matches run on GitHub's free PCs, balanced openings, both colours.

| Question | Games | Answer |
|---|---:|---|
| Is the rewrite as good on its first day? | 1,400 by the clock | Level: −0.5 ± 9 |
| Do the old numbers fit this network? 68 settings nudged at once | 18,000 | **No.** Squared effects add up to 208, chance gives 68 ± 12. The new centre: **+16.8 (+10.5 to +23.1)** in 4,000 other games |
| And now, against the first engine? | 2,000 by the clock, 60 ms a move | **+17 (+10 to +25)**. At equal positions level: −1 ± 5 at 10,000 a move, −6 ± 9 at 40,000 |
| Nudged again, 36,000 games at 10,000 positions | 4,000 and 1,600 | Against the first centre **+26.3 (+19.8 to +32.8)** at 10,000 positions and **+17.2 (+9.0 to +25.4)** at 40,000 |
| That second centre against the first engine, with more time | 1,440 and 3,194 | Only +5 ± 7 at 250 ms a move and +6 ± 6 at 40,000 positions. Tuning with short searches partly fits short searches, and its positions cost 7% more to judge |
| Move history that knows whether a move leaves or enters an attacked square | 1,600 | **+16.5 (+6 to +27)**, kept |
| Depth in fractions of a ply instead of whole plies | 1,600 | −9 ± 10 |
| Capture history that knows whether the piece is protected | 3,000 | −10 ± 8 |
| Believe a clearly winning capture without making it | 6,000 | −11 and −15 |
| Steer quiet moves away from squares that cheaper pieces attack | 3,000 | −15 ± 7 |
| Look one ply deeper at leaves the network doubts | 9,000 | −70 and worse: it can chain without end |
| Margin above beta that follows how much the score rose | 8,000 | −7 and −13 |
| Score corrections kept by which pieces hang | 8,000 | +3 and −5, nothing |

How should time be used? Measured with a clock that counts positions, so that no machine can disturb it, 3,000 games each:

| Rule | Elo |
|---|---:|
| More time when the best move changes or the score falls, less when neither does | **worth 34 ± 7** |
| Also less time when one move takes most of the search | −6, +7, +2 for three strengths: nothing |
| More time where the network doubts the position | −7 and −23 |
| No new depth after 45%, or 80%, of the planned time, instead of 60% | −15 and −18 |

### Which inputs matter to version 5? (3 January 2027)

1,619,542 quiet positions from 23,996 games of the fresh engine against itself, 5,000 positions searched a move, random moves now and then, openings from `books/natural.txt`. Errors are squared differences of expected points, `1 / (1 + e^(-score / 200))`. Tables and reading: [EXPLAINER.md](EXPLAINER.md#7-which-inputs-matter-to-the-network).

- **Hiding one family of inputs** (replaced by its mean for the same small layers; 55,852 positions; the network's error is 0.00207): pieces +2,299% ± 32, material +272% ± 9, all attack pairs +104% ± 6, passed pawns +73% ± 5, pawn pairs +53% ± 3, both verdicts +15% ± 2. Attack pairs by attacker: rooks +42%, pawns +29%, bishops +24%, queens +16%, knights +11%; by target: pawns +72%, knights +15%, bishops +9%, rooks +6%, queens +5%. This shows what version 5 relies on, not what a network trained without the family would lose.
- **Offering 13 groups of new inputs** to a linear fit of the remaining error (1,149 features, 8 parts by game, always tested on games not fitted): all together explain 1.1% of the error against the search and 2.0% of that against the result. Left out of the whole, most is missed from moves without a capture (0.30% and 1.05%), forks (0.11% against the search) and free squares (0.06% and 0.08%). A linear fit cannot show what combinations would add.
- **Fading of scores.** By the search the present rule, `score * (200 - quiet moves) / 200`, is the best of its kind. By the results it is too gentle: dividing by 100 instead of 200 leaves less error (0.10310 against 0.10442).

Commands, on branch `fresh`: `stardust own-games`, `stardust weigh --data FILES`, `stardust weigh --data FILES --silence yes --net NET`.

## What we have learned

1. Judge a network where the search uses it, then by games. Error on game positions misled us repeatedly.
2. Measure speed on the kind of processor the games are played on, with the final shape. The Mac flattered the wide networks.
3. *What* a network trains on has so far moved strength more than its shape.
4. Extra depth must pay for its time. Two small layers cost about a quarter of v3's speed, 27 cost about three quarters.
5. Test a change alone, on a small network, before paying for it on a large one.
