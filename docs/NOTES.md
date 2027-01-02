# Project notes

Start here. This page says where Stardust stands, how it is built, what every training cost and gave, what we learned, and which file holds the details. It is kept up to date with every result; the diary at the end only grows.

**Last updated:** 2 January 2027.

## Where things are written down

| Subject | File |
|---|---|
| The engine's network today (v5) and why it looks like this | [NETWORK-5.md](NETWORK-5.md) |
| Every network and training experiment, failures included | [EXPERIMENTS.md](EXPERIMENTS.md) |
| The search: comparisons with Stockfish, rules tried, the new search | [SEARCH.md](SEARCH.md) |
| All money: plans, payments, what each bought | [SPENDING.md](SPENDING.md) |
| What changed in the engine, by date | [CHANGELOG.md](../CHANGELOG.md) |
| Research on 35 other engines, and CCRL's conditions | [COMPETITIVE-ANALYSIS.md](COMPETITIVE-ANALYSIS.md), [LEARNINGS.md](archive/LEARNINGS.md) |
| Why games against Stockfish are lost | [LOSSES.md](LOSSES.md) |
| Every branch and its result | [BRANCHES.md](archive/BRANCHES.md) |
| Map of the code | [AGENTS.md](../AGENTS.md) |
| Every test up to 27 December | [HISTORY.md](HISTORY.md) |
| How to train | [TRAINING.md](TRAINING.md) |
| The paper, and its two earlier drafts | [PAPER.md](../PAPER.md), [first](archive/PAPER-DRAFT-1.md), [second](archive/PAPER-DRAFT-2.md) |
| Every game, match statistic and training curve | [records/](records/README.md), version 5's in [records/v5](records/v5) |

## Where we stand

- **Released:** [Starbreaker 5.0](https://github.com/farilyaz/Stardust/releases/tag/starbreaker-5.0), version 5, for Windows and Linux (30 December 2026), and 2.0.0 (26 December 2026), which the install script still installs. Version 5's network, `starbreaker-5.nnue`, is a file of the first; `STARDUST_NET` builds it in.
- **Name on CCRL: Starbreaker.** Another engine there is already called Stardust.
- **Licence:** GNU GPL, version 3, since 29 December 2026. Versions up to 2.0.0 were MIT. We still take no code or numbers from other engines.
- **Direction since 28 December: v5 only.** No more work on version 3 or version 4.
- **Goals:** the strongest engine in blitz, and a research paper about how it was built.
- **New search since 2 January 2027:** +55 Elo (+38 to +74) against the one before at 10,000 positions a move, with v5. Its rating is not measured yet. See [SEARCH.md](SEARCH.md).
- **v5 is finished** (30 December): 100 billion positions. It is released for Windows and Linux as **Starbreaker 5.0**; the entry to CCRL waits for a better search. Next: many small experiments, then a new architecture trained in one planned run.

| Our own estimate on CCRL's scale | Rating | From |
|---|---:|---|
| **v5 at 100 billion, finished, 2 min + 1 s** | **3655** (3624 to 3689) | 100 games, ten rated engines: +22 =65 −13 |
| **v5 at 100 billion, CCRL 40/2 (Chess960)** | **3850** (3800 to 3898) | 98 games, seven engines: +13 =54 −31. No better than at 75 billion |
| v5 at 90 billion, in mid-training, 2 min + 1 s | 3638 (3622 to 3654) | 380 games: +64 =269 −47 |
| v5 at 90 billion, CCRL 40/2 (Chess960) | 3872 (3823 to 3920) | 98 games: +15 =55 −28 |
| v5 at 75 billion, in mid-training, 2 min + 1 s | 3640 (3618 to 3664) | 160 games: +29 =110 −21 |
| v5 at 75 billion, 40 moves in 15 minutes | 3514 (3470 to 3557) | 48 games against the three strongest engines only: +2 =31 −15 |
| v5 at 75 billion, CCRL 40/2 (Chess960) | 3872 (3834 to 3909) | 98 games: +13 =59 −26 |
| v5 at 60 billion, in mid-training, 2 min + 1 s | 3642 (3629 to 3655) | 600 games, the same engines: +114 =405 −81 |
| **v5 at 50 billion, 2 min + 1 s** | **3643** (3627 to 3657) | 440 games, the same engines: +80 =305 −55 |
| v5 at 40 billion, in mid-training, 2 min + 1 s | 3633 (3617 to 3650) | 360 games: +69 =234 −57 |
| v5 at 30 billion, in mid-training, 2 min + 1 s | 3621 (3593 to 3648) | 100 games: +16 =68 −16 |
| v5 at 25 billion, in mid-training, 2 min + 1 s | 3619 (3597 to 3638) | 240 games: +37 =165 −38 |
| **v5 at 30 billion, 40 moves in 15 minutes** | **about 3575** (3524 to 3628) | 50 games, five engines: +12 =33 −5 |
| **v5 at 60 billion, CCRL 40/2 (Chess960)** | **3832** (3786 to 3873) | 98 games, seven engines: +10 =56 −32. This list's scale is higher: its leader has 4116 |
| v5 after 10 billion positions, 2 min + 1 s | 3624 (3598 to 3648) | 120 games, ten rated engines: +21 =79 −20 |
| **v5 at 20 billion, 2 min + 1 s** | **3637** (3616 to 3656) | 240 games, the same engines: +44 =162 −34 |
| v5 at 15.5 billion, in mid-training, 2 min + 1 s | 3612 (3591 to 3634) | 220 games, the same engines: +34 =147 −39. No gain over 10 billion in the games both played |
| v5 after 5 billion positions, 2 min + 1 s | 3598 (3570 to 3624) | 124 games, ten rated engines: +14 =87 −23 |
| v5 after 2.5 billion, 2 min + 1 s | 3570 (3533 to 3607) | 100 games, the same engines: +13 =61 −26 |
| Main with version 3's network, 40 moves a minute | 3510 ± 19 | 420 games, five rated engines |

These are not CCRL ratings. The ranges cover chance only, not the choice of openings, the hardware or errors in the opponents' ratings. For scale, CCRL Blitz gives Stockfish 19 3793.

## The architecture

**The network (v5, about 152 MB).** Each side sees the board as its own.

| Part | Size |
|---|---|
| Inputs | 150,210: pieces by king square and opposing material (90,112), which piece attacks or protects which (54,236), exchange verdicts (1,280), pawn pairs and passed pawns (1,584), whole material (2,998) |
| First layer | 1,024 neurons a side, updated move by move, one byte a weight |
| Then | products of pairs, 32 neurons, 32 neurons, in 32 versions chosen by piece count and queens |
| Outputs | the score, and **how wrong the score may be** ("doubt") |

**The search.** Alpha-beta in Rust with hand-written rules for what to skip and what to look at less deeply. The doubt output widens or narrows those rules. A version tuned to v5 was tried on branch `search-5`; it was not shown to be better, and the present search stays.

**Older designs**, kept for the record: one layer of 1,024 neurons (2.0.0 and version 3), Nova ([ARCHITECTURE.md](archive/ARCHITECTURE.md)), Doubletake, Mentor, the wide three-bit networks and the compact ones (version 4), and StarWanderer, a network that chose which moves to search (removed from the code on 29 December, [MOVE-PRUNER.md](archive/MOVE-PRUNER.md)). None of those tried beside the plain network beat it on a clock.

## Trainings

| When | Network | Where | Positions | Cost | Result |
|---|---|---|---|---:|---|
| December | Leela data, rounds 1 to 4 | Kaggle | several months of Leela games | free | +106.9 ± 28.0, +19.3 ± 10.5, +17.3 ± 9.8, then +5.8 ± 10.1 (not kept) |
| December | Nova | rented 4-core machine, then Kaggle | 920 million | not known yet | set aside, never fairly compared |
| 25 and 26 Dec | Basic (version 3) | RunPod, RTX 4090 | 2.0 billion prepared | $3.88 | +7.1 ± 11.8: no proven gain |
| 25 and 26 Dec | Doubletake | the same | the same data | $2.22 | −20.0 ± 12.1 against Basic |
| 25 and 26 Dec | Mentor | the same | the same data | about $2.21 | −45.5 ± 17.8 against Basic |
| 27 Dec | 10,240 and 4,096 neurons, three-bit weights | RunPod, RTX 4090 | 1 billion each | $1.39 | too slow, and weaker at equal positions |
| 27 and 28 Dec | Three compact networks (version 4) | RunPod, RTX 4090 | about 14 hours side by side | about $4.90 | weaker on a clock; ended |
| 28 Dec | **v5** | the same machine | 10 billion, finished at 19:17 IST | inside the same $9 | error on unseen positions 0.00539 at 0.8 billion, 0.00486 at 5.2 billion, 0.00473 at 10 billion; 3624 on our CCRL Blitz estimate |
| 28 to 30 Dec | v5 goes on, to 100 billion | the same machine | 50 billion at 11:17 IST on 29 December, 100 billion at 07:34 IST on 30 December | inside about $23.60 for the machine | error on unseen positions 0.00456 at 20 billion, 0.00439 at 50 billion, 0.00447 at 100 billion; 3655 (3624 to 3689) on our CCRL Blitz estimate |
| 30 Dec | Small network: 704 neurons a side, layers of 16 and 32, 200,050 inputs | the same machine | 4.0 billion at 09:00 IST, 30 billion is the aim | the same | error 0.00521 at 4.0 billion, with large steps still; v5 had 0.00539 at 0.8 and 0.00486 at 5.2 billion. Blitz games follow |
| 30 and 31 Dec | Wide network: 2,048 neurons a side, layers of 16, 32 and 32, 99,292 inputs | the same machine | 50 billion | the same | branch `wide-2048`. File about 205 MB; CCRL's pages for 40/15, Blitz and 40/2 name no limit for a network's size |

All positions and scores come from Leela Chess Zero's public data. Stockfish's evaluations are never used for training or tuning.

## Money

On 30 December at 09:00 IST: **$80.00 paid in; about $36.10 spent on Stardust**, $5.00 of it for the website and $31.10 for rented graphics cards; about $37.70 when the machine stops at 13:30 IST. Everything on Kaggle is free. Details, plans and the rules before each payment are in [SPENDING.md](SPENDING.md).

## What we have learned

1. **Data moved strength more than shape.** Leela's positions gave +106.9 in one round; most new shapes lost.
2. **Lower training error does not promise a stronger engine.** Only games decide.
3. **A smaller search tree or a greater reported depth is not better play.** Several smaller trees lost.
4. **Our search is a large part of the gap to Stockfish.** With the same network on both sides, 100 games each: −127 ± 40 on Stockfish's network and −160 ± 49 on ours.
5. **Search rules must be tuned together.** Changed one at a time they mostly lose. Triumviratus reports the same, and gained more from rebuilding its search than from its new network.
6. **Speed must be measured on a PC.** The Mac has misled us more than once, last on 28 December.
7. **Small matches mislead.** A margin that includes zero is no gain, whatever the score says.

## Running now

| What | Where | Until |
|---|---|---|
| Nothing | | The rented machine is gone since 1 January |

**Next:** free experiments at home, then small pilot networks, then one final training.

## Diary

### 2 January 2027
- **Stardust in the terminal:** `stardust` opens a board against the engine (version 3's network, full strength), with puzzles, endgames and openings to practise, and there are simple commands for testing; [changelog](../CHANGELOG.md). Website page `/cli`. The install script was broken since the Starbreaker 5.0 release and works again.

### 1 January 2027

- **Decision: a new kind of engine, aimed at 4000 in blitz.** The network shall learn from the engine's own search trees and judge all replies in one look. $20 is set aside for experiments; nothing paid has started. The measurements behind it are under "Headroom" in [EXPERIMENTS.md](EXPERIMENTS.md).
- **Decision, in the evening: experiments first.** No new network is planned or trained for real until they are done; then one final training. Kaggle is no longer used. Chess960 is no longer a goal: blitz comes first, then 40 moves in 15 and in 2 minutes with ordinary chess.
- **Two goals from now on:** the best engine, and a research paper. Every experiment is recorded with its question, expectation, pass mark, code version, result and raw data, failures too.
- **First priority: search and pruning made for version 5;** the network stays as it is for now. Running since the evening of 1 January (E17, branch `nudge`, `tools/nudge/run.py`): one dial for each of 18 hand-written rules, all nudged at random in rounds of ten games against the exact opposite, 20,000 positions a move. Pass mark, set beforehand: the final dials beat the present search with the whole margin above zero in 2,000 fresh games.
- **E18, Muon for the hidden layers** (branch `nudge`, `--muon`): expected a small gain, because these layers are a tiny part of the network and the first layer keeps Adam. Pass mark, set beforehand: the error on unseen positions is at least 1% lower than Adam's at the same number of positions, more than twice the distance between two Adam runs with different seeds, and training is at most 5% slower. Then games decide.
- **Matches play `books/level.txt`** since 2 January: openings that v5 and Stockfish both call level. The old `varied.txt` was lopsided in four of five lines and is gone. Tuning uses `books/fair.txt`, chosen by v5 alone.
- **The CCRL entry waits** until the search is better; the next check is on 8 January. The terminal board, the installer and the website go on beside the experiments.
- Measured the same evening, for nothing: version 3's fast network is slightly weaker than version 5 at equal time in short searches (−30.5 ± 21.7); strong rivals show version 5 its mistakes about four times as often as weak ones; seven-piece tables would have saved no point in 678 endgames; and the pruning errors of version 5, rule by rule.
- Places our estimates would take on CCRL's lists of 25 and 29 December (best versions only, our count): blitz 3655 about 66th, 40/15 3514 about 90th, Chess960 3850 about 47th. First places: 3805, 3649 and 4116.
- CCRL shows much less than engines gain against themselves: two Stockfish versions, each announced as up to 44 and 46 Elo stronger, added 16 in blitz and 10 at 40/15 together.
- Battle Chess is gone from the website and the local server. The old roadmap and the list of untested ideas left `docs/archive`; both are in the history before this day.
- The wide network reached 50 billion positions at 23:24 IST on 31 December; error 0.00441 at the end, 0.00436 at its lowest. State, network and log are in `data/lean-2048/50b`, sums compared.
- Blitz against the ten engines, 100 games each: 3632 (3607 to 3658) at 40 billion, 3640 (3612 to 3671) at 45 and 3667 (3635 to 3700) at 50, with +21 =70 -9. Against v5 at 100 billion: +6 =67 -7 (-4 ± 31) at 40, +8 =65 -7 (+4 ± 26) at 45, and +4 =107 -8 at 50 (about -12 ± 20; 119 of 120 games came home before the machine stopped). The network of 30 billion, over 400 games: +37 =323 -40 (-3 ± 12).
- The small network's true 30 billion: 3624 (3593 to 3657) in blitz and +11 =171 -18 (-12 ± 16) against v5 at 100 billion.
- So both new networks are level with v5 at 100 billion after 30 billion positions, and the 20 billion more gave the wide one nothing that these games can show for certain.
- The rented machine stopped as planned at 02:00 IST and has since been deleted, not by this work's scripts. Lost with it: the state of v5 at 50 billion and the copies of all networks from the middle of their trainings. Kept: states of v5 at 100, small at 30, wide at 30 and 50 billion, and all games.

### 31 December 2026

- The wide network (2,048 neurons, 99,292 inputs, layers of 16, 32 and 32) reached 30 billion positions at 08:55 IST; error 0.00451 at the end, 0.00439 at its lowest, at 27 billion. Blitz against the ten engines, 100 games each: 3601 (3570 to 3631) at 5 billion, 3570 (3538 to 3602) at 10, 3597 (3561 to 3634) at 15, 3628 (3608 to 3650) at 20, 3613 (3575 to 3649) at 25, and 3632 (3601 to 3667) for the copy of 27 billion. Against v5 at 100 billion, 80 games each: +4 =57 -19 (-66 ± 27), +3 =64 -13 (-44 ± 27), +5 =63 -12 (-30 ± 32), +1 =72 -7 (-26 ± 23) and +8 =63 -9 (-4 ± 29) at 5, 10, 15, 20 and 25 billion.
- The author: extend to 50 billion. It goes on along the curve a run planned for 50 billion would have had, so its steps grow once, from 0.00004 to 0.00053, and then only fall. The state at 30 billion is kept (`data/lean-2048/30b`).
- Speed measured with the trained networks, positions per second of processor time, four rounds each: on a fast core v5 733,000, small 739,000 (1.01 times v5), wide 682,000 (0.93); on a slow core 388,000, 445,000 (1.15) and 368,000 (0.95). The wide network is 5 to 7% slower than v5, not the 12 to 23% estimated before its training.
- **Lost two and a half hours, by mistake:** an upload filled the machine's disk space at 11:06 IST, the program that brings new positions stopped, and the training went on over the same 221 million positions. The error on unseen positions rose from 0.00468 to 0.00548 while the steps shrank. Stopped at 35 billion, thrown away, and started again from the state of 30 billion at 13:30 IST. The training now stops by itself when no new positions arrive for ten minutes.
- Correction: the matches called "30 billion" of both new networks used the copies with the lowest error, 19 billion for the small one and 27 for the wide one. The wide one's true network of 30 billion: 3648 (3614 to 3682) in blitz, and +18 =161 -21 (-5 ± 18) against v5 at 100 billion; its copy of 27 billion had +16 =161 -23 (-12 ± 19). The small one's is being tested. Those of v5 at 100 billion used its last state, as said.

### 30 December 2026
- **v5 finished 100 billion positions** at 07:34 IST. Blitz against the ten rated engines: 3655 (3624 to 3689), +22 =65 −13. Between 20 and 100 billion positions the estimates run from 3619 to 3655 and their margins overlap: no gain on a clock is proven after 20 billion.
- **First win of v5 against Stockfish 19 at 2 min + 1 s**: with White, 92 moves. The opening from the book already favoured White by about 0.9 pawns, so it is a real win but one from a good start.
- Its error on unseen positions, 0.00447, is a little above the 0.00439 at 50 billion. The likely reason is the newer and older Leela games that joined at 50 billion, while the test positions are of the first kind; not proven.
- Looking back, the run was changed often: a target of 10, 20, 50 and then 100 billion, step sizes raised again after each, new data in the middle. That may have cost strength. The next network gets one planned run with one decay.
- The small network at 5 billion positions: 3601 (3566 to 3638) in blitz, +15 =65 −20 in 100 games; v5 had 3598 at 5 billion. The author wants it trained on to 30 billion, without raising the learning rate again: from 13.3 billion on, one smooth curve from 0.000135 down. No 40/15 games for now; blitz at 10, 15, 20, 25 and 30 billion.
- v5's code is in `main`, and Starbreaker 5.0 is released for Windows and Linux. Its tag has no `v` in front, because such tags start the ordinary release build, which has version 3's network.
- The author wants a small network trained in the hours the rented machine has left after 100 billion: 704 neurons a side, hidden layers of 16 and 32, about 200,000 inputs, saved so that it can learn on later. Limit for the machine: $25.
- Built for it (branch `wide-inputs`): 49,840 more inputs, 200,050 in all. 41,440 say which second piece stands behind the first on a line of a bishop, rook or queen (pins, skewers, batteries); other engines have tried such inputs. 8,400 say which pieces a king stands beside. Engine, trainer and a separately written reference agree on thousands of positions. A quiet cost: the new inputs take about 18% of the speed, so the small network is so far about as fast as v5, not faster.
- About 01:29 IST the rented machine started anew, most likely because a short test training used up its memory. v5 went on from a checkpoint two minutes old; twelve games were cut short and are left out.
- The author wants a wide network next: 2,048 neurons with Stockfish's kind of inputs (pieces and attack pairs only) and one more hidden layer than v5, to 30 billion positions, started and tested without anyone present. Built on branch `wide-2048`; queued behind the small network.
- Small network at 20 billion against v5 at 20 billion: +204 =211 -185 at 30,000 nodes a move (+11 ± 17), and +0 =65 -7 after 72 of 80 blitz games (-34 ± 23). It judges about as well and does worse on a clock.
- Small network against v5 at 100 billion, blitz: its 15 billion copy +4 =64 -12 (-35 ± 25), its 25 billion copy +1 =65 -14 (-57 ± 29), and its copy with the lowest error +12 =170 -18 (-10 ± 15). Against the ten engines, 100 games each: 3628 (3601 to 3659) at 25 billion, 3632 (3599 to 3667) for the copy with the lowest error. Correction of 31 December: these last two results were first noted as those of 30 billion positions, but the trainer's main file holds the copy with the lowest error, here that of 19 billion. It was finished at 18:01 IST and is kept in `data/small-704`.
- The wide network's training began at 18:01 IST, at about 570,000 positions a second.

### 29 December 2026
- v5 reached 50 billion. In 1,000 direct games each at 30,000 positions a move against its 20 billion network: 30 billion +24 ± 13, 40 billion +28 ± 13, 50 billion +43 ± 13.
- Against other engines the gain is much smaller: 3637 at 20 billion, 3639 at 50, 3642 at 60, 3648 at 75, all within each other's margins. Direct games between copies of one engine overstate progress.
- The match program can referee Chess960, for CCRL's 40/2 list. v5 never trained on it; it is our weakest format.
- Checked against CCRL's rules: same clocks, 256 MB, five-piece tables, no thinking on the opponent's time, openings of 6 to 10 moves. Not done: fitting the clock to CCRL's reference processor.
- No win yet against Stockfish 19 at 2 min + 1 s: 153 draws, 113 losses.
- The repository was tidied: notes moved to `docs/`, older ones to `docs/archive/`, scripts to `tools/`, match records to `docs/records/`. The two paper drafts became one paper, up to version 5. New README, issue forms and citation file.
- StarWanderer's code and network were removed; Stardust plays the same moves. Its story is in [MOVE-PRUNER.md](archive/MOVE-PRUNER.md).
- The issue list was renewed: 20 old issues closed with their reasons, 11 new ones about v5 and CCRL.
- Releases will include a static ARM build for Android and Alpine.
- Decided by the author: the GPL, version 3, instead of MIT; the CCRL name Starbreaker; no code of conduct.

### 28 December 2026
- v5 trained past 8 billion positions. Its 2.5 and 5 billion copies played ten rated engines (table above).
- v5's finished 10 billion network scored 51% against the ten engines at 2 min + 1 s: 53.5 points against 49 for the 5 billion copy in the same games. Its 40/15 games are running.
- The second 10 billion positions did not help v5 on older and newer Leela games than those it trains on. From 50 billion on, those join the training.
- v5 at 20 billion beat its 10 billion network by +23 ± 12 Elo in 1,000 direct games at 30,000 positions a move: more training still helps.
- The present search played Stockfish's on equal networks and lost both matches (lesson 4).
- The new search was written. With hand-set numbers it is level with the present one: +65 =63 −64.
- Four more ideas on top of it: +134 =143 −123, +10 ± 22, not proven. Eight small ideas tested together over 1,032 games: none proven, two dropped ([SEARCH.md](SEARCH.md)).
- Decided by the author in the evening: no more work on the search; the present one stays with v5.
- v5's doubt was worked out twice for some positions and now is not: 3.6% fewer instructions on the Mac, no gain measured on a PC, the same moves.
- A training step became 43% faster (760,000 positions a second instead of 533,000, measured alone on the card), used from 10 billion on.
- The 5 billion copy started a small test at CCRL 40/15's clock: 20 games against five engines.
- Clock use at 2 min + 1 s is about the same as our opponents': 31 seconds left at the end against their 25.
- Decided by the author: v5 only; training goes on, at first planned to 50 billion. In the evening: finish at 20 billion and judge it, then smaller steps to 50 and on to 100 billion. The slower training goes on from 20 billion instead of starting from nothing, so nothing learned is lost.

### Before that
[CHANGELOG.md](../CHANGELOG.md) has the engine's changes day by day, [EXPERIMENTS.md](EXPERIMENTS.md) the networks, and [BRANCHES.md](archive/BRANCHES.md) every branch up to 26 December.
