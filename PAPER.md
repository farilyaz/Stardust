# Stardust: A Strong Chess Engine on a Small Budget, and What Did Not Work

*The Stardust project, [github.com/farilyaz/Stardust](https://github.com/farilyaz/Stardust). Working paper, 30 December 2026. Stardust also goes by **Starbreaker**, the name planned for its CCRL listing.*

## Abstract

Stardust is a chess engine written from scratch in Rust, with an alpha–beta search and its own neural network evaluation. This paper describes its fifth version and the road to it, failures included. Version 5 reads the board through 150,210 inputs: the pieces, which piece attacks or protects which, how exchanges would end, pawn structure and material. It gives two answers, a score and **how wrong that score may be**, and the second one steers the search. After 100 billion training positions, its estimated rating at 2 min + 1 s is **3655** (95% range 3624 to 3689) on the scale of the CCRL Blitz list, from 100 games against ten rated engines. That is our own estimate, not a CCRL rating. All rented computing cost about $31.

Four findings stand out. First, what a network trained on moved strength more than its shape: one round on Leela Chess Zero's public positions gave +106.9 ± 28.0 Elo, while most new shapes lost. Second, lower training error does not promise a stronger engine: two of our most accurate networks lost by 45 and 71 Elo. Third, learning a few search settings from game results worked (+43 and +91 Elo), but every network we trained to decide which moves to search lost to hand-written rules. Fourth, a smaller search tree is not a better one. With the same network on both sides, Stockfish's search still beats ours by 127 to 160 Elo, which makes the search a large part of what separates us from the top.

**Keywords:** computer chess, NNUE, alpha–beta search, evaluation uncertainty, selective search, negative results

## 1. Introduction

The strongest chess engines join two ideas. Alpha–beta search looks ahead and skips lines that cannot change the result [1]. An *efficiently updatable neural network* (NNUE) judges the positions at the end of those lines, and is cheap because a move changes only a few of its inputs [2]. Stockfish, the leading open engine, has used both since 2020 [3], tested on a large network of volunteers' computers and trained on more than 100 billion positions [4].

Stardust asks how far a small project can go with public data, free cloud computers and a few dollars. The engine, its training code and its logs are public. That includes the experiments that failed, which are most of them.

**Contributions**

1. A network with 150,210 inputs, including *exchange verdicts* (is this piece lost if captures begin now?), and an account of what each group of inputs costs and explains (Section 3).
2. A network that states its own expected error, used throughout the pruning (Sections 3.3 and 4).
3. Strength against training volume for one design, from 2.5 to 100 billion positions, on a clock and against rated engines (Section 6).
4. Measured negative results: wide networks with three-bit weights, two-stage and transformer-assisted evaluation, learned move pruning, and many smaller search trees (Sections 7 and 8).

## 2. The versions

| Version | Status | Evaluation | Strength measured |
|:---|:---|:---|:---|
| 1.0.0 | released 12 December 2026 | 1,024 neurons a side, trained on Stardust's own scores | +134 ± 59 against Stockfish limited to 3190 |
| 2.0.0 | released 26 December 2026 | the same shape, trained on Leela's scores | +151.6 ± 36.2 against 1.0.0 |
| 3 | not released | the same shape, trained longer; a new, leaner search | 3510 ± 19, 40 moves a minute |
| 4 | ended | three compact networks with hidden layers | weaker than version 3 on a clock |
| **5** | **current, trained** | **150,210 inputs, hidden layers, score and doubt** | **3655 (3624–3689), 2 min + 1 s** |

*Table 1. Versions 1 and 2 were measured at 60 s + 0.6 s. The ratings of versions 3 and 5 are our own estimates from games against engines on the CCRL lists. They come from different clocks and opponents, so they should not be subtracted.*

## 3. The evaluation of version 5

![The inputs and layers of the version 5 network](assets/paper/network-5.svg)

*Figure 1. What version 5 sees and how it decides.*

### 3.1 Inputs

Each side sees the board as its own, mirrored when its king stands on files e to h. An input is a row of 1,024 weights, and a position is the sum of the rows that are switched on: about 64 of 150,210 for each side.

| Input | Rows | Where the idea comes from |
|:---|---:|:---|
| Piece on a square, for each king square and each of 4 classes of opposing material | 90,112 | King squares: Stockfish and others. Material classes: Triumviratus, then Stockfish |
| Attack pairs: which piece attacks or protects which, from where to where | 54,236 | Known in most top engines; the numbering is ours |
| Exchange verdicts: this piece is lost, or its exchange is even | 1,280 | Our form; relatives in Giraffe [5] and Monty |
| Pawn pairs on the same or neighbouring files, and passed pawns | 1,584 | Pawnocchio, Triumviratus |
| Material of both sides as a whole | 2,998 | Proposed by lucario6607 for Stockfish |

*Table 2. The inputs. The parts are mostly known; the combination, the verdicts and their tests are ours.*

We asked which extra knowledge explains errors that the score alone makes. On 4,886 quiet positions, a linear fit was given one group of features at a time and judged against a search of one million positions. The exchange verdicts explained a further **1.49% ± 1.08%** of the squared error. Forks one move away, pieces protected only by pinned pieces, and pieces with several duties explained nothing, so they were left out.

### 3.2 Layers

The first layer has 1,024 neurons for each side and is updated move by move. Neurons are then multiplied in pairs, which lets the network express "this *and* that". Two layers of 32 neurons follow, in 32 versions chosen by the number of pieces and by who has a queen. Weights of the first layer take one byte, and the file is about 152 MB.

More inputs cost less than their number suggests, because only the rows that change are read. A legal move changes 10.7 rows a side on average, and 6.0 of them are attack pairs. They are still not free: all new inputs together make the same search take 2.6 times as long on a PC. Nearly all of that is arithmetic, not waiting for memory.

### 3.3 Doubt

The second output estimates how far the score is from the truth. In training it learns from the score's own error, and the gradient is cut so that it cannot pull on the score. Among alpha–beta engines this is rare: we found one other with a trained error output [6]. Go and other tree-search programs have used one with clear gains [7].

On an earlier network with the same two outputs, the mean error rose from 25 to 292 centipawns from the least to the most doubtful quarter of 1,967 positions. Much of that reflects the size of the score itself, which alone correlates slightly better with the error (0.66 against 0.60). Doubt still adds information among positions with similar scores. It has not yet been measured in the same way for version 5.

## 4. The search

The search is a principal variation search with a shared hash table, several threads and Syzygy endgame tables. Like all modern engines it leaves most of the tree out:

- **Whole positions** are cut when the score is far outside the window: reverse futility, razoring, null move, ProbCut.
- **Single moves** are skipped by count, by score margin, by history and by what an exchange would lose.
- **Late moves** are searched less deeply, and again in full if they surprise.
- **The remembered best move** is searched deeper when no other comes close.

The rules are hand-written. Their 41 constants were learned from games (Section 8.1), and the futility and razoring margins widen with the network's doubt. Correction tables adjust the score by what earlier searches found in similar positions.

## 5. Data and training

**Positions.** Version 1.0.0 learned from about 211 million positions scored by Stardust itself. Since then the data comes from Leela Chess Zero's public games, scored by Leela's networks [8] and published under the Open Database License. In version 5, a tenth of the positions come from *inside* Stardust's searches (Section 7.4). Stockfish's evaluations are never used for training or tuning.

**One influence to disclose.** Some of the Leela files we used were filtered with a Stockfish search, which removed positions with only one good move, about 9%. No score from Stockfish reaches the training, but it had a part in which positions remained.

**Machines.** Networks up to 2.0.0 were trained on free Kaggle graphics cards. Version 5 trains on one rented RTX 4090. A sparse form of the first layer raised its speed from 533,000 to 760,000 positions a second.

| Paid for | Cost |
|:---|---:|
| Three networks of 25 and 26 December (Section 7.2) | $9.07 |
| Wide networks with three-bit weights (Section 7.1) | $1.39 |
| Compact networks of version 4, then version 5 to 100 billion positions, with all games | about $20.60 |
| **Rented computing in all, up to 30 December** | **about $31.10** |

*Table 3. Kaggle was free. One early rented processor is missing, because its cost was not recorded.*

## 6. Strength

### 6.1 Method

Every opening is played twice with colours reversed, one thread for each engine. Margins are 95% and count pairs of games, not single games. **A range that includes zero shows no gain.**

For ratings, version 5 played ten engines from the CCRL Blitz list at that list's clock, 2 min + 1 s, with 256 MB of hash and endgame tables for five pieces. The estimate is the rating that best explains its results.

### 6.2 Version 5 while it trains

![Estimated rating of version 5 against positions trained](assets/paper/v5-strength.svg)

*Figure 2. Filled points were joined in order of training. Hollow points are copies taken in mid-training, while the learning rate was still high.*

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

*Table 4a. Wins, draws and losses at 75 billion (160 games, 3640) and 100 billion (100 games, 3655).*

| Opponent | CCRL Blitz | v5 at 20 billion |
|:---|---:|:---:|
| Stockfish 19 | 3793 | +0 =15 −9 |
| Reckless 0.9.0 | 3770 | +0 =19 −5 |
| Berserk 13 | 3725 | +1 =16 −7 |
| Viridithas 15.0.0 | 3679 | +0 =19 −5 |
| Berserk 9 | 3632 | +3 =19 −2 |
| Velvet 7.3.0 | 3614 | +8 =15 −1 |
| Stockfish 11 | 3564 | +3 =18 −3 |
| Koivisto 6.0 | 3488 | +9 =14 −1 |
| Rice 7.0.0 | 3483 | +10 =14 −0 |
| Marvin 6.3.0 | 3459 | +10 =13 −1 |
| **All** | | **+44 =162 −34** |

*Table 4. Wins, draws and losses in 240 games, 24 against each engine. It fits a rating of 3637 (3616–3656).*

The 10 billion network made +21 =79 −20 in 120 games, or 3624 (3598–3648). In the 110 games that both networks had played first, 20 billion made one point more, which proves nothing either way. Played directly, 1,000 games at 30,000 positions a move, 20 billion beat 10 billion by **+23 ± 12 Elo**. The 50 billion network beat the 20 billion one by +43 ± 13 in the same way. On a clock against other engines this hardly shows: the estimates at 50, 60, 75, 90 and 100 billion are 3643, 3642, 3640, 3638 and 3655, with overlapping margins. **No gain on a clock is proven after 20 billion positions.** Two causes are possible and we cannot separate them: the design may be near its limit, or the training, whose target and step sizes were changed several times and whose data changed at 50 billion, was not as good as one planned run.

### 6.3 Where games are lost

We studied 150 games of version 2.0.0 and an older build against Stockfish 18 and 19, move by move.

- **A few large mistakes decide.** Moves that cost 0.06 or more in expected score make up most of what is given away.
- **Thinking longer repairs only some.** With 16 times the search, the share of costly moves put right rose from 25% to 35%.
- **The score hardly improves with search.** Its distance from Stockfish's judgement was 0.056 after one ply and 0.054 after 200,000 positions.

These pointed at the evaluation, and led to version 5.

## 7. Networks that were tried

![Elo of every main experiment with its margin](assets/paper/all-results.svg)

*Figure 3. The main experiments with a measured margin, kept and dropped.*

### 7.1 Very wide, with tiny weights

**Idea.** 10,240 neurons with weights of only three bits, and 27 hidden layers. Better judgement was to pay for lower speed.

**Result.** After one billion positions it predicted Leela's scores better than version 3 (error 0.00214 against 0.00272, on positions it may partly have trained on) and lost to it by **71 ± 39 Elo** at an equal number of positions. It also ran at 0.30 times Stockfish's speed on an Intel processor, although an early measurement on an Apple laptop had promised much more.

### 7.2 Doubletake and Mentor

**Doubletake** takes a quick look at every position and a second, deeper look where the first is unsure. **Mentor** asks a transformer at a few important positions and carries its opinion into the lines below. Both trained on the same data as a plain network, *Basic*.

| Network | Against Basic, 60 s + 0.6 s |
|:---|---:|
| Doubletake | −20.0 ± 12.1 |
| Mentor | −45.5 ± 17.8 |

*Table 5. Mentor had the lowest training error of the three and made the weakest engine.*

### 7.3 Hidden layers, and a mistake of ours

*Nova*, a network with two hidden layers, scored +24 =34 −16 against 1.0.0 in mid-December. When the plain network then gained 107 Elo from Leela's data, Nova was set aside without a fair comparison. We later found that its training had been handicapped. Its first layer was copied from the plain network, and since Nova multiplies neurons in pairs, only 1.2% of the signals into its hidden layers were in use, against 70% from a fresh start.

Version 4 tried again with three compact networks of 704 or 1,024 neurons. After 12 hours they judged held-out positions better than version 3 and still lost to it: −62 ± 17 at best at equal positions, and more on a clock. Version 5 keeps the hidden layers and adds what version 4 lacked: king squares, attack pairs and far more data.

### 7.4 What the network trains on

**Leela's positions** gave +106.9 ± 28.0, +19.3 ± 10.5 and +17.3 ± 9.8 in three rounds. A fourth gave +5.8 ± 10.1, no proven gain: the plain shape was near its limit.

**Positions from inside the search.** Training positions come from games, but a search keeps asking about hanging pieces and half-finished exchanges. Adding 10% of such positions made a small network *worse* on game positions (error 0.00275 against 0.00255) and **44 ± 26 Elo stronger**. Error on game positions alone cannot choose a network.

**A fault in saving.** The trainer cut large weights when it wrote the network file. In version 3 only 0.15% of the first layer was affected. Saving the same network whole gained **+22.4 ± 10.1**, without any new training.

## 8. Search experiments

### 8.1 Learning settings from games: the success

Each step nudges every setting up or down at random, plays the nudged version against its opposite, and moves the settings towards the winner. The first 26 settings gained +43 ± 20 Elo over the hand-set numbers, 12 more gained +91 ± 20, and a last three +26 ± 17, all at 50 ms a move.

### 8.2 Learning decisions: five failures

The project began with a different hope: a second network that decides which moves deserve a search.

| Learned decision | Better than the rules in training? | In games |
|:---|:---:|---:|
| How much to reduce a move | yes | −10 to +4 ± 17 |
| Which moves to skip | yes | −105 ± 30 |
| A ranking of all moves | yes | −149 ± 22 |
| Verdict on a whole position | about 4 times better than chance | −45 ± 23 |
| *Move pruner*: explore or skip, from the position after the move | 3 to 4 times better than chance | −70 ± 53 |

*Table 6. Every one of these predicted well and lost. The move pruner's result is from its fifth round, with 3.0 million labels; round 6 scored −46 ± 66, which proves nothing.*

![Nodes against agreement with a deeper search](assets/paper/fig-tradeoff.svg)

*Figure 4. The test that settled it. A useful pruner lies above the dashed line, which is plain search one ply less deep. None did.*

For verdicts on whole positions, we ruled out the simple explanations one at a time: a bug, biased labels, cuts piling up along a line, and cuts without a second look. In the search the network's cuts were no better than random ones. Three reasons remain likely:

- **The label is local.** A move that would have raised the score is counted as important even when it would not change the move played.
- **The engine changes what it sees.** A model trained on one engine's decisions meets different positions once it is in charge.
- **Asking costs time.** Asking the largest pruner about every move cost 65% more time before it had pruned anything. A smarter cache brought a small one down to 18.5%.

### 8.3 Smaller trees

In 8.2 million sampled decisions, searching late moves one ply less at 4 to 5 plies left cut the work from 0.544 to 0.198 of a full search. Missed good moves rose only from 3.5 to 6.9 per thousand.

![Work saved and moves missed for each reduction](assets/paper/reduction-effects.svg)

*Figure 5. The trade behind every reduction. Each point stands for at least 816,000 decisions.*

This looks like a bargain, and trees got much smaller: our present search needs 175,000 positions to finish depth 18, against 346,000 for Stockfish 19. But each engine counts depth its own way, and a smaller tree is no proof of better moves. Four earlier variants with clearly smaller trees all lost, by 15 to 23 Elo at 60 s + 0.6 s. In a test on 1,000 fixed positions, Stockfish picked better moves than we did at an equal number of positions.

### 8.4 Search or network?

To separate the two, we gave both engines the same network and 25,000 positions a move, 100 games each. The modified Stockfish was private and used only to measure.

| Network on both sides | Our search | Elo |
|:---|:---:|---:|
| Stockfish 19's | +14 =37 −49 | **−127 ± 40** |
| Ours (version 3) | +11 =35 −54 | **−160 ± 49** |

*Table 7. An earlier study of picked moves had suggested that the network explained most of the gap. Games showed otherwise.*

A new search was then built with other engines' ideas in our own form. With hand-set numbers it was level with the present one on version 5 (+65 =63 −64). Eight further ideas were tested together over 1,032 games: none was proven, and two looked harmful and were dropped. Work on the search ended there, and the present search stays with version 5.

### 8.5 Speed and time

Faster network code, attack tables, move picking and memory use gave +54.0 ± 18.7 together. Planning to use more of the clock gave +16.3 ± 9.4. Neither changed what the engine knows.

## 9. What we learned

1. **Data first, then shape.** Leela's positions gave more than any design change we have measured.
2. **Only games decide.** Training error, tree size and reported depth each pointed the wrong way at least once.
3. **Judge a network where it will be used.** Inside a search, positions look different from those in games.
4. **Learn settings, not single decisions.** Game results are a good teacher for a few numbers. The signal for one move is too weak and too local.
5. **Measure speed on the target processor.** The laptop flattered two designs that failed on a PC.
6. **Compare fairly before dropping an idea.** Nova was set aside with a fault in its training that nobody had looked for.
7. **Check the saved file, not only the trained weights.** One wrong limit hid 22 Elo.

## 10. Limitations

- **The ratings are estimates.** They rest on about 100 games each, five openings with both colours, and our hardware. The ranges cover chance only. Not all openings were level, though every opponent got the same ones.
- **Few games at long clocks.** At 40 moves in 15 minutes, version 5 has played too few games for a rating.
- **Changing yardsticks.** Results come from different days, clocks, opening books and machines. They cannot be added.
- **Selection.** A match that stops when it passes overstates its gain a little, and trying many ideas makes some look good by luck.
- **Untested parts.** Version 5's groups of inputs were not removed one at a time in games, so we cannot say how much each is worth in Elo.
- **Parts of the data are ageing.** The positions from inside searches carry version 3's scores, which version 5 has passed.

## 11. Next

Version 5 trains on to 50 and then 100 billion positions, with older and newer Leela games added from 50 billion on. Its copies play rated engines along the way. We will submit it to CCRL as Starbreaker once it is about top 20 in almost all settings. The aim stays the same: level with Stockfish at full strength.

## Reproducing the results

- **Engine and tools:** build with `cargo build --release`. `stardust versus` plays matches, `stardust depth-check` compares pruners, and `stardust pruning-slopes` measures the settings (the ones in the paper came from `learn-pruning`, up to commit `b7729e1`).
- **Version 5:** the engine code is on branch [`attack-pairs`](https://github.com/farilyaz/Stardust/tree/attack-pairs). The network file is larger than GitHub allows and is not in the repository.
- **Logs and games:** [docs/records](docs/records/README.md). Match totals of the early experiments: [matches.csv](assets/paper/matches.csv). Reduction counts: [reduction-trials.csv](assets/paper/reduction-trials.csv).
- **Every experiment in detail:** [networks](docs/EXPERIMENTS.md), [search](docs/SEARCH.md), [all tests up to 27 December](docs/HISTORY.md), [lost games](docs/LOSSES.md), [version 5's design](docs/NETWORK-5.md), [costs](docs/SPENDING.md).
- **Earlier drafts,** with a longer survey of related work: [learned pruning](docs/archive/PAPER-DRAFT-1.md) and [data and uncertainty](docs/archive/PAPER-DRAFT-2.md).

## Acknowledgements

Thanks to the Leela Chess Zero project for its public training data, to the authors of the open engines whose published notes taught us much, to Stardust's [contributors](AUTHORS), and to the community that pays for its training. No code, tuned numbers or evaluations were taken from other engines. Endgame tables are read through [Fathom](https://github.com/jdart1/Fathom).

## References

[1] Shannon, C. E. (1950). [Programming a computer for playing chess](https://people.math.harvard.edu/~knill/various/queengambit/shannon_chess.pdf). *Philosophical Magazine*, 41, 256–275.

[2] Nasu, Y. (2018). Efficiently updatable neural-network-based evaluation function for computer shogi. *28th World Computer Shogi Championship, appeal document*.

[3] Stockfish developers (2020). [Stockfish 12](https://stockfishchess.org/blog/2020/stockfish-12/). Release announcement.

[4] Stockfish developers (2026). [Stockfish 18](https://stockfishchess.org/blog/2026/stockfish-18/). Release announcement.

[5] Lai, M. (2015). [Giraffe: Using deep reinforcement learning to play chess](https://arxiv.org/abs/1509.01549). arXiv:1509.01549.

[6] Stermere. [StormBreaker](https://github.com/Stermere/StormBreakerEngine). Chess engine, README.

[7] Wu, D. J. [KataGo methods](https://github.com/lightvector/KataGo/blob/master/docs/KataGoMethods.md). KataGo documentation.

[8] Xu, S. [test80-bt4-relabel](https://huggingface.co/datasets/xushawn/test80-bt4-relabel) and related sets. Hugging Face; [training data licence](https://storage.lczero.org/files/training_data/LICENSE.txt) by the Leela Chess Zero project.

[9] Lim, Y. J. & Lee, W. S. (2006). [RankCut: A domain independent forward pruning method for games](https://www.comp.nus.edu.sg/~leews/publications/AAAI06-161.pdf). *AAAI 2006*. An earlier way to prune single moves.

[10] David-Tabibi, O., Koppel, M. & Netanyahu, N. S. (2010). [Optimizing selective search in chess](https://arxiv.org/abs/1009.0550). *ICML Workshop on Machine Learning and Games*. An earlier way to learn search settings.
