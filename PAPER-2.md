# Knowing What You Don't Know: Data-Efficient Evaluation and Uncertainty-Guided Selective Search for a Small Chess Engine

*Working title. Second research draft, started 16 December 2026. Stardust, an open-source chess engine: [github.com/farilyaz/Stardust](https://github.com/farilyaz/Stardust). The first paper, "Learned Adaptive Search Pruning with Compact Neural Evaluation in Computer Chess", is cited here as [P1] (`PAPER.md`).*

> **Status of this draft.** Sections 3 and 4 describe the evaluator and its training pipeline as they stand in the repository today. Section 5 reports every result measured so far for this paper, including the negative ones. Rows marked *pending* are experiments that are running or not yet started. Sections 7 and 9 are proposals: nothing in them is a result. Notes for the author are in [Appendix B](#appendix-b-notes-for-the-author).

## Abstract

Stockfish trains its evaluator on more than 100 billion positions labelled by a large Leela network [7]. A one-person project cannot match that data, or the compute that produces it. This paper starts from that constraint. Our claim is that for a small engine the bottleneck is data and the speed at which it can be streamed through a trainer, not the width of the network, and that design choices can stand in for some of the missing data.

We make three bets and report what has been measured on each. **First, a data-efficient evaluator.** Nova, Stardust's new NNUE, keeps the old network's 1,024 neurons per side but changes everything around them: 16 king buckets, a pairwise product that makes the next layer sparse (about 9% of products are non-zero), 16 output buckets keyed on piece count and queens, a small deep head with a skip connection, quantisation-aware training and a warm start from the old network's first layer. Trained for 8.5 hours on one T4 GPU on 919 million positions from Leela Chess Zero's public data, its held-out loss fell from 0.01136 to 0.00353 and was still falling. Against Stardust 1.0 at 60 s + 0.6 s it scored +24 =34 −16 in 74 games (about +38 Elo, computed). The same pipeline on a 4-core CPU machine, which could stream only 57.9 million positions, plateaued after six epochs and lost (−112 ± 96, 16 games). One evaluation costs about 295 ns against 213 ns for the old network. **Second, a calibrated uncertainty output.** Nova predicts its own absolute error from the same deep head as its score. We argue that such an output is what the selective searches of the 1990s (B\*, Bayesian game-tree search, rational metareasoning, conspiracy numbers) lacked, and we lay out how to test that claim; a single-engine precedent reports +21.3 ± 9.2 at a short time control for a similar head [14]. Whether Nova's uncertainty is calibrated has not been measured yet. **Third, an honest account of the learned move pruner** of [P1]. In seven rounds it has not beaten plain search one ply shallower. In round 7 it reached depth 13 with 0.78× the nodes and 0.95× the time, but found a depth-16 search's move in 30 of 40 positions, against 32 of 40 for one ply less at 0.61× the time, and lost −92.8 ± 67.9 in games. We trace this to the shift between the positions it learned from and the positions the search asks about, to the cost of a hard prune compared with a reduction, and to its cost per question. Finally we propose eight experiments taken from other games, each with a pre-registered protocol.

**Keywords:** computer chess, NNUE, data efficiency, predictive uncertainty, selective search, forward pruning, Leela Chess Zero data

## 1. Introduction

A modern chess engine has two parts. The *evaluator* scores a position. The *search* decides which positions to score. Since 2020 the evaluator of almost every strong alpha–beta engine has been an NNUE, an efficiently updatable neural network whose first layer is updated incrementally as moves are made [P1]. The strongest of them are trained on enormous data. Stockfish 18's trainer "supports training on over 100 billion positions of Lc0 evaluation data" [7]. The reference schedule of the bullet trainer for a network of Stardust's old shape shows about 64 billion positions during training [9a]. Stardust 1.0's evaluator was trained on about 211 million positions, every one scored by Stardust's own search [P1].

That gap is too large to close by spending more. It can only be narrowed by spending better. This paper asks where a small project's limited data and compute buy the most strength, and answers with three bets.

**Bet 1: design can stand in for data, and width is not the lever.** Two lines of evidence say so. In board games, design choices alone have cut the training compute needed for a given strength by large factors: KataGo's ablations attribute between 1.25× and 1.65× to each of six components, about 9.1× together [2]. In chess, Stockfish's own history shows that a wider first layer pays only at very long time controls: going from 1,024 to 1,536 neurons gained +26.9 ± 1.6 Elo at a fixed 25,000 nodes per move, but about −6 Elo at a short time control and about +2 at a very long one [4]. Nova therefore keeps Stardust's width of 1,024 and spends its effort on inputs, a sparse deep head, more output buckets and a warm start (Section 3).

**Bet 2: an evaluator that knows how wrong it is can steer selective search.** Alpha–beta engines prune with fixed margins: if the static score is far enough above β, the node is cut. A fixed margin treats every position as equally predictable. Selective searches that did better, B\* [16], Bayesian search [17], rational metareasoning [18] and conspiracy-number search [20], all needed a calibrated estimate of how far a leaf's value might move. In the 1990s that estimate was hand-made or cost an extra search per leaf. An NNUE can produce it in the same forward pass as its score. Stardust's evaluator has had such an output since [P1]; Nova computes it from its deep head (Section 3.3).

**Bet 3: learned pruning decisions must beat the cheapest alternative, not the rules they replace.** [P1] proposed a *move pruner*, a second network that says whether each move is worth exploring. It has now been trained and tested in seven rounds. None has beaten plain search one ply shallower, and the reasons are informative (Section 8).

A small example shows how the three bets connect. Take two quiet middlegame positions that the evaluator scores the same, +0.40. In the first, the pawn structures are locked and nothing can happen for ten moves; a depth-6 search will agree with a depth-20 search to within a few centipawns. In the second, both kings are exposed and three pieces are hanging in sequence; the static score is close to meaningless. A fixed futility margin treats them alike. A search that knew which was which could cut the first early and spend the time on the second. The evaluator is the only component that sees the whole position, so it is the natural place to ask, provided its answer is cheap (bet 1) and calibrated (bet 2). The move pruner (bet 3) tried to learn the decision itself rather than the quantity the decision depends on, and so far that has not worked.

**Research questions.**

- **RQ1.** Can a 1,024-neuron NNUE trained on under a billion public Leela-labelled positions in one 8.5-hour GPU session beat an evaluator of the same width trained on 211 million self-scored positions, at 60 s + 0.6 s?
- **RQ2.** How much of that depends on the volume of data streamed, rather than on the architecture?
- **RQ3.** Is the evaluator's predicted error calibrated, and does using it to scale selective-search decisions gain strength at long time controls?
- **RQ4.** Why has a learned per-move pruner not beaten plain shallower search, and which changes could make it do so?

**Contributions.**

1. Nova, an NNUE with a deep head that outputs a score and its own expected absolute error, with an engine implementation that matches the trainer to 1.3 cp and an inference cost of about 295 ns per evaluation on one Apple M2 core (Section 3).
2. A training pipeline that converts public Leela data while a GPU trains on it, and a measurement of what the same pipeline yields when only a CPU is available (Sections 4 and 5.2).
3. Match results for Nova against Stardust 1.0, and a profile of where Stardust loses to full-strength Stockfish (Sections 5.3 and 5.4).
4. An argument, with the measurements that support and limit it, for why a smaller network can match a larger one (Section 6).
5. A research programme for uncertainty-guided selective search (Section 7), a diagnosis of the move pruner's failures (Section 8), and eight experiments from other games with a protocol fixed in advance (Section 9).

## 2. Related work

### 2.1 Scale, design and search in game networks

Jones trained about 200 AlphaZero agents on Hex boards of size 3 to 9 and fitted how strength depends on training and search compute [1]. On the 9 × 9 board, each additional 10× of training compute could replace about 15× of test-time search, down to a single-node search. The same study reports about 500 Elo per 10× of training compute; our notes read this figure from a rendering that showed "500500" and it should be checked against the PDF. Its agents searched with MCTS at fixed node counts on a small solvable game, so the exchange rate is an analogy for alpha–beta chess, not a measurement of it.

KataGo reached the strength of ELF OpenGo's final model with about 1.4 GPU-years against ELF's 74, a factor of about 50 [2]. Its ablations attribute much smaller factors to single components: auxiliary ownership and score targets 1.65×, global pooling 1.60×, game-specific input features 1.55×, playout cap randomisation 1.37×, an auxiliary opponent-reply policy target 1.30×, and forced playouts with policy target pruning 1.25×. The factors multiply to about 9.1×, from short runs. KataGo also grew its network during the run, from 6 blocks of 96 channels to 20 blocks of 256, adopting each larger network once its loss caught up with the smaller one [2]. Small networks were the efficient choice while data was scarce.

### 2.2 Width, inputs and data in NNUE chess engines

Stockfish widened its first layer from 1,024 to 1,536 in May 2023 and to 2,048 in July 2023 [4, 5]. Each step gained between +21 and +27 Elo at 25,000 nodes per move. At equal time, both failed the short time-control test (about −6 and −7 Elo, computed from the published game counts), were about even at the long one, and passed only at 180 s + 1.8 s (about +2.3 and +2.5). The second step cost 7% in nodes per second. Stockfish later cut the accumulator from 3,072 back to 1,024 when it added *threat inputs*, features for each piece attacked by another [6]; those inputs passed at every time control, with gains of about +2, +3.8 and +7 Elo that grew with the time control. PlentyChess's first threat network showed the same pattern more sharply: +45.5 Elo at fixed nodes, −3.1 at a short time control, +1.8 at a long one [40].

On data, Viridithas lost 87.6 Elo when trained on only 80 million positions, and its 1,536- and 2,048-wide networks gained nothing until another billion positions and twice the training turned the 2,048 network into +31.6 at fixed nodes [8]. Stockfish has trained on Leela-derived data since 2021; the nnue-pytorch documentation calls those sets "of higher quality" and warns that Leela data alone did worse than engine data followed by Leela data [9]. Nova's architecture follows the consensus of 2026 engines: pairwise products after the first layer, a sparse int8 layer into 16 neurons, a dual activation, a skip connection to the output, and output buckets keyed on material and queens, as in Caissa [41]. Obsidian's first layered network gained +27 Elo at a long time control over its single-layer predecessor [42].

### 2.3 Learned uncertainty in game search

KataGo's network predicts its own short-term error. Using that prediction to scale the exploration constant and to weight playouts gained about 75 Elo over the previous release, or about 50 Elo against an optimally tuned constant [3]. Ceres has value-uncertainty and volatility heads [35], and Leela's weight format includes a value-error head that its search does not use [36]. All three are MCTS programs.

Among alpha–beta engines, the common uncertainty signal is the magnitude of *correction history*, an online table of how far the static score has been from search results in similar positions. Stockfish, Reckless and Viridithas add it to their reverse-futility margins and use it in late-move reductions [43]. The only engine we found with a *learned* error head in alpha–beta margins is StormBreaker [14]. Its head predicts |search score − static score|, is trained with an L1 loss on residuals already in its data, and scales reverse futility, futility, razoring and ProbCut. Its author reports +25.61 ± 9.85 for a correction-history proxy and a further +21.29 ± 9.22 for the trained head, both at 8 s + 0.08 s against the previous build. These numbers are self-reported, from one engine, at a short time control. Nextfish's complexity and horizon-risk heads gave a non-significant +6.3 ± 13.9 [15].

### 2.4 The abandoned selective searches

Four families of selective search beat alpha–beta in small tests and then disappeared.

- **B\*** keeps an optimistic and a pessimistic bound for each move and expands the tree until one move's pessimistic bound exceeds every other's optimistic bound. Berliner and McConnell's probability-based B\* on the Hitech chess machine "outperformed full-tree searchers on selectivity alone" [16]. Its bounds were hand-made estimates. We have not checked its numbers against the full text.
- **Bayesian game-tree search.** Baum and Smith let the evaluator return a probability distribution over its own error, trained from data, and used it to value the tree, grow it along the most relevant lines and allocate time [17]. On Othello it outplayed a comparable alpha–beta program that had sizeable time odds. The authors note that their independence assumptions are significantly violated in practice. The size of the time odds is unverified in our notes.
- **Rational metareasoning.** Russell and Wefald value each search step by its expected effect on the move finally chosen, under a "single-step" assumption that they themselves call untenable in general [18]. In Othello their MGSS\* beat alpha–beta while expanding fewer nodes. Summaries of a later variant give figures such as "60:1" at depth 6 that we could not confirm.
- **Conspiracy numbers.** Controlled conspiracy-number search counts how many leaves must change for a node's value to cross a bound. The parallel program P.ConNerS, with depth-2 alpha–beta searches at its leaves, won the 10th Lippstadt grandmaster tournament in 2000 [20].

Best-first minimax [19] belongs with them: in Othello a best-first and alpha–beta hybrid beat alpha–beta at moderate depths. Our reading of why they disappeared, which is a synthesis rather than a finding of any one paper, is that each needed a calibrated distribution or bound at the leaves, which hand-written evaluators could not give cheaply, and each carried bookkeeping costs while alpha–beta kept gaining from transposition tables, null-move pruning and late-move reductions.

ProbCut [21] survived because it obtains its error model by regression: a shallow search predicts a deep one, and the residual's standard deviation σ sets the cut. Multi-ProbCut fitted σ per game stage and depth pair; in Othello it scored 72% over 140 games against single-pair ProbCut and matched a full-width player using about 4% of its time [22]. In chess, Jiang and Buro measured σ = 55.8 for the (3, 5) depth pair in Crafty's middlegame, and their Multi-ProbCut Crafty scored 57.0% against Yace where plain Crafty scored 42.0% at 2 min + 10 s [23]. Later tests by others did not confirm the gain.

### 2.5 Learned pruning and move selection

Giraffe's move network ranked the best move first 46% of the time and in its top three 70% of the time, falling to 28% and 55% on quiet moves, but Giraffe searched about ten times slower per node than conventional engines [24]. A per-move reduction network posted on TalkChess, applied only at depth 6 or more, halved nodes per second and lost almost 100 Elo, with labels taken from game outcomes that its author judged too noisy [26]. Realisation-probability search in shogi set each move's depth from move-category probabilities learned from game records and was reported as equivalent to a speed-up of more than 2× [25]. Late-move reductions, the hand-written rule a learned pruner competes with, are worth about 98 Elo to Stockfish [44]. [P1] reports seven negative results of Stardust's own (Tables 11 and 13 there).

### 2.6 Imitating an expensive oracle in other search problems

Mixed-integer programming solvers face the same problem as a learned pruner: an expensive decision procedure (strong branching) and a cheap imitator that must pay for itself in a strict per-node budget. Gasse and colleagues' graph network imitated strong branching and beat the solver's default rule on large problems [27], but needed a GPU; Gupta and colleagues then used the expensive model once at the root and cheap models elsewhere [28]. Learned cache replacement imitates Belady's optimal policy: Glider cut the single-core miss rate against LRU by 8.9%, against 7.1% for Hawkeye [29], and Parrot names model latency as the practical obstacle [30]. These results inform the experiments of Section 9.

## 3. The system

### 3.1 Two engines

Stardust is a principal variation search engine written in Rust, with a shared transposition table, Lazy SMP threads, Syzygy tablebases, four correction-history tables and 41 pruning and reduction constants learned from game results [P1]. The project keeps two engines that are never mixed:

- **Stardust** uses hand-written pruning only. Its rules read the evaluator's score and uncertainty, but no learned pruning decision.
- **StarWanderer** uses the learned move pruner only (`WorthMode 6`): move-count, futility, history and exchange pruning are switched off and the model alone decides which moves are searched; late-move reductions remain.

The rounds reported in Section 5.5 used `WorthMode 5`, the model on top of the hand-written rules, which is an experimental setting and neither engine. Every experiment in Section 9 states which engine it belongs to.

### 3.2 Nova

Nova (file format `SDNNUE05`) replaces the network of Stardust 1.0 (`SDNNUE03`). Table 1 compares them.

| Property | Stardust 1.0 (`SDNNUE03`) | Nova (`SDNNUE05`) |
|:---|:---|:---|
| Inputs per side | 768 piece-squares × 8 king buckets | 768 piece-squares × 16 king buckets (mirrored) |
| First layer | 1,024 per side, int16, incremental | 1,024 per side, int16, incremental |
| After the first layer | squared clipped ReLU on both halves | pairwise product: each value clamped to 0..255, the first 512 times the last 512, shifted right by 9, giving 0..127 as int8; 512 per side, 1,024 in all |
| Output buckets | 8, by material | 16: 8 by piece count × queens on the board or not |
| Hidden layers | none | L2: 1,024 → 16, int8 weights, only non-zero inputs visited; dual activation [clipped x, clipped x²] → 32. L3: 32 → 32, float, clipped ReLU |
| Outputs | 2 (score, expected error), linear in the first layer | 2 (score, expected error), from L3 plus a skip connection from L2's 32 values |
| Training | Stardust-scored positions (≈211M) | Leela-scored positions (Section 4), first layer warm-started from Stardust 1.0 |
| File size | 12,650,604 bytes | about 25.5 MB (computed from the format) |

*Table 1. The old and the new evaluator. The width of the first layer is unchanged. Everything that changed is either before it (king buckets) or after it (the pairwise product and the head).*

Three choices matter for the argument of Section 6.

**The pairwise product makes the head sparse.** Multiplying two clamped halves lets neurons gate each other, as a product of features can express "this piece is attacked *and* that king is open", which a sum cannot. It also halves the width entering the head, and most products are zero: in our measurements about 9% are non-zero, so the sparse L2 visits about 92 of 1,024 inputs per evaluation (computed).

**The head is small and deep.** L2 into 16 neurons, a dual activation and L3 of 32 give the network a place to combine features that costs almost nothing compared with the first layer. The first layer is updated incrementally and its cost grows with its width on every move. The head is evaluated once per position and its cost is dominated by the non-zero inputs.

**Output buckets keyed on queens.** Positions with and without queens differ in king safety more than in anything piece count alone captures. Caissa uses the same 16 buckets [41].

**Quantisation-aware training.** During training the pairwise product is rounded to the engine's int8 grid with straight-through gradients, so the trained network and the quantised one agree.

### 3.3 The uncertainty output

Nova's second output estimates the absolute error of its first. The trainer computes, for each position, the error of the score output against the label, |x − s| in the sigmoid's logit units (score / 400), clipped at 1, and trains the second output u towards it with a squared loss of weight 0.05. The gradient of this target is detached, so the uncertainty output learns about the score output without pulling it. In Stardust 1.0 this output was a second linear read-out of the first layer; in Nova it shares the deep head with the score, so it can learn which *kinds* of positions are hard rather than which pieces are on the board.

Stardust's search already uses the output. Three hand-written margins widen with it:

| Rule | Margin, with *u* the predicted error in centipawns | Effect of a larger *u* |
|:---|:---|:---|
| Reverse futility pruning | (75 + 9*w*₂₁) · depth + *u* · (0.5 + 0.2*w*₂₂) | cut a node above β less often |
| Razoring | (220 + 25*w*₂₃) · depth + *u* | drop to captures-only less often |
| Futility pruning of quiet moves | 90 + 15*w*₁₆ + (90 + 12*w*₁₇) · depth + *u* · (1 + 0.3*w*₁₈) | skip quiet moves less often |

*Table 2. Where the predicted error enters Stardust's search today (`src/pruning.rs`). The w terms are learned constants; all zeros give the hand-written rule. The coefficients were learned with the old network's uncertainty and have not been retuned for Nova.*

This is the only use so far. Late-move reductions, null-move pruning, ProbCut, singular extensions, aspiration windows and time management do not read it. Whether Nova's output is calibrated, meaning that positions predicted to have an error of 60 cp have a mean error near 60 cp, has not been measured (Table 13, *pending*).

### 3.4 Exactness and cost

The engine's inference is checked against the trainer on 2,000 positions (Table 3).

| Measure, 2,000 positions | Maximum gap | Mean gap |
|:---|---:|---:|
| Score | 1.3 cp | 0.27 cp |
| Uncertainty | 0.7 | — |

*Table 3. Engine against trainer. The engine is the network that was trained, up to integer rounding.*

| Implementation, one evaluation, Apple M2, one core | Time |
|:---|---:|
| Nova, first scalar version | 2,045 ns |
| Nova, with NEON pairwise products, a fused sparse L2 over the non-zero products and a transposed L3 | ≈ 295 ns |
| Stardust 1.0 (`SDNNUE03`), for reference | ≈ 213 ns |

*Table 4. Evaluation cost. Optimisation made Nova about 6.9 times faster (computed); it remains about 1.4 times as expensive per evaluation as the old network. Nodes per second in a full search, where evaluation is only part of each node's cost, have not been measured for Nova (pending).*

## 4. Data and training

### 4.1 Where the labels come from, and what is never used

Every label in Stardust 1.0's evaluator came from Stardust's own search: self-play games and Lichess human games scored by Stardust [P1]. Nova is trained on Leela Chess Zero's public training data with Leela's own evaluations. **Stockfish's evaluations are never used as training labels**, and the Lichess evaluation database is not used either. Stockfish is only an opponent.

The files used are the test80 games relabelled with Leela's BT4 value head [10], in the "v6" variant. In that variant a Stockfish multi-PV search was used, before relabelling, to drop positions with only one good move, about 9% of positions [13]. No Stockfish number reaches a label, but Stockfish did influence which positions were kept. We state this rather than hide it; Section 10 lists the cleaner alternatives.

Leela Chess Zero's training data is published under the Open Database License (ODbL 1.0), with individual contents under the Database Contents License [11]. We thank the Leela Chess Zero project for making it public. Leela's search value *q* is mapped to centipawns by the lc0 rescorer as cp = 660.6·*q* / (1 − 0.9751875·*q*¹⁰) [12].

### 4.2 Streaming conversion

A binpack stores a game as a starting position followed by moves and score deltas, at about 2.4 bytes per position. Stardust's training record is 32 bytes. A month of Leela data cannot be expanded whole onto a cloud machine's disk, so filtering and subsampling happen during conversion:

1. **Filter.** `tools/binpack-text` drops search-tree samples, positions without a score, positions before ply 16 and scores beyond a cap. `stardust convert` then drops positions in check and positions whose stored move is a capture or a promotion.
2. **Subsample.** Keep one position in *k* at random (k = 8 in round 1, 12 on the CPU machine, 4 in round 2). Random keeping also breaks up runs of consecutive positions from one game.
3. **Calibrate the scale.** Leela's centipawns are not Stardust's. Before converting, a sample of the first month is converted at seven candidate scales (150 to 550 units per pawn), and the scale at which Stardust 1.0's network has the lowest loss is used.
4. **Stream.** Several converters write shards of up to 8 million positions while the GPU trainer runs with `--watch`, sampling whichever shards exist. Training never waits for conversion to finish, and the disk holds only what has not yet been deleted.

### 4.3 Loss and schedule

The score target blends Leela's score and the game result: 0.9 · σ(*s* / 400) + 0.1 · result, where σ is the logistic function. The score loss is the squared difference between σ(*x* / 400) and that target; the uncertainty loss is described in Section 3.3. The learning rate decays with the time used rather than with epochs, so a run is set by its time budget. Held-out positions come from a separate file. Training runs on free Kaggle GPU sessions (one T4, at most 30 GPU hours a week).

### 4.4 Warm start

Nova's first layer starts from Stardust 1.0's trained first layer. Each of Nova's 16 king buckets copies the old bucket that covered its squares. The head starts small and random. Training therefore refines a working set of features instead of starting from noise, and the starting held-out loss (0.01136 in round 1) is the loss of trained features read by an untrained head.

### 4.5 Runs

| Run | Hardware | Duration | Data | Positions | Held-out loss, start → best |
|:---|:---|---:|:---|---:|:---|
| Nova round 1 | Kaggle, one T4 GPU | 8.5 h | test80 2024, Jan, Feb, Mar, May; keep 1 in 8; 145 shards; learning rate 0.0005; score scale 550 | 919,453,576 | 0.01136 → 0.00353 (epoch 28 of 29), still improving |
| CPU run | rented 4-vCPU cloud machine | 8 h | test80 2024, June only (disk-limited); 1,394,575,781 read, 72,014,672 written (keep 1 in 12) | 57.9M used | 0.01110 → 0.00432 (epoch 6, 2.3 h); 0.00442 at the end, no better for 10 epochs |
| Nova round 2 | Kaggle, one T4 GPU | 8.5 h | Jan–Jun 2024, keep 1 in 4; continues round 1, learning rate 0.0003 | ≈ 3B available | 0.00351 → 0.00352; the log ends after 2.7 h, no improvement |

*Table 5. Training runs. The two completed runs use different held-out sets, so their losses can be compared only within a run. On the CPU run's held-out June positions, Stardust 1.0's network scores 0.00879.*

## 5. Experiments and results

All games are paired: each opening is played twice with colours reversed. Elo differences are 400 log₁₀(*p* / (1 − *p*)) for a score fraction *p*. One thread per engine. Margins are approximate 95% intervals as reported by the match tool: 1.96 standard errors of the mean score of a game pair, from the spread of the five pair outcomes (pentanomial), converted to Elo. They can be much narrower than per-game (trinomial) margins for the same totals; −92.8 ± 67.9 for +7 =20 −19, for example, would be about ± 77 if the 46 games were independent. Values marked *computed* are point estimates we derived from the totals.

### 5.1 What "small" means here

Table 6 places the three evaluators in this paper against Stockfish's, to fix the scale of the comparison.

| Network | First layer per side | Head | Training positions | Labels from |
|:---|---:|:---|---:|:---|
| Stardust 1.0 (`SDNNUE03`) | 1,024 | none | ≈ 211M | Stardust's search |
| Nova round 1 | 1,024 | 16 → 32 → 2, sparse | 919M | Leela BT4 |
| Nova, CPU run | 1,024 | 16 → 32 → 2, sparse | 57.9M | Leela BT4 |
| Stockfish (2026), for scale | 1,024 (pairwise → 512) plus about 60,000 threat and 4,560 pawn-pair inputs | 32 → 32 → 1 | over 100B | a Leela network [7] |

*Table 6. Same width, different data. Stockfish's figures are from its documentation and source [6, 7]; they are not measured by us.*

### 5.2 Data volume: the GPU run against the CPU run

The two completed runs used the same architecture, the same warm start and the same converter. They differ in data volume by a factor of about 16 (919M against 57.9M positions, computed), in the months they drew from, and in hardware.

**The small run plateaued.** On the CPU machine, held-out loss reached its best (0.00432) at epoch 6, after 2.3 hours, and did not improve for the remaining ten epochs. The machine read 1.39 billion positions in 8 hours but could only keep 72 million of them on its disk, and the trainer cycled through that set. **The large run did not.** On the GPU, with conversion keeping pace with training, held-out loss was still falling at the last epoch, and the best epoch was the 28th of 29.

The plateau is the same shape [P1] found for Stardust 1.0's 1,024 network on 211M positions, and that the Viridithas history records at 80M [8]: a network that has seen its data a few times starts to memorise it.

**A lower loss did not mean a stronger engine.** On the CPU run's held-out June positions, the CPU network's loss (0.00432) is half that of Stardust 1.0 (0.00879). Yet it lost to Stardust 1.0 in games (Table 7). Part of the loss gap is only label mismatch: Stardust 1.0 never saw Leela's scores, so it is graded on a scale it was not trained for. The result agrees with [P1] and with the nnue-pytorch documentation [9]: held-out loss compares runs on the same data and nothing else.

### 5.3 Nova against Stardust 1.0

| Network, vs Stardust 1.0 at 60 s + 0.6 s | Where played | Games | W / D / L | Elo |
|:---|:---|---:|:---:|---:|
| Nova round 1 (GPU, 919M) | cloud machine | 16 | 4 / 10 / 2 | +44 (computed) |
| Nova round 1 (GPU, 919M) | Apple M2, locally | 58 | 20 / 24 / 14 | +36.1 ± 39.1 |
| **Nova round 1, both sets** | | **74** | **24 / 34 / 16** | **+38 (computed)** |
| Nova, CPU run (57.9M) | cloud machine | 16 | 1 / 9 / 6 | about −112 ± 96 |
| Nova round 2 (≈ 3B) | — | — | — | not played: no better than round 1 on held-out data |

*Table 7. Nova against the network it replaces, one thread each. The two sets of round-1 games were played on different machines and are combined only as totals. None of these results is yet significant at the usual 95% level on its own; the combined margin needs the per-pair results (Appendix B).*

**Interpretation.** RQ1 has a provisional answer: the network trained on 919M Leela positions in one GPU session scored 55% against Stardust 1.0 in 74 games at 60 s + 0.6 s, despite costing 1.4 times as much per evaluation and despite search constants tuned for the old network. The sample is small. RQ2 has a provisional answer too: with the same architecture and warm start, 16 times less data gave a network that lost. That comparison is confounded by the months used (one against four) and rests on 16 games, so it shows direction, not size.

### 5.4 Where Stardust loses to Stockfish

To see which bet matters most, we logged each engine's search depth in ten games between Stardust 1.0 and full-strength Stockfish at 60 s + 0.6 s, one thread each.

| Measure, 10 games | Stardust 1.0 | Stockfish |
|:---|---:|---:|
| Result | 0 wins, 4 draws, 6 losses | |
| Average depth | 25.6 | 27.5 |
| Median depth | 23 | 22 |
| 90th percentile depth | 33 | 48 |
| Maximum depth | 100 | 90 |
| Nodes per second | 1,279k | 626k |

*Table 8. Search shape against full Stockfish. Stardust searches about twice as many nodes per second (computed: 2.04×) and reaches the same median depth, but Stockfish's deepest searches go much further.*

Two observations from these games set the agenda. **The losses were decided in the middlegame**, where the evaluation is the deciding factor: the games were lost before either engine's depth advantage could appear. **The depth gap was largest in the endgame**, in knight-and-bishop endings, where Stockfish's 90th-percentile depth comes from. The first points to the evaluator (bets 1 and 2). The second points to the search's selectivity in simple positions, where a well-calibrated uncertainty should be low and should license deeper cuts (bet 2). Stardust's higher node rate on a slower search says the same thing as [P1] found with an earlier build: Stockfish buys more depth per node.

### 5.5 The move pruner, rounds 3 to 7

[P1] described the move pruner: a network that reads the position after each move and says *explore* or *prune*, trained on whether a depth-15 search of the move comes within 50 cp of a depth-16 search of the parent. Table 9 collects every round that has been played in games. The yardstick is `stardust depth-check`: nodes and time to depth 13, and how often the search picks the move a depth-16 search picks, with plain search one ply shallower as the reference.

| Round | Labels; pruner width | Model: nodes, time, depth-16 move found | No model: found | One ply less: nodes, time, found | Games vs no model, 60 s + 0.6 s | 10 s + 0.1 s |
|:---|:---|:---|:---|:---|:---|:---|
| 3 | 62,137; 512 | 0.76, 1.26, 29 of 40 (safest version) | 29 | 0.58, 0.57, 28 | −137 ± 51 (+6 =33 −33) | −166 to −238 |
| 4 | 1,682,312; 512 | 0.87, 1.55, 32 of 40 | 28 | — | −149 ± 60 (+1 =29 −22) | — |
| 5 | 2,990,104; 32 | 0.72–0.89, 0.97–1.02, 26–29 of 40 | 31 | about 0.6 time, 31 | −70 ± 53 (+4 =24 −12) | −93 ± 45 |
| 6 | — | — | — | — | −45.6 ± 65.5 | — |
| 7 | — | 0.781, 0.953, 30 of 40 | 34 | 0.625, 0.614, 32 | −92.8 ± 67.9 (+7 =20 −19) | −98 to −213 |
| StarWanderer (`WorthMode 6`) | — | — | — | — | *pending* | — |

*Table 9. Every move-pruner round played in games, all with `WorthMode 5` (the model on top of the hand-written rules) and 40 positions at depth 13, except StarWanderer. Dashes are values not recorded in the round summaries available for this draft. Rounds 3 to 5 are reported in full in [P1], Section 6.4.*

The pattern is consistent across five rounds and two model sizes. **Every round lost in games, at both time controls.** **No round beat one ply less in the depth check.** In round 7, the closest so far on cost, the pruner saved 22% of the nodes and 5% of the time and found the depth-16 move in 30 of 40 positions, two fewer than plain search one ply shallower, which saved 39% of the time. Round 4 found the depth-16 move more often than no model (32 against 28) but cost 1.55 times the time. With data, the pruner's judgement improved; with the cache fix of [P1], its cost fell. It has not yet done both at once. Section 8 discusses why.

### 5.6 Earlier results this paper builds on

| Result | Value | Source |
|:---|:---|:---|
| Stardust 1.0 vs Stockfish `UCI_Elo` 3190, 60 s + 0.6 s | +134 ± 59 (32 / 18 / 10) | [P1], Table 15 |
| 41 search constants learned from game results, three rounds | +43 ± 20, +91 ± 20, +26 ± 17 | [P1], Table 10 |
| Correlation of static scores, 512 vs 1,024 neurons, 10,000 positions | 0.989 | [P1], Table 1 |
| Same move at depth 10, 512 vs 1,024 neurons | 64.5% (one more ply: 86.1%) | [P1], Table 1 |
| Rank correlation with Stockfish's network, 512 and 1,024 neurons | 0.926 and 0.926 | [P1], Table 2 |
| Learned per-decision controllers replacing rules | −10 to −149 | [P1], Table 11 |
| Node-level pruning verdicts | no better than random cuts | [P1], Table 13 |

*Table 10. Results from [P1] used in the argument below.*

## 6. Why a small network can win

The question this section answers is practical: why should an engine with 1,024 neurons per side and under a billion positions expect to compete with networks trained on a hundred times the data, and when does adding width help? The argument has four parts. Each is supported by a measurement, and each has a limit we state.

### 6.1 Knowledge per evaluation is paid for in depth

At equal time, a network's strength is the product of what it knows per evaluation and how many evaluations it can afford. Stockfish's two width increases measure the exchange rate precisely [4, 5]. Each bought +21 to +27 Elo at a fixed node count, which is what the network learned. Each lost most of it at equal time below the longest time controls, because the wider layer slowed the search by about 7%. Only at 180 s + 1.8 s did knowledge outweigh speed, and then by about +2 Elo. PlentyChess's threat inputs showed the same curve [40]: +45.5 at fixed nodes, +1.8 at a long time control.

Table 6 of [P1] gives the depth arithmetic. With an effective branching factor *b*, a factor *f* in speed is worth log *f* / log *b* plies. Nova's evaluation costs 1.4 times the old one; if evaluation were the whole cost of a node, that would cost about 0.5 ply at *b* = 2 and about 0.7 ply at *b* = 1.6 (computed). Evaluation is only part of a node's cost, so the real loss is smaller; it has not been measured. Nova scored +38 (computed) in 74 games against the old network despite this. If that result holds up over more games, what its head learned was worth more than that fraction of a ply at 60 s + 0.6 s.

**Limit.** Jones's exchange rate on Hex [1] was about 15× of search per 10× of training. It measures MCTS on a solved small game, not alpha–beta chess, and we use it only to show that such an exchange rate exists and is not one-to-one.

### 6.2 Width needs data before it pays

A wider network has more parameters to fit. Without enough positions it fits them to noise. Viridithas's wider networks gained nothing until they had another billion positions [8]. KataGo grew its network during training and adopted each larger one only once its loss caught up [2]. Stardust's own history says the same at a smaller scale: its 1,024-neuron network trained on 211M positions reached its best held-out loss within a few epochs and stayed about 29 Elo behind the 512-neuron one in fast games (project training logs and match records); doubling the width changed the static scores very little (correlation 0.989) while changing which move it played in a third of positions.

Nova's two runs repeat the lesson with the architecture held fixed. On 57.9M positions the loss stopped improving after six epochs and the network lost its 16-game match. On 919M it was still improving after 29 and the network won. Width was the same in both. The variable that changed the outcome was the volume of data streamed, which in turn was set by whether the machine could convert data as fast as it trained.

**Limit.** The two runs also differ in months and hardware, and the CPU network's games are only 16. A clean test trains the same months at two subsampling rates on the same hardware (Section 9, E-D1).

### 6.3 Design adds knowledge where it is cheap

If width costs speed and data, knowledge has to come from somewhere else. Nova adds it in three places where the cost per evaluation is small.

- **Before the first layer: king buckets.** Going from 8 to 16 king buckets doubles the first layer's weights but not its cost per move, because only one bucket is active per side. The cost is in data: each bucket sees fewer positions. Factorised training, in which every bucket adds to a shared table (`ARCHITECTURE.md`), and the warm start reduce that cost.
- **After the first layer: the pairwise product and the head.** The product lets pairs of features interact, which a single-layer network cannot express, and makes the head's input about 91% zeros. The head therefore costs roughly 92 × 16 multiply–adds in L2 plus about 1,000 in L3 (computed from the shapes), far less than the first layer's incremental update. Obsidian's first layered network gained +27 at a long time control [42].
- **In the output: queen-aware buckets.** Sixteen buckets instead of eight cost nothing at inference: one is chosen per position.

KataGo's ablations give the best quantified support for the general claim: design choices that give the network the right inputs and targets saved between 1.25× and 1.65× of training compute each, and about 9.1× together [2]. Stockfish's cut from a 3,072- to a 1,024-wide accumulator when it added threat inputs [6] is the chess example: better inputs made width unnecessary.

**Limit.** We have not ablated Nova's components. We do not know which of the king buckets, the product, the head or the output buckets earned the +38. Section 9 lists the ablations.

### 6.4 A warm start spends old data again

Nova's first layer begins as Stardust 1.0's, which was trained on 211M positions that cost far more to label than Leela's. The warm start carries that work forward. The first round's starting loss (0.01136) is the loss of trained features read by a random head. How much of the fall to 0.00353 came from the head learning to read old features, and how much from the features themselves changing, has not been separated (Table 13, E-D2). KataGo's practice of training a larger network on the same data as the smaller one, and switching only once it catches up [2], is the same idea at a different scale.

### 6.5 What follows

Putting the four parts together gives a rule for a small project:

1. **Keep width where the data can support it.** For Stardust that is 1,024 per side until there are several billion positions.
2. **Spend design effort on cheap knowledge:** inputs, a sparse head, output buckets, auxiliary targets.
3. **Make the pipeline stream.** The CPU run read 1.39 billion positions and used 58 million. The GPU run used every position it converted. The throughput of conversion, not the GPU, was the bottleneck in the run that failed.
4. **Measure at the time control the engine will play.** Width and inputs that gain at fixed nodes can lose at equal time [4, 5, 40].

A smaller network beats a larger one when the larger one's extra knowledge is worth less than the depth it costs, or when the larger one has not seen enough data to have that knowledge. At Stardust's scale, the second condition holds for any network wider than 1,024, and the first holds for any network more than a fraction of a ply slower.

## 7. Uncertainty-guided selective search

### 7.1 What the old searches were missing

Each search in Section 2.4 needed an answer to one question at every leaf: *how far could this value move if we searched deeper?* B\* needed optimistic and pessimistic bounds. Baum and Smith needed a probability distribution over the evaluator's error. Russell and Wefald needed the expected change in the final decision from one more step. Conspiracy numbers needed to know how many leaves would have to be wrong. ProbCut, the one survivor, answers the question once per depth pair with a regression and a single σ, and Multi-ProbCut once per game stage.

None of these could get a per-position answer cheaply. Hand-written bounds were poorly calibrated, and estimating them by search made every leaf a small search. An NNUE head answers in the same forward pass as the score, at the cost of one extra output row. For Nova that row reads features the score already computed.

### 7.2 What has to be shown first

An uncertainty output is useful only if it is calibrated and if it carries information the search does not already have. Two measurements must come before any game:

- **Calibration.** Bin positions by predicted error and compare each bin's mean predicted error with its mean actual error, against the Leela label and against Stardust's own depth-12 search. Report the reliability curve and the rank correlation.
- **Redundancy with correction history.** Every top engine estimates the same quantity online from |correction history| [43]. If Nova's head and |correction| are highly correlated on the same positions, the head adds little. If they are not, they may be complementary: one learned offline from the position, one from this game's search.

### 7.3 Planned experiments

| # | Experiment | What is changed | Engine | Measure | Status |
|:---|:---|:---|:---|:---|:---|
| U1 | Calibration of Nova's uncertainty | nothing; analysis only | — | reliability curve; rank correlation with actual error, against Leela labels and against depth-12 search | *pending* |
| U2 | Four margin scalers | reverse futility, futility and razoring margins scaled by (a) nothing, (b) \|correction\|, (c) the head (current), (d) both | Stardust | SPRT at 60 s + 0.6 s for each pair; correlation of head and \|correction\| | *pending* |
| U3 | Uncertainty in late-move reductions | reduce one ply less when *u* is in the top decile, one more in the bottom decile | Stardust | SPRT at 60 s + 0.6 s | *proposal* |
| U4 | Learned-σ ProbCut | ProbCut margin *b* + *t*·σ(*u*) per position instead of one constant | Stardust | offline precision and recall of cuts; then SPRT | *proposal* |
| U5 | Uncertainty-scaled aspiration windows | initial window δ = base + *k*·*u* at the root | Stardust | re-search counts; SPRT | *proposal* |
| U6 | B\*-style interval at the root | two quantile heads (10th and 90th percentile of the deep score) trained with a pinball loss; root time goes to the move whose interval most overlaps the best move's | StarWanderer | nodes to solve a fixed suite; then SPRT | *proposal* |

*Table 11. Uncertainty experiments. U2 is the first: it needs no retraining and answers whether the head adds anything to what every other engine already uses. The search constants must be retuned for Nova before any of them (Section 10).*

Experiments U2 to U5 change only the inputs of hand-written rules and keep them hand-written, so they belong to Stardust. U6 replaces the root's decisions with a learned rule and belongs to StarWanderer.

**What would count as success.** For U2, the claim holds if arm (d) beats arm (b) at 60 s + 0.6 s. If (b) matches (c), that is a result too: it would show that online tables recover what the head learns, and the head would have to justify itself elsewhere.

**What could stop it.** Baum and Smith noted that their independence assumptions were violated [17]: errors at sibling leaves are correlated, so a search that trusts each leaf's interval separately may compound mistakes. The uncertainty output is trained against a label that is itself an estimate, Leela's evaluation, so it predicts disagreement with Leela, not error against the truth. And its scale moves with each retrained network, so every coefficient that reads it must be retuned.

## 8. What the move pruner teaches

The move pruner asked a network to make a decision: search this move, or do not. The evaluator's uncertainty output asks it for a quantity, and lets hand-written rules make the decision. Section 5.5 shows the first approach losing in every round played in games; [P1]'s Table 10 shows learned constants that modulate hand-written rules gaining +43, +91 and +26 Elo. This contrast is the main lesson so far, and it has three parts.

### 8.1 The positions it learns from are not the positions it is asked about

The pruner's labels come from self-play game positions, every fourth position of each game. In the search it is asked about every position the tree reaches, most of which no sensible game would reach: positions after a blunder, after a null move, three plies into a refutation. A 5% miss rate measured on game positions is therefore an optimistic estimate of the miss rate inside the tree. The same shift was one of the three reasons [P1] gave for the failure of its earlier decision models. The fix is the one imitation learning uses: collect labels from the positions the deployed policy visits, in this case positions inside the depth-16 search itself, including those the pruned search reaches.

### 8.2 A hard prune is a larger bet than a reduction

A pruned move is never searched. A reduced move is searched shallower, and searched again in full if it beats α. [P1] measured the difference directly: pruning outright near the root cut agreement with a depth-16 search from 85 to 55 of 100 positions, and turning prune verdicts higher in the tree into reductions recovered it to 79. The hand-written rules mostly reduce; the move pruner mostly prunes. A refutation that the pruner drops makes a bad line look good, and that error travels straight to the root. One extra ply of reduction already saves about a third of the work for a few extra misses per thousand decisions ([P1], Table 12); the pruner has to beat that trade-off with a harder action.

### 8.3 The pruner competes with the cheapest alternative

Plain search one ply shallower is free to implement and always available. In every round where it was measured, it reached the same or better agreement for less time than the pruner (Table 9). A per-move model costs time on every question: 38% for the 32-neuron model before the cache fix and 18.5% after it ([P1], Section 6.4). The TalkChess reduction network halved nodes per second and lost almost 100 Elo [26]; Giraffe's move network bought strength at equal nodes and lost it at equal time [24]. A learned pruner must save more than it costs and lose less than one ply loses. So far it has managed one or the other.

### 8.4 What changes next

The diagnosis points to four changes, each testable on the round machinery of [P1]:

1. **Labels from inside the tree** (Section 8.1).
2. **Reduce instead of prune** except within two plies of the leaves.
3. **Output a calibrated probability, not a verdict,** and set thresholds per remaining depth on held-out labels from inside the tree, as a conformal threshold would.
4. **Judge StarWanderer, not mode 5.** Every round so far put the model on top of the hand-written rules, so its prunes came in addition to theirs. StarWanderer, with the model alone, is the design the project committed to; its first full match is pending (Table 9).

**Stopping rule.** If three consecutive rounds with at least a million labels each and the first two changes in place fail to beat one ply less in the depth check, the per-move pruner will be reported as a negative result and its compute moved to the uncertainty experiments.

## 9. Proposed experiments from other games

### 9.1 The programme

Table 12 lists eight ideas from other search domains. Each row states the evidence in its home domain, whether it has been tried in chess as far as our notes found, and the experiment we propose. Every row is a proposal; none has been run.

| # | Idea | Home domain | Evidence there | Tried in chess? | Our experiment | Engine | Status |
|:---|:---|:---|:---|:---|:---|:---|:---|
| E1 | Auxiliary training targets | Go (KataGo) | removing ownership and score targets needs 1.65× the training; opponent-reply policy 1.30× [2] | Lc0 has WDL and moves-left heads (MCTS); no alpha–beta NNUE found; Viridithas tried four multi-head WDL nets and kept none [43] | an extra head predicting the material balance 8 plies later, loss weight 0.1, dropped at inference; two networks on the same positions, compared at 60 s + 0.6 s | Stardust (evaluator only) | *proposal* |
| E2 | Multi-ProbCut with learned per-position margins | Othello (Buro) | 72% over 140 games vs single-pair ProbCut; equal strength at about 4% of full-width time [22]; Logistello 6–0 vs the world champion [23] | Jiang and Buro in Crafty: 42.0% → 57.0% vs Yace at 2 min + 10 s; not confirmed by later testers [23] | log about 5M (shallow, deep) score pairs; margin *b* + *t*·σ with σ from Nova's uncertainty (U4) or a small regression per bucket | Stardust | *proposal* |
| E3 | Depth-first proof-number mate probe | Shogi (tsume), checkers proof, Go life and death | standard mate solver in shogi; central to solving checkers [33, 34] | only as standalone mate solvers and in variant modes [33] | at PV and cut nodes with high king danger, a df-pn search over checking moves, at most 500 nodes; mate-suite solve rate at fixed time, then 60 s + 0.6 s | Stardust | *proposal* |
| E4 | Learned transposition-table replacement | CPU caches (Hawkeye, Glider) | Glider −8.9% misses vs LRU, Hawkeye −7.1% [29] | none found | record TT stores and probes on 10,000 positions; label each entry by whether it is later hit usefully (Belady oracle); fit a small table over depth, bound, age and node type; replace the replacement priority with it | either, if frozen to a table | *proposal* |
| E5 | Learned value of computation for time management | Rational metareasoning (Othello) | MGSS\* beat alpha–beta with fewer nodes [18] | hand-tuned stability heuristics; Nextfish complexity scaling +6.3 ± 13.9 [15] | predict P(the best move changes in the next iteration) from root features (stability, score change, uncertainty, best move's node share); stop when its expected value is below the time cost; equal total time at 60 s + 0.6 s | StarWanderer first | *proposal* |
| E6 | Tablebase-first curriculum | Rubik's cube (DeepCubeA) | trained backward from the goal; solved 100% of 1,000 test cubes, a shortest path in 60.3% [31] | none found | pretrain on Syzygy-labelled 5- to 7-piece positions, then the Leela schedule; compare with Nova at equal total positions on an endgame suite (knight-and-bishop endings, Section 5.4) and at 60 s + 0.6 s | Stardust (evaluator only) | *proposal* |
| E7 | Gumbel-style root allocation | Go, chess and Atari (Gumbel MuZero) | policy improvement guaranteed with few simulations [32] | not in alpha–beta | sample root moves without replacement and halve candidates as depth grows; mainly as a cheap label generator for the pruner | StarWanderer | *proposal* |
| E8 | Hard-example mining by shallow–deep disagreement | Go (KataGo policy-surprise weighting) | "one of the larger improvements", no number given [3] | Stockfish filters positions; weighting by disagreement not found | weight training positions by \|Nova static − Leela score\| or by a depth-4 vs depth-12 gap; equal positions, 60 s + 0.6 s | Stardust (evaluator only) | *proposal* |

*Table 12. Experiments from other domains. "Tried in chess?" reports what our notes found, which is not proof of absence (Appendix B).*

Two data experiments test the claims of Section 6 directly:

| # | Experiment | Status |
|:---|:---|:---|
| E-D1 | Same months, same hardware, keep 1 in 4 vs 1 in 32: does data volume alone reproduce the plateau of Section 5.2? | *proposal* |
| E-D2 | Ablations of Nova: 8 vs 16 king buckets; pairwise product vs squared clipped ReLU; 8 vs 16 output buckets; head vs no head; warm start vs from scratch, each on the round-1 data | *proposal* |

*Table 13. Experiments on data and design. E-D2 needs about 8.5 GPU hours per arm, so it will be run one arm at a time, in order of expected effect.*

### 9.2 Pre-registered protocol

The protocol below is fixed before any experiment in Tables 11 to 13 is run. Results that deviate from it will be reported as exploratory.

| Item | Rule |
|:---|:---|
| Primary measure | Elo at 60 s + 0.6 s, one thread each, the same hash size for both engines |
| Openings | a fixed opening set, recorded with each result; every opening played twice with colours reversed |
| Screens | 10 s + 0.1 s or depth checks may discard a candidate; they never support a claim of a gain |
| Sequential tests | SPRT with H0: 0 Elo, H1: +10 Elo, α = β = 0.05; stop at a decision or at 4,000 games, and report a run that reaches the cap as inconclusive |
| Headline numbers | fixed counts of 1,000 games (500 pairs), giving roughly ± 20 Elo at 95% for a near-even match with about half draws (computed); no early stopping except for crashes |
| Learned components | never judged on fewer than one million labels (pruner) or one full 8.5-hour training session (evaluator) |
| Search constants | retuned for each new evaluator before any search experiment that compares against it |
| Engines | Stardust experiments may not use any learned pruning decision; StarWanderer experiments use `WorthMode 6` |
| Reporting | every run reported, including negative and inconclusive ones, with W / D / L, Elo ± 95% margin, and pentanomial counts where available |
| Stopping a line of work | three consecutive failures at SPRT for the same idea end that idea in this paper |

*Table 14. Protocol.*

## 10. Limitations

- **The score scale sat at the edge of its sweep.** Round 1 converted Leela's scores at 550 units per pawn, the largest scale tried; Stardust 1.0's loss was still falling there (0.00911 at 450, 0.00882 at 550). The best scale may be larger, so later rounds should sweep further before converting.

- **Small samples.** Nova's result rests on 74 games and the CPU network's on 16. Neither is significant on its own at 95%. The round-2 match and the fixed-count runs of Table 14 will replace them.
- **Two machines.** Nova's round-1 games were played on a cloud machine and on the author's Apple M2. Elo differences from different machines and builds are combined here only as totals.
- **Search constants tuned for the old network.** The 41 learned constants, including the coefficients that read the uncertainty output, were learned with Stardust 1.0's network. Nova changes the scale of both outputs. Its +38 may understate it, or the constants may favour the old network in ways we have not measured.
- **The data comparison is confounded.** The GPU and CPU runs differ in data volume, in the months used and in hardware (Section 5.2).
- **Held-out losses from different sets.** The two runs' losses cannot be compared with each other, and neither predicts games.
- **The labels are Leela's, with Stockfish's selection.** The v6 files dropped about 9% of positions using a Stockfish search. Non-v6 files, or raw Leela chunks rescored with the lc0 rescorer, would remove that influence [12, 13].
- **Uncertainty against a teacher.** Nova's uncertainty output predicts its disagreement with Leela's evaluation, which is itself an estimate.
- **Search-shape data from ten games.** Table 8 is a profile, not a measurement of strength. An earlier profile in [P1] (median depth 17 for both engines) came from a different build and sample.
- **Move-pruner summaries are incomplete.** Table 9 lacks label counts and depth checks for rounds 6 and 7, and every round used `WorthMode 5`, not StarWanderer.
- **Absence of prior work is not proven.** The "tried in chess?" column of Table 12 reflects searches of forums, the Chess Programming Wiki and arXiv, not of every engine's source or chat channels.

### 10.1 What happened after this draft: the plain network with the same data

Nova was compared with a network trained on Stardust's own positions, so the design and the data changed together. When the old, plain 1,024-neuron design was itself trained on Leela data, three hours gave **+106.9 ± 28.0 Elo** (242 games at 60 s + 0.6 s, SPRT passed), and two more rounds gave +19.3 ± 10.5 and +17.3 ± 9.8. Most of what Section 5.3 credits to Nova's design can therefore be the data. **The two designs have not yet been compared on equal data and equal training.**

The plain design then reached a limit of its own: 10.8 more hours on 2.0 billion positions gave +7.1 ± 11.8 (832 games).

The warm start of Section 4.4 is also in doubt. Nova multiplies first-layer neurons in pairs, and in neurons copied from the plain network almost every product is zero: 1.2% of the head's inputs were non-zero after a copied start, against 70% after a random one (20,000 positions). A controlled comparison of the plain design, two hidden layers and three hidden layers, from both starts and on the same positions, is running. The conclusions below stand only as far as it confirms them.

## 11. Conclusion

A small chess engine cannot buy Stockfish's data. It can choose how to use the data it has. Nova kept the old network's width and changed everything around it, trained for one 8.5-hour session on public Leela data, and scored 55% against the network it replaces in 74 games at 60 s + 0.6 s, at 1.4 times the cost per evaluation. The same design trained on 16 times less data stopped improving within six epochs and lost. At this scale, the lever is the data streamed through the trainer and the design that makes each position count, not the width of the first layer.

The network also says how wrong it expects to be. Selective searches that beat alpha–beta in the 1990s needed exactly that and could not get it cheaply. Whether Nova's answer is calibrated, and whether it adds anything to the correction-history tables every engine already uses, are the next measurements. The learned move pruner, which tried to learn pruning decisions directly, has not yet beaten plain search one ply shallower in seven rounds. The difference between the two approaches, learning a quantity for hand-written rules to use against learning the decision itself, is so far the clearest lesson of this project.

## References

[P1] Stardust project (2026). *Learned Adaptive Search Pruning with Compact Neural Evaluation in Computer Chess.* Working paper, `PAPER.md` in [github.com/farilyaz/Stardust](https://github.com/farilyaz/Stardust).

[1] Jones, A. L. (2021). [Scaling scaling laws with board games](https://arxiv.org/abs/2104.03113). arXiv:2104.03113.

[2] Wu, D. J. (2019). [Accelerating self-play learning in Go](https://arxiv.org/abs/1902.10565). arXiv:1902.10565.

[3] Wu, D. J. [KataGo methods](https://github.com/lightvector/KataGo/blob/master/docs/KataGoMethods.md). KataGo documentation.

[4] Stockfish developers (2023). SFNNv6, commit c1fff71: [test results](https://m.nextchessmove.com/dev-builds/c1fff71650e2f8bf5a2d63bdc043161cdfe8e460).

[5] Stockfish developers (2023). SFNNv7, commit 9155321: [test results](https://m.nextchessmove.com/dev-builds/915532181f11812c80ef0b57bc018de4ea2155ec).

[6] Stockfish developers (2025). Threat inputs, commit [8e5392d](https://github.com/official-stockfish/Stockfish/commit/8e5392d79a36aba5b997cf6fb590937e3e624e80); [test results](https://nextchessmove.com/dev-builds/sf14/8e5392d79a36aba5b997cf6fb590937e3e624e80).

[7] Stockfish developers (2026). [Stockfish 18](https://stockfishchess.org/blog/2026/stockfish-18/). Release announcement.

[8] Viridithas developers. [Network history](https://github.com/cosmobobak/viridithas/blob/master/notes/networkhistory.txt).

[9] nnue-pytorch developers. [Training datasets](https://github.com/official-stockfish/nnue-pytorch/wiki/Training-datasets). nnue-pytorch wiki.

[9a] bullet developers. [3_input_buckets.rs](https://raw.githubusercontent.com/jw1912/bullet/main/examples/progression/3_input_buckets.rs). Example training schedule.

[10] Xu, S. [test80-bt4-relabel](https://huggingface.co/datasets/xushawn/test80-bt4-relabel). Hugging Face dataset.

[11] Leela Chess Zero project. [Training data license](https://storage.lczero.org/files/training_data/LICENSE.txt) (ODbL 1.0, contents DbCL 1.0).

[12] Leela Chess Zero project. [rescorer.cc](https://github.com/LeelaChessZero/lc0/blob/master/src/trainingdata/rescorer.cc).

[13] Linrock. [nnue-data](https://github.com/linrock/nnue-data): filtering scripts for Leela data.

[14] Stermere. [StormBreaker](https://github.com/Stermere/StormBreakerEngine). Chess engine, README.

[15] AustraliaSilver. [Nextfish](https://raw.githubusercontent.com/AustraliaSilver/nextfish/master/README.md). README.

[16] Berliner, H. & McConnell, C. (1996). B\* probability based search. *Artificial Intelligence*, 86(1), 97–156. [Technical report](https://apps.dtic.mil/sti/pdfs/ADA282551.pdf).

[17] Baum, E. B. & Smith, W. D. (1997). A Bayesian approach to relevance in game playing. *Artificial Intelligence*, 97, 195–242. [dblp](https://dblp.org/rec/journals/ai/BaumS97.html).

[18] Russell, S. & Wefald, E. (1989). [On optimal game-tree search using rational meta-reasoning](https://ijcai.org/proceedings/1989/53). *IJCAI 1989*. See also [Berkeley TR 1988](https://www2.eecs.berkeley.edu/Pubs/TechRpts/1988/5755.html).

[19] Korf, R. E. & Chickering, D. M. (1996). Best-first minimax search. *Artificial Intelligence*, 84, 299–337. [Microsoft Research](https://www.microsoft.com/en-us/research/?p=342491).

[20] Lorenz, U., Rottmann, V., Feldmann, R. & Mysliwietz, P. (1995). [Controlled conspiracy number search](https://content.iospress.com/articles/icga-journal/icg18-3-02). *ICCA Journal*, 18(3), 135–147.

[21] Buro, M. (1995). [ProbCut: An effective selective extension of the alpha-beta algorithm](https://arxiv.org/abs/cs/9512106). *ICCA Journal*, 18, 71–76.

[22] Buro, M. [Experiments with Multi-ProbCut](https://skatgame.net/mburo/ps/mpc.pdf). Slides.

[23] Jiang, A. X. & Buro, M. (2003). [First experimental results of ProbCut applied to chess](https://www.cs.ubc.ca/~jiang/papers/mpc_main.pdf). *Advances in Computer Games 10*.

[24] Lai, M. (2015). [Giraffe: Using deep reinforcement learning to play chess](https://arxiv.org/abs/1509.01549). arXiv:1509.01549.

[25] Tsuruoka, Y., Yokoyama, D. & Chikayama, T. (2002). Game-tree search algorithm based on realization probability. *ICGA Journal*, 25, 146–153. [PDF](https://static.aminer.org/pdf/PDF/003/086/468/game_tree_search_algorithm_based_on_realization_probability.pdf).

[26] TalkChess forum (2022). [NNOM++ – Move ordering neural networks?](https://talkchess.com/viewtopic.php?t=80364)

[27] Gasse, M. et al. (2019). [Exact combinatorial optimization with graph convolutional neural networks](https://arxiv.org/abs/1906.01629). *NeurIPS 2019*.

[28] Gupta, P. et al. (2020). [Hybrid models for learning to branch](https://arxiv.org/abs/2006.15212). *NeurIPS 2020*.

[29] Shi, Z., Huang, X., Jain, A. & Lin, C. (2019). [Applying deep learning to the cache replacement problem](https://www.cs.utexas.edu/~lin/papers/micro19c.pdf). *MICRO 2019*.

[30] Liu, E. Z. et al. (2020). [An imitation learning approach for cache replacement](https://arxiv.org/abs/2006.16239). *ICML 2020*.

[31] Agostinelli, F., McAleer, S., Shmakov, A. & Baldi, P. (2019). [Solving the Rubik's cube with deep reinforcement learning and search](https://doi.org/10.1038/s42256-019-0070-z). *Nature Machine Intelligence*, 1, 356–363.

[32] Danihelka, I., Guez, A., Schrittwieser, J. & Silver, D. (2022). [Policy improvement by planning with Gumbel](https://iclr.cc/virtual/2022/poster/6418). *ICLR 2022*.

[33] Chess Programming Wiki. [Proof-number search](https://www.chessprogramming.org/Proof-Number_Search).

[34] Schaeffer, J. et al. (2007). [Checkers is solved](http://www.sciencemag.org/content/317/5844/1518.abstract). *Science*, 317, 1518–1522.

[35] Ceres developers. [Ceres wiki](https://github.com/dje-dev/Ceres/wiki).

[36] Leela Chess Zero project. [net.proto](https://github.com/LeelaChessZero/lc0/blob/master/proto/net.proto).

[40] PlentyChess developers. [Pull request #400: threat inputs](https://github.com/Yoshie2000/PlentyChess/pull/400).

[41] Caissa developers. [Caissa README](https://github.com/Witek902/Caissa/blob/master/README.md).

[42] Obsidian developers. [Obsidian 15.0 release](https://github.com/gab8192/Obsidian/releases/tag/v15.0).

[43] Stockfish developers. [search.cpp](https://github.com/official-stockfish/Stockfish/blob/master/src/search.cpp); Reckless developers, [search.rs](https://github.com/codedeliveryservice/Reckless/blob/main/src/search.rs); Viridithas developers, [history.rs](https://github.com/cosmobobak/viridithas/blob/master/src/history.rs) and [network history](https://github.com/cosmobobak/viridithas/blob/master/notes/networkhistory.txt).

[44] Stockfish developers. [Pull request #5808](https://github.com/official-stockfish/Stockfish/pull/5808) (late-move reductions worth about 98 Elo, per a commit note).

## Appendix A. Reproducing the results

```bash
cargo build --release
# Section 4: convert one Leela month (scale chosen by the calibration step in scripts/nova-overnight.sh)
cargo build --release --manifest-path tools/binpack-text/Cargo.toml
tools/binpack-text/target/release/binpack-text --keep 8 --scale SCALE month.binpack | target/release/stardust convert --data - --out shard.bin
# Section 4.5: train Nova from Stardust 1.0's first layer while converters add shards
python3 kaggle/train_gpu.py --arch nova --hidden 1024 --init nets/stardust.nnue --watch "shards/*.bin" --hours 8.5 --out nova.nnue
# or the whole overnight run on Kaggle
python3 kaggle/launch.py nova 8.5 1
# Section 5.3: Nova against Stardust 1.0 at 60+0.6
scripts/quick.sh nova.nnue
# Section 5.5: move-pruner depth check, with the one-ply-less reference
target/release/stardust depth-check --worth pruner.worth --mode 5 --depth 13 --count 40
```

## Appendix B. Notes for the author

*Delete before submission.*

**Facts to check.**

- **Nova's game count.** `AGENTS.md` records Nova round 1 as "+9 =23 −4 in 36 games (about +48)". This draft uses the figures given for it: +4 =10 −2 (16 games, cloud machine) and +20 =24 −14 (58 games, local), 74 games in all. Reconcile the two before anything else, and say which games belong to which set.
- **Margins.** The +36.1 ± 39.1 and −92.8 ± 67.9 margins are narrower than a simple trinomial 95% interval from the same totals (about ± 70 and ± 78). Check which method the match tool uses, state it in Section 5, and compute the 74-game margin the same way from the per-pair results.
- **Full Stockfish results.** [P1] reports 0 / 3 / 7 in 10 games at 60 s + 0.6 s; Table 8 here uses a different ten games, 0 / 4 / 6. Say which build and which games each is, and why the depth profiles differ so much ([P1]: median 17 vs 17, 90th percentile 20 vs 26; here 23 vs 22 and 33 vs 48).
- **The CPU machine.** `AGENTS.md` says all training runs on Kaggle. The CPU run was on a rented 4-vCPU cloud machine. Name the provider, or describe it as "a 4-core cloud CPU machine" and nothing more.
- **Round-1 learning rate and score scale.** Record both (the calibration step chooses the scale; `ARCHITECTURE.md` says 0.0004, the launcher defaults to 0.0003 with a warm start).
- **File size.** About 25.5 MB is computed from the `SDNNUE05` layout; replace it with the real file's size.
- **Rounds 6 and 7.** Fill in label counts, pruner width and the round-6 depth check from each round's `results.txt`.
- **Facts from the research notes that are marked unverified there:** Jones's "500 Elo per 10×" (read from "500500" in an HTML rendering); MGSS2's "60:1" (unconfirmed); Baum and Smith's time-odds factor and B\*-Hitech's numbers (not read in full text); StormBreaker's units (presumed Elo, short time control, self-reported); the claim that no alpha–beta engine uses a learned error head in its margins (absence in searches, not proof); whether Stockfish's removal of its small network merged; which Stockfish commit gives LMR's "98 Elo". The Jiang and Buro σ values and match table come from the notes, not from our reading of the PDF.
- **Priority claims.** Before writing "first", search the source of Stockfish, Berserk, Obsidian, Viridithas, Stormphrax, Koivisto and Ethereal for TT replacement, ETC and time-management formulas, and ask on the engine-development Discord servers.

**Licences.**

- Add an ODbL attribution line for Leela's data to the README and the network notes before shipping a Nova network. Converted shards are derivative databases: if any is ever made public, it must carry ODbL.
- `tools/binpack-text` links the `sfbinpack` crate, which is GPL-3.0. That is fine while the converter is private and separate from the engine binary. Keep it out of the engine, and check what publishing the converter in an MIT repository implies.

**What to run before submission.**

1. Nova round 2, then a fixed-count match of 1,000 games against Stardust 1.0 at 60 s + 0.6 s.
2. Nodes per second and time to fixed depth for Nova against Stardust 1.0 in a full search (Table 4 lacks it).
3. Retune the 41 search constants for Nova, then rerun the match.
4. U1 (calibration) and U2 (four margin scalers). These two carry Section 7.
5. A full StarWanderer match (`WorthMode 6`) against Stardust at 60 s + 0.6 s.
6. E-D1, so that Section 6.2 rests on a controlled comparison rather than on two runs that differ in three ways.
7. Split held-out positions by game, archive per-pair results, binaries, network hashes and seeds, and add author details, contributions and funding.
