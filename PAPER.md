# Learned Adaptive Search Pruning with Compact Neural Evaluation in Computer Chess

*Working title. Research draft, started 9 December 2026, last updated 15 December 2026. Stardust, an open-source chess engine: [github.com/farilyaz/Stardust](https://github.com/farilyaz/Stardust).*

> **Status of this draft.** Sections 1 to 5 describe the system as it stands in the repository today. Section 6 reports every result measured so far, including the negative ones. Rows marked *pending* are experiments running now. Notes for the author are in [Appendix C](#appendix-c-notes-for-the-author).

## Abstract

A chess engine spends most of its time deciding which moves not to look at. Modern engines make that decision with hand-written rules and tuned constants, and use a neural network (NNUE) only to score positions. We propose a second, small network with a different job. The evaluator says how good a position is. The *search-worthiness network*, or *move pruner*, looks at the position after a candidate move and says whether a deeper look could make that move the one to play: **explore** or **prune**. It is trained on one question per move, answered by a depth-16 search: does the move score within 50 centipawns of the best move? About one move in eight does. The pruner starts from the evaluator's own most important neurons, updates incrementally like the evaluator, and costs about 3,000 multiply–adds per move in its smallest form.

We report five things. First, the design came out of a negative result: a network that judged whole nodes (search this subtree shallower or not) did no better than cutting the same number of nodes at random, with labels taken from inside the real search and with every cut verified at full depth. Every node-level version reached a depth-16 search's move less often than plain search one ply shallower, while saving fewer nodes. Second, the labels for the move pruner cost little: the parent's depth-16 search fills the hash table, so each move's depth-15 search is cheap, about 240,000 labels per core-hour. Third, doubling the evaluator barely changes what it says (correlation 0.989 between 512 and 1,024 neurons) but does change which move it plays in a third of positions. Fourth, learning the search's 41 pruning constants from game results gave the largest single gain so far (+43, +91 and +26 Elo in three rounds). Fifth, Stardust v1.0.0 scored +134 ± 59 Elo against Stockfish limited to `UCI_Elo` 3190 at 60 s + 0.6 s. A first, small move pruner trained on 4,000 positions came closest of all designs to plain search one ply shallower, but did not beat it; full-size models trained on Kaggle are being measured now.

**Keywords:** computer chess, alpha–beta search, forward pruning, learned move selection, NNUE evaluation, self-play

## 1. Introduction

In 1997 Deep Blue beat Garry Kasparov in a six-game match [1]. Twenty-three years later, Stockfish 12 put a small neural network inside the alpha–beta search of a program that runs on a phone [2]. That network, an *efficiently updatable neural network* (NNUE), is cheap enough to evaluate at every node because a move changes only a few of its inputs.

Shannon estimated about 10¹²⁰ possible games of chess [3]. No program searches more than a sliver of that tree. Alpha–beta search skips any line that provably cannot change the result, and modern engines go much further: they *forward-prune* moves that probably cannot matter, and *reduce* late moves, searching them a few plies shallower than the rest. A ply is one move by one side. These rules let an engine reach depth 30 in seconds. They are also where it goes wrong.

Take a quiet middlegame position that the evaluator scores 0.00, a dead draw. The side to move has ten legal moves, and the evaluator scores the position after each. Most are a little worse than 0.00 and stay worse however deeply they are searched. One looks terrible, −3.00, because it gives up a piece, yet ten plies later it wins. A good search would spend nothing on the first kind and everything on the second. The evaluator cannot tell them apart: it scores the position as it stands, and the sacrifice stands badly. Today's pruning rules cannot either: they see a move's place in the ordering, its history and the static score, and all three say "prune the sacrifice".

**The idea.** We give that decision to a second network that looks at the position after a move the way the evaluator does, but answers a different question: *is this move worth exploring?* It never scores a position. It says **explore**, and the move gets the full search; or **prune**, and the move is not searched at all. The search's first move is always searched, so the pruner can only remove alternatives, never the line the search is following. If the pruner is right, the search reaches greater depth on the lines that matter for the same time.

**Research question.** Can a learned, per-move explore-or-prune decision buy more depth in the right lines than hand-written pruning rules, at equal time?

**Contributions.**

1. A measurement of how much two evaluators of different size disagree, statically, inside the search and against a much larger network (Section 2).
2. A move pruner: a compact network, initialised from the evaluator's own neurons, that decides per move whether to explore or prune (Section 3), with labels that ask exactly that question of a depth-16 search (Sections 4 and 5).
3. A diagnosis of why the obvious alternative, a network that judges whole nodes, fails: against random cuts, against plain shallower search, with unbiased labels and with verified cuts (Section 6.3).
4. Match results for every design tried, including seven negative ones (Section 6).

## 2. How much does a bigger evaluator know?

If depth matters more than evaluation, two evaluators of different size should agree on most positions, and their disagreements should matter less than one extra ply of search. We tested this directly with the archived 512-neuron evaluator and the current 1,024-neuron one. Both were trained by the same code on positions scored by Stardust itself.

**Method.** `stardust compare-nets` plays self-play games from random openings and stops at a random ply (0 to 79). At each position not in check it records both networks' static scores. At every fourth position it also searches to depth 10 with each network and once more with the 1,024-neuron network at depth 11.

![Static scores from the 512- and 1,024-neuron evaluators on the same self-play positions lie close to the line of equal scores.](assets/paper/fig-evaluators.svg)

*Figure 1. Static scores of the same positions from both evaluators, in centipawns from the side to move's perspective. The dashed line marks equal scores.*

| Measure | 512 vs 1,024 neurons |
|:---|---:|
| Positions | 10,000 |
| Correlation of static scores | 0.989 |
| Mean absolute difference | 45.6 cp |
| Median / 90th percentile difference | 31 / 102 cp |
| Within 25 / 50 / 100 cp | 43.8% / 69.2% / 89.7% |
| Same side ahead, where either says ±50 cp or more (8,430 positions) | 97.3% |
| Same move at depth 10 (2,500 positions) | 64.5% |
| *Reference:* the 1,024-neuron network at depth 10 vs depth 11 | 86.1% |

*Table 1. Agreement between the two evaluators. The last row is the yardstick: how often one more ply of search changes the move chosen with the same network.*

Two positions illustrate the range. On the left, a position with the median disagreement. On the right, the largest disagreement among positions both networks call within ±6 pawns.

| Typical disagreement | Largest disagreement |
|:---:|:---:|
| ![A middlegame position where the two evaluators differ by the median amount.](assets/paper/board-typical.svg) | ![The position where the two evaluators differ most.](assets/paper/board-largest.svg) |

*Figure 2. Positions from the comparison, drawn with the engine's own piece set. Scores are from the side to move. Right: the 512-neuron network gives Black +569 cp, the 1,024-neuron network +11. Black's queen simply takes the rook on h8, and a depth-16 search scores the position +2,095 cp for Black. One ply of search settles what the two static scores disagree about.*

**Interpretation.** The networks agree on who is better in nearly every position with a clear advantage, and seven in ten scores are within half a pawn. The search, however, amplifies the remaining differences: in many positions two or three moves are nearly equal, and a few centipawns decide among them. The two networks then choose different moves in 35.5% of positions, while one more ply changes the move in only 13.9%. This contradicts the simplest form of our hypothesis. Doubling the evaluator does change the engine's choices more than one extra ply of search does. A different move is not necessarily a better one, though, and most of these are choices between near-equal moves. Width does still help in direct play: the 512-neuron evaluator beat the 256-neuron one by +42 ± 21 and +24 ± 22 (Section 6.5). A direct match between the 512- and 1,024-neuron evaluators at 60 s + 0.6 s has not been played yet; it is the cleanest test of the hypothesis and is listed as pending. Until it is played, the evidence is mixed: the static scores say width buys little information, and the move agreement says it buys a different engine.

**A much larger network.** For scale, we also scored 3,000 of the same positions with Stockfish's current network (109 MiB, 86,896 inputs into a 1,024-wide first layer, about 8.6 times Stardust's file size), as an analysis only. Its scores are in Stockfish's internal units, so the rank correlation is the fairest measure.

| Measure, 3,000 positions | 512 neurons vs Stockfish | 1,024 neurons vs Stockfish | 512 vs 1,024 |
|:---|---:|---:|---:|
| Rank (Spearman) correlation | 0.926 | 0.926 | 0.976 |
| Linear correlation, scores clipped to ±1,000 | 0.857 | 0.858 | 0.988 |
| Same side ahead, where either says ±50 or more | 92.7% | 93.1% | 97.4% |

*Table 2. Doubling Stardust's evaluator does not bring its scores any closer to a network 8.6 times larger. The two Stardust networks are much closer to each other than either is to Stockfish's, which was trained on different data. No Stockfish output is used in any training data.*

## 3. The architecture

Stardust is a principal variation search (PVS) engine written in Rust. Its search uses a shared transposition table, several threads (Lazy SMP), Syzygy endgame tablebases, four correction-history tables that adjust the static score by pawn structure, each side's other pieces and the last two moves, and *hindsight reductions* that adjust a reduced move's depth once its static score is known. Forty-one constants in its reductions, pruning margins, null-move pruning, ProbCut, singular extensions and quiescence search are learned from game results (Section 6.1). Two networks sit inside this search.

![The evaluator scores positions; the move pruner looks at the position after each move and says whether it is worth exploring.](assets/paper/fig-architecture.svg)

*Figure 3. The two networks. Blue: the evaluator. Orange: the move pruner. The dashed arrow is initialisation: the pruner's first layer starts as a copy of the evaluator's most important neurons.*

### 3.1 The evaluator

The evaluator is an NNUE. Its inputs are the 768 piece-square features (6 piece types × 2 colours × 64 squares), seen from each side and conditioned on 8 king-location buckets. They feed 1,024 neurons per side, updated incrementally as moves are made and undone. The two halves are clipped, squared (SCReLU) and passed to one of 8 output buckets chosen by the material left. It has two outputs: the score and an estimate of its own absolute error. The pruning margins widen when that error is large, so the search trusts the static score less where the network is unsure.

| Property | Value |
|:---|:---|
| Inputs | 768 piece-square features × 8 king buckets, both perspectives |
| First layer | 1,024 per side, incremental |
| Activation | squared clipped ReLU |
| Output | 8 material buckets × 2 outputs (score, expected error) |
| File size | 12,650,604 bytes |
| Training data | Stardust self-play, and Lichess games scored by Stardust's search |

*Table 3. The evaluator. Every training score in these results comes from Stardust's own search. From December 2026 later networks also train on Leela Chess Zero's public data with Leela's evaluations (Section 9).*

### 3.2 The move pruner

The second network, the *search-worthiness network* (the *move pruner* for short), answers one question about the position after a move: *could a deep search make this the move to play?*

- **Input layer.** Its own neurons per side, 32 in the small gauge model and 512 in the full one, updated incrementally as moves are made, exactly like the evaluator's. They start as a copy of the evaluator's most important neurons, ranked by the size of their output weights, and are fine-tuned at a tenth of the learning rate. The pruner therefore starts from what the evaluator already knows about a position and needs far fewer labels than a network trained from scratch.
- **Head.** Two hidden layers of 32 with ReLU, and one output: P(worth exploring).
- **No search context.** The pruner sees only the position. It does not see α, the depth left or the other moves. That keeps the decision what it is meant to be, a judgement about the position, and lets the search cache it by position.

| Property | Gauge model | Full model |
|:---|---:|---:|
| Input neurons per side | 32 | 512 |
| Head | 64 → 32 → 32 → 1 | 1,024 → 32 → 32 → 1 |
| Weights | ≈ 225,000 | ≈ 3.6 million |
| File size | 409 KB | 6.5 MB |
| Multiply–adds per move, after the incremental update | ≈ 3,100 | ≈ 34,000 |

*Table 4. The two sizes of the move pruner. The gauge model is trained on one core of the author's machine and tells cheaply whether an idea helps at all; the full model is trained on Kaggle.*

![At one node the pruner keeps the first move, the moves worth exploring and a sacrifice the evaluator scores badly, and leaves the rest unsearched.](assets/paper/fig-move-pruner.svg)

*Figure 4. The move pruner at one node, using the example of Section 1. Numbers are the evaluator's scores after each move; the pruner ignores them and answers its own question.*

### 3.3 Where the pruner acts

At every node except the root, for every move after the first, the search asks the pruner about the position after the move, unless the side to move is in check. A move that gives check can be explored but is never pruned. Two settings are compared:

| Setting | Prune verdict | Explore verdict | The usual pruning rules |
|:---|:---|:---|:---|
| Alongside (`WorthMode 5`) | the move is not searched | the move is neither pruned nor reduced | still apply to the other moves |
| Instead (`WorthMode 6`) | the move is not searched | the move is neither pruned nor reduced | move-count, futility, history and exchange pruning are switched off; late-move reductions remain |

*Table 5. The two ways the search uses the pruner. "Instead" is the strong form of the idea: the learned decision replaces the hand-written ones.*

## 4. A budgeted decision problem

### 4.1 Why pruning is the lever

Effort grows exponentially with depth. With an effective branching factor *b*, a search to depth *D* costs about *bᴰ* nodes, so the depth reached on a budget of *N* nodes is

$$D \approx \frac{\log N}{\log b}.$$

| Effective branching factor *b* | Nodes for depth 20 | Nodes for depth 40 |
|---:|---:|---:|
| 2.0 | 1.0 × 10⁶ | 1.1 × 10¹² |
| 1.6 | 1.2 × 10⁴ | 1.5 × 10⁸ |
| 1.3 | 1.9 × 10² | 3.6 × 10⁴ |

*Table 6. Why depth cannot simply be bought. More threads or a faster network multiply N by 10 to 60, worth 3 to 6 plies at b = 2. Lowering b is the only way to much greater depth, and that is what pruning does, at the risk of discarding the line that matters.*

### 4.2 The decision per move

At a node with *k* legal moves, alpha–beta's result is the best of the *k* moves' values. Leaving a move out changes that result only if the move would have been the best, or close enough to the best that a deeper search could make it the best. That event is the label:

$$\text{explore}(m) = \mathbb{1}\left[\, v_{15}(m) \ge v_{16}(P) - 50 \,\right]$$

where *P* is the position, *v*₁₆(*P*) its value from a depth-16 search, and *v*₁₅(*m*) the value of move *m* from a depth-15 search of the position after it, from the mover's side, in centipawns. A move is *worth exploring* when a deep search puts it within half a pawn of the best move. Every other move is *prune*.

Pruning a move then costs something only when the pruner calls a worth-exploring move dead. Call the pruner's miss rate *q* (the share of worth-exploring moves it prunes) and the share of moves it prunes *s*. At a node the expected saving is about *s* times the cost of a move's subtree, and the expected loss is *q* times the chance that the missed move was the one that mattered. The threshold sets *q* directly.

### 4.3 Thresholds

The pruner outputs a probability. On held-out labels, the prune threshold is set so that only a share *q* of worth-exploring moves fall below it, from cautious (*q* = 1%) to aggressive (*q* = 10%). The explore threshold protects the moves the pruner is most sure of. Each training run writes several versions, and games choose among them, because the right trade-off depends on how much depth a pruned move buys.

### 4.4 Why moves and not nodes

The first versions of this network judged *nodes*, not moves (Section 6.3). At a node with *d* plies left, a node-level network decided whether to search the whole subtree 1–2 plies shallower. That question is harder in three ways:

1. **It is about a bound, not a choice.** A node-level error matters whenever the subtree's result crosses α, whether or not that changes any move choice. A move-level error matters only when a move that could be best is dropped.
2. **The first move is never at risk.** A node-level reduction shortens the best line too. The move pruner never touches the first move, so the node's value stays at least as good as that move's.
3. **What makes a move worth exploring is visible in the position.** A move that hangs a piece for nothing, or retreats a well-placed piece, looks like what it is. Whether a subtree hides a tactical surprise at depth 13 mostly does not. Policy networks in Go and chess pick the best move about half the time from the position alone (Section 7).

## 5. Data flow and inference cost

### 5.1 Labelling moves

Positions come from fast self-play games (3,000 nodes a move, from random openings), every fourth position, skipping positions in check and positions already decided (a deep score beyond ±15 pawns). Each position is searched to depth 16, which gives *v*₁₆(*P*) and fills the hash table. Then each legal move is searched to depth 15 with a null window just below *v*₁₆(*P*) − 50, which only has to answer "above or below", and mostly finds its answer in the table.

![A move label: the parent is searched to depth 16, each move to depth 15 with a null window just below the best score.](assets/paper/fig-move-labels.svg)

*Figure 5. One position gives one label per legal move.*

| Label kind | What it asks | Labels per core-hour | Positive share |
|:---|:---|---:|---:|
| Score labels (earliest models) | did depth 12 beat depth 6 by 100 cp? | ≈ 8,000 | 21–32% "worthy" |
| Node decisions, searched three times | is a shallower search of the node on the same side of α? | 67,000 | 83% safe |
| Node decisions, harvested from one search | the same, read out of iterative deepening | 4,300,000 | 97% safe |
| Node decisions, probed in the search | the same, searched in place three ways | ≈ 1,400,000 | 94% safe |
| **Move labels** | **is the move within 50 cp of the best at depth 16?** | **≈ 240,000** | **12% explore** |

*Table 7. Every label kind used in this project. Harvested labels were fast but biased (Section 6.3). Move labels ask the question the pruner answers. The rate is for opening and early middlegame positions; complex middlegames are slower.*

### 5.2 One training round

Training runs on free Kaggle CPU sessions (4 cores, up to 12 hours each, 5 at a time). A *round* takes about two hours on one session, while the other four label moves for the next round. Rounds are kept short on purpose: the question each one answers, is this version better than the last, should come back several times a day, not once. Each round's champion is the next round's opponent, so every round answers one question directly: is the new version better than the last one?

![One round: label moves, train, set thresholds, check depth, screen, then play the new model against the last champion at 60+0.6.](assets/paper/fig-pipeline.svg)

*Figure 6. One move-pruner round.*

| Step | Time | Output |
|:---|---:|:---|
| Label moves (plus the four labelling sessions' output) | 30 min | about half a million labels per session |
| Train on every round's labels so far, from the champion's weights | ≤ 15 min | one network, early stopping on held-out loss |
| Write threshold versions | seconds | 3 versions |
| Depth check: nodes and time to depth 13, with and without, and plain search one ply less (one version per core) | ≈ 15 min | does the model buy depth? |
| Screen each version at 10 s + 0.1 s, 40 game pairs | ≈ 25 min | the best version |
| 60 s + 0.6 s: new vs last champion, new vs no model | remaining ≈ 45 min | the verdict and the next champion |

*Table 8. One round of about two hours. The depth check is fast; the games decide. A short round's 60 s + 0.6 s result is noisy (about 100 games), so a champion that keeps winning across rounds is the stronger evidence.*

**Rounds as evolution.** The rounds select like evolution: each generation writes three or four threshold versions, games pick one, and it survives only by beating no model and the last champion. Two more ingredients make each generation build on the last. *Inheritance:* a round's network starts from the champion's weights rather than from the evaluator's neurons again. *Co-evolution:* the champion pruner plays the labelling games and picks half the labelled positions from inside its own short searches, so each generation learns about the positions its parent's search actually reaches, which addresses the shift between game positions and tree positions (Section 7.2). The labels themselves always come from the plain depth-16 search, so the pruner never grades its own homework.

### 5.3 What inference costs

The pruner is asked once per move considered, not once per node, so its cost is paid many millions of times a second. Two things keep it small. Its first layer is incremental: a move changes a few inputs, so the 32 or 512 neurons per side are updated, not recomputed. And each thread caches the first layer's output by position hash, because the same position is reached again by other move orders and in every iteration. What remains is the head: about 3,100 multiply–adds for the gauge model, 34,000 for the full one. The evaluator's own update and output layer cost the same order as the full model, which is why the gauge model is the first to be tested in games.

| Configuration (node-level network, endgame position) | Nodes per second |
|:---|---:|
| No model | 3.7 M |
| Full-width network, before the cache | 0.98 M |
| Full-width network, with the cache | 2.06 M |

*Table 9. Inference cost measured for the earlier node-level network (512 per side, one thread, Apple M2). The move pruner is asked more often but its gauge form is ten times cheaper per call; its own cost is measured in Section 6.4.*

## 6. Experiments and results

All games are paired: each opening is played twice with colours reversed. Elo differences are 400 log₁₀(*p* / (1 − *p*)) for a score fraction *p*, with approximate 95% margins: 1.96 standard errors of the mean score of a game pair, from the spread of the five pair outcomes (0, ½, 1, 1½ or 2 points; pentanomial), converted to Elo. The two games of a pair share an opening, so these margins can be much narrower than per-game (trinomial) margins for the same wins, draws and losses. One thread per engine unless stated.

### 6.1 Learning the search's constants from game results

Twenty-six weights adjust the hand-written rules; all zeros reproduce them exactly, node for node. Training uses simultaneous perturbation (SPSA): each step nudges every weight by ±1 at random, plays a pair of games between the nudged settings and their opposite, and moves the weights toward the winner. The first round used 25,000 pairs at 6,000 nodes per move, about an hour on eight cores. Two later rounds made 12 and then 3 more constants learnable.

| Comparison, 50 ms per move | Games | W / D / L | Elo |
|:---|---:|:---:|---:|
| 26 learned settings vs hand-written | 600 | 233 / 198 / 169 | +37 ± 22 |
| same, fresh openings | 600 | 233 / 208 / 159 | **+43 ± 20** |
| 38 learned settings vs the 26 | 600 | 256 / 218 / 126 | +77 ± 19 |
| same, fresh openings | 600 | 275 / 204 / 121 | **+91 ± 20** |
| same, 200 ms per move | 300 | 119 / 115 / 66 | +62 ± 28 |
| 41 learned settings vs the 38 | 600 | 196 / 248 / 156 | +23 ± 18 |
| same, fresh openings | 600 | 202 / 241 / 157 | **+26 ± 17** |

*Table 10. The largest single gain in the project. The biggest change was in quiescence search, which now keeps captures that need up to about 465 cp to reach α, where the hand-written rule gave up at 180.*

### 6.2 Learning individual decisions: five negative results

Before the second network, three designs learned from single decisions sampled during self-play. At a random decision the search tried one action, then searched the same move again at full depth as a reference.

| Design | Offline result | At equal time, 50 ms per move |
|:---|:---|---:|
| Reduction controller (15 → 16 → 8), adjusts the reduction by −1 to +2 plies | held-out cost 0.666 vs 0.821 for the formula | −10 to +4 ± 17 |
| Same, also shown the evaluator's accumulator | held-out loss 0.05582 → 0.05545 | not played |
| Shown the evaluation after the move | held-out loss 0.0558 → 0.0490 | −22 to +6 ± 30 |
| Replaces the skip rules | skips 74% of moves at depth 4 (rules: 62%) at equal misses | **−105 ± 30**, −80 ± 30 |
| Per-move ranker, 12.8 M and 13.6 M labels | reducing ≥ 2 plies touches 31% of useless moves, 1.6% of valuable ones | **−149 ± 22**, −130 ± 23 |

*Table 11. Every model predicted better than the rules it replaced, and none played better.*

Three reasons seem likely. The reference is local: a "miss" counts any move that would have beaten α, whether or not it changes the move played. The engine changes what it sees: a policy trained on one engine's decisions visits different positions once it is in charge. And inference costs time: a shortened search often finds the same information cheaply by itself. The ranker failed for a fourth reason: about 9% of moves were valuable, so many moves crossed the threshold for an extra ply, and at a fixed depth the tree grew threefold.

The decision-level data also show the trade-off any pruning model has to manage. Across 8,208,189 sampled decisions, adding one ply to the usual reduction at 4 to 5 plies left cut mean relative work from 0.544 to 0.198, and raised missed bound crossings from 3.53 to 6.86 per thousand decisions.

![Mean relative work and missed bound crossings by assigned reduction and remaining depth.](assets/paper/reduction-effects.svg)

*Figure 7. Randomised reduction trials. Each point represents between 816,901 and 1,235,464 decisions; the zero offset is the usual reduction.*

| Depth left | Extra reduction | Decisions | Misses per 1,000 | Mean relative work |
|:---|---:|---:|---:|---:|
| 4–5 plies | 0 | 1,234,675 | 3.53 | 0.544 |
| 4–5 plies | +1 | 1,235,464 | 6.86 | 0.198 |
| ≥ 6 plies | 0 | 817,066 | 2.43 | 0.455 |
| ≥ 6 plies | +1 | 816,922 | 4.01 | 0.235 |

*Table 12. One extra ply of reduction saves about a third of the work for a few extra misses per thousand. The question is which few.*

### 6.3 Node-level verdicts, and why they failed

Before the move pruner, the second network judged nodes. At a non-PV node with 2 to 10 plies left it gave one of three verdicts: *worthy* (prune nothing here), *dead* (search the whole subtree 1–2 plies shallower) or *unsure* (the usual rules). It read the board and three context inputs: the depth left, the static score minus α and the evaluator's expected error. The first versions, trained on score labels, lost 82 ± 21 Elo by protecting a third of the tree. The later ones, trained on decision labels, are the subject of this section.

**The yardstick.** `stardust depth-check` searches 100 self-play positions to depth 13 with and without a model, counts the nodes, and asks how often each picks the move a depth-16 search picks. Two references keep the yardstick honest: plain search one ply shallower (the cheap way to save nodes), and random cuts of the same kind (the floor any model must beat). The second reference matters because the yardstick favours the unmodified search: the depth-16 reference is run by the same code, so any change to the search, even a harmless one, disagrees with it more often. Cutting just 1% of nodes at random costs 5 of 85 agreements.

| Depth 13, 100 positions | Nodes | Same move as depth 16 |
|:---|---:|---:|
| No model | 1.00 | 85 |
| No model, one ply less (depth 12) | 0.63 | 81 |
| 1% of nodes cut at random | 0.99 | 80 |
| 40% of nodes cut at random | 0.63 | 73 |
| Node verdicts, harvested labels | 0.84 | 72 |
| Same, at most one cut on any path | 0.88 | 73 |
| Same, only the node's late moves reduced | 0.97 | 81 |
| Node verdicts, labels probed in the search | 0.84 | 71 |
| Same, every cut verified at full depth when it would change the parent's choice | 0.88 | 73 |
| Cautious version, verified | 0.95 | 75 |

*Table 13. Every node-level version against the two references. Models: the 32-neuron gauge model (Section 6.4), 1 million labels each.*

![Nodes to depth 13 against agreement with a depth-16 search. Every node-level version sits below the line of plain search and no higher than random cuts.](assets/paper/fig-tradeoff.svg)

*Figure 8. The trade-off. A useful pruner would sit above the dashed line: as accurate as plain search for fewer nodes, or more accurate for the same nodes. Every node-level version sits below it, at or below random cuts. Blue: the first move-pruner versions (Section 6.4); the best of them is the closest to the line so far, but still below it.*

At equal time the result was the same: the 0.3 : 0.2 version scored 39 wins, 96 draws and 65 losses against no model (200 games at 10 s + 0.1 s, −45 ± 23 Elo).

**What was ruled out.** Four explanations were tested and rejected, one at a time.

1. *A bug in inference.* The engine's probabilities match the trainer's to within 0.00005 on 270 positions, and its incrementally updated inputs match a fresh computation at every node of a full search.
2. *Biased labels.* They were biased. Harvesting read each node's result at a shallower and a deeper depth out of iterative deepening, but only about 5% of asked nodes were revisited at both depths. Those were the stable ones: 97% safe to cut, against 94% for labels probed in place. The volatile nodes, where a cut matters, were mostly dropped. Probing nodes inside the search fixed the bias but not the result (rows 4 and 8 of Table 13).
3. *Cuts piling up along a path.* Allowing at most one cut on any path changed nothing (0.88, 73).
4. *Cuts with no second look.* Late-move reductions are safe because a reduced move that beats α is searched again at full depth. Giving node cuts the same check helped a little (73 to 75) but saved too few nodes to matter.

**The diagnosis.** On held-out labels the model is about four times better than chance: at a threshold that cuts 39% of nodes, it cuts only 10% of the risky ones. A model that sees only the depth and the score margin, and not the board, already reaches 35% at the same risk. Most of what the network learned was the margin to α, which the engine's futility pruning, null-move pruning and ProbCut already use. In the search, its chosen cuts were no better than random ones. A root decision rests on thousands of node decisions, so a 1–2% error rate per cut is far too high, and the errors the model makes are concentrated in the nodes that matter. Judging nodes was the wrong question. The move pruner asks a different one (Section 4.4).

### 6.4 The move pruner

**Every result in this section comes from far too little data to judge the idea:** 62,000 to 107,000 labels, where a network of this kind needs millions. They test the machinery (labelling, thresholds, asking cost, rounds), not whether a learned pruner can beat hand-tuned pruning. Rounds now refuse to train or judge on fewer than a million move labels.

The first gauge pruner (32 neurons per side) was trained on one core on 106,617 move labels from about 4,000 self-play positions, 14.8% of them worth exploring. On held-out labels it can prune 21% of moves while losing 5% of the worth-exploring ones, or 34% while losing 10%. Random pruning would lose 21% and 34%, so it is 3.4 to 4 times better than chance.

| Version | Moves pruned (held-out) | Worth-exploring moves lost (held-out) | Where it prunes | Nodes to depth 13 | Time to depth 13 | Same move as depth 16, of 100 |
|:---|---:|---:|:---|---:|---:|---:|
| No model | — | — | — | 1.00 | 1.00 | 85 |
| No model, one ply less | — | — | — | 0.63 | 0.63 | 81 |
| Gauge, alongside the rules | 21% | 5% | everywhere, before the rules | 0.67 | 1.11 | 55 |
| Gauge, alongside the rules | 34% | 10% | everywhere, before the rules | 0.52 | 0.90 | 42 |
| Gauge, alongside the rules | 21% | 5% | ≤ 4 plies left, after the rules; reduce higher up | 0.86 | 1.09 | 74 |
| Gauge, alongside the rules | 21% | 5% | ≤ 2 plies left, after the rules; reduce higher up | 0.89 | 1.09 | 79 |
| Gauge, instead of the rules | 21% | 5% | ≤ 4 plies left; reduce higher up | 1.65 | 1.82 | 73 |

*Table 14. First depth checks of the move pruner, 100 self-play positions. Games against no model at 10 s + 0.1 s and 60 s + 0.6 s follow for the best version (issue #32).*

**The first full round on Kaggle (round 3) failed, and the reason is cost.** It used the full 512-neuron pruner, trained on 62,137 move labels from 30 minutes of labelling (13.4% worth exploring; held-out loss bottomed at epoch 8 and then rose, so the model overfits this little data). On 40 positions at depth 13:

| Version (held-out: pruned, worth-exploring lost) | Nodes | Time | Same move as depth 16, of 40 |
|:---|---:|---:|---:|
| No model | 1.00 | 1.00 | 29 |
| No model, one ply less | 0.58 | 0.57 | 28 |
| Full pruner, 7% pruned, 2% lost | 0.76 | 1.26 | 29 |
| Full pruner, 19% pruned, 5% lost | 0.73 | 1.32 | 24 |
| Full pruner, 32% pruned, 10% lost | 0.64 | 1.15 | 27 |

*Table 14b. Round 3 depth checks.*

**Round 4, the first with real data (1,682,312 move labels, 15.0% worth exploring; same 512-neuron model, before the cache fix).** Its safest version found the depth-16 move in 32 of 40 positions against 28 without the model, at 0.87× nodes: the first sign that the pruner's judgement improves with data, and helps rather than costs accuracy. It still took 1.55× the time (the asking cost of Section 6.4 below) and lost −149 ± 60 at 60 s + 0.6 s (+1 =29 −22). Round 5 trains the 32-neuron pruner, with the cheap cache, on about 3 million labels.

**Round 5 (2,990,104 move labels, 14.6% worth exploring; 32-neuron pruner with the cheap cache).** The pruner no longer costs time: 0.97× to 1.02× the time to depth 13 at 0.72× to 0.89× the nodes. But it found the depth-16 move in 26 to 29 of 40 positions against 31 without it, as often as plain search one ply less (31, at 0.6× the time). In games it lost less than any earlier round but still lost: −93 ± 45 at 10 s + 0.1 s and −70 ± 53 at 60 s + 0.6 s (+4 =24 −12) for the safest version.

**Asking cost is most of the time cost.** With pruning switched off, so the nodes are identical, just asking the 32-neuron pruner about every move cost 38% more time, and the 512-neuron one 65%. The profile showed the model's own arithmetic was small: its cache, 256 bytes of first-layer sums per entry (4 MB per thread) written on every question, pushed the search's own data out of the CPU cache. Caching only the probability cut the asking cost to 18.5%. With that fix the same gauge pruner reaches depth 13 in 0.95× the time (0.80× nodes) on 40 positions, the first version faster than no model, but with 30 best moves of 34, while one ply less takes 0.61× and keeps 32. The pruner still has to beat one ply less. Asking only where a dead verdict can prune (four plies or fewer left) gave the same picture (0.83× nodes, 0.97× time, 31 of 34), since nearly all nodes are near the leaves. With the asking cost now small, what remains is accuracy, which cannot be judged from 106,617 labels: the rounds from here on train on millions.

The safest version kept every best move (29 of 29) with 24% fewer nodes, so the pruning decisions themselves held up. But it took 26% longer, because asking a 512-neuron network about every move costs more than the nodes it saves. In games it lost: −166 to −238 Elo at 10 s + 0.1 s, and −137 ± 51 at 60 s + 0.6 s (+6 =33 −33). Fewer nodes is not enough; the pruner must be cheap per question (issue #28). Later rounds use the 32-neuron pruner, whose time cost in Table 14 was about 9% instead of 26% to 32%.

The first version failed clearly, and in two ways. **It cost time:** it was asked about every move, before the usual rules had pruned most of them, so it reached depth 13 with two thirds of the nodes and still took longer. **It pruned the wrong moves:** agreement fell from 85 to 55, far below random node cuts (73). Pruning a move outright near the root is a large bet. At a node where the opponent is refuting the last move, the refutation is the move that must not be dropped; dropping it makes a bad line look good, and that error travels straight to the root. A miss rate of 5% on held-out game positions is also far too optimistic for the positions a search really meets, most of which no game would reach. The second version asks the pruner only about moves the rules keep, prunes outright only near the leaves, and higher up turns a prune verdict into a reduction of two more plies, searched again in full if the reduced move beats α, as late-move reductions do. That recovered most of the agreement (79 of 100 when pruning with at most 2 plies left), but not enough: plain search one ply shallower agrees 81 times with 0.63 of the nodes. And the pruner still costs more time than it saves (1.09 times the time for 0.89 times the nodes).

Using it *instead of* the rules showed how much the rules prune: with the gauge pruner alone, the search needed 1.65 times the nodes. The rules leave out far more moves than a pruner that is allowed to lose only 5% of the worth-exploring ones. The gauge pruner is too weak to replace them yet; its labels come from only 4,000 positions.

Three things limit this first pruner, and each has a fix in progress: too few labels (the Kaggle rounds make about a million per session), labels from game positions only (issue #30), and its cost per call (issue #28).


### 6.5 Strength against Stockfish

Stockfish's `UCI_Elo` option limits its strength to a target rating. It is a rough yardstick, not a rating list, but it is the same yardstick for every build.

| Stardust build | Stockfish setting | Time control | Games | W / D / L | Elo |
|:---|:---|:---|---:|:---:|---:|
| 26 learned settings, earlier evaluator | `UCI_Elo` 3190 | 200 ms per move | 100 | — | −182 ± 51 |
| 38 learned settings, earlier evaluator | `UCI_Elo` 3190 | 200 ms per move | 100 | — | −196 ± 60 |
| 41 learned settings, 256-neuron evaluator | `UCI_Elo` 3190 | 200 ms per move | 100 | 30 / 24 / 46 | −56 ± 66 |
| 41 learned settings, 512-neuron evaluator | `UCI_Elo` 3190 | 200 ms per move | 100 | 19 / 27 / 54 | −127 ± 46 |
| **v1.0.0** (1,024 neurons, 41 settings) | `UCI_Elo` 3190 | **60 s + 0.6 s** | 60 | **32 / 18 / 10** | **+134 ± 59** |
| v1.0.0 | full strength | 60 s + 0.6 s | 10 | 0 / 3 / 7 | — |

*Table 15. Against strength-limited and full Stockfish, one thread each. The 512-neuron evaluator beat the 256-neuron one directly (+42 ± 21 and +24 ± 22) yet scored worse against Stockfish, which shows how noisy 100-game samples are. v1.0.0 changed the evaluator and the clock at once, so its gain cannot be split between them. The 10 games against full Stockfish are a reference point, not a measurement.*

**Version 2.0.0** (26 December 2026) scored **+151.6 ± 36.2** against v1.0.0 at 60 s + 0.6 s, SPRT passed. The match stopped at the pass, so the true gain may be somewhat smaller. The hand-written search stayed; the gains came from the evaluator's training data and from speed:

| Change | Elo at 60 s + 0.6 s |
|:---|---:|
| The same 1,024-neuron evaluator, first round on Leela data | +106.9 ± 28.0 |
| Second round | +19.3 ± 10.5 |
| Third round | +17.3 ± 9.8 |
| Planning to use more of the clock | +16.3 ± 9.4 |
| Speed work, together | +54.0 ± 18.7 |

*Table 15b. The largest measured gains between v1.0.0 and v2.0.0. Each was measured against the version of its day, so they do not add up to the total.*

At 60 s + 0.6 s both engines reach a median depth of 17, but Stockfish's deepest lines go much further (90th percentile 26 against 20), on about half Stardust's nodes per second. Its pruning and evaluation buy more depth per node. That gap is what the move pruner is meant to close.

### 6.6 The evaluator

The first eight-king-bucket evaluator gained 56 ± 19 Elo in 592 games, and its successor 33 ± 14 in 1,042 games. The 1,024-neuron evaluator's latest training run lowered held-out loss only from 0.00481 to 0.00475 before stopping (best at epoch 1 of 5). A newer candidate drew 7 of 8 games against it at 60 s + 0.6 s (+1 =7 −0) before the match was stopped to free compute for the second network. Held-out loss is a weak guide: an earlier run whose loss rose from 0.00464 to 0.00467 still won its match.

## 7. Why a move pruner can work, and what could stop it

### 7.1 Evidence that it can work

- **Learned move selection has worked before.** Giraffe [8] paired a learned evaluator with a second network that estimated, for each move, how likely it was to be worth pursuing, and used those probabilities instead of a fixed depth to shape the tree. Its move network ranked the best move first 46% of the time and in its top three 70% of the time, and was worth 48 ± 12 Elo in 3,000 games, measured at equal nodes. Its weakness was speed: it searched about ten times slower than a conventional engine. The move pruner keeps the idea and removes the cost, by updating incrementally like an NNUE and starting from the evaluator's neurons.
- **Per-move forward pruning has worked before.** RankCut [10] prunes late moves using what the move ordering already knows, and cut the tree by 10–40% at depths 8 to 12 inside Crafty while keeping its tactical reliability. Realization-probability search in shogi [4] set each move's depth by how likely such a move is to be played, and was the basis of strong shogi programs. Policy networks in Go and chess (AlphaZero [6], Leela) are per-move priors that decide where the search looks.
- **The hand-written rules already prune per move.** Move-count pruning, futility pruning and history pruning all ask "is this move worth searching?". They answer from the move's place in the ordering, its history score and the static score. The pruner answers the same question from the whole position after the move, which is what a sacrifice or a quiet defence changes.
- **The question is easy enough to learn.** Only about one move in eight is worth exploring, and most moves that are not look it: they hang material for nothing, undo a plan or walk into a known pattern. The evaluator's neurons already encode those features, and the pruner starts from them.
- **The node-level failure does not carry over.** Every reason the node-level network failed (Section 6.3) was a property of judging subtrees: errors that matter whenever a bound flips, cuts that shorten the best line too, and a target that is mostly about the score margin. A move label is about a choice, never touches the first move, and has no margin input to lean on.

| Approach | Unit judged | Signal | Cost per decision | Reported result |
|:---|:---|:---|:---|:---|
| Late-move reductions, move-count pruning | move | ordering, history, static score | negligible | the backbone of every strong engine |
| RankCut [10] | move | ordering statistics | negligible | 10–40% fewer nodes, tactics kept |
| ProbCut, Multi-ProbCut [5, 11] | node | a shallow search | a shallow search | stronger Othello and chess programs |
| Giraffe's move network [8] | move | a network on the position and move | about 10× slower search | +48 ± 12 Elo at equal nodes |
| Stardust node verdicts | node | a network on the position and search context | ≈ 34,000 multiply–adds | no better than random cuts (Section 6.3) |
| **Stardust move pruner** | **move** | **a network on the position after the move** | **≈ 3,100 multiply–adds (gauge)** | ***pending*** |

*Table 16. Where the move pruner sits among pruning methods.*

### 7.2 What could stop it

- **The positions it is asked about are not the positions it learned from.** Labels come from game positions; in the search it is asked about every position the tree reaches, including absurd ones a few plies deep. The same shift hurt the decision models of Section 6.2. If it does here, labels can be taken from positions inside the depth-16 search as well.
- **"Within 50 cp of the best" depends on the other moves.** The pruner sees one position, not its siblings. In a position where every move loses, the best move is still worth exploring, and the pruner cannot see that nothing else is better. Policy networks live with the same limit; giving the pruner the parent's static score as a context input is one remedy.
- **A missed move can be fatal.** Pruning the only defence loses the game. The threshold limits how many worth-exploring moves are pruned, but one in a hundred, over millions of nodes, is still many. Moves that give check are never pruned, and the first move is always searched.
- **The cost.** The pruner is asked once per move, not once per node. If its savings in nodes are smaller than its cost in time, it loses even when its decisions are good, as the full node-level network did in endgames.
- **The ranker that lost.** A per-move ranker built earlier in this project lost 130 to 149 Elo (Table 11). It used hand-made features, local labels ("would this move have beaten α?") and added depth to moves it liked, so the tree grew threefold. The move pruner differs in all three: it reads the position, its labels come from a depth-16 search, and it never adds depth beyond the normal search.

## 8. Explorations

| Idea | From | Status in Stardust |
|:---|:---|:---|
| Realization-probability search: depth set by move probability | Shogi [4] | Built as the per-move ranker; lost (Table 11) |
| ProbCut: cut when a shallow search predicts the deep one | Othello [5] | In the engine, constants learned |
| Multi-ProbCut: several depth pairs, confidence per game stage | Othello [11] | Proposal |
| Policy priors guiding the search | Go (AlphaZero) [6] | The move pruner is a binary policy; ordering moves by P(explore) is next |
| Sequential halving at the root | Go (Gumbel AlphaZero) | Proposal: time allocation among root moves |
| Auxiliary outputs beyond the score | Go (KataGo) | In the engine: the evaluator predicts its own error |
| Comparison training on the deep search's move | Shogi (Bonanza) | Proposal: a second loss for the evaluator |

*Table 17. Ideas from other games.*

Three directions follow.

- **Labels from inside the tree.** Label the moves of positions the depth-16 search itself visits, not only game positions, so the pruner learns about the positions it is really asked about.
- **Order by the pruner.** P(explore) is also a move-ordering signal. Searching likely moves first makes alpha–beta cut more, independently of any pruning.
- **Root-level checks.** Replaying a search with one decision changed shows whether the move finally played changes (Figure 9). It is too expensive for training but the cleanest test of individual decisions.

![Two searches restore the same state and differ at one decision before their final choices are scored.](assets/paper/paired-replay.svg)

*Figure 9. Proposed root-level check: replay a search with one decision changed, and score each version's final move with a deeper reference search.*

## 9. Limitations

- **Small samples against Stockfish.** The headline result is 60 games (±59 Elo). Rating-list results from CCRL will replace it.
- **`UCI_Elo` is not a rating list.** Limited Stockfish plays deliberately weaker moves, and its strength depends on the time control.
- **The depth-check yardstick favours the unmodified search** (Section 6.3). It is used with random-cut and shallower-search references and only to screen; games decide.
- **Correlated labels.** Labels from one position share a parent, and positions from one game share a history. Training holds out 5% of labels at random rather than whole games, so the held-out loss is optimistic.
- **Labels depend on the search that made them.** They describe the engine with no pruner. Once the pruner changes the search, the positions it visits change too.
- **Data sources change.** Every network in this paper learned only from Stardust's own scores, about 211 million positions. Later networks also train on Leela Chess Zero's public data with Leela's evaluations, so results after December 2026 no longer measure what Stardust can learn from its own search alone.
- **Hardware.** Local results are from one Apple M2, one core at a time; Kaggle results from 4-core cloud CPUs. Elo differences from different machines and builds cannot be added.

## 10. Conclusion

A second network inside an alpha–beta search should not try to be a second evaluator. Doubling Stardust's evaluator changed its scores by less than half a pawn in most positions; what an engine lacks is depth in the right lines. We asked a network to judge whole subtrees, and it did no better than cutting at random, however its labels and its cuts were arranged. The question it was asked was about bounds, and the answer it learned was mostly the score margin the search already knew.

The move pruner asks the question a player asks: is this move worth a deeper look? It reads the position after the move with neurons borrowed from the evaluator, it is trained on what a depth-16 search says about every legal move, and it never touches the move the search is following. Learned move selection has bought strength before, at a high price in speed; this design keeps the price at a few thousand multiply–adds per move. Whether that buys enough depth is measured round by round, each version against the last, at 60 s + 0.6 s.

## References

[1] IBM. [Deep Blue](https://www.ibm.com/history/deep-blue). IBM history.

[2] Stockfish developers (2020). [Stockfish 12](https://stockfishchess.org/blog/2020/stockfish-12/). Release announcement.

[3] Shannon, C. E. (1950). [Programming a computer for playing chess](https://people.math.harvard.edu/~knill/various/queengambit/shannon_chess.pdf). *Philosophical Magazine*, 41, 256–275.

[4] Tsuruoka, Y., Yokoyama, D. & Chikayama, T. (2002). [Game-tree search algorithm based on realization probability](https://www.nactem.ac.uk/tsuruoka/papers/icga02.pdf). *ICGA Journal*, 25, 146–153.

[5] Buro, M. (1995). ProbCut: An effective selective extension of the alpha-beta algorithm. *ICCA Journal*, 18, 71–76.

[6] Silver, D. et al. (2018). [A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play](https://doi.org/10.1126/science.aar6404). *Science*, 362, 1140–1144.

[7] David-Tabibi, O., Koppel, M. & Netanyahu, N. S. (2010). [Optimizing selective search in chess](https://arxiv.org/abs/1009.0550). ICML Workshop on Machine Learning and Games.

[8] Lai, M. (2015). [Giraffe: Using deep reinforcement learning to play chess](https://arxiv.org/abs/1509.01549). arXiv:1509.01549.

[9] Björnsson, Y. & Marsland, T. A. (2000). [Risk management in game-tree pruning](https://doi.org/10.1016/S0020-0255(99)00097-3). *Information Sciences*, 122, 23–41.

[10] Lim, Y. J. & Lee, W. S. (2006). [RankCut: A domain independent forward pruning method for games](https://www.comp.nus.edu.sg/~leews/publications/AAAI06-161.pdf). *Proceedings of AAAI 2006*.

[11] Jiang, A. X. & Buro, M. (2003). [First experimental results of ProbCut applied to chess](https://www.cs.ubc.ca/~jiang/papers/mpc_main.pdf). *Advances in Computer Games 10*.

## Appendix A. Reproducing the results

```bash
cargo build --release
# Section 2: evaluator agreement
target/release/stardust compare-nets --a nets/archive/stardust-512.nnue --b nets/stardust.nnue --count 10000 --depth 10 --csv nets-cmp.csv
node assets/paper/figures.mjs nets-cmp.csv          # redraws every figure
python3 assets/paper/stockfish_compare.py nets-cmp.csv 3000   # Table 2, needs stockfish on PATH; analysis only
# Section 5: move labels, and a gauge pruner
target/release/stardust gen-worth --out moves.bin --count 250000 --depth 16 --decide 4 --threads 1
python3 kaggle/train_worth.py --data moves.bin --net nets/stardust.nnue --out pruner.worth --width 32 --layers 32,32
# Sections 6.3 and 6.4: depth checks (WorthMode 0-4 node verdicts, 3 random control, 5 and 6 move pruner)
target/release/stardust depth-check --worth pruner.worth --mode 5 --depth 13 --count 100 --seed 7
target/release/stardust depth-check --worth node.worth --mode 3 --random 400 --depth 13 --count 100 --seed 7
# Section 6.1: learned search constants
target/release/stardust learn-pruning --out p.prune --games 30000 --nodes 6000 --threads 8
```

## Appendix B. Data availability

[Match totals](assets/paper/matches.csv) support recalculating the point estimates in Tables 10 to 13. The [decision counts](assets/paper/reduction-trials.csv) and [analysis script](assets/paper/reduction_trials.py) reproduce Figure 7. Every figure is drawn by [figures.mjs](assets/paper/figures.mjs) from the CSV that `compare-nets` writes. Raw game records, training logs and model files for each round are kept in the Kaggle notebooks' outputs.

## Appendix C. Notes for the author

*Delete before submission.*

- **Facts to check in the handwritten draft.** Deep Blue beat Kasparov in May 1997 (it lost their 1996 match). Stockfish dates from 2008; NNUE arrived in Stockfish 12, in September 2020. "Stockfish 19" (or 17, 18) is a version number, not a search depth. 10¹²⁰ is Shannon's estimate of possible *games*; the number of legal *positions* is about 10⁴⁴. Chess is finite, so it is not NP-hard in the formal sense (generalised n × n chess is EXPTIME-complete); "far too large to search exhaustively" says what you mean.
- **"8,000 vs 500 neurons".** No 8,000-neuron evaluator exists for this engine. Section 2 compares 512 and 1,024 neurons (same data, same trainer) and, for scale, Stockfish's 109 MiB network. Training a wider network would be the clean test; it costs more GPU time than the project has spent on the evaluator so far.
- **Conclusion numbers.** Use measured results only: v1.0.0 against `UCI_Elo` 3190 (+134 ± 59) and the 10 games against full Stockfish. Rating claims about Stockfish itself ("3900") are not ours to make.
- **The central claim is not measured yet.** Section 6.4 is empty until the move pruner's games finish. Keep the abstract's last sentence until then, and write the conclusion's last paragraph from those numbers.
- **The node-level story is a result, not a detour.** Section 6.3 is the evidence that the question matters: same network, same data, same engine, and only the unit judged changed.
- **Before submission.** Split labels by game before training; fix the primary time control, the minimum effect worth detecting and the stopping rule in advance; repeat the round results across seeds; archive per-pair results, binaries, model hashes and seeds; add author details, contributions and funding.
