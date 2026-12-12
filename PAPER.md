# Two networks: one judges positions, one judges which lines are worth searching

*Working paper on Stardust. Results are from Stardust's own matches on one Apple M2; margins are 95%.*

## Abstract

Stardust is built from two learned models working together.

- **The evaluation network** (NNUE) scores a position. It has 1024 neurons per side, 8 king buckets, 8 output buckets and squared clipped ReLU activations, and it has two outputs: the score and an estimate of its own error. It is trained only on positions that Stardust itself scored: positions from its own self-play games, and positions from human games on Lichess, each searched by Stardust. No other engine's evaluations are used.
- **The search-worthiness network** decides, for one position at a time, whether more search could still find something the static score misses, such as a hidden sacrifice or defence. It is a small head on the evaluation network's accumulator, so it reads the position the way the evaluator does and costs almost nothing. It learns from positions searched deliberately deep: a position is worth searching when the deep score beats the static score by a wide margin. It starts out strict, only stopping pruning where it sees hidden resources, and is allowed to prune more as its data grows.

Both run inside a principal variation search whose pruning settings are themselves learned from game results. The goal is to beat Stockfish at its 3190 Elo setting and then enter the public rating lists.

The work below led here. Alpha-beta engines spend most of their time deciding which moves not to look at closely, usually with hand-written rules. Models that learned those decisions one at a time predicted better than the rules but never played better. Learning the rules' settings from game results did: it is the largest gain so far and is built in. A per-move network that set each move's depth also lost, which led to the position-level design above.

## Architecture

| Part | What it does |
|---|---|
| Evaluation network | 1024-wide NNUE, king and output buckets, score plus predicted error |
| Search-worthiness network | Head on the evaluator's accumulator: worth searching deeper, yes or no |
| Search | Principal variation search, shared hash table, several threads (Lazy SMP) |
| Learned search settings | 41 weights for reductions, skips, null move, ProbCut and quiescence, learned from games |
| Correction history | Corrects the static score by pawn structure, each side's pieces and the last two moves |
| Hindsight reductions | Adjusts depth after the fact when a reduced move's position turns out quieter or sharper than expected |
| Endgames | Syzygy tablebases |
| Training data | Stardust self-play, and Lichess human games scored by Stardust |
| Training | Kaggle: CPU notebooks make data and labels, a GPU notebook trains the evaluator |

## Status and next steps

- [x] Learned decision models for reductions and skips (no gain at equal time)
- [x] Pruning and search settings learned from game results (shipped)
- [x] 1024-wide evaluation network trained
- [ ] Train the 1024 network until it beats the archived 512 network
- [x] Per-move ranker (lost; replaced, section 8)
- [ ] Position-level search-worthiness network: deep-search labels, strict pruning veto (section 8)
- [ ] Grow the data toward a billion positions: self-play plus Lichess games scored by Stardust
- [ ] The full stack against Stockfish at 3190
- [ ] Release 1.0.0 for CCRL and CEGT

## 1. What makes a branch worth searching?

Imagine two candidate moves. A forcing attack leads the shallow search; a quiet alternative ranks fourth. Searching the attack five plies further is valuable if it reveals a defence that refutes it. Searching the quiet move is valuable if it becomes best once that defence is known. Spending the clock confirming a line that already scores well can mean confirming a mistake. Here a *promising branch* is one where more search could change the move played at the root.

![Two ten-node trees. Spending two fewer nodes on C reveals a refutation five plies into A, changing the root choice to B.](assets/paper/branch-budget.png)

*Figure 1. An illustration, not a measurement. Both trees visit ten nodes. The right one spends more on A and finds a defence.*

Selective depth and the risks of forward pruning have a long history in chess, and Giraffe used learned estimates to guide search. [Björnsson and Marsland, *Risk management in game-tree pruning*](https://doi.org/10.1016/S0020-0255%2899%2900097-3) · [Lai, *Giraffe*](https://arxiv.org/abs/1509.01549)

## 2. The engine

Stardust has legal move generation, principal variation search with a shared transposition table, several threads, an incrementally updated neural evaluator (NNUE), and the search-worthiness network of section 8. The evaluator returns a score and an estimate of its own error, and pruning margins widen when that error is large. Its training positions are all scored by Stardust: self-play games, and human games from the Lichess database searched by Stardust (`score-games`). The static score is corrected by four history tables (pawn structure, each side's other pieces, and the last two moves), and a reduced move's depth is adjusted in hindsight once its own static score is known. [Evaluator](src/nnue.rs) · [Search](src/search.rs)

Late moves are shortened by a reduction formula, and at low depth they can be skipped outright by five rules: a move-count limit, a futility margin, a history threshold, an exchange threshold and a check on positions far above or below the bounds. Null-move pruning, singular extensions and quiescence add their own limits. Every one of these has constants that are normally chosen by hand.

## 3. Learning from single decisions

The first three designs learned from decisions sampled during self-play. At a random decision the search tried one action, then searched the same move again at full depth as a reference. A *miss* means only the reference beat the current lower bound, alpha.

![The earlier controller maps 15 search features to work and severity estimates for four depth adjustments, then retries a promising reduced search.](assets/paper/pilot.png)

*Figure 2. The first design, a 15 → 16 → 8 network that adjusts the reduction formula by −1 to +2 plies. It is still available as the `ControllerFile` option.*

Changing the reduction shows the trade-off these models were asked to manage:

| Adjustment (plies) | Trials | Miss rate | Mean relative work |
|---:|---:|---:|---:|
| −1 | 2,052,185 | 0.116% | 0.841 |
| 0 | 2,051,741 | 0.310% | 0.508 |
| +1 | 2,052,386 | 0.573% | 0.213 |
| +2 | 2,051,877 | 0.673% | 0.111 |

![Across four offsets from −1 to +2 plies, mean relative work falls from 0.841 to 0.111 and the miss rate rises from 0.116% to 0.673%.](assets/paper/pilot-tradeoff.png)

*Figure 3. Work is the mean per-trial node ratio against the full search.*

| Design | Offline result | At equal time, 50 ms/move |
|---|---|---|
| Reduction controller, four miss penalties | Held-out cost 0.666 vs 0.821 for the formula | −10 to +4 ± 17 (800 games each) |
| Same, also shown the NNUE accumulator | Held-out loss 0.05582 → 0.05545 | Not played: too small a gain |
| Shown the evaluation of the position after the move | Held-out loss ≈ 0.0558 → 0.0490 | −22 to +6 ± 30 (300 games each) |
| Replaces the skip rules | Skips 74% of moves at depth 4 where the rules skip 62%, at the same number of misses | **−105 ± 30**, −80 ± 30 |
| Adds skips on top of the rules | (same model) | −8, −21, −30 ± 29 |

Every model predicted better than the rules, and none played better. Three reasons seem likely:

- **The reference is local.** A miss counts any move that would have beaten alpha, whether or not it changes the move played. Equal miss counts can hide very unequal damage.
- **The engine changes what it sees.** A policy trained on one engine's decisions visits different positions once it is in charge.
- **Inference costs time.** The skip model cut speed by about a fifth in a quick check; a shortened search often discovers the same information cheaply by itself.

## 4. Learning from game results

The design that worked asks a different question: not "would this move have mattered?" but "which settings win games?"

Twenty-six weights change the hand-written rules. Thirteen adjust the reduction by context (depth and move number, node type, improving, killer, check, history, score margin, evaluator error, capture, hash move); the rest move the thresholds of the skip rules and null-move pruning. All zeros reproduce the hand-written rules exactly, node for node. [Learned settings](src/pruning.rs)

Training follows simultaneous perturbation. Each step nudges every weight by ±1 at random, plays a pair of games with swapped colours between the nudged settings and their opposite, and moves the weights towards the winner. It used 25,000 pairs at 6,000 nodes per move, about an hour on eight cores. Nothing is learned from another engine.

| Comparison, 50 ms/move | Games | Wins / draws / losses | Elo |
|---|---:|---:|---:|
| Learned settings vs hand-written | 600 | 233 / 198 / 169 | +37 ± 22 |
| Same, fresh openings | 600 | 233 / 208 / 159 | **+43 ± 20** |
| Second training round vs the first | 600 | 178 / 275 / 147 | +18 ± 19 |
| Same, fresh openings | 600 | 170 / 248 / 182 | −7 ± 19 |

The first round's weights were frozen before both confirmation matches. The second round, at twice the nodes per move, did not confirm a further gain.

Twelve more limits were then made learnable: the aspiration window and how fast it widens, the singular-extension margins, two quiescence limits, the history bonus, and the deepest node each skip rule reaches. Starting from the first round's weights, 30,000 pairs trained all 38 together.

| Comparison | Games | Wins / draws / losses | Elo |
|---|---:|---:|---:|
| 38 learned settings vs the first 26, 50 ms/move | 600 | 256 / 218 / 126 | +77 ± 19 |
| Same, fresh openings | 600 | 275 / 204 / 121 | **+91 ± 20** |
| Same, 200 ms/move | 300 | 119 / 115 / 66 | +62 ± 28 |

The largest single change is in quiescence search, the captures-only search at the end of each line: it now keeps captures that need up to about 465 centipawns to reach alpha, where the hand-written rule gave up at 180. It also shortens moves with a good history less.

Three more settings followed: how far a capture must clear beta for ProbCut to cut, the depth where ProbCut starts, and how much the capture history counts when ordering captures. Hand-tuned, ProbCut and capture history had shown no clear gain (−1 ± 16 and +6 ± 17 in 800 games). A further 30,000 pairs trained all 41 weights together, starting from the 38.

| Comparison, 50 ms/move | Games | Wins / draws / losses | Elo |
|---|---:|---:|---:|
| 41 learned settings vs the 38 | 600 | 196 / 248 / 156 | +23 ± 18 |
| Same, fresh openings | 600 | 202 / 241 / 157 | **+26 ± 17** |

The 41 weights are the default.

Before the twelve new settings, against Stockfish 19 limited by `UCI_Elo` at 200 ms per move and one thread, Stardust scored +246 ± 82 against the 2700 setting, −115 ± 54 against 3000 and −182 ± 51 against 3190, near 2900 on that scale. Those 100-game samples were too noisy to show the +43 directly; with all 38 settings it scored −49 ± 52 against the 3000 setting and −196 ± 60 against 3190, near 2950. With all 41 settings it scored +7 ± 56 against the 3000 setting and −56 ± 66 against 3190, near 3050. With the 512 network it scored −60 ± 54 and −127 ± 46, near 3000, although it beat the 256 network directly by +42 ± 21 and +24 ± 22. Each of these samples is 100 games, so the margins are wide.

The first 26 weights are readable. Their largest changes shorten late moves more in improving positions and at principal variation nodes, which partly undoes two hand-written exceptions; they shrink the futility margin's growth with depth, so hopeless quiet moves are skipped sooner; and they allow more quiet moves before the move-count limit applies.

## 5. Reproducing the results

```bash
cargo build --release
target/release/stardust learn-pruning --out p.prune --games 30000 --nodes 6000 --threads 8
target/release/stardust versus --a target/release/stardust --a-options PruningFile=p.prune --b target/release/stardust --b-options PruningFile=rules --movetime 50 --pairs 300 --threads 4 --elo0 0 --elo1 0
```

`PruningFile=rules` gives the hand-written settings. `gen-decisions` and `train-controller` reproduce the first design.

## 6. Proposals not yet tested

![Proposed engine flow from board and move features through action costs and alpha-beta search to root verification and move selection.](assets/paper/architecture.png)

*Figure 4. A proposed engine that spends saved time on purpose: a verification search of the leading root move and its best reply.*

Iterative deepening spends any saved time on the next iteration. A bounded slice of the clock could instead verify the root candidate whose evaluation is least settled, judged by score swings across iterations and the gap to the second move. This should be compared with ordinary iterative deepening at equal time.

![Proposed paired replays change one pruning action, compare the resulting root choices using a higher-budget reference, and train on time and score loss.](assets/paper/training.png)

*Figure 5. A proposed fix for the local-miss problem: replay a search with one decision changed, and score the move each version finally plays with a deeper reference search.*

Section 3 suggests decision-level labels fail because they ignore whether the move played changes. Root-level labels like these address that directly but cost far more per sample. They could train a model that only decides where the game-learned settings are unsure.

## 7. Open questions

- **Does the gain hold at longer time controls?** The matches above are at 50 ms per move.
- **How many settings can be learned at once?** Forty-one worked. Move ordering, time management and extension rules still use hand-written constants.
- **Can game results train a network?** Simultaneous perturbation scales poorly with the number of weights. A small network whose outputs feed the learned thresholds might be trainable with more games.
- **When is a quiet move worth rescuing?** An audit that occasionally reopens skipped moves could measure what pruning hides, especially in zugzwang and defensive positions.

## 8. The search-worthiness network

Sections 3 and 4 learned *whether to cut*. This network instead learns *how likely each move is to matter*, and lets that probability set how much search the move gets. With the evaluation network, it is the second half of Stardust.

**Model.** One network (15 inputs, 16 hidden, 1 output) is shared by every late move, so a node with any number of moves costs one tiny evaluation per move. The inputs are the decision features of section 3: depth, move number, node type, check, history, margin to alpha and the evaluation network's predicted error.

**Learning from search trees.** During self-play, sampled late moves from the engine's real search tree are searched again two plies deeper, with a null window 25 centipawns below alpha. A move is *valuable* if that deeper search clears the window: the shallow tree would have been wrong to dismiss it. So the network learns, from full trees of real games, which lines are worthless to ponder and which deserve depth. In a first sample of 86,250 moves, 4.2% were valuable.

**Asymmetric loss.** Cross-entropy, with valuable moves weighted 8 times, and up to 4 times more again the further they beat the window. Cutting a move that mattered loses games; searching a useless one only loses time.

**Deciding depth.** For each move the search picks the cheapest of: one ply deeper than normal, the usual reduction, one to three plies more, or skipping the move. A choice costs its work (about 1.6 times less per ply removed) plus 60 searches times the chance of missing a valuable move: p times the share of valuable moves a reduction of r misses (1 − 0.85^r, as re-searches catch most), all of it for a skip. One ply deeper is taken to recover 30% of a miss. With these constants, moves with calibrated p above about 10% are searched one ply deeper, moves near 3% five plies shallower, and moves under about 0.7% are skipped. Checks, check evasions and winning captures are never reduced further, and a reduced move that beats alpha is searched again at full depth.

**Why depth cannot simply be bought.** Reported depth is roughly log(nodes) / log(b), where b is the effective branching factor:

| b | nodes for depth 40 | nodes for depth 100 |
|---|---|---|
| 2.0 | 10^12 | 10^30 |
| 1.6 | 10^8 | 10^20 |
| 1.3 | 3.6 × 10^4 | 2.5 × 10^11 |
| 1.2 | 1.5 × 10^3 | 8 × 10^7 |

More threads or a faster network multiply nodes by 10 to 60, worth 3 to 6 plies. Only a lower b reaches much greater depth, which is what this network targets. Depth reached this way is not comparable with another engine's, so results are reported as Elo.

**First result.** Trained on 12.8 million labelled moves (8.9% valuable), the ranker separated moves well on held-out data: reducing by two or more plies would have touched 31% of useless moves and 1.6% of valuable ones. Yet it lost 149 and 130 Elo in two check matches. At a fixed depth the tree was three times larger: about 9% of moves are valuable, so many moves had a high enough probability to be searched a ply deeper, and depth grew everywhere. Allowed only to reduce or skip, the tree returned to normal size.

**A position-level model.** The design that replaced it asks one strict question per position: does a deliberately deep search find much more here than the static score? Self-play positions are each searched to depth 16 from an empty table (`gen-worth`); a position is *worthy* when the deep score beats the static score by 100 centipawns. That is exactly the case where pruning on the static score throws away a sacrifice or a hidden defence. The model is a small head (2 × 1024 → 8 → 1) on the evaluation network's frozen accumulator, so it reads the position as the evaluator does and costs one tiny layer. Its threshold is set to catch 90% of worthy positions, and at first it may only veto pruning, never add any. As data grows, it can be allowed to prune more in positions it calls dead.

**Where it runs.** At a node that is not on the principal variation, not in check, no deeper than 8 plies and whose static score is at or below alpha, the search would normally consider pruning. It first asks the network. If the position is worthy, none of the pruning rules may cut there, so a sacrifice the static score cannot see is still searched. The per-move ranker remains in the code as an option (`RankerFile`) but is not part of the stack.

## 9. Ideas from other games

Techniques from other game engines that could transfer to chess, and where each stands in Stardust.

| Idea | From | Status in Stardust |
|---|---|---|
| Realization probability search: depth set by move probability | Shogi (Tsuruoka et al., 2002) | Built, then removed to focus on section 8 |
| Beam / type B search: keep only the best few moves | Early chess programs (Shannon, 1950) | Built, then removed to focus on section 8 |
| ProbCut: cut when a shallow search predicts the deep one | Othello (Buro, 1995) | In the engine, weights learned (section 4) |
| Multi-ProbCut: several depth pairs, learned confidence per game stage | Othello (Buro, 1999) | Proposal: fit the search-worthiness data per depth pair |
| Policy priors (PUCT): a learned prior on each move guides the search | Go (AlphaZero, 2017) | Proposal: use the search-worthiness network's p for quiet-move ordering |
| Sequential halving at the root: spend time on fewer and fewer candidates | Go (Gumbel AlphaZero, 2022) | Proposal: time allocation among root moves |
| Proof-number search: best-first search for forced wins | Go-moku, tsume shogi (Allis, 1994) | Proposal: a mate solver run beside the main search |
| Conspiracy numbers: how many leaves must change to change the result | Checkers, chess (McAllester, 1988) | Proposal: a stopping rule for the root verification of section 6 |
| MCTS–alpha-beta hybrids: shallow alpha-beta inside tree search | Amazons, Lines of Action (Baier and Winands, 2015) | Proposal |
| Comparison training: tune the evaluation so the deep search's move scores best | Shogi (Bonanza, 2006) | Proposal: a second loss for the NNUE trainer |
| Auxiliary outputs that predict more than the score | Go (KataGo, 2019) | In the engine: the network also predicts its own error, used by pruning |
| Shared-table parallel search (Lazy SMP) | Chess, shogi | In the engine (`Threads`) |
| Endgame databases | Checkers (Chinook, 1994) | In the engine: Syzygy tablebases |


## 10. Can a network tell which positions deserve more depth?

A second idea: rather than ranking moves, judge positions. A network reads the board, as the evaluation network does, and predicts whether searching deeper will change the score (a hidden sacrifice or defence), or whether the position is settled, quiet, won or lost. Settled positions could then be searched shallower and volatile ones deeper.

**First test.** A one-off tool (since removed) searched 49,645 self-play positions to depth 12 from an empty table, keeping the score at each depth. A position *swings* if its depth-12 score differs from its depth-6 score by more than 75 centipawns; 32.6% did, and the median change was 39 centipawns. On a held-out fifth, how well each signal predicts a swing (ROC AUC; 0.5 is guessing):

| Signal | AUC |
|---|---|
| The evaluation network's own predicted error (its second output) | **0.826** |
| Gap between static score and depth-6 search | 0.724 |
| New network on the 768 piece-square inputs, plus both signals above | 0.824 |

The new network adds nothing: the evaluation network's error output, trained on 140 million positions, already predicts where search changes its mind about as well as anything we trained here, and its top fifth of positions holds 46% of all swings. Two conclusions. The signal exists and is strong, so the idea is sound. But the cheapest way to use it is the output the engine already computes at every node: spending more depth where predicted error is high and less where it is low, which today only adjusts a few pruning margins. The position-level network of section 8 takes the second route: rather than a depth-6 swing, its label is whether a deliberately deep search (depth 16) finds much more than the static score, and it reads the evaluator's own accumulator, so it starts from everything the error output knows.
