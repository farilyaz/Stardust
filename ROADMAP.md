# Roadmap: toward 3600+ and full-strength Stockfish

The goal is to stand level with Stockfish at full strength. That is roughly a 400 Elo climb from where Stardust is today. Every item below is judged the same way: **a match at 60 s + 0.6 s with SPRT** (`scripts/quick.sh`), never by nodes per second, depth or training loss alone.

## Where we stand (December 2026)

- About 3200: **+134 ± 59** against Stockfish `UCI_Elo=3190` at 60+0.6, one thread each.
- Against full Stockfish at 60+0.6: 0 wins, 3 draws, 7 losses.
- Same median depth as Stockfish (17), but its deep lines go much further (90th percentile 26 against our 20). Stockfish searches about half our nodes per second, but its pruning and evaluation buy more depth per node.
- Data: Leela Chess Zero's public positions and scores until about 3400 Elo, then our own self-play scored by our own deeper search.

## Milestones

| | Gate | Meaning |
|---|---|---|
| M1 | +150 or more against `UCI_Elo=3190`, 300+ games at 60+0.6 | About 3300-3350 |
| M2 | First CCRL rating published | An anchored number for the paper |
| M3 | 25% or more against full Stockfish, 100+ games at 60+0.6 | About 200 Elo behind |
| M4 | 40% or more against full Stockfish | Top-10 level engine |
| M5 | 50% against full Stockfish | The goal |

## The next training: hidden layers (26 December 2026, evening)

This replaces the plan written earlier the same day, which put the next money into Doubletake. A look at every branch ([BRANCHES.md](BRANCHES.md)) showed that the main network's shape is the limit: it goes straight from 1,024 neurons to the score, and its last 10.8 hours of training gave +7.1 ± 11.8 Elo.

**The network:** 1,024 neurons a side, multiplied in pairs, then hidden layers of 16, 32 and 32 neurons, for each of 16 groups of positions, with two outputs: the score and its expected error (ARCHITECTURE.md).

- [x] **1. Build it** in the trainer and the engine; both give the same evaluations.
- [ ] **2. Free (Kaggle):** the plain network, two hidden layers, three hidden layers, and three started from the plain network's neurons, on the same positions. The best shape and the best start are what we pay for. If no layered network beats the plain one clearly, nothing is paid.
- [ ] **3. Paid, up to $10:** that one network, on **5 billion prepared positions** (the author's decision, 26 December; the first paid run used 2.0 billion). That needs about 160 GB of disk. Preparing 2.0 billion took 1.9 hours, so 5 billion should take about 4.8; training starts on the first finished files instead of waiting, so the card is not idle meanwhile. The new shape's training speed on the card has to be measured first.
- [ ] **4. Games:** at 60+0.6 against the plain network, after refitting the search's limits to the new scores. The layered network is slower for each position, so only games on the clock count.

## 1. Search-worthiness model: the move pruner (first priority)

The model looks at the position after each move and says explore or prune (PAPER.md §3–4).

- [x] Move labels: every legal move of a position judged by a depth-16 search, explore when within 50 cp of the best (`gen-worth --decide 4`, about 1 move in 8)
- [x] Engine: `WorthMode=5` (alongside the usual pruning) and `WorthMode=6` (instead of it)
- [x] Trainer: one-output model from move labels, prune threshold set by the share of worth-exploring moves it may lose
- [x] First gauge pruner (32 per side, 106k labels from one core): prunes 34% of moves while losing 10% of worth-exploring ones, 3.4× better than chance
- [x] Depth checks of the gauge pruner: everywhere 55/100 (bad); after the rules, pruning with ≤ 2 plies left and reducing higher up: 79/100 at 0.89× nodes, 1.09× time; one ply less is 81 at 0.63×. Instead of the rules (mode 6): 1.65× nodes. Not yet better than plain search
- [x] Ask only about moves the usual rules keep; prune outright only near the leaves (`WorthPruneDepth`, default 4), reduce 2 more plies higher up (#28, #29)
- [ ] Cut the pruner's cost per call: time is still 0.2 above the node ratio (#28)
- [ ] Games: gauge pruner vs no model, 10+0.1 screen, then 60+0.6
- [ ] Kaggle rounds on move labels (notebooks switched; next round picks it up)
- [x] Evolution: each round starts from the champion's weights (inheritance) and the champion plays the labelling games and picks half the positions from inside its own searches (co-evolution); labels still come from the plain depth-16 search (#30)
- [ ] Order moves by P(explore)
- [ ] Build the winning model into the binary once it passes at 60+0.6

### Earlier: node-level verdicts (retired)

- [x] Score labels, decision labels (`--decide 1`), harvested labels (`--decide 2`, biased: only ~5% of nodes revisited), probed labels (`--decide 3`)
- [x] Diagnosis: no better than random cuts and worse than one ply less, with any labels, one cut per path, late moves only or verified cuts (PAPER.md §6.3). Gauge model −45 ± 23 at 10+0.1; first GPU model −82 ± 21
- [x] Tools kept: `depth-check` with the one-ply-less reference and the random control (`--mode 3`), `scripts/worth-small.sh`

## 2. Evaluator (NNUE)

- [ ] Get the GPU training running again and beat the archived 512 network (#3, #12)
- [ ] Direct 512 vs 1024 match at 60+0.6: the paper's cleanest test of evaluator width (static scores already agree with correlation 0.99, `stardust compare-nets`)
- [ ] **Hidden layers** after the input layer (for example 1024 → 16 → 32 → 1 per output bucket). Every top engine has them; ours goes straight from 1024 to the output
- [ ] Threat inputs (#14)
- [ ] Grow the data: a billion positions (#5), without duplicates (#20)
- [ ] Each new network plays the next round of self-play, so the data keeps getting stronger
- [ ] Larger input layer (1536 or 2048) once the data supports it: a 2048-wide network needs several billion positions (the 1024 stopped improving after 4 passes over 211M) and costs roughly 30-40% of the nodes per second
- [ ] Compute for data: positions come from CPU searches (about 220k per core-hour), so a billion takes about 4,500 core-hours; a university cluster's CPU cores matter more than its GPUs (one GPU trains a billion positions in about a day)
- [ ] More Lichess-game positions: self-play is about 90% of the data and teaches little about the middlegames Stardust misjudges against Stockfish

## 3. Search

Against full Stockfish at 60+0.6 (5 games, December 2026), Stardust's search now reaches the same depth (average 25.9 against 25.7, median 23 against 21) and its decisive games were lost in the middlegame at equal depth, so depth must come with Elo, never instead of it.

- [ ] Average depth 30 at 60+0.6 (now about 26): only through changes that pass a 60+0.6 SPRT
- [ ] Endgames: depth 100 routinely in simple and drawn endings (tablebases, no check extension, drawish scaling, recognising won and drawn endings); now reached in some
- [ ] Test and merge the search branches: `search/no-check-ext`, `search/drawish-scaling` (stack of 6 changes), `search/tighter-margins` (Kaggle `launch.py match`)
- [ ] Continuation history at 4 and 6 plies back (now 1 and 2)
- [ ] Pawn-structure history for quiet move ordering
- [ ] Threat-aware history (is the moving piece attacked, is the target square attacked)
- [ ] Retune all search settings at a long time control after every new network (`scripts/tune.sh`)
- [ ] Time management that uses how much of the search went to the best move (#2)
- [ ] Multi-thread scaling checked at 4 and 8 threads, since rating lists also test 4-CPU versions

## 4. Measurement and release

- [ ] Every change: 60+0.6 SPRT; anything touching the search keeps `bench` deterministic
- [ ] Each month: 100 games against full Stockfish at 60+0.6, logged here
- [ ] Anchored gauntlet against CCRL-rated engines (#13)
- [ ] v2.0.0 with both trained models, then submit it to CCRL

## Compute plan

- Kaggle (5 CPU sessions at a time): one runs move-pruner rounds, one after another; the other four label moves for the next round (2 hours each). The keeper script on the author's machine starts them as slots free up. NNUE data is paused; `DATA=1` gives it a slot back.
- The author's machine runs no training. Local work stays under 20% of the CPU: tests, short checks and the paper's measurements.
