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

## The next training (plan of 26 December 2026)

What the first paid run taught us:

- **More passes over the same data are nearly used up for Basic.** It went about five times over 2.0 billion positions. The last four of its 10.8 hours lowered the error only from 0.00310 to 0.00308, and the whole run is worth +6.5 ± 12.1 Elo in long games.
- **Doubletake is the better place for the next money, if it holds on the clock.** It contains the traditional network as its first look, so training it is not a choice against the NNUE. Its first look still comes from the older network; the finished Basic can be put in its place.
- **Mentor judges best (0.00254) but is far too slow to ask at every position.** Whether a few questions a second help is a matter for free tests.

Steps, each one a gate for the next:

- [ ] **1. Free:** Doubletake against Basic inside v3, long games on the clock. Pass: the whole 95% range above zero.
- [ ] **2. Free:** Mentor in games, with its weight and fade fitted. Pass: +15 Elo or more in long games. If not, no more money for Mentor.
- [ ] **3. Free (Kaggle):** the data trial: the same Doubletake trained equally long on (a) new Leela months and (b) positions from our own searches, scored by our own deeper search. At least 100 million of each. The better in games is what we pay to scale up.
- [ ] **4. Paid, up to $10, about 27 hours at $0.36:** only after step 1 and step 3.

| Part of the next $10 | Hours | Cost |
|---|---:|---:|
| Preparing at least 2 billion new positions | about 2.5 | $0.90 |
| Doubletake with the finished Basic as its first look, both looks trained | about 18 | $6.50 |
| A second, shorter training for whatever step 3 leaves open (Mentor only if it passed step 2) | about 4 | $1.40 |
| Not spent: margin for faulty machines and copying | | $1.20 |

If step 1 fails, the 18 hours go to Basic with hidden layers on the new data instead, not to more passes over the old.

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
