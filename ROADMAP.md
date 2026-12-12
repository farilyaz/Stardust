# Roadmap: toward 3600+ and full-strength Stockfish

The goal is to stand level with Stockfish at full strength. That is roughly a 400 Elo climb from where Stardust is today. Every item below is judged the same way: **a match at 60 s + 0.6 s with SPRT** (`scripts/quick.sh`), never by nodes per second, depth or training loss alone.

## Where we stand (December 2026)

- About 3200: **+134 ± 59** against Stockfish `UCI_Elo=3190` at 60+0.6, one thread each.
- Against full Stockfish at 60+0.6: 0 wins, 3 draws, 7 losses.
- Same median depth as Stockfish (17), but its deep lines go much further (90th percentile 26 against our 20). Stockfish searches about half our nodes per second, but its pruning and evaluation buy more depth per node.
- Data rule: every training score comes from Stardust's own search. Stockfish's networks learn from Leela data, so we must make up for that with our own compute.

## Milestones

| | Gate | Meaning |
|---|---|---|
| M1 | +150 or more against `UCI_Elo=3190`, 300+ games at 60+0.6 | About 3300-3350 |
| M2 | First CCRL rating published | An anchored number for the paper |
| M3 | 25% or more against full Stockfish, 100+ games at 60+0.6 | About 200 Elo behind |
| M4 | 40% or more against full Stockfish | Top-10 level engine |
| M5 | 50% against full Stockfish | The goal |

## 1. Search-worthiness model (first priority)

- [x] Labels compare a depth-16 search with a depth-6 search, not the static score
- [x] 4 of Kaggle's 5 CPU slots label; training runs on the GPU
- [ ] First model trained on the new labels; test with the same evaluator on both sides: `BASE=nets/stardust.nnue scripts/quick.sh nets/stardust.nnue new.worth`
- [ ] Tune the worthy and dead thresholds by match, not by recall (#4)
- [ ] Verdict statistics in each search (#22), to see what it actually prunes
- [ ] Search context as inputs: depth left, margin to alpha, evaluator uncertainty (#21)
- [ ] Faster inference, so it can be asked at more nodes (#11)
- [ ] Widen where it acts: deeper nodes (now 2 to 10 plies), and move-level verdicts for late moves
- [ ] Build the winning model into the binary (like `nets/stardust.nnue`) once it passes at 60+0.6
- [ ] One million labels, then ten million; retrain at each step

## 2. Evaluator (NNUE)

- [ ] Get the GPU training running again and beat the archived 512 network (#3, #12)
- [ ] **Hidden layers** after the input layer (for example 1024 → 16 → 32 → 1 per output bucket). Every top engine has them; ours goes straight from 1024 to the output
- [ ] Threat inputs (#14)
- [ ] Grow the data: a billion positions (#5), without duplicates (#20)
- [ ] Each new network plays the next round of self-play, so the data keeps getting stronger
- [ ] Larger input layer (1536 or 2048) once the data supports it

## 3. Search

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

- Kaggle: 4 CPU slots label for the search-worthiness model, 1 slot makes evaluator data (self-play, alternating with Lichess games scored by Stardust), and the GPU alternates between the two trainers.
- The author's machine: one background thread of labelling (under 20% of the CPU), plus the long test matches.
