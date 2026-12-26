# Every branch, and what it taught us

Written 26 December 2026, 25 days into the project, to look at everything at once. There are 87 branches besides `main`. Elo is from games at 60 s + 0.6 s against the version of that day, with 95% margins, unless another limit is named. **A range that includes zero means no gain was shown**, not that the idea is bad. Full details of each test are in [AGENTS.md](AGENTS.md).

## What the branches say together

1. **The big gains came from the network and from speed, not from new search rules.** Leela-trained networks: +106.9, +19.3 and +17.3 in three rounds. Speed work: about +54 together. Fitting the search's limits to the network's smaller scores: about +12 to +14 each, twice. Better use of the clock: +16.3.
2. **Almost every other search rule we tried is worth nothing measurable or loses.** About 30 were played in long games. Only `tm-17` and the two refits to the network's scores remain; `mat-scale` passed too, but hurt the next network and was removed.
3. **A smaller search tree is not a better one.** `trim-1`, `trim-2`, `blend` and `cutoff-count` all made the tree clearly smaller, and all lost.
4. **Lower error in training does not promise stronger play.** Threat inputs had 8% lower error and lost 11.6 Elo, because they made the engine 14% slower.
5. **The plain network has reached its limit.** Its last 10.8 hours on 2.0 billion positions gave +7.1 ± 11.8. It goes straight from 1,024 neurons to the score. Every top engine has hidden layers in between.

## The mistake: hidden layers were set aside too early

The author asked for a 1,000-neuron network with three hidden layers on 11 December. A network with two (Nova) was built and led version 1.0 by about +38 Elo in its first 74 games; the lead was shrinking as games were added (+23 ± 28 after 154 on one machine) and was never settled. Then the plain network, given Leela data, gained +106.9 after three hours, and Nova was put aside. **The two were never compared on the same data for the same time.** That comparison should have come first.

There is also a likely fault in how Nova was trained. Its first layer was copied from the plain network, and Nova multiplies those neurons in pairs. Copied neurons are mostly silent, so nearly every product is zero: measured on 26 December, **1.2% of the signals into the hidden layers were in use, against 70% from a fresh start**. Whether that held Nova back is being tested now (branch `deep-net`, notebook `kaggle/shapes.ipynb`): the plain network, two hidden layers, three hidden layers, and three from the copied start, all on the same positions.

## Networks

| Branch | What it is | Result |
|---|---|---|
| `v3-r1` | Plain 1,024 network, first 3 hours on Leela data | **+106.9 ± 28.0**, continued |
| `v3-r2` | Round 2 | **+19.3 ± 10.5** over round 1; +91.6 ± 25.5 over main: merged |
| `v3-r3` | Round 3 | **+17.3 ± 9.8**: merged, the network in 2.0.0 |
| `v3-r4` | Round 4 | +5.8 ± 10.1, not merged |
| `basic-v3` | 10.8 paid hours on 2.0 billion positions | +7.1 ± 11.8 |
| `threats`, `v3t-r2`, `threats-fast` | Extra inputs for pieces under attack; the last makes them cheaper | −11.6 ± 9.5 at 14% slower; later 10% slower, not replayed |
| `prune-896`, `prune-768` | The least important neurons removed | −23.0 ± 12.9 and −8.9 ± 9.9: every neuron earns its cost |
| `doubletake` | A quick look everywhere, a deeper look where unsure | +33.4 ± 19.1 at equal positions a move; about 27% slower; long games running |
| `mentor` | A transformer asked at a few positions | Best error of all; no games yet with the trained network |
| `lab` | The trainers and paid-machine scripts | Working branch |
| `deep-net` | Trainer for two or three hidden layers | Running |

## Search and evaluation rules

| Branch | Idea | Result |
|---|---|---|
| `tm-17` | Use more of the clock | **+16.3 ± 9.4: merged** |
| `margins-06` | Pruning margins fitted to the new network | **+14.6 ± 9.5, then +9.2 ± 11.5: merged** |
| `scale-rest`, `scale-rest-2` | The other limits fitted too | **+14.3 ± 12.1, then +12.8 ± 11.7: merged** |
| `mat-scale`, `no-matscale` | Smaller scores with less material | +21.1 ± 11.0, merged; removing it on the next network showed it now hurt (+9.7 ± 8.9 without it): removed |
| `tt-first` | Try the remembered move before generating others | +10.6 ± 9.2, then +3.3 ± 10.4, then −8.8 ± 11.8: dropped |
| `tm-effort` | Time by how clear the best move is | +3.8 ± 6.1 over 3,036 games |
| `unc-x15`, `unc-x07` | Trust the network's own doubt more, or less | +6.3 ± 9.6 and −3.3 ± 9.3 |
| `null-cut` | Null move only at expected cutoffs | +2.9 ± 11.2 |
| `ocb-draw` | Opposite bishops are drawish | +1.0 ± 8.3 |
| `corr-kinds`, `qs-evasions`, `lmr-second`, `qs-ttstand` | Four small rules | +0.8 ± 11.3, +0.8 ± 11.4, +0.7 ± 9.0, +0.3 ± 9.9 |
| `corr-margins`, `conthist-46`, `asp-failhigh`, `hist-plus` | Four more | −1.1 ± 11.4, −1.1 ± 11.5, −2.0 ± 9.4, −2.7 ± 9.0 |
| `no-checkext`, `cap-futility`, `lmr-deeper` | Three more | −3.0 ± 9.5, −3.0 ± 11.3, −4.0 ± 10.4 |
| `tm-unc`, `improving`, `lmr-captures` | Three more | −6.9 ± 9.5, −7.6 ± 11.5, +6.0 ± 10.0 then −8.0 ± 9.0 |
| `cut-negext`, `tm-13`, `tt-more` | Three more | −8.1 ± 9.9, −9.7 ± 9.2, −10.5 ± 11.8 |
| `tt-pv` | Remember positions once on the main line | +6.5 ± 9.5, then −16.9 ± 11.2 |
| `cycle`, `gain-scale`, `v3-r2-tuned` | Repetition, piece values, a retune | −12.3 ± 10.6, −12.6 ± 11.1, −12.5 ± 9.9 |
| `cutoff-count`, `blend` | Two smaller trees | −20.0 ± 12.2, −22.7 ± 12.8 |
| `trim-1`, `trim-2`, `trim-3` | A much leaner tree in three steps | −15.3 ± 11.8 and −17.6 ± 11.4; the third looked good only at a fixed number of positions |
| `alpha-raise`, `alpha-raise-1` | Search less after the best move improves | Fast games only: −17.4 ± 21.6 and −12.6 ± 25.3 |
| `deep-nodes`, `deep-prune`, `deep-both` | Prune higher up in the tree | Early steps of the search work of 26 December, screens only (SEARCH.md) |
| `search/no-check-ext`, `search/early-lmr`, `search/lmr-depth-pruning`, `search/null-move-depth`, `search/stronger-iir`, `search/drawish-scaling`, `search/tighter-margins`, `search/stack-1`, `search/stack-2` | The first batch, 15 December | No decisive result on record. Most of the ideas were tried again later, above |

## Speed

| Branch | Result |
|---|---|
| `fast`, `fast-x86`, `fast-align` | 14 to 21% more positions a second: merged; with the other speedups of those days +54.0 ± 18.7 |
| `lean` | The engine compiles faster; same tables |
| `avx512` | Untested: no machine we use has the instructions |
| `blood` | The engine in our own language, Blood: +3.5 ± 27.7 against Rust in fast games. A comparison only |

## Different kinds of engine

| Branch | Idea | Result |
|---|---|---|
| `tree-hybrid`, `tree-2000`, `tree-10000` | A best-first tree with our search at its leaves | −261.9 ± 65.8 and −200.8 ± 47.1: dropped |
| `adapt` | The network learns during the game | −2.4 ± 9.4 |

## Version 3 candidates

| Branch | What it combines | Result against 2.0.0 (stopped early, except where noted) |
|---|---|---|
| `v3-tuned` | Newest network, settings moved a full step | −0.0 ± 12.0 |
| `v3` | Newest network, leaner tree, half a step | +10.8 ± 21.4 |
| `v3-half` | Newest network, 2.0.0's tree, half a step | +17.7 ± 21.0 |
| `v3-double`, `v3-lean-double` | The two above with Doubletake | Long games running |

## Website

`website-newspaper`, `website-dither` and `vercel/…` are merged. `perspective-board`, `3d-board`, `battle-board` and `next-site` are designs that are not in the engine's `main`.

## Discoveries worth keeping

- **Refit the search after every new network.** Limits written in centipawns silently go wrong when a network's scores shrink. This gave more than any new rule, and `mat-scale` shows the same thing in reverse.
- **Doubt as a signal.** Our network predicts its own error, and Doubletake turns that into deciding where to think harder.
- **Fast or fixed-count games mislead.** `trim-3` and the full tuning step looked good in one kind of test and failed in another. Only long games decide.
- **Replaying matters.** `tt-pv` went from +6.5 to −16.9, and `lmr-captures` from +6.0 to −8.0.
