# Our search next to Stockfish's

Written 2026-12-26 from a full reading of Stockfish 19's search (`search.cpp`, `movepick.cpp`, `history.h`) and from measurements on both engines. Ideas only: Stockfish is GPL and Stardust is MIT, so no code or tuned numbers are taken over.

## What the matches show

Ten games at 180 s + 1.8 s, one thread each, scores within 4 pawns:

| | Stardust 2.0.0 | Stockfish 19 |
|---|---:|---:|
| Positions a second | 695k | 405k |
| Positions when depth 24 is finished | 3.6M | 1.9M |
| Depth gained per doubling of positions | 1.85 | 2.75 |

Stardust looks at positions faster and spends about twice as many on the same nominal depth. Depth is not a common unit (each engine reduces and extends differently), so it says how the tree is shaped, not how strong the play is.

## Rule by rule

| Rule | Stockfish 19 | Stardust 2.0.0 | Same? |
|---|---|---|---|
| Side in check | no extra depth | one more ply at every such node | **no** |
| Reverse futility (far above beta) | up to 18 plies left, only without a quiet remembered move | up to 7 | **no** |
| Razoring (far below alpha) | any depth, margin grows with its square | up to 3 plies left | partly |
| Null move | only at expected cut nodes; reduction starts at 7 plies; checked by a second search from depth 16 | anywhere above beta; starts near 5; no check | **no** |
| No remembered move | one ply less, not at expected all-nodes | one ply less everywhere | partly |
| ProbCut | yes, plus a cut from the stored score alone | yes; the stored-score version was tried (`tt-more`): −10.5 ± 11.8 | yes |
| Late quiet moves skipped by count | at any depth | up to 6 plies left | small |
| Futility, exchange and history pruning of quiet moves | by the depth left *after* the reduction | by the full depth, up to 4 to 6 plies | **no** |
| Captures | futility and exchange margins that use capture history | exchange margin only; futility tried (`cap-futility`): −3.0 ± 11.3 | partly |
| Late-move reductions | every move from the second, captures too, in 1/1024 plies, steered by several histories | quiet and losing moves from the third | partly |
| Reduced search beats alpha | searched deeper or shallower by how much | full depth; tried (`lmr-deeper`): −4.0 ± 10.4 | tried |
| Singular moves | up to 3 plies more, or 3 fewer when others also refute | up to 2 more, 1 fewer | **partly** |
| Several moves refute (multi-cut) | when the shallow search reaches beta itself | only when the lowered target reaches beta | **no** |
| Quiet move histories | from-to, pawn structure, near the root, moves 1 to 6 plies back | from-to, moves 1 and 2 plies back; more tried twice, no gain | partly |
| Quiescence | at most two ordinary captures a node | every capture that does not lose material | **no** |
| Score corrections | pawns, minor pieces, other pieces, two move pairs | pawns, other pieces, one move pair | mostly |

## Which differences shape the tree

Each switch alone, 60 positions, 700,000 positions a move. "Tree" is the work to finish the same depth (geometric mean, below 1 is less).

| Change | Tree | Depth |
|---|---:|---:|
| no check extension | ×0.63 ± 13% | +1.47 |
| late moves reduced one ply more | ×0.65 ± 12% | +1.45 |
| late moves reduced half a ply more | ×0.79 ± 11% | +0.65 |
| remembered, not singular move shortened by one / two more plies | ×0.81 / ×0.77 ± 8% | +0.60 / +0.75 |
| null move reduced about three plies more | ×0.80 ± 9% | +0.70 |
| multi-cut on the real bound | ×0.86 ± 8% | +0.52 |
| quiet moves judged by the depth after reduction | ×0.99 ± 12% | +0.02 |
| reverse futility up to 14 plies | ×0.96 ± 7% | +0.13 |
| at most two captures in quiescence | ×1.01 ± 9% | −0.07 |
| no reduction without a remembered move at all-nodes | ×1.28 ± 11% | −0.93 |

**A trap worth remembering:** pruning quiet moves by their reduced depth, with the wider reverse futility and null move, needed 74% fewer positions to reach depth 19 *in total* over 24 positions, and nothing in a typical one. One or two positions held most of the total. Compare trees with a mean of ratios, never a sum.

## The leaner tree

`trim-1` (bench 423351): no check extension, multi-cut on the real bound, not-singular remembered moves two plies shorter at expected cut nodes, null move reduced three plies more with a check by real moves from depth 14. `trim-2` (bench 306680) also reduces late moves by half a ply more.

| | 2.0.0 | `trim-1` | `trim-2` |
|---|---:|---:|---:|
| Mean depth at 1.2M positions (24 positions) | 19.0 | 22.5 | 23.4 |
| Work for each further ply | ×1.51 | ×1.36 | ×1.34 |

**Deeper is not yet stronger.** At 60,000 positions a move, earlier builds of the two combinations scored −11.6 ± 32.1 and −5.8 ± 36.0 Elo against 2.0.0 over 120 games each: no gain seen, and too few games to see a small one. At 400,000 positions a move, 150 games each: `trim-1` −4.6 ± 26.5, `trim-2` +13.9 ± 24.7. Still inconclusive, both ranges include zero. Matches at 60 s + 0.6 s decide.

**More rules on top of `trim-2`'s settings.** Six at once halved the tree again (×0.49, +3.2 plies) and lost 1–40 with 19 draws (−269 ± 83) at 200,000 positions a move. Each alone, 50 games at 25,000 positions a move (margins about ±60, so only the big losses mean anything): razoring −210, captures in quiescence by exchange margin −85, null move only at expected cut nodes −56, captures reduced by their history −42, futility raising the best score −7, quiet moves judged by the depth after reduction +42. The razoring result is a wrong setting, not a verdict on the idea: its margin was 1 × depth², about a hundred times too small. The +42 did not hold: over 300 games at 100,000 positions a move, judging quiet moves by the depth after reduction scored −27.9 ± 24.7 (+48 =180 −72), so it is dropped. The six together are also the clearest example here that a smaller tree is no evidence of strength.

**Reducing late moves still more helps.** On top of `trim-2`'s settings, another half ply (base 1.6 instead of 1.1; 0.6 in 2.0.0) scored +36.8 ± 20.5 at 100,000 positions a move and passed its SPRT after 218 games (+37 =167 −14). It is `trim-3` (bench 309446). It was the first of four variants tried in this batch, and a match that stops at a pass overstates its gain; 60 s + 0.6 s against 2.0.0 decides.

## What this says about method

- One idea at a time at 60 s + 0.6 s gives a margin of about ±10 Elo per 12-hour run. Most single search ideas are worth less than that, which is why so many here ended as "neutral". Test bundles of related changes, then take a bundle apart only if it wins.
- The 41 settings were fitted to the old tree. After a change of shape they need fitting again before the shape is judged finally.
- Small-budget results have not carried over to long games here before (`v3-r2-tuned`), so they only choose what to test next.
