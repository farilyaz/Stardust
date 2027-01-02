# Our search next to Stockfish's

Written 2026-12-26 from a full reading of Stockfish 19's search (`search.cpp`, `movepick.cpp`, `history.h`) and from measurements on both engines. Ideas only: no code or tuned numbers are taken over.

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

## How often each rule is wrong

Measured 2026-12-26. Both engines were given counters that take a random sample of what each rule cuts and search it again at full depth, with the same window. A cut is *wrong* when that search disagrees with it. 60 positions, 600,000 positions a move, zero-window nodes only. Each engine is judged by its own search, so this shows how much risk a rule takes, not who is right about the position. The Stockfish build stays private; nothing from it is in this repository.

Share of cuts that were wrong, by plies left:

| Rule | Plies | 2.0.0 | `trim-3` | Stockfish 19 |
|---|---|---:|---:|---:|
| Late moves reduced | 4–6 | 0.4% | 0.5% | 2.1% |
| | 7–9 | 0.3% | 0.3% | 1.8% |
| | 10–16 | 0.2% | 0.2% | 0.8% |
| Reverse futility (far above beta) | 1–3 | 0.7% | 0.9% | 4.4% |
| | 4–6 | 0.1% | 0.3% | 1.1% |
| Futility of quiet moves | 1–3 | 0.0% | 0.0% | 1.0% |
| | 4–6 | 0.1% | 0.0% | 0.5% |
| Quiet moves skipped by count | 1–3 | 0.8% | 0.9% | 0.6% |
| | 7–9 | never fires | never fires | 0.0% |
| Null move | 7–9 | 0.4% | 1.4% | 0.4% |

- **Most of our rules are too careful, not wrong.** Stockfish accepts several times more mistakes on these cuts and buys depth with them. The exception is the null move in the trim branches, which went too far.
- **The skip-by-count rule is off above about four plies.** The tuned settings let 85 (not improving) or 170 (improving) searched moves pass at 8 plies left before it starts. They were learned from games of 6,000 positions a move, which hardly ever reach such nodes, so nothing held them in place.
- Making each rule bolder barely raised its error rate. With all of them (`nullr=1, lmr=200, fut=30, rfp=40, cntq=100` on top of the trim changes) the mean depth at 150,000 positions was 17.5 plies, against 12.9 for 2.0.0. Whether that is stronger is for games to say.

## The leaner tree

`trim-1` (bench 423351): no check extension, multi-cut on the real bound, not-singular remembered moves two plies shorter at expected cut nodes, null move reduced three plies more with a check by real moves from depth 14. `trim-2` (bench 306680) also reduces late moves by half a ply more.

| | 2.0.0 | `trim-1` | `trim-2` |
|---|---:|---:|---:|
| Mean depth at 1.2M positions (24 positions) | 19.0 | 22.5 | 23.4 |
| Work for each further ply | ×1.51 | ×1.36 | ×1.34 |

**Deeper is not yet stronger.** At 60,000 positions a move, earlier builds of the two combinations scored −11.6 ± 32.1 and −5.8 ± 36.0 Elo against 2.0.0 over 120 games each: no gain seen, and too few games to see a small one. At 400,000 positions a move, 150 games each: `trim-1` −4.6 ± 26.5, `trim-2` +13.9 ± 24.7. Still inconclusive, both ranges include zero. Matches at 60 s + 0.6 s decide.

**More rules on top of `trim-2`'s settings.** Six at once halved the tree again (×0.49, +3.2 plies) and lost 1–40 with 19 draws (−269 ± 83) at 200,000 positions a move. Each alone, 50 games at 25,000 positions a move (margins about ±60, so only the big losses mean anything): razoring −210, captures in quiescence by exchange margin −85, null move only at expected cut nodes −56, captures reduced by their history −42, futility raising the best score −7, quiet moves judged by the depth after reduction +42. The razoring result is a wrong setting, not a verdict on the idea: its margin was 1 × depth², about a hundred times too small. The +42 did not hold: over 300 games at 100,000 positions a move, judging quiet moves by the depth after reduction scored −27.9 (+48 =180 −72), so it is dropped. (Those games repeated, so the true margin is about ± 43, not ± 24.7: no gain seen, but no proven loss.) The six together are also the clearest example here that a smaller tree is no evidence of strength.

**Reducing late moves still more helps.** On top of `trim-2`'s settings, another half ply (base 1.6 instead of 1.1; 0.6 in 2.0.0) scored +36.8 at 100,000 positions a move over 218 games (+37 =167 −14). It passed its SPRT, but at most 100 of those games were different, so the true margin is about ± 30, not ± 20.5, and the pass does not count. It is `trim-3` (bench 309446). It was the first of four variants tried in this batch, and a match that stops at a pass overstates its gain; 60 s + 0.6 s against 2.0.0 decides.

## What this says about method

- One idea at a time at 60 s + 0.6 s gives a margin of about ±10 Elo per 12-hour run. Most single search ideas are worth less than that, which is why so many here ended as "neutral". Test bundles of related changes, then take a bundle apart only if it wins.
- The 41 settings were fitted to the old tree. After a change of shape they need fitting again before the shape is judged finally.
- Small-budget results have not carried over to long games here before (`v3-r2-tuned`), so they only choose what to test next.

## Work saved against moves kept

2026-12-27, no games. *Work* is positions searched to finish depth 15 (200 fixed positions, `tools/fixed.py`). *Moves* is the change in expected score per 1,000 moves picked at 100,000 positions a move, over 1,500 fixed positions, judged by a search ten times deeper (`tools/regret.py`).

| Change | Work | Depth at equal work | Moves |
|---|---:|---:|---:|
| Half the positions (for scale) | | −1.7 | −4.1 ± 1.6 |
| Lean tree (`chk:0;multi:1;neg:2;negcut:1;nullr:2`) | | +1.3 | −1.5 ± 2.1 |
| Penalty for moves tried first ×1.5 | −15% ± 5 | +0.3 | −1.2 ± 2.1 |
| Penalty ×2 | | +0.6 | −1.0 ± 1.8 |
| History near the root ×3 | −5% ± 6 | 0.0 | +0.3 ± 1.7 |
| Penalty ×1.5, near the root ×3, pawn history | | +0.5 | −0.9 ± 2.0 |

- **Extra depth from a smaller tree bought no better moves in any of these.** None is adopted.
- The test sees halved thinking clearly, and leans the same way as the long games on the lean tree. At 1,500 positions it cannot see changes worth less than about half of halved thinking.
- More kinds of history did not shrink the tree: plies 4 and 6 +2% ± 6, by pawns −4% ± 6, credit from the hash table +8% ± 5, five together +17% ± 6.
- Where positions go to depth 15 (30 positions, 7.7M searched): ordinary search 57%, full re-search after a reduction 22% (confirmed 64% of the time), singular checks 10%, null move 5% (works 44% of the time), ProbCut 4%, razoring 1%.
- Three suspected flaws, fixed as a trial, changed the tree by less than the margin (±6%): capture-only results replacing stored searches of 1 to 3 plies, the depth correction of a reduced move applied again in the singular check, and skipped captures left out of the returned bound.

## Positions needed for each depth, next to Stockfish

2026-12-27, `tools/ladder.py`: 80 fixed positions, one thread, 64 MB hash. Thousands of positions when each depth is finished (geometric mean), and the ratio to Stockfish 19. Margins are about ±15 to 19%. Depth is each engine's own count.

| Depth | Stockfish 19 | Before | New main search |
|---|---:|---:|---:|
| 10 | 8 | 30 (×3.73) | 15 (×1.84) |
| 12 | 22 | 74 (×3.41) | 33 (×1.50) |
| 14 | 59 | 162 (×2.75) | 67 (×1.15) |
| 16 | 155 | 322 (×2.08) | 135 (×0.87) |
| 18 | 346 | 629 (×1.82) | 254 (×0.73) |

28 December, with the whole v3 network and two more rules (one ply less after a null move that almost holds, and where the stored search is much shallower). Same positions and settings, margins ±13 to 19%:

| Depth | Stockfish 19 | Before the two rules | With them |
|---|---:|---:|---:|
| 10 | 8 | 15 (×1.85) | 12 (×1.54) |
| 12 | 22 | 36 (×1.64) | 29 (×1.31) |
| 14 | 59 | 73 (×1.24) | 56 (×0.95) |
| 16 | 155 | 136 (×0.88) | 99 (×0.64) |
| 18 | 346 | 235 (×0.68) | 175 (×0.51) |

Where the positions went before, at depth 12: quiet moves with 1 to 4 plies left 47%, moves out of check 13%, captures in quiescence 12%. The tuned settings let 2.6 times as many quiet moves through as the hand-written count.

Work to depth 14 of single rules on top of the early return and early repetition (100 positions): no check extension ×0.74 ± 11%; count of quiet moves ×0.4: 1.00; futility margin ×0.6: 1.04; reverse futility margin ×0.6: 0.96; razoring ×0.5: 0.98; exchange margin ×0.5: 1.05; history limit ×0.4: 1.01; capture margin ×0.33: 1.02; escapes from check limited: 1.00 to 1.04 (each ± 6 to 8%).

Moves at equal positions (100,000 a move, 1,500 positions, against the old tree; expected score per 1,000 moves):

| Version | Depth reached | Moves |
|---|---:|---:|
| Half the positions, for scale | | −4.1 ± 1.6 |
| Early return and early repetition | 13.0 | −0.2 ± 1.8 |
| The same, flat-line reduction, no check extension, remembered-move cuts | 14.3 | +0.5 ± 2.0 |
| **The same, bolder quiet-move rules: the new main search** | **15.0** | **−0.8 ± 2.0** |
| The same, bolder capture and check rules too | 15.0 | −3.9 ± 2.3 |

The capture and check rules saved nothing measurable (×0.84 against ×0.83 at depth 18) and are left out. **This test finds no gain in the moves from the extra depth**, only no clear loss.

Also measured, not used: reply look-ahead as an ordering term (×0.98 ± 4%), a bonus for safe checks (×1.00 ± 5%), history split by attacked squares (×0.94 ± 6%), a bonus for leaving attacked squares (×1.03 ± 6%), and credit from the change in score, which gave a smaller tree and lost its first games (40 games at about −50, 20 at −89 ± 58, 100,000 positions a move; stopped).

## Thirteen ideas from the second reading (28 December)

Our own versions of the ideas in section 8 of [COMPETITIVE-ANALYSIS.md](COMPETITIVE-ANALYSIS.md), on branch `search-lab-2` (option `Try`). Work to depth 15 against main, 200 positions; below 1 is less.

| Idea | Work |
|---|---:|
| One ply less after a null move within 30 / 80 centipawns of beta | ×0.91 ± 5% / **×0.85 ± 5%** |
| One ply less where the stored search is 4 plies shallower | ×0.98 ± 5% |
| Stored results must fit the kind of node | ×1.08 ± 5% |
| First move reduced at expected cut nodes without a remembered move | ×0.99 ± 5% |
| ProbCut shallower the more the capture wins | ×1.02 ± 5% |
| No null move when a stored result says it fails | ×1.00 |
| Razoring at any depth, two settings | ×1.01, ×0.97 ± 5% |
| A rising score counts only if nothing hangs | ×1.06 ± 5% |
| A stored score one ply short counts if far beyond the bound, two settings | ×1.03, ×1.00 |
| Captures in quiescence must win back what is missing | ×1.02 |
| A refutation by several moves teaches the corrections | ×1.02 |

At depth 17 (120 positions) the null-move rule at 80 centipawns needs ×0.75 ± 7%, and ×0.74 ± 7% together with the stored-search rule.

Moves at 100,000 positions a move, 8,000 positions, judged at 1,000,000 (network before the fix of 28 December):

| Version | Depth reached | Moves |
|---|---:|---:|
| Main before | 14.86 | |
| Null move within 40 | 15.33 | +0.29 ± 0.91 |
| Within 80 | 15.50 | −0.16 ± 0.91 |
| Within 150 | 15.62 | −0.35 ± 0.87 |
| Within 80, stored results must fit | 15.51 | +0.06 ± 0.91 |
| **Within 80, stored search 4 plies shallower: now in main** | **15.78** | **+0.17 ± 0.92** |

None picks measurably better or worse moves. The last one was chosen because it gets deepest.

## Deeper than Stockfish, but not better moves (28 December)

Time to depth 18 on an M2 (80 positions, one thread, 64 MB hash, engines taking turns, best of three): Stockfish 19 55.0 s (587k positions a second), main before the two rules 10.0 s, with them 6.8 s (2,456k a second). Not yet repeated on a PC processor.

The moves say something else. 1,000 positions; the change in expected score per 1,000 moves against our main search at 100,000 positions a move (about 0.04 s), judged by each engine's own deeper search, because each judge leans towards its own engine:

| Who picks the move | Depth it reports | Our judge (3,000,000) | Stockfish as judge (1,000,000) |
|---|---:|---:|---:|
| Our main search before the two rules, 100,000 | 14.9 | −1.3 ± 2.9 | −1.9 ± 2.9 |
| Stockfish 19, 100,000 | 15.7 | **+5.7 ± 3.8** | **+12.5 ± 3.4** |
| Stockfish 19, 25,000 (about equal time) | 12.9 | +2.2 ± 3.8 | **+6.6 ± 3.7** |

At equal positions Stockfish picks better moves by both judges. At equal time it is ahead by its own judge and not clearly by ours. **So the reported depth is not a measure of who searches better**, and being ahead in it is not being ahead of Stockfish. This does not yet say how much is the search and how much the network. Stockfish is used here to compare only, never to tune.

### Search or network? Mostly the network

A private copy of Stockfish 19 was given **our** network in place of its own, so that both searches see the same evaluation (our scores ×4.9 to match its units; its complexity and material scaling left out). Measuring only: nothing from it is in this repository. Same 1,000 positions, against our main search at the same number of positions:

| Positions a move | Judge | Stockfish's search, our network | Stockfish's search, its own network |
|---|---|---:|---:|
| 6,000 | ours | +7.6 ± 5.3 | +14.9 ± 6.0 |
| 6,000 | Stockfish | +9.4 ± 6.1 | +19.1 ± 6.4 |
| 25,000 | ours | +2.4 ± 4.0 | +10.4 ± 4.6 |
| 25,000 | Stockfish | +2.5 ± 4.2 | +14.4 ± 4.6 |
| 100,000 | ours | +1.5 ± 3.7 | +6.3 ± 3.8 |
| 100,000 | Stockfish | +3.3 ± 3.6 | +11.4 ± 3.5 |

The last column is the same private build with its own network; the ordinary Stockfish scores about the same. **With the same network, Stockfish's search is clearly better than ours only at 6,000 positions a move**; from 25,000 no difference is seen, though one of up to about 6 is not excluded. Most of the distance comes from the network. Its search is tuned to its own network, so ours may be flattered here.

**Correction (28 December, afternoon).** The private build in this table still contained our counting code from "How often each rule is wrong", which now and then searches a pruned move to see whether pruning it was wrong. Those searches came out of Stockfish's budget: about 13% of it, measured at 25,000 positions a move. So the table is unfair to Stockfish, in both of its columns, and "no difference is seen" from 25,000 is not established.

The same build on 8,000 positions at 25,000 a move, our judge at 1,000,000, against main with the skipped-answers fix: +0.16 ± 1.28. This has the same fault and is no proof of a level search either. A build without the counting code is made; its comparison was stopped before any result and is still to be done.

The evaluations alone, without search, on the 946 positions not in check: Stockfish's predicts even our own 400,000-position search better than ours does (error 0.115 against 0.149 in expected score). In positions whose best move is quiet the distance is small (0.095 against 0.107); it is widest where something can be taken.

### Skipped answers to threats (in main since 28 December)

With few plies left, quiet moves were skipped by count before anything had been found that holds the position, so an attacked queen was "lost" because no retreat was tried. In 211 of 1,000 positions the score at depth 2 was more than 150 centipawns off (Stockfish: 124), and the moves at depth 4 were no better than at depth 1. The remedy: skip only once a move scores within 50 centipawns of the evaluation, order retreats of attacked pieces first, and never report less than the evaluation because of skipped moves. Score error against our 400,000-position search, ×1000: 184 → 93 at 1,000 positions, 99 → 73 at 6,000, 66 → 57 at 25,000; depth 18 for ×0.89 ± 9% of the positions. The moves gain less: +4.5 ± 5.3 at 6,000, +2.1 ± 4.0 at 25,000, +0.1 ± 3.1 at 100,000 (our judge).

The check on 8,000 positions, 100,000 positions a move unless noted, gain in expected score per 1,000 moves:

| Version | Against | Gain |
|---|---|---|
| All three remedies | main | +0.31 ± 0.87 |
| Skip only once a move scores within 50 centipawns, nothing else | main | +0.71 ± 0.86 |
| All three, within 1 centipawn | main | −0.22 ± 0.89 |
| All three, both at 25,000 | main | **+2.01 ± 1.14** |
| All three within 1 centipawn, both at 25,000 | main | +2.32 ± 1.13 |

So it helps where positions are few and changes nothing measurable where they are many. Merged with all three remedies, as decided before the check.

### Which search is better? Theirs, by games (28 December)

Two matches where both engines use the same network, one thread, 25,000 positions a move, 100 games each. Only the search differs, except that our search also uses a doubt value that Stockfish's network does not give, so it was fixed in the first match. Stockfish is used here to compare only; nothing from it is in this repository.

| Network both sides use | Our search | Elo |
|---|---:|---:|
| Stockfish 19's | +14 =37 −49 | −127 ± 40 |
| Ours (v3) | +11 =35 −54 | −160 ± 49 |

So the search is a large part of the gap, and Stockfish's does not need its own network to show it. This corrects the section "Mostly the network" above, which judged picked moves by a deeper search of our own: a judge that searches as we do may not see what we miss.

### A new search tuned to v5 (branch `search-5`, ended)

Moves are skipped by the depth they would really get, reductions apply from the second move and to captures, and the move history also knows the pawn structure and older moves. With hand-set numbers it is level with the present search on v5: +65 =63 −64 (+2 ± 31, 25,000 positions a move; one side failed to answer in game 193, cause not found). 35 settings were being tuned together by games (`kaggle/spsa.py` on that branch) when the work ended.

Four more ideas on top of it, 400 games on v5 after 4.3 billion positions: +134 =143 −123, **+9.6 ± 21.6**, not proven. The ideas: a stored result that ends a node also teaches the move order; the score correction looks at the opponent's last two moves; quiescence stands on stored scores; and it stops at the first quiet answer to a check that holds. They and four others were then tested at once: in each pair of games one side had a random half switched on, the other side the rest. After 1,032 games **none is proven** (25,000 positions a move, ± 13 each):

| Idea | Elo |
|---|---:|
| Score correction from the opponent's last two moves | +7 |
| All score corrections weighted 1.4 times | +7 |
| Less reduction where the stored score is exact | +4 |
| Quiescence stands on stored scores | +3 |
| A stored result that ends a node teaches the move order | +1 |
| Smaller margin for captures that win too little | +1 |
| Quiescence stops at the first quiet answer to a check that holds | −11, dropped |
| Passing the turn searched one ply less deep | −13, dropped |

Two of the matches ended because an engine did not answer in time: once before any search, once during a game. The two games it could have been were replayed and finished normally, so the computer had probably stalled; not certain.

Such small changes do not explain a gap of more than 100 Elo to Stockfish's search. Eight differences of structure were built next (less reduction for positions once on the main line, passing only where a cutoff is expected, one ply more in check, and others; all off by default), but their test was stopped after a quarter of an hour, without a result.

**Work on the search ended on 28 December, 21:45 IST, by the author's decision:** the present search stays with v5. The new search is not shown to be better, so nothing of it is in main. Branch `search-5` keeps it, with its settings and the tuner. Three free tuning runs on Kaggle may still finish; their result is not used.

**Speed.** Quiescence worked out v5's doubt value and dropped it, so 9% of evaluations were done twice. Kept now: the same searches (40 of 40), 3.6% fewer instructions on an M2 at 300,000 positions a search, but no gain on a PC (0.975 and 0.993 times the speed, within its noise). A store of past evaluations four times larger was 4% faster at 4 million positions on the M2 and slower in short searches; left as it is.

**Clock.** In 100 games at 2 min + 1 s against ten rated engines, Stardust spent its time much like its opponents and had 31 seconds left at the end against their 25. Little is to be won there.

The test of whether our own deeper search is a fair judge of picked moves used v3's network and was stopped unfinished when work moved to v5 alone. Until it is repeated on v5, search changes are judged by games.

## Speeding up the network update (28 December, no gain)

Bringing the network's first layer up to date takes about 36% of all time, more than any other part. It is already done only when a score is needed, 0.60 times a position in the benchmark (140,000 updates for 233,825 positions). Measured on an M2:

| Question | Answer |
|---|---|
| What does one update cost? | About 220 cycles a side alone, about 420 inside a search. The difference is probably moving about 6 KB of weights a side through the cache |
| Does loading the second side's weights early help? | No: 1,828 to 1,852 cycles a position against 1,800 to 1,822, with the same moves |
| Could weights be stored in one byte, with a list of the few that do not fit? | No: 17% do not fit, about 175 of the 1,024 in a row |

What is left is needing fewer updates (fewer positions, or fewer scores a position) or a network trained for one-byte weights. Speed here now depends on the network's design, not on the loop.

## A new search for v5 (2 January 2027, in main)

**The gap.** With Stockfish 19's network on both sides, 10,000 positions a move, main's search before today scored +5 =26 −25 against Stockfish's: **−130 ± 63** Elo in 56 games. The two matches of 28 December gave −127 and −160 with v3's search. The new search has not played this match yet. The private build is used to compare only.

**Where our trees went wrong.** `stardust audit` takes a random sample of every rule's cuts and searches them again at full depth in an empty table, with that node's rules off (480 searches of 60,000 positions, v5, the rebuilt search of branch `search-5`):

- Far above beta, 1 to 3 plies left: wrong in 0.2% of checks; futility of quiet moves: none wrong in about 27,000. Stockfish accepted 4.4% and 1.0% in our audit of 26 December, which was built a little differently.
- Where nothing worked, 25 moves were still searched at depth 8 and 30 at depth 11.
- The first move made 75 to 85% of the cutoffs at 1 to 4 plies, above 90% from depth 6.
- Nodes shortened by one or more plies were not clearly more often wrong than ordinary ones (about 7 to 14% for both from 4 plies up, which is also how much two searches of the same position differ). So the rules that shorten a whole node are not the fault.
- Learning faster from shallow cutoffs did not improve the order of moves. Recent good moves as a bonus instead of a rule did: 80.2% to about 82.7%.

**Many switches at once.** In every pair of games each rule goes at random to one side, to the other or to neither, so all are measured by the same games (`stardust mix`, about 2,400 games an hour on one core). Round one, 38 switches, 1,120 games: the history of moves four plies back costs 29 ± 19 Elo, rewarding the move before a failure 25 ± 19, and stopping at the first quiet answer to a check 40 ± 19. Round two, 37 switches in bold steps, 1,828 games: **nothing stands out**; the squared effects add up to 38 where chance gives 38 ± 9.

**The bundle.** Ten of the changes that leaned upwards, together, against the search before: +55 (+38 to +74) in 518 games. The match was planned for 1,200 games and ended early, with the lead six times its error. None of the ten is proven alone.

**Against Stockfish's search again.** The new search, first step, with Stockfish 19's network on both sides at 10,000 positions a move: +17 =108 −75 in 200 games, **−104 ± 30** Elo. The older search's −130 ± 63 came from 56 games, so how much of the gap has closed is not known.

**Round three and the second bundle.** 33 more switches on top of the first bundle, 2,414 games. Clearly good: cutting further from the end (far_reach 10) +18 ± 13 and counting a position already above beta as improving (better) +16 ± 13. Clearly bad: the history of moves in futility −23 ± 13, shorter memory of history −21 ± 13, learning still faster −20 ± 13. With 33 switches one or two would cross the line by luck. The nine settings that leaned upwards, together, against the first bundle: **+17.7 (+4.5 to +31.0)** in 1,000 new games, now the default. None is proven alone.

**What one position costs** (v5, Apple M2, 5,700 cycles a position): adding changed rows 31%, the output layers 26%, finding which rows changed 15%, everything else about a quarter, of which making moves and finding them only a few percent. Of 100 positions entered, 52 ask the network and 64 bring its inputs up to date. Not clearing a 6 KB buffer before each output, which the profiler put at 4%, changed nothing (x1.001 cycles).

Plans and results: [records/2027-01-02-search](records/2027-01-02-search).
