# Why Stardust loses

A study of 150 finished games from December 2026: 80 against full-strength Stockfish 18 and 19, and 70 against Stockfish 19 limited to 3190. Fifty of the full-strength games were played by an older version (`e08a2411`); all the re-thinking below was done by 2.0.0 (`ce704547`).

**How.** Stockfish 19 scored every position with 1 million positions of search, as an expected score (win 1, draw 0.5, loss 0). A move's cost is the expected score it gave away. A move that seemed to cost 0.03 or more was checked again with 4 million; the 360 that still cost 0.04 or more are called costly. Stardust then thought about each of those again, up to 16 million positions. Stockfish's scores are used here to understand losses only, never to train or tune.

## In short

1. **We lose by a few larger mistakes, not by a slow leak.** Against full strength, moves costing 0.06 or more account for about 0.42 of the 0.48 points a game that our moves give away.
2. **Most of these mistakes survive a longer think.** With 16 times the search, from 125,000 to 2 million positions, the share of costly moves put right only goes from 25% to 35%. At 16 million it is 57%.
3. **Our score of a position hardly gets closer to Stockfish's with search.** Average gap 0.056 in expected score after one ply, 0.054 after 200,000 positions. That points at the evaluation (the network) as the largest single problem.
4. **Black suffers more because it starts worse and errs more often:** 2.4 costly moves a game, against 1.5 as White.

## Where the points go

Average a game, from the scores of Stockfish 19.

| | Games | Points | Score at the start | Our moves | Their moves |
|---|---:|---:|---:|---:|---:|
| Full strength | 80 | 0.125 | 0.500 | −0.478 | +0.098 |
| as White | 40 | 0.225 | 0.541 | −0.447 | +0.120 |
| as Black | 40 | 0.025 | 0.459 | −0.508 | +0.077 |
| Limited to 3190 | 70 | 0.643 | 0.500 | −0.621 | +0.757 |

Our moves against full strength, by what they cost:

| Cost of the move | Points a game |
|---|---:|
| below 0.01 (some gain) | +0.045 |
| 0.01 to 0.03 | −0.056 |
| 0.03 to 0.06 | −0.050 |
| 0.06 to 0.12 | −0.076 |
| above 0.12 | −0.341 |

**When.** Of the 155 costly moves against full strength, 122 came between moves 10 and 39. Only 18 came before move 10. 144 of the 155 were quiet moves.

## Search or judgement?

Share of costly moves put right (a move costing under 0.02) when Stardust thinks again, against full strength:

| Positions searched | 125k | 500k | 2M | 8M | 16M |
|---|---:|---:|---:|---:|---:|
| All 155 | 25% | 23% | 35% | 52% | 57% |
| As White (58) | 26% | 22% | 45% | 62% | 66% |
| As Black (97) | 25% | 24% | 29% | 46% | 52% |

So a bit over half can be reached by searching far more, and a bit under half can't, even at 16 million. These moves were picked because we got them wrong once, so some of the share put right is only the luck of a second try.

**A possible search fault, not yet proven.** In 187 of the 360 costly positions, Stardust scores the better move at least 5 centipawns higher when each move is searched alone with 2 million positions; in 76 it scores the mistake higher. In 66 of the 187 the normal search is still wrong at 16 million. That would fit good quiet moves being reduced so far that the search never sees their point. But the positions were chosen for being wrong, which favours any second look. A test on positions not chosen that way is under way; until then this is a suspicion.

## What we misjudge

Our score after 200,000 positions was turned into an expected score by one fitted curve and compared with Stockfish's, over 13,099 positions.

| Kind of position | Average gap | Leaning |
|---|---:|---|
| All | 0.054 | none |
| Four or more blocked pawn pairs (56 positions) | 0.127 | too hopeful by 0.049 |
| We have more passed pawns | 0.071 | none |
| Our pieces much more active | 0.065 | too gloomy by 0.024 |
| Their pieces much more active | 0.058 | too hopeful by 0.022 |
| Uneven pieces (bishop for knight, rook for two pieces) | 0.066 | none |
| Our king attacked by two pieces | 0.054 | none |

- Blocked positions and passed pawns are judged worst. The blocked group is small.
- Part of the leaning on piece activity is only the curve: scores that are noisy get pulled to the middle.
- With our own score held equal, Stockfish rates White slightly higher than we do, by about 0.013 for either colour. Small, but it goes the wrong way for us as Black: we think we are a little better than we are.
- King safety does not stand out, though several losses look like king attacks.

## Examples from the long games

Expected score for us, before and after the move, by Stockfish 19 with 4 million positions.

| Game | Our move | Better | Score | With 16M positions |
|---|---|---|---|---|
| 180+1.8, White | 23. Rhf1 | Bc4 | 0.45 → 0.17 | plays the mistake again |
| 180+1.8, Black | 23... Nc5 | Nb6 | 0.23 → 0.02 | plays the mistake again |
| 180+1.8, Black | 40... Rd8 | Kg6 | 0.40 → 0.15 | finds Kg6 |
| 180+1.8, Black | 15... a4 | Nc5 | 0.44 → 0.28 | a third move, costing 0.07 |

- 23. Rhf1: `1r4k1/2qrnppp/3p4/4p3/1p1nPP1P/p2BN3/PPP2QP1/1K1R3R w - - 0 23`
- 23... Nc5: `r4rk1/q2n1pp1/P3p2p/3pP2P/5P2/7R/P2Q2P1/2R1KB2 b - - 0 23`
- 40... Rd8: `8/p3qkp1/2prp3/P2n1pP1/2RP3Q/r6P/4NP2/1R5K b - - 2 40`
- 15... a4: `r2q1rk1/1p1nppbp/3pb1p1/pP6/2P1P3/2N1B3/P1Q1BPPP/2R2RK1 b - - 0 15`

## What to do, in order of expected gain

The order is a judgement from the numbers above, not a measurement. Each has the test that decides it.

1. **A better network.** It is the only cure for the mistakes that depth doesn't repair, and it helps every other part of the engine. *Test:* the longer-trained Basic network against main at 60 s + 0.6 s, then Doubletake and Mentor the same way.
2. **A leaner search.** Stockfish gets about three plies deeper for the same work, and more search does repair a good share of the mistakes. *Test:* `trim-1`, `trim-2` and `trim-3` against main at 60 s + 0.6 s ([SEARCH.md](SEARCH.md)).
3. **Teach the network the positions it gets wrong.** Give more training weight to positions where our own deep search disagrees with our own quick score, blocked positions and passed pawns among them. No outside scores needed. *Test:* two networks trained equally long, one with the extra weight, then games.
4. **More time where it matters.** Most costly moves come between moves 10 and 39. *Test:* a clock that spends more there against main at 60 s + 0.6 s.
5. **Reduce good quiet moves less**, if the control test confirms that the search hides them.

A special plan for Black is not on the list: Black's losses have the same causes, from a worse start.

## Limits of this study

- Stockfish is the judge and also the opponent. Where both misjudge a position, it does not show here.
- Most of the games were fast (20 s + 0.2 s); only 10 full-strength games in the set were longer.
- Expected scores from 1 million positions are noisy. Costs under about 0.03 for a single move mean little; their averages are safer.
