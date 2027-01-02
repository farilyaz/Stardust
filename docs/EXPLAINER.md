# What we changed and what is new

Written on 3 January 2027, for anyone who knows chess but not engines. It covers the work since 1 January: a faster version 5, a better search in the main engine, a second engine written from scratch, and what we learned about the network's inputs. Numbers are from our own tests. "±" and brackets are 95% margins. An Elo lead of 20 means about 53 points out of 100.

## In short

| What | Result | Where |
|---|---|---|
| Version 5 computes the same answers faster | 3 to 8% faster on PCs | `main` |
| A new search, in two steps | +55, then another +18, at 10,000 positions a move; +38 and +24 at 40,000 | `main` |
| A second engine: everything except the network is new | level with `main` on day one; after the first tuning +17 (+10 to +25) at 60 ms a move; after the second +5 ± 7 at 250 ms a move | branch `fresh` |
| Its 68 search numbers tuned together, by games | +17, then another +26, at 10,000 positions a move, each against its own version before | branch `fresh` |
| What the clock should react to | changes of mind and falling scores, worth 34 ± 7; not the network's doubt | both |
| Which inputs version 5 uses, and what it misses | piece squares and material carry it; the simple facts we could think of would remove 1 to 2% of its error | below |

Gains measured at different speeds, or against different opponents, cannot be added up. Nothing here has been tested in long games yet, and the gap to Stockfish has not been measured again.

## How an engine thinks

An engine does two things. It **searches**: it tries moves, replies, and replies to those. And it **evaluates**: at the end of each line, something must say who stands better. In ours that is a neural network, version 5. The search visits hundreds of thousands of positions a second, so there are three ways to get stronger:

1. judge each position better (the network),
2. look at more positions in the same time (speed),
3. look at the *right* positions (pruning).

We kept the network fixed and questioned the other two.

## 1. Version 5 is faster

Of the numbers that version 5's first layer hands on, 88% are zero. Multiplying zeros changes nothing, so the engine now makes a list of the groups that are not zero and works through only those. The scores are exactly the same.

Sorting the neurons, so that those which are often active sit side by side, makes the empty stretches longer: in all, 7 to 9% faster on PCs. The sorted file exists here but is not published.

## 2. The new search in the main engine

A full search of even five moves each is impossible, so an engine must skip almost everything. Each skip is a bet. The new search places its bets differently:

- A late move normally gets a shallower look. Skips are now decided by **the depth the move would really get**, not by the depth on paper.
- Positions that are far better than needed are cut off **much further from the end**.
- **Cutoffs teach more**: a move that refuted something is tried earlier elsewhere.
- Positions that were once part of the best line are treated with more care.
- The engine remembers where the network was wrong and corrects for it, now with more weight.

## 3. The second engine

Why write one again? Over the months the main search collected rules made for older networks. To find out which of them deserve their place, we started from an empty file and kept only version 5. The ideas behind most of the rules are well known in chess programming (principal variation search, the null move, late move reductions, singular extensions). The code, the combination and the numbers are ours.

### The board knows who attacks what

Both engines use bitboards: one 64-bit number for each kind of piece, one bit for each square. We asked whether something else would be faster. It would hardly matter, since making moves is well under a tenth of the time, and the network's inputs need the same bitboards.

What can be better is *what is remembered*. Version 5 asks for every attack on the board, and so do captures, checks and exchanges. The new board works out each piece's attacks once and keeps them. A move renews only the pieces it touched: the one that moved, and those whose lines it opened or closed.

### Moves cost fewer changes

After a move the network is not computed again; only what changed is added or taken away. The new engine reads those changes off two boards that already know their attacks. On PCs this made the whole engine 6 to 7% faster than the main one at first. The numbers of the second tuning then led it to positions that cost more to judge, and the lead was gone: speed depends on where a search goes, too.

### One table instead of two

Engines remember positions they have seen. The main engine keeps search results in one table and the network's answers in another. The new one stores both together, five positions to a cache line, the piece of memory a processor fetches at once. So a known position costs one trip to memory.

### A search made of settings

Every number in the search can be changed without building the program again. That sounds dull, and it is what made the next step possible.

Two things differ from most engines:

- **The network's doubt takes part.** Version 5 gives a score and how wrong that score may be. Where it is unsure, margins are wider and late moves are searched deeper.
- **Move memory knows about danger.** Engines remember which quiet moves worked before. Ours keeps four memories: does the move leave a square the opponent attacks or not, and does it enter one or not? Moving a knight away from danger is a different act from moving the same knight out of boredom. This was worth **+16.5 (+6 to +27)**.

## 4. Tuning everything at once

Trying one number at a time would take thousands of games for each. Instead, **in every pair of games all numbers move a little, each up or down at random**. After tens of thousands of games, statistics show which way each one pulled. It is like changing every spice in a soup slightly, thousands of times, and asking the guests only whether they liked it.

| Round | Games | Total effect | What chance alone gives | The new numbers against those before |
|---|---:|---:|---:|---|
| 1, 10,000 positions a move | 18,000 | 208 | 68 ± 12 | **+16.8** (+10.5 to +23.1) |
| 2, 10,000 | 36,000 | 191 | 68 ± 12 | **+26.3** (+19.8 to +32.8); +17.2 (+9.0 to +25.4) at 40,000 |
| 3, 30,000, and 26 more numbers | 29,350 | 324 | 94 ± 14 | being played |

The result is always tested in separate games. **The gain shrinks with more time.** Against the main engine, the numbers of the second round are only +5 ± 7 ahead at 250 ms a move (1,440 games) and +6 ± 6 at 40,000 positions (3,194 games). Short searches teach what suits short searches, so the third round uses 30,000 positions. The biggest lesson: the numbers inherited from older networks did not suit version 5, and the strongest pull came from a rule of trust: when the score is high *and rising*, cut sooner.

The games run on **the Lab**, a small system that plays them on GitHub's free computers for public projects, about 1,600 games in a quarter of an hour for each job. It has cost nothing.

## 5. Using the clock

To test a clock fairly, no machine may run faster than another. So these games used a clock that counts positions instead of seconds.

- **Thinking longer when the best move changes or the score falls, and shorter otherwise, is worth 34 ± 7 Elo.** That is "more time in hard positions, less in easy ones", and it works.
- Thinking longer where the *network* is in doubt made it worse (−7 and −23). Doubt is useful inside the search, not on the clock.
- Starting another round of search only while less than 60% of the time is used was already right.

## 6. What did not work

| Idea | Elo |
|---|---:|
| Counting depth in fractions instead of whole moves | −9 ± 10 |
| Capture memory that knows if the piece is protected | −10 ± 8 |
| Believing a clearly winning capture without playing it | −11 and −15 |
| Keeping quiet moves off squares attacked by cheaper pieces | −15 ± 7 |
| One more move of search wherever the network is in doubt | −70 and worse |
| Corrections remembered by which pieces hang | nothing |

Each of these sounded sensible, which is why everything is tested by games.

## 7. Which inputs matter to the network

The network does not see a board. It sees 150,210 possible facts, of which about 64 are true at a time for each side: "my knight stands on f3 while my king is on g1", "my rook attacks that bishop", and so on. Two questions decide the next network: which facts does version 5 use, and which does it miss?

For this the new engine played 24,000 games against itself and wrote down 1.6 million quiet positions with the network's score, the result of a 5,000-position search, and how the game ended.

### What it uses

We hid one family of facts at a time, replacing it by its average, and measured how much worse the network predicted the search. 55,852 positions:

| Hidden | True at a time, each side | Error grows by |
|---|---:|---:|
| Pieces on squares | 18.9 | +2,299% |
| Material as a whole | 2.1 | +272% |
| Attacks and protection | 18.2 | +104% |
| Passed pawns | 0.8 | +73% |
| Pairs of pawns | 15.7 | +53% |
| Exchange verdicts (this piece is lost, this trade is even) | 0.9 | +15% |

Within the attacks, pairs *on pawns* matter most (+72%) and pairs on queens least (+5%); protecting a piece (+28% and +33%) counts for more than attacking one (+16% and +12%). Passed pawns give the most for their price: less than one fact at a time, which hardly ever changes.

**What this does not say:** how strong a network would be if it were *trained* without a family. It would learn to get by with the others. Only training shows that.

### What it misses

We then offered 13 groups of new facts and asked how much of version 5's remaining error a simple formula could remove with each, on games the formula had not seen:

| New fact | Of the error against the search | Of the error against the game's result |
|---|---:|---:|
| Moves since the last capture or pawn move | 0.32% | **1.64%** |
| The verdicts once more, as counts | 0.30% | 0.02% |
| Is there a winning capture? | 0.19% | 0.00% |
| Cheapest attacker of each empty square | 0.16% | **0.60%** |
| Who controls each empty square | 0.12% | 0.24% |
| Free squares of each piece | 0.11% | **0.35%** |
| Forks one move away | 0.11% | 0.01% |
| Safe checks | 0.10% | 0.17% |
| How passed pawns stand: blocked, free path, kings near | 0.08% | **0.30%** |
| Attacks around the king | 0.07% | 0.24% |
| Pins and pieces behind others | 0.04% | 0.01% |
| Weak and doubled pawns | 0.03% | 0.06% |
| A piece that guards two others | 0.01% | 0.00% |
| **All together** | **1.1%** | **2.0%** |

So version 5 already knows, in its own way, nearly everything a simple sum of these facts could tell it. A longer list of hand-made facts is unlikely to bring a jump. A network can combine facts in ways our simple formula cannot, so this is a hint, not a proof.

Three things stand out for the next network:

1. **It cannot see how long nothing has happened.** The engine fades scores by a fixed rule, and the games say that the rule is too gentle: after 20 to 39 quiet moves the best prediction of the result is about 0.4 of the network's score, against 0.8 right after a capture, while the rule only goes from 1 to 0.86. (These games ended once one side was clearly winning, which makes long quiet games look more drawn.) A stronger fading is going to be tested. For the next network, the count could be an input.
2. **Empty squares.** Version 5 sees attacks only on *pieces*. Who controls the empty ones, and with what, is the largest gap after that, and mobility, king safety and the path of passed pawns are all parts of it. This is the new representation most worth a trial training.
3. **Attacks on queens and rooks could be made cheaper.** They are little used, and attack inputs are more than half of what a move changes.

## 8. Answers to the big questions

| Question | Answer so far |
|---|---|
| Another board than bitboards? | No gain to be had there. Remembering attacks is the better idea |
| C or assembly instead of Rust? | A percent or two at most. The heavy loops already use the processor's vector instructions |
| Keep the neural network? | Yes for now: we have measured nothing that does better at this speed |
| More knowledge or more speed? | Both are being measured. Over 70% of the time goes to the network, so making it cheaper pays as much as making it wiser |
| Should the network learn more than the score? | It already learns its own doubt, and the search uses it. More outputs are planned as small trials |
| How should it be trained? | First small trials, then one long training: on Leela's evaluations, then on positions from games with rivals, then on its own searches |

## 9. What comes next

1. Finish the third tuning round and test the result against the main engine, also with longer thinking.
2. Test a stronger fading of scores when nothing happens.
3. Give the second engine what the main one still has over it: several threads, analysis of several moves, endgame tables, thinking on the opponent's time. Then it can replace the main one.
4. Measure the gap to Stockfish again.
5. Small trial trainings with the new inputs, before one long training.

The full record with all failures is in [EXPERIMENTS.md](EXPERIMENTS.md), the network's design in [NETWORK-5.md](NETWORK-5.md), the code on the [`fresh` branch](https://github.com/farilyaz/Stardust/tree/fresh/src/fresh).
