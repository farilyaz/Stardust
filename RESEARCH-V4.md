# Version 4: the research, and what we will build

Started 26 December 2026. This is the working document for the next network and search. It says what other people have found, with sources, what we measured ourselves, and what is still a guess. Earlier surveys are in [LEARNINGS.md](LEARNINGS.md); what our own 87 branches taught us is in [BRANCHES.md](BRANCHES.md).

## The idea in one paragraph

Every engine at the top runs one network that does the same work at every position. But a position has parts that change at very different speeds. In our own search, the pawns and kings of the position being evaluated have usually been seen moments before; only the pieces around them differ. So v4 has **two networks on two clocks**. A slow, larger one (the *Tide*) reads only the pawns and kings, and its answers are kept in a small table. It does not give a score. It **writes the settings of the fast network** (the *Wave*), which runs at every position: how strongly each first-layer signal counts, part of the weights of the hidden layers, and a table that says which quiet moves suit this structure. The fast network can then be small, because it is always already specialised for the structure on the board.

## What we measured: how often the slow part has been seen before

Our search at depth 18 on the six bench positions: 9.7 million nodes, 7.0 million network evaluations. The table is direct-mapped and starts empty.

| What the table is keyed by | 1,024 entries | 8,192 entries | 65,536 entries |
|---|---|---|---|
| Pawns | 10.6% missing | 6.8% | 4.4% |
| **Pawns and kings** | 21.2% | **15.5%** | 10.8% |
| Pawns, kings, number of each piece | 40.5% | 33.7% | 27.0% |
| Pawns, kings, rooks, queens | 64.2% | 58.9% | 52.8% |
| Kings and number of each piece | 6.6% | 2.9% | 1.4% |
| All of one side's pieces | 46.3% | 38.4% | 30.0% |

A network keyed by pawns and kings runs at about one evaluation in six. If it takes 1,000 ns, it adds about 155 ns to each evaluation; at 500 ns, 78 ns. Our plain network takes 107 ns on the same machine, and the two-hidden-layer one 260 ns. So the slow network must stay under about 500 ns, and the fast one must get cheaper to pay for it.

### The first version was too slow, and what changed

The engine can now run such a network (`SDNNUE08`), and `scripts/tide_check.py` shows that trainer and engine agree to within 0.7 centipawns on 1,000 positions. To measure only the cost, a slow network that changes nothing was added to a two-hidden-layer network: the tree stays the same, node for node. 300,000 nodes a position, Apple M2 with other programs running, so the figures are good to about 10%.

| Slow network | Middlegame 1 | Middlegame 2 | Pawn endgame |
|---|---:|---:|---:|
| none | 1.26M nodes/s | 1.14M | 1.59M |
| first version: reads pawns and kings, writes factors and all of L3's weights | 0.26M | 0.21M | 0.27M |
| second: reads **pawns only**, writes factors and 96 scales | 0.81M | 0.77M | 1.28M |
| second, scales only | 1.02M | 0.93M | 1.40M |

The first version was hopeless for two reasons. In short searches 30 to 38% of the lookups missed, twice the figure in the table above, which came from long searches and a larger table. And writing 1,056 weights cost more than everything else together. So the slow network now reads the pawns alone (the fast network's first layer already knows its own king's square), and writes a factor for each of L2's 32 outputs and L3's 32 sums, plus 32 shifts. That still costs about a third of the speed in the middlegame. Factors stored and added as whole numbers should remove most of it; that work waits until training shows what the slow network is worth.

## What others have found that bears on it

| Finding | Source | What we take from it |
|---|---|---|
| Stockfish's network is 1024 → 32 → 32 → 1, with 131,952 inputs and 192 output stacks. Going from 8 stacks to 192, and choosing the input block by the heavy pieces left, both gained | [Stockfish ff7cee4](https://github.com/official-stockfish/Stockfish/commit/ff7cee4244ec96ea488c402669e3674c0574dce6), [2664727](https://github.com/official-stockfish/Stockfish/commit/2664727) | Specialising the network to the position pays. They do it by keeping many copies and choosing one; we want to **write** the right one |
| Triumviratus gives each side a first layer chosen by the material it faces (8 copies), and reports being level with Stockfish 19 at 60+0.6 (+0.3 ± 3.3, its own test). It also adds a cached pawn-king network, used only in near-pawn endgames | [releases](https://github.com/Tors3/Triumviratus/releases) | Same direction, again by a fixed rule. One person's engine can reach the top |
| Thrawn's network (December 2026) has a pawn encoder, 101 → 64 → 384, kept in a table, whose output is **added** inside one half of the pairwise product. 20% of lookups missed after a hash fix | [pull request 31](https://github.com/feftywacky/thrawn/pull/31) | The closest relative of our idea, and it works in a strong engine. No measurement of the encoder alone is given. Ours multiplies, is larger, and also writes weights and move tables |
| Winter kept a small pawn network's output in a table in 2020 | [TalkChess](https://talkchess.com/viewtopic.php?t=74531) | Caching itself is old. We must not claim it |
| FiLM: one network steering another by scaling and shifting its signals. Without scaling 95.9%, without shifting 96.9%, both 97.4%. Replacing the learned scales by their average cost 65 points; the shifts, 1 point | [arXiv 1709.07871](https://arxiv.org/abs/1709.07871) | **Multiply, don't add**; start at "no change"; don't squash the factor into 0 to 1 |
| Rapfi (Gomoku champion): a big network turned into a lookup table, and a policy layer whose weights the network itself writes. Without written weights: −145, −113, −88 Elo in tree search, −8 to −61 in alpha-beta | [arXiv 2503.13178](https://arxiv.org/abs/2503.13178) | Written weights are proven in a CPU game engine |
| Clockwork networks compute slowly changing layers seldom | [arXiv 1608.03609](https://arxiv.org/abs/1608.03609) | The general principle, from video |
| KataGo's training gained 1.65 times in efficiency from extra targets, and more from a policy target that names likely moves | [arXiv 1902.10565](https://arxiv.org/abs/1902.10565) | The move table is also an extra lesson for the slow network |
| Wider first layers need far more data and stop paying in long games: 3072 wide −32.6 at long time, 2560 wide −0.2 | [Viridithas notes](https://github.com/cosmobobak/viridithas/blob/master/notes/networkhistory.txt) | Do not go wider than 1024 |
| Logic-gate networks answer in a few ns, but reach only 62% on CIFAR-10 with 5 million gates, and their speed is reported with 64 inputs packed together | [arXiv 2210.08277](https://arxiv.org/abs/2210.08277) | Not for one position at a time |

We found no engine that writes hidden-layer weights or a move-ordering table from a cached network. That is absence from a search of a few hours, not proof that nobody has.

## Search

[SEARCH.md](SEARCH.md) compares our search with Stockfish's rule by rule, and [BRANCHES.md](BRANCHES.md) shows that about thirty separate search rules gave us almost nothing. So v4 does not collect more rules. It changes what the rules are told.

**What others found, December 2026**

| Finding | Source | What we take from it |
|---|---|---|
| StormBreaker scales its pruning margins by expected error: +25.6 ± 9.9 with an estimate from the correction tables, then +21.3 ± 9.2 more with a trained output. Scaling late-move reductions the same way lost (−29.9 ± 29.6, 256 games). Its own tests at 8 s + 0.08 s, not confirmed in longer games | [StormBreaker](https://github.com/Stermere/StormBreakerEngine) | Independent support for our uncertainty output in margins. Leave it out of reductions |
| Stockfish learns more from surprises: when the evaluation missed the best move, move histories count one ply more. Passed at short and long time | [cc5e425](https://github.com/official-stockfish/Stockfish/commit/cc5e425) | Worth testing. StormBreaker's version of surprise weighting did not gain (−1.4 ± 11.9) |
| Stockfish splits capture history by whether the target square is defended, and the pawn correction by whether queens are on. Both passed | [eb0403f](https://github.com/official-stockfish/Stockfish/commit/eb0403f), [7f531dc](https://github.com/official-stockfish/Stockfish/commit/7f531dc) | The second fits our idea: what a pawn structure is worth depends on what else is there |
| Each of these needed 100,000 to 450,000 games to show | same commits | We cannot find gains of this size one at a time. Only larger changes are worth our testing time |
| No engine we found reports a measured gain from a learned move-ordering network inside alpha-beta | search of 27 December | Open ground, and a risk |

**What v4's search will do differently**

1. **Moves ordered by the pawn structure from the first node.** Today the move histories start empty and learn during the search. The slow network writes a table of 768 numbers (piece and from-square, piece and to-square) as a starting opinion. Reading it costs two additions a move. Training reports how often the table's first quiet move is the one that was played.
2. **Margins set from measured mistakes.** We already have counters that search a random sample of what each rule cut, at full depth. They showed that most of our rules are too careful: 0.2 to 0.5% wrong, where Stockfish accepts 0.8 to 2.1%. Instead of guessing each of the 41 settings, set each margin, as a multiple of the network's own expected error, so that every rule makes the same share of mistakes for the work it saves. The rules stay written by hand; the numbers come from measurement. One setting, the accepted risk, is then tuned with games.
3. **Refit after every new network.** Our clearest lesson: a new network with a different score scale loses until the margins fit it. With point 2 this becomes one measuring run instead of a long tuning.

None of the three has been shown to gain yet.

### Measured: the expected error should set the margin, not the depth

`stardust margins` takes positions, plays up to three random moves on each (a search is full of such positions), and compares the static score with searches of 1 to 10 plies. 8,414 positions, the plain network trained on the rented machine. The table shows the margin that would have been wrong in 2% of them: how far the search's score fell below the static one.

| The network's own expected error | 1 ply | 3 plies | 5 plies | 7 plies | 10 plies |
|---|---:|---:|---:|---:|---:|
| 0–14 (surest fifth) | 15 | 27 | 34 | 33 | 34 |
| 15–26 | 28 | 57 | 66 | 67 | 71 |
| 27–43 | 43 | 83 | 93 | 96 | 113 |
| 44–83 | 85 | 121 | 140 | 176 | 202 |
| 84–400 (least sure fifth) | 152 | 240 | 268 | 293 | 414 |

From the surest to the least sure fifth the safe margin grows 12 times at 10 plies. From 3 to 10 plies it grows by a fifth to two thirds. Our rule for positions far above the target (and, as far as we have read, everyone's) does the reverse: it grows in proportion to the depth, with the expected error as a small extra. The rank correlation between expected and real error rises from 0.43 at 1 ply to 0.51 at 10, against 0.35 and 0.44 for simply using the size of the score.

The opposite direction, a search ending far *above* the static score, does not fit such a line: the random moves leave pieces hanging, and winning them dominates. So this measurement supports a new margin for one rule only.

The new margin is `k × (10 + error × (1.2 + 0.17 × depth))`, behind weights that are off by default.

**In games it lost.** 300 games each at 40,000 positions a move, same network: with the rule reaching deeper −49.0 ± 26.1 and −52.5 ± 23.7 (`k` = 1 and 0.7), at its old reach −17.4 ± 22.5. For quiet moves, where the measurement did not support it, +6.9 ± 22.3.

The measurement is right, and the conclusion drawn from it was not. It took the same share of mistakes, 2%, at every depth, but a wrong cut with ten plies left throws away much more than one with two plies left, and our present rule is wrong in only 0.1 to 0.7% of its cuts. The growth with depth in everyone's margins is the price of a mistake, not the size of the error. The next form keeps it and lets the expected error **scale** the whole margin.

**That form lost too, but the test was not clean.** 400 games each at 40,000 positions a move: margin × (error / 45)^0.5 scored −24.4 ± 16.1, and with power 1 −38.4 ± 20.3. The usual (median) expected error is 36, not 45, so on a typical position the margins were also 12 to 22% smaller (at 2 to 7 plies). The games cannot say which of the two lost. They are being replayed with the typical size matched. A third setting, meant to reach deeper, rounded to the same reach of 7 plies and repeated the first one's games, so it is not counted. For quiet moves, a second match gave +6.9 ± 19.3: still undecided.

## Language

Rust stays, with assembly-level instructions in the hot loops. A Rust port that is compared daily with Stockfish measured 0.93 to 0.98 of the C++ speed, and found the evaluation equally fast in both; the gap was in ordering and making moves ([issue 19](https://github.com/mnayeemdev/Nayeem-Chess-Engine/issues/19)). Reckless, third on the CCRL list, is Rust. A rewrite would cost weeks for a few percent. The larger gains on the CCRL machines are elsewhere: memory pages of 2 MB (Stockfish's documentation: usually 5 to 10%), and a network small enough to stay in the processor's own cache.

CCRL scales its clock to an Intel i7-4770K, a processor with AVX2 and 8 MB of shared cache, and no AVX-512 or VNNI ([conditions](https://kirill-kryukov.com/chess/discussion-board/viewtopic.php?p=12559)). Stockfish's network is over 100 MB. **Compact is therefore also fast**: our first layer with 16 king buckets is 24 MB; with one set of inputs for all king squares it is 1.5 MB. If the slow network can carry what the king buckets carried, v4 can drop them. That is one of the tests below.

## What is being tested

All shapes see the same 400 million positions in the same order, and are measured on a shard none of them trains on (`kaggle/shapes.ipynb`).

| Shape | Question |
|---|---|
| plain | Today's network, no hidden layers |
| two, three | Two or three ordinary hidden layers |
| both | The slow network writes factors and head weights |
| gate, head | Only one of the two |
| two-flat, both-flat | One set of inputs for all king squares: does the slow network make up for the buckets? |
| both-flat-1536 | The memory saved, spent on width |
| pawns, pawns-scales, pawns-flat | The faster second version: reads only pawns; factors and scales, scales alone, and without king buckets |
| moves-slow, moves-one | The move table, written by the slow network or the same for every position |

These runs are a comparison, not a verdict: no shape is dropped for losing at this length unless it loses clearly and we understand why.

### First results (27 December, runs still going)

Held-out error, 1024 neurons, 50 million positions an epoch, lower is better:

| Shape | Epoch 1 | Epoch 3 | Epoch 6 | Epoch 8 |
|---|---|---|---|---|
| plain | 0.00335 | 0.00302 | 0.00291 | 0.00290 |
| two | 0.00287 | 0.00255 | 0.00249 | 0.00248 |
| three | 0.00289 | 0.00256 | 0.00248 | 0.00248 |
| three-warm | 0.00264 | 0.00248 | 0.00245 | 0.00245 |
| both | 0.00289 | 0.00255 | 0.00246 | |
| both-flat | 0.00282 | 0.00253 | 0.00243 | |

- **Hidden layers are worth a lot**: 14% less error than today's network.
- **The first, slow version of the slow network adds little so far**: 0.00246 against 0.00249 at the same epoch, one run each. It is also the version that was too slow in the engine.
- **Without king buckets the error is no worse, here slightly better.** `two-flat` will show whether the slow network is the reason. Buckets split the data, so they may gain more from a long training than this comparison shows.
- `three-warm` started from trained weights, so it is not a fair rival to the others.
