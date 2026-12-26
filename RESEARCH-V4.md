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

These runs are a comparison, not a verdict: no shape is dropped for losing at this length unless it loses clearly and we understand why.
