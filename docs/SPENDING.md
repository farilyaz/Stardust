# Spending

Money for Stardust comes from its community, so every payment is written down here: before it is made as a plan, afterwards with what it really cost and what it bought. Payments are made by the author.

## Everything so far

As of 30 December 2026, 09:00 IST. Training costs are from RunPod's own balance, the website's from the author.

| For | Spent |
|---|---:|
| The website, stardustchess.online | $5.00 |
| First three big trainings: Basic, Doubletake and Mentor (25 and 26 December) | $9.07 |
| One machine since 27 December: the networks with three-bit weights ($1.39), three compact networks (about $4.90), v5 to 100 billion positions, a small network, a wide one, and all their games | $36.99, by RunPod's own bill. It stopped on 1 January, 02:04 IST, and is deleted |
| **Total** | **about $36.10 so far, about $40 when the machine stops** |

**Paid in: $80.00**, of which $5.00 for the website and $75.00 to RunPod ($10.00, $25.00 and $40.00). Not included: Nova's first training on a rented 4-core machine, whose cost is not known yet.

**The first run: $10.00 paid in, $9.07 of it used, $0.93 left** (RunPod's own balance, 26 December, 23:15 IST). All three trainings are finished, copied and checked. The machine was deleted the same evening, with the 2.0 billion prepared positions on its disk; preparing them again took 1.9 hours and $0.67 the first time.

## Payments

| Date | Paid to | For | Planned | Actual | Result |
|---|---|---|---:|---:|---|
| December 2026 (the address is in use since 7 December) | Not noted | The website, stardustchess.online | not planned here | $5.00 | [stardustchess.online](https://stardustchess.online), where anyone can play Stardust in the browser. Entered on 28 December from the author's word |
| 2026-12-25 | RunPod | Deposit for one RTX 4090 for about 20 hours: Basic, Doubletake and Mentor trained on the same data, Basic for longer | $10.00; about $9.20 of it used | $10.00 paid in; $9.07 used | Three rented machines had cards that could not compute (CUDA error 999) and were deleted within two minutes each; the fourth works, rented 25 December 21:52 IST |
| 2026-12-27 | RunPod | Deposit; first use: the test of networks with three-bit weights, 10,240 and 4,096 neurons (plan below) | up to $10.00 of it for the test | $25.00 paid in; $1.39 used for the test | **Did not give a stronger engine.** The 10,240-neuron network lost to v3's at equal positions (−71 ± 39 Elo) and has 0.3 times Stockfish's speed. Its long training, planned at $3, and those of the two others were cancelled. It did show what training was missing ([EXPERIMENTS.md](EXPERIMENTS.md)) |
| 2026-12-27 | RunPod | From the same deposit: three compact networks (plan below) | up to $9.00 | about $4.90 | Ended after about 14 hours for v5. **Did not give a stronger engine:** weaker than version 3 on a clock ([EXPERIMENTS.md](EXPERIMENTS.md)) |
| 2026-12-28 | RunPod | From the same $9.00, on the same machine: the first training of the v5 network, to 10 billion positions (plan below). The three compact networks are paused for it after about 14 hours, about $4.90 | what is left of the $9.00, about $4.10 | not known yet | Decided by the author on 28 December |
| 2026-12-28 | RunPod | From the same deposit, on the same machine: v5 trains on from 10 to 50 billion positions, with games at the clocks of CCRL Blitz and CCRL 40/15 against ten rated engines on its processor. A training step is 43% faster than before | about $6 more. The training ends at $15 for the machine in all, and the machine stops itself on 29 December, 17:30 IST | not known yet | Decided by the author on 28 December, to see how strength grows with training before any run of 100 or 200 billion. Changed the same evening: to 20 billion, then 10 billion from nothing with smaller steps and a warm-up, within the same limits |
| 2026-12-28 | RunPod | Deposit, for v5's training to 50 and 100 billion positions and what follows | $40.00 | $40.00 paid in | Balance afterwards about $56 |
| 2026-12-28 | RunPod | On the same machine: v5 trains on with smaller steps, from 20 to 50 billion positions and then to 100 billion, with games against ten rated engines | about $13 more from now to the end of the games. The training ends at $22 for the machine in all, and the machine stops itself on 30 December, 13:30 IST | not known yet | Decided by the author on 28 December. Replaces the 10 billion from nothing planned in the row above |
| 2026-12-30 | RunPod | On the same machine, after v5's 100 billion positions and until it stops at 13:30 IST: a small experimental network, 704 neurons a side, hidden layers of 16 and 32, 200,050 inputs, trained for about six hours. Judged by blitz games against the same ten engines | the author's limit for the whole machine is now $25 instead of $22; about $23.40 expected when it stops | | |
| 2026-12-30 | RunPod | On the same machine: the small network trains on past 15 billion positions, towards 30 billion | the author's limit for the machine is now $26 instead of $25; it stops at 19:45 IST instead of 13:30 | | Decided by the author at noon, after its 5 billion copy did as well in blitz as v5 at 5 billion (3601 and 3598) |
| 2026-12-30 | RunPod | On the same machine, after the small network's 30 billion positions: a network of 2,048 neurons a side, hidden layers of 16, 32 and 32, 99,292 inputs, trained to 30 billion positions, with blitz games against the ten engines after every five billion | about $6.70 more: the machine now stops on 31 December, 14:30 IST, at about $32.50; the training ends at $33 in any case | | Decided by the author on 30 December, who allows more for 30 to 50 billion positions. Going on to 50 billion is not planned or paid yet |
| 2026-12-31 | RunPod | On the same machine: the network of 2,048 neurons trains on from 30 to 50 billion positions, with its games | about $4.10 more: the machine now stops on 1 January, 02:00 IST, at about $36.60; the training ends at $35 in any case | | Decided by the author on 31 December, 10:55 IST, after games against v5 at 100 billion (-15 ± 19 with 164 of 200 played) |
| 2027-01-01 | RunPod | From what is left of the deposit: one RTX 3070 machine, rented for its 16 processor threads, not its card. The nudging experiment (E17): four rounds of learning with 7,000 games each, every time a check of 800 games, then a proof of 2,000 games. Success: the final dials beat the present search with the whole margin above zero | $0.13 an hour, at most 3 hours, about $0.40 | $0.00 | Not rented: the last such machine was taken before ours could start. The experiment goes on at home for nothing |
| 2027-01-01 | RunPod | From what is left of the deposit: one RTX 3090 for two jobs at once. Its processor plays the nudging games (E17). Its card compares Muon with the present way of training (E18): three small trainings on the same positions, the present way twice with different seeds to see what is chance | $0.22 an hour and a little for the disk, at most 3 hours, about $0.66. **Changed:** it was sold out, so an RTX 4090 at $0.34 an hour, at most 3 hours and $1.10 in all | about $1.01 | 23:53 to 02:48 IST, 2 hours 54 minutes, then deleted. Bought: 4,000 nudging games, 5,880 games measuring the 41 settings, 452 games testing the step they suggest, and four trainings of 1.5 billion positions (E18, E21). About four minutes were lost to a system image that needed a newer driver |

Transfer and exchange fees get their own rows. Money left on an account is not spent, but cannot come back from RunPod (its deposits are not refundable), so it is noted under the payment.

**Not recorded at the time:** Nova's first training (December 2026) used a rented 4-core cloud machine. Its cost still has to be filled in.

## Free resources

Kaggle: all matches, tuning and the network trainings of rounds 1 to 4, within its free weekly hours. Leela Chess Zero's public training data (ODbL).

## What the first paid run bought

The card and its disk cost $0.36 an hour. The split is worked out from the hours in the training log; the total is RunPod's.

| Part | Hours | Cost | What came out of it |
|---|---:|---:|---|
| Three machines that did not work | 0.04 | $0.02 | Deleted within two minutes each |
| Preparing 2.0 billion Leela positions | 1.9 | $0.67 | One data set, used by all three trainings |
| Basic, the main network | 10.8 | $3.88 | Error on unseen positions 0.00328 to 0.00308. Games so far: +7.1 ± 11.8 Elo at 60+0.6 (832 games), not yet a proven gain |
| Doubletake | 6.2 | $2.22 | Error 0.00312 to 0.00298. **Did not give a stronger engine:** −20.0 ± 12.1 Elo against Basic at 60+0.6. An earlier +33.4 at equal positions a move came from repeated games (true margin about ± 37), and it runs about 27% slower on an M2 |
| Mentor | 6.15 | about $2.21 | Error 0.00253, the lowest of the three, from a random start. **Did not give a stronger engine:** −45.5 ± 17.8 Elo against Basic at 60+0.6 |

## Plan for the three compact networks

The same RTX 4090 at $0.34 an hour, about $0.36 with its disk. $9 in all, $3 for each network, decided by the author on 27 December after the wide networks proved too slow. The three train side by side for the same time, about 25 hours, until the evening of 28 December:

1. 1,024 neurons, then 16 and 32;
2. 1,024 neurons, then 32 and 32;
3. 704 neurons, then 16 and 32.

On 2.4 billion Leela positions, with a tenth of the training from inside searches, which gave +44 ± 26 Elo in a small test. The script ends all work at $9, leaves 45 minutes to copy the results and stops the machine; RunPod stops it in any case at 01:30 IST on 29 December.

**Success** is winning games against v3's network at 60 s + 0.6 s, while staying at least as fast as Stockfish. A lower error alone is not success.

## Plan for the first v5 training

The author decided on 28 December to pause the three compact networks and to train the newest design at once, to 10 billion positions ([its design](https://github.com/farilyaz/Stardust/blob/attack-pairs/NETWORK-5.md): 150,210 inputs, about 152 MB). It uses the same machine, the same limit of $9 in all and the same automatic stop, so nothing more is paid. The checkpoints of the compact networks are kept, so that they can go on later.

- The full network goes first. A twin without the exchange verdicts follows only if the money left allows it.
- Copies are kept at 2.5, 5 and 10 billion positions, to see how strength grows with training.
- Tested before the start, on the same card: a tiny training, its file read by the engine, and the engine's scores against the trainer's on 1,000 positions (0.24 centipawns apart on average, which is rounding).
- A loss against v3's network at 10 billion positions would not end the plan. How fast it improves between the copies decides.

## Plan for the 10,240-neuron test (ended early)

One RTX 4090 at $0.34 an hour with 140 GB of disk, about $0.36 together. Three networks train on the same data, about 1 billion Leela positions from two months, each for 1 billion positions, so that their errors can be compared:

1. 10,240 neurons a side with weights of three bits, read in 8 groups, narrowing to 128, 64 and 32 neurons, with 12 gated layers at 64 and 12 more at 32: 27 hidden layers after the first (branch `v4`);
2. the same with 4,096 neurons;
3. today's design: 1,024 neurons, no hidden layers.

How long this takes is not known: nobody has timed the 10,240-neuron training on this card. The script ends all work at $4.60, then leaves 45 minutes to copy the results and stops the machine; RunPod is told to stop it in any case before $5.

What it decides: whether 10,240 or 4,096 neurons earn a longer training. They must reach a clearly lower error than today's design here, and then win games at equal time. Lower error alone is not success.

Tested before paying: all three trainings and the engine check, tiny, on the author's computer; the data and spending-limit parts of the script in free rehearsals with an earlier, smaller network. The whole script with this network was not rehearsed on a graphics card. The author chose to start directly. The narrowing layers were tested with 2,048 neurons, not 10,240. On the author's computer the 10,240-neuron network ran at about 0.6 times Stockfish's speed, measured while the computer was busy.

**Budget raised to $10 the same evening: $3 for each of the three networks, and $1 for setup and disks.** The comparison above needs far less than planned: the 10,240-neuron network trains at about 200,000 positions a second, so all three should cost $1 to $1.50 together.

1. The comparison finishes as planned, on its own machine with its own limit of $4.50.
2. Then each network gets a long training of its own with what is left of its $3, on more months of data, with a limit on every machine. Equal money, not equal positions: a smaller network sees more positions for the same price.
   The third network of this long round is 1,024 neurons with ordinary weights and the same 128, 64 and 32 neurons and gated layers as the other two, not today's design without hidden layers. Today's design is stopped before it trains in the comparison; v3's finished network serves as the yardstick in the games instead.
3. Games between the three long-trained networks decide, not the error alone.

## Plan for the first paid run

One RTX 4090 at $0.34 an hour, with 120 GB of disk about $0.36. The author chose a larger share for the main network.

| Part | Hours | Cost |
|---|---:|---:|
| Checks and preparing the data | about 1 | $0.36 |
| Basic, the main network | about 11 | $4.00 |
| Doubletake | about 6.3 | $2.30 |
| Mentor | about 6.3 | $2.30 |
| Copying the results | up to 0.75 | $0.27 |
| **Total** | **about 25.5** | **about $9.20** |

The training script stops at $9.10, and RunPod is told to stop the machine before $9.50.

## Rules for paid machines

Before paying:

1. The whole job has run from start to end on a free machine, with the version that will be used.
2. The plan is in the table above: what it buys, the most it may cost, and how success will be judged.
3. Deposit only what the plan needs plus a margin. Automatic top-ups are off.
4. Crypto: the coin and the network are the same on both sides, and a small transfer has arrived before the rest is sent.

While it runs:

5. `scripts/train-three.sh` (branch `lab`) tries every training for half a minute before anything slow, counts what is spent, ends at its limit, and stops the machine by itself when the work ends or fails.
6. Results are copied off the machine during the run, not only at the end. **At a balance of zero RunPod deletes a machine without a network volume, with everything on it.**
7. No keys, passwords or private files go on the machine.

Afterwards:

8. Results copied and checked, then the machine is deleted, not only stopped: a stopped one still pays for its disk.
9. The real cost and the result go into the table the same day, also when it failed.
