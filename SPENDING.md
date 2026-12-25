# Spending

Money for Stardust comes from its community, so every payment is written down here: before it is made as a plan, afterwards with what it really cost and what it bought. Payments are made by the author.

**So far: $10.00 paid in, $0.00 of it used.**

## Payments

| Date | Paid to | For | Planned | Actual | Result |
|---|---|---|---:|---:|---|
| 2026-12-25 | RunPod | Deposit for one RTX 4090 for about 20 hours: Basic, Doubletake and Mentor trained on the same data for the same hours | $10.00; about $7 of it used | $10.00 paid in, nothing used yet | |

Transfer and exchange fees get their own rows. Money left on an account is not spent, but cannot come back from RunPod (its deposits are not refundable), so it is noted under the payment.

**Not recorded at the time:** Nova's first training (December 2026) used a rented 4-core cloud machine. Its cost still has to be filled in.

## Free resources

Kaggle: all matches, tuning and the network trainings of rounds 1 to 4, within its free weekly hours. Leela Chess Zero's public training data (ODbL).

## Plan for the first paid run

| Part | Hours | At $0.34 an hour |
|---|---:|---:|
| Checks and preparing the data | about 1 | $0.34 |
| Three trainings of 6 hours | 18 | $6.12 |
| Copying the results | under 1 | $0.10 to $0.34 |
| 120 GB of disk | 20 | about $0.35 |
| **Total** | **about 20** | **about $6.90 to $7.15** |

The price and the speed of the card are only known on the day. The script's own limit is $8.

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
