# Training Stardust on a small budget

One **generation** is: play self-play games, train a network on them, and keep it only if it beats the current one. This guide does that for about **$6**, using cheap rented CPUs for self-play and a GPU (or Kaggle's free one) for training.

## What makes it cheap

| Idea | Saving |
|---|---|
| **Warm start.** Training starts from the current network (`--init`), not from random weights, so every hour improves an engine that is already strong. | Most of the training time |
| **King buckets with a shared factor.** Each king position gets its own weights, but they all build on one shared table that every position trains. A bucket learns from far fewer positions than it would alone. | Data needed per bucket |
| **Games end when the result is clear.** A won or dead-drawn game stops early, and the tablebases settle small endgames at once. | 21% more games per CPU hour |
| **One game per thread at a fixed 5,000 nodes.** No multi-threaded search overhead, and the output doesn't depend on machine speed. | Full use of every core |
| **Tests stop early.** `scripts/test.sh` uses SPRT, so a clear result ends the match. | Most of the test games |
| **Reuse what you have.** Earlier data files still help when mixed in, and Kaggle's free GPU (30 hours a week) trains at no cost. | Up to the whole GPU bill |

## The $10 plan

Prices from the provider you're using: $0.004 per vCPU-hour, $0.00225 per GiB-hour of memory, RTX 5090 at $0.99 an hour.

| Step | Machine | Time | Cost |
|---|---|---|---|
| 1. Self-play, 300 million positions | 96 vCPU, 24 GiB | ~6 h | ~$2.60 |
| 2. Train | RTX 5090 + 8 vCPU + 32 GiB | ~2.5 h | ~$2.80 (or $0 on Kaggle) |
| 3. Test against the current network | 32 vCPU | < 1 h | ~$0.10 |
| 4. Retune the search settings for it | 32 vCPU | ~1 h | ~$0.15 |
| **Total** | | | **~$5.70**, with about $4 to spare for a second generation or reruns |

These rows assume about 0.5 million positions per vCPU-hour. Measure yours first: step 1 prints positions per thread-hour after its first part. A small first part costs a few cents:

```bash
scripts/gen.sh 2000000
```

## Step by step

### 1. Self-play (CPU machine)

```bash
git clone https://github.com/farilyaz/Stardust && cd Stardust
curl https://sh.rustup.rs -sSf | sh -s -- -y && . ~/.cargo/env
scripts/gen.sh 300000000
```

It writes `data/gen-*.bin` in parts of about 25 million positions; running it again with the same `SEED` adds parts.

### 2. Train (GPU machine)

Copy the data to the GPU machine, ideally with the same provider, since downloading costs $0.02 per GB. Then:

```bash
pip install torch numpy
scripts/train.sh new.nnue 2.5 data/gen-*.bin
```

300 million positions take 9.6 GB, which fits in a 5090's memory. Larger sets stay in main memory automatically. On Kaggle, upload the files as a dataset and run `kaggle/train_gpu.py` with the same flags as in `scripts/train.sh`.

### 3. Test (CPU machine)

```bash
scripts/test.sh new.nnue
```

Install the network only if it wins: `cp new.nnue nets/stardust.nnue`, then commit.

### 4. Retune the search (CPU machine)

```bash
scripts/tune.sh 40000
```

Test `data/tuned.prune` as `scripts/tune.sh` describes, and install it as `nets/stardust.prune` only if it wins.

### Next generation

Repeat with `NET=nets/stardust.nnue scripts/gen.sh ...`, so the stronger network plays the games. Each generation teaches the network from better play than the last.

## Things to know

- **The network file grows** from 0.8 MB to 6.3 MB with 8 king buckets. The engine reads both formats. Bucketed networks run about 4% fewer nodes per second, which the extra knowledge needs to outweigh. The test match decides.
- **Lichess data** (`kaggle/lichess.ipynb`) is free, but its scores come from Stockfish. Pure self-play keeps Stardust's knowledge entirely its own.
- **Memory:** self-play needs very little (8 MB of hash per thread), so pick the smallest memory option per vCPU.
