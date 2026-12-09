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

## Free, on Kaggle

Kaggle gives every phone-verified account free CPU notebooks and 30 GPU hours a week. That is enough for a full generation without spending anything. `kaggle/launch.py` drives it from your own machine with the [Kaggle CLI](https://github.com/Kaggle/kaggle-api):

```bash
pip install kaggle && kaggle auth login
python3 kaggle/launch.py data data/*.bin      # your positions, as a private dataset
python3 kaggle/launch.py gen 1 2 3 4          # four self-play notebooks, 11.5 hours each (CPU)
python3 kaggle/launch.py status               # check on them
python3 kaggle/launch.py train 3              # 3 GPU hours on the dataset and all finished self-play
```

Each self-play notebook makes roughly 40 million positions. Training starts from `nets/stardust.nnue` with king buckets, and the result is in the training notebook's output: download it with `kaggle kernels output <you>/stardust-train`, then test it as below.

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

## Runbook for rented boxes

Use **two boxes**: a CPU-only box for self-play, then a GPU box for training. A GPU sitting idle through six hours of self-play would cost more than the self-play itself.

### Box 1: self-play (CPU only, ~96 vCPU, 0.25 GiB per vCPU, ~30 GB disk)

```bash
git clone https://github.com/farilyaz/Stardust && cd Stardust
sh scripts/setup.sh
scripts/gen.sh 2000000          # a few cents: check positions per thread-hour first
scripts/gen.sh 300000000        # the real run, ~6 h; prints cost so far
```

- Run it inside `tmux` or `screen`, so a dropped SSH connection doesn't stop it.
- It writes `data/gen-*.bin` in parts of about 25 million positions. Run it again with the same `SEED=...` to add parts after an interruption.
- Then copy the data to box 2 and **shut box 1 down**:

```bash
rsync -avP data/gen-*.bin USER@GPU-BOX:Stardust/data/
```

### Box 2: train and test (RTX 5090, 8 vCPU, 32 GiB, ~30 GB disk)

```bash
git clone https://github.com/farilyaz/Stardust && cd Stardust
sh scripts/setup.sh             # also installs PyTorch and checks the GPU
scripts/train.sh new.nnue 2.5 data/gen-*.bin
THREADS=8 scripts/test.sh new.nnue
```

- 300 million positions take 9.6 GB, which fits in the 5090's memory. Larger sets stay in main memory automatically.
- Training saves `new.nnue` and a checkpoint every half hour; the same command resumes after an interruption.
- `scripts/test.sh` stops once the result is clear and prints `stronger (SPRT passed)` for a winner.
- Copy the winner home before shutting the box down, since its disk goes with it:

```bash
scp USER@GPU-BOX:Stardust/new.nnue .
```

### Install a winner

On your own machine: `cp new.nnue nets/stardust.nnue`, commit, and push. Only do this after `stronger (SPRT passed)`.

### Optional: retune the search for the new network (CPU box, ~$0.15)

```bash
scripts/tune.sh 40000
```

Test `data/tuned.prune` as `scripts/tune.sh` describes, and install it as `nets/stardust.prune` only if it wins.

### Next generation

Repeat with `NET=nets/stardust.nnue scripts/gen.sh ...`, so the stronger network plays the games. Each generation teaches the network from better play than the last. Older data can be mixed in as well.

## Things to know

- **The network file grows** from 0.8 MB to 6.3 MB with 8 king buckets. The engine reads both formats. Bucketed networks run about 4% fewer nodes per second, which the extra knowledge needs to outweigh. The test match decides.
- **Lichess data** (`kaggle/lichess.ipynb`) is free, but its scores come from Stockfish. Pure self-play keeps Stardust's knowledge entirely its own.
- **Memory:** self-play needs very little (8 MB of hash per thread), so pick the smallest memory option per vCPU.
