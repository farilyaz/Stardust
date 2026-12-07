#!/usr/bin/env python3
"""Train a Stardust network with PyTorch, on a GPU if there is one.

It is the same network, loss, schedule and file format as `stardust train-nnue`,
so its output loads with `EvalFile` and can be checked with `stardust nnue-loss`.
Data is Stardust's binary format (32 bytes a position, from `gen-positions` with
an output ending in .bin). The held-out positions come from the start of the
first file, as in the Rust trainer.

    python3 kaggle/train_gpu.py --data a.bin,b.bin --out net.nnue --hidden 512 --epochs 15

After every epoch it saves the network and a checkpoint (weights, optimiser and
epoch) next to it, and starts again from that checkpoint if one is there. With
--hf-repo it also copies both to a private Hugging Face repository in the
background, and fetches the checkpoint from there when there is none locally,
so a run that dies can carry on elsewhere. The token comes from HF_TOKEN.

With --hours the run is set by time instead: the learning rate falls with the
time used, epochs go on until it runs out, and a checkpoint is also saved every
half hour. Data without game results (Stockfish scores from Lichess, say) wants
--result-weight 0, so the score alone is the target.
"""
import argparse
import math
import os
import struct
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F

FEATURES, BUCKETS, QA, QB, SCALE = 768, 8, 255, 64, 400
RECORD = 32
HELD_OUT = 200_000
U = 0.05  # weight of the second output, which learns the first one's error
LIMIT = 1.98  # keeps quantised weights inside their integer ranges
PAD = FEATURES  # index of an empty feature slot


def load(paths):
    parts = []
    for path in paths:
        raw = np.fromfile(path, dtype=np.uint8)
        raw = raw[: len(raw) - len(raw) % RECORD]
        parts.append(raw.reshape(-1, RECORD))
        print(f"{path}: {len(parts[-1]):,} positions", flush=True)
    return parts


def decode(rec):
    """Records (uint8, [B, 32]) to feature indices for both sides, bucket, score, result."""
    b = rec.long()
    squares = torch.zeros(len(b), dtype=torch.long, device=b.device)
    for i in range(8):
        squares |= b[:, i] << (8 * i)
    sq = torch.arange(64, device=b.device)
    bits = (squares.unsqueeze(1) >> sq) & 1  # [B, 64]
    rank = (torch.cumsum(bits, 1) - 1).clamp(0, 31)
    nibbles = torch.stack([b[:, 8:24] & 15, b[:, 8:24] >> 4], 2).reshape(-1, 32)
    piece = nibbles.gather(1, rank)  # piece on each square, if any
    flip = b[:, 24:25]
    own = piece * 64 + sq
    opp = (piece + 6) % 12 * 64 + (sq ^ flip)
    empty = bits == 0
    own = own.masked_fill(empty, PAD)
    opp = opp.masked_fill(empty, PAD)
    bucket = b[:, 25]
    score = b[:, 26] | (b[:, 27] << 8)
    score = (score - 65536 * (score >= 32768)).float() / SCALE  # signed 16-bit
    result = b[:, 28].float() / 2
    return own, opp, bucket, score, result


class Net(torch.nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.h = hidden
        # Row PAD stays zero and is never used.
        self.ft = torch.nn.Parameter((torch.rand(FEATURES + 1, hidden) - 0.5) * 0.2)
        self.fb = torch.nn.Parameter((torch.rand(hidden) - 0.5) * 0.1)
        self.ow = torch.nn.Parameter((torch.rand(BUCKETS, 2, 2 * hidden) - 0.5) * 0.1)
        self.ob = torch.nn.Parameter((torch.rand(BUCKETS, 2) - 0.5) * 0.1)
        with torch.no_grad():
            self.ft[PAD].zero_()

    def forward(self, own, opp, bucket):
        side = lambda idx: F.embedding_bag(idx, self.ft, mode="sum", padding_idx=PAD) + self.fb
        acc = torch.cat([side(own), side(opp)], 1).clamp(0, 1)
        act = acc * acc
        w, bias = self.ow[bucket], self.ob[bucket]  # [B, 2, 2H], [B, 2]
        out = (act.unsqueeze(1) * w).sum(2) + bias
        return out[:, 0], out[:, 1]


RESULT_WEIGHT = 0.1  # share of the game result in the target; set by --result-weight


def loss_of(net, rec):
    own, opp, bucket, score, result = decode(rec)
    x, u = net(own, opp, bucket)
    target = (1 - RESULT_WEIGHT) * torch.sigmoid(score) + RESULT_WEIGHT * result
    guess = torch.sigmoid(x)
    error = (x - score).abs().clamp(max=1).detach()
    return ((guess - target) ** 2 + U * (u - error) ** 2).mean()


def rounded(x, scale):
    """Rounds halves away from zero, as Rust does."""
    x = x.detach().double().cpu() * scale
    return (torch.sign(x) * torch.floor(x.abs() + 0.5)).numpy()


def save(net, path):
    h = net.h
    parts = [
        b"SDNNUE02",
        struct.pack("<I", h),
        rounded(net.ft[:FEATURES], QA).astype("<i2").tobytes(),
        rounded(net.fb, QA).astype("<i2").tobytes(),
        rounded(net.ow, QB).astype("<i2").tobytes(),  # bucket, output, stm half then other half
        rounded(net.ob, QA * QB).astype("<i4").tobytes(),
    ]
    with open(path, "wb") as f:
        f.write(b"".join(parts))


class Uploader:
    """Copies files to a Hugging Face repository without holding up training."""

    def __init__(self, repo):
        from huggingface_hub import HfApi

        self.api, self.repo, self.thread = HfApi(), repo, None
        self.api.create_repo(repo, private=True, exist_ok=True)

    def fetch(self, name, folder):
        from huggingface_hub import hf_hub_download

        try:
            return hf_hub_download(self.repo, name, local_dir=folder)
        except Exception as e:  # nothing saved yet, or no connection
            print(f"no {name} on Hugging Face ({type(e).__name__})", flush=True)
            return None

    def send(self, files, note):
        self.wait()

        def run():
            for local, name in files:
                for attempt in range(3):
                    try:
                        self.api.upload_file(path_or_fileobj=local, path_in_repo=name,
                                             repo_id=self.repo, commit_message=note)
                        break
                    except Exception as e:
                        print(f"upload of {name} failed ({e}), try {attempt + 1} of 3", flush=True)
                        time.sleep(30)

        self.thread = threading.Thread(target=run)
        self.thread.start()

    def wait(self):
        """Files must not change while they upload, so saving waits for this."""
        if self.thread:
            self.thread.join()
            self.thread = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="binary files, separated by commas")
    ap.add_argument("--out", default="stardust.nnue")
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=0.001, help="peak learning rate")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--hf-repo", default="", help="for example name/stardust-nnue")
    ap.add_argument("--hours", type=float, default=0, help="train for this long instead of --epochs")
    ap.add_argument("--result-weight", type=float, default=0.1)
    args = ap.parse_args()
    global RESULT_WEIGHT
    RESULT_WEIGHT = args.result_weight
    timed = args.hours > 0
    if timed:
        args.epochs = 0  # recorded in the checkpoint; a timed run has no fixed count
    torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device {dev}", flush=True)

    parts = load(args.data.split(","))
    total = sum(len(p) for p in parts)
    held = min(HELD_OUT, total // 40 + 1)
    test = torch.from_numpy(parts[0][:held].copy()).to(dev)
    parts[0] = parts[0][held:]
    train = torch.from_numpy(np.concatenate(parts)).to(dev)
    del parts
    print(f"{len(train):,} positions, {held:,} held out", flush=True)

    net = Net(args.hidden).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, betas=(0.9, 0.999), eps=1e-8)

    def held_out_loss():
        with torch.no_grad():
            total = sum(loss_of(net, test[i : i + 65536]).item() * len(test[i : i + 65536])
                        for i in range(0, len(test), 65536))
        return total / len(test)

    checkpoint = args.out + ".pt"
    name = os.path.basename(args.out)
    hf = Uploader(args.hf_repo) if args.hf_repo else None
    if hf and not os.path.exists(checkpoint):
        fetched = hf.fetch(os.path.basename(checkpoint), os.path.dirname(os.path.abspath(checkpoint)))
        if fetched and os.path.abspath(fetched) != os.path.abspath(checkpoint):
            os.replace(fetched, checkpoint)
    first = 1
    if os.path.exists(checkpoint):
        state = torch.load(checkpoint, map_location=dev)
        if state["hidden"] != args.hidden or state["epochs"] != args.epochs:
            raise SystemExit(f"{checkpoint} is for {state['hidden']} neurons and "
                             f"{state['epochs']} epochs (0 for a timed run); move it away to start afresh")
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        torch.set_rng_state(state["rng"])
        first = state["epoch"] + 1
        used = state.get("used", 0.0)
        print(f"resuming after epoch {state['epoch']}", flush=True)
    else:
        used = 0.0  # seconds of training so far, for a timed run
    budget = args.hours * 3600

    def rate(done):
        return 0.03 * args.lr + args.lr * (1 + math.cos(min(done, 1) * math.pi)) / 2

    def save_all(epoch, loss):
        if hf:
            hf.wait()
        save(net, args.out)
        torch.save({"hidden": args.hidden, "epochs": args.epochs, "epoch": epoch, "loss": loss,
                    "used": used, "net": net.state_dict(), "opt": opt.state_dict(),
                    "rng": torch.get_rng_state()}, checkpoint + ".tmp")
        os.replace(checkpoint + ".tmp", checkpoint)  # never leaves half a checkpoint

    print(f"start: held-out loss {held_out_loss():.5f}", flush=True)
    epoch = first
    while (used < budget) if timed else (epoch <= args.epochs):
        lr = rate(used / budget if timed else (epoch - 1) / args.epochs)
        for g in opt.param_groups:
            g["lr"] = lr
        start, order = time.time(), torch.randperm(len(train), device=dev)
        tick, last_save = start, start
        for n, i in enumerate(range(0, len(train), args.batch)):
            if timed and n % 100 == 0:
                now = time.time()
                used += now - tick
                tick = now
                if used >= budget:
                    break
                for g in opt.param_groups:
                    g["lr"] = rate(used / budget)
                if now - last_save > 1800:
                    last_save = now
                    save_all(epoch - 1, float("nan"))  # mid-epoch: resumes with this epoch
                    print(f"saved during epoch {epoch}, {used / 3600:.2f} h used", flush=True)
                    if hf:
                        hf.send([(args.out, name), (checkpoint, os.path.basename(checkpoint))],
                                f"During epoch {epoch}: {used / 3600:.2f} h used")
            opt.zero_grad(set_to_none=True)
            loss_of(net, train[order[i : i + args.batch]]).backward()
            opt.step()
            with torch.no_grad():
                for p in net.parameters():
                    p.clamp_(-LIMIT, LIMIT)
                net.ft[PAD].zero_()
        if timed:
            used += time.time() - tick
        loss = held_out_loss()
        save_all(epoch, loss)
        lr = opt.param_groups[0]["lr"]
        print(f"epoch {epoch}: held-out loss {loss:.5f}, lr {lr:.6f}, "
              f"{time.time() - start:.0f} s" + (f", {used / 3600:.2f} h of {args.hours} used" if timed else ""),
              flush=True)
        if hf:
            stem = name.removesuffix(".nnue")
            hf.send([(args.out, name), (args.out, f"epochs/{stem}-epoch{epoch}.nnue"),
                     (checkpoint, os.path.basename(checkpoint))],
                    f"Epoch {epoch}: held-out loss {loss:.5f}")
        epoch += 1
    if hf:
        hf.wait()
        print(f"saved to https://huggingface.co/{args.hf_repo}", flush=True)


if __name__ == "__main__":
    main()
