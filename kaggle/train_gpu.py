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

Inputs are king-bucketed by default (--kings buckets, the layout in src/nnue.rs),
trained with a shared "factor" table that every bucket adds to, so each position
teaches all buckets what they have in common; the two are merged when saved.
--init starts from an existing network (a one-bucket file goes into the factor
table), so a run begins at that network's strength instead of from noise.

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
# King bucket for each king square (rank * 4 + file, from that side's view, after
# mirroring onto files a to d). Must match KING_LAYOUT in src/nnue.rs.
KING_LAYOUT = [0, 1, 2, 3, 4, 4, 5, 5, 6, 6, 6, 6] + [7] * 20
FLAT = [0] * 32
STREAM_CHUNK, STREAM_MIX = 4096, 2048  # --stream: positions per chunk, chunks mixed (8M a block)


def load(paths, stream=False):
    """The files as [N, 32] arrays: read into memory, or mapped from disk to stream."""
    parts = []
    for path in paths:
        if stream:
            n = os.path.getsize(path) // RECORD
            parts.append(np.memmap(path, dtype=np.uint8, mode="r", shape=(n, RECORD)))
            print(f"{path}: {n:,} positions", flush=True)
            continue
        raw = np.fromfile(path, dtype=np.uint8)
        raw = raw[: len(raw) - len(raw) % RECORD]
        parts.append(raw.reshape(-1, RECORD))
        print(f"{path}: {len(parts[-1]):,} positions", flush=True)
    return parts


def decode(rec, kings, rows):
    """Records (uint8, [B, 32]) to bucketed and plain feature indices for both
    sides, output bucket, score and result. `kings` is a tensor of the layout and
    `rows` the bucketed feature count, also the bucketed padding index."""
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
    empty = bits == 0
    own = piece * 64 + sq
    opp = (piece + 6) % 12 * 64 + (sq ^ flip)
    # Each side's king square in its own view picks its bucket.
    own_king = ((piece == 5) & ~empty).float().argmax(1, keepdim=True)
    opp_king = ((piece == 11) & ~empty).float().argmax(1, keepdim=True) ^ flip
    slot = lambda k: kings[k // 8 * 4 + k % 8] * FEATURES
    own_b = (own + slot(own_king)).masked_fill(empty, rows)
    opp_b = (opp + slot(opp_king)).masked_fill(empty, rows)
    own = own.masked_fill(empty, FEATURES)
    opp = opp.masked_fill(empty, FEATURES)
    bucket = b[:, 25]
    score = b[:, 26] | (b[:, 27] << 8)
    score = (score - 65536 * (score >= 32768)).float() / SCALE  # signed 16-bit
    result = b[:, 28].float() / 2
    return own_b, opp_b, own, opp, bucket, score, result


class Net(torch.nn.Module):
    def __init__(self, hidden, kings, layers=()):
        super().__init__()
        self.h = hidden
        self.layers = tuple(layers)  # (L1, L2) for a version 4 stack, () for version 3
        self.kings = list(kings)
        self.rows = (max(kings) + 1) * FEATURES
        # Per-bucket weights start at zero, so at first every bucket is the factor.
        # The last row of each table is padding: always zero, never trained.
        self.ft = torch.nn.Parameter(torch.zeros(self.rows + 1, hidden))
        self.factor = torch.nn.Parameter((torch.rand(FEATURES + 1, hidden) - 0.5) * 0.2)
        self.fb = torch.nn.Parameter((torch.rand(hidden) - 0.5) * 0.1)
        self.ow = torch.nn.Parameter((torch.rand(BUCKETS, 2, 2 * hidden) - 0.5) * 0.1)
        self.ob = torch.nn.Parameter((torch.rand(BUCKETS, 2) - 0.5) * 0.1)
        if self.layers:
            l1, l2 = self.layers
            r = lambda *n: torch.nn.Parameter((torch.rand(*n) - 0.5) * 2 / math.sqrt(n[-1]))
            self.w1, self.b1 = r(BUCKETS, l1, 2 * hidden), torch.nn.Parameter(torch.zeros(BUCKETS, l1))
            self.w2, self.b2 = r(BUCKETS, l2, l1), torch.nn.Parameter(torch.zeros(BUCKETS, l2))
            self.w3, self.b3 = r(BUCKETS, 2, l2), torch.nn.Parameter(torch.zeros(BUCKETS, 2))
        self.zero_padding()

    def zero_padding(self):
        with torch.no_grad():
            self.ft[self.rows].zero_()
            self.factor[FEATURES].zero_()

    def merged(self):
        """Feature weights as the engine sees them: bucket plus factor."""
        buckets = self.rows // FEATURES
        return self.ft[: self.rows] + self.factor[:FEATURES].repeat(buckets, 1)

    def forward(self, own_b, opp_b, own, opp, bucket):
        def side(idx_b, idx):
            bucketed = F.embedding_bag(idx_b, self.ft, mode="sum", padding_idx=self.rows)
            shared = F.embedding_bag(idx, self.factor, mode="sum", padding_idx=FEATURES)
            return bucketed + shared + self.fb

        acc = torch.cat([side(own_b, own), side(opp_b, opp)], 1).clamp(0, 1)
        act = acc * acc
        if self.layers:
            l1, l2 = self.layers
            n = len(bucket)
            # Every bucket's first layer in one product, then keep each row's own.
            a = (act @ self.w1.reshape(-1, 2 * self.h).t()).view(n, BUCKETS, l1)
            a = a[torch.arange(n, device=a.device), bucket] + self.b1[bucket]
            a = a.clamp(0, 1) ** 2
            a = torch.bmm(self.w2[bucket], a.unsqueeze(2)).squeeze(2) + self.b2[bucket]
            a = a.clamp(0, 1) ** 2
            out = torch.bmm(self.w3[bucket], a.unsqueeze(2)).squeeze(2) + self.b3[bucket]
            return out[:, 0], out[:, 1]
        w, bias = self.ow[bucket], self.ob[bucket]  # [B, 2, 2H], [B, 2]
        out = (act.unsqueeze(1) * w).sum(2) + bias
        return out[:, 0], out[:, 1]


RESULT_WEIGHT = 0.1  # share of the game result in the target; set by --result-weight


def loss_of(net, rec, kings):
    own_b, opp_b, own, opp, bucket, score, result = decode(rec, kings, net.rows)
    x, u = net(own_b, opp_b, own, opp, bucket)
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
    if net.layers:
        f32 = lambda t: t.detach().float().cpu().numpy().astype("<f4").tobytes()
        parts = [b"SDNNUE04", struct.pack("<I", h), bytes(net.kings), struct.pack("<II", *net.layers),
                 rounded(net.merged().clamp(-LIMIT, LIMIT), QA).astype("<i2").tobytes(),
                 rounded(net.fb, QA).astype("<i2").tobytes()]
        parts += [f32(t) for t in (net.w1, net.b1, net.w2, net.b2, net.w3, net.b3)]
        with open(path, "wb") as f:
            f.write(b"".join(parts))
        return
    parts = [
        b"SDNNUE03",
        struct.pack("<I", h),
        bytes(net.kings),
        rounded(net.merged().clamp(-LIMIT, LIMIT), QA).astype("<i2").tobytes(),
        rounded(net.fb, QA).astype("<i2").tobytes(),
        rounded(net.ow, QB).astype("<i2").tobytes(),  # bucket, output, stm half then other half
        rounded(net.ob, QA * QB).astype("<i4").tobytes(),
    ]
    with open(path, "wb") as f:
        f.write(b"".join(parts))


def load_network(net, path):
    """Starts from a saved network. One-bucket files fill the shared factor table;
    files with the same king layout fill the bucket table."""
    data = open(path, "rb").read()
    magic, h = data[:8], struct.unpack("<I", data[8:12])[0]
    if h != net.h:
        raise SystemExit(f"{path} has {h} neurons, not {net.h}")
    if (magic == b"SDNNUE04") != bool(net.layers):
        raise SystemExit(f"{path} has a different layer stack")
    if net.layers:
        kings, layers = list(data[12:44]), struct.unpack("<II", data[44:52])
        if kings != net.kings or tuple(layers) != net.layers:
            raise SystemExit(f"{path} has a different king layout or layer sizes")
        rows = net.rows
        shorts = np.frombuffer(data[52:], dtype="<i2", count=rows * h + h)
        floats = np.frombuffer(data[52 + shorts.nbytes:], dtype="<f4")
        dev = net.fb.device
        with torch.no_grad():
            net.ft[:rows] = torch.tensor(shorts[: rows * h].astype(np.float32) / QA, device=dev).reshape(rows, h)
            net.factor.zero_()
            net.fb[:] = torch.tensor(shorts[rows * h :].astype(np.float32) / QA, device=dev)
            at = 0
            for t in (net.w1, net.b1, net.w2, net.b2, net.w3, net.b3):
                t.copy_(torch.tensor(floats[at : at + t.numel()].copy(), device=dev).reshape(t.shape))
                at += t.numel()
        net.zero_padding()
        print(f"starting from {path}", flush=True)
        return
    kings, start = (list(data[12:44]), 44) if magic == b"SDNNUE03" else (FLAT, 12)
    rows = (max(kings) + 1) * FEATURES
    shorts = np.frombuffer(data[start:], dtype="<i2", count=rows * h + h + BUCKETS * 4 * h)
    longs = np.frombuffer(data[start + shorts.nbytes:], dtype="<i4", count=BUCKETS * 2)
    f = lambda a, q: torch.tensor(a.astype(np.float32) / q, device=net.fb.device)
    with torch.no_grad():
        weights = f(shorts[: rows * h], QA).reshape(rows, h)
        if max(kings) == 0:
            net.factor[:FEATURES] = weights
            net.ft.zero_()
        elif kings == net.kings:
            net.ft[: net.rows] = weights
            net.factor.zero_()
        else:
            raise SystemExit(f"{path} has a different king layout")
        net.fb[:] = f(shorts[rows * h : rows * h + h], QA)
        net.ow[:] = f(shorts[rows * h + h :], QB).reshape(BUCKETS, 2, 2 * h)
        net.ob[:] = f(longs, QA * QB).reshape(BUCKETS, 2)
    net.zero_padding()
    print(f"starting from {path}", flush=True)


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
    ap.add_argument("--layers", default="", help="hidden layer sizes after the accumulator, e.g. 16,32 (format v4)")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=0, help="peak learning rate (default 0.001, or 0.0003 with --init)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--hf-repo", default="", help="for example name/stardust-nnue")
    ap.add_argument("--hours", type=float, default=0, help="train for this long instead of --epochs")
    ap.add_argument("--result-weight", type=float, default=0.1)
    ap.add_argument("--kings", choices=["buckets", "flat"], default="buckets",
                    help="king-bucketed inputs, or one set as before")
    ap.add_argument("--patience", type=int, default=3,
                    help="stop after this many epochs without a better held-out loss")
    ap.add_argument("--stream", action="store_true",
                    help="read data from disk in shuffled chunks instead of loading it all")
    ap.add_argument("--init", default="", help="network to start from, e.g. nets/stardust.nnue")
    args = ap.parse_args()
    # A warm start only needs to adjust a trained network; a full rate undoes it.
    args.lr = args.lr or (0.0003 if args.init else 0.001)
    global RESULT_WEIGHT
    RESULT_WEIGHT = args.result_weight
    timed = args.hours > 0
    if timed:
        args.epochs = 0  # recorded in the checkpoint; a timed run has no fixed count
    torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device {dev}", flush=True)

    # Data that does not fit in half the machine's memory is read from disk in
    # small shuffled chunks instead, so it can grow to billions of positions.
    ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    if not args.stream and sum(os.path.getsize(p) for p in args.data.split(",")) > ram // 2:
        args.stream = True
        print("large data: streaming from disk", flush=True)
    parts = load(args.data.split(","), args.stream)
    total = sum(len(p) for p in parts)
    held = min(HELD_OUT, total // 40 + 1)
    test = torch.from_numpy(np.array(parts[0][:held])).to(dev)
    parts[0] = parts[0][held:]
    if args.stream:
        # Small chunks from all over the data, shuffled together: near a full shuffle.
        chunks = [(p, i) for p in parts for i in range(0, len(p), STREAM_CHUNK)]
        count = total - held

        def batches():
            order = torch.randperm(len(chunks)).tolist()
            for g in range(0, len(order), STREAM_MIX):
                group = [chunks[k] for k in order[g : g + STREAM_MIX]]
                block = torch.from_numpy(np.concatenate([np.array(p[i : i + STREAM_CHUNK]) for p, i in group]))
                block = block[torch.randperm(len(block))]
                for i in range(0, len(block), args.batch):
                    yield block[i : i + args.batch].to(dev)

        where = "disk, streamed"
    else:
        train = torch.from_numpy(np.concatenate(parts))
        count = len(train)
        # Data that fits comfortably goes on the GPU; more stays in pinned host memory
        # and is copied over a batch at a time.
        room = torch.cuda.mem_get_info()[0] if dev == "cuda" else 0
        if dev == "cuda" and train.nbytes < 0.3 * room:  # room for the shuffle and the network
            train = train.to(dev)
        elif dev == "cuda":
            train = train.pin_memory()
        where = train.device

        def batches():
            order = torch.randperm(len(train), device=train.device)
            for i in range(0, len(train), args.batch):
                yield train[order[i : i + args.batch]].to(dev, non_blocking=True)
    del parts
    print(f"{count:,} positions ({count * RECORD / 2**30:.1f} GiB, on {where}), {held:,} held out",
          flush=True)

    layout = KING_LAYOUT if args.kings == "buckets" else FLAT
    kings = torch.tensor(layout, device=dev)
    layers = tuple(int(x) for x in args.layers.split(",") if x)
    net = Net(args.hidden, layout, layers).to(dev)
    if args.init:
        load_network(net, args.init)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, betas=(0.9, 0.999), eps=1e-8)

    def held_out_loss():
        with torch.no_grad():
            total = sum(loss_of(net, test[i : i + 65536], kings).item() * len(test[i : i + 65536])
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
        if state["hidden"] != args.hidden or state["epochs"] != args.epochs or state.get("kings") != layout \
                or tuple(state.get("layers", ())) != layers:
            raise SystemExit(f"{checkpoint} is for {state['hidden']} neurons and "
                             f"{state['epochs']} epochs (0 for a timed run); move it away to start afresh")
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        torch.set_rng_state(state["rng"])
        first = state["epoch"] + 1
        used = state.get("used", 0.0)
        best, stale = state.get("best", float("inf")), state.get("stale", 0)
        print(f"resuming after epoch {state['epoch']}", flush=True)
    else:
        used = 0.0  # seconds of training so far, for a timed run
        best, stale = float("inf"), 0
    budget = args.hours * 3600

    def rate(done):
        return 0.03 * args.lr + args.lr * (1 + math.cos(min(done, 1) * math.pi)) / 2

    def save_all(epoch, loss, improved=False):
        # The network file always holds the best epoch so far; the checkpoint holds
        # the latest state, to resume from.
        if hf:
            hf.wait()
        if improved:
            save(net, args.out)
        torch.save({"hidden": args.hidden, "kings": layout, "layers": layers, "epochs": args.epochs, "epoch": epoch, "loss": loss,
                    "used": used, "best": best, "stale": stale, "net": net.state_dict(), "opt": opt.state_dict(),
                    "rng": torch.get_rng_state()}, checkpoint + ".tmp")
        os.replace(checkpoint + ".tmp", checkpoint)  # never leaves half a checkpoint

    start_loss = held_out_loss()
    print(f"start: held-out loss {start_loss:.5f}", flush=True)
    if first == 1 and args.init:
        best = start_loss  # a warm start must beat the network it started from
    epoch = first
    while (used < budget) if timed else (epoch <= args.epochs):
        lr = rate(used / budget if timed else (epoch - 1) / args.epochs)
        for g in opt.param_groups:
            g["lr"] = lr
        start = time.time()
        tick, last_save = start, start
        for n, batch in enumerate(batches()):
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
            loss_of(net, batch, kings).backward()
            opt.step()
            with torch.no_grad():
                for p in net.parameters():
                    p.clamp_(-LIMIT, LIMIT)
            net.zero_padding()
        if timed:
            used += time.time() - tick
        loss = held_out_loss()
        improved = loss < best
        if improved:
            best, stale = loss, 0
        else:
            stale += 1
        save_all(epoch, loss, improved)
        lr = opt.param_groups[0]["lr"]
        print(f"epoch {epoch}: held-out loss {loss:.5f}, lr {lr:.6f}, "
              f"{time.time() - start:.0f} s" + (f", {used / 3600:.2f} h of {args.hours} used" if timed else "")
              + (", best so far" if improved else f", no better for {stale}"), flush=True)
        if hf:
            stem = name.removesuffix(".nnue")
            hf.send([(args.out, name), (args.out, f"epochs/{stem}-epoch{epoch}.nnue"),
                     (checkpoint, os.path.basename(checkpoint))],
                    f"Epoch {epoch}: held-out loss {loss:.5f}")
        epoch += 1
        if stale >= args.patience:
            print(f"stopping: no better for {stale} epochs; best held-out loss {best:.5f}", flush=True)
            break
    if best == start_loss and first == 1 and args.init:
        print(f"no epoch beat the starting network; {args.out} was not written", flush=True)
    if hf:
        hf.wait()
        print(f"saved to https://huggingface.co/{args.hf_repo}", flush=True)


if __name__ == "__main__":
    main()
