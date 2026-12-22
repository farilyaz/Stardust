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
import argparse, glob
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
# Nova (format SDNNUE05, ARCHITECTURE.md): 16 king buckets, pairwise product,
# 16 output buckets (8 by piece count x queens on the board), deep head.
# Must match NOVA_KINGS in src/nnue.rs.
NOVA_KINGS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 12, 13, 13] + [14, 14, 15, 15] * 4
NOVA_BUCKETS, NOVA_L2, NOVA_L3 = 16, 16, 32
NOVA_QP = 127  # the pairwise product's int8 scale in the engine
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
    if NOVA:  # piece-count bucket, plus 8 when a queen is on the board
        queens = (((piece == 4) | (piece == 10)) & ~empty).any(1)
        count = bits.sum(1)
        bucket = (count - 2).clamp(0, 31) // 4 + 8 * queens.long()
    score = b[:, 26] | (b[:, 27] << 8)
    score = (score - 65536 * (score >= 32768)).float() / SCALE  # signed 16-bit
    result = b[:, 28].float() / 2
    threats = threat_indices(piece, empty, flip) if THREATS else None
    return own_b, opp_b, own, opp, bucket, score, result, threats


def shift(x, dr, df):
    """[B, 8, 8] boards moved dr ranks up and df files right; what falls off is lost."""
    out = torch.zeros_like(x)
    out[:, max(dr, 0):8 + min(dr, 0), max(df, 0):8 + min(df, 0)] = \
        x[:, max(-dr, 0):8 + min(-dr, 0), max(-df, 0):8 + min(-df, 0)]
    return out


KNIGHT = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)]
KING = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
DIAGONAL, STRAIGHT = KING[1::2], KING[0::2]


def threat_indices(piece, empty, flip):
    """The pieces en prise (attacked and not defended, or attacked by a cheaper
    piece; never kings), as threat-table indices for each side, padded with
    FEATURES. The same set as `threatened` in src/nnue.rs, in the side to move's
    view, where its pawns move up the board."""
    n = len(piece)
    grid = lambda m: m.view(n, 8, 8)
    has = lambda p: grid((piece == p) & ~empty)
    free = grid(empty)

    def rays(src, dirs):
        out = torch.zeros_like(src)
        for dr, df in dirs:
            ray = shift(src, dr, df)
            out |= ray
            for _ in range(6):
                ray = shift(ray & free, dr, df)
                out |= ray
        return out

    def tiers(o, up):  # o: 0 for the side to move's pieces, 6 for the other side's
        pawns = shift(has(o), up, 1) | shift(has(o), up, -1)
        minors = pawns.clone()
        for dr, df in KNIGHT:
            minors |= shift(has(o + 1), dr, df)
        minors |= rays(has(o + 2), DIAGONAL)
        rooks = minors | rays(has(o + 3), STRAIGHT)
        every = rooks | rays(has(o + 4), DIAGONAL + STRAIGHT)
        for dr, df in KING:
            every |= shift(has(o + 5), dr, df)
        return [t.reshape(n, 64) for t in (pawns, minors, rooks, every)]

    mine, theirs = tiers(0, 1), tiers(6, -1)
    en_prise = torch.zeros_like(empty)
    for o, att, dfn in ((0, theirs, mine), (6, mine, theirs)):
        side = (piece >= o) & (piece < o + 6) & ~empty
        p = piece - o
        hanging = side & att[3] & ~dfn[3] & (p != 5)
        cheaper = side & (((p == 1) | (p == 2)) & att[0] | (p == 3) & att[1] | (p == 4) & att[2])
        en_prise |= hanging | cheaper
    sq = torch.arange(64, device=piece.device)
    own = (piece * 64 + sq).masked_fill(~en_prise, FEATURES)
    opp = ((piece + 6) % 12 * 64 + (sq ^ flip)).masked_fill(~en_prise, FEATURES)
    return own, opp


THREATS = False  # set by --threats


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
        # Threat rows start at zero: a network loaded into this one plays as before.
        self.threats = THREATS
        if THREATS:
            self.tw = torch.nn.Parameter(torch.zeros(FEATURES + 1, hidden))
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
            if self.threats:
                self.tw[FEATURES].zero_()

    def merged(self):
        """Feature weights as the engine sees them: bucket plus factor."""
        buckets = self.rows // FEATURES
        return self.ft[: self.rows] + self.factor[:FEATURES].repeat(buckets, 1)

    def forward(self, own_b, opp_b, own, opp, bucket, threats=None):
        def side(idx_b, idx, t):
            bucketed = F.embedding_bag(idx_b, self.ft, mode="sum", padding_idx=self.rows)
            shared = F.embedding_bag(idx, self.factor, mode="sum", padding_idx=FEATURES)
            if t is not None:
                shared = shared + F.embedding_bag(t, self.tw, mode="sum", padding_idx=FEATURES)
            return bucketed + shared + self.fb

        t_own, t_opp = threats if threats is not None else (None, None)
        acc = torch.cat([side(own_b, own, t_own), side(opp_b, opp, t_opp)], 1).clamp(0, 1)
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


NOVA = False  # set by --arch nova


class Nova(torch.nn.Module):
    """L1 (factorised king buckets) -> pairwise product -> per-bucket deep head
    with a skip connection, two outputs: score and its expected error."""

    def __init__(self, hidden, kings):
        super().__init__()
        self.h, self.kings, self.layers = hidden, list(kings), ("nova",)
        self.rows = (max(kings) + 1) * FEATURES
        self.ft = torch.nn.Parameter(torch.zeros(self.rows + 1, hidden))
        self.factor = torch.nn.Parameter((torch.rand(FEATURES + 1, hidden) - 0.5) * 0.2)
        self.fb = torch.nn.Parameter((torch.rand(hidden) - 0.5) * 0.1 + 0.25)
        nb, l2, l3 = NOVA_BUCKETS, NOVA_L2, NOVA_L3
        r = lambda *n: torch.nn.Parameter((torch.rand(*n) - 0.5) * 2 / math.sqrt(n[-1]))
        self.w2, self.b2 = r(nb, l2, hidden), torch.nn.Parameter(torch.zeros(nb, l2))
        self.w3, self.b3 = r(nb, l3, 2 * l2), torch.nn.Parameter(torch.zeros(nb, l3))
        self.w4, self.b4 = r(nb, 2, l3 + 2 * l2), torch.nn.Parameter(torch.zeros(nb, 2))
        self.zero_padding()

    zero_padding = Net.zero_padding
    merged = Net.merged

    def clamp_weights(self):
        with torch.no_grad():
            for t in (self.ft, self.factor, self.fb, self.w2):
                t.clamp_(-LIMIT, LIMIT)

    def forward(self, own_b, opp_b, own, opp, bucket):
        half = self.h // 2

        def side(idx_b, idx):
            x = (F.embedding_bag(idx_b, self.ft, mode="sum", padding_idx=self.rows)
                 + F.embedding_bag(idx, self.factor, mode="sum", padding_idx=FEATURES) + self.fb).clamp(0, 1)
            return x[:, :half] * x[:, half:]

        act = torch.cat([side(own_b, own), side(opp_b, opp)], 1)
        # The engine keeps floor(product * 127): train on the same grid.
        act = act + (torch.floor(act * NOVA_QP) / NOVA_QP - act).detach()
        n = len(bucket)
        y = (act @ self.w2.reshape(-1, self.h).t()).view(n, NOVA_BUCKETS, NOVA_L2)
        y = y[torch.arange(n, device=y.device), bucket] + self.b2[bucket]
        c = y.clamp(0, 1)
        d = torch.cat([c, c * c], 1)
        z = (torch.bmm(self.w3[bucket], d.unsqueeze(2)).squeeze(2) + self.b3[bucket]).clamp(0, 1)
        out = torch.bmm(self.w4[bucket], torch.cat([z, d], 1).unsqueeze(2)).squeeze(2) + self.b4[bucket]
        return out[:, 0], out[:, 1]


def save_nova(net, path):
    f32 = lambda t: t.detach().float().cpu().numpy().astype("<f4").tobytes()
    w2 = net.w2.detach().permute(0, 2, 1)  # [bucket][input][L2], for the engine's sparse product
    parts = [b"SDNNUE05", struct.pack("<I", net.h), bytes(net.kings),
             bytes([NOVA_BUCKETS, NOVA_L2, NOVA_L3, 0]),
             rounded(net.merged().clamp(-LIMIT, LIMIT), QA).astype("<i2").tobytes(),
             rounded(net.fb.clamp(-LIMIT, LIMIT), QA).astype("<i2").tobytes(),
             rounded(w2.clamp(-LIMIT, LIMIT), QB).astype("<i1").tobytes(),
             f32(net.b2), f32(net.w3), f32(net.b3), f32(net.w4), f32(net.b4)]
    with open(path, "wb") as f:
        f.write(b"".join(parts))


def load_nova(net, path):
    """Starts Nova from a Nova file, or its first layer from an SDNNUE03 network:
    each new king bucket copies the old bucket that covered the same king squares."""
    data = open(path, "rb").read()
    magic, h = data[:8], struct.unpack("<I", data[8:12])[0]
    if h != net.h:
        raise SystemExit(f"{path} has {h} neurons, not {net.h}")
    dev = net.fb.device
    t = lambda a, q: torch.tensor(a.astype(np.float32) / q, device=dev)
    if magic == b"SDNNUE05":
        if list(data[12:44]) != net.kings or tuple(data[44:47]) != (NOVA_BUCKETS, NOVA_L2, NOVA_L3):
            raise SystemExit(f"{path} has a different king layout or head")
        at = 48
        shorts = np.frombuffer(data, dtype="<i2", count=net.rows * h + h, offset=at)
        at += shorts.nbytes
        w2 = np.frombuffer(data, dtype="<i1", count=NOVA_BUCKETS * h * NOVA_L2, offset=at)
        at += w2.nbytes
        floats = np.frombuffer(data, dtype="<f4", offset=at)
        with torch.no_grad():
            net.ft[: net.rows] = t(shorts[: net.rows * h], QA).reshape(net.rows, h)
            net.factor.zero_()
            net.fb[:] = t(shorts[net.rows * h :], QA)
            net.w2[:] = t(w2, QB).reshape(NOVA_BUCKETS, h, NOVA_L2).permute(0, 2, 1)
            k = 0
            for p in (net.b2, net.w3, net.b3, net.w4, net.b4):
                p.copy_(torch.tensor(floats[k : k + p.numel()].copy(), device=dev).reshape(p.shape))
                k += p.numel()
        net.zero_padding()
        print(f"starting from {path}", flush=True)
        return
    old_kings, start = (list(data[12:44]), 44) if magic == b"SDNNUE03" else (FLAT, 12)
    rows = (max(old_kings) + 1) * FEATURES
    shorts = np.frombuffer(data, dtype="<i2", count=rows * h + h, offset=start)
    old = t(shorts[: rows * h], QA).reshape(rows, h)
    with torch.no_grad():
        net.factor.zero_()
        done = set()
        for slot in range(32):
            nb, ob = net.kings[slot], old_kings[slot]
            if nb not in done:
                net.ft[nb * FEATURES : (nb + 1) * FEATURES] = old[ob * FEATURES : (ob + 1) * FEATURES]
                done.add(nb)
        net.fb[:] = t(shorts[rows * h :], QA)
    net.zero_padding()
    print(f"first layer from {path} ({magic.decode()}); the head starts fresh", flush=True)


RESULT_WEIGHT = 0.1  # share of the game result in the target; set by --result-weight
HARD = 0.0  # extra weight on the positions the network gets most wrong; set by --hard


def loss_of(net, rec, kings, train=False):
    own_b, opp_b, own, opp, bucket, score, result, threats = decode(rec, kings, net.rows)
    x, u = net(own_b, opp_b, own, opp, bucket, threats) if threats is not None else net(own_b, opp_b, own, opp, bucket)
    target = (1 - RESULT_WEIGHT) * torch.sigmoid(score) + RESULT_WEIGHT * result
    guess = torch.sigmoid(x)
    error = (x - score).abs().clamp(max=1).detach()
    per = (guess - target) ** 2
    if train and HARD > 0:
        # Hard-example weighting: each position counts 1 + HARD * (its error / the batch's
        # mean error), normalised to a mean of 1, so the step size is unchanged but the
        # gradient leans towards the positions the network currently misjudges.
        miss = (guess - target).abs().detach()
        w = 1 + HARD * miss / (miss.mean() + 1e-9)
        per = per * (w / w.mean())
    return (per + U * (u - error) ** 2).mean()


def rounded(x, scale):
    """Rounds halves away from zero, as Rust does."""
    x = x.detach().double().cpu() * scale
    return (torch.sign(x) * torch.floor(x.abs() + 0.5)).numpy()


def save(net, path):
    if isinstance(net, Nova):
        return save_nova(net, path)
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
    threat = [rounded(net.tw[:FEATURES].clamp(-LIMIT, LIMIT), QA).astype("<i2").tobytes()] if net.threats else []
    parts = [
        b"SDNNUE06" if net.threats else b"SDNNUE03",
        struct.pack("<I", h),
        bytes(net.kings),
        rounded(net.merged().clamp(-LIMIT, LIMIT), QA).astype("<i2").tobytes(),
        *threat,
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
    kings, start = (list(data[12:44]), 44) if magic in (b"SDNNUE03", b"SDNNUE06") else (FLAT, 12)
    rows = (max(kings) + 1) * FEATURES
    if magic == b"SDNNUE06":  # the threat table follows the feature weights
        if not net.threats:
            raise SystemExit(f"{path} has threat inputs; train it with --threats")
        tw = np.frombuffer(data[start + rows * h * 2:], dtype="<i2", count=FEATURES * h)
        with torch.no_grad():
            net.tw[:FEATURES] = torch.tensor(tw.astype(np.float32) / QA, device=net.fb.device).reshape(FEATURES, h)
        data = data[:start + rows * h * 2] + data[start + rows * h * 2 + tw.nbytes:]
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
    ap.add_argument("--data", default="", help="binary files, separated by commas (or --watch)")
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
    ap.add_argument("--hard", type=float, default=0,
                    help="hard-example weighting: 0 off; 1 gives a position with twice the mean error 1.5x the weight")
    ap.add_argument("--kings", choices=["buckets", "flat"], default="buckets",
                    help="king-bucketed inputs, or one set as before")
    ap.add_argument("--patience", type=int, default=3,
                    help="stop after this many epochs without a better held-out loss")
    ap.add_argument("--stream", action="store_true",
                    help="read data from disk in shuffled chunks instead of loading it all")
    ap.add_argument("--arch", choices=["v3", "nova"], default="v3",
                    help="nova: the SDNNUE05 network of ARCHITECTURE.md")
    ap.add_argument("--init", default="", help="network to start from, e.g. nets/stardust.nnue")
    ap.add_argument("--watch", default="",
                    help="a glob of .bin shards that grows while training (converters adding to it); "
                         "each epoch samples --epoch-positions from every shard finished so far")
    ap.add_argument("--epoch-positions", type=int, default=100_000_000)
    ap.add_argument("--threats", action="store_true",
                    help="add threat inputs (pieces en prise; an SDNNUE06 file)")
    ap.add_argument("--ema", type=float, default=0.9995,
                    help="decay of the weight average kept beside the weights (0: none)")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads for PyTorch (0: its default)")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    if args.watch:
        while not glob.glob(args.watch):
            print(f"waiting for the first shard of {args.watch}", flush=True)
            time.sleep(30)
        args.data = sorted(glob.glob(args.watch))[0]
        args.stream = True
    # A warm start only needs to adjust a trained network; a full rate undoes it.
    args.lr = args.lr or (0.0003 if args.init else 0.001)
    global RESULT_WEIGHT, NOVA, HARD, THREATS
    RESULT_WEIGHT = args.result_weight
    HARD = args.hard
    NOVA = args.arch == "nova"
    THREATS = args.threats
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
    if args.watch:
        # Shards keep arriving: each epoch maps any new ones and samples chunks from all of them.
        first_path = args.data
        maps = {first_path: parts[0]}
        count = total - held

        def batches():
            nonlocal count
            for path in sorted(glob.glob(args.watch)):
                if path not in maps:
                    n = os.path.getsize(path) // RECORD
                    maps[path] = np.memmap(path, dtype=np.uint8, mode="r", shape=(n, RECORD))
            chunks = [(p, i) for p in maps.values() for i in range(0, len(p), STREAM_CHUNK)]
            count = sum(len(p) for p in maps.values())
            print(f"{len(maps)} shards, {count:,} positions so far", flush=True)
            order = torch.randperm(len(chunks))[: max(1, args.epoch_positions // STREAM_CHUNK)].tolist()
            for g in range(0, len(order), STREAM_MIX):
                group = [chunks[k] for k in order[g : g + STREAM_MIX]]
                block = torch.from_numpy(np.concatenate([np.array(p[i : i + STREAM_CHUNK]) for p, i in group]))
                block = block[torch.randperm(len(block))]
                for i in range(0, len(block), args.batch):
                    yield block[i : i + args.batch].to(dev)

        where = "disk, growing shards"
    elif args.stream:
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

    layout = NOVA_KINGS if NOVA else KING_LAYOUT if args.kings == "buckets" else FLAT
    kings = torch.tensor(layout, device=dev)
    layers = ("nova",) if NOVA else tuple(int(x) for x in args.layers.split(",") if x)
    net = (Nova(args.hidden, layout) if NOVA else Net(args.hidden, layout, layers)).to(dev)
    if args.init:
        (load_nova if NOVA else load_network)(net, args.init)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, betas=(0.9, 0.999), eps=1e-8)

    # Weight averaging: an exponential moving average of the weights, which sits
    # nearer the middle of the valley than the last step does. Each epoch both are
    # scored on the held-out positions and the better one is kept.
    params = [p for p in net.parameters()]
    ema = [p.detach().clone() for p in params] if args.ema > 0 else None

    def swap_in_ema():
        with torch.no_grad():
            for p, e in zip(params, ema):
                t = p.detach().clone()
                p.copy_(e)
                e.copy_(t)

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
        # the latest state, to resume from. Hard-example training minimises a weighted
        # loss, so the plain held-out loss cannot pick its best epoch: keep the latest.
        if hf:
            hf.wait()
        if improved or HARD > 0:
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
            loss_of(net, batch, kings, train=True).backward()
            opt.step()
            if isinstance(net, Nova):
                net.clamp_weights()  # only the integer layers; the head is float
            else:
                with torch.no_grad():
                    for p in net.parameters():
                        p.clamp_(-LIMIT, LIMIT)
            net.zero_padding()
            if ema is not None:
                with torch.no_grad():
                    torch._foreach_lerp_(ema, [p.detach() for p in params], 1 - args.ema)
        if timed:
            used += time.time() - tick
        loss = held_out_loss()
        if ema is not None:
            swap_in_ema()
            ema_loss = held_out_loss()
            if ema_loss < loss:
                print(f"epoch {epoch}: averaged weights {ema_loss:.5f} beat the last step's {loss:.5f}", flush=True)
                loss = ema_loss  # keep the average in the network; the last step goes to `ema`
                for p, e in zip(params, ema):
                    e.copy_(p.detach())
            else:
                swap_in_ema()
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
