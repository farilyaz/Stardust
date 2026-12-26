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
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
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


NOVA = False  # set by --arch nova
MENTOR = False  # set by --arch mentor


class Nova(torch.nn.Module):
    """L1 (factorised king buckets) -> pairwise product -> per-bucket deep head
    with a skip connection, two outputs: score and its expected error."""

    def __init__(self, hidden, kings, l4=0):
        super().__init__()
        self.h, self.kings, self.layers, self.l4 = hidden, list(kings), ("nova", l4) if l4 else ("nova",), l4
        self.rows = (max(kings) + 1) * FEATURES
        self.ft = torch.nn.Parameter(torch.zeros(self.rows + 1, hidden))
        self.factor = torch.nn.Parameter((torch.rand(FEATURES + 1, hidden) - 0.5) * 0.2)
        self.fb = torch.nn.Parameter((torch.rand(hidden) - 0.5) * 0.1 + 0.25)
        nb, l2, l3 = NOVA_BUCKETS, NOVA_L2, NOVA_L3
        r = lambda *n: torch.nn.Parameter((torch.rand(*n) - 0.5) * 2 / math.sqrt(n[-1]))
        self.w2, self.b2 = r(nb, l2, hidden), torch.nn.Parameter(torch.zeros(nb, l2))
        self.w3, self.b3 = r(nb, l3, 2 * l2), torch.nn.Parameter(torch.zeros(nb, l3))
        if l4:  # a third hidden layer, between L3 and the output
            self.w5, self.b5 = r(nb, l4, l3), torch.nn.Parameter(torch.zeros(nb, l4))
        self.w4, self.b4 = r(nb, 2, (l4 or l3) + 2 * l2), torch.nn.Parameter(torch.zeros(nb, 2))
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
        if self.l4:
            z = (torch.bmm(self.w5[bucket], z.unsqueeze(2)).squeeze(2) + self.b5[bucket]).clamp(0, 1)
        out = torch.bmm(self.w4[bucket], torch.cat([z, d], 1).unsqueeze(2)).squeeze(2) + self.b4[bucket]
        self.busy = (act > 0).float().mean().detach()  # share of L2's inputs the engine must visit
        return out[:, 0], out[:, 1]


def save_nova(net, path):
    f32 = lambda t: t.detach().float().cpu().numpy().astype("<f4").tobytes()
    w2 = net.w2.detach().permute(0, 2, 1)  # [bucket][input][L2], for the engine's sparse product
    parts = [b"SDNNUE05", struct.pack("<I", net.h), bytes(net.kings),
             bytes([NOVA_BUCKETS, NOVA_L2, NOVA_L3, getattr(net, "l4", 0)]),
             rounded(net.merged().clamp(-LIMIT, LIMIT), QA).astype("<i2").tobytes(),
             rounded(net.fb.clamp(-LIMIT, LIMIT), QA).astype("<i2").tobytes(),
             rounded(w2.clamp(-LIMIT, LIMIT), QB).astype("<i1").tobytes(),
             f32(net.b2), f32(net.w3), f32(net.b3),
             *([f32(net.w5), f32(net.b5)] if getattr(net, "l4", 0) else []), f32(net.w4), f32(net.b4)]
    with open(path, "wb") as f:
        f.write(b"".join(parts))


def save_tide(net, path):
    """An SDNNUE08 file: a Nova file (the fast network) after a short header, then the slow network."""
    f32 = lambda t: t.detach().float().cpu().numpy().astype("<f4").tobytes()
    save_nova(net, path + ".fast")
    fast = open(path + ".fast", "rb").read()
    os.remove(path + ".fast")
    rows = net.ss[:256].view(4, 64, net.slow)[[0, 2]]  # own pawns, other pawns
    parts = [b"SDNNUE08", struct.pack("<5I", net.slow, net.neck, int(net.gate), int(net.scales), len(fast)), fast,
             f32(rows + net.sp[:256].view(4, 64, net.slow)[[0, 2]]), f32(net.sb), f32(net.s2.weight.t()), f32(net.s2.bias)]
    for on, layer in ((net.gate, "sg"), (net.scales, "sl")):
        if on:
            parts += [f32(getattr(net, layer).weight.t()), f32(getattr(net, layer).bias)]
    with open(path + ".tmp", "wb") as f:
        f.write(b"".join(parts))
    os.replace(path + ".tmp", path)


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
        if list(data[12:44]) != net.kings or tuple(data[44:48]) != (NOVA_BUCKETS, NOVA_L2, NOVA_L3, net.l4):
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
            for p in (net.b2, net.w3, net.b3, *((net.w5, net.b5) if net.l4 else ()), net.w4, net.b4):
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


SLOW_PAIRS = 32 * 4 * 64  # own king square (32, mirrored) x (own pawn, own king, other pawn, other king) x square


def quiet_moves(rec, tables):
    """Every quiet move of the side to move, castling apart and pins ignored:
    (position, piece kind 0-5, from, to), squares as that side sees them."""
    rays, knights, uses = tables
    b = rec.long()
    n, dev = len(b), b.device
    squares = torch.zeros(n, dtype=torch.long, device=dev)
    for i in range(8):
        squares |= b[:, i] << (8 * i)
    bits = ((squares.unsqueeze(1) >> torch.arange(64, device=dev)) & 1).bool()
    who, sq = bits.nonzero(as_tuple=True)
    first = bits.sum(1).cumsum(0) - bits.sum(1)
    slot = torch.arange(len(who), device=dev) - first[who]
    byte = b[who, 8 + slot // 2]
    kind = torch.where(slot % 2 == 0, byte & 15, byte >> 4)
    full = torch.cat([bits, torch.ones(n, 1, dtype=torch.bool, device=dev)], 1)  # off the board: blocked
    own = kind < 6
    who, sq, kind = who[own], sq[own], kind[own]
    seen = rays[sq]  # [pieces, 8, 7]
    free = (~full[who.view(-1, 1, 1), seen]).cumprod(2).bool()
    ok = free & uses[kind].unsqueeze(2)
    far = torch.arange(7, device=dev)
    ok &= ~(kind == 5).view(-1, 1, 1) | (far == 0)
    pawn = (kind == 0).view(-1, 1, 1)
    up = torch.zeros(8, dtype=torch.bool, device=dev)
    up[0] = True  # straight up the board, two squares from the second rank
    step = (far == 0) | ((far == 1) & (sq // 8 == 1).view(-1, 1, 1))
    ok = torch.where(pawn, free & up.view(1, 8, 1) & step & (sq // 8 != 6).view(-1, 1, 1), ok)
    ok &= (kind != 1).view(-1, 1, 1)
    p, d, k = ok.nonzero(as_tuple=True)
    jump = ~full[who.unsqueeze(1), knights[sq]] & (kind == 1).unsqueeze(1)
    q, j = jump.nonzero(as_tuple=True)
    at = torch.cat([p, q])
    return who[at], kind[at], sq[at], torch.cat([seen[p, d, k], knights[sq[q], j]])


class Tide(torch.nn.Module):
    """Two networks on two clocks (RESEARCH-V4.md). The slow one reads only pawns and kings, which
    change seldom, so the engine keeps its answers in a table. It writes settings for the fast one:
    a factor for every product of the first layer (`gate`), and weights of the head (`head`)."""

    def __init__(self, hidden, kings, slow=256, gate=True, head=True, moves="", neck=0, scales=False, sees="kings"):
        super().__init__()
        self.h, self.kings, self.slow, self.gate, self.head = hidden, list(kings), slow, gate, head
        self.moves, self.tables = moves, None
        self.scales, self.sees = scales, sees
        self.layers = ("tide", slow, int(gate), int(head), moves, neck, int(scales), sees)
        self.rows = (max(kings) + 1) * FEATURES
        self.ft = torch.nn.Parameter(torch.zeros(self.rows + 1, hidden))
        self.factor = torch.nn.Parameter((torch.rand(FEATURES + 1, hidden) - 0.5) * 0.2)
        self.fb = torch.nn.Parameter((torch.rand(hidden) - 0.5) * 0.1 + 0.25)
        nb, l2, l3 = NOVA_BUCKETS, NOVA_L2, NOVA_L3
        r = lambda *n: torch.nn.Parameter((torch.rand(*n) - 0.5) * 2 / math.sqrt(n[-1]))
        z = lambda *n: torch.nn.Parameter(torch.zeros(*n))
        self.w2, self.b2 = r(nb, l2, hidden), z(nb, l2)
        self.w3, self.b3 = r(nb, l3, 2 * l2), z(nb, l3)
        self.w4, self.b4 = r(nb, 2, l3 + 2 * l2), z(nb, 2)
        # The slow network: one row a (king square, pawn or king) pair and one shared by all
        # king squares, then a hidden layer. Its outputs start at zero: no change at first.
        self.sp = z(SLOW_PAIRS + 1, slow)
        self.ss = torch.nn.Parameter((torch.rand(4 * 64 + 1, slow) - 0.5) * 0.2)
        self.sb = torch.nn.Parameter(torch.full((slow,), 0.25))
        # `neck`: the slow network's own answer is this narrow, which makes writing the settings
        # cheap; without it the second layer is as wide as the first and added to it.
        self.neck, self.s2 = neck, torch.nn.Linear(slow, neck or slow)
        slow = neck or slow
        if gate:
            self.sg = torch.nn.Linear(slow, hidden // 2)
            torch.nn.init.zeros_(self.sg.weight), torch.nn.init.zeros_(self.sg.bias)
        if head:
            self.sh = torch.nn.Linear(2 * slow, l3 * (2 * l2 + 1))
            torch.nn.init.zeros_(self.sh.weight), torch.nn.init.zeros_(self.sh.bias)
        if scales:  # a factor for each of L2's 32 outputs and L3's 32 sums, and 32 shifts of those
            self.sl = torch.nn.Linear(2 * slow, 2 * l2 + 2 * l3)
            torch.nn.init.zeros_(self.sl.weight), torch.nn.init.zeros_(self.sl.bias)
        if moves:  # a score for every (piece kind, from) and (piece kind, to), to order quiet moves by
            self.table = z(768)
            if moves in ("slow", "all"):
                self.sm = torch.nn.Linear(2 * slow, 768)
            if moves == "all":  # and the first layer's products: what the whole position could add
                self.fm = torch.nn.Linear(hidden, 768)
        self.zero_padding()

    merged = Net.merged

    def order_loss(self, rec):
        """How surprised the move table is by the quiet move played, and how often it had it first."""
        if self.tables is None:
            self.tables = move_tables(rec.device)
        known = rec[:, 31] == 1
        rec = rec[known]
        t = self.table.expand(len(rec), -1)
        if self.moves in ("slow", "all"):
            t = t + self.sm(self.seen[0][known])
        if self.moves == "all":
            t = t + self.fm(self.seen[1][known])
        who, kind, sq, to = quiet_moves(rec, self.tables)
        x = t[who, kind * 64 + sq] + t[who, 384 + kind * 64 + to]
        played = (sq == rec[who, 29]) & (to == rec[who, 30])
        n = len(rec)
        top = torch.full((n,), -1e9, device=x.device, dtype=x.dtype).scatter_reduce(0, who, x.detach(), "amax")
        total = torch.zeros(n, device=x.device, dtype=x.dtype).index_add(0, who, torch.exp(x - top[who])).log() + top
        found = torch.zeros(n, device=x.device, dtype=torch.bool)
        found[who[played]] = True
        mine = torch.zeros(n, device=x.device, dtype=x.dtype).index_add(0, who[played], x[played])
        loss = (total - mine)[found]
        self.first = ((mine >= top) & found).float().sum() / found.sum().clamp(min=1)
        self.known = found.float().mean()
        return loss.mean()

    def zero_padding(self):
        Net.zero_padding(self)
        with torch.no_grad():
            self.sp[SLOW_PAIRS].zero_()
            self.ss[4 * 64].zero_()

    def clamp_weights(self):
        with torch.no_grad():
            for t in (self.ft, self.factor, self.fb, self.w2):
                t.clamp_(-LIMIT, LIMIT)

    def think(self, idx):
        """The slow network for one side's view, from its plain feature indices [B, 64]."""
        kind = idx // 64
        which = torch.full_like(kind, 4)
        for k, piece in enumerate((0, 5, 6, 11)):
            if piece % 6 == 5 and self.sees == "pawns":
                continue
            which = torch.where(kind == piece, k, which)
        keep = which < 4
        sq = idx % 64
        king = (torch.where(which == 1, sq, 0)).sum(1, keepdim=True)
        king = king // 8 * 4 + king % 8  # 0 when it sees only pawns
        at = which * 64 + sq
        shared = torch.where(keep, at, 4 * 64)
        paired = torch.where(keep, king * 256 + at, SLOW_PAIRS)
        x = (F.embedding_bag(paired, self.sp, mode="sum", padding_idx=SLOW_PAIRS)
             + F.embedding_bag(shared, self.ss, mode="sum", padding_idx=4 * 64) + self.sb).clamp(0, 1)
        y = self.s2(x)
        return F.leaky_relu(y, 0.05) if self.neck else x + y.clamp(0, 1)

    def forward(self, own_b, opp_b, own, opp, bucket):
        half, l2, l3 = self.h // 2, NOVA_L2, NOVA_L3
        mine, theirs = self.think(own), self.think(opp)

        def side(idx_b, idx, slow):
            x = (F.embedding_bag(idx_b, self.ft, mode="sum", padding_idx=self.rows)
                 + F.embedding_bag(idx, self.factor, mode="sum", padding_idx=FEATURES) + self.fb).clamp(0, 1)
            x = x[:, :half] * x[:, half:]
            if not self.gate:
                return x
            g = (1 + self.sg(slow)).clamp(0, 255 / 64)
            g = g + (torch.round(g * 64) / 64 - g).detach()  # as the engine keeps it
            return (x * g).clamp(0, 1)

        act = torch.cat([side(own_b, own, mine), side(opp_b, opp, theirs)], 1)
        self.seen = torch.cat([mine, theirs], 1), act
        act = act + (torch.floor(act * NOVA_QP) / NOVA_QP - act).detach()
        n = len(bucket)
        y = (act @ self.w2.reshape(-1, self.h).t()).view(n, NOVA_BUCKETS, l2)
        y = y[torch.arange(n, device=y.device), bucket] + self.b2[bucket]
        c = y.clamp(0, 1)
        d = torch.cat([c, c * c], 1)
        w3, b3 = self.w3[bucket], self.b3[bucket]
        if self.head:
            more = self.sh(torch.cat([mine, theirs], 1)).view(n, l3, 2 * l2 + 1)
            w3, b3 = w3 + more[:, :, :-1], b3 + more[:, :, -1]
        if self.scales:
            t = self.sl(torch.cat([mine, theirs], 1))
            d = d * (1 + t[:, : 2 * l2]).clamp(0, 4)
        z = torch.bmm(w3, d.unsqueeze(2)).squeeze(2) + b3
        if self.scales:
            z = z * (1 + t[:, 2 * l2 : 2 * l2 + l3]).clamp(0, 4) + t[:, 2 * l2 + l3 :]
        z = z.clamp(0, 1)
        out = torch.bmm(self.w4[bucket], torch.cat([z, d], 1).unsqueeze(2)).squeeze(2) + self.b4[bucket]
        self.busy = (act > 0).float().mean().detach()
        return out[:, 0], out[:, 1]


RELATIONS, RELATION_WIDTH = 12 * 12 * 64, 128  # must match src/nnue.rs
RELATION_LIMIT = 127 / QA  # the relation weights are int8 in the engine
KNIGHT = (1, 7)


def move_tables(device):
    """Squares by direction, for `relations`: rays[64][8][7] and knights[64][8], with 64
    for off the board, and which of the 8 directions each of the 12 pieces uses."""
    steps = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]  # rank, file
    jumps = [(2, 1), (1, 2), (-1, 2), (-2, 1), (-2, -1), (-1, -2), (1, -2), (2, -1)]
    at = lambda r, f: r * 8 + f if 0 <= r < 8 and 0 <= f < 8 else 64
    rays = [[[at(s // 8 + r * n, s % 8 + f * n) for n in range(1, 8)] for r, f in steps] for s in range(64)]
    knights = [[at(s // 8 + r, s % 8 + f) for r, f in jumps] for s in range(64)]
    every, straight, slanted = [1] * 8, [1, 0] * 4, [0, 1] * 4
    up, down = [0, 1, 0, 0, 0, 0, 0, 1], [0, 0, 0, 1, 0, 1, 0, 0]  # own pawns attack up the board
    uses = [up, every, slanted, straight, every, every, down, every, slanted, straight, every, every]
    t = lambda x: torch.tensor(x, device=device)
    return t(rays), t(knights), t(uses).bool()


def relations(rec, tables):
    """Every attacked or defended piece, as rows of the relation table for both sides:
    (rows for the side to move, rows for the other, where each position's rows start)."""
    rays, knights, uses = tables
    b = rec.long()
    n, dev = len(b), b.device
    squares = torch.zeros(n, dtype=torch.long, device=dev)
    for i in range(8):
        squares |= b[:, i] << (8 * i)
    bits = ((squares.unsqueeze(1) >> torch.arange(64, device=dev)) & 1).bool()
    who, sq = bits.nonzero(as_tuple=True)  # in order of position, then square, as the record is
    first = bits.sum(1).cumsum(0) - bits.sum(1)
    slot = torch.arange(len(who), device=dev) - first[who]
    byte = b[who, 8 + slot // 2]
    kind = torch.where(slot % 2 == 0, byte & 15, byte >> 4)
    board = torch.full((n, 65), 12, dtype=torch.long, device=dev)  # 12: empty, or off the board
    board[who, sq] = kind
    seen = rays[sq]  # [pieces, 8, 7]
    hit = board[who.view(-1, 1, 1), seen] != 12
    dist = hit.int().argmax(2)  # the first piece on each ray, if any
    to = seen.gather(2, dist.unsqueeze(2)).squeeze(2)
    ok = hit.any(2) & uses[kind]
    short = (kind % 6 == 0) | (kind % 6 == 5)  # pawns and kings reach one square
    ok &= ~short.unsqueeze(1) | (dist == 0)
    jumper = ((kind == KNIGHT[0]) | (kind == KNIGHT[1])).unsqueeze(1)
    to = torch.where(jumper, knights[sq], to)
    ok = torch.where(jumper, board[who.unsqueeze(1), to] != 12, ok)
    piece, way = ok.nonzero(as_tuple=True)
    who, by, to = who[piece], kind[piece], to[piece, way]
    victim = board[who, to]
    other = lambda k: (k + 6) % 12
    own = (by * 12 + victim) * 64 + to
    opp = (other(by) * 12 + other(victim)) * 64 + (to ^ b[who, 24])
    count = torch.bincount(who, minlength=n)
    return own, opp, count.cumsum(0) - count


class Doubletake(Net):
    """The SDNNUE03 network as a glance, and a second look: which piece attacks or defends
    which, and a deep head over that and the first layer, added to the glance (DOUBLETAKE.md)."""

    def __init__(self, hidden, kings, freeze=False):
        super().__init__(hidden, kings)
        self.frozen = freeze
        if freeze:
            for p in self.parameters():
                p.requires_grad_(False)
        nb, l2, l3, w = BUCKETS, NOVA_L2, NOVA_L3, RELATION_WIDTH
        r = lambda scale, *n: torch.nn.Parameter((torch.rand(*n) * 2 - 1) * scale)
        z = lambda *n: torch.nn.Parameter(torch.zeros(*n))
        self.rw, self.rb = r(0.1, RELATIONS, w), torch.nn.Parameter(torch.full((w,), 0.25))
        self.w2 = r(0.1, nb, l2, 2 * hidden + w)
        self.b2 = torch.nn.Parameter(torch.full((nb, l2), 0.25))
        self.w3, self.b3 = r(0.25, nb, l3, 2 * l2), z(nb, l3)
        self.w4, self.b4 = z(nb, 2, l3 + 2 * l2), z(nb, 2)  # at first it changes nothing
        self.tables = None

    def second(self):
        return [self.rw, self.rb, self.w2, self.b2, self.w3, self.b3, self.w4, self.b4]

    def clamp_weights(self):
        with torch.no_grad():
            if not self.frozen:
                for p in (self.ft, self.factor, self.fb, self.ow, self.ob):
                    p.clamp_(-LIMIT, LIMIT)
            self.rw.clamp_(-RELATION_LIMIT, RELATION_LIMIT)
            for p in (self.rb, self.w2):
                p.clamp_(-LIMIT, LIMIT)

    def both(self, rec, own_b, opp_b, own, opp, bucket):
        """The glance's score and expected error, then the second look's."""
        def side(idx_b, idx):
            return (F.embedding_bag(idx_b, self.ft, mode="sum", padding_idx=self.rows)
                    + F.embedding_bag(idx, self.factor, mode="sum", padding_idx=FEATURES) + self.fb)

        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.frozen):
            acc = torch.cat([side(own_b, own), side(opp_b, opp)], 1).clamp(0, 1)
            act = acc * acc
            x = (act.unsqueeze(1) * self.ow[bucket]).sum(2) + self.ob[bucket]
        if self.tables is None:
            self.tables = move_tables(rec.device)
        rows_own, rows_opp, starts = relations(rec, self.tables)

        def related(rows):
            v = (F.embedding_bag(rows, self.rw, starts, mode="sum") + self.rb).clamp(0, 1)
            return v[:, : RELATION_WIDTH // 2] * v[:, RELATION_WIDTH // 2 :]

        inp = torch.cat([act, related(rows_own), related(rows_opp)], 1)
        inp = inp + (torch.floor(inp * NOVA_QP) / NOVA_QP - inp).detach()  # the engine's int8 grid
        n = len(bucket)
        y = (inp @ self.w2.reshape(-1, inp.shape[1]).t()).view(n, BUCKETS, NOVA_L2)
        y = y[torch.arange(n, device=y.device), bucket] + self.b2[bucket]
        c = y.clamp(0, 1)
        d = torch.cat([c, c * c], 1)
        z = (torch.bmm(self.w3[bucket], d.unsqueeze(2)).squeeze(2) + self.b3[bucket]).clamp(0, 1)
        more = torch.bmm(self.w4[bucket], torch.cat([z, d], 1).unsqueeze(2)).squeeze(2) + self.b4[bucket]
        return x[:, 0], x[:, 1], x[:, 0] + more[:, 0], x[:, 1] + more[:, 1]


def save_doubletake(net, path):
    f32 = lambda t: t.detach().float().cpu().numpy().astype("<f4").tobytes()
    glance = plain_bytes(net)
    parts = [b"SDNNUE07", glance[8:],
             rounded(net.rw.clamp(-RELATION_LIMIT, RELATION_LIMIT), QA).astype("<i1").tobytes(),
             rounded(net.rb.clamp(-LIMIT, LIMIT), QA).astype("<i2").tobytes(),
             rounded(net.w2.permute(0, 2, 1).clamp(-LIMIT, LIMIT), QB).astype("<i1").tobytes()]
    parts += [f32(t) for t in (net.b2, net.w3, net.b3, net.w4, net.b4)]
    with open(path, "wb") as f:
        f.write(b"".join(parts))


def load_doubletake(net, path):
    """Starts from a Doubletake file, or takes an SDNNUE03 network as the glance."""
    data = open(path, "rb").read()
    if data[:8] != b"SDNNUE07":
        return load_network(net, path)
    h, l2, w = net.h, NOVA_L2, RELATION_WIDTH
    glance = 44 + (net.rows * h + h + BUCKETS * 4 * h) * 2 + BUCKETS * 8
    load_network(net, path, b"SDNNUE03" + data[8:glance])
    at = glance

    def take(dtype, n):
        nonlocal at
        a = np.frombuffer(data, dtype=dtype, count=n, offset=at)
        at += a.nbytes
        return torch.tensor(a.astype(np.float32), device=net.fb.device)

    with torch.no_grad():
        net.rw[:] = take("<i1", RELATIONS * w).reshape(RELATIONS, w) / QA
        net.rb[:] = take("<i2", w) / QA
        net.w2[:] = take("<i1", BUCKETS * (2 * h + w) * l2).reshape(BUCKETS, 2 * h + w, l2).permute(0, 2, 1) / QB
        for p in (net.b2, net.w3, net.b3, net.w4, net.b4):
            p.copy_(take("<f4", p.numel()).reshape(p.shape))
    if at != len(data):
        raise SystemExit(f"{path} has the wrong length")


RESULT_WEIGHT = 0.1  # share of the game result in the target; set by --result-weight
ORDER = 0.0005  # weight of the move table's loss beside the score's; set by --order-weight
HARD = 0.0  # extra weight on the positions the network gets most wrong; set by --hard


def blocks(chunks):
    """The chunks (array, start) in order, STREAM_MIX to a block. The next block is copied
    while the GPU works on this one: copied in between, it left the GPU idle half the time."""
    def read(g):
        group = [p[i : i + STREAM_CHUNK] for p, i in chunks[g : g + STREAM_MIX]]
        ends = np.cumsum([len(c) for c in group])
        out = np.empty((ends[-1], RECORD), dtype=np.uint8)

        def copy(k):
            out[ends[k] - len(group[k]) : ends[k]] = group[k]

        list(copiers.map(copy, range(len(group)), chunksize=64))
        return torch.from_numpy(out)

    with ThreadPoolExecutor(1) as ahead, ThreadPoolExecutor(6) as copiers:
        coming = ahead.submit(read, 0) if chunks else None
        for g in range(STREAM_MIX, len(chunks) + STREAM_MIX, STREAM_MIX):
            block = coming.result()
            coming = ahead.submit(read, g) if g < len(chunks) else None
            yield block


def loss_of(net, rec, kings, train=False):
    own_b, opp_b, own, opp, bucket, score, result = decode(rec, kings, net.rows)
    if isinstance(net, Doubletake):
        target = (1 - RESULT_WEIGHT) * torch.sigmoid(score) + RESULT_WEIGHT * result
        gx, gu, x, u = net.both(rec, own_b, opp_b, own, opp, bucket)
        per = lambda x, u: ((torch.sigmoid(x) - target) ** 2
                            + U * (u - (x - score).abs().clamp(max=1).detach()) ** 2)
        thought = per(x, u)
        if train:
            # Search looks again when its window is within the glance's expected error,
            # which happens in proportion to that error: weigh the positions the same way.
            w = gu.detach().clamp(0.01, 1)
            thought = thought * (w / w.mean())
        return thought.mean() if net.frozen else (per(gx, gu).mean() + thought.mean()) / 2
    x, u = net(rec, own) if MENTOR else net(own_b, opp_b, own, opp, bucket)
    order = 0
    if getattr(net, "moves", ""):
        cost = net.order_loss(rec)
        net.surprise = cost.detach()
        order = ORDER * cost if train else 0  # the loss reported is of the score alone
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
    return (per + U * (u - error) ** 2).mean() + order


def rounded(x, scale):
    """Rounds halves away from zero, as Rust does."""
    x = x.detach().double().cpu() * scale
    return (torch.sign(x) * torch.floor(x.abs() + 0.5)).numpy()


def save(net, path):
    if isinstance(net, Tide) and net.neck and net.sees == "pawns" and not net.head:
        return save_tide(net, path)
    if MENTOR or isinstance(net, Tide):  # no engine format: the plain weights
        with open(path + ".tmp", "wb") as f:
            torch.save({"dim": getattr(net, "dim", None), "kings": getattr(net, "kings", None), "layers": net.layers if isinstance(net, Tide) else None, "net": {k: v.cpu() for k, v in net.state_dict().items()}}, f)
        return os.replace(path + ".tmp", path)
    if isinstance(net, Doubletake):
        return save_doubletake(net, path)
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
    with open(path, "wb") as f:
        f.write(plain_bytes(net))


def plain_bytes(net):
    """An SDNNUE03 file."""
    return b"".join([
        b"SDNNUE03",
        struct.pack("<I", net.h),
        bytes(net.kings),
        rounded(net.merged().clamp(-LIMIT, LIMIT), QA).astype("<i2").tobytes(),
        rounded(net.fb, QA).astype("<i2").tobytes(),
        rounded(net.ow, QB).astype("<i2").tobytes(),  # bucket, output, stm half then other half
        rounded(net.ob, QA * QB).astype("<i4").tobytes(),
    ])


def load_network(net, path, data=None):
    """Starts from a saved network. One-bucket files fill the shared factor table;
    files with the same king layout fill the bucket table."""
    data = data or open(path, "rb").read()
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
    ap.add_argument("--arch", choices=["v3", "nova", "tide", "doubletake", "mentor"], default="v3",
                    help="nova: the SDNNUE05 network of ARCHITECTURE.md; doubletake: SDNNUE07, DOUBLETAKE.md; "
                         "mentor: the transformer of MENTOR.md, --hidden 128, 256 or 384 wide")
    ap.add_argument("--l4", type=int, default=0, help="nova: neurons in a third hidden layer (0: none)")
    ap.add_argument("--slow", type=int, default=256, help="tide: width of the slow network")
    ap.add_argument("--neck", type=int, default=0, help="tide: width of the slow network's answer (0: as wide as --slow)")
    ap.add_argument("--sees", choices=["kings", "pawns"], default="kings", help="tide: pawns and kings, or only pawns")
    ap.add_argument("--writes", default="gate,head", help="tide: what the slow network writes: gate, head or both")
    ap.add_argument("--moves", choices=["", "table", "slow", "all"], default="",
                    help="tide: also learn a table that orders quiet moves: one for all positions, "
                         "written by the slow network, or written by the whole network")
    ap.add_argument("--order-weight", type=float, default=0.0005)
    ap.add_argument("--freeze", action="store_true",
                    help="doubletake: leave the glance exactly as it is and train only the second look")
    ap.add_argument("--init", default="", help="network to start from, e.g. nets/stardust.nnue")
    ap.add_argument("--watch", default="",
                    help="a glob of .bin shards that grows while training (converters adding to it); "
                         "each epoch samples --epoch-positions from every shard finished so far")
    ap.add_argument("--extra", default="",
                    help="more .bin files (commas), repeated so that they are --extra-share of what --watch trains on")
    ap.add_argument("--test", default="", help="a .bin file to measure the held-out loss on, instead of the first shard's start")
    ap.add_argument("--extra-share", type=float, default=0.25)
    ap.add_argument("--epoch-positions", type=int, default=100_000_000)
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
    global RESULT_WEIGHT, NOVA, HARD, MENTOR, ORDER
    ORDER = args.order_weight
    RESULT_WEIGHT = args.result_weight
    HARD = args.hard
    NOVA = args.arch in ("nova", "tide")
    MENTOR = args.arch == "mentor"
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
    if args.test:
        held = 0  # nothing of the shards is held out
        test = torch.from_numpy(np.fromfile(args.test, dtype=np.uint8).reshape(-1, RECORD)[:HELD_OUT]).to(dev)
    parts[0] = parts[0][held:]
    extra, extra_test = [], None
    if args.extra:
        if not args.watch or not 0 < args.extra_share < 1:
            raise SystemExit("--extra needs --watch, and a share between 0 and 1")
        # The last 5% of each file is held out: `score-games` keeps the order of the games.
        cut = lambda p: len(p) - max(1, len(p) // 20)
        files = load(args.extra.split(","), True)
        extra = [(p[: cut(p)], i) for p in files for i in range(0, cut(p), STREAM_CHUNK)]
        extra_test = torch.from_numpy(np.concatenate([np.array(p[cut(p) :]) for p in files])).to(dev)
        print(f"extra: {sum(cut(p) for p in files):,} positions, {len(extra_test):,} held out, "
              f"{args.extra_share:.0%} of the training", flush=True)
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
            if extra:
                more = max(1, round(len(order) * args.extra_share / (1 - args.extra_share)))
                order += (len(chunks) + torch.randint(len(extra), (more,))).tolist()
                order = [order[k] for k in torch.randperm(len(order)).tolist()]
                chunks = chunks + extra
            for block in blocks([chunks[k] for k in order]):
                block = block.to(dev)
                block = block[torch.randperm(len(block), device=dev)]
                yield from block.split(args.batch)

        where = "disk, growing shards"
    elif args.stream:
        # Small chunks from all over the data, shuffled together: near a full shuffle.
        chunks = [(p, i) for p in parts for i in range(0, len(p), STREAM_CHUNK)]
        count = total - held

        def batches():
            order = torch.randperm(len(chunks)).tolist()
            for block in blocks([chunks[k] for k in order]):
                block = block.to(dev)
                block = block[torch.randperm(len(block), device=dev)]
                yield from block.split(args.batch)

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
    print(f"{count:,} positions ({count * RECORD / 2**30:.1f} GiB, on {where}), {len(test):,} held out",
          flush=True)

    layout = FLAT if args.kings == "flat" else NOVA_KINGS if NOVA else KING_LAYOUT
    kings = torch.tensor(layout, device=dev)
    layers = (("nova", args.l4) if args.l4 else ("nova",)) if NOVA else tuple(int(x) for x in args.layers.split(",") if x)
    double = args.arch == "doubletake"
    if MENTOR:
        if args.init:
            raise SystemExit("mentor starts fresh; a checkpoint beside --out is resumed")
        sys.modules.setdefault("train_gpu", sys.modules[__name__])
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lab"))
        from lab import Mentor

        torch.set_float32_matmul_precision("high")
        layers = ("mentor",)
        net = Mentor(args.hidden).to(dev)
    elif double:
        layers = ("doubletake",)
        net = Doubletake(args.hidden, layout, args.freeze).to(dev)
    elif args.arch == "tide":
        net = Tide(args.hidden, layout, args.slow, "gate" in args.writes, "head" in args.writes, args.moves, args.neck,
                   "scales" in args.writes, args.sees).to(dev)
        layers = net.layers
    else:
        net = (Nova(args.hidden, layout, args.l4) if NOVA else Net(args.hidden, layout, layers)).to(dev)
    if args.init:
        (load_doubletake if double else load_nova if NOVA else load_network)(net, args.init)
    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=args.lr, betas=(0.9, 0.999), eps=1e-8)

    # Weight averaging: an exponential moving average of the weights, which sits
    # nearer the middle of the valley than the last step does. Each epoch both are
    # scored on the held-out positions and the better one is kept.
    params = [p for p in net.parameters() if p.requires_grad]
    ema = [p.detach().clone() for p in params] if args.ema > 0 else None

    def swap_in_ema():
        with torch.no_grad():
            for p, e in zip(params, ema):
                t = p.detach().clone()
                p.copy_(e)
                e.copy_(t)

    def held_out_loss():
        with torch.no_grad():
            step = 4096 if MENTOR else 65536  # attention needs far more memory a position
            mean = lambda t: sum(loss_of(net, t[i : i + step], kings).item() * len(t[i : i + step])
                                 for i in range(0, len(t), step)) / len(t)
            if extra_test is None:
                return mean(test)
            # The best network is best on the mixture it is trained on.
            plain, odd = mean(test), mean(extra_test)
        print(f"  games {plain:.5f}, extra {odd:.5f}", flush=True)
        return (1 - args.extra_share) * plain + args.extra_share * odd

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
    if NOVA:
        print(f"share of L2 inputs in use: {net.busy:.3f}", flush=True)
    print(f"start: held-out loss {start_loss:.5f}", flush=True)
    if first == 1 and args.init:
        best = start_loss  # a warm start must beat the network it started from
    epoch, steps = first, 0
    while (used < budget) if timed else (epoch <= args.epochs):
        lr = rate(used / budget if timed else (epoch - 1) / args.epochs)
        for g in opt.param_groups:
            g["lr"] = lr
        start = time.time()
        tick, last_save, seen = start, start, 0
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
            if MENTOR:  # transformers need a gentle start and bounded steps
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                if steps < 1000:
                    for g in opt.param_groups:
                        g["lr"] = rate(used / budget if timed else (epoch - 1) / args.epochs) * (steps + 1) / 1000
            opt.step()
            steps += 1
            seen += len(batch)
            if isinstance(net, (Nova, Tide, Doubletake)):
                net.clamp_weights()  # only the integer layers; the head is float
            elif not MENTOR:
                with torch.no_grad():
                    for p in net.parameters():
                        p.clamp_(-LIMIT, LIMIT)
            net.zero_padding()
            if ema is not None:
                with torch.no_grad():
                    torch._foreach_lerp_(ema, [p.detach() for p in params], 1 - args.ema)
        if timed:
            used += time.time() - tick
        speed = seen / max(time.time() - start, 1e-9)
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
              + f", {speed:,.0f} positions a second"
              + (", best so far" if improved else f", no better for {stale}"), flush=True)
        if NOVA:
            print(f"  share of L2 inputs in use: {net.busy:.3f}", flush=True)
        if getattr(net, "moves", ""):
            print(f"  move table: surprise {net.surprise:.4f}, first {net.first:.4f}, move known {net.known:.3f}", flush=True)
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
