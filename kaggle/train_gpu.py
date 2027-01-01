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
PARTS = []  # of the last held-out measurement: the score's part, the expected error's, positions
LIMIT = 1.98  # keeps quantised weights inside their integer ranges; the first layer's rows are sums of two such weights, in 16 bits
# King bucket for each king square (rank * 4 + file, from that side's view, after
# mirroring onto files a to d). Must match KING_LAYOUT in src/nnue.rs.
KING_LAYOUT = [0, 1, 2, 3, 4, 4, 5, 5, 6, 6, 6, 6] + [7] * 20
FLAT = [0] * 32
# Nova (format SDNNUE05, ARCHITECTURE.md): 16 king buckets, pairwise product,
# 16 output buckets (8 by piece count x queens on the board), deep head.
# Must match NOVA_KINGS in src/nnue.rs.
NOVA_KINGS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 12, 13, 13] + [14, 14, 15, 15] * 4
NOVA_BUCKETS, NOVA_L2, NOVA_L3 = 16, 16, 32
EMA_EVERY = 8  # steps between two updates of the averaged weights, each as strong as so many small ones
BIG = False  # set by `big()`, for --kings squares: the network of NETWORK-5.md
PIECE_SHIFT = 3  # a piece row's byte counts steps of 8/255 in the big network (tools/byte_test.py); other rows 1/255
CLASSES = 1  # rows for each king square, by the opponent's material


def big():
    """All 32 king squares, each with 4 classes of the opponent's material. Both kings share a plane (a side's own
    king is where its rows say), so there are 11 planes. The small layers exist 32 times: by pieces and by who has a queen."""
    global BIG, CLASSES, FEATURES, NOVA_BUCKETS
    BIG, CLASSES, FEATURES, NOVA_BUCKETS = True, 4, 11 * 64, 32


def material_class(queens, rooks, minors):
    """0 to 3 from one side's pieces, as in src/inputs.rs."""
    return 2 * (queens > 0).long() + (2 * rooks + minors >= 5).long()
MID = 64  # neurons in the middle stage of a narrowing head
ROOM = 1  # --room 2 lets the second layer's weights reach twice as far, in steps twice as coarse
NOVA_QP = 127  # the pairwise product's int8 scale in the engine
PACKED = True  # feature lists of 32 pieces, not 64 squares; the sums are the same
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


def squares_of(b):
    """Records (long) as the piece on each square, which squares are empty, and the turn to the other side's view."""
    squares = torch.zeros(len(b), dtype=torch.long, device=b.device)
    for i in range(8):
        squares |= b[:, i] << (8 * i)
    bits = (squares.unsqueeze(1) >> torch.arange(64, device=b.device)) & 1  # [B, 64]
    rank = (torch.cumsum(bits, 1) - 1).clamp(0, 31)
    nibbles = torch.stack([b[:, 8:24] & 15, b[:, 8:24] >> 4], 2).reshape(-1, 32)
    return nibbles.gather(1, rank), bits == 0, b[:, 24:25], bits, rank, nibbles


def decode(rec, kings, rows):
    """Records (uint8, [B, 32]) to bucketed and plain feature indices for both
    sides, output bucket, score and result. `kings` is a tensor of the layout and
    `rows` the bucketed feature count, also the bucketed padding index."""
    b = rec.long()
    piece, empty, flip, bits, rank, nibbles = squares_of(b)
    sq = torch.arange(64, device=b.device)
    # Each side's king square in its own view picks its bucket.
    own_king = ((piece == 5) & ~empty).float().argmax(1, keepdim=True)
    opp_king = ((piece == 11) & ~empty).float().argmax(1, keepdim=True) ^ flip
    if PACKED:  # one entry a piece instead of one a square: at most 32, and half the lookups
        at = torch.full((len(b), 33), 64, device=b.device)
        at.scatter_(1, torch.where(empty, 32, rank), sq.expand(len(b), 64))
        at = at[:, :32]
        at = at.masked_fill(torch.arange(32, device=b.device) >= bits.sum(1, keepdim=True), 64)
        blank, where, what = at == 64, at.clamp(max=63), nibbles
    else:
        blank, where, what = empty, sq, piece
    other = (what + 6) % 12
    slot = lambda k: kings[k // 8 * 4 + k % 8] * FEATURES
    own_slot, opp_slot = slot(own_king), slot(opp_king)
    if BIG:
        what, other = what.masked_fill(what == 11, 5), other.masked_fill(other == 11, 5)
        have = lambda k: ((piece == k) & ~empty).sum(1, keepdim=True)
        of = lambda side: material_class(have(side + 4), have(side + 3), have(side + 1) + have(side + 2))
        # Each side's rows go by the material of the side it plays against.
        own_slot, opp_slot = own_slot * CLASSES + of(6) * FEATURES, opp_slot * CLASSES + of(0) * FEATURES
    own = what * 64 + where
    opp = other * 64 + (where ^ flip)
    own_b = (own + own_slot).masked_fill(blank, rows)
    opp_b = (opp + opp_slot).masked_fill(blank, rows)
    own = own.masked_fill(blank, FEATURES)
    opp = opp.masked_fill(blank, FEATURES)
    bucket = b[:, 25]
    if NOVA:  # piece-count bucket, plus 8 when a queen is on the board
        queens = (((piece == 4) | (piece == 10)) & ~empty).any(1)
        count = bits.sum(1)
        bucket = (count - 2).clamp(0, 31) // 4 + 8 * queens.long()
        if BIG:  # no queens, only the side to move's, only the other side's, both
            bucket = (count - 2).clamp(0, 31) // 4 + 8 * (have(4) > 0).long().squeeze(1) + 16 * (have(10) > 0).long().squeeze(1)
    score = b[:, 26] | (b[:, 27] << 8)
    score = (score - 65536 * (score >= 32768)).float() / SCALE  # signed 16-bit
    result = b[:, 28].float() / 2
    # 3: no game behind the position (`gen-visited`). The score stands in for its result.
    result = torch.where(b[:, 28] == 3, torch.sigmoid(score), result)
    return own_b, opp_b, own, opp, bucket, score, result


def rows_of(rec, kings, with_verdicts=True, wide=False):
    """Every input of the big network for both sides at once: (rows, positions), ordered by position."""
    from pairs import PIECES, all_inputs
    own_b, opp_b, *_ = decode(rec, kings, PIECES)
    both = torch.cat([own_b, opp_b])
    place, at = (both != PIECES).nonzero(as_tuple=True)
    rows, places = all_inputs(*squares_of(rec.long())[:3], with_verdicts, wide)
    rows, places = torch.cat([both[place, at], rows]), torch.cat([place, places])
    places, order = torch.sort(places.int())
    return rows[order], places.long()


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


LEAK = 0.01   # share of the learning signal that a clipped hidden neuron still gets
START = 0.5   # the bias hidden neurons start with: the middle of their range


def clip(x):
    """0 to 1, as the engine computes it, but a neuron outside the range still learns a little.
    Without that, one that is below 0 for every position can never come back. In the networks of
    27 December, which also started from a bias of 0, that was half of the first hidden layer."""
    y = x.clamp(0, 1)
    return y + LEAK * (x - x.detach()) if LEAK else y


def awake(c, bucket):
    """The share of (bucket, neuron) pairs that some position of this batch switches on."""
    on = torch.zeros(NOVA_BUCKETS, c.shape[1], device=c.device).index_add_(0, bucket, (c > 0).float())
    seen = torch.bincount(bucket, minlength=NOVA_BUCKETS) > 100
    return (on[seen] > 0).float().mean().detach()


def wake(net, run, average):
    """Brings back hidden neurons that no position switches on, by raising their bias until one position in
    a hundred does; the same for neurons that are always fully on. The leak alone did not: with 10,240
    neurons in the first layer, 30% of the first hidden layer was silent after a billion positions.
    `average` gives the averaged copy of a parameter, which moves along, or nothing."""
    net.watch = []
    with torch.no_grad():
        run()
        changed = 0
        for bias, x, bucket in net.watch:
            for b in range(NOVA_BUCKETS):
                here = x[bucket == b]
                if len(here) < 200:
                    continue
                here = here.float().sort(0).values
                top, low = here[int(len(here) * 0.99)], here[int(len(here) * 0.01)]
                move = torch.where(here[-1] <= 0, 0.02 - top, torch.where(here[0] >= 1, 0.98 - low, torch.zeros_like(top)))
                bias[b] += move
                if (copy := average(bias)) is not None:
                    copy[b] += move
                changed += int((move != 0).sum())
    net.watch = None
    return changed


def row_sums(places, rows, size, table):
    """For each of `size` positions the sum of its rows of `table`; `places`, the position of each row, must be in order.
    A sparse matrix product: on an RTX 4090 the same sums as `embedding_bag` in a half to a third of the time."""
    ends = torch.cumsum(torch.bincount(places, minlength=size), 0)
    if table.device.type != "cuda":
        return F.embedding_bag(rows.long(), table, torch.cat([ends.new_zeros(1), ends[:-1]]), mode="sum")
    starts = torch.cat([ends.new_zeros(1), ends]).int()
    ones = torch.ones(len(rows), device=table.device, dtype=table.dtype)
    return torch.sparse_csr_tensor(starts, rows.int(), ones, (size, len(table)), check_invariants=False) @ table


class FirstLayer(torch.autograd.Function):
    """The first layer's sums, before the bias: pieces' rows (`ft` + `factor`, in whole steps) and all others (`rest`).
    One table for forward and one for backward, whose parts are the gradients: nothing is copied twice."""

    @staticmethod
    def forward(ctx, ft, factor, rest, rows, places, size, step):
        pieces = len(ft) - 1
        rows = rows + (rows >= pieces)  # ft's last row, the padding, stays in the table
        ctx.save_for_backward(rows, places)
        ctx.pieces, ctx.size = pieces, len(ft) + len(rest)
        table = torch.empty(ctx.size, ft.shape[1], device=ft.device, dtype=ft.dtype)
        torch.add(ft[:-1].view(-1, FEATURES, ft.shape[1]), factor[:-1], out=table[:pieces].view(-1, FEATURES, ft.shape[1]))
        table[:pieces].div_(step).round_().mul_(step)
        table[pieces] = 0
        table[pieces + 1:] = rest
        return row_sums(places, rows, size, table)

    @staticmethod
    def backward(ctx, grad):
        rows, places = ctx.saved_tensors
        rows, order = torch.sort(rows.int())
        table = row_sums(rows, places[order], ctx.size, grad)
        shared = table[: ctx.pieces].view(-1, FEATURES, grad.shape[1]).sum(0)
        return table[: ctx.pieces + 1], F.pad(shared, (0, 0, 0, 1)), table[ctx.pieces + 1:], None, None, None, None


class Nova(torch.nn.Module):
    """L1 (factorised king buckets) -> pairwise product -> per-bucket deep head
    with a skip connection, two outputs: score and its expected error."""

    def __init__(self, hidden, kings, l4=0, clash=0, blocks=0, levels=0, panels=1, pool=1, mid=-1, pairs=False, verdicts=True, wide=False):
        super().__init__()
        self.levels = levels  # first-layer weights are whole steps from -levels to levels (0: not limited)
        self.blocks = blocks  # layers in pairs that add to L3's values: clip(s + clip(U s + b) * (V s + c))
        self.h, self.kings, self.layers, self.l4 = hidden, list(kings), ("nova", l4) if l4 else ("nova",), l4
        # Products across the sides (RESEARCH-V4.md): 0 none, 1 added to those within a side, 2 in place of half of them.
        self.clash, self.products = clash, 2 * hidden if clash == 1 else hidden
        # Each bank of L2 reads one of `panels` slices of the first layer; `pool` neighbouring products are added up.
        self.panels, self.pool = panels, pool
        self.products //= panels * pool
        if pool > 1 and not 0 < levels <= 3 or hidden % (64 * panels * pool) and panels * pool > 1:
            raise SystemExit("--pool needs --levels 1 or 3, and --hidden must divide evenly")
        if clash:
            self.layers += ("clash", clash)
        if blocks:
            self.layers += ("blocks", blocks)
        if levels:
            self.layers += ("levels", levels)
        if panels > 1 or pool > 1:
            self.layers += ("panels", panels, "pool", pool)
        # A middle stage of 64 neurons with `mid` gated blocks of its own, between L2 and L3 (-1: none).
        self.mid = mid
        self.watch = None  # a list while `wake` looks at the hidden neurons before their clipping
        if mid >= 0:
            self.layers += ("mid", mid)
            if levels > 3 or l4:
                raise SystemExit("--mid needs --levels 0, 1 or 3 and no --l4")
        self.rows = (max(kings) + 1) * CLASSES * FEATURES
        self.ft = torch.nn.Parameter(torch.zeros(self.rows + 1, hidden))
        self.factor = torch.nn.Parameter((torch.rand(FEATURES + 1, hidden) - 0.5) * 0.2)
        self.fb = torch.nn.Parameter((torch.rand(hidden) - 0.5) * 0.1 + 0.25)
        if BIG:  # attack pairs, verdicts, pawns and material: all rows but the pieces
            from pairs import ALL, PIECES, WIDE
            self.verdicts, self.wide = verdicts, wide
            count = WIDE if wide else ALL
            self.rest = torch.nn.Parameter(torch.zeros(count - PIECES, hidden))
            self.layers += ("rows", count if verdicts else -count)
        elif pairs:  # attack pairs (pairs.py): zero at first, so a network without them plays as before
            if levels:
                raise SystemExit("--pairs needs --levels 0")
            from pairs import ROWS
            self.pairs = torch.nn.Parameter(torch.zeros(ROWS, hidden))
            self.layers += ("pairs", ROWS)
        if levels:
            if max(kings):
                raise SystemExit("--levels needs --kings flat")
            self.step = torch.nn.Parameter(torch.full((hidden,), max(0.1 / levels, 1 / QA)))  # each neuron's own step
        nb, l2, l3 = NOVA_BUCKETS, NOVA_L2, NOVA_L3
        r = lambda *n: torch.nn.Parameter((torch.rand(*n) - 0.5) * 2 / math.sqrt(n[-1]))
        self.w2, self.b2 = r(nb, l2, self.products), torch.nn.Parameter(torch.full((nb, l2), START))
        m = MID if mid >= 0 else 0
        self.w3, self.b3 = r(nb, l3, m or 2 * l2), torch.nn.Parameter(torch.full((nb, l3), START))
        if m:
            self.wa, self.ba = r(nb, m, 2 * l2), torch.nn.Parameter(torch.full((nb, m), START))
            with torch.no_grad():  # nearer the middle of the range, so that all neurons start in it
                self.wa *= 0.5
                self.w3 *= 0.5
        if mid > 0:
            self.mu, self.mbu = r(mid, nb, m, m), torch.nn.Parameter(torch.full((mid, nb, m), 0.5))
            self.mv, self.mbv = (torch.nn.Parameter(torch.zeros(mid, nb, *n)) for n in ((m, m), (m,)))
        if l4:  # a third hidden layer, between L3 and the output
            self.w5, self.b5 = r(nb, l4, l3), torch.nn.Parameter(torch.full((nb, l4), START))
        if blocks:  # the value halves start at zero: a block adds nothing until it has learned to
            self.wu, self.bu = r(blocks, nb, l3, l3), torch.nn.Parameter(torch.full((blocks, nb, l3), 0.5))
            self.wv, self.bv = (torch.nn.Parameter(torch.zeros(blocks, nb, *n)) for n in ((l3, l3), (l3,)))
        self.w4, self.b4 = r(nb, 2, (l4 or l3) + m + 2 * l2), torch.nn.Parameter(torch.zeros(nb, 2))
        self.zero_padding()

    zero_padding = Net.zero_padding

    def in_steps(self):
        """The first layer in whole steps, weights and biases. A neuron then only counts: at most 32
        pieces of at most `levels` each, so 1 (three values) or 3 (three bits) cannot overflow a byte."""
        most = 127 - 32 * self.levels if self.levels <= 3 else 32767 - 32 * self.levels  # what the pieces leave for the bias
        whole = lambda x: x + (torch.round(x) - x).detach()
        if self.pool > 1:  # a power of two in 127ths: the engine shifts instead of multiplying
            a = torch.exp2(whole(torch.log2(self.step.clamp_min(1e-4) * NOVA_QP).clamp(0, 6))) / NOVA_QP
        else:  # the step as the engine stores it, one byte
            a = whole((self.step * QA).clamp(1, 255)) / QA
        return a * whole((Net.merged(self) / a).clamp(-self.levels, self.levels)), a * whole((self.fb / a).clamp(-most, most))

    def stored(self, w):
        """Later layers' weights as the engine keeps them, whole 64ths, so that rounding them costs nothing at the end."""
        return w + (torch.round(w * QB) / QB - w).detach() if self.levels or self.mid >= 0 else w

    def stored_step(self):
        """What the engine keeps of each neuron's step, a shift or a number of 255ths, and the step itself."""
        if self.pool > 1:
            s = torch.log2(self.step.detach().clamp_min(1e-4) * NOVA_QP).clamp(0, 6).round()
            return s, torch.exp2(s) / NOVA_QP
        s = (self.step.detach() * QA).clamp(1, 255).round()
        return s, s / QA

    def merged(self):
        return self.in_steps()[0] if self.levels else Net.merged(self)

    def bias(self):
        return self.in_steps()[1] if self.levels else self.fb

    def clamp_weights(self):
        with torch.no_grad():
            for t in (self.ft, self.factor, self.fb, *((self.wu, self.wv) if self.blocks else ()),
                      *((self.wa, self.w3) if self.mid >= 0 else ()), *((self.mu, self.mv) if self.mid > 0 else ())):
                t.clamp_(-LIMIT, LIMIT)
            self.w2.clamp_(-LIMIT * ROOM, LIMIT * ROOM)
            if hasattr(self, "pairs"):
                self.pairs.clamp_(-127 / QA, 127 / QA)  # one byte in the engine
            if BIG:  # the pieces' sums of two weights of at most LIMIT fit 127 steps of 8/255
                self.rest.clamp_(-127 / QA, 127 / QA)

    def forward(self, own_b, opp_b, own, opp, bucket, attacks=(None, None)):
        half = self.h // 2

        if self.levels:
            weights, bias = self.in_steps()
        if BIG:  # own and shared rows added once a step, not once a piece; both sides in one lookup
            step = (1 << PIECE_SHIFT) / QA  # learns with the steps the file has
            first = FirstLayer.apply(self.ft, self.factor, self.rest, *attacks, 2 * len(bucket), step) + self.fb
        def slices(x):  # [position][panel][neuron], low and high half
            x = x.unflatten(1, (self.panels, -1))
            return x.split(half // self.panels, 2)

        def side(idx_b, idx, attacks):
            if self.levels:
                # With one king bucket there are 768 inputs: one matrix product is many times faster than adding rows.
                on = torch.zeros(len(idx_b), self.rows + 1, device=idx_b.device).scatter_(1, idx_b, 1.0)
                return slices((on[:, : self.rows] @ weights + bias).clamp(0, 1))
            x = (F.embedding_bag(idx_b, self.ft, mode="sum", padding_idx=self.rows)
                 + F.embedding_bag(idx, self.factor, mode="sum", padding_idx=FEATURES) + self.fb)
            if attacks is not None:
                x = x + F.embedding_bag(attacks[0], self.pairs, attacks[1].to(attacks[0].dtype), mode="sum")
            return slices(x.clamp(0, 1))

        if BIG:
            (a, b), (c, d) = (slices(x.clamp(0, 1)) for x in first.split(len(bucket)))
        else:
            (a, b), (c, d) = side(own_b, own, attacks[0]), side(opp_b, opp, attacks[1])
        if self.clash == 0:
            act = torch.cat([a * b, c * d], 2)
        elif self.clash == 1:
            act = torch.cat([a * b, c * d, a * d, c * b], 2)
        else:
            q = half // self.panels // 2
            act = torch.cat([a[..., :q] * b[..., :q], c[..., :q] * d[..., :q], a[..., q:] * d[..., q:], c[..., q:] * b[..., q:]], 2)
        if self.pool > 1:  # 127/128: the engine divides by a shift
            act = (act.unflatten(2, (-1, self.pool)).sum(3) * (127 / 128)).clamp(max=1)
        # The engine keeps floor(product * 127): train on the same grid.
        act = act + (torch.floor(act * NOVA_QP + 1e-3) / NOVA_QP - act).detach()
        n = len(bucket)
        # [panel][position][bucket x neurons], then back to all the neurons of a bucket
        w2 = self.w2 + (torch.round(self.w2 * QB / ROOM) / QB * ROOM - self.w2).detach() if ROOM > 1 else self.stored(self.w2)
        w2 = w2.unflatten(1, (self.panels, -1)).transpose(0, 1).flatten(1, 2)
        y = torch.bmm(act.transpose(0, 1), w2.transpose(1, 2)).unflatten(2, (NOVA_BUCKETS, -1)).permute(1, 2, 0, 3).flatten(2)
        y = y[torch.arange(n, device=y.device), bucket] + self.b2[bucket]
        if self.watch is not None:
            self.watch.append((self.b2, y, bucket))
        c = clip(y)
        self.awake = awake(c, bucket), None
        d = torch.cat([c, c * c], 1)
        grid = lambda x: x + (torch.floor(x.clamp(0, 1) * NOVA_QP) / NOVA_QP - x).detach()  # what the engine multiplies
        rows = torch.arange(n, device=y.device)

        def layer(w, b, x):  # every bucket's neurons, then the right bucket's: far less memory than a copy of its weights a position
            return (x @ w.flatten(0, 1).t() + b.flatten()).view(n, NOVA_BUCKETS, -1)[rows, bucket]

        def first(w, b, x):
            z = layer(w, b, x)
            if self.watch is not None:
                self.watch.append((b, z, bucket))
            return clip(z)

        def gated(z, u, bu, v, bv):
            u, v = self.stored(u), self.stored(v)
            for i in range(len(u)):
                q = grid(z)
                z = clip(z + clip(layer(u[i], bu[i], q)) * layer(v[i], bv[i], q))
            return z

        seen = d
        if self.mid >= 0:
            z = first(self.stored(self.wa), self.ba, grid(d))
            self.awake_mid = awake(z, bucket)
            if self.mid:
                z = gated(z, self.mu, self.mbu, self.mv, self.mbv)
            seen = torch.cat([z, d], 1)
            z = first(self.stored(self.w3), self.b3, grid(z))
        else:
            z = first(self.w3, self.b3, d)
        if self.l4:
            z = clip(layer(self.w5, self.b5, z))
        self.values = c.detach(), z.detach()
        self.awake = self.awake[0], awake(z, bucket)
        if self.blocks:
            z = gated(z, self.wu, self.bu, self.wv, self.bv)
        d = seen
        out = torch.bmm(self.w4[bucket], torch.cat([z, d], 1).unsqueeze(2)).squeeze(2) + self.b4[bucket]
        self.busy = (act > 0).float().mean().detach()  # share of L2's inputs the engine must visit
        return out[:, 0], out[:, 1]


def head_floats(net):
    if getattr(net, "mid", -1) >= 0:  # the middle stage keeps w3 with the other small integers
        return [net.b2, net.w4, net.b4]
    third = (net.w5, net.b5) if getattr(net, "l4", 0) else ()
    return [net.b2, net.w3, net.b3, *third, net.w4, net.b4]


def banked(w):
    """[bucket][neuron][input] as [bucket][bank of 16 neurons][input][16], for the engine's product."""
    return w.unflatten(1, (-1, 16) if w.shape[1] % 16 == 0 else (1, w.shape[1])).permute(0, 1, 3, 2)


def funnel_layers(net):
    """(weights, biases) of the int8 layers after L2 in the order of an SDNNUE12 file. A block's gates come before its values."""
    pair = lambda u, bu, v, bv, n: [((u[i], v[i]), (bu[i], bv[i])) for i in range(n)]
    return ([((net.wa,), (net.ba,))] + (pair(net.mu, net.mbu, net.mv, net.mbv, net.mid) if net.mid else []) + [((net.w3,), (net.b3,))]
            + (pair(net.wu, net.bu, net.wv, net.bv, net.blocks) if net.blocks else []))


def save_big(net, path):
    """SDNNUE20: biases (i16), all rows (i8, the pieces' in steps of 8/255, the others' of 1/255), small layers."""
    f32 = lambda t: t.detach().float().cpu().numpy().astype("<f4").tobytes()
    pieces, rest = net.merged().detach(), net.rest.detach()
    if not net.verdicts:
        from pairs import PAWNS, PIECES, VERDICTS
        assert not rest[VERDICTS - PIECES : PAWNS - PIECES].any()
    fits = 127.4 * (1 << PIECE_SHIFT) / QA
    assert pieces.abs().max() <= fits, "a piece weight does not fit its byte"
    byte = lambda t, scale: (rounded(r, scale).astype("<i1").tobytes() for r in t.split(8192))
    parts = [b"SDNNUE20", struct.pack("<II", net.h, len(pieces) + len(rest)), bytes([net.w2.shape[1], NOVA_L3, NOVA_BUCKETS, PIECE_SHIFT]),
             rounded(net.fb.clamp(-LIMIT, LIMIT), QA).astype("<i2").tobytes(), *byte(pieces, QA / (1 << PIECE_SHIFT)), *byte(rest, QA),
             rounded((banked(net.w2.detach()) / ROOM).clamp(-LIMIT, LIMIT), QB).astype("<i1").tobytes(), *map(f32, head_floats(net))]
    with open(path + ".tmp", "wb") as f:
        f.writelines(parts)
    os.replace(path + ".tmp", path)


def load_big(net, path):
    """The network of an SDNNUE20 file, rounded as it is there."""
    data = np.memmap(path, dtype=np.uint8, mode="r")
    h, pieces = net.h, len(net.ft) - 1
    head = b"SDNNUE20" + struct.pack("<II", h, pieces + len(net.rest)) + bytes([net.w2.shape[1], NOVA_L3, NOVA_BUCKETS, PIECE_SHIFT])
    if bytes(data[:20]) != head:
        raise SystemExit(f"{path} is another kind of network")
    at = 20

    def take(kind, shape, scale=1):
        nonlocal at
        size = int(np.prod(shape))
        x = np.frombuffer(data, dtype=kind, count=size, offset=at)
        at += x.nbytes
        return torch.tensor(x.astype(np.float32) / scale).reshape(shape)

    with torch.no_grad():
        net.fb[:] = take("<i2", (h,), QA)
        net.factor.zero_()
        net.ft[:-1] = take("<i1", (pieces, h), QA / (1 << PIECE_SHIFT))
        net.rest[:] = take("<i1", tuple(net.rest.shape), QA)
        net.w2[:] = take("<i1", (NOVA_BUCKETS, net.w2.shape[1] // 16, net.products, 16), QB).permute(0, 1, 3, 2).flatten(1, 2)
        for t in head_floats(net):
            t[:] = take("<f4", tuple(t.shape)).to(t.device)
    assert at == len(data), "the file has another length"


def crowded(net):
    """How much of each table of the big network sits at the limit of its byte, and its largest weight, for the log."""
    from pairs import ALL, MATERIAL, PASSED, PAWNS, PIECES, VERDICTS
    ends = dict(attacks=(0, VERDICTS), verdicts=(VERDICTS, PAWNS), pawns=(PAWNS, PASSED), passed=(PASSED, MATERIAL), material=(MATERIAL, ALL))
    if net.wide:
        ends["behind"] = (ALL, None)
    tables = {k: net.rest[max(a - PIECES, 0) : b and b - PIECES] for k, (a, b) in ends.items()}
    parts = [f"pieces {(net.merged().abs() > 126.5 * (1 << PIECE_SHIFT) / QA).float().mean():.3%}"]
    parts += [f"{k} {(t.abs() > 126.5 / QA).float().mean():.3%}" for k, t in tables.items()]
    return "at the limit of a byte: " + ", ".join(parts)


def save_nova(net, path):
    f32 = lambda t: t.detach().float().cpu().numpy().astype("<f4").tobytes()
    clash, blocks, l2 = getattr(net, "clash", 0), getattr(net, "blocks", 0), net.w2.shape[1]
    panels, pool, counts = getattr(net, "panels", 1), getattr(net, "pool", 1), 0 < getattr(net, "levels", 0) <= 3
    deep = blocks > 0 or l2 != 16 or panels > 1 or counts or getattr(net, "mid", -1) >= 0
    mid = getattr(net, "mid", -1)
    i8 = lambda w: rounded(banked(w.detach()).clamp(-LIMIT, LIMIT), QB).astype("<i1").tobytes()
    if counts:  # whole steps, sums in a byte
        step, size = net.stored_step()
        first = [torch.round(t.detach() / size).cpu().numpy().astype("<i1").tobytes() for t in net.in_steps()]
        first.append(step.cpu().numpy().astype("<u1").tobytes())
    else:
        first = [rounded(net.merged().clamp(-2 * LIMIT, 2 * LIMIT), QA).astype("<i2").tobytes(),
                 rounded((net.bias() if hasattr(net, "bias") else net.fb).clamp(-LIMIT, LIMIT), QA).astype("<i2").tobytes()]
    parts = [(b"SDNNUE12" if counts else b"SDNNUE13") if mid >= 0 else b"SDNNUE11" if counts else b"SDNNUE10" if deep else b"SDNNUE09" if clash else b"SDNNUE05", struct.pack("<I", net.h), bytes(net.kings),
             bytes([NOVA_BUCKETS, l2, NOVA_L3, clash or getattr(net, "l4", 0)]), bytes([blocks, panels, pool, max(mid, 0)]) if deep else b"",
             *first, i8(net.w2), *map(f32, head_floats(net))]
    if mid >= 0:
        for w, b in funnel_layers(net):
            parts += [i8(torch.cat(w, 1)), f32(torch.cat(b, 1))]
    for i in range(blocks if mid < 0 else 0):
        parts += [i8(torch.cat([net.wu[i], net.wv[i]], 1)), f32(torch.cat([net.bu[i], net.bv[i]], 1))]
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
    clash = getattr(net, "clash", 0)
    if magic in (b"SDNNUE05", b"SDNNUE09", b"SDNNUE10", b"SDNNUE11", b"SDNNUE12", b"SDNNUE13"):
        counts = magic in (b"SDNNUE11", b"SDNNUE12")
        mid = data[51] if magic in (b"SDNNUE12", b"SDNNUE13") else -1
        deep = counts or magic in (b"SDNNUE10", b"SDNNUE13")
        if list(data[12:44]) != net.kings or tuple(data[44:48]) != (NOVA_BUCKETS, NOVA_L2, NOVA_L3, clash or net.l4) or (not deep and (magic[7:] == b"9") != bool(clash)) or (data[48] if deep else 0) != getattr(net, "blocks", 0) \
                or ((max(data[49], 1), max(data[50], 1)) if deep else (1, 1)) != (getattr(net, "panels", 1), getattr(net, "pool", 1)) or mid != getattr(net, "mid", -1):
            raise SystemExit(f"{path} has a different king layout or head")
        at = 52 if deep else 48
        shorts = np.frombuffer(data, dtype="<i1" if counts else "<i2", count=net.rows * h + h, offset=at)
        at += shorts.nbytes
        unit = QA
        if counts:
            step = t(np.frombuffer(data, dtype="<u1", count=h, offset=at), 1)
            step = torch.exp2(step) / NOVA_QP if net.pool > 1 else step / QA
            at, unit = at + h, 1
        w2 = np.frombuffer(data, dtype="<i1", count=NOVA_BUCKETS * net.products * NOVA_L2, offset=at)
        at += w2.nbytes
        floats = np.frombuffer(data[at : at + 4 * sum(p.numel() for p in head_floats(net))], dtype="<f4")
        at += floats.nbytes
        with torch.no_grad():
            net.ft[: net.rows] = t(shorts[: net.rows * h], unit).reshape(net.rows, h) * (step if counts else 1)
            net.factor.zero_()
            net.fb[:] = t(shorts[net.rows * h :], unit) * (step if counts else 1)
            if counts:
                net.step[:] = step
            net.w2[:] = t(w2, QB).reshape(NOVA_BUCKETS, -1, net.products, 16 if NOVA_L2 % 16 == 0 else NOVA_L2).permute(0, 1, 3, 2).flatten(1, 2)
            k = 0
            for p in head_floats(net):
                p.copy_(torch.tensor(floats[k : k + p.numel()].copy(), device=dev).reshape(p.shape))
                k += p.numel()
            for w, b in funnel_layers(net) if mid >= 0 else ():
                outs, reads = sum(x.shape[1] for x in w), w[0].shape[2]
                stored = t(np.frombuffer(data, dtype="<i1", count=NOVA_BUCKETS * outs * reads, offset=at), QB).reshape(NOVA_BUCKETS, -1, reads, 16)
                at += NOVA_BUCKETS * outs * reads
                bias = torch.tensor(np.frombuffer(data, dtype="<f4", count=NOVA_BUCKETS * outs, offset=at).copy(), device=dev).reshape(NOVA_BUCKETS, outs)
                at += 4 * NOVA_BUCKETS * outs
                for to, x in zip(w, stored.permute(0, 1, 3, 2).flatten(1, 2).split(w[0].shape[1], 1)):
                    to.copy_(x)
                for to, x in zip(b, bias.split(b[0].shape[1], 1)):
                    to.copy_(x)
            for i in range(getattr(net, "blocks", 0) if mid < 0 else 0):
                n, l3 = NOVA_BUCKETS, NOVA_L3
                w = t(np.frombuffer(data, dtype="<i1", count=2 * n * l3 * l3, offset=at), QB)
                b = np.frombuffer(data, dtype="<f4", count=2 * n * l3, offset=at + 2 * n * l3 * l3)
                net.wu[i], net.wv[i] = w.reshape(n, -1, l3, 16).permute(0, 1, 3, 2).flatten(1, 2).split(l3, 1)
                net.bu[i], net.bv[i] = torch.tensor(b.copy(), device=dev).reshape(n, 2, l3).unbind(1)
                at += 2 * n * l3 * (l3 + 4)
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
        self.w2, self.b2 = r(nb, l2, hidden), torch.nn.Parameter(torch.full((nb, l2), START))
        self.w3, self.b3 = r(nb, l3, 2 * l2), torch.nn.Parameter(torch.full((nb, l3), START))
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
        c = clip(y)
        self.awake = awake(c, bucket), None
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
        z = clip(z)
        out = torch.bmm(self.w4[bucket], torch.cat([z, d], 1).unsqueeze(2)).squeeze(2) + self.b4[bucket]
        self.awake = self.awake[0], awake(z, bucket)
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
UNLEVEL = 0.0  # extra weight on positions that are not level; set by --unlevel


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
    if BIG:
        x, u = net(own_b, opp_b, own, opp, bucket, rows_of(rec, kings, net.verdicts, net.wide))
    elif hasattr(net, "pairs"):
        from pairs import attack_pairs
        x, u = net(own_b, opp_b, own, opp, bucket, attack_pairs(*squares_of(rec.long())[:3]))
    else:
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
    if train and UNLEVEL > 0:
        # 70% of Leela's positions are within 20 centipawns of level, so the average is mostly about
        # calling draws. The weight grows to 1 + UNLEVEL at 60 centipawns (0.15) and stays there.
        w = 1 + UNLEVEL * (score.abs() / 0.15).clamp(max=1)
        per = per * (w / w.mean())
    if not train:
        PARTS.append((per.mean().item(), ((u - error) ** 2).mean().item(), len(per)))
    return (per + U * (u - error) ** 2).mean() + order


def net_pairs():
    from pairs import ROWS
    return ROWS


def rounded(x, scale):
    """Rounds halves away from zero, as Rust does."""
    x = x.detach().double().cpu() * scale
    return (torch.sign(x) * torch.floor(x.abs() + 0.5)).numpy()


def save(net, path):
    if isinstance(net, Tide) and net.neck and net.sees == "pawns" and not net.head:
        return save_tide(net, path)
    if BIG:
        return save_big(net, path)
    if MENTOR or isinstance(net, Tide) or hasattr(net, "pairs"):  # no engine format (yet, for pairs): the plain weights
        with open(path + ".tmp", "wb") as f:
            torch.save({"dim": getattr(net, "dim", None), "kings": getattr(net, "kings", None), "layers": net.layers if isinstance(net, (Tide, Nova)) else None, "net": {k: v.cpu() for k, v in net.state_dict().items()}}, f)
        return os.replace(path + ".tmp", path)
    if isinstance(net, Doubletake):
        return save_doubletake(net, path)
    if isinstance(net, Nova):
        return save_nova(net, path)
    h = net.h
    if net.layers:
        f32 = lambda t: t.detach().float().cpu().numpy().astype("<f4").tobytes()
        parts = [b"SDNNUE04", struct.pack("<I", h), bytes(net.kings), struct.pack("<II", *net.layers),
                 rounded(net.merged().clamp(-2 * LIMIT, 2 * LIMIT), QA).astype("<i2").tobytes(),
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
        rounded(net.merged().clamp(-2 * LIMIT, 2 * LIMIT), QA).astype("<i2").tobytes(),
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


def polar(x, rounds=5):
    """Each matrix with all its singular values near 1: what is left of a step when no direction may shout
    down the others. Newton-Schulz steps with the usual quintic of Muon (Jordan and others, 2024)."""
    x = x / x.flatten(-2).norm(dim=-1).clamp_min(1e-12)[..., None, None]
    tall = x.shape[-2] > x.shape[-1]
    x = x.mT if tall else x
    for _ in range(rounds):
        y = x @ x.mT
        x = 3.4445 * x + (-4.7750 * y + 2.0315 * (y @ y)) @ x
    return x.mT if tall else x


class Muon(torch.optim.Optimizer):
    """Muon for the dense middle layers, one matrix for each bucket. Steps are scaled to the size of
    Adam's (0.2 of the learning rate an entry, as in arXiv 2502.16982), so both share one learning rate."""

    def __init__(self, groups, lr, momentum=0.95):
        super().__init__(groups, dict(lr=lr, momentum=momentum))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                m = self.state[p].setdefault("m", torch.zeros_like(p))
                m.mul_(g["momentum"]).add_(p.grad)
                move = polar(p.grad + g["momentum"] * m) * 0.2 * max(p.shape[-2:]) ** 0.5
                met = p.grad.flatten(-2).abs().amax(-1) > 0  # a bucket without positions in this batch rests
                p.sub_(move * met[..., None, None], alpha=g["lr"])


class Both:
    """Two optimisers that look like one to the training loop."""

    def __init__(self, *parts):
        self.parts = parts
        self.param_groups = [g for o in parts for g in o.param_groups]

    def zero_grad(self, set_to_none=True):
        for o in self.parts:
            o.zero_grad(set_to_none=set_to_none)

    def step(self):
        for o in self.parts:
            o.step()

    def state_dict(self):
        return [o.state_dict() for o in self.parts]

    def load_state_dict(self, states):
        for o, s in zip(self.parts, states):
            o.load_state_dict(s)
        self.param_groups = [g for o in self.parts for g in o.param_groups]


def main():
    global LEAK, START, U, NOVA_L2, NOVA_L3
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
    ap.add_argument("--positions", type=float, default=0, help="train on this many positions, such as 10e9, instead of --hours; a restart goes on counting")
    ap.add_argument("--keep-at", default="", help="with --positions: also keep the averaged network after these many, such as 2.5e9,5e9")
    ap.add_argument("--result-weight", type=float, default=0.1)
    ap.add_argument("--l2", type=int, default=NOVA_L2, help="nova, tide: neurons in the first hidden layer (the engine reads 16)")
    ap.add_argument("--l3", type=int, default=NOVA_L3, help="nova, tide: neurons in the second hidden layer (the engine reads 32)")
    ap.add_argument("--error-weight", type=float, default=U, help="weight of learning the score's expected error")
    ap.add_argument("--leak", type=float, default=LEAK, help="learning signal of clipped hidden neurons")
    ap.add_argument("--start", type=float, default=START, help="bias that hidden neurons start with")
    ap.add_argument("--unlevel", type=float, default=0, help="extra weight on positions that are not level")
    ap.add_argument("--hard", type=float, default=0,
                    help="hard-example weighting: 0 off; 1 gives a position with twice the mean error 1.5x the weight")
    ap.add_argument("--kings", choices=["buckets", "flat", "squares"], default="buckets",
                    help="king-bucketed inputs, or one set as before")
    ap.add_argument("--patience", type=int, default=3,
                    help="stop after this many epochs without a better held-out loss")
    ap.add_argument("--stream", action="store_true",
                    help="read data from disk in shuffled chunks instead of loading it all")
    ap.add_argument("--arch", choices=["v3", "nova", "tide", "doubletake", "mentor"], default="v3",
                    help="nova: the SDNNUE05 network of ARCHITECTURE.md; doubletake: SDNNUE07, DOUBLETAKE.md; "
                         "mentor: the transformer of MENTOR.md, --hidden 128, 256 or 384 wide")
    ap.add_argument("--levels", type=int, default=0, help="nova, flat: first-layer weights in whole steps from -N to N (1: three values, 3: three bits, both with sums in a byte; 127: a byte a weight)")
    ap.add_argument("--wake", type=int, default=500, help="nova: every this many steps, wake hidden neurons that no position switches on (0: never)")
    ap.add_argument("--mid", type=int, default=-1, help="nova: a stage of 64 neurons with this many gated blocks between the first hidden layer and the last (-1: none)")
    ap.add_argument("--width-lr", type=int, default=1, help="nova: smaller steps for first layers wider than 1,024 a panel (0: the same steps)")
    ap.add_argument("--panels", type=int, default=1, help="nova: slices of the first layer; each bank of 16 --l2 neurons reads only its own")
    ap.add_argument("--pool", type=int, default=1, choices=[1, 4], help="nova with --levels 1 or 3: neighbouring products added up into one input of the next layer")
    ap.add_argument("--blocks", type=int, default=0, help="nova: gated residual blocks after the second hidden layer, two layers each")
    ap.add_argument("--pairs", action="store_true", help="nova: attack pairs as inputs, 54,236 of them (pairs.py)")
    ap.add_argument("--wide", action="store_true", help="with --kings squares: 49,840 more inputs, pieces behind others and beside kings (src/behind.rs)")
    ap.add_argument("--no-verdicts", action="store_true", help="with --kings squares: without the inputs for lost and even pieces")
    ap.add_argument("--l4", type=int, default=0, help="nova: neurons in a third hidden layer (0: none)")
    ap.add_argument("--clash", type=int, default=0, choices=[0, 1, 2],
                    help="nova: products across the two sides (0: none, 1: added, 2: in place of half of those within a side)")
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
    ap.add_argument("--extra-watch", default="", help="with --extra: files matching this pattern join it at every epoch, as they arrive")
    ap.add_argument("--test", default="", help="a .bin file to measure the held-out loss on, instead of the first shard's start")
    ap.add_argument("--extra-share", type=float, default=0.25)
    ap.add_argument("--epoch-positions", type=int, default=100_000_000)
    ap.add_argument("--warmup", type=float, default=0, help="share of the training in which the learning rate rises from almost nothing")
    ap.add_argument("--ema", type=float, default=0.9995,
                    help="decay of the weight average kept beside the weights (0: none)")
    ap.add_argument("--muon", action="store_true", help="nova: train the hidden layers' weights with Muon, the rest with Adam as always")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads for PyTorch (0: its default)")
    ap.add_argument("--room", type=int, default=1, help="big network: how many times further the second layer's weights may reach (a file with more than 1 needs an engine that knows it)")
    args = ap.parse_args()
    global ROOM
    ROOM = args.room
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
    LEAK, START, U, NOVA_L2, NOVA_L3 = args.leak, args.start, args.error_weight, args.l2, args.l3
    global RESULT_WEIGHT, NOVA, HARD, UNLEVEL, MENTOR, ORDER
    ORDER = args.order_weight
    RESULT_WEIGHT = args.result_weight
    HARD = args.hard
    UNLEVEL = args.unlevel
    NOVA = args.arch in ("nova", "tide")
    MENTOR = args.arch == "mentor"
    if args.kings == "squares":
        if args.arch != "nova" or args.init:
            raise SystemExit("--kings squares needs --arch nova and starts fresh")
        if args.pairs or args.levels or args.clash or args.blocks or args.mid >= 0 or args.l4 or args.panels > 1:
            raise SystemExit("--kings squares has its own inputs and layers: only --hidden, --l2 and --l3")
        big()
    counted = args.positions > 0
    if counted and args.hours:
        raise SystemExit("--positions or --hours, not both")
    timed = args.hours > 0 or counted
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
    extra, extra_test, extra_seen = [], None, set()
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
        taken = {}  # how often each chunk was used
        count = total - held

        def batches():
            nonlocal count
            # Shards that tools/feed.py has deleted are let go of: their space comes back when nothing maps them.
            for path in [p for p in maps if not os.path.exists(p)]:
                if len(maps) > 1:
                    del maps[path]
            for path in sorted(glob.glob(args.watch)):
                if path not in maps:
                    n = os.path.getsize(path) // RECORD
                    maps[path] = np.memmap(path, dtype=np.uint8, mode="r", shape=(n, RECORD))
            names = [(path, i) for path, p in maps.items() for i in range(0, len(p), STREAM_CHUNK)]
            chunks = [(maps[path], i) for path, i in names]
            count = sum(len(p) for p in maps.values())
            print(f"{len(maps)} shards, {count:,} positions so far", flush=True)
            # The least used first, in random order: taken quite at random, a quarter was deleted unseen while others came twice.
            order = torch.randperm(len(chunks)).tolist()
            order = sorted(order, key=lambda k: taken.get(names[k], 0))[: max(1, args.epoch_positions // STREAM_CHUNK)]
            again = sum(names[k] in taken for k in order)
            for k in order:
                taken[names[k]] = taken.get(names[k], 0) + 1
            for name in [t for t in taken if t[0] not in maps]:
                del taken[name]
            print(f"{again / len(order):.0%} of this epoch's positions were used before", flush=True)
            for path in sorted(glob.glob(args.extra_watch)) if args.extra_watch else []:
                if path not in extra_seen:
                    extra_seen.add(path)
                    fresh = load([path], True)[0]
                    extra.extend((fresh, i) for i in range(0, len(fresh), STREAM_CHUNK))
                    print(f"extra: {len(fresh):,} more positions from {os.path.basename(path)}", flush=True)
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

    layout = list(range(32)) if args.kings == "squares" else FLAT if args.kings == "flat" else NOVA_KINGS if NOVA else KING_LAYOUT
    kings = torch.tensor(layout, device=dev)
    layers = (("nova", args.l4) if args.l4 else ("nova",)) + (("clash", args.clash) if args.clash else ()) + (("blocks", args.blocks) if args.blocks else ()) + (("levels", args.levels) if args.levels else ()) + (("panels", args.panels, "pool", args.pool) if args.panels > 1 or args.pool > 1 else ()) + (("mid", args.mid) if args.mid >= 0 else ()) + (("pairs", net_pairs()) if args.pairs else ()) + (("rows", -150210 if args.no_verdicts else 150210) if BIG else ()) if NOVA else tuple(int(x) for x in args.layers.split(",") if x)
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
        net = (Nova(args.hidden, layout, args.l4, args.clash, args.blocks, args.levels, args.panels, args.pool, args.mid, args.pairs, not args.no_verdicts, args.wide) if NOVA else Net(args.hidden, layout, layers)).to(dev)
    if args.init:
        (load_doubletake if double else load_nova if NOVA else load_network)(net, args.init)
    # A neuron of the next layer adds up all neurons it reads, so with more of them the same steps move it
    # further: at 10,240 half of the first hidden layer was thrown out of its range in the first steps.
    # Steps shrink with the width (Yang and others, Tensor Programs V, arXiv 2203.03466), from 1,024 up.
    reads = args.hidden / getattr(net, "panels", 1) if isinstance(net, Nova) and args.width_lr else 0
    slow = min(1, 1024 / reads) if reads else 1
    share = {"w2": slow, "ft": slow**0.5, "factor": slow**0.5, "fb": slow**0.5, "step": slow**0.5}
    dense = {n for n, p in net.named_parameters() if args.muon and n in ("w2", "w3", "w5") and p.requires_grad}
    groups = [{"params": [p for n, p in net.named_parameters() if p.requires_grad and n not in dense and share.get(n, 1) == k], "share": k}
              for k in sorted({share.get(n, 1) for n, _ in net.named_parameters()}, reverse=True)]
    opt = torch.optim.Adam(groups, lr=args.lr, betas=(0.9, 0.999), eps=1e-8, fused=dev == "cuda")
    if dense:
        print("Muon for " + ", ".join(sorted(dense)), flush=True)
        named = dict(net.named_parameters())
        opt = Both(opt, Muon([{"params": [named[n]], "share": share.get(n, 1)} for n in sorted(dense)], args.lr))

    # Weight averaging: an exponential moving average of the weights, which sits
    # nearer the middle of the valley than the last step does. Each epoch both are
    # scored on the held-out positions and the better one is kept.
    params = [p for p in net.parameters() if p.requires_grad]
    ema = [p.detach().clone() for p in params] if args.ema > 0 else None
    averages = {id(p): e for p, e in zip(params, ema or [])}

    def swap_in_ema():
        with torch.no_grad():
            for p, e in zip(params, ema):
                t = p.detach().clone()
                p.copy_(e)
                e.copy_(t)

    def held_out_loss():
        with torch.no_grad():
            step = 4096 if MENTOR else min(65536, 2**27 // args.hidden)  # attention and wide first layers need more memory a position
            PARTS.clear()
            mean = lambda t: sum(loss_of(net, t[i : i + step], kings).item() * len(t[i : i + step])
                                 for i in range(0, len(t), step)) / len(t)
            if extra_test is None:
                whole = mean(test)
                if PARTS:  # the two are different skills: compare networks by the first
                    share = lambda i: sum(p[i] * p[2] for p in PARTS) / sum(p[2] for p in PARTS)
                    print(f"  held-out, score alone {share(0):.6f}, expected error {share(1):.5f}", flush=True)
                return whole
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
        torch.set_rng_state(state["rng"].cpu())
        first = state["epoch"] + 1
        used = state.get("used", 0.0)
        learned = state.get("learned", 0)
        best, stale = state.get("best", float("inf")), state.get("stale", 0)
        print(f"resuming after epoch {state['epoch']}", flush=True)
    else:
        used = 0.0  # seconds of training so far, for a timed run
        learned = 0  # positions so far
        best, stale = float("inf"), 0
    budget = args.hours * 3600
    marks = sorted(float(x) for x in args.keep_at.split(",") if x)

    def progress():
        return learned / args.positions if counted else used / budget

    def rate(done):
        slow_start = min(1, (done + 1e-5) / args.warmup) if args.warmup else 1
        return slow_start * (0.03 * args.lr + args.lr * (1 + math.cos(min(done, 1) * math.pi)) / 2)

    def save_all(epoch, loss, improved=False):
        # The network file always holds the best epoch so far; the checkpoint holds
        # the latest state, to resume from. Hard-example training minimises a weighted
        # loss, so the plain held-out loss cannot pick its best epoch: keep the latest.
        if hf:
            hf.wait()
        if improved or HARD > 0 or UNLEVEL > 0:
            save(net, args.out)
        torch.save({"hidden": args.hidden, "kings": layout, "layers": layers, "epochs": args.epochs, "epoch": epoch, "loss": loss,
                    "used": used, "learned": learned, "best": best, "stale": stale, "net": net.state_dict(), "opt": opt.state_dict(),
                    "rng": torch.get_rng_state()}, checkpoint + ".tmp")
        os.replace(checkpoint + ".tmp", checkpoint)  # never leaves half a checkpoint

    start_loss = held_out_loss()
    if NOVA:
        print(f"share of L2 inputs in use: {net.busy:.3f}; hidden neurons awake: {net.awake[0]:.0%} and {net.awake[1]:.0%}", flush=True)
    print(f"start: held-out loss {start_loss:.5f}", flush=True)
    if first == 1 and args.init:
        best = start_loss  # a warm start must beat the network it started from
    epoch, steps = first, 0
    while (progress() < 1) if timed else (epoch <= args.epochs):
        lr = rate(progress() if timed else (epoch - 1) / args.epochs)
        for g in opt.param_groups:
            g["lr"] = lr * g["share"]
        start = time.time()
        tick, last_save, seen = start, start, 0
        woken = 0
        for n, batch in enumerate(batches()):
            if timed and n % 100 == 0:
                now = time.time()
                with open(args.out + ".learned.new", "w") as f:  # for tools/feed.py
                    f.write(str(learned))
                os.replace(args.out + ".learned.new", args.out + ".learned")
                used += now - tick
                tick = now
                if progress() >= 1:
                    break
                for g in opt.param_groups:
                    g["lr"] = rate(progress()) * g["share"]
                if now - last_save > 1800:
                    last_save = now
                    save_all(epoch - 1, float("nan"))  # mid-epoch: resumes with this epoch
                    print(f"saved during epoch {epoch}, {used / 3600:.2f} h used, {learned / 1e9:.2f} billion positions", flush=True)
                    if hf:
                        hf.send([(args.out, name), (checkpoint, os.path.basename(checkpoint))],
                                f"During epoch {epoch}: {used / 3600:.2f} h used")
            opt.zero_grad(set_to_none=True)
            loss_of(net, batch, kings, train=True).backward()
            if MENTOR:  # transformers need a gentle start and bounded steps
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                if steps < 1000:
                    for g in opt.param_groups:
                        g["lr"] = rate(progress() if timed else (epoch - 1) / args.epochs) * (steps + 1) / 1000 * g["share"]
            opt.step()
            steps += 1
            seen += len(batch)
            learned += len(batch)
            if ema is not None and timed and marks and learned - len(batch) < marks[0] <= learned:
                swap_in_ema()
                kept = f"{args.out.removesuffix('.nnue')}-{marks[0] / 1e9:g}b.nnue"
                save(net, kept)
                swap_in_ema()
                print(f"kept {kept}", flush=True)
            while marks and marks[0] <= learned:
                marks.pop(0)
            # Not in the last part of the training, so that what has woken up can still find its use.
            if args.wake and isinstance(net, Nova) and steps % args.wake == 0 and (progress() if timed else (epoch - 1) / args.epochs) < 0.7:
                woken += wake(net, lambda: loss_of(net, batch, kings, train=False), lambda p: averages.get(id(p)))
            if isinstance(net, (Nova, Tide, Doubletake)):
                net.clamp_weights()  # only the integer layers; the head is float
            elif not MENTOR:
                with torch.no_grad():
                    for p in net.parameters():
                        p.clamp_(-LIMIT, LIMIT)
            net.zero_padding()
            if ema is not None and steps % EMA_EVERY == 0:
                with torch.no_grad():
                    torch._foreach_lerp_(ema, [p.detach() for p in params], 1 - args.ema**EMA_EVERY)
        if timed:
            tick, used = time.time(), used + time.time() - tick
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
        if timed and not counted:  # hours by the clock, the tests too
            used += time.time() - tick
        save_all(epoch, loss, improved)
        lr = opt.param_groups[0]["lr"]
        print(f"epoch {epoch}: held-out loss {loss:.5f}, lr {lr:.6f}, "
              f"{time.time() - start:.0f} s" + (f", {used / 3600:.2f} h, {learned / 1e9:.2f} of {args.positions / 1e9:g} billion positions" if counted else f", {used / 3600:.2f} h of {args.hours} used, {learned / 1e9:.2f} billion positions" if timed else "")
              + f", {speed:,.0f} positions a second"
              + (", best so far" if improved else f", no better for {stale}"), flush=True)
        if NOVA:
            print(f"  share of L2 inputs in use: {net.busy:.3f}; hidden neurons awake: {net.awake[0]:.0%} and {net.awake[1]:.0%}", flush=True)
            if BIG:
                with torch.no_grad():
                    print("  " + crowded(net), flush=True)
            if woken:
                print(f"  {woken} times a silent neuron was woken", flush=True)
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
