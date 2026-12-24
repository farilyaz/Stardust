"""A small, fair test of evaluator architectures: same positions, same loss, same training time.

    python3 lab/lab.py --data FILE.bin --models nnue,relations,transformer,attack --minutes 3

FILE.bin holds 32-byte records from `stardust convert` (Leela-scored; quiet positions only).
The last 5% is held out. Every model is printed with its held-out loss and its cost per
position, because in a search accuracy has to be paid for in positions not searched.
Small runs are smoke tests: nothing is concluded below a few million positions.
"""
import argparse, math, os, sys, time
import numpy as np, torch
import torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kaggle"))
import train_gpu as T

PIECES = 32  # slots for pieces; the padding piece number is 768
EDGES = 80   # attacks kept per position; the padding slot is 32


class Batch:
    """Everything any model needs, worked out once from the raw records."""

    def __init__(self, rec, edges, score_scale):
        b, n, dev = rec.long(), len(rec), rec.device
        own_b, opp_b, own, opp, self.bucket, score, result = T.decode(rec, KINGS.to(dev), T.FEATURES * 8)
        self.own_b, self.opp_b, self.own, self.opp = own_b, opp_b, own, opp
        self.score, self.result = score * score_scale, result
        bits = own != T.FEATURES
        # One token per piece, in order of squares.
        slot = (bits.long().cumsum(1) - 1).clamp(0, PIECES - 1)
        self.token = torch.full((n, PIECES + 1), 768, device=dev)
        self.token.scatter_(1, torch.where(bits, slot, PIECES), torch.where(bits, own, 768))
        self.token = self.token[:, :PIECES]
        self.flip = rec[:, 24:25].long()
        self.src, self.dst = edges[:, :, 0].long(), edges[:, :, 1].long()

    def rows(self):
        """Every attack as a row of the relation table, for both sides."""
        token = F.pad(self.token, (0, 1), value=768)
        by, to = token.gather(1, self.src), token.gather(1, self.dst)
        none, sq, other = by == 768, to % 64, lambda k: (k + 6) % 12
        own = (by // 64 * 12 + to // 64) * 64 + sq
        opp = (other(by // 64) * 12 + other(to // 64)) * 64 + (sq ^ self.flip)
        return own.masked_fill(none, T.RELATIONS), opp.masked_fill(none, T.RELATIONS)


def attack_graph(b):
    """[B, 32, 32]: does piece i attack or defend piece j?"""
    n = len(b.token)
    g = torch.zeros(n, (PIECES + 1) ** 2, device=b.token.device)
    g.scatter_(1, b.src * (PIECES + 1) + b.dst, 1)
    return g.view(n, PIECES + 1, PIECES + 1)[:, :PIECES, :PIECES]


def edges_of(path):
    """Every position's attacks as pairs of piece slots, worked out once and kept beside the data."""
    out = path + ".edges.npy"
    if not os.path.exists(out):
        raw = np.memmap(path, dtype=np.uint8, mode="r").reshape(-1, 32)
        kept = np.lib.format.open_memmap(out + ".tmp", mode="w+", dtype=np.uint8, shape=(len(raw), EDGES, 2))
        tables = T.move_tables("cpu")
        for at in range(0, len(raw), 65536):
            rec = torch.from_numpy(np.array(raw[at : at + 65536]))
            own = T.decode(rec, KINGS, T.FEATURES * 8)[2]
            slot = ((own != T.FEATURES).long().cumsum(1) - 1).clamp(0, PIECES - 1)
            who, src, dst = relation_slots(rec, tables, slot)
            count = torch.bincount(who, minlength=len(rec))
            nth = torch.arange(len(who)) - (count.cumsum(0) - count)[who]
            ok = nth < EDGES
            part = torch.full((len(rec), EDGES, 2), PIECES, dtype=torch.uint8)
            part[who[ok], nth[ok], 0], part[who[ok], nth[ok], 1] = src[ok].byte(), dst[ok].byte()
            kept[at : at + len(rec)] = part.numpy()
        kept.flush()
        os.replace(out + ".tmp", out)
    return np.load(out, mmap_mode="r")


def relation_slots(rec, tables, slot):
    """The pairs of `train_gpu.relations`, as piece slots: (position, attacker, victim)."""
    rays, knights, uses = tables
    b, n, dev = rec.long(), len(rec), rec.device
    squares = torch.zeros(n, dtype=torch.long, device=dev)
    for i in range(8):
        squares |= b[:, i] << (8 * i)
    bits = ((squares.unsqueeze(1) >> torch.arange(64, device=dev)) & 1).bool()
    who, sq = bits.nonzero(as_tuple=True)
    s = slot[who, sq]
    byte = b[who, 8 + s // 2]
    kind = torch.where(s % 2 == 0, byte & 15, byte >> 4)
    board = torch.full((n, 65), 12, dtype=torch.long, device=dev)
    board[who, sq] = kind
    seen = rays[sq]
    hit = board[who.view(-1, 1, 1), seen] != 12
    dist = hit.int().argmax(2)
    to = seen.gather(2, dist.unsqueeze(2)).squeeze(2)
    short = (kind % 6 == 0) | (kind % 6 == 5)
    ok = hit.any(2) & uses[kind] & (~short.unsqueeze(1) | (dist == 0))
    jumper = (kind % 6 == 1).unsqueeze(1)
    to = torch.where(jumper, knights[sq], to)
    ok = torch.where(jumper, board[who.unsqueeze(1), to] != 12, ok)
    piece, way = ok.nonzero(as_tuple=True)
    return who[piece], s[piece], slot[who[piece], to[piece, way]]


class Nnue(nn.Module):
    """The baseline: Stardust's own network, narrower."""

    def __init__(self, width=128):
        super().__init__()
        self.net = T.Net(width, T.KING_LAYOUT)
        self.width = width

    def forward(self, b):
        return self.net(b.own_b, b.opp_b, b.own, b.opp, b.bucket)[0]

    def cost(self):  # about 4 rows change per move, on two sides; then the output layer
        return 2 * 4 * self.width + 2 * self.width


class Relations(nn.Module):
    """The baseline plus a table of which piece attacks which, on every position."""

    def __init__(self, width=128, rel=32):
        super().__init__()
        self.base, self.rel = Nnue(width), rel
        self.table = nn.Embedding(T.RELATIONS + 1, rel, padding_idx=T.RELATIONS)
        nn.init.uniform_(self.table.weight, -0.05, 0.05)
        with torch.no_grad():
            self.table.weight[-1].zero_()
        self.head = nn.Sequential(nn.Linear(2 * rel, 32), nn.ReLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.head[2].weight); nn.init.zeros_(self.head[2].bias)

    def forward(self, b):
        own, opp = b.rows()
        both = torch.cat([self.table(own).sum(1), self.table(opp).sum(1)], 1)
        return self.base(b) + self.head(both).squeeze(1)

    def cost(self):
        return self.base.cost() + 2 * 40 * self.rel + 2 * self.rel * 32


class Block(nn.Module):
    def __init__(self, dim, heads, graph):
        super().__init__()
        self.dim, self.heads, self.graph = dim, heads, graph
        self.qkv, self.out = nn.Linear(dim, 3 * dim, bias=False), nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        if graph:  # how much each head minds that i attacks j, or j attacks i
            self.bias = nn.Parameter(torch.randn(heads, 2) * 0.5)

    def forward(self, x, pad, edges):
        n, k, d = x.shape
        q, key, v = self.qkv(self.n1(x)).view(n, k, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        mask = pad[:, None, None, :] * -1e4
        if self.graph:
            mask = mask + torch.einsum("hr,nrij->nhij", self.bias, edges)
        a = F.scaled_dot_product_attention(q, key, v, attn_mask=mask.to(q.dtype))
        x = x + self.out(a.transpose(1, 2).reshape(n, k, d))
        return x + self.mlp(self.n2(x))


class Transformer(nn.Module):
    """One token per piece. With `graph`, attention also knows who attacks whom."""

    def __init__(self, dim=64, layers=2, heads=4, graph=False, outputs=1):
        super().__init__()
        self.dim, self.layers, self.graph = dim, layers, graph
        self.embed = nn.Embedding(769, dim, padding_idx=768)
        nn.init.normal_(self.embed.weight, std=0.1)
        self.blocks = nn.ModuleList(Block(dim, heads, graph) for _ in range(layers))
        self.norm, self.head = nn.LayerNorm(dim), nn.Linear(dim, outputs)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)

    def forward(self, b):
        return self.read(b.token, attack_graph(b) if self.graph else None).squeeze(1)

    def read(self, token, g):
        pad = token == 768
        edges = torch.stack([g, g.transpose(1, 2)], 1) if self.graph else None
        x = self.embed(token)
        for block in self.blocks:
            x = block(x, pad, edges)
        live = (~pad).unsqueeze(2)
        return self.head((self.norm(x) * live).sum(1) / live.sum(1))

    def cost(self):  # 22 pieces on an ordinary board
        k, d = 22, self.dim
        return self.layers * (k * (3 * d * d + d * d + 4 * d * d) + 2 * k * k * d)


class Mentor(nn.Module):
    """The transformer of MENTOR.md for the full trainer (`train_gpu.py --arch mentor`): it works out
    who attacks whom from the raw records, and gives a score and its expected error."""

    SIZES = {128: (4, 8), 256: (6, 8), 384: (8, 12)}  # width: blocks, heads

    def __init__(self, dim):
        super().__init__()
        self.dim, self.rows, self.tables = dim, T.FEATURES * 8, None
        self.half = torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)
        self.body = Transformer(dim, *self.SIZES[dim], graph=True, outputs=2)

    def zero_padding(self):  # the empty slot is masked and never trained
        pass

    def forward(self, rec, own):
        """`own` is the piece on each square, as `decode` gives it."""
        if self.tables is None:
            self.tables = T.move_tables(rec.device)
        n, bits = len(rec), own != T.FEATURES
        slot = (bits.long().cumsum(1) - 1).clamp(0, PIECES - 1)
        token = torch.full((n, PIECES + 1), 768, device=rec.device)
        token.scatter_(1, torch.where(bits, slot, PIECES), torch.where(bits, own, 768))
        who, src, dst = relation_slots(rec, self.tables, slot)
        g = torch.zeros(n, PIECES, PIECES, device=rec.device)
        g[who, src, dst] = 1
        with torch.autocast("cuda", torch.bfloat16, enabled=self.half and rec.is_cuda):
            out = self.body.read(token[:, :PIECES], g)
        return out.float().unbind(1)


class GraphNet(nn.Module):
    """Pieces pass messages only along attacks: no attention, a fraction of its cost."""

    def __init__(self, dim=64, layers=2):
        super().__init__()
        self.dim, self.layers = dim, layers
        self.embed = nn.Embedding(769, dim, padding_idx=768)
        nn.init.normal_(self.embed.weight, std=0.1)
        self.mix = nn.ModuleList(nn.Linear(3 * dim, dim) for _ in range(layers))
        self.head = nn.Sequential(nn.Linear(dim, 32), nn.GELU(), nn.Linear(32, 1))
        nn.init.zeros_(self.head[2].weight); nn.init.zeros_(self.head[2].bias)

    def forward(self, b):
        g = attack_graph(b)
        x, live = self.embed(b.token), (b.token != 768).unsqueeze(2)
        for mix in self.mix:
            x = x + F.gelu(mix(torch.cat([x, g @ x, g.transpose(1, 2) @ x], 2))) * live
        return self.head(x.sum(1) / 8).squeeze(1)

    def cost(self):
        return self.layers * (22 * 3 * self.dim ** 2 + 2 * 40 * self.dim) + 32 * self.dim


MODELS = {
    "nnue": lambda: Nnue(128), "nnue512": lambda: Nnue(512),
    "relations": lambda: Relations(128),
    "transformer": lambda: Transformer(64), "attack": lambda: Transformer(64, graph=True),
    "graph": lambda: GraphNet(64),
    "graph128": lambda: GraphNet(128, 3),
    "transformer128": lambda: Transformer(128, 4, 8), "attack128": lambda: Transformer(128, 4, 8, graph=True),
    "attack256": lambda: Transformer(256, 6, 8, graph=True),
}
KINGS = torch.tensor(T.KING_LAYOUT)


def loss_of(model, b, weight=0.1):
    target = (1 - weight) * torch.sigmoid(b.score) + weight * b.result
    return ((torch.sigmoid(model(b)) - target) ** 2).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--models", default="nnue,relations,transformer,attack,graph")
    ap.add_argument("--minutes", type=float, default=3)
    ap.add_argument("--epochs", type=float, default=0, help="the same number of positions for all, instead of time")
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--scale", type=float, default=1.0, help="multiplies the teacher's scores")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tpu", action="store_true")
    ap.add_argument("--rest", type=float, default=0, help="after each step, rest this many times as long: 1 leaves a desktop usable")
    ap.add_argument("--out", default="", help="a folder for the trained models")
    args = ap.parse_args()
    xm = None
    if args.tpu:
        import torch_xla, torch_xla.core.xla_model as xm
        dev = xm.xla_device()
    else:
        dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    raw = np.memmap(args.data, dtype=np.uint8, mode="r").reshape(-1, 32)
    held = min(len(raw) // 20, 100_000)
    edges, train = edges_of(args.data), raw[:-held]
    print(f"{len(train):,} positions to train on, {held:,} held out, {dev}", flush=True)
    get = lambda at: Batch(torch.from_numpy(np.array(raw[at])).to(dev), torch.from_numpy(np.array(edges[at])).to(dev), args.scale)
    for name in args.models.split(","):
        torch.manual_seed(args.seed)
        rng = np.random.default_rng(args.seed)
        model = MODELS[name]().to(dev)
        steps = int(args.epochs * len(train) / args.batch)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        start, n, done = time.time(), 0, 0.0
        while done < 1:
            done = n / steps if steps else (time.time() - start) / (60 * args.minutes)
            for g in opt.param_groups:
                g["lr"] = args.lr * min(1, (n + 1) / 200) * (0.02 + 0.98 * (1 + math.cos(math.pi * min(done, 1))) / 2)
            began = time.time()
            at = np.sort(rng.integers(0, len(train), args.batch))
            b = get(at)
            opt.zero_grad(set_to_none=True)
            loss_of(model, b).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if xm:
                xm.mark_step()
                if n % 50 == 0:
                    xm.wait_device_ops()  # so that the clock measures work done
            n += 1
            if n % 2000 == 0:
                print(f"  {name}: {n * args.batch / 1e6:.0f}M positions, {time.time() - start:.0f} s", flush=True)
            if args.rest:
                if dev == "mps":
                    torch.mps.synchronize()  # one short job at a time
                time.sleep(args.rest * (time.time() - began))
        took = time.time() - start
        # A graphics error can spoil a step without stopping the run.
        assert all(torch.isfinite(p).all() for p in model.parameters()), f"{name}: broken weights"
        with torch.no_grad():
            loss = 0.0
            for i in range(len(train), len(raw), 4096):
                part = slice(i, min(i + 4096, len(raw)))
                loss += loss_of(model, get(part)).item() * (part.stop - i) / held
        size = sum(p.numel() for p in model.parameters())
        print(f"{name:12} loss {loss:.5f}  cost {model.cost():>8,} multiply-adds  {size:>9,} weights  "
              f"{n * args.batch / 1e6:.1f}M positions in {took:.0f} s", flush=True)
        if args.out:
            torch.save({k: v.cpu() for k, v in model.state_dict().items()}, os.path.join(args.out, name + ".pt"))


if __name__ == "__main__":
    main()
