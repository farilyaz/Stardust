"""Trains Stardust's search-worthiness model from `stardust gen-worth` data.

Each position was searched deliberately deep. It is *worthy* when the deep
score beats the static score by at least --margin centipawns: something is
hidden there (a sacrifice, a defence) that pruning on the static score would
miss. The model is a small head on the evaluation network's accumulator, which
stays frozen, so it reads the position the way the evaluator does.

The threshold is set strictly: the model calls a position worthy whenever it is
at all likely, so it catches --recall of the worthy positions in held-out data.

    python3 kaggle/train_worth.py --data worth-1.bin,worth-2.bin --net nets/stardust.nnue --out stardust.worth
"""
import argparse, os, struct, sys, time
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_gpu import RECORD, Net, decode, load_network  # noqa: E402

MAGIC = b"SDWORTH1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--net", default="nets/stardust.nnue")
    ap.add_argument("--out", default="stardust.worth")
    ap.add_argument("--margin", type=int, default=100)
    ap.add_argument("--hidden", type=int, default=8, help="neurons in the head")
    ap.add_argument("--recall", type=float, default=0.9)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=4096)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    raw = np.concatenate([np.fromfile(p, dtype=np.uint8) for p in args.data.split(",")])
    rec = torch.from_numpy(raw[: len(raw) - len(raw) % RECORD].reshape(-1, RECORD).copy())
    deep = (rec[:, 26].int() | rec[:, 27].int() << 8).short().float()
    stat = (rec[:, 29].int() | rec[:, 30].int() << 8).short().float()
    label = (deep - stat >= args.margin).float()
    print(f"{len(rec):,} positions, {label.mean() * 100:.1f}% worthy", flush=True)

    data = open(args.net, "rb").read()
    h, kings = struct.unpack("<I", data[8:12])[0], list(data[12:44])
    net = Net(h, kings).to(dev)
    load_network(net, args.net)
    net.requires_grad_(False)

    def features(r):
        own_b, opp_b, own, opp, _, _, _ = decode(r.to(dev), torch.tensor(kings, device=dev), net.rows)
        def side(ib, i):
            b = torch.nn.functional.embedding_bag(ib, net.ft, mode="sum", padding_idx=net.rows)
            s = torch.nn.functional.embedding_bag(i, net.factor, mode="sum", padding_idx=len(net.factor) - 1)
            return b + s + net.fb
        a = torch.cat([side(own_b, own), side(opp_b, opp)], 1).clamp(0, 1)
        return a * a

    n = len(rec)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(1))
    held, train = perm[: max(n // 20, 1)], perm[max(n // 20, 1):]
    k = args.hidden
    w1 = torch.nn.Parameter(torch.randn(k, 2 * h, device=dev) * 0.01)
    b1 = torch.nn.Parameter(torch.zeros(k, device=dev))
    w2 = torch.nn.Parameter(torch.randn(k, device=dev) * 0.1)
    b2 = torch.nn.Parameter(torch.zeros(1, device=dev))
    params = [w1, b1, w2, b2]
    opt = torch.optim.Adam(params, lr=0.001)
    pos = label[train].mean().clamp(0.01, 0.99)
    weight = (1 - pos) / pos  # balance the classes

    def logits(idx):
        x = features(rec[idx])
        return ((x @ w1.t() + b1).clamp(min=0) @ w2) + b2

    def held_out():
        with torch.no_grad():
            out = torch.cat([logits(held[i : i + args.batch]) for i in range(0, len(held), args.batch)])
        return torch.sigmoid(out).cpu(), label[held]

    start = time.time()
    for epoch in range(1, args.epochs + 1):
        order = train[torch.randperm(len(train))]
        for i in range(0, len(order), args.batch):
            idx = order[i : i + args.batch]
            y = label[idx].to(dev)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits(idx), y, pos_weight=weight.to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
        if epoch % 5 == 0 or epoch == args.epochs:
            p, y = held_out()
            t = p[y == 1].quantile(1 - args.recall).item() if (y == 1).any() else 0.5
            flagged = (p >= t).float().mean().item()
            caught = (p[y == 1] >= t).float().mean().item()
            print(f"epoch {epoch}: threshold {t:.3f} flags {flagged * 100:.0f}% of positions, "
                  f"catches {caught * 100:.0f}% of worthy ones ({time.time() - start:.0f} s)", flush=True)

    p, y = held_out()
    threshold = p[y == 1].quantile(1 - args.recall).item() if (y == 1).any() else 0.5
    out = bytearray(MAGIC) + struct.pack("<IIf", h, k, threshold)
    for t in params:
        out += t.detach().float().cpu().numpy().astype("<f4").tobytes()
    open(args.out, "wb").write(out)
    print(f"wrote {args.out}: threshold {threshold:.3f}", flush=True)


if __name__ == "__main__":
    main()
