import sys, numpy as np, torch
sys.path.insert(0, sys.argv[1])
import train_gpu as T
torch.set_num_threads(1)
F = torch.nn.functional
net = T.Net(1024, T.KING_LAYOUT, ()); T.load_network(net, sys.argv[2])
h = 1024
rng = np.random.default_rng(7)
m = np.memmap(sys.argv[3], dtype=np.uint8, mode="r").reshape(-1, 32)
idx = rng.choice(len(m), 600_000, replace=False)
fit = torch.from_numpy(np.asarray(m[np.sort(idx[:500_000])]))
held = np.asarray(m[np.sort(idx[500_000:])]); held.tofile(sys.argv[4] + "/held.bin")
# Mean SCReLU activation of each neuron in each half (own, other), per output bucket.
s = torch.zeros(T.BUCKETS, 2 * h); n = torch.zeros(T.BUCKETS)
with torch.no_grad():
    for i in range(0, len(fit), 20000):
        own_b, opp_b, own, opp, bucket = T.decode(fit[i:i+20000], torch.tensor(net.kings), net.rows)[:5]
        side = lambda ib, ip: F.embedding_bag(ib, net.ft, mode="sum", padding_idx=net.rows) + F.embedding_bag(ip, net.factor, mode="sum", padding_idx=T.FEATURES) + net.fb
        act = torch.cat([side(own_b, own), side(opp_b, opp)], 1).clamp(0, 1) ** 2
        s.index_add_(0, bucket, act); n.index_add_(0, bucket, torch.ones(len(bucket)))
    mean = s / n.clamp(min=1)[:, None]                       # [B, 2H]
    w = net.ow[:, 0, :]                                       # score weights [B, 2H]
    share = n / n.sum()
    contrib = (mean * w.abs() * share[:, None]).sum(0)        # expected |contribution|
    imp = contrib[:h] + contrib[h:]
    order = torch.argsort(imp, descending=True)
    for k in [960, 896, 768, 640, 512]:
        keep = torch.sort(order[:k]).values; drop = torch.sort(order[k:]).values
        p = T.Net(k, T.KING_LAYOUT, ())
        p.ft.copy_(net.ft[:, keep]); p.factor.copy_(net.factor[:, keep]); p.fb.copy_(net.fb[keep])
        cols = torch.cat([keep, keep + h]); dcols = torch.cat([drop, drop + h])
        p.ow.copy_(net.ow[:, :, cols])
        # Fold the dropped neurons' average contribution into the biases.
        p.ob.copy_(net.ob + torch.einsum("boj,bj->bo", net.ow[:, :, dcols], mean[:, dcols]))
        T.save(p, f"{sys.argv[4]}/pruned-{k}.nnue")
    print("kept importance share:", {k: round((imp[order[:k]].sum() / imp.sum()).item(), 4) for k in [960, 896, 768, 640, 512]})
