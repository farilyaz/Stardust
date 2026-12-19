import sys, numpy as np, torch
sys.path.insert(0, sys.argv[1])
import train_gpu as T
torch.set_num_threads(1)
net = T.Net(1024, T.KING_LAYOUT, ()); T.load_network(net, sys.argv[2])
F = torch.nn.functional
rng = np.random.default_rng(1)
recs = []
for path, n in [(sys.argv[3], 700_000), (sys.argv[4], 300_000)]:
    m = np.memmap(path, dtype=np.uint8, mode="r").reshape(-1, 32)
    recs.append(np.asarray(m[np.sort(rng.choice(len(m), n, replace=False))]))
rec = torch.from_numpy(np.concatenate(recs))
h = 1024
mid = torch.zeros(h); dead = torch.zeros(h); full = torch.zeros(h); count = 0
with torch.no_grad():
    for i in range(0, len(rec), 20000):
        own_b, opp_b, own, opp, bucket, _, _ = T.decode(rec[i:i+20000], torch.tensor(net.kings), net.rows)[:7]
        for ib, ip in [(own_b, own), (opp_b, opp)]:
            a = F.embedding_bag(ib, net.ft, mode="sum", padding_idx=net.rows) + F.embedding_bag(ip, net.factor, mode="sum", padding_idx=T.FEATURES) + net.fb
            mid += ((a > 0) & (a < 1)).float().sum(0); dead += (a <= 0).float().sum(0); full += (a >= 1).float().sum(0)
            count += len(a)
mid /= count; dead /= count; full /= count
print(f"{count} side-positions")
for t in [0.0, 1e-4, 1e-3, 1e-2, 0.05]:
    print(f"neurons varying in <= {t:.4%} of positions: {(mid <= t).sum().item()}  (always 0: {((dead >= 1 - t)).sum().item()}, always 1: {((full >= 1 - t)).sum().item()})")
print("median share of positions where a neuron varies:", round(mid.median().item(), 4))
np.save(sys.argv[5], mid.numpy())
