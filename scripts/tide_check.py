"""Checks that the trainer and the engine agree on two-clock networks (RESEARCH-V4.md): a random
network with strong settings is written by the trainer and read by the engine.

    python3 scripts/tide_check.py FENS WORK_FOLDER [HIDDEN SLOW NECK] [flat]
"""
import os, subprocess, sys
import numpy as np, torch
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "kaggle"))
import train_gpu as T

engine = os.path.join(here, "..", "target", "release", "stardust")
fens = [l.split("|")[0].strip() for l in open(sys.argv[1]) if l.strip()][:2000]
work = sys.argv[2]
hidden, slow, neck = map(int, sys.argv[3:6]) if len(sys.argv) > 5 else (1024, 128, 32)
kings = [0] * 32 if "flat" in sys.argv else T.NOVA_KINGS
T.NOVA = True
for gate, scales in ((True, True), (True, False), (False, True)):
    torch.manual_seed(7)
    net = T.Tide(hidden, kings, slow, gate, False, "", neck, scales, "pawns")
    with torch.no_grad():
        net.ft.normal_(0, 0.08), net.ss.normal_(0, 0.2)
        net.w2.mul_(2.0)
        if gate:
            net.sg.weight.normal_(0, 0.6)
        if scales:
            net.sl.weight.normal_(0, 0.5), net.sl.bias.normal_(0, 0.1)
        net.zero_padding()
        net.clamp_weights()
    path = os.path.join(work, f"tide-{hidden}-{int(gate)}{int(scales)}.nnue")
    T.save_tide(net, path)
    # Compare with what is in the file: the first layer and L2 are whole numbers there.
    with torch.no_grad():
        net.ft[: net.rows] = torch.round(net.merged() * T.QA) / T.QA
        net.factor.zero_()
        net.fb.copy_(torch.round(net.fb * T.QA) / T.QA)
        net.w2.copy_(torch.round(net.w2 * T.QB) / T.QB)
    text, rec = os.path.join(work, "check.txt"), os.path.join(work, "check.bin")
    open(text, "w").write("".join(f"{f}|0|0.5\n" for f in fens))
    subprocess.run([engine, "convert", "--data", text, "--out", rec], check=True, stdout=subprocess.DEVNULL)
    out = subprocess.run([engine, "nnue-eval", "--net", path], input="\n".join(fens), text=True, capture_output=True, check=True)
    rust = np.array([list(map(int, l.split())) for l in out.stdout.splitlines()])
    data = torch.from_numpy(np.fromfile(rec, dtype=np.uint8).reshape(-1, 32))
    assert len(data) == len(rust), (len(data), len(rust))
    with torch.no_grad():
        own_b, opp_b, own, opp, bucket, _, _ = T.decode(data, torch.tensor(kings), net.rows)
        x, u = net(own_b, opp_b, own, opp, bucket)
    py = np.stack([(x * 400).clamp(-20000, 20000).numpy(), (u * 400).clamp(0, 400).numpy()], 1)
    d = np.abs(py - rust)
    print(f"gate {gate}, scales {scales}: {len(d)} positions, score differs by {d[:, 0].mean():.2f} on average and "
          f"{d[:, 0].max():.1f} at most, uncertainty {d[:, 1].max():.1f}; scores {py[:, 0].min():.0f} to {py[:, 0].max():.0f}", flush=True)
