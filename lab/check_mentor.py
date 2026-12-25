"""Does the engine compute what the trainer's network computes? Random weights go through
`export_mentor.write`, then every position through both.

    stardust-binary FENS on the command line: python3 lab/check_mentor.py ./stardust fens.txt
"""
import os, subprocess, sys, tempfile
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export_mentor, lab

engine, fens = sys.argv[1:3]
torch.manual_seed(3)
worst = 0
for dim in (128, 256, 384):
    net = lab.Mentor(dim)
    torch.nn.init.normal_(net.body.head.weight, std=0.1)  # it starts at zero, which would test nothing
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "m")
        export_mentor.write(net.state_dict(), path)
        run = subprocess.run([engine, "mentor-eval", "--mentor", path], stdin=open(fens), capture_output=True, text=True)
    print(run.stderr.strip())
    rows = [line.split() for line in run.stdout.splitlines()]
    rec = torch.from_numpy(np.array([list(bytes.fromhex(r[0])) for r in rows], dtype=np.uint8))
    own = lab.T.decode(rec, torch.tensor(lab.T.KING_LAYOUT), lab.T.FEATURES * 8)[2]
    with torch.no_grad():
        score, error = net(rec, own)
    ours = torch.tensor([[float(r[1]), float(r[2])] for r in rows])
    theirs = torch.stack([score, error], 1) * lab.T.SCALE
    off = (ours - theirs).abs().max().item()
    worst = max(worst, off)
    print(f"width {dim}: {len(rows)} positions, scores {theirs[:, 0].min():.0f} to {theirs[:, 0].max():.0f}, "
          f"largest difference {off:.4f} centipawns", flush=True)
sys.exit(worst > 0.1)
