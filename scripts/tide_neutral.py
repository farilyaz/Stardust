"""Adds a slow network that changes nothing to a Nova file, to measure what it costs: the search
tree stays the same.    python3 scripts/tide_neutral.py nova.nnue out.nnue SLOW NECK GATE SCALE"""
import struct, sys
import numpy as np
fast = open(sys.argv[1], "rb").read()
slow, neck, gate, scale = map(int, sys.argv[3:7])
half = struct.unpack("<I", fast[8:12])[0] // 2
rng = np.random.default_rng(1)
r = lambda n: (rng.standard_normal(n) * 0.1).astype("<f4").tobytes()
z = lambda n: bytes(4 * n)
parts = [b"SDNNUE08", struct.pack("<5I", slow, neck, gate, scale, len(fast)), fast, r(128 * slow), r(slow),
         r(slow * neck), r(neck), z(gate * neck * half), z(gate * half), z(scale * 2 * neck * 96), z(scale * 96)]
open(sys.argv[2], "wb").write(b"".join(parts))
