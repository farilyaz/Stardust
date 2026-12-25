"""A trained Mentor (`mentor.weights`) as the file the engine reads (src/mentor.rs).

    python3 lab/export_mentor.py mentor.weights stardust.mentor
"""
import struct, sys
import torch


def parts(state, blocks):
    yield state["embed.weight"][:768]  # the padding row stays behind
    for i in range(blocks):
        at = f"blocks.{i}."
        for name in ("n1.weight", "n1.bias", "qkv.weight", "out.weight", "out.bias", "bias", "n2.weight",
                     "n2.bias", "mlp.0.weight", "mlp.0.bias", "mlp.2.weight", "mlp.2.bias"):
            yield state[at + name]
    for name in ("norm.weight", "norm.bias", "head.weight", "head.bias"):
        yield state[name]


def write(state, path):
    state = {k.removeprefix("body."): v.float() for k, v in state.items()}
    blocks = 1 + max(int(k.split(".")[1]) for k in state if k.startswith("blocks."))
    sizes = state["embed.weight"].shape[1], blocks, len(state["blocks.0.bias"])
    with open(path, "wb") as f:
        f.write(b"SDMENT01" + struct.pack("<III", *sizes))
        for t in parts(state, blocks):
            f.write(t.contiguous().numpy().astype("<f4").tobytes())
    return sizes


if __name__ == "__main__":
    print(write(torch.load(sys.argv[1], map_location="cpu")["net"], sys.argv[2]))
