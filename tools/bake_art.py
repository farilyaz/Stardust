"""Bakes the terminal board's pictures into src/tui/art.bin: bake_art.py FOLDER_WITH_PIECE_PNGS

Twelve pieces (white then black, pawn to king), each 128x128 in three planes: cover, line or fill,
and light. Then six words, each as width and height (u16, little endian) and a mask."""
import struct, sys, pathlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import distance_transform_edt, gaussian_filter as blur

src, out = pathlib.Path(sys.argv[1]), pathlib.Path(__file__).parent.parent / "src/tui/art.bin"
N, data = 128, b""
small = lambda a: np.asarray(Image.fromarray(a.astype(np.float32)).resize((N, N), Image.LANCZOS))
byte = lambda a: np.clip(a * 255 + 0.5, 0, 255).astype(np.uint8).tobytes()
for side in "wb":
    for kind in "pnbrqk":
        im = Image.open(src / f"{side}{kind}.svg.png").convert("L")
        flood, e = im.copy(), im.size[0] - 1
        for corner in ((0, 0), (e, 0), (0, e), (e, e)):
            ImageDraw.floodfill(flood, corner, 77, thresh=70)
        ink, cover = np.asarray(im, np.float32) / 255, (np.asarray(flood) != 77).astype(np.float32)
        k = im.size[0] / 90
        h = np.minimum(distance_transform_edt(cover > 0.5) / k, 13)
        h = blur(np.sqrt(np.maximum(1 - (1 - h / 13) ** 2, 0)) * 13, 1.1 * k)
        gy, gx = np.gradient(h, 1 / k)
        light = (0.55 * gx + 0.65 * gy + 0.55) / np.sqrt(1 + gx * gx + gy * gy)
        data += byte(small(cover)) + byte(small(ink)) + byte(small(light) / 2 + 0.25)
face = next(f for j in range(12) if (f := ImageFont.truetype("/System/Library/Fonts/Supplemental/Baskerville.ttc", 118, index=j)).getname()[1] == "SemiBold")
for word in ("Stardust", "Checkmate", "Stalemate", "Draw", "White wins", "Black wins"):
    l, t, r, b = face.getbbox(word)
    m = Image.new("L", (r - l + 4, b - t + 4))
    ImageDraw.Draw(m).text((2 - l, 2 - t), word, font=face, fill=255)
    data += struct.pack("<HH", *m.size) + m.tobytes()
out.write_bytes(data)
print(len(data), "bytes")
