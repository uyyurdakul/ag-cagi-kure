"""Dışa aktarılan düz harita PNG'sini doğrular: 4096x2160, 300 dpi (pHYs 11811 px/m). Kullanım: py -3 scripts/dogrula_png.py dosya.png"""
import struct, sys
from PIL import Image

path = sys.argv[1]
raw = open(path, "rb").read()
assert raw[:8] == b"\x89PNG\r\n\x1a\n", "PNG imzası yok"
i, phys = 8, None
while i < len(raw):
    n, typ = struct.unpack(">I4s", raw[i:i + 8])
    if typ == b"pHYs":
        phys = struct.unpack(">IIB", raw[i + 8:i + 17])
    i += 12 + n
assert phys == (11811, 11811, 1), f"pHYs beklenen (11811,11811,1): {phys}"
im = Image.open(path)
assert im.size == (4096, 2160), f"boyut {im.size}"
dpi = im.info["dpi"]
assert all(abs(d - 300) < 0.01 for d in dpi), f"dpi {dpi}"
print(f"TAMAM: {im.size} {im.mode} dpi={tuple(round(d,2) for d in dpi)} pHYs={phys}")
