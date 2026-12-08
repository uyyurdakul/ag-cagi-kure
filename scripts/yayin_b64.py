"""Yayın alanı ikili dosya sunmadığı için sitenin okuduğu ikili verilerin base64 .txt kopyasını üretir."""
import base64, pathlib
ROOT = pathlib.Path(__file__).resolve().parent.parent / "public" / "data"
FILES = ["planet_elev.i16", "planet_meta.u8", "planet_river.u8", "sim/elev_sim.i16", "sim/river_sim.u8", "sim/biyom.u8"]
for f in FILES:
    src = ROOT / f
    raw = src.read_bytes()
    dst = src.with_name(src.name + ".b64.txt")
    dst.write_text(base64.b64encode(raw).decode("ascii"), encoding="ascii")
    assert base64.b64decode(dst.read_text(encoding="ascii")) == raw
    print(dst.name, len(raw))
