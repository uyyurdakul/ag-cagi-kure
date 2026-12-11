"""Umayri arazi yamasi uretici (Godot prototipi).

Girdi : public/data/g0_4320 (4320x2160, ~9 km/piksel) yukseklik + nehir.
Cikti : godot/data/umayri_yukseklik.bin  (float32 LE, N*N, metre)
        godot/data/umayri_nehir.bin      (float32 LE, N*N, 0..1 nehir maskesi)
        godot/data/umayri_meta.json

TAHMIN: G0 verisi ~9 km/piksel; 2.4 km'lik yama tek pikselden kucuk. Bu yuzden
kaba veriden yalniz egim yonu, taban kotu ve nehir yonu alinir; ayrintiyi
sabit tohumlu fraktal gurultu ekler. Dunya yeniden uretilirse yama da degisir.
Calistir: python3 -I godot/tools/umayri_yama.py
"""
import json
from pathlib import Path
import numpy as np

KOK = Path(__file__).resolve().parents[2]
G0 = KOK / "public/data/g0_4320"
CIKIS = KOK / "godot/data"
W, H = 4320, 2160
CX, CY = 2436, 1113          # nehrin Umayri icinden gectigi kaba piksel
YARICAP = 4                  # kaba pencere (+-4 piksel ~ +-37 km)
N = 513                      # ornek sayisi
BOYUT = 2048.0               # yama kenari (m); aralik 4 m  -> 4.2 km2
TOHUM = 1789

e = np.fromfile(G0 / "planet_elev.i16", "<i2").reshape(H, W).astype(np.float32)
r = np.fromfile(G0 / "planet_river.u8", np.uint8).reshape(H, W)
ys, xs = slice(CY - YARICAP, CY + YARICAP + 1), slice(CX - YARICAP, CX + YARICAP + 1)
ec, rc = e[ys, xs], r[ys, xs]

# nehir yonu: nehir piksellerinin ana ekseni (PCA)
yy, xx = np.nonzero(rc > 100)
pts = np.stack([xx - xx.mean(), yy - yy.mean()], 1).astype(np.float64)
w, v = np.linalg.eigh(pts.T @ pts)
yon = v[:, 1] if v[1, 1] * 1 >= 0 else -v[:, 1]
if yon[0] < 0: yon = -yon   # dogu/guney'e akis
# yerel egim (kaba kot gradyani), m/km; piksel ~9.3 km
gy, gx = np.gradient(ec)
egim = np.array([gx.mean(), gy.mean()]) / 9.3   # m/km, x=dogu, y=guney

rng = np.random.default_rng(TOHUM)

def fbm(n, oktav, baslangic_periyot):
    """Bilinear-bicubic degil, kosegen-yumusak degerli gurultu toplami."""
    toplam = np.zeros((n, n), np.float32); genlik = 1.0; norm = 0.0
    for o in range(oktav):
        p = max(2, int(baslangic_periyot / (2 ** o)))
        g = rng.random((n // p + 3, n // p + 3)).astype(np.float32)
        t = np.arange(n) / p; i = t.astype(int); f = t - i
        f = f * f * (3 - 2 * f)
        a = g[np.ix_(i, i)]; b = g[np.ix_(i, i + 1)]; c = g[np.ix_(i + 1, i)]; d = g[np.ix_(i + 1, i + 1)]
        fx = f[None, :]; fy = f[:, None]
        toplam += genlik * ((a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy)
        norm += genlik; genlik *= 0.5
    return toplam / norm - 0.5

# yama koordinati: u ekseni nehir yonunde, v dik
lin = (np.arange(N) / (N - 1) - 0.5) * BOYUT
X, Z = np.meshgrid(lin, lin)                 # X dogu, Z guney (Godot +Z guney sayilir)
u = X * yon[0] + Z * yon[1]
v_ = -X * yon[1] + Z * yon[0]

taban = float(ec.mean())
yuzey = taban + (egim[0] * X + egim[1] * Z) / 1000.0
tepe = fbm(N, 7, 256) * 90.0 + fbm(N, 5, 64) * 18.0       # tahmin: genlik
kivrim = fbm(N, 3, 400) * 220.0                            # nehir menderes ofseti
# nehir cizgisi: v = kivrim(u) ekseninde
ui = np.clip(((lin / BOYUT + 0.5) * (N - 1)).astype(int), 0, N - 1)
merkez = np.interp(lin, lin, fbm(N, 3, 300)[N // 2] * 260.0)   # 1B menderes
v_nehir = np.interp(u, lin, merkez)                              # her noktanin u'sunda
d = np.abs(v_ - v_nehir)
GENIS = 9.0                                                      # m, nehir yarim genisligi
vadi = 1.0 - np.clip(d / 260.0, 0, 1) ** 1.6                      # nehre dogru vadi
yuk = yuzey + tepe * (1 - 0.7 * vadi)
nehir_ac = np.clip(1.0 - (d - GENIS) / 6.0, 0, 1) * (d > -1)
kanal = np.clip(1.0 - d / GENIS, 0, 1)
yuk = yuk - 6.0 * vadi - 5.0 * kanal
# nehir yatagini tek kota duzgunce indir (akis yonunde hafif egim)
su_kot = yuk.min() + 0.0
nehir = (d < GENIS * 1.15).astype(np.float32)
# gelisigüzel yukseklik kaymasini gider: min'i 0'a cek
yuk = yuk - yuk.min()

CIKIS.mkdir(parents=True, exist_ok=True)
yuk.astype("<f4").tofile(CIKIS / "umayri_yukseklik.bin")
nehir.astype("<f4").tofile(CIKIS / "umayri_nehir.bin")
meta = {
    "n": N, "boyut_m": BOYUT, "adim_m": BOYUT / (N - 1),
    "kaynak": "public/data/g0_4320", "kaba_piksel": [CX, CY],
    "kaba_taban_kot_m": taban, "min_m": float(yuk.min()), "max_m": float(yuk.max()),
    "nehir_yon": [float(yon[0]), float(yon[1])],
    "tahmin": "Ayrinti sentetik fraktal; G0 verisi ~9 km/piksel oldugu icin yalniz taban kot, egim ve nehir yonu gercek.",
}
(CIKIS / "umayri_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
print(meta)
