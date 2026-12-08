"""Ağ Çağı · G1 küresel yükseklik verisi (küp-küre, altı yüz, 512² nokta).

G0 eşdikdörtgen verisini (public/data/planet_*.u8/i16) alır, gerçek kota oturtur,
deniz tabanını katmanlar ve altı küp yüzüne örnekler. Rhino yok; numpy + scipy + PIL.

Çıktılar:
  public/data/g1/face{0..5}_elev.i16   512x512 int16 LE, metre (+kara/buz, -deniz)
  public/data/g1/face{0..5}_region.u8  512x512 uint8 (G0 bölge kodu: 0 deniz, 1 Alazken ... 8 bilinmeyen, 9 kutup buzu)
  public/data/g1/g1_meta.json          yüz tabanları, ölçüm özeti
  scripts/g1_onizleme/*.png            tepe gölgeli önizlemeler
  scripts/g1_olcum.json                ölçüm özeti
Yüz yönleri (x=cos(enlem)cos(boylam), y=cos(enlem)sin(boylam), z=sin(enlem); a=sağ, b=yukarı, eşaçılı tan eşlemesi):
  0:+X (1,a,b)  1:+Y (-a,1,b)  2:-X (-1,-a,b)  3:-Y (a,-1,b)  4:+Z (b,-a,1)  5:-Z (b,a,-1)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from build_world_data import blur_f32, fbm_grid

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "public" / "data"
OUT = DATA / "g1"
PREV = HERE / "g1_onizleme"
OUT.mkdir(parents=True, exist_ok=True)
PREV.mkdir(parents=True, exist_ok=True)

W, H, N = 2048, 1024, 512
R = 6371.0
PX_KM = R * np.radians(180.0 / H)  # ~19,6 km (G0 satır aralığı)


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def softplus(x, k):
    return k * np.logaddexp(0.0, x / k)


# ── G0 yükle ──
elev0 = np.fromfile(DATA / "planet_elev.i16", "<i2").reshape(H, W).astype(np.float32)
meta0 = np.fromfile(DATA / "planet_meta.u8", np.uint8).reshape(H, W, 4)
reg = meta0[..., 0]
land = elev0 > 0
lat_r = np.radians(90.0 - (np.arange(H) + 0.5) * 180.0 / H)[:, None] * np.ones((1, W))
lon_r = np.radians(-180.0 + (np.arange(W) + 0.5) * 360.0 / W)[None, :] * np.ones((H, 1))
lat_d, lon_d = np.degrees(lat_r), np.degrees(lon_r)
xyz = np.stack([np.cos(lat_r) * np.cos(lon_r), np.cos(lat_r) * np.sin(lon_r), np.sin(lat_r)], -1)


def edge_mask(m):
    """Maskenin kenar hücreleri: 4 komşudan biri karşı sınıfta (x sarar)."""
    n = np.zeros_like(m)
    n[1:] |= m[:-1] != m[1:]
    n[:-1] |= m[1:] != m[:-1]
    n |= np.roll(m, 1, 1) != m
    n |= np.roll(m, -1, 1) != m
    return n


# ── Kıyıya gerçek km uzaklığı (küre üzerinde, KD-ağacı) ──
e_mask = edge_mask(land)
land_edge = e_mask & land
sea_edge = e_mask & ~land
t_land = cKDTree(xyz[land_edge])
t_sea = cKDTree(xyz[sea_edge])


def arc_km(chord):
    return 2.0 * R * np.arcsin(np.clip(chord / 2.0, 0.0, 1.0))


d_sea_f = np.zeros((H, W), np.float32)
near_reg = np.zeros((H, W), np.uint8)
ds, ix = t_land.query(xyz[~land])
d_sea_f[~land] = np.maximum(arc_km(ds) - PX_KM / 2, 1.0)
near_reg[~land] = reg[land_edge][ix]
d_land_f = np.zeros((H, W), np.float32)
dl, _ = t_sea.query(xyz[land])
d_land_f[land] = np.maximum(arc_km(dl) - PX_KM / 2, 1.0)

# ── KARA ──
# 1) bölgesel zirve sınırı (K3=Burkudor 3-4,5 km; Alazken 1,5-2,5; Tamuk 2,5-3,8)
caps = {1: 2500.0, 2: 3700.0, 3: 2600.0, 4: 4500.0, 5: 2800.0, 6: 2400.0, 7: 3200.0, 8: 3400.0}
wsum = np.full((H, W), 1e-6, np.float32)
capf = np.zeros((H, W), np.float32)
for r, c in caps.items():
    w = blur_f32(((reg == r) & land).astype(np.float32), 2.0, wrap_x=True)
    wsum += w
    capf += w * c
capf = np.where(wsum > 0.05, capf / wsum, 4500.0)
e = elev0.copy()
over = np.maximum(e - capf, 0.0)
e = np.where(land & (reg != 9), e - 0.92 * softplus(e - capf, 60.0) + 0.0 * over, e)

# 2) kıyıdan eğim sınırı: kıyıda basamak yok (25 m + 20 m/km)
cap_c = 25.0 + 20.0 * d_land_f
e = np.where(land & (reg != 9), e - 0.9 * softplus(e - cap_c, 80.0), e)

# 3) ova eğimi + düşük frekanslı dalgalanma (tam düz kara kalmasın)
und = fbm_grid(H, W, seed=2025, octaves=[(7.0, 1.0), (3.0, 0.6), (1.4, 0.3)], wrap_x=True)
und_fine = fbm_grid(H, W, seed=2026, octaves=[(1.6, 1.0), (0.8, 0.6)], wrap_x=True)
base = 2.0 + 0.25 * np.minimum(d_land_f, 600.0)
amp = 14.0 * smooth(d_land_f / 25.0) + 26.0 * smooth(d_land_f / 120.0)
e_land = np.maximum(e, base) + amp * und + 2.5 * und_fine * smooth(d_land_f / 20.0)
e_land = np.maximum(e_land, 1.5 + 0.1 * np.minimum(d_land_f, 80.0))
# 4) kutup buzu: ince kabuk, hafif dalga
ice = land & (reg == 9)
e_ice = np.clip(elev0 + 10.0 * und + 3.0 * und_fine, 6.0, 190.0)
e_land = np.where(ice, e_ice, e_land)

# ── DENİZ TABANI ──
nz = fbm_grid(H, W, seed=3001, octaves=[(40.0, 1.0), (14.0, 0.4)], wrap_x=True)
nz2 = fbm_grid(H, W, seed=3002, octaves=[(30.0, 1.0)], wrap_x=True)
nz3 = fbm_grid(H, W, seed=3003, octaves=[(6.0, 1.0), (2.5, 0.5)], wrap_x=True)
sh_w = 50.0 + 100.0 * smooth(0.5 + 0.35 * nz)          # sahanlık genişliği 50-150 km
sl_w = 90.0 + 90.0 * smooth(0.5 + 0.35 * nz2)           # yamaç genişliği 90-180 km
ds_ = d_sea_f
abyss = 4000.0 + 280.0 * np.clip(nz2, -1.5, 1.5) + 55.0 * nz3 * smooth((ds_ - 300.0) / 300.0)
shelf = 200.0 * np.clip(ds_ / sh_w, 0.0, 1.0) ** 1.3 + 4.0
d1 = np.clip((ds_ - sh_w) / sl_w, 0.0, 1.0)
d2 = np.clip((ds_ - sh_w - sl_w) / 350.0, 0.0, 1.0)
depth = np.where(
    ds_ <= sh_w,
    shelf,
    204.0 + (0.80 * abyss - 204.0) * smooth(d1) + 0.20 * abyss * smooth(d2),
)
# okyanus ortası sırt (tepe ~2,5 km derinlik), kıyıdan uzakta
lat_fade = np.clip((72.0 - np.abs(lat_d)) / 20.0, 0.0, 1.0)
wig = 12.0 * np.sin(np.radians(lat_d * 2.2)) + 6.0 * nz2
ridge = np.exp(-((np.abs(lon_d) - (90.0 + wig)) / 13.0) ** 2) * lat_fade * smooth((ds_ - 500.0) / 500.0)
depth = depth - 1750.0 * ridge * (0.85 + 0.15 * np.clip(nz3, -1, 1)) + 70.0 * nz3 * ridge
# hendek: Tamuk'un doğu kıyısı açığında (kıyıdan ~300 km), 7-9 km
east = np.zeros((H, W), np.float32)
dl_lon = ((lon_d[~land] - lon_d[land_edge][ix] + 180.0) % 360.0) - 180.0
east[~land] = (near_reg[~land] == 2) & (dl_lon > 0.5)
east = blur_f32(east, 3.0, wrap_x=True)
tr = np.exp(-(((ds_ - 300.0) / 75.0) ** 2)) * np.clip(east * 1.6, 0.0, 1.0) * (0.9 + 0.12 * nz)
depth = depth + 5000.0 * tr
e_sea = -np.maximum(depth, 4.0)

elev = np.where(land, e_land, e_sea).astype(np.float32)
region = np.where(land, reg, 0).astype(np.uint8)
region = np.where(land & (reg == 0), 8, region)

# ── Küp-küre örnekleme ──
def face_dirs():
    t = np.tan(((np.arange(N) + 0.5) / N - 0.5) * np.pi / 2.0)
    a, b = np.meshgrid(t, t[::-1])  # b yukarı (satır 0 = üst)
    one = np.ones_like(a)
    fs = [
        (one, a, b), (-a, one, b), (-one, -a, b), (a, -one, b), (b, -a, one), (b, a, -one),
    ]
    out = []
    for x, y, z in fs:
        n = np.sqrt(x * x + y * y + z * z)
        out.append((x / n, y / n, z / n))
    return out


def sample(arr, lat_deg, lon_deg, nearest=False):
    fy = (90.0 - lat_deg) / 180.0 * H - 0.5
    fx = (lon_deg + 180.0) / 360.0 * W - 0.5
    if nearest:
        yi = np.clip(np.rint(fy).astype(int), 0, H - 1)
        xi = np.rint(fx).astype(int) % W
        return arr[yi, xi]
    y0 = np.clip(np.floor(fy).astype(int), 0, H - 2)
    ty = np.clip(fy - y0, 0.0, 1.0)
    x0 = np.floor(fx).astype(int)
    tx = fx - x0
    x0 %= W
    x1 = (x0 + 1) % W
    return (arr[y0, x0] * (1 - tx) + arr[y0, x1] * tx) * (1 - ty) + (arr[y0 + 1, x0] * (1 - tx) + arr[y0 + 1, x1] * tx) * ty


faces_e, faces_r, faces_xyz = [], [], []
for k, (x, y, z) in enumerate(face_dirs()):
    la = np.degrees(np.arcsin(np.clip(z, -1, 1)))
    lo = np.degrees(np.arctan2(y, x))
    fe = np.rint(np.clip(sample(elev, la, lo), -10000, 6000)).astype("<i2")
    fr = sample(region, la, lo, nearest=True).astype(np.uint8)
    # kıyı tutarlılığı: işaret bölge ile uyumlu olsun
    fr = np.where(fe > 0, np.maximum(fr, 1), 0).astype(np.uint8)
    fe.tofile(OUT / f"face{k}_elev.i16")
    fr.tofile(OUT / f"face{k}_region.u8")
    faces_e.append(fe.astype(np.float32))
    faces_r.append(fr)
    faces_xyz.append((x, y, z))

# ── Ölçüm ──
names = {1: "Alazken", 2: "Tamuk", 3: "Umayri", 4: "Burkudor(K3)", 5: "Edilva", 6: "K4", 7: "K1", 8: "Bilinmeyen", 9: "Kutup buzu"}
# yüz piksel alanı (küre alanı ağırlığı): eşaçılı küp için alan ~ (1+a²)(1+b²)^... doğrudan komşu yay uzunluğundan
def pixel_area(x, y, z):
    def ang(p, q):
        return np.arccos(np.clip(p[0] * q[0] + p[1] * q[1] + p[2] * q[2], -1, 1))
    P = (x, y, z)
    dx = np.zeros((N, N)); dy = np.zeros((N, N))
    dx[:, :-1] = ang((x[:, :-1], y[:, :-1], z[:, :-1]), (x[:, 1:], y[:, 1:], z[:, 1:])); dx[:, -1] = dx[:, -2]
    dy[:-1] = ang((x[:-1], y[:-1], z[:-1]), (x[1:], y[1:], z[1:])); dy[-1] = dy[-2]
    return dx * R, dy * R

areas, dxs = [], []
for (x, y, z) in faces_xyz:
    dx, dy = pixel_area(x, y, z)
    areas.append(dx * dy)
    dxs.append(np.sqrt(dx * dy))
A = np.concatenate([a.ravel() for a in areas])
E = np.concatenate([f.ravel() for f in faces_e])
RG = np.concatenate([f.ravel() for f in faces_r])
res = {}
res["piksel_km"] = {"min": round(float(min(d.min() for d in dxs)), 1), "ort": round(float(np.mean(np.concatenate([d.ravel() for d in dxs]))), 1), "maks": round(float(max(d.max() for d in dxs)), 1)}
isl = E > 0
res["kara_alan_yuzde"] = round(100 * float(A[isl].sum() / A.sum()), 1)

# tam düz kara: 3x3 komşulukta (yüz içi) en büyük-en küçük fark < 5 m
flat_all = np.zeros(0, bool)
flat_flags = []
for fe in faces_e:
    p = np.pad(fe, 1, mode="edge")
    stack = np.stack([p[i:i + N, j:j + N] for i in range(3) for j in range(3)])
    flat_flags.append((stack.max(0) - stack.min(0)) < 5.0)
FL = np.concatenate([f.ravel() for f in flat_flags])
ice_px = RG == 9
res["tam_duz_kara_yuzde"] = {
    "kara_buz_haric": round(100 * float(np.sum(A[isl & ~ice_px & FL]) / np.sum(A[isl & ~ice_px])), 2),
    "buz_dahil": round(100 * float(np.sum(A[isl & FL]) / np.sum(A[isl])), 2),
    "olcut": "3x3 komsulukta kot farki < 5 m",
}
res["bolge_kot_m"] = {}
for r, nm in names.items():
    s = (RG == r) & isl
    if s.sum() < 5:
        continue
    v = E[s]
    res["bolge_kot_m"][nm] = {"piksel": int(s.sum()), "p50": int(np.percentile(v, 50)), "p95": int(np.percentile(v, 95)), "p99": int(np.percentile(v, 99)), "maks": int(v.max())}

# kıyı basamağı: kıyı kara pikseline komşu deniz pikseli ile kot farkı (yüz içi, 4 komşu)
steps = []
for fe in faces_e:
    ld = fe > 0
    for sl_a, sl_b in [((slice(None), slice(0, -1)), (slice(None), slice(1, None))), ((slice(0, -1), slice(None)), (slice(1, None), slice(None)))]:
        a, b = fe[sl_a], fe[sl_b]
        m = (a > 0) != (b > 0)
        steps.append(np.abs(a - b)[m])
ST = np.concatenate(steps)
res["kiyi_basamagi_m"] = {"ort": int(ST.mean()), "p50": int(np.percentile(ST, 50)), "p95": int(np.percentile(ST, 95)), "maks": int(ST.max()), "not": "20 km komşu çiftlerinde kara-deniz kot farkı"}
cs = []
for fe in faces_e:
    ld = fe > 0
    e_edge = np.zeros_like(ld)
    e_edge[:, :-1] |= ld[:, :-1] & ~ld[:, 1:]
    e_edge[:, 1:] |= ld[:, 1:] & ~ld[:, :-1]
    e_edge[:-1] |= ld[:-1] & ~ld[1:]
    e_edge[1:] |= ld[1:] & ~ld[:-1]
    cs.append(fe[e_edge])
CS = np.concatenate(cs)
res["kiyi_kara_pikseli_kot_m"] = {"p50": int(np.percentile(CS, 50)), "p90": int(np.percentile(CS, 90)), "p99": int(np.percentile(CS, 99)), "maks": int(CS.max())}

# deniz katmanları: kıyıya uzaklıkla ortanca derinlik (G1 ekvirect üzerinde, alan ağırlıklı değil)
ocean = ~land
bins = [(0, 50), (50, 150), (150, 300), (300, 600), (600, 1500), (1500, 6000)]
lay = {}
for lo_, hi_ in bins:
    s = ocean & (d_sea_f >= lo_) & (d_sea_f < hi_)
    if s.any():
        lay[f"{lo_}-{hi_} km"] = {"p10_m": int(np.percentile(elev[s], 10)), "p50_m": int(np.percentile(elev[s], 50)), "p90_m": int(np.percentile(elev[s], 90))}
res["deniz_katmanlari_kiyidan"] = lay
sf = ocean & (d_sea_f < sh_w)
res["sahanlik"] = {"genislik_km_p5_p95": [int(np.percentile(sh_w[ocean], 5)), int(np.percentile(sh_w[ocean], 95))], "kot_m_p50": int(np.percentile(elev[sf], 50)), "kot_m_en_derin": int(elev[sf].min())}
deep_open = ocean & (d_sea_f > 1500) & (ridge < 0.02) & (tr < 0.02)
res["okyanus_tabani_m"] = {"p10": int(np.percentile(elev[deep_open], 10)), "p50": int(np.percentile(elev[deep_open], 50)), "p90": int(np.percentile(elev[deep_open], 90))}
rz = ocean & (ridge > 0.85)
res["sirt_tepe_derinligi_m"] = {"p50": int(np.percentile(elev[rz], 50)), "en_sig": int(elev[rz].max())} if rz.any() else None
tz = ocean & (tr > 0.6)
res["hendek_m"] = {"en_derin": int(elev[tz].min()), "p50_ekseni": int(np.percentile(elev[tz], 50)), "ekseni_p90": int(np.percentile(elev[tz], 10))} if tz.any() else None
res["yuz_dosya_boyutu_MB"] = round(6 * (N * N * 3) / 1e6, 2)
res["noktalar"] = 6 * N * N
(HERE / "g1_olcum.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
(OUT / "g1_meta.json").write_text(json.dumps({
    "schema": "weavers-world-g1", "radiusKm": R, "faceSize": N, "mapping": "equiangular tan; yön formülleri build_g1_cube.py başlığında",
    "elevUnit": "m int16 LE", "regionCodes": {str(k): v for k, v in names.items()}, "olcum": res}, ensure_ascii=False, indent=2), encoding="utf-8")

# ── Önizleme: tepe gölgeli ──
def tint(e):
    rgb = np.zeros(e.shape + (3,), np.float32)
    sea = e <= 0
    t = np.clip(-e / 6000.0, 0, 1)
    sh = np.clip(1 - -e / 250.0, 0, 1)  # sahanlık turkuaz
    rgb[sea] = np.stack([22 + 40 * (1 - t), 48 + 85 * (1 - t), 80 + 90 * (1 - t)], -1)[sea]
    rgb[sea, 0] += (60 * np.clip(sh, 0, 1))[sea]
    rgb[sea, 1] += (70 * np.clip(sh, 0, 1))[sea]
    h = np.clip(e / 4500.0, 0, 1)
    low = np.array([112, 150, 82.0]); mid = np.array([168, 150, 108.0]); high = np.array([232, 232, 236.0])
    lt = h[..., None]
    col = np.where(lt < 0.45, low + (mid - low) * (lt / 0.45), mid + (high - mid) * np.clip((lt - 0.45) / 0.55, 0, 1))
    rgb = np.where(sea[..., None], rgb, col)
    return rgb


def hillshade(e, cell_km, vexag=12.0, az=315.0, alt=38.0):
    gy, gx = np.gradient(e / 1000.0, cell_km)
    gx *= vexag; gy *= vexag
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    azr, altr = np.radians(az), np.radians(alt)
    s = np.sin(altr) * np.cos(slope) + np.cos(altr) * np.sin(slope) * np.cos(azr - aspect)
    return np.clip(s, 0, 1)


def render(e, cell_km, vexag=12.0, rg=None):
    hs = hillshade(e, cell_km, vexag)
    base = tint(e)
    if rg is not None:
        base = np.where((rg == 9)[..., None], np.array([226.0, 234.0, 242.0]), base)
    sh = (0.40 + 0.85 * hs)[..., None]
    sea = (e <= 0)[..., None]
    sh = np.where(sea, 0.75 + 0.35 * (hs[..., None] - 0.5), sh)
    return np.clip(base * sh, 0, 255).astype(np.uint8)


imgs = []
for k, fe in enumerate(faces_e):
    im = render(fe, float(np.mean(dxs[k])), 12.0, faces_r[k])
    imgs.append(im)
    Image.fromarray(im).resize((1024, 1024), Image.Resampling.LANCZOS).save(PREV / f"yuz{k}.png")
# küp açılımı (haç): satır0: yüz4 | satır1: 3,0,1,2 | satır2: yüz5
net = np.zeros((3 * N, 4 * N, 3), np.uint8)
net[:] = 18
net[0:N, N:2 * N] = imgs[4]
for c, f in enumerate([3, 0, 1, 2]):
    net[N:2 * N, c * N:(c + 1) * N] = imgs[f]
net[2 * N:3 * N, N:2 * N] = imgs[5]
Image.fromarray(net).save(PREV / "kup_acilim.png")
# eşdikdörtgen önizleme (işlenmiş G1 ızgarası, ~20 km/px)
cell_h = PX_KM
eq = render(elev, cell_h, 12.0, region)
Image.fromarray(eq).save(PREV / "esdikdortgen_g1.png")
print(json.dumps(res, ensure_ascii=True, indent=1))
