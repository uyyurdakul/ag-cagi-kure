"""Ağ Çağı · G1.5 iklim + aşınma simülasyonu (yönlendirilmiş; tektonik yok).

Girdi : public/data/g1/face*_elev.i16, face*_region.u8 (küp-küre; eşdikdörtgene çevrilir)
        public/data/sim/gezegen_parametreleri.json (eksen eğikliği, gün, yıl)
Çıktı : public/data/sim/  (mevcut veriye dokunmaz)
  elev_sim.i16        W x H int16 m   (aşınmış yükselti; deniz G1'deki gibi)
  river_sim.u8        W x H uint8     (nehir yoğunluğu, planet_river.u8 eşdeğeri)
  flow_sim.f32        W x H float32   (akış birikimi, km² x yağış ağırlığı)
  biyom.u8            W x H uint8     (0 deniz 1 buz 2 tundra 3 tayga 4 ılıman orman 5 çayır 6 savan 7 çöl 8 tropik orman)
  yagis_yillik.u16    W x H uint16    (mm)
  iklim_sicaklik_aylik.i16  12 x 512 x 1024 int16 (0,1 °C, DENİZ SEVİYESİ; yükselti için -6,5 °C/km)
  iklim_yagis_aylik.u16     12 x 512 x 1024 uint16 (0,1 mm)
  kar_buz_aylik.u8          12 x 512 x 1024 uint8 (0..255 kar/deniz buzu örtüsü)
  sim_meta.json, sim_olcum.json, onizleme/*.png
Kullanım: python sim_iklim_asinma.py [--res 1024|2048] [--steps N]
"""
from __future__ import annotations

import argparse
import heapq
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "public" / "data"
G1 = DATA / "g1"
OUT = DATA / "sim"
PREV = OUT / "onizleme"
R = 6371.0
N = 512  # küp yüz boyu

ap = argparse.ArgumentParser()
ap.add_argument("--res", type=int, default=2048)
ap.add_argument("--steps", type=int, default=120)
ap.add_argument("--out", default="")
ap.add_argument("--eski", default="", help="karşılaştırma için önceki koşunun elev_sim.i16 dosyası (çizik ölçümü)")
ARGS = ap.parse_args()
if ARGS.out:
    OUT = Path(ARGS.out)
    PREV = OUT / "onizleme"
OUT.mkdir(parents=True, exist_ok=True)
PREV.mkdir(parents=True, exist_ok=True)
W = ARGS.res
H = W // 2
CW, CH = 1024, 512  # iklim ızgarası
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


PAR = json.loads((DATA / "sim" / "gezegen_parametreleri.json").read_text(encoding="utf-8"))
TILT = np.radians(PAR["axialTiltDeg"])
YD = float(PAR["yearDays"])
DAYH = float(PAR["dayHours"])
D_EQ = float(PAR["equinoxDayOfYear"])
S0 = float(PAR["solarConstantWm2"])
MD = PAR["monthDays"]
MONTH_START = np.concatenate([[0], np.cumsum(MD)[:-1]]).astype(float)
MONTH_MID = MONTH_START + np.array(MD) / 2.0


# ───────────────────────── G1 küp → eşdikdörtgen ─────────────────────────
def load_g1():
    fe = [np.fromfile(G1 / f"face{k}_elev.i16", "<i2").reshape(N, N).astype(np.float32) for k in range(6)]
    fr = [np.fromfile(G1 / f"face{k}_region.u8", np.uint8).reshape(N, N) for k in range(6)]
    gw, gh = 2048, 1024
    lat = np.radians(90.0 - (np.arange(gh) + 0.5) / gh * 180.0)[:, None] * np.ones((1, gw))
    lon = np.radians((np.arange(gw) + 0.5) / gw * 360.0 - 180.0)[None, :] * np.ones((gh, 1))
    x, y, z = np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)
    ax, ay, az = np.abs(x), np.abs(y), np.abs(z)
    face = np.where((ax >= ay) & (ax >= az), np.where(x > 0, 0, 2), np.where(ay >= az, np.where(y > 0, 1, 3), np.where(z > 0, 4, 5)))
    # yüz koordinatları (a sağ, b yukarı); build_g1_cube.py başlığındaki formüllerin tersi
    a = np.zeros_like(x)
    b = np.zeros_like(x)
    m = face == 0; a[m] = y[m] / x[m];    b[m] = z[m] / x[m]
    m = face == 1; a[m] = -x[m] / y[m];   b[m] = z[m] / y[m]
    m = face == 2; a[m] = y[m] / x[m];    b[m] = -z[m] / x[m]
    m = face == 3; a[m] = x[m] / -y[m];   b[m] = z[m] / -y[m]
    m = face == 4; a[m] = -y[m] / z[m];   b[m] = x[m] / z[m]
    m = face == 5; a[m] = y[m] / -z[m];   b[m] = x[m] / -z[m]
    ci = (np.arctan(a) / (np.pi / 2) + 0.5) * N - 0.5
    bj = (np.arctan(b) / (np.pi / 2) + 0.5) * N - 0.5
    ri = (N - 1) - bj
    el = np.zeros((gh, gw), np.float32)
    rg = np.zeros((gh, gw), np.uint8)
    for k in range(6):
        m = face == k
        el[m] = ndi.map_coordinates(fe[k], [ri[m], ci[m]], order=1, mode="nearest")
        rg[m] = fr[k][np.clip(np.rint(ri[m]).astype(int), 0, N - 1), np.clip(np.rint(ci[m]).astype(int), 0, N - 1)]
    return el, rg


def to_res(arr, nearest=False):
    if arr.shape[1] == W:
        return arr
    f = arr.shape[1] // W
    if nearest:
        return arr[::f, ::f]
    return arr.reshape(H, f, W, f).mean(axis=(1, 3)).astype(np.float32)


log("G1 yükleniyor")
elev0_full, reg_full = load_g1()
elev0 = to_res(elev0_full)
region = to_res(reg_full, nearest=True)
land0 = elev0 > 0.0
ice_raw = region == 9
# kutup buzu sınırını yumuşat (testere dişi giderilir); boylamda sarar
ice0 = ndi.gaussian_filter(ice_raw.astype(np.float32), 4.0 * W / 2048.0, mode=("nearest", "wrap")) > 0.5
active = land0 & ~ice0  # aşınan kara; deniz ve kutup buzu sabit
log(f"kara {100 * land0.mean():.1f}%  aktif {active.sum()} hücre  [{elev0.min():.0f},{elev0.max():.0f}] m")

lat_rows = 90.0 - (np.arange(H) + 0.5) / H * 180.0
DY = np.pi * R / H                                  # km (satır aralığı)
DX_ROW = (2 * np.pi * R / W) * np.cos(np.radians(lat_rows))  # km (hücre eni)
AREA_ROW = DY * DX_ROW                              # km² (hücre alanı)


# ───────────────────────── İKLİM ─────────────────────────
def insolation(lat_deg, day):
    """Günlük ortalama güneşlenme W/m² (enlem dizisi, yılın günü)."""
    ph = np.radians(lat_deg)
    dec = np.arcsin(np.sin(TILT) * np.sin(2 * np.pi * (day - D_EQ) / YD))
    c = -np.tan(ph) * np.tan(dec)
    h0 = np.arccos(np.clip(c, -1, 1))
    return S0 / np.pi * (h0 * np.sin(ph) * np.sin(dec) + np.cos(ph) * np.cos(dec) * np.sin(h0))


def declination(day):
    return np.degrees(np.arcsin(np.sin(TILT) * np.sin(2 * np.pi * (day - D_EQ) / YD)))


def climate():
    clat = 90.0 - (np.arange(CH) + 0.5) / CH * 180.0
    dyk = np.pi * R / CH
    dxk = np.maximum((2 * np.pi * R / CW) * np.cos(np.radians(clat)), 3.0)[:, None] * np.ones((1, CW))
    e_c = elev0_full.reshape(CH, 2, CW, 2).mean(axis=(1, 3))
    land_c = e_c > 0
    h_c = ndi.gaussian_filter(np.maximum(e_c, 0.0), 0.8, mode=("nearest", "wrap"))
    # kara oranı (süreklilik): ~400 km yumuşatma
    lf = ndi.gaussian_filter(land_c.astype(np.float32), 10, mode=("nearest", "wrap"))
    lf = np.clip(lf * 1.5, 0, 1)

    # --- sıcaklık (deniz seviyesi), aylık ---
    days = np.arange(0, YD, 5.0)
    Qann = np.mean([insolation(clat, d) for d in days], axis=0)
    Ta = -37.0 + 0.158 * Qann + 7.0 * np.exp(-((np.abs(clat) - 65.0) / 18.0) ** 2)  # son terim: okyanus ısı taşınımı
    lag_s, lag_l = 0.12 * YD, 0.035 * YD
    Tsl = np.zeros((12, CH, CW), np.float32)
    for m in range(12):
        dd = np.linspace(MONTH_START[m], MONTH_START[m] + MD[m], 6)
        qs = np.mean([insolation(clat, d - lag_s) for d in dd], axis=0)
        ql = np.mean([insolation(clat, d - lag_l) for d in dd], axis=0)
        Tsea = Ta + 0.045 * (qs - Qann)
        Tland = Ta + 0.085 * (ql - Qann)
        Tsl[m] = (Tsea[:, None] * (1 - lf) + Tland[:, None] * lf)
    Tsl = np.clip(Tsl, -50, 40)
    Tsurf = Tsl - 6.5 * h_c[None] / 1000.0  # yüzey (kara için); denizde h=0

    # --- rüzgâr kuşakları ---
    had = float(np.clip(30.0 * (DAYH / 24.0) ** 0.5, 15.0, 60.0))  # Hadley kenarı: hızlı dönüş = dar hücre
    log(f"Hadley kenarı ≈ {had:.1f}°")
    Lstep = 60.0  # km / adım (|u|=1)
    rr = np.arange(CH)[:, None] * np.ones((1, CW))
    cc = np.arange(CW)[None, :] * np.ones((CH, 1))
    latg = clat[:, None] * np.ones((1, CW))
    gx = (np.roll(h_c, -1, 1) - np.roll(h_c, 1, 1)) / (2 * dxk)          # m/km doğu
    gy = (np.roll(h_c, 1, 0) - np.roll(h_c, -1, 0)) / (2 * dyk)          # m/km kuzey
    gy[0] = 0
    gy[-1] = 0

    def smooth(x):
        return x * x * (3 - 2 * x)

    P_all = np.zeros((12, CH, CW), np.float32)
    q = 30.0 * np.ones((CH, CW), np.float32)
    first = True
    for m in range(12):
        dmid = MONTH_MID[m]
        itcz = 0.5 * declination(dmid - 0.1 * YD)                    # kuşak ortalama kayması (≈ ±11°)
        shift = itcz * (1.0 + 1.3 * lf)                              # karada daha çok: muson
        shift = shift * np.cos(np.radians(latg)) ** 2
        psi = (latg - shift) * (30.0 / had)
        psi = np.clip(psi, -90, 90)
        ap_ = np.abs(psi)
        u = np.where(ap_ <= 60, -np.cos(np.radians(3 * ap_)), 1.0 - 1.6 * smooth(np.clip((ap_ - 60) / 25, 0, 1)))
        v = -np.sign(psi) * 0.45 * np.sin(np.radians(6 * ap_))
        v = np.where(ap_ > 75, v * (1 - smooth(np.clip((ap_ - 75) / 15, 0, 1))), v)
        # ekvatora yakın durgunluğu kır: kuvvetli rüzgâr tabanı
        u = np.where(np.abs(u) < 0.2, np.sign(u + 1e-9) * 0.2, u)
        T = Tsurf[m]
        qsat = np.minimum(70.0, 40.0 * np.exp(0.065 * (T - 20.0))) + 1.0
        # sabit kaynak izlenimi (yer-yağış için)
        src_r = np.clip(rr - v * Lstep / dyk, 0, CH - 1)              # v>0 kuzey → kaynak güneyde (satır büyük)
        src_c = cc - u * Lstep / dxk
        rise = (u * Lstep * gx + v * Lstep * gy)                       # adım başına yükselme (m)
        f_oro = np.clip(rise * 0.0007, 0.0, 0.5)
        conv = 0.055 * np.exp(-(psi / 9.0) ** 2) + 0.035 * np.exp(-((ap_ - 52.0) / 11.0) ** 2)
        nsteps, nsamp = (420, 180) if first else (170, 100)
        first = False
        Pacc = np.zeros((CH, CW), np.float32)
        for s in range(nsteps):
            q = ndi.map_coordinates(q, [src_r, src_c], order=1, mode="grid-wrap")
            ev = np.where(land_c, 0.07 * (0.8 * qsat - q), 0.06 * (0.8 * qsat - q))
            q = np.maximum(q + ev, 0.0)
            p = np.maximum(q - qsat, 0.0)
            q = q - p
            pc = q * conv * np.where(land_c, 1.6, 1.0)
            q = q - pc
            po = q * f_oro
            q = q - po
            if s >= nsteps - nsamp:
                Pacc += p + pc + po
        P_all[m] = Pacc / nsamp
        log(f"  iklim ay {m + 1}/12  ortalama q={q.mean():.1f}")
    # kalibrasyon: kara yıllık ortalaması ≈ 800 mm, mm/ay'a ölçek (ay uzunluğu ağırlıklı)
    wts = np.array(MD, float)[:, None, None] / YD
    areaw = np.cos(np.radians(clat))[:, None] * np.ones((1, CW))
    raw = (P_all * 12.0 * wts).sum(0)  # yıllık "adım yağışı" toplamı (aylık oran ~ gün sayısı)
    raw = ndi.gaussian_filter(raw, 1.0, mode=("nearest", "wrap"))
    glob = (raw * areaw * land_c).sum() / (areaw * land_c).sum()
    scale = 800.0 / glob  # kara ortalaması ≈ 800 mm/yıl (kalibrasyon)
    Pmm = np.minimum(ndi.gaussian_filter(P_all * 12.0 * wts * scale, (0, 1.0, 1.0), mode="wrap"), 900.0).astype(np.float32)  # mm/ay (ay uzunluğu ve adım ort. ile)
    # not: P_all adım ortalaması; aylık toplam = ortalama * (ay/yıl*12) * ölçek
    # yönlendirme: bölgesel yağışı v0.4 referansının göreli nemliliğine yaklaştır.
    # Varsayım: build_world_data.py `rain_by_reg` (Alazken 1,15 · Tamuk 0,55 · Umayri 1,45 · Burkudor 1,35 · Edilva 1,10 · K4 0,14 · K1 0,90 · Bilinmeyen 0,70)
    # x 1000 mm/yıl = hedef yıllık yağış; aylık biçim (mevsimsellik) korunur, düzeltme ~400 km yumuşatılır.
    REL = {1: 1.15, 2: 0.55, 3: 1.45, 4: 1.35, 5: 1.10, 6: 0.14, 7: 0.90, 8: 0.70}
    reg_c = reg_full[::2, ::2]
    Pa = Pmm.sum(0)
    num = np.zeros((CH, CW), np.float32)
    den = np.zeros((CH, CW), np.float32)
    aw = np.cos(np.radians(clat))[:, None] * np.ones((1, CW))
    for r_, rel in REL.items():
        mk = (reg_c == r_) & land_c
        if mk.sum() == 0:
            continue
        mean_r = (Pa * aw)[mk].sum() / aw[mk].sum()
        fr = float(np.clip(1000.0 * rel / max(mean_r, 1.0), 0.15, 3.0))
        num += fr * mk
        den += mk
    sg = 3.0
    F = ndi.gaussian_filter(num, sg, mode=("nearest", "wrap")) / np.maximum(ndi.gaussian_filter(den, sg, mode=("nearest", "wrap")), 1e-3)
    F = np.where(ndi.gaussian_filter(den, sg, mode=("nearest", "wrap")) > 0.05, F, 1.0)
    Pmm = np.minimum(Pmm * F[None], 1500.0).astype(np.float32)
    return dict(Tsl=Tsl, Pmm=Pmm, land_c=land_c, lf=lf, clat=clat, scale=float(scale), had=had)


log("iklim")
CL = climate()
Tsl, Pmm = CL["Tsl"], CL["Pmm"]
P_ann_c = Pmm.sum(0)
lw = CL["land_c"]
log(f"yağış: kara ort {P_ann_c[lw].mean():.0f} mm/yıl, deniz {P_ann_c[~lw].mean():.0f}, kara maks {P_ann_c[lw].max():.0f}")


def up_to_sim(a):
    """İklim ızgarası (512x1024) → sim ızgarası (H x W), çift doğrusal, boylamda sarar."""
    if (H, W) == a.shape:
        return a
    z = (H / a.shape[0], W / a.shape[1])
    return ndi.zoom(a, z, order=1, mode="grid-wrap", grid_mode=True).astype(np.float32)


P_ann = up_to_sim(P_ann_c)
Pw = np.clip(P_ann / max(1.0, float(P_ann[active].mean())), 0.15, 4.0)  # yağış ağırlığı


# ───────────────────────── AŞINMA ─────────────────────────
land_idx = np.flatnonzero(active.ravel())
NL = land_idx.size
comp = -np.ones(H * W, np.int64)
comp[land_idx] = np.arange(NL)
lj, li = land_idx // W, land_idx % W
DIRS = [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (-1, -1), (1, -1), (-1, 1)]  # k^1 = ters yön
nbr = np.empty((8, NL), np.int64)
for k, (dj, di) in enumerate(DIRS):
    nj = lj + dj
    ni = (li + di) % W
    ok = (nj >= 0) & (nj < H)
    nf = np.where(ok, np.clip(nj, 0, H - 1) * W + ni, 0)
    nbr[k] = np.where(ok, comp[nf], -1)
nbl = nbr.T.tolist()
sink_dir = np.full(NL, -1, np.int64)
for k in range(7, -1, -1):
    sink_dir = np.where(nbr[k] == -1, k, sink_dir)
outlet = sink_dir >= 0
dist8 = np.empty((8, NL), np.float64)
dxr = DX_ROW[lj]
dist8[0] = dist8[1] = dxr
dist8[2] = dist8[3] = DY
dist8[4:] = np.hypot(dxr, DY)[None]
area = AREA_ROW[lj]
cos_row = np.cos(np.radians(lat_rows))


def flood(hl):
    """Priority-flood (epsilon): çukurları doldurur, her hücre için alıcı ve sıra döner."""
    eps = 2e-3
    hn = hl.tolist()
    zf = [0.0] * NL
    rec = [-1] * NL
    rdir = [-1] * NL
    closed = [False] * NL
    heap = []
    for i in np.flatnonzero(outlet).tolist():
        z = hn[i] if hn[i] > 0 else 0.0
        zf[i] = z
        rdir[i] = int(sink_dir[i])
        closed[i] = True
        heap.append((z, i))
    heapq.heapify(heap)
    order = []
    pop, push = heapq.heappop, heapq.heappush
    while heap:
        z, i = pop(heap)
        order.append(i)
        for k, n in enumerate(nbl[i]):
            if n >= 0 and not closed[n]:
                closed[n] = True
                zn = hn[n]
                if zn <= z:
                    zn = z + eps
                zf[n] = zn
                rec[n] = i
                rdir[n] = k ^ 1
                push(heap, (zn, n))
    return order, rec, np.array(zf), np.array(rdir)


def accumulate(order, rec, w):
    a = w.tolist()
    for i in reversed(order):
        r = rec[i]
        if r >= 0:
            a[r] += a[i]
    return np.array(a)


def diffuse(h, Dk, Sc=0.35):
    """Eğim sınırlı (doğrusal olmayan) difüzyon; yalnız aktif kara hücreleri arası, kütle korunur."""
    hh = np.where(active, h, 0.0)
    out = np.zeros_like(h)
    # doğu-batı
    he = np.roll(hh, -1, 1)
    ae = np.roll(active, -1, 1)
    both = active & ae
    dxk = DX_ROW[:, None]
    s = np.abs(he - hh) / 1000.0 / dxk
    D = Dk * (1.0 + (s / Sc) ** 2)
    w = np.minimum(D / dxk ** 2, 0.1)
    tr = np.where(both, w * (he - hh) * (DY * dxk) , 0.0)  # m·km² (alan = DY*dxk)
    out += tr / (DY * dxk)
    out -= np.roll(tr, 1, 1) / (DY * dxk)
    # kuzey-güney (satır j ↔ j+1)
    hs = np.vstack([hh[1:], hh[-1:]])
    as_ = np.vstack([active[1:], np.zeros((1, W), bool)])
    both = active & as_
    s = np.abs(hs - hh) / 1000.0 / DY
    D = Dk * (1.0 + (s / Sc) ** 2)
    w = np.minimum(D / DY ** 2, 0.1)
    flen = (2 * np.pi * R / W) * np.cos(np.radians(np.append(lat_rows[:-1] - 90.0 / H, 0)))[:, None]
    flen = np.maximum(flen, 0.0)
    tr = np.where(both, w * (hs - hh) * (flen * DY), 0.0)
    out += tr / AREA_ROW[:, None]
    out[1:] -= tr[:-1] / AREA_ROW[1:, None]
    return out


def erode():
    steps = ARGS.steps
    h = elev0[active].astype(np.float64)
    # küçük ölçekli kesim tohumu: eşit olmayan yüzeyde dendritik ağ başlasın (±15 m, ~60 km)
    rng = np.random.default_rng(15)
    nz = ndi.gaussian_filter(rng.standard_normal((H, W)).astype(np.float32), 2.5 * W / 2048.0, mode=("nearest", "wrap"))
    nz = nz / nz.std() * 50.0
    h = np.maximum(h + nz[active], 3.0)
    h_init = h.copy()
    hsm = ndi.gaussian_filter(np.where(active, elev0, 0.0), 0.8 * W / 2048.0, mode=("nearest", "wrap"))[active]
    KD = 20.0           # m / (adım · √km²): akarsu gücü katsayısı (n=1, m=0.5)
    KC = 4.0           # taşıma kapasitesi / yerel aşınma oranı
    U = 0.25 * (np.clip(hsm, 0, None) / 4000.0) ** 1.5   # m/adım: ana sıraları koruyan kaldırma (yönlendirme)
    pw = Pw[active]
    ar = area
    tot_up = tot_ero = tot_dep = tot_exp = tot_floor = 0.0
    DK = 3.0
    EMAX = 10.0      # tek adımda en çok 10 m oyulma
    GAM = 0.06       # zirve geri çekimi: G1 yüksekliğine doğru (yalnız yüksek arazi)
    h0n = elev0[active].astype(np.float64)
    wpull = GAM * np.clip((h0n - 500.0) / 1500.0, 0, 1)
    for it in range(steps):
        t1 = time.time()
        h = h + U
        tot_up += float((U * ar).sum())
        order, rec, zf, rdir = flood(h)
        A = accumulate(order, rec, ar * pw)
        # rastgele D8: alıcı, daha erken çıkan komşulardan eğimle ağırlıklı rastgele seçilir (kanallar ızgara yönüne kilitlenmesin)
        rank = np.empty(NL, np.int64)
        rank[np.array(order)] = np.arange(NL)
        zn = np.where(nbr >= 0, zf[np.maximum(nbr, 0)], 0.0)
        rn = np.where(nbr >= 0, rank[np.maximum(nbr, 0)], -1)
        sl_all = (zf[None] - zn) / dist8
        sc = np.where((rn < rank[None]) & (sl_all >= 0), sl_all * (0.3 + 1.4 * rng.random((8, NL))), -1.0)
        kb = sc.argmax(0)
        okb = sc[kb, np.arange(NL)] >= 0
        newrec = np.where(okb, nbr[kb, np.arange(NL)], np.array(rec))
        rdir = np.where(okb, kb, rdir)
        rec = newrec.tolist()
        zr = np.where(newrec >= 0, zf[np.maximum(newrec, 0)], 0.0)
        dist = dist8[rdir, np.arange(NL)]
        S = np.maximum(zf - zr, 0.0) / (dist * 1000.0)
        lake = zf > h + 0.05
        fac = np.where(lake, 0.0, KD * np.sqrt(A) / (dist * 1000.0))  # örtük çözüm katsayısı
        # örtük akarsu aşınması (alıcıdan başlayarak)
        hl = h.tolist()
        fl = fac.tolist()
        rl = rec
        hn = hl[:]
        for i in order:
            r = rl[i]
            hr = hn[r] if r >= 0 else 0.0
            f = fl[i]
            if f > 0:
                hi = hl[i]
                nh = (hi + f * hr) / (1.0 + f)
                if nh < hr:
                    nh = hr
                if hi - nh > EMAX:
                    nh = hi - EMAX
                hn[i] = nh
        hn = np.array(hn)
        E = np.maximum(h - hn, 0.0)
        # tortu taşınımı ve çökelme (üst havzadan alta)
        cap = KC * KD * np.sqrt(A) * S * ar  # m·km²/adım
        qs = (E * ar).tolist()
        capl = cap.tolist()
        arl = ar.tolist()
        zfl = zf.tolist()
        dep = [0.0] * NL
        exp_ = 0.0
        lakel = lake.tolist()
        hnl = hn.tolist()
        for i in reversed(order):
            q_ = qs[i]
            if q_ <= 0.0:
                continue
            if lakel[i]:
                d = min(q_, max(zfl[i] - hnl[i], 0.0) * arl[i])
            else:
                d = max(q_ - capl[i], 0.0) * 0.5
            if d > 0:
                dep[i] = d
                q_ -= d
            r = rl[i]
            if r >= 0:
                qs[r] += q_
            else:
                exp_ += q_
        dep = np.array(dep)
        hn = hn + dep / ar
        tot_ero += float((E * ar).sum())
        tot_dep += float(dep.sum())
        tot_exp += exp_
        # difüzyon (termal/yamaç yumuşatma)
        full = np.zeros((H, W))
        full[active] = hn
        dlt = diffuse(full, DK)
        hn = hn + dlt[active]
        # G1 zirvelerini koruyan zayıf geri çekim (tektonik kaldırma yerine geçen yönlendirme)
        pull = wpull * (h0n - hn)
        hn = hn + pull
        tot_up += float((pull * ar).sum())
        # kıyı tabanı: kara kara kalsın
        low = hn < 0.5
        tot_floor += float(((0.5 - hn)[low] * ar[low]).sum())
        hn = np.maximum(hn, 0.5)
        h = hn
        if it % 10 == 0 or it == steps - 1:
            log(f"  aşınma {it + 1}/{steps}  maks h={h.max():.0f} ort Δ={(h - h_init).mean():+.1f} m  adım {time.time() - t1:.1f}s  lake={int(lake.sum())}")
    return h, h_init, A, dict(uplift=tot_up, eroded=tot_ero, deposited=tot_dep, exported=tot_exp, floor_added=tot_floor), order, rec


log("aşınma")
h_sim, h_init, Aacc, bud, order, rec = erode()

elev1 = elev0.copy()
elev1[active] = h_sim
# ───────────────────────── Çıktılar ─────────────────────────
flow = np.zeros((H, W), np.float32)
flow[active] = Aacc
logA = np.log10(np.maximum(flow, 1.0))
river = np.clip((logA - np.log10(10000.0)) / (np.log10(600000.0) - np.log10(10000.0)), 0, 1) * active
river_u8 = np.rint(river * 255).astype(np.uint8)

# biyom (tam çözünürlük; sıcaklık deniz seviyesinden yükseltiye göre düzeltilir)
Tfull = np.stack([up_to_sim(Tsl[m]) for m in range(12)]) - 6.5 * np.maximum(elev1, 0)[None] / 1000.0
Tmax, Tmin = Tfull.max(0), Tfull.min(0)
bio = np.clip(Tfull, 0, 30).mean(0)
pet = 58.93 * np.maximum(bio, 0.5)
AI = P_ann / pet
bm = np.zeros((H, W), np.uint8)
landm = elev1 > 0
cls = np.full((H, W), 5, np.uint8)
trop = Tmin >= 15
cold = Tmin < -3
cls = np.where(AI >= 1.0, np.where(trop, 8, np.where(cold, 3, 4)), cls)
cls = np.where(trop & (AI >= 0.8), 8, cls)  # Holdridge: tropikte PET oranı ≤1,25 nemli orman
cls = np.where((AI >= 0.5) & (AI < 1.0), np.where(trop, np.where(AI >= 0.8, 8, 6), np.where(cold, 3, np.where(AI > 0.7, 4, 5))), cls)
cls = np.where((AI >= 0.2) & (AI < 0.5), np.where(trop, 6, 5), cls)
cls = np.where(AI < 0.2, 7, cls)
cls = np.where(Tmax < 10, 2, cls)
cls = np.where(Tmax <= 0.5, 1, cls)
cls = np.where(ice0, 1, cls)
# yönlendirme: Tamuk'ta orman yok (v0.4 kararı)
tam = region == 2
cls = np.where(tam & np.isin(cls, [3, 4, 8]), np.where(AI > 0.35, 5, 7), cls)
bm = np.where(landm, cls, 0).astype(np.uint8)
forest = ndi.gaussian_filter(np.isin(bm, [3, 4, 8]).astype(np.float32), 1.2 * W / 2048.0, mode=("nearest", "wrap")) * landm
forest = np.where(tam, 0, forest)

# aylık kar/buz (iklim ızgarası)
e_c = elev1.reshape(CH, H // CH, CW, W // CW).mean(axis=(1, 3)) if H != CH else elev1
snow = np.zeros((12, CH, CW), np.uint8)
for m in range(12):
    Tm = Tsl[m] - 6.5 * np.maximum(e_c, 0) / 1000.0
    thr = np.where(e_c > 0, -1.0, -1.8)
    snow[m] = np.rint(np.clip((thr - Tm) / 4.0 + 0.0, 0, 1) * 255).astype(np.uint8)

np.rint(np.clip(elev1, -10000, 6000)).astype("<i2").tofile(OUT / "elev_sim.i16")
river_u8.tofile(OUT / "river_sim.u8")
flow.astype("<f4").tofile(OUT / "flow_sim.f32")
bm.tofile(OUT / "biyom.u8")
np.rint(np.clip(P_ann, 0, 65535)).astype("<u2").tofile(OUT / "yagis_yillik.u16")
np.rint(Tsl * 10).astype("<i2").tofile(OUT / "iklim_sicaklik_aylik.i16")
np.rint(np.clip(Pmm * 10, 0, 65535)).astype("<u2").tofile(OUT / "iklim_yagis_aylik.u16")
snow.tofile(OUT / "kar_buz_aylik.u8")


# ───────────────────────── Önizleme ─────────────────────────
def hillshade(e, vex=10.0, az=315.0, alt=40.0):
    dx = (2 * np.pi * R / W) * np.maximum(np.cos(np.radians(lat_rows)), 0.05)[:, None] * 1000.0
    dy = DY * 1000.0
    gy, gx = np.gradient(e.astype(np.float32) * vex)
    gx = gx / dx
    gy = gy / dy
    azr, altr = np.radians(az), np.radians(alt)
    sl = np.arctan(np.hypot(gx, gy))
    asp = np.arctan2(-gx, gy)
    return np.clip(np.sin(altr) * np.cos(sl) + np.cos(altr) * np.sin(sl) * np.cos(azr - asp), 0, 1)


def render(e, rv=None, mask_ice=True):
    hs = hillshade(np.maximum(e, 0))
    t = np.clip(e / 3500.0, 0, 1)[..., None]
    low, mid, hi = np.array([96, 140, 82]), np.array([176, 160, 112]), np.array([222, 218, 208])
    col = np.where(t < 0.4, low + (mid - low) * (t / 0.4), mid + (hi - mid) * ((t - 0.4) / 0.6))
    sea = np.array([22, 56, 92]) + np.array([14, 36, 44]) * np.clip(1 + e[..., None] / 4000.0, 0, 1)
    col = np.where(ice0[..., None], np.array([232, 238, 244]), col)
    img = np.where((e > 0)[..., None], col * (0.45 + 0.75 * hs[..., None]), sea * (0.8 + 0.3 * hs[..., None]))
    if rv is not None:
        r = (rv[..., None] > 0.28) & (e > 0)[..., None]
        img = np.where(r, img * 0.5 + np.array([90, 170, 225]) * 0.5, img)
    return np.clip(img, 0, 255).astype(np.uint8)


def save(a, name, scale=None):
    im = Image.fromarray(a)
    if scale:
        im = im.resize((int(im.width * scale), int(im.height * scale)), Image.LANCZOS)
    im.save(PREV / name)


save(render(elev0), "once.png", 0.75)
save(render(elev1, river), "sonra.png", 0.75)
# yağış / sıcaklık / biyom
def cmap_rain(p, vmax=3000.0):
    t = np.clip(p / vmax, 0, 1)[..., None]
    a, b, c = np.array([240, 226, 180]), np.array([90, 170, 200]), np.array([20, 40, 140])
    return np.where(t < 0.5, a + (b - a) * (t / 0.5), b + (c - b) * ((t - 0.5) / 0.5)).astype(np.uint8)


for m, nm in [(0, "ocak"), (6, "temmuz")]:
    pm = up_to_sim(Pmm[m])
    img = cmap_rain(pm * 12 if False else pm, 400.0)
    img[~landm] = (img[~landm] * 0.45 + 40).astype(np.uint8)
    save(img, f"yagis_{nm}.png", 0.5)
    Tm = Tfull[m]
    t = np.clip((Tm + 30) / 65.0, 0, 1)[..., None]
    cold, warm, hot = np.array([60, 90, 200]), np.array([240, 240, 170]), np.array([210, 60, 40])
    ti = np.where(t < 0.5, cold + (warm - cold) * (t / 0.5), warm + (hot - warm) * ((t - 0.5) / 0.5))
    ti = np.where(landm[..., None], ti, ti * 0.5 + 30)
    save(np.clip(ti, 0, 255).astype(np.uint8), f"sicaklik_{nm}.png", 0.5)
save(cmap_rain(P_ann, 3000.0), "yagis_yillik.png", 0.5)
pal = np.array([[22, 56, 92], [240, 245, 250], [160, 170, 150], [48, 92, 70], [60, 130, 60], [170, 190, 90], [200, 175, 80], [225, 200, 130], [20, 100, 40]], np.uint8)
save(pal[bm], "biyom.png", 0.5)

# ───────────────────────── Ölçüm ve assert ─────────────────────────
la = np.broadcast_to(AREA_ROW[:, None], (H, W))
land1 = elev1 > 0
d_cells = int((land0 != land1).sum())
hi_full = np.zeros((H, W)); hi_full[active] = h_init
vol_before = float((hi_full * la).sum())
vol_after = float((np.where(active, elev1, 0) * la).sum())
net = vol_after - vol_before
expect = bud["uplift"] - bud["exported"] + bud["floor_added"]


def flat_pct(e, mask):
    mx = ndi.maximum_filter(e, 3, mode=("nearest", "wrap"))
    mn = ndi.minimum_filter(e, 3, mode=("nearest", "wrap"))
    inner = ndi.binary_erosion(mask, iterations=1) & mask
    return float(100.0 * ((mx - mn) < 5.0)[inner & ~ice0].mean())


def groove_pct(e, mask, thr=25.0, tol=12.0):
    """Dar çizik yoğunluğu (% kara): yan komşular ≥thr m yüksek, çizgi boyunca komşular ±tol içinde. Eksen (0/90°) ve çapraz (45°) ayrı."""
    inner = ndi.binary_erosion(mask, iterations=2) & ~ice0
    out = []
    for axis_shifts in [((0, 1), (1, 0)), ((1, 0), (0, 1)), ((1, 1), (1, -1)), ((1, -1), (1, 1))]:
        (ay, ax), (ly, lx) = axis_shifts   # çizgi yönü (ay,ax), yan yön (ly,lx)
        a1 = np.roll(e, (ay, ax), (0, 1)); a2 = np.roll(e, (-ay, -ax), (0, 1))
        l1 = np.roll(e, (ly, lx), (0, 1)); l2 = np.roll(e, (-ly, -lx), (0, 1))
        g = (l1 - e >= thr) & (l2 - e >= thr) & (np.abs(a1 - e) <= tol) & (np.abs(a2 - e) <= tol)
        out.append(float(100.0 * (g & inner).sum() / max(1, inner.sum())))
    return {"eksen": round(out[0] + out[1], 3), "capraz": round(out[2] + out[3], 3), "toplam": round(sum(out), 3)}


def peak_loss():
    d = {}
    for r_, n_ in {1: "Alazken", 2: "Tamuk", 4: "Burkudor", 7: "K1"}.items():
        mk = (region == r_) & land1
        a, b = float(np.percentile(elev0[mk], 99)), float(np.percentile(elev1[mk], 99))
        mx0, mx1 = float(elev0[mk].max()), float(elev1[mk].max())
        d[n_] = {"p99_kayip_yuzde": round(100 * (a - b) / a, 1), "maks_kayip_yuzde": round(100 * (mx0 - mx1) / mx0, 1)}
    return d


reg_names = {1: "Alazken", 2: "Tamuk", 3: "Umayri", 4: "Burkudor", 5: "Edilva", 6: "K4", 7: "K1", 8: "Bilinmeyen"}
biome_names = ["deniz", "buz", "tundra", "tayga", "ılıman orman", "çayır", "savan", "çöl", "tropik orman"]
bio_by_reg = {}
for r_, n_ in reg_names.items():
    mk = (region == r_) & land1
    if mk.sum():
        cnt = np.bincount(bm[mk], minlength=9) / mk.sum() * 100
        bio_by_reg[n_] = {biome_names[i]: round(float(cnt[i]), 1) for i in range(1, 9) if cnt[i] >= 1.0}
rep = {
    "cozunurluk": [W, H], "adim": ARGS.steps,
    "kara_yuzde_once": round(100 * float(land0.mean()), 3), "kara_yuzde_sonra": round(100 * float(land1.mean()), 3),
    "kiyi_kayma_hucre": d_cells,
    "kutle_km3_m": {k: round(v / 1e3, 2) for k, v in bud.items()},
    "kutle_net_iliski_hata": abs(net - expect) / max(1.0, bud["eroded"]),
    "erozyon_denge_hata": abs(bud["eroded"] - bud["deposited"] - bud["exported"]) / max(1.0, bud["eroded"]),
    "yagis_kara_ort_mm": round(float((P_ann * la)[land1].sum() / la[land1].sum())), "yagis_kara_piksel_ort_mm": round(float(P_ann[land1].mean())), "yagis_kalibrasyon_olcegi": CL["scale"],
    "tam_duz_kara_once": round(flat_pct(elev0, land0), 2), "tam_duz_kara_sonra": round(flat_pct(elev1, land1), 2),
    "maks_kot_once": float(elev0.max()), "maks_kot_sonra": float(elev1.max()),
    "ort_alcalma_m": float((h_init - h_sim).mean()),
    "bolge_p99_once_sonra": {n: [round(float(np.percentile(elev0[(region == r_) & land1], 99))), round(float(np.percentile(elev1[(region == r_) & land1], 99)))] for r_, n in reg_names.items() if ((region == r_) & land1).any()},
    "nehir_yuzde_kara": round(100 * float((river_u8 > 25).sum() / max(1, land1.sum())), 2),
    "biyom_bolge_yuzde": bio_by_reg,
    "tamuk_orman_hucre": int(((bm == 3) | (bm == 4) | (bm == 8))[tam].sum()),
    "cizik_yogunlugu_yuzde": {"once_G1": groove_pct(elev0, land0), "sonra": groove_pct(elev1, land1), **({"onceki_kosu": groove_pct(np.fromfile(ARGS.eski, "<i2").reshape(H, W).astype(np.float32), land1)} if ARGS.eski else {})},
    "zirve_kaybi": peak_loss(),
    "sure_sn": round(time.time() - T0),
}
(OUT / "sim_olcum.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
(OUT / "sim_meta.json").write_text(json.dumps({"schema": "weavers-sim-g15", "width": W, "height": H, "climateWidth": CW, "climateHeight": CH,
    "files": {"elev": "elev_sim.i16 (int16 m)", "river": "river_sim.u8", "flow": "flow_sim.f32 (km2, yağış ağırlıklı)", "biome": "biyom.u8", "rainYear": "yagis_yillik.u16 (mm)",
              "tempMonthly": "iklim_sicaklik_aylik.i16 [12][512][1024] 0,1 °C deniz seviyesi; yüzey = T - 6,5*h/1000", "rainMonthly": "iklim_yagis_aylik.u16 [12][512][1024] 0,1 mm/ay", "snowMonthly": "kar_buz_aylik.u8 [12][512][1024]"},
    "biomeNames": biome_names, "planetParams": "gezegen_parametreleri.json"}, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(rep, ensure_ascii=False, indent=1))

arrs = [elev1, river, flow, Tfull, Pmm, P_ann]
assert all(np.isfinite(a).all() for a in arrs), "NaN/inf var"
assert abs(land1.mean() - land0.mean()) < 5e-4, "kara oranı kaydı"
assert d_cells <= 0.002 * land0.sum(), f"kıyı kayması {d_cells} hücre"
assert rep["erozyon_denge_hata"] < 1e-6, "aşınan ≠ biriken+denize giden"
assert rep["kutle_net_iliski_hata"] < 2e-3, "kütle dengesi (net hacim)"
assert rep["tamuk_orman_hucre"] == 0, "Tamuk'ta orman"
assert all(v["p99_kayip_yuzde"] <= 10.0 and v["maks_kayip_yuzde"] <= 10.0 for v in rep["zirve_kaybi"].values()), "zirve kaybı > %10"
assert elev1.max() < 6000 and elev1[land1].min() >= 0.0
log("TAMAM: assert'ler geçti")
