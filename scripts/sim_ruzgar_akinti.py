"""Ağ Çağı: kalıcı rüzgâr düzeni + okyanus yüzey akıntıları (iklim2).

Girdi (yalnız okunur): planet_elev.i16 (G0 2048x1024), sim/iklim_sicaklik_aylik.i16, sim/gezegen_parametreleri.json.
Çıktı: public/data/iklim2/*  ve  scripts/iklim2_onizleme/*.png   (mevcut dosyalara dokunmaz)

Yöntem özeti (ayrıntı: Beynim/knowledge/concepts/hikaye-evreni/ag-cagi-ruzgar-akinti.md)
 1. Deniz seviyesi basıncı = 3 hücreli bölgesel ortalama (-A cos 6φ': ekvator alçak, 30° yüksek, 60° alçak,
    kutup yüksek; φ' = φ - s, s = 0,3 x güneş dikliği = ITCZ kayması)
    + kara-deniz ısınma farkı (T' = T - bölgesel ortalama; p' = -k T', ısınan kara alçak, soğuyan kara yüksek).
 2. 10 m rüzgâr: sürtünmeli jeostrofik denge  r u - f v = -p_x/ρ ; f u + r v = -p_y/ρ  (Coriolis + sürtünme;
    f->0 ekvatorda da çözülür, kara üstünde r büyük). Sonra dağ etkisi: yokuş yukarı bileşen azalır, kontura sapar,
    orografik dikey hız w = U·∇h (rüzgâr üstü + , rüzgâraltı - => yağmur gölgesi).
 3. Akıntı: Stommel doğrusal girdap denklemi küre üzerinde r∇²ψ + β ψ_x = rot(τ)/ρ0 (ψ köşe noktalarında,
    kıyıda ψ=0 => kıyıya dik akı tam sıfır), ardından yüzey hızı = ψ-akısı / H_etkin + Ekman sürüklenmesi
    (kıyıdan uzakta). Batı sınır akıntıları Stommel katmanından çıkar.
 4. Sıcak/soğuk: akışın kutba doğru (sıcak) / ekvatora doğru (soğuk) bileşenine göre. Yükselme: kıyıya paralel rüzgârın
    Ekman taşınımının açık denize dik bileşeni (Bakun benzeri indeks, m²/s) + ekvator ıraksaması.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "public" / "data"
OUT = DATA / "iklim2"
PREV = Path(__file__).resolve().parent / "iklim2_onizleme"
W, H = 1024, 512
R = 6.371e6
OMEGA = 2 * np.pi / 86164.0  # yıldız günü; dönüş doğuya (Dünya gibi)
RHO_A, RHO_W = 1.25, 1025.0
CD = 2.0e-3
R_FRIC_AIR = 2.0e-5   # 1/s, deniz üstü sürtünme (kara: x2,5)
P_AMP = 1500.0        # Pa, 3 hücreli bölgesel basınç genliği (kalibre: ticaret ~5, batılılar ~7 m/s)
K_THERM = 140.0       # Pa/K, kara-deniz sıcaklık farkı -> basınç
ITCZ_K = 0.30         # ITCZ kayması / güneş dikliği
R_STOMMEL = 2.0e-6    # 1/s, dip sürtünmesi (batı sınır katmanı ~ r/β ≈ 90 km)
H_EFF = 400.0         # m, yüzey akıntısı için etkin kalınlık (göstergedir; kalibre değil)
H_EKMAN = 40.0
LAT_MAX = 86.0        # ° : bunun ötesi kutup başlığı (ada gibi ψ sabiti); 80-86° kutup çevresi bandı açık deniz
MONTHS = ["Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran", "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık"]

dlam = 2 * np.pi / W
dphi = np.pi / H
latc = 90.0 - (np.arange(H) + 0.5) * 180.0 / H          # hücre merkezi enlemi (derece)
phic = np.radians(latc)[:, None] * np.ones((1, W))
cosc = np.maximum(np.cos(phic), 0.17)
fcor = 2 * OMEGA * np.sin(phic)


import sys
sys.stdout.reconfigure(encoding="utf-8")


def log(*a):
    print(*a, flush=True)


def load_inputs():
    e2 = np.fromfile(DATA / "planet_elev.i16", dtype="<i2").reshape(1024, 2048).astype(np.float32)
    elev = e2.reshape(H, 2, W, 2).mean(axis=(1, 3))
    ocean = elev < 0
    tt = np.fromfile(DATA / "sim" / "iklim_sicaklik_aylik.i16", dtype="<i2").reshape(12, H, W).astype(np.float32) / 10.0
    par = json.loads((DATA / "sim" / "gezegen_parametreleri.json").read_text(encoding="utf-8"))
    # tutarlılık: G1.5 maskesi
    try:
        g15 = np.fromfile(DATA / "sim" / "elev_sim.i16", dtype="<i2").reshape(1024, 2048).astype(np.float32)
        g15 = g15.reshape(H, 2, W, 2).mean(axis=(1, 3)) < 0
        log(f"G0 ile G1.5 kara/deniz maskesi farkı: {np.mean(g15 != ocean) * 100:.2f}% hücre")
    except Exception as ex:  # noqa: BLE001
        log("G1.5 maskesi okunamadı:", ex)
    return elev, ocean, tt, par


def declination(par, month):
    day = np.cumsum([0] + par["monthDays"])[month] + par["monthDays"][month] / 2
    return par["axialTiltDeg"] * np.sin(2 * np.pi * (day - par["equinoxDayOfYear"]) / par["yearDays"])


def gsmooth(a, s):
    return ndi.gaussian_filter(a, s, mode=("nearest", "wrap"))


def ddx(a):  # d/dx (m), doğu +
    return (np.roll(a, -1, 1) - np.roll(a, 1, 1)) / (2 * dlam) / (R * cosc)


def ddy(a):  # d/dy (m), kuzey +
    g = np.gradient(a, axis=0) / dphi / R
    return -g


def pressure(tt_m, dec, land):
    s = ITCZ_K * dec
    phi_s = latc[:, None] - s
    amp = P_AMP * (1.0 - 0.80 * np.exp(-(phi_s / 30.0) ** 2))  # tropikte gradyan zayıf (ticaret ~5 m/s)
    pz = -amp * np.cos(np.radians(6.0 * phi_s))
    pz = pz * (1.0 - 0.25 * np.clip((np.abs(latc[:, None]) - 70) / 20, 0, 1))  # kutupta bantlar zayıflar
    tp = tt_m - tt_m.mean(axis=1, keepdims=True)
    tp = gsmooth(tp, 3.0)
    pt = -K_THERM * tp * np.cos(phic) ** 2
    return pz + pt, pz


def wind_from_pressure(p, land):
    gx = ddx(p) / RHO_A
    gy = ddy(p) / RHO_A
    rr = R_FRIC_AIR * (1.0 + 1.5 * gsmooth(land.astype(np.float32), 1.5))
    D = rr ** 2 + fcor ** 2
    u = (-rr * gx - fcor * gy) / D
    v = (fcor * gx - rr * gy) / D
    return u, v


def orography(u, v, elev):
    hs = gsmooth(np.maximum(elev, 0), 2.0)
    hx, hy = ddx(hs), ddy(hs)
    g = np.hypot(hx, hy) + 1e-9
    nx, ny = hx / g, hy / g
    tx, ty = -ny, nx
    un = u * nx + v * ny
    ut = u * tx + v * ty
    b = np.clip(hs / 2500.0, 0, 0.75) * np.clip(g / 0.004, 0, 1)
    up = np.maximum(un, 0)
    sgn = np.where(ut >= 0, 1.0, -1.0)
    u2 = u - b * up * nx + 0.6 * b * up * sgn * tx
    v2 = v - b * up * ny + 0.6 * b * up * sgn * ty
    fac = 1 - 0.25 * np.clip(hs / 2500.0, 0, 1)
    w = u * hx + v * hy  # m/s, rüzgâr üstü +
    return u2 * fac, v2 * fac, w


def stress(u, v):
    sp_ = np.hypot(u, v)
    k = RHO_A * CD * sp_
    return k * u, k * v


# ---------- Stommel ----------
class Stommel:
    """Köşe-ψ Stommel çözücüsü. Sınırlar: her kara/ada bileşeni (kutup başlığı dahil) ψ = sabit; en büyük bileşen
    ψ = 0 referans, diğerlerinin sabiti bilinmeyen (süper düğüm). Süper düğüm denklemi, bileşenin köşe denklemlerinin
    cosφ (alan) ağırlıklı toplamıdır: kesikli Stokes ile ada çevresinde dolaşım koşulu r∮U·dl = ∮τ·dl/ρ0 olur.
    |enlem| > LAT_MAX köşeleri kutup başlığına katılır; aradaki kutup çevresi deniz bandı serbest akar."""

    def __init__(self, ocean):
        self.ocean = ocean
        latv = 90.0 - np.arange(H + 1) * 180.0 / H
        self.latv = latv
        cl = np.roll(ocean, 1, 1)  # sütun i-1
        ok = np.zeros((H + 1, W), bool)
        ok[1:H] = ocean[:-1] & ocean[1:] & cl[:-1] & cl[1:]
        ok &= (np.abs(latv) <= LAT_MAX)[:, None]
        self.ok = ok
        # sınır bileşenleri (boylamda sarar)
        lab, nl = ndi.label(~ok)
        par_ = np.arange(nl + 1)
        def find(q):
            while par_[q] != q:
                par_[q] = par_[par_[q]]; q = par_[q]
            return q
        for j in np.nonzero(~ok[:, 0] & ~ok[:, -1])[0]:
            ra, rb = find(lab[j, 0]), find(lab[j, -1])
            par_[max(ra, rb)] = min(ra, rb)
        comp = np.array([find(q) for q in range(nl + 1)])[lab]
        ids, cnt = np.unique(comp[~ok], return_counts=True)
        self.ref = int(ids[np.argmax(cnt)])
        self.isl = [int(q) for q in ids if q != self.ref]
        no = int(ok.sum())
        node = -np.ones((H + 1, W), np.int64)          # -1 = referans (ψ=0)
        node[ok] = np.arange(no)
        for t, q in enumerate(self.isl):
            node[comp == q] = no + t
        self.comp, self.node, self.no = comp, node, no
        n = no + len(self.isl)
        # her köşe için 4 komşu katsayısı (kutup satırları 0 ve H hariç: başlığın içi, toplamda birbirini götürür)
        jj, ii = np.nonzero(np.ones((H + 1, W), bool)[1:H])
        jj = jj + 1
        phi = np.radians(latv[jj])
        cphi = np.cos(phi)
        cn = np.cos(phi + dphi / 2)
        cs = np.cos(phi - dphi / 2)
        ax = R_STOMMEL / (cphi ** 2 * dlam ** 2)
        an = R_STOMMEL * cn / (cphi * dphi ** 2)
        as_ = R_STOMMEL * cs / (cphi * dphi ** 2)
        b = 2 * OMEGA / (2 * dlam)
        nc = node[jj, ii]
        isoc = ok[jj, ii]
        w = cphi                                        # süper düğüm satır ağırlığı (alan)
        rows, cols, vals = [nc[isoc]], [nc[isoc]], [-(2 * ax + an + as_)[isoc]]
        for dj, di, c in ((0, 1, ax + b), (0, -1, ax - b), (-1, 0, an), (1, 0, as_)):
            jn, inn = jj + dj, (ii + di) % W
            nn = node[jn, inn]
            # okyanus satırı: komşu sütunu (referans düşer)
            m = isoc & (nn >= 0)
            rows.append(nc[m]); cols.append(nn[m]); vals.append(c[m])
            # ada satırı: yalnız bileşen dışı komşular; köşegen = -Σ (satır toplamı 0 özdeşliği)
            mi = (~isoc) & (nc >= 0) & (comp[jn, inn] != comp[jj, ii])
            rows.append(nc[mi]); cols.append(nc[mi]); vals.append(-(w * c)[mi])
            m2 = mi & (nn >= 0)
            rows.append(nc[m2]); cols.append(nn[m2]); vals.append((w * c)[m2])
        A = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
        self.wc = np.cos(np.radians(latv))[:, None] * np.ones((1, W))
        log(f"Stommel: {no} okyanus köşesi + {len(self.isl)} ada/kutup sabiti (referans bileşen {int(cnt.max())} köşe), LU...")
        self.lu = spl.splu(A, permc_spec="COLAMD")

    def solve(self, taux, tauy):
        # rot τ = 1/(R cosφ) [∂λ τφ - ∂φ(cosφ τλ)]  (hücre merkezi) -> köşeye
        cosr = np.cos(phic)
        dtau_y = (np.roll(tauy, -1, 1) - np.roll(tauy, 1, 1)) / (2 * dlam)
        dtau_x = np.gradient(cosr * taux, axis=0) / dphi  # satır güneye arttığı için -∂φ = +d/dsatır
        curl = (dtau_y + dtau_x) / (R * cosc)
        cv = np.zeros((H + 1, W))
        c = np.roll(curl, 1, 1)
        cv[1:H] = 0.25 * (curl[:-1] + curl[1:] + c[:-1] + c[1:])
        f = cv * R ** 2 / RHO_W
        rhs = np.zeros(self.no + len(self.isl))
        rhs[:self.no] = f[self.ok]
        isl_n = self.node[~self.ok]
        m = isl_n >= 0
        np.add.at(rhs, isl_n[m], (self.wc * f)[~self.ok][m])
        sol = self.lu.solve(rhs)
        assert np.all(np.isfinite(sol)), "Stommel çözümü sonlu değil"
        psi = np.zeros((H + 1, W))
        psi[self.ok] = sol[:self.no]
        for t, q in enumerate(self.isl):
            psi[self.comp == q] = sol[self.no + t]
        self.island_psi = {int(q): float(sol[self.no + t]) for t, q in enumerate(self.isl)}
        return psi

    def velocity(self, psi):
        """Köşe ψ'den hücre merkezi taşınım hızı (m²/s) ve yüz akıları."""
        latv = self.latv
        dy = R * dphi
        dxv = (R * np.cos(np.radians(latv)) * dlam)[:, None]
        nw, sw = psi[:-1], psi[1:]                      # batı yüzü köşeleri (kuzey, güney)
        ne, se = np.roll(psi, -1, 1)[:-1], np.roll(psi, -1, 1)[1:]
        nw, sw = psi[:-1], psi[1:]
        # köşe (j,i) hücre (j,i)'nin KB köşesi; hücre doğu köşeleri i+1
        u_w = -(nw - sw) / dy
        u_e = -(ne - se) / dy
        v_n = (ne - nw) / np.maximum(dxv[:-1], 1.0)
        v_s = (se - sw) / np.maximum(dxv[1:], 1.0)
        uc = 0.5 * (u_w + u_e)
        vc = 0.5 * (v_n + v_s)
        # kıyı hücresinde kıyıya dik bileşen merkezde de 0 (yüz akısı zaten 0)
        oc = self.ocean
        le, lw = np.roll(~oc, -1, 1), np.roll(~oc, 1, 1)
        ln = np.ones_like(oc); ln[1:] = ~oc[:-1]
        ls_ = np.ones_like(oc); ls_[:-1] = ~oc[1:]
        uc = np.where(le | lw, 0.0, uc)
        vc = np.where(ln | ls_, 0.0, vc)
        return uc, vc, u_e, u_w, v_n, v_s


def ekman_drift(taux, tauy, ocean):
    fe = np.where(np.abs(fcor) < 2 * OMEGA * np.sin(np.radians(8)), np.sign(fcor + 1e-20) * 2 * OMEGA * np.sin(np.radians(8)), fcor)
    mx = tauy / (RHO_W * fe)
    my = -taux / (RHO_W * fe)
    dist = ndi.distance_transform_edt(ocean)
    taper = np.clip((dist - 1.5) / 3.0, 0, 1)
    return mx / H_EKMAN * taper, my / H_EKMAN * taper


def upwelling(taux, tauy, ocean):
    land = (~ocean).astype(np.float32)
    ls = gsmooth(land, 1.5)
    gxl = ddx(ls)
    gyl = ddy(ls)
    gn = np.hypot(gxl, gyl) + 1e-12
    nx, ny = -gxl / gn, -gyl / gn  # karadan açık denize
    fe = np.where(np.abs(fcor) < 2 * OMEGA * np.sin(np.radians(5)), np.sign(fcor + 1e-20) * 2 * OMEGA * np.sin(np.radians(5)), fcor)
    mx = tauy / (RHO_W * fe)
    my = -taux / (RHO_W * fe)
    idx = mx * nx + my * ny
    dist = ndi.distance_transform_edt(ocean)
    coast = ocean & (dist <= 2.2) & (np.abs(latc[:, None]) > 4.0) & (np.abs(latc[:, None]) < 70)
    up = np.where(coast, np.maximum(idx, 0), 0.0)
    up[up < 0.4] = 0
    # ekvator: düzenlenmiş Ekman taşınımının ıraksaması (f/(f²+f0²), sert kesim yok); m/s x 200 km -> m²/s
    f0 = 2 * OMEGA * np.sin(np.radians(3))
    gx_ = taux * fcor / (RHO_W * (fcor ** 2 + f0 ** 2))
    gy_ = tauy * fcor / (RHO_W * (fcor ** 2 + f0 ** 2))
    mxe, mye = gy_ * 1.0, -gx_ * 1.0  # M = (τy, -τx) f/(ρ(f²+f0²))
    div = ddx(mxe) + ddy(mye)
    eq = np.where(ocean & (np.abs(latc[:, None]) < 12), np.maximum(div, 0) * 2.0e5, 0.0)
    eq = gsmooth(eq, 1.0) * ocean
    return np.maximum(up, eq)


def classify(uc, vc, ocean, latm):
    spd = np.hypot(uc, vc)
    pole = vc * np.sign(latm)  # kutba doğru +
    cls = np.zeros_like(uc, dtype=np.int8)
    strong = ocean & (spd > 0.15) & (np.abs(latm) > 3)
    cls[strong & (pole > 0.5 * spd)] = 1
    cls[strong & (pole < -0.5 * spd)] = -1
    return cls


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    PREV.mkdir(parents=True, exist_ok=True)
    elev, ocean, tt, par = load_inputs()
    land = ~ocean
    log(f"deniz oranı {ocean.mean() * 100:.1f}%")

    P = np.zeros((12, H, W)); U = np.zeros_like(P); V = np.zeros_like(P); Wo = np.zeros_like(P); Pz = np.zeros_like(P)
    TX = np.zeros_like(P); TY = np.zeros_like(P)
    for m in range(12):
        dec = declination(par, m)
        p, pz = pressure(tt[m], dec, land)
        u, v = wind_from_pressure(p, land)
        u, v, w = orography(u, v, elev)
        P[m], Pz[m], U[m], V[m], Wo[m] = p, pz, u, v, w
        TX[m], TY[m] = stress(u, v)
        log(f"{MONTHS[m]:8s} dik={dec:6.2f}  basınç [{p.min() / 100 + 1013:.0f}, {p.max() / 100 + 1013:.0f}] hPa  rüzgâr max {np.hypot(u, v).max():.1f} m/s")
    P_hpa = P / 100.0 + 1013.0
    Uy, Vy = U.mean(0), V.mean(0)

    res = {}
    st = Stommel(ocean)
    sets = {"yillik": (TX.mean(0), TY.mean(0)), "ocak": (TX[0], TY[0]), "temmuz": (TX[6], TY[6])}
    CU = np.zeros((3, H, W), np.float32); CV = np.zeros_like(CU); CG = np.zeros_like(CU); CGV = np.zeros_like(CU); CC = np.zeros((3, H, W), np.int8)
    PSI = {}
    faces = {}
    for k, (name, (tx, ty)) in enumerate(sets.items()):
        psi = st.solve(tx, ty)
        PSI[name] = psi
        uc, vc, ue, uw, vn, vs = st.velocity(psi)
        uc, vc = uc / H_EFF, vc / H_EFF
        ug, vg = uc.copy(), vc.copy()  # yalnız jeostrofik (Sverdrup/Stommel) bileşen: sınıflama için
        ex, ey = ekman_drift(tx, ty, ocean)
        uc, vc = uc + ex, vc + ey
        uc[land] = 0; vc[land] = 0
        CU[k], CV[k] = uc, vc
        CG[k], CGV[k] = ug, vg
        CC[k] = classify(ug, vg, ocean, latc[:, None] * np.ones((1, W)))
        faces[name] = (ue, uw, vn, vs, psi)
        log(f"akıntı {name}: ψ [{psi.min() / 1e6:.1f}, {psi.max() / 1e6:.1f}] Sv, hız max {np.hypot(uc, vc).max():.2f} m/s")
        ip = st.island_psi
        pol = {k: ip.get(int(st.comp[r, 0]), 0.0) / 1e6 for k, r in (("K", 0), ("G", H))}
        log(f"  ada/kutup ψ sabitleri ({len(ip)}): [{min(ip.values()) / 1e6:.1f}, {max(ip.values()) / 1e6:.1f}] Sv; kutup başlığı K {pol['K']:.1f} G {pol['G']:.1f} Sv (referans 0)")
        res[f"ada_psi_Sv_{name}"] = [round(v / 1e6, 2) for v in ip.values()]
        res[f"kutup_psi_Sv_{name}"] = pol
    UP = np.stack([upwelling(TX[m], TY[m], ocean) for m in range(12)])
    UPy = UP.mean(0)

    # ---------- doğrulama ----------
    res.update({})
    # 1. karada akıntı 0
    assert np.all(CU[:, land] == 0) and np.all(CV[:, land] == 0), "karada akıntı != 0"
    res["karada_akinti_sifir"] = True
    # 2. kıyıda yüz akısı tam sıfır + hücre merkezi dik hız küçük
    ue, uw, vn, vs, psi = faces["yillik"]
    le = np.roll(land, -1, 1); lw = np.roll(land, 1, 1)
    ln = np.zeros_like(land); ln[1:] = land[:-1]; ln[0] = True
    ls_ = np.zeros_like(land); ls_[:-1] = land[1:]; ls_[-1] = True
    mxe = np.abs(ue[ocean & le]).max() if (ocean & le).any() else 0
    mxw = np.abs(uw[ocean & lw]).max() if (ocean & lw).any() else 0
    mxn = np.abs(vn[ocean & ln & (np.arange(H)[:, None] > 0)]).max()
    mxs = np.abs(vs[ocean & ls_ & (np.arange(H)[:, None] < H - 1)]).max()
    assert max(mxe, mxw, mxn, mxs) < 1e-6, ("kıyıya dik yüz akısı", mxe, mxw, mxn, mxs)
    res["kiyi_yuz_akisi_maks"] = float(max(mxe, mxw, mxn, mxs))
    cu_, cv_ = CU[0], CV[0]
    spd = np.hypot(cu_, cv_)
    nrm = np.where(ocean & le, np.maximum(cu_, 0), 0) + np.where(ocean & lw, np.maximum(-cu_, 0), 0)
    nrm = nrm + np.where(ocean & ln & (np.arange(H)[:, None] > 0), np.maximum(cv_, 0), 0) + np.where(ocean & ls_ & (np.arange(H)[:, None] < H - 1), np.maximum(-cv_, 0), 0)
    coast = ocean & (le | lw | ln | ls_)
    ratio = float(nrm[coast].mean() / max(spd[coast].mean(), 1e-9))
    assert ratio < 0.02, ("kıyı dik/toplam hız oranı", ratio)
    res["kiyi_dik_hiz_orani"] = ratio
    # 3. rüzgâr kuşakları (deniz üstü bölgesel ortalama, yıllık)
    def zmean(a, lo, hi, mask):
        sel = (np.abs(latc) >= lo) & (np.abs(latc) < hi)
        return float(a[sel][mask[sel]].mean())
    tr_n = zmean(Uy * (latc[:, None] > 0), 10, 20, ocean & (latc[:, None] > 0))
    tr_s = zmean(Uy * (latc[:, None] < 0), 10, 20, ocean & (latc[:, None] < 0))
    wd_n = zmean(Uy * (latc[:, None] > 0), 40, 55, ocean & (latc[:, None] > 0))
    wd_s = zmean(Uy * (latc[:, None] < 0), 40, 55, ocean & (latc[:, None] < 0))
    po = zmean(Uy, 70, 80, ocean)
    log(f"bölgesel u (deniz): ticaret K {tr_n:.2f} G {tr_s:.2f} | batılılar K {wd_n:.2f} G {wd_s:.2f} | kutup {po:.2f} m/s")
    assert tr_n < -2.5 and tr_s < -2.5, "ticaret rüzgârları doğudan değil"
    assert wd_n > 2.5 and wd_s > 2.5, "orta enlem batılıları yok"
    assert po < 0, "kutup doğulusu yok"
    res.update(ticaret_K=tr_n, ticaret_G=tr_s, batili_K=wd_n, batili_G=wd_s, kutup=po)
    # ITCZ kayması
    tropik = np.abs(latc) < 25
    itcz = [float(latc[tropik][np.argmin(Pz[m].mean(1)[tropik])]) for m in range(12)]
    assert itcz[6] > itcz[0] + 4, "ITCZ mevsimle kaymıyor"
    res["itcz_ocak_temmuz_enlem"] = [itcz[0], itcz[6]]
    # 4. subtropik döngü yönü
    # ψ>0 saat yönü (U=-ψ_y, V=ψ_x). Subtropik ortalama ψ: K pozitif, G negatif
    pc = 0.25 * (psi[:-1] + psi[1:] + np.roll(psi, -1, 1)[:-1] + np.roll(psi, -1, 1)[1:])
    kn = (latc > 15) & (latc < 40); ks = (latc < -15) & (latc > -40)
    zn = float(pc[kn][ocean[kn]].mean()) / 1e6
    zs = float(pc[ks][ocean[ks]].mean()) / 1e6
    log(f"subtropik ortalama ψ (Sv): K {zn:.1f}  G {zs:.1f}  (K>0 saat yönü, G<0 ters)")
    assert zn > 0 > zs, "subtropik döngü yönü yanlış"
    res.update(psi_subtropik_K_Sv=zn, psi_subtropik_G_Sv=zs)
    # 5. kapalı havza: ψ ekstremumu + batı/doğu kenar hızı oranı (subtropik 15-45°, kıyıdan kıyıya >=3500 km deniz)
    ratios, ext_ok = [], {"K": 0, "G": 0}
    for hemi, rng in (("K", range(int((90 - 42) / 180 * H), int((90 - 18) / 180 * H))), ("G", range(int((90 + 18) / 180 * H), int((90 + 42) / 180 * H)))):
        for j in rng[::2]:
            row = ocean[j]
            if row.all():
                continue
            st0 = int(np.nonzero(~row)[0][0])
            rr_ = np.roll(row, -st0); vr = np.roll(CGV[0][j], -st0)
            lab, n = ndi.label(rr_)
            for k in range(1, n + 1):
                idxs = np.nonzero(lab == k)[0]
                if len(idxs) < 100:
                    continue
                west = np.abs(vr[idxs[:8]]).max(); east = np.abs(vr[idxs[-8:]]).max()
                ratios.append(west / max(east, 1e-6))
                pr = np.roll(psi[j], -st0)[idxs]
                if (pr.max() if hemi == "K" else -pr.min()) > 5e6:
                    ext_ok[hemi] += 1
    med = float(np.median(ratios)) if ratios else 0.0
    log(f"kapalı havza: {len(ratios)} satır; batı/doğu kenar |v| oranı medyan {med:.1f}; ψ ekstremumu doğru işaret K {ext_ok['K']} G {ext_ok['G']}")
    assert len(ratios) > 10 and med > 3, ("batı/doğu kenar hız oranı", med)
    assert ext_ok["K"] > 5 and ext_ok["G"] > 5, "havzada ψ ekstremumu yok"
    res.update(bati_dogu_kenar_hiz_orani_medyan=med, havza_satir=len(ratios))
    # 6. muson bilgisi: kara üstünde zonal ortalama yön ocak-temmuz ters dönen hücre oranı
    dot = U[0] * U[6] + V[0] * V[6]
    rev = float(np.mean(dot[land & (np.abs(latc[:, None]) > 5) & (np.abs(latc[:, None]) < 40)] < 0))
    res["muson_ters_donen_kara_orani_5_40"] = rev
    log(f"muson: 5-40° karada ocak/temmuz yönü tersine dönen hücre oranı {rev * 100:.0f}%")

    # ---------- yaz ----------
    def i8(a, sc):
        return np.clip(np.round(a / sc), -127, 127).astype(np.int8)
    files = {}
    def put(name, arr, desc):
        arr.tofile(OUT / name)
        files[name] = {"shape": list(arr.shape), "dtype": str(arr.dtype), "desc": desc}
    put("ruzgar_u_aylik.i8", i8(U, 0.2), "10 m rüzgâr doğu bileşeni [12][512][1024], m/s = değer*0,2")
    put("ruzgar_v_aylik.i8", i8(V, 0.2), "10 m rüzgâr kuzey bileşeni [12][512][1024], m/s = değer*0,2")
    put("ruzgar_u_yillik.i8", i8(Uy, 0.2), "yıllık ortalama u [512][1024], m/s = değer*0,2")
    put("ruzgar_v_yillik.i8", i8(Vy, 0.2), "yıllık ortalama v [512][1024], m/s = değer*0,2")
    put("basinc_aylik.u8", np.clip(np.round((P_hpa - 980.0) * 4), 0, 255).astype(np.uint8), "deniz seviyesi basıncı [12][512][1024], hPa = 980 + değer/4")
    put("oro_w_aylik.i8", i8(Wo, 0.01), "orografik dikey hız göstergesi [12][512][1024], m/s = değer*0,01; + rüzgâr üstü (yağış), - rüzgâraltı (gölge)")
    put("akinti_u.i16", np.round(CU * 1000).astype(np.int16), "yüzey akıntısı doğu bileşeni [3][512][1024] (0 yıllık,1 ocak,2 temmuz), m/s = değer/1000")
    put("akinti_v.i16", np.round(CV * 1000).astype(np.int16), "yüzey akıntısı kuzey bileşeni, aynı düzen")
    put("akinti_sinif.i8", CC, "+1 sıcak (kutba akan), -1 soğuk (ekvatora akan), 0 nötr/zayıf/kara; [3][512][1024]")
    put("yukselme_aylik.u8", np.clip(np.round(UP * 40), 0, 255).astype(np.uint8), "kıyı+ekvator yükselme indeksi [12][512][1024], m²/s = değer/40")
    put("yukselme_yillik.u8", np.clip(np.round(UPy * 40), 0, 255).astype(np.uint8), "yıllık ortalama yükselme indeksi [512][1024], m²/s = değer/40")
    (np.stack([PSI[n] for n in ("yillik", "ocak", "temmuz")]).astype(np.float32)).tofile(OUT / "akinti_psi.f32")
    files["akinti_psi.f32"] = {"shape": [3, H + 1, W], "dtype": "float32", "desc": "taşınım akım fonksiyonu ψ (m³/s) köşe noktalarında; Sv = değer/1e6"}
    meta = {
        "schema": "weavers-iklim2", "width": W, "height": H, "orientation": "eşdikdörtgen, satır 0 = 90°K, sütun 0 = -180°; k0 = Ocak",
        "inputs": ["planet_elev.i16 (G0, 2x2 ortalama)", "sim/iklim_sicaklik_aylik.i16", "sim/gezegen_parametreleri.json"],
        "script": "scripts/sim_ruzgar_akinti.py", "files": files, "months": MONTHS,
        "params": dict(P_AMP=P_AMP, K_THERM=K_THERM, ITCZ_K=ITCZ_K, CD=CD, R_FRIC_AIR=R_FRIC_AIR, R_STOMMEL=R_STOMMEL, H_EFF=H_EFF, H_EKMAN=H_EKMAN),
        "assertions": res,
        "notes": "Akıntı hızı göreli göstergedir (H_EFF kalibre değil). Kıyı normal akısı köşe-ψ yöntemiyle tam 0. Her ada ve kutup başlığı ayrı ψ sabiti (dolaşım koşulu, en büyük kara ψ=0); 86° ötesi kutup başlığı.",
    }
    (OUT / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    log("yazıldı:", OUT)

    # ---------- görseller ----------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ext = [-180, 180, -90, 90]
    bg = np.where(ocean, -0.2, np.clip(elev / 4000, 0, 1))
    def base(ax):
        ax.imshow(bg, extent=ext, cmap="terrain", vmin=-0.6, vmax=1.2, aspect="auto")
    lons = np.linspace(-180, 180, W, endpoint=False) + 180 / W
    for m, nm in ((0, "ocak"), (6, "temmuz")):
        fig, ax = plt.subplots(figsize=(16, 8), dpi=110)
        base(ax)
        sp_ = np.hypot(U[m], V[m])
        lat_inc = latc[::-1]
        st_ = ax.streamplot(lons, lat_inc, U[m][::-1], V[m][::-1], color=sp_[::-1], cmap="plasma", density=3.2, linewidth=0.7, arrowsize=0.6)
        fig.colorbar(st_.lines, ax=ax, label="m/s", shrink=0.7)
        ax.set_xlim(-180, 180); ax.set_ylim(-90, 90)
        ax.set_title(f"10 m rüzgâr akım çizgileri — {MONTHS[m]}")
        fig.tight_layout(); fig.savefig(PREV / f"ruzgar_{nm}.png"); plt.close(fig)
    # akıntı
    fig, ax = plt.subplots(figsize=(16, 8), dpi=110)
    base(ax)
    uu = np.ma.masked_where(~ocean, CG[0])[::-1]; vv = np.ma.masked_where(~ocean, CGV[0])[::-1]
    spd = np.hypot(uu, vv)
    pol = (vv * np.sign(latc[::-1])[:, None]) / (spd + 1e-6)
    pol = np.clip(pol * np.minimum(spd / 0.15, 1), -1, 1)  # zayıf akışta nötr
    lw = 0.7 + 3.0 * np.minimum(np.sqrt(spd / 1.0), 1)
    st_ = ax.streamplot(lons, latc[::-1], uu, vv, color=pol, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("sc", ["#0b3fd0", "#6f7480", "#e01818"]), norm=matplotlib.colors.Normalize(-1, 1), density=2.2, linewidth=np.ma.filled(lw, 0.4), arrowsize=0.7, broken_streamlines=False)
    # coolwarm: -1 (ekvatora, soğuk) mavi, +1 (kutba, sıcak) kırmızı
    yu, xu = np.nonzero(UPy > 1.5)
    ax.scatter(lons[xu], latc[yu], s=2, c="#00e5ff", alpha=0.8, label="kıyı/ekvator yükselmesi")
    ax.legend(loc="lower left"); ax.set_xlim(-180, 180); ax.set_ylim(-90, 90)
    ax.set_title("Yüzey akıntıları (yıllık, jeostrofik): sıcak=kırmızı (kutba), soğuk=mavi (ekvatora), gri=zonal; çizgi kalınlığı ~ hız")
    fig.tight_layout(); fig.savefig(PREV / "akinti_haritasi.png"); plt.close(fig)
    # basınç
    fig, axs = plt.subplots(2, 2, figsize=(16, 9), dpi=100, gridspec_kw={"width_ratios": [3, 1]})
    for r, (m, nm) in enumerate(((0, "Ocak"), (6, "Temmuz"))):
        ax = axs[r, 0]
        base(ax)
        cs = ax.contour(lons, latc, P_hpa[m], levels=np.arange(996, 1036, 3), cmap="coolwarm", linewidths=1)
        ax.clabel(cs, fmt="%d", fontsize=7)
        ax.set_title(f"Deniz seviyesi basıncı (hPa) — {nm}")
        ax = axs[r, 1]
        ax.plot(Pz[m].mean(1) / 100 + 1013, latc, label="bölgesel (3 hücre)")
        ax.plot(P_hpa[m].mean(1), latc, label="toplam")
        ax.axhline(itcz[m], color="g", ls=":"); ax.set_ylim(-90, 90); ax.legend(fontsize=7); ax.set_xlabel("hPa")
    fig.tight_layout(); fig.savefig(PREV / "basinc_kusaklari.png"); plt.close(fig)
    log("görseller:", PREV)


if __name__ == "__main__":
    main()
