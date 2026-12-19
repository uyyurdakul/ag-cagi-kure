"""Ağ Çağı · G0 Gerçek Ölçekli Gezegen Veri Üreticisi (v0.4 -> Dünya Ölçeği Küre).

Yalnız numpy + PIL kullanır (haricî ağır bağımlılık yok).
Kaynak verileri salt-okur olarak alır:
  - doku_v4/h_final.npy      (1024x1024 v0.4 arazi yüksekliği, Tamuk volkanları dahil)
  - doku_v2/sinif.npz        (2048x2048 kıyı/sığlık/orman maskeleri)
  - doku_v2/meta.json        (afin dönüşüm matrisi M)
  - doku_v2/ulkeler.json     (7 ülkenin kimliği ve hedef kule sayıları; nodes/kule YERLEŞTİRİLMEZ)

Çıktılar (Weavers/web/public/data/):
  - planet_elev.i16          (2048x1024 int16 LE, metre; -10000..+6000)
  - planet_meta.u8           (2048x1024x4 uint8 RGBA: R=bölge 0..9, G=orman 0..255, B=sığ_şelf 0..255, A=kar_buz 0..255)
  - planet_river.u8          (2048x1024 uint8: 0..255 D8 nehir/vadi yoğunluğu)
  - world_meta.json          (ülke merkezleri, hedef sayaçlar; başlangıçta 0 kule ve 0 yerleşim)
  - ../scripts/onizleme_g0.png (görsel doğrulama ön izlemesi)
"""
from __future__ import annotations

import json
import os
import struct
from pathlib import Path

import numpy as np
from PIL import Image

WEB_ROOT = Path(__file__).resolve().parent.parent
# AG_SRC_ROOT: kaynak yükseklik/nehir verisi; varsayılan Weavers/web'in yanındaki Beynim kasası
SRC_ROOT = Path(os.environ.get("AG_SRC_ROOT") or WEB_ROOT.parent.parent / "Beynim" / "notes" / "hikaye-evreni" / "evren-harita-animasyonu")
if not (SRC_ROOT / "doku_v5" / "h_final.npy").exists():
    raise SystemExit(f"Kaynak veri yok: {SRC_ROOT / 'doku_v5' / 'h_final.npy'} (AG_SRC_ROOT ile yol ver)")
OUT_DATA = Path(os.environ["G0_OUT"]) if os.environ.get("G0_OUT") else WEB_ROOT / "public" / "data"   # G0_OUT: ör. _arsiv/data/g0_4320 (yayına girmez)
OUT_DATA.mkdir(parents=True, exist_ok=True)

W = int(os.environ.get("G0_W", 2048))     # G0_W=4320 -> 4320x2160 (viewer'ın G0 anahtarı 2048x1024 sabit; bkz. rapor)
H = W // 2
SCALE_HW = W / 1024.0
NH_SRC = 1024
RADIUS_KM = 6371.0

# G0 Coğrafi Eşleme (Dünya ölçeğine dengeli küresel yayılım):
# Bilinen dünya ~132° boylam × ~101° enlem (-31° G .. +70° K); Alazken–Tamuk kuzey/tropikal deniz rotası %100 açık, güneyde hikâye ölçeğinde Bilinmeyen Topraklar (~%7-9).
LAT_SCALE = 0.112
LON_SCALE = 0.140
LAT_ORIGIN_GY = 110.0  # -> lat = 58.0 - (gy - 110)*0.112
LAT_ORIGIN_DEG = 58.0
LON_ORIGIN_GX = 512.0  # -> lon = (gx - 512)*0.140

COUNTRY_META = {
    "alazken": {"code": 1, "name": "ALAZKEN", "people": "Alazlar", "energy": "Rüzgâr & Güneş", "color": "#4ea8c9", "zoomDist": 2.30},
    "tamuk":   {"code": 2, "name": "TAMUK",   "people": "Tamu",    "energy": "Jeotermal & Su", "color": "#d96b43", "zoomDist": 2.10},
    "umayri":  {"code": 3, "name": "UMAYRİ",  "people": "Umaylar", "energy": "Akarsu & Delta", "color": "#45b884", "zoomDist": 2.20},
    "burkudor":{"code": 4, "name": "BURKUDOR","people": "Burkular","energy": "Yer Isısı & Geçit","color": "#d9a03b","zoomDist": 2.15},
    "edilva":  {"code": 5, "name": "EDİLVA",  "people": "Ediller", "energy": "Nehir & Rüzgâr", "color": "#c9b449", "zoomDist": 2.20},
    "k4":      {"code": 6, "name": "KUMİ ÇÖLÜ","people": "Kalibrasyon Ustaları","energy": "Güneş","color": "#c97c46", "zoomDist": 2.25},
    "k1":      {"code": 7, "name": "K1 · KUZEY","people": "Kuzey Yaylası","energy": "Akarsu & Rüzgâr","color": "#7fb8d9","zoomDist": 2.10},
}


def blur_f32(arr: np.ndarray, radius: float, wrap_x: bool = False) -> np.ndarray:
    """Saf numpy ile hızlı iki boyutlu Gauss yumuşatma (küçük çekirdek vektörel, büyük çekirdek FFT)."""
    src = arr.astype(np.float32, copy=False)
    if radius <= 0.1:
        return src.copy()
    sigma = float(radius)
    h, w = src.shape
    r = max(1, int(np.ceil(3.0 * sigma)))
    if sigma <= 3.5:
        x = np.arange(-r, r + 1, dtype=np.float32)
        k = np.exp(-0.5 * (x / sigma) ** 2)
        k /= k.sum()
        py = np.pad(src, ((r, r), (0, 0)), mode="edge")
        tmp = np.zeros((h, w), dtype=np.float32)
        for i, kv in enumerate(k):
            tmp += kv * py[i : i + h, :]
        px = np.pad(tmp, ((0, 0), (r, r)), mode="wrap" if wrap_x else "edge")
        out = np.zeros((h, w), dtype=np.float32)
        for i, kv in enumerate(k):
            out += kv * px[:, i : i + w]
        return out
    py = np.pad(src, ((r, r), (0, 0)), mode="edge")
    px = py if wrap_x else np.pad(py, ((0, 0), (r, r)), mode="edge")
    ph, pw = px.shape
    fy = np.fft.fftfreq(ph)[:, None]
    fx = np.fft.rfftfreq(pw)[None, :]
    g = np.exp(-2.0 * (np.pi * sigma) ** 2 * (fx * fx + fy * fy)).astype(np.float32)
    out = np.fft.irfft2(np.fft.rfft2(px) * g, s=(ph, pw)).astype(np.float32)
    rx = 0 if wrap_x else r
    return out[r : r + h, rx : rx + w].copy()


def fbm_grid(h: int, w: int, seed: int, octaves: list[tuple[float, float]], wrap_x: bool = False) -> np.ndarray:
    """Saf numpy ile pürüzsüz çok oktavlı gürültü üretir."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((h, w), dtype=np.float32)
    wsum = 0.0
    for sigma, weight in octaves:
        raw = rng.standard_normal((h, w)).astype(np.float32)
        arr = blur_f32(raw, sigma, wrap_x=wrap_x)
        std = float(arr.std()) or 1.0
        acc += (arr / std) * weight
        wsum += weight
    return acc / max(wsum, 1e-6)


def down_src_mask(arr: np.ndarray, size: int = NH_SRC, thr: float = 0.5) -> np.ndarray:
    im = Image.fromarray((arr.astype(np.float32) * 255.0).astype(np.uint8), mode="L")
    res = np.asarray(im.resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    return res > thr


def build():
    h_src = np.load(SRC_ROOT / "doku_v5" / "h_final.npy").astype(np.float32)
    sinif = np.load(SRC_ROOT / "doku_v2" / "sinif.npz")
    meta = json.loads((SRC_ROOT / "doku_v2" / "meta.json").read_text(encoding="utf-8"))
    ulkeler = json.loads((SRC_ROOT / "doku_v2" / "ulkeler.json").read_text(encoding="utf-8"))

    Maff = np.array(meta["M"], dtype=np.float64)
    SW, SH = meta["src_size"]

    def uv_to_grid(u: float, v: float) -> tuple[float, float]:
        sx, sy = u * SW, v * SH
        qx = Maff[0, 0] * sx + Maff[0, 1] * sy + Maff[0, 2]
        qy = Maff[1, 0] * sx + Maff[1, 1] * sy + Maff[1, 2]
        return float(qx / 2048.0 * NH_SRC), float(qy / 2048.0 * NH_SRC)

    # 1024x1024 kaynak maskeleri
    land_src = h_src > 0.002
    shallow_src = down_src_mask(sinif["shallow"], NH_SRC, 0.35).astype(np.float32)
    dkgreen_src = down_src_mask(sinif["dkgreen"], NH_SRC, 0.40).astype(np.float32)
    green_src = down_src_mask(sinif["green"], NH_SRC, 0.45).astype(np.float32)

    # 1024x1024 ülke sahipliği (Voronoi + düşük frekanslı doğal sınır kıvrımı)
    keys = list(ulkeler.keys())
    pts = []
    who = []
    for ci, k in enumerate(keys):
        for nd in ulkeler[k]["nodes"]:
            pts.append(uv_to_grid(nd["u"], nd["v"]))
            who.append(ci)
    pts_arr = np.array(pts, dtype=np.float32)
    who_arr = np.array(who, dtype=np.int32)

    yy_s, xx_s = np.mgrid[0:NH_SRC, 0:NH_SRC].astype(np.float32)
    wx = fbm_grid(NH_SRC, NH_SRC, seed=11, octaves=[(36.0, 1.0), (14.0, 0.35)])
    wy = fbm_grid(NH_SRC, NH_SRC, seed=12, octaves=[(36.0, 1.0), (14.0, 0.35)])
    qx = (xx_s + 38.0 * wx).ravel()[:, None]
    qy = (yy_s + 38.0 * wy).ravel()[:, None]
    d2 = (qx - pts_arr[:, 0][None, :]) ** 2 + (qy - pts_arr[:, 1][None, :]) ** 2
    owner_src = who_arr[np.argmin(d2, axis=1)].reshape(NH_SRC, NH_SRC)

    # Bilinen bölge yüksekliğini Dünya metrelerine ölçekle (düz kara tabanı kaldırılır)
    # Tamuk güney konisini orantılı büyüt (gy > 460 bölgesi)
    tam_idx = keys.index("tamuk")
    h_adj = h_src.copy()
    tam_south_mtn = (owner_src == tam_idx) & (yy_s > 460.0) & (h_adj > 0.025)
    h_adj[tam_south_mtn] = np.clip(h_adj[tam_south_mtn] * 1.95, 0.0, 0.46)

    # Yumuşak kara içi kıyı rampası (basamak yok)
    land_blur_far = blur_f32(land_src.astype(np.float32), 18.0)
    land_blur_mid = blur_f32(land_src.astype(np.float32), 5.0)
    coastal_ramp = np.clip((land_blur_mid - 0.45) / 0.45, 0.0, 1.0) * np.clip(land_blur_far * 1.3, 0.0, 1.0)
    plain_noise = fbm_grid(NH_SRC, NH_SRC, seed=71, octaves=[(28.0, 1.0), (11.0, 0.55), (4.0, 0.25)])

    # Yöresel yükseklik ölçekleri (ag-cagi-gezegen-plani.md)
    mtn_scale_by_owner = np.ones(len(keys), dtype=np.float32) * 3200.0
    mtn_scale_by_owner[keys.index("burkudor")] = 6100.0   # 3-4.5 km sıradağ
    mtn_scale_by_owner[keys.index("tamuk")] = 7900.0      # 2.5-3.8 km volkanlar
    mtn_scale_by_owner[keys.index("alazken")] = 6800.0    # 1.5-2.5 km sıradağ
    mtn_scale_by_owner[keys.index("edilva")] = 5200.0
    mtn_scale_by_owner[keys.index("umayri")] = 5600.0
    mtn_scale_by_owner[keys.index("k4")] = 5800.0
    mtn_scale_by_owner[keys.index("k1")] = 4800.0

    # Dağ bileşeni: düz taban 0.015 üstü keskin sırtlı rölyef + Tamuk kraterleri
    relief_base = np.maximum(0.0, h_adj - 0.014)
    ridge_hi = 1.0 - np.abs(np.tanh(fbm_grid(NH_SRC, NH_SRC, seed=808, octaves=[(11.0, 0.55), (4.8, 0.30), (2.2, 0.15)]) * 1.5))
    elev_known_src = np.zeros((NH_SRC, NH_SRC), dtype=np.float32)
    scale_map = mtn_scale_by_owner[owner_src]
    raw_land_elev = (
        18.0
        + 165.0 * coastal_ramp
        + (85.0 + 70.0 * plain_noise) * coastal_ramp
        + relief_base * scale_map
    )
    mtn_mask = np.clip((raw_land_elev - 380.0) / 1400.0, 0.0, 1.0)
    land_elev = raw_land_elev + (ridge_hi - 0.35) * 780.0 * mtn_mask
    elev_known_src[land_src] = np.clip(land_elev[land_src], 12.0, 4850.0)

    # Tamuk'un 3 ana volkan zirvesine gerçek 3B krater çanağı oy
    for band_mask, r_rim in [
        ((owner_src == tam_idx) & land_src & (yy_s < 260.0), 5.5),
        ((owner_src == tam_idx) & land_src & (yy_s >= 260.0) & (yy_s <= 460.0), 6.5),
        ((owner_src == tam_idx) & land_src & (yy_s > 460.0), 5.5),
    ]:
        if np.any(band_mask):
            peak_flat = int(np.argmax(np.where(band_mask, elev_known_src, -1.0)))
            py_c, px_c = divmod(peak_flat, NH_SRC)
            dr = np.hypot(xx_s - px_c, yy_s - py_c)
            rim_bump = 190.0 * np.exp(-((dr - r_rim * 0.72) / (r_rim * 0.32)) ** 2)
            pit_cut = 540.0 * np.exp(-((dr / (r_rim * 0.48)) ** 2))
            apply_c = band_mask & (dr < r_rim * 1.6)
            elev_known_src[apply_c] = np.clip(elev_known_src[apply_c] + rim_bump[apply_c] - pit_cut[apply_c], 40.0, 4850.0)

    # Orman yoğunluğu (Tamuk kıyısı Utku'nun 7 Aralık kararı gereği 0!)
    dk_s = blur_f32(dkgreen_src * land_src, 2.2)
    gr_s = blur_f32(green_src * land_src * (1.0 - dkgreen_src), 3.0)
    forest_src = np.clip(dk_s * 1.15 + gr_s * 0.25, 0.0, 1.0)
    forest_src *= np.clip(land_blur_mid * 1.1 - 0.1, 0.0, 1.0)
    forest_src *= np.clip((3800.0 - elev_known_src) / 1400.0, 0.0, 1.0)
    forest_src[owner_src == tam_idx] = 0.0
    forest_src[~land_src] = 0.0

    # Sığ kıta şelfi maskesi (r=508 kaynak dairesel kesimini organikleştir ve kuzey şelfini sönümle)
    r_src = np.hypot(xx_s - 512.0, yy_s - 512.0)
    north_weight = np.clip((185.0 - yy_s) / 125.0, 0.0, 1.0)
    disc_rim_mask = np.maximum(
        np.clip((r_src - 438.0) / 60.0, 0.0, 1.0) * north_weight,
        np.clip((r_src - 476.0) / 30.0, 0.0, 1.0),
    )
    shallow_clean = shallow_src * (1.0 - np.clip(disc_rim_mask * 1.25, 0.0, 1.0))
    shelf_src = np.clip(np.maximum(shallow_clean * 0.65, blur_f32(land_src.astype(np.float32), 7.5) * (1.0 - disc_rim_mask)) * (~land_src), 0.0, 1.0)

    # ── Küresel 1024 x 512 eşdikdörtgen ızgaraya ÇİFT DOĞRUSAL örnekle (basamaksız kıyı) ──
    ii, jj = np.mgrid[0:H, 0:W].astype(np.float32)
    lat = 90.0 - (ii + 0.5) * (180.0 / H)
    lon = -180.0 + (jj + 0.5) * (360.0 / W)

    gx_f = LON_ORIGIN_GX + lon / LON_SCALE
    gy_f = LAT_ORIGIN_GY + (LAT_ORIGIN_DEG - lat) / LAT_SCALE
    gx_i = np.rint(gx_f).astype(np.int32)
    gy_i = np.rint(gy_f).astype(np.int32)
    in_bounds = (gx_f >= 0.0) & (gx_f < NH_SRC - 1.0) & (gy_f >= 0.0) & (gy_f < NH_SRC - 1.0)
    gx_c = np.clip(gx_i, 0, NH_SRC - 1)
    gy_c = np.clip(gy_i, 0, NH_SRC - 1)

    # Bilinear örnekleme yardımcı işlevi (1024x1024 kaynaktan pürüzsüz geçiş)
    gx0 = np.clip(np.floor(gx_f).astype(np.int32), 0, NH_SRC - 2)
    gy0 = np.clip(np.floor(gy_f).astype(np.int32), 0, NH_SRC - 2)
    fx = np.clip(gx_f - gx0, 0.0, 1.0)
    fy = np.clip(gy_f - gy0, 0.0, 1.0)

    def bilerp_src(arr: np.ndarray) -> np.ndarray:
        v00 = arr[gy0, gx0]
        v10 = arr[gy0, gx0 + 1]
        v01 = arr[gy0 + 1, gx0]
        v11 = arr[gy0 + 1, gx0 + 1]
        return (v00 * (1.0 - fx) + v10 * fx) * (1.0 - fy) + (v01 * (1.0 - fx) + v11 * fx) * fy

    # Sürekli kıyı işareti: kara = +1 -> deniz = -1 arası yumuşatılmış geçiş (z=0 kesişimi pürüzsüz olur)
    land_signed = np.where(land_src, 1.0, -1.0).astype(np.float32)
    land_signed_blur = blur_f32(land_signed, 1.45)
    # Kaynak plaka r=508 dairesel kenarına denk gelen K1 kuzey kıyısını organik fiyort/yarımadalarla aç
    north_fjord = fbm_grid(NH_SRC, NH_SRC, seed=911, octaves=[(22.0, 1.0), (9.0, 0.65), (3.4, 0.42)])
    rim_hard = np.clip((r_src - 486.0) / 18.0, 0.0, 1.0) * 1.85
    rim_organic = (disc_rim_mask ** 1.10) * np.clip(1.45 - 0.90 * north_fjord, 0.35, 2.35)
    land_signed_blur = np.clip(land_signed_blur - (rim_hard + rim_organic), -1.0, 1.0)
    known_land_f = np.where(in_bounds, bilerp_src(land_signed_blur), -1.0)
    known_land_f = blur_f32(known_land_f, 1.35, wrap_x=True)
    known_land = known_land_f > 0.0
    known_owner_code = np.where(known_land, owner_src[gy_c, gx_c] + 1, 0).astype(np.uint8)
    known_elev = np.where(in_bounds, bilerp_src(elev_known_src), 0.0)
    known_forest = np.where(known_land, np.clip(bilerp_src(forest_src), 0.0, 1.0), 0.0)
    known_shelf = np.where(in_bounds, np.clip(bilerp_src(shelf_src), 0.0, 1.0), 0.0)

    # Bilinen topraklar içinde kar çizgisi (enleme göre yumuşatılmış gerçekçi kot)
    snow_line_m = 4600.0 - np.clip(np.abs(lat) - 10.0, 0.0, 52.0) * 66.0
    known_snow = np.where(known_land, np.clip((known_elev - snow_line_m) / 720.0, 0.0, 1.0), 0.0)

    # ── Güney yarımküre arka okyanusunda sefer güzergâhlarının tamamen dışında, hikâye ölçeğinde "Bilinmeyen Topraklar" ──
    # Alazken–Tamuk kuzey/tropikal deniz rotası (lat > -20°G) %100 açık okyanus kalır.
    unk_noise_a = fbm_grid(H, W, seed=204, octaves=[(36.0 * SCALE_HW, 1.0), (16.0 * SCALE_HW, 0.55), (6.0 * SCALE_HW, 0.28)], wrap_x=True)
    unk_noise_b = fbm_grid(H, W, seed=209, octaves=[(24.0 * SCALE_HW, 1.0), (8.0 * SCALE_HW, 0.45)], wrap_x=True)
    unk_noise_c = fbm_grid(H, W, seed=217, octaves=[(12.0 * SCALE_HW, 1.0), (4.5 * SCALE_HW, 0.55)], wrap_x=True)
    back_mask = (np.abs(lon) > 80.0) & (lat < -20.0) & (lat > -71.0)
    lon_fade_unk = np.clip((np.abs(lon) - 80.0) / 14.0, 0.0, 1.0)
    lat_fade_unk = np.clip((-20.0 - lat) / 8.0, 0.0, 1.0) * np.clip((lat + 71.0) / 6.0, 0.0, 1.0)
    unk_envelope = lon_fade_unk * lat_fade_unk
    dlon1 = ((lon - 154.0 + 180.0) % 360.0) - 180.0
    dlon2 = ((lon - 114.0 + 180.0) % 360.0) - 180.0
    dlon3 = ((lon + 122.0 + 180.0) % 360.0) - 180.0
    lobe1 = np.exp(-((dlon1 / 48.0) ** 2 + ((lat + 44.0) / 21.0) ** 2))
    lobe2 = np.exp(-((dlon2 / 30.0) ** 2 + ((lat + 50.0) / 17.0) ** 2))
    lobe3 = np.exp(-((dlon3 / 34.0) ** 2 + ((lat + 46.0) / 18.0) ** 2))
    unk_raw = np.maximum(np.maximum(lobe1, lobe2), lobe3) + 0.28 * unk_noise_a + 0.14 * unk_noise_b
    unk_field = unk_raw * unk_envelope
    unk_land = back_mask & (unk_field > 0.46)
    unk_ridge = 1.0 - np.abs(np.tanh((unk_noise_b * 0.65 + unk_noise_c * 0.55) * 1.4))
    unk_elev = np.where(
        unk_land,
        np.clip(
            (unk_field - 0.46) * 3600.0
            + 95.0
            + 260.0 * unk_noise_c
            + 980.0 * unk_ridge * np.clip((unk_field - 0.50) * 2.8, 0.0, 1.0),
            25.0,
            3450.0,
        ),
        0.0,
    )
    south_tree_fade = np.clip((lat + 64.0) / 11.0, 0.0, 1.0)
    unk_forest = np.where(
        unk_land,
        np.clip((0.55 + 0.45 * unk_noise_a) * south_tree_fade * np.clip((2100.0 - unk_elev) / 1100.0, 0.0, 1.0), 0.0, 0.72),
        0.0,
    )

    # ── Kutup Buzları (organik çok oktavlı deniz buzu kenarı) ──
    polar_noise = fbm_grid(
        H, W, seed=303,
        octaves=[(26.0 * SCALE_HW, 1.0), (11.0 * SCALE_HW, 0.55), (4.5 * SCALE_HW, 0.30), (2.0 * SCALE_HW, 0.18)],
        wrap_x=True,
    )
    polar_edge = 79.0 + 3.0 * polar_noise
    polar_delta = np.abs(lat) - polar_edge
    polar_ice = (polar_delta > 0.0) & (~known_land)
    polar_elev = np.where(polar_ice, np.clip(35.0 + 110.0 * np.clip(polar_delta / 9.0, 0.0, 1.0), 25.0, 150.0), 0.0)

    # ── Deniz Tabanı (kıyı çizgisi yakınında sürekli geçiş ki z=0 konturu piksel basamağı yapmasın) ──
    all_land = known_land | unk_land
    shelf_all = np.clip(np.maximum(known_shelf, blur_f32(all_land.astype(np.float32), 4.0 * SCALE_HW, wrap_x=True)) * (~all_land) * (~polar_ice), 0.0, 1.0)
    sea_noise = fbm_grid(H, W, seed=401, octaves=[(26.0 * SCALE_HW, 1.0), (9.0 * SCALE_HW, 0.4)], wrap_x=True)
    sea_depth = -(3950.0 + 420.0 * sea_noise)
    # Kıyıdan açık denize şelf geçişi (-15 m .. -4000 m)
    sea_depth = sea_depth * (1.0 - shelf_all * 0.96) - 18.0 * shelf_all
    # Arka okyanus ortası organik kıvrımlı sırt (-2500 m civarı)
    lat_fade = np.clip((72.0 - np.abs(lat)) / 20.0, 0.0, 1.0)
    ridge_wiggle = 12.0 * np.sin(np.radians(lat * 2.2)) + 6.0 * sea_noise
    ridge = np.exp(-((np.abs(lon) - (90.0 + ridge_wiggle)) / 13.0) ** 2) * lat_fade
    sea_depth = sea_depth + 1400.0 * ridge * (~all_land)
    # Tamuk doğusunda derin hendek (-7.9 km)
    trench = np.exp(-(((lon - 69.5) / 8.5) ** 2 + ((lat - 26.0) / 22.0) ** 2)) * (~all_land)
    sea_depth = sea_depth - 4200.0 * trench

    # Sürekli kıyı rampası: deniz (-38..-4000 m) ve kara (+5..+4500 m) z=0 çevresinde simetrik eğimle buluşur (piksel basamağı yok)
    all_land_blur_tight = blur_f32(all_land.astype(np.float32), 2.2, wrap_x=True)
    all_land_blur_wide = blur_f32(all_land.astype(np.float32), 6.5, wrap_x=True)
    sea_shallow_env = np.clip(all_land_blur_wide * 1.45, 0.0, 1.0)
    smooth_sea = sea_depth * ((1.0 - sea_shallow_env) ** 1.35) + (-38.0) * (1.0 - ((1.0 - sea_shallow_env) ** 1.35))
    inland_ramp = np.clip((all_land_blur_tight - 0.45) / 0.50, 0.0, 1.0)
    known_elev_soft = np.maximum(known_elev, 14.0) * (0.18 + 0.82 * inland_ramp)
    unk_elev_soft = np.maximum(unk_elev, 18.0) * (0.20 + 0.80 * inland_ramp)

    coast_blend = np.clip(0.5 + 0.65 * known_land_f, 0.0, 1.0)
    unk_delta = (unk_field - 0.46)
    unk_blend = np.where(back_mask, np.clip(0.5 + unk_delta * 10.0, 0.0, 1.0), 0.0)
    polar_blend = np.where(~known_land, np.clip(0.5 + polar_delta * 0.45, 0.0, 1.0), 0.0)

    # ── Birleştirme ──
    region = np.zeros((H, W), dtype=np.uint8)
    region[in_bounds & (known_land_f > -0.35)] = owner_src[gy_c, gx_c][in_bounds & (known_land_f > -0.35)] + 1
    region[back_mask & (unk_delta > -0.05)] = 8
    region[polar_ice] = 9

    elev = smooth_sea.copy()
    elev = np.where(in_bounds, smooth_sea * (1.0 - coast_blend) + known_elev_soft * coast_blend, elev)
    elev = np.where(back_mask & (unk_blend > 0.01), elev * (1.0 - unk_blend) + unk_elev_soft * unk_blend, elev)
    elev = np.where((~known_land) & (polar_blend > 0.01), elev * (1.0 - polar_blend) + polar_elev * polar_blend, elev)
    # Kıyı kuşağında (|elev| < 180 m) ekstra 1.25 px yumuşatma ile tam pürüzsüz z=0 eğrisi
    elev_soft = blur_f32(elev, 1.25, wrap_x=True)
    coast_collar = np.exp(-((elev / 160.0) ** 2))
    elev = elev * (1.0 - 0.72 * coast_collar) + elev_soft * (0.72 * coast_collar)

    # ── v0.5 nehir ağı: betik/hidroloji_v05.py zincirleri (Priority-Flood + rastgele tek alıcı, Strahler) küreye çizilir ──
    # Eski D8 (72 tur çukur doldurma + 220 tur birikim) kaldırıldı: nehirler artık v0.5 hidrolojisinden gelir.
    from PIL import ImageDraw
    zinc = json.loads((SRC_ROOT / "v05" / "nehir_zincirleri_v05.json").read_text(encoding="utf-8"))["segments"]
    rim = Image.new("L", (W, H), 0)
    dr_ = ImageDraw.Draw(rim)
    def to_px(gx, gy):
        lo = (gx - 0.5 - LON_ORIGIN_GX) * LON_SCALE
        la = LAT_ORIGIN_DEG - (gy - 0.5 - LAT_ORIGIN_GY) * LAT_SCALE
        return (lo + 180.0) * W / 360.0 - 0.5, (90.0 - la) * H / 180.0 - 0.5
    for sg in sorted(zinc, key=lambda q: q["area_cells"]):
        val = float(np.clip((np.log(max(sg["area_cells"], 1.0)) - np.log(150.0)) / (np.log(60000.0) - np.log(150.0)), 0.0, 1.0)) * 0.78 + 0.22
        wpx = 1 if val < 0.62 else (2 if val < 0.9 else 3)
        pp = [to_px(q[0], q[1]) for q in sg["pts"]]
        dr_.line(pp, fill=int(round(val * 255)), width=wpx, joint="curve")
    flow_grid = np.asarray(rim, dtype=np.float32) / 255.0
    river_raw = flow_grid * all_land
    r_left = np.roll(river_raw, 1, axis=1)
    r_right = np.roll(river_raw, -1, axis=1)
    r_up = np.pad(river_raw[:-1, :], ((1, 0), (0, 0)), mode="edge")
    r_down = np.pad(river_raw[1:, :], ((0, 1), (0, 0)), mode="edge")
    river_bridge = np.maximum(river_raw, 0.72 * np.maximum(np.maximum(r_left, r_right), np.maximum(r_up, r_down))) * all_land
    valley_shape = np.clip(blur_f32(river_bridge, 1.15, wrap_x=True) * 1.25, 0.0, 1.0) * all_land
    river_vis = np.clip(blur_f32(river_bridge, 0.85, wrap_x=True) * 1.15, 0.0, 1.0) * all_land
    # V biçimli nehir vadisi kaz (dağ eteği ve ovada 40..250 m arası oyma)
    carve_depth = np.clip(40.0 + 210.0 * river_vis, 0.0, 250.0) * valley_shape
    elev = np.where(all_land, np.maximum(2.0, elev - carve_depth), elev)

    elev_i16 = np.rint(np.clip(elev, -10000.0, 6000.0)).astype("<i2")

    # Tarım toprağı kuralı: delta, taşkın ovası ve verimli düz ovalar ağaçsız (orman yalnız yamaç/dağ/vahşi kırsal)
    gy_e, gx_e = np.gradient(elev.astype(np.float32))
    slope_m = np.hypot(gx_e, gy_e)
    flood_wide = np.clip(blur_f32(river_bridge, 5.2 * SCALE_HW, wrap_x=True) * 3.0, 0.0, 1.0)
    low_basin = np.clip((480.0 - elev) / 360.0, 0.0, 1.0)
    flat_plain = np.clip((190.0 - slope_m) / 145.0, 0.0, 1.0)
    flat_fertile_plain = np.clip((340.0 - elev) / 220.0, 0.0, 1.0) * np.clip((150.0 - slope_m) / 110.0, 0.0, 1.0) * (region != 8) * (region != 9)
    delta_umayri = (region == 3) & (((elev < 280.0) & (blur_f32(river_bridge, 5.5 * SCALE_HW, wrap_x=True) > 0.035)) | ((elev < 420.0) & (slope_m < 140.0)))
    fertile_clear = np.clip(np.maximum(np.maximum(river_vis * 1.60, flood_wide * (0.45 + 0.55 * low_basin * flat_plain)), flat_fertile_plain), 0.0, 1.0)
    fertile_clear = np.where(delta_umayri, np.maximum(fertile_clear, 0.95), fertile_clear)
    forest_raw = np.maximum(known_forest, unk_forest) * (1.0 - fertile_clear)
    forest_raw[fertile_clear > 0.40] = 0.0
    forest_raw[region == 2] = 0.0
    forest_u8 = np.rint(np.clip(forest_raw, 0.0, 1.0) * 255.0).astype(np.uint8)
    fertile_cleared_pct = 100.0 * float(np.sum(all_land & (fertile_clear > 0.40)) / max(1, np.sum(all_land)))
    shallow_u8 = np.rint(np.clip(shelf_all, 0.0, 1.0) * 255.0).astype(np.uint8)
    snow_u8 = np.rint(np.clip(np.where(polar_blend > 0.02, np.maximum(known_snow, polar_blend), known_snow) * (1.0 - river_vis * 0.65), 0.0, 1.0) * 255.0).astype(np.uint8)
    river_u8 = np.rint(np.clip(np.maximum(river_vis, valley_shape * 0.55), 0.0, 1.0) * 255.0).astype(np.uint8)
    # Delta/iç kanal (2026-12-19, Utku: "delta doesnt work like the other parts of the river"): çoğu kara ile çevrili
    # sığ deniz hücreleri nehir dokusuna yazılır; gölgelendirici bunları nehir rengiyle boyar (deniz tabanı grisi yerine)
    land_frac = blur_f32(all_land.astype(np.float32), 2.5 * SCALE_HW, wrap_x=True)
    chan = (~all_land) & (elev > -90.0)
    chan_t = np.where(chan, np.clip((land_frac - 0.42) / 0.20, 0.0, 1.0) * np.clip((90.0 + elev) / 40.0, 0.0, 1.0), 0.0)
    river_u8 = np.maximum(river_u8, np.rint(chan_t * 255.0).astype(np.uint8))
    print(f"delta/iç kanal hücresi: {int((chan_t > 0.3).sum())}")

    meta_rgba = np.stack([region, forest_u8, shallow_u8, snow_u8], axis=-1).astype(np.uint8)

    elev_i16.tofile(OUT_DATA / "planet_elev.i16")
    meta_rgba.tofile(OUT_DATA / "planet_meta.u8")
    river_u8.tofile(OUT_DATA / "planet_river.u8")

    # Ülke merkezleri (gerçek küre lat/lon)
    countries_out = []
    for k in keys:
        u_c, v_c = ulkeler[k]["center"]
        gx_c0, gy_c0 = uv_to_grid(u_c, v_c)
        c_lat = LAT_ORIGIN_DEG - (gy_c0 - LAT_ORIGIN_GY) * LAT_SCALE
        c_lon = (gx_c0 - LON_ORIGIN_GX) * LON_SCALE
        cm = COUNTRY_META[k]
        countries_out.append({
            "id": k,
            "code": cm["code"],
            "name": cm["name"],
            "people": cm["people"],
            "energy": cm["energy"],
            "color": cm["color"],
            "zoomDist": cm["zoomDist"],
            "centerLat": round(float(c_lat), 2),
            "centerLon": round(float(c_lon), 2),
            "targetInstalled": int(ulkeler[k]["installed"]),
            "targetAlive": int(ulkeler[k]["alive"]),
            "stats": ulkeler[k]["stats"],
        })

    world_meta = {
        "schema": "weavers-world-g0",
        "radiusKm": RADIUS_KM,
        "width": W,
        "height": H,
        "elevMinM": -10000,
        "elevMaxM": 6000,
        "hasRivers": True,
        "countries": countries_out,
        "unknownRegions": [
            {"id": "unk_main", "name": "BİLİNMEYEN TOPRAKLAR", "lat": -43.0, "lon": 148.0},
            {"id": "unk_west", "name": "BİLİNMEYEN TOPRAKLAR", "lat": -45.0, "lon": -122.0},
        ],
    }
    (OUT_DATA / "world_meta.json").write_text(json.dumps(world_meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # ── Görsel doğrulama ön izlemesi ──
    rgb = np.zeros((H, W, 3), dtype=np.uint8)
    # Deniz
    sea_t = np.clip((-elev) / 6000.0, 0.0, 1.0)
    rgb[~all_land, 0] = np.clip(24 + 34 * (1.0 - sea_t[~all_land]), 0, 255).astype(np.uint8)
    rgb[~all_land, 1] = np.clip(48 + 75 * (1.0 - sea_t[~all_land]), 0, 255).astype(np.uint8)
    rgb[~all_land, 2] = np.clip(78 + 70 * (1.0 - sea_t[~all_land]), 0, 255).astype(np.uint8)
    # Sığlık turkuaz
    sh_f = shallow_u8.astype(np.float32) / 255.0
    rgb[..., 0] = np.clip(rgb[..., 0] * (1.0 - 0.5 * sh_f) + 65 * 0.5 * sh_f, 0, 255).astype(np.uint8)
    rgb[..., 1] = np.clip(rgb[..., 1] * (1.0 - 0.5 * sh_f) + 158 * 0.5 * sh_f, 0, 255).astype(np.uint8)
    rgb[..., 2] = np.clip(rgb[..., 2] * (1.0 - 0.5 * sh_f) + 165 * 0.5 * sh_f, 0, 255).astype(np.uint8)
    # Kara (ülke/kot + orman + kar)
    land_t = np.clip(elev / 4000.0, 0.0, 1.0)
    rgb[all_land, 0] = np.clip(148 + 52 * land_t[all_land], 0, 255).astype(np.uint8)
    rgb[all_land, 1] = np.clip(142 + 44 * land_t[all_land], 0, 255).astype(np.uint8)
    rgb[all_land, 2] = np.clip(116 + 48 * land_t[all_land], 0, 255).astype(np.uint8)
    # Orman yeşili
    ff = (forest_u8.astype(np.float32) / 255.0) * all_land
    rgb[..., 0] = np.clip(rgb[..., 0] * (1.0 - 0.65 * ff) + 52 * 0.65 * ff, 0, 255).astype(np.uint8)
    rgb[..., 1] = np.clip(rgb[..., 1] * (1.0 - 0.65 * ff) + 86 * 0.65 * ff, 0, 255).astype(np.uint8)
    rgb[..., 2] = np.clip(rgb[..., 2] * (1.0 - 0.65 * ff) + 54 * 0.65 * ff, 0, 255).astype(np.uint8)
    # Nehir damarları
    rv_f = (river_raw * all_land)
    rgb[..., 0] = np.clip(rgb[..., 0] * (1.0 - 0.85 * rv_f) + 52 * 0.85 * rv_f, 0, 255).astype(np.uint8)
    rgb[..., 1] = np.clip(rgb[..., 1] * (1.0 - 0.85 * rv_f) + 128 * 0.85 * rv_f, 0, 255).astype(np.uint8)
    rgb[..., 2] = np.clip(rgb[..., 2] * (1.0 - 0.85 * rv_f) + 168 * 0.85 * rv_f, 0, 255).astype(np.uint8)
    # Kar & kutup buzu
    sf = snow_u8.astype(np.float32) / 255.0
    rgb[..., 0] = np.clip(rgb[..., 0] * (1.0 - sf) + 236 * sf, 0, 255).astype(np.uint8)
    rgb[..., 1] = np.clip(rgb[..., 1] * (1.0 - sf) + 240 * sf, 0, 255).astype(np.uint8)
    rgb[..., 2] = np.clip(rgb[..., 2] * (1.0 - sf) + 245 * sf, 0, 255).astype(np.uint8)

    Image.fromarray(rgb, mode="RGB").resize((1024, 512), Image.Resampling.BILINEAR).save(Path(__file__).resolve().parent / "onizleme_g0.png")

    w_cos = np.cos(np.radians(lat))
    known_pct = 100.0 * float(np.sum(known_land * w_cos) / np.sum(w_cos))
    all_land_pct = 100.0 * float(np.sum(all_land * w_cos) / np.sum(w_cos))
    polar_pct = 100.0 * float(np.sum(polar_ice * w_cos) / np.sum(w_cos))
    flat_land_ratio = float(np.mean((elev[known_land] < 25.0)))
    river_pct = 100.0 * float(np.sum(river_raw > 0.2) / max(1, np.sum(all_land)))
    print(f"G0 build OK: {W}x{H} | elev [{int(elev_i16.min())}m, {int(elev_i16.max())}m] | kara(bilinen)={known_pct:.1f}% toplam_kara={all_land_pct:.1f}% (+kutup {polar_pct:.1f}%) | nehir={river_pct:.1f}% | fertile_cleared={fertile_cleared_pct:.1f}% | Tamuk forest={(forest_u8[region==2]>0).sum()} | flat<25m={flat_land_ratio:.3f}")
    for c in countries_out:
        print(f"  {c['name']:10s} lat={c['centerLat']:6.2f} lon={c['centerLon']:6.2f} target={c['targetAlive']}/{c['targetInstalled']}")


if __name__ == "__main__":
    build()
