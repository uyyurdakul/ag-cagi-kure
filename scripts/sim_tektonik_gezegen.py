"""Ağ Çağı · Saf Tektonik, Mevsimsel İklim ve Havza Hidrolojisi Üreticisi.

Yalnızca `numpy` + Python standart kütüphanesi kullanır (haricî bağımlılık / scipy yok).
Tek bir ana süperkıtadan (T = 0 My) başlayarak gerçek levha hareketi, çarpışma,
dalma-batma hendekleri ve volkan yayları, okyanus ortası sırtlar, rüzgâr-yağış gölgesi
(orografik iklim) ve Priority-Flood + D8 havza akarsuları üretir.

Çıktılar (`public/data/tectonic/`):
  - elev.i16.gz, meta.u8.gz, river.u8.gz, diag.u8.gz
  - world_tectonic.json
"""
import argparse
import gzip
import heapq
import json
import math
import time
from collections import deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "public" / "data" / "tectonic"


# ---------------------------------------------------------------------------
# Küresel yardımcı matematik ve 3B değer gürültüsü (yalnız numpy)
# ---------------------------------------------------------------------------

def sphere_grid(w: int, h: int):
    lon = (np.arange(w, dtype=np.float32) + 0.5) / w * (2.0 * math.pi) - math.pi
    lat = 0.5 * math.pi - (np.arange(h, dtype=np.float32) + 0.5) / h * math.pi
    cl = np.cos(lat)[:, None]
    sl = np.sin(lat)[:, None]
    slon = np.sin(lon)[None, :]
    clon = np.cos(lon)[None, :]
    px = (cl * slon).astype(np.float32)
    py = np.broadcast_to(sl, (h, w)).astype(np.float32)
    pz = (cl * clon).astype(np.float32)
    return px, py, pz, lat, lon


def _hash3(ix, iy, iz, seed: int):
    n = (
        ix * np.int64(374761393)
        + iy * np.int64(668265263)
        + iz * np.int64(1442695041)
        + np.int64(seed * 2654435761)
    )
    n = (n ^ (n >> 13)) * np.int64(1274126177)
    n = (n ^ (n >> 16)) & np.int64(0x7FFFFFFF)
    return n.astype(np.float32) / np.float32(0x7FFFFFFF)


def vnoise3(px, py, pz, freq: float, seed: int):
    x = px * np.float32(freq) + np.float32(13.7 * ((seed % 17) + 1))
    y = py * np.float32(freq) + np.float32(29.3 * ((seed % 11) + 1))
    z = pz * np.float32(freq) + np.float32(41.1 * ((seed % 13) + 1))
    ix = np.floor(x).astype(np.int64)
    iy = np.floor(y).astype(np.int64)
    iz = np.floor(z).astype(np.int64)
    fx = x - ix
    fy = y - iy
    fz = z - iz
    ux = fx * fx * (3.0 - 2.0 * fx)
    uy = fy * fy * (3.0 - 2.0 * fy)
    uz = fz * fz * (3.0 - 2.0 * fz)

    c000 = _hash3(ix, iy, iz, seed)
    c100 = _hash3(ix + 1, iy, iz, seed)
    c010 = _hash3(ix, iy + 1, iz, seed)
    c110 = _hash3(ix + 1, iy + 1, iz, seed)
    c001 = _hash3(ix, iy, iz + 1, seed)
    c101 = _hash3(ix + 1, iy, iz + 1, seed)
    c011 = _hash3(ix, iy + 1, iz + 1, seed)
    c111 = _hash3(ix + 1, iy + 1, iz + 1, seed)

    x00 = c000 + (c100 - c000) * ux
    x10 = c010 + (c110 - c010) * ux
    x01 = c001 + (c101 - c001) * ux
    x11 = c011 + (c111 - c011) * ux
    y0 = x00 + (x10 - x00) * uy
    y1 = x01 + (x11 - x01) * uy
    return y0 + (y1 - y0) * uz


def fbm3(px, py, pz, base_freq: float, octaves: int, seed: int):
    val = np.zeros_like(px, dtype=np.float32)
    amp = 0.5
    norm = 0.0
    freq = base_freq
    for o in range(octaves):
        val += vnoise3(px, py, pz, freq, seed + o * 97) * amp
        norm += amp
        amp *= 0.5
        freq *= 2.07
    return val / norm


def ridged3(px, py, pz, base_freq: float, octaves: int, seed: int):
    val = np.zeros_like(px, dtype=np.float32)
    amp = 0.55
    weight = np.ones_like(px, dtype=np.float32)
    norm = 0.0
    freq = base_freq
    for o in range(octaves):
        n = vnoise3(px, py, pz, freq, seed + o * 131)
        # Yumuşatılmış |2n-1| — sert büküm çizgisi olmadan keskin sırt
        t = 2.0 * n - 1.0
        r = 1.0 - np.sqrt(t * t + 0.004)
        r = r * r
        val += r * weight * amp
        weight = np.clip(r * 1.4, 0.25, 1.0)
        norm += amp
        amp *= 0.48
        freq *= 2.13
    return val / norm


def smoothstep(e0: float, e1: float, x):
    denom = e1 - e0
    if abs(denom) < 1e-6:
        denom = 1e-6 if denom >= 0.0 else -1e-6
    t = np.clip((x - e0) / denom, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def area_down(arr: np.ndarray, out_h: int, out_w: int):
    """Alan ortalamalı alt-örnekleme; oran tam sayı değilse (4320->1024) önce kutu ortalaması, sonra bilinear."""
    sh, sw = arr.shape
    k = max(1, min(sh // out_h, sw // out_w))
    while k > 1 and (sh % k or sw % k):
        k -= 1
    a = arr.reshape(sh // k, k, sw // k, k).mean(axis=(1, 3)) if k > 1 else arr
    return bilinear_upsample(a.astype(np.float32), out_h, out_w)


def bilinear_upsample(arr: np.ndarray, out_h: int, out_w: int, wrap_x: bool = True):
    in_h, in_w = arr.shape
    if in_h == out_h and in_w == out_w:
        return arr.astype(np.float32, copy=False)
    gx = (np.arange(out_w, dtype=np.float32) + 0.5) * (in_w / out_w) - 0.5
    gy = (np.arange(out_h, dtype=np.float32) + 0.5) * (in_h / out_h) - 0.5
    x0 = np.floor(gx).astype(np.int32)
    y0 = np.floor(gy).astype(np.int32)
    fx = (gx - x0)[None, :]
    fy = (gy - y0)[:, None]
    if wrap_x:
        x0 = x0 % in_w
        x1 = (x0 + 1) % in_w
    else:
        x0 = np.clip(x0, 0, in_w - 1)
        x1 = np.clip(x0 + 1, 0, in_w - 1)
    y0 = np.clip(y0, 0, in_h - 1)
    y1 = np.clip(y0 + 1, 0, in_h - 1)
    z00 = arr[y0[:, None], x0[None, :]]
    z10 = arr[y0[:, None], x1[None, :]]
    z01 = arr[y1[:, None], x0[None, :]]
    z11 = arr[y1[:, None], x1[None, :]]
    return ((z00 * (1.0 - fx) + z10 * fx) * (1.0 - fy) + (z01 * (1.0 - fx) + z11 * fx) * fy).astype(np.float32)


def smooth_sphere_box(arr: np.ndarray, passes: int = 2):
    out = arr.astype(np.float32, copy=True)
    for _ in range(passes):
        lr = np.roll(out, 1, axis=1) + np.roll(out, -1, axis=1)
        up = np.vstack([out[0:1, :], out[:-1, :]])
        dn = np.vstack([out[1:, :], out[-1:, :]])
        out = 0.5 * out + 0.125 * (lr + up + dn)
    return out


def rot_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    k = axis / max(1e-9, float(np.linalg.norm(axis)))
    c = math.cos(angle)
    s = math.sin(angle)
    kx, ky, kz = float(k[0]), float(k[1]), float(k[2])
    return np.array([
        [c + kx * kx * (1 - c), kx * ky * (1 - c) - kz * s, kx * kz * (1 - c) + ky * s],
        [ky * kx * (1 - c) + kz * s, c + ky * ky * (1 - c), ky * kz * (1 - c) - kx * s],
        [kz * kx * (1 - c) - ky * s, kz * ky * (1 - c) + kx * s, c + kz * kz * (1 - c)],
    ], dtype=np.float32)


def rotate_vec_grid(px, py, pz, R: np.ndarray):
    rx = R[0, 0] * px + R[0, 1] * py + R[0, 2] * pz
    ry = R[1, 0] * px + R[1, 1] * py + R[1, 2] * pz
    rz = R[2, 0] * px + R[2, 1] * py + R[2, 2] * pz
    return rx, ry, rz


def largest_component_fraction(land_mask: np.ndarray) -> float:
    h, w = land_mask.shape
    total = int(land_mask.sum())
    if total == 0:
        return 0.0
    visited = np.zeros_like(land_mask, dtype=bool)
    best = 0
    for y in range(h):
        for x in range(w):
            if land_mask[y, x] and not visited[y, x]:
                q = deque([(x, y)])
                visited[y, x] = True
                cnt = 0
                while q:
                    cx, cy = q.popleft()
                    cnt += 1
                    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        nx = (cx + dx) % w
                        ny = cy + dy
                        if 0 <= ny < h and land_mask[ny, nx] and not visited[ny, nx]:
                            visited[ny, nx] = True
                            q.append((nx, ny))
                if cnt > best:
                    best = cnt
    return best / float(total)


# ---------------------------------------------------------------------------
# 1. Tek Ana Süperkıta (T=0) + Küresel Levha Kurulumu
# ---------------------------------------------------------------------------

def build_supercontinent_field(px, py, pz, rng, seed: int, center_vec: np.ndarray):
    """T=0 anında küre yüzeyinin ~%30'unu kaplayan tek, organik, dikişsiz süperkıta."""
    up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    east = np.cross(up, center_vec)
    east /= max(1e-6, float(np.linalg.norm(east)))
    north = np.cross(center_vec, east)

    lobes = [
        (center_vec, 0.96),
        (center_vec + east * 0.56 + north * 0.30, 0.66),
        (center_vec - east * 0.48 - north * 0.36, 0.68),
        (center_vec + east * 0.22 - north * 0.56, 0.56),
    ]
    base_d = np.full_like(px, -2.0, dtype=np.float32)
    for lvec, rad in lobes:
        lv = lvec / max(1e-6, float(np.linalg.norm(lvec)))
        dot = np.clip(px * lv[0] + py * lv[1] + pz * lv[2], -1.0, 1.0)
        ang = np.arccos(dot)
        base_d = np.maximum(base_d, np.float32(rad) - ang)

    coast_noise = (fbm3(px, py, pz, 2.8, 4, seed + 19) - 0.5) * 0.42
    fine_noise = (fbm3(px, py, pz, 9.2, 3, seed + 53) - 0.5) * 0.11
    return (base_d + coast_noise + fine_noise).astype(np.float32)


def init_plates(seed: int, total_plates: int):
    rng = np.random.default_rng(seed)
    n_cont = max(5, total_plates // 2)
    n_ocean = max(3, total_plates - n_cont)

    lat0 = math.radians(float(rng.uniform(4.0, 18.0)))
    lon0 = math.radians(float(rng.uniform(-14.0, 14.0)))
    c_vec = np.array([
        math.cos(lat0) * math.sin(lon0),
        math.sin(lat0),
        math.cos(lat0) * math.cos(lon0),
    ], dtype=np.float32)

    # T=0'da kaba 256x128 küre üzerinde ana kütle içi en uzak nokta örneklemesi (FPS)
    px0, py0, pz0, lat_grid, _ = sphere_grid(256, 128)
    s0 = build_supercontinent_field(px0, py0, pz0, rng, seed, c_vec)
    t0_land = s0 > 0.04
    t0_comp = largest_component_fraction(t0_land)

    cont_idx = np.argwhere(s0 > 0.12)
    if len(cont_idx) < n_cont:
        cont_idx = np.argwhere(s0 > 0.0)
    cand = cont_idx[rng.choice(len(cont_idx), size=min(len(cont_idx), 400), replace=False)]
    cand_pts = np.stack([px0[cand[:, 0], cand[:, 1]], py0[cand[:, 0], cand[:, 1]], pz0[cand[:, 0], cand[:, 1]]], axis=1)

    cont_seeds = []
    first = cand_pts[rng.integers(0, len(cand_pts))]
    cont_seeds.append(first)
    for _ in range(1, n_cont):
        dists = np.min([np.sum((cand_pts - s) ** 2, axis=1) for s in cont_seeds], axis=0)
        cont_seeds.append(cand_pts[int(np.argmax(dists))])
    cont_seeds = np.array(cont_seeds, dtype=np.float32)

    # Okyanus levha merkezleri süperkitanın dışında kürenin öbür yanına dağılır
    ocean_idx = np.argwhere(s0 < -0.18)
    ocand = ocean_idx[rng.choice(len(ocean_idx), size=min(len(ocean_idx), 600), replace=False)]
    ocand_pts = np.stack([px0[ocand[:, 0], ocand[:, 1]], py0[ocand[:, 0], ocand[:, 1]], pz0[ocand[:, 0], ocand[:, 1]]], axis=1)
    ocean_seeds = [ocand_pts[int(np.argmax(np.sum((ocand_pts + c_vec) ** 2, axis=1) * -1.0))]]
    # İlk okyanus çekirdeği süperkitanın karşısında (antipoda yakın) olsun
    ocean_seeds = [ocand_pts[int(np.argmin(ocand_pts @ c_vec))]]
    all_existing = list(cont_seeds) + ocean_seeds
    for _ in range(1, n_ocean):
        dists = np.min([np.sum((ocand_pts - s) ** 2, axis=1) for s in all_existing], axis=0)
        pick = ocand_pts[int(np.argmax(dists))]
        ocean_seeds.append(pick)
        all_existing.append(pick)
    ocean_seeds = np.array(ocean_seeds, dtype=np.float32)

    # Levhalara 3B Euler dönüş vektörleri (rad/Myr):
    # Kıtasal parçalar ana kütle merkezinden dışa açılır; 1-2 parça karşı yarımküreye sürüklenir,
    # bazıları çarpışıp sıradağ doğurur.
    up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    ceast = np.cross(up, c_vec)
    ceast /= max(1e-6, float(np.linalg.norm(ceast)))
    cnorth = np.cross(c_vec, ceast)

    # En doğu ve en batıdaki 2 parça uzağa yol alan "karşı yarımküre" adayları;
    # 1 iç parça ise komşusuna eğik yaklaşarak kıta-kıta Himalaya çarpışması üretir.
    e_proj = cont_seeds @ ceast
    far_pair = {int(np.argmax(e_proj)), int(np.argmin(e_proj))}
    conv_a = -1
    conv_b = -1
    for idx_c in range(len(cont_seeds)):
        if idx_c not in far_pair:
            conv_a = idx_c
            break
    if conv_a >= 0 and len(cont_seeds) > 1:
        dists_c = [
            float(np.sum((cont_seeds[idx_c] - cont_seeds[conv_a]) ** 2)) if idx_c != conv_a else 9e9
            for idx_c in range(len(cont_seeds))
        ]
        conv_b = int(np.argmin(dists_c))
    plates = []

    for i, s in enumerate(cont_seeds):
        if i == conv_a and conv_b >= 0:
            # Komşusuna doğru yakınsayan kıtasal plaka (Himalaya keneti)
            toward_b = cont_seeds[conv_b] - s * float(np.dot(cont_seeds[conv_b], s))
            if np.linalg.norm(toward_b) < 1e-4:
                toward_b = ceast
            out_dir = toward_b / float(np.linalg.norm(toward_b))
            pole = np.cross(s, out_dir)
            pole += c_vec * float(rng.uniform(-0.18, 0.18))
            pole /= max(1e-6, float(np.linalg.norm(pole)))
            omega = float(rng.uniform(0.0055, 0.0085))
        else:
            out_dir = s - c_vec * float(np.dot(s, c_vec))
            if np.linalg.norm(out_dir) < 1e-4:
                out_dir = ceast
            out_dir /= float(np.linalg.norm(out_dir))
            pole = np.cross(s, out_dir)
            # Hafif kıvrımlı eksen (çarpışma ve kayma fayları üretmek için)
            pole += c_vec * float(rng.uniform(-0.35, 0.35))
            pole /= max(1e-6, float(np.linalg.norm(pole)))
            if i in far_pair:
                omega = float(rng.uniform(0.0095, 0.0128))
            else:
                omega = float(rng.uniform(0.0042, 0.0084))
        plates.append({
            "id": i,
            "kind": "continental",
            "seed": s.tolist(),
            "pole": pole.tolist(),
            "omega": omega,
        })

    for j, s in enumerate(ocean_seeds):
        pid = n_cont + j
        # Bazı okyanus levhaları ana kütleye doğru yakınsayıp dalma-batma hendek/volkan yayı doğurur
        toward = c_vec - s * float(np.dot(c_vec, s))
        if j % 2 == 0 and np.linalg.norm(toward) > 1e-3:
            dir_v = toward / float(np.linalg.norm(toward))
        else:
            dir_v = np.cross(s, up if abs(float(s[1])) < 0.9 else ceast)
            dir_v /= max(1e-6, float(np.linalg.norm(dir_v)))
        pole = np.cross(s, dir_v)
        pole += rng.normal(0.0, 0.25, size=3).astype(np.float32)
        pole /= max(1e-6, float(np.linalg.norm(pole)))
        omega = float(rng.uniform(0.0042, 0.0092))
        plates.append({
            "id": pid,
            "kind": "oceanic",
            "seed": s.tolist(),
            "pole": pole.tolist(),
            "omega": omega,
        })

    return {
        "seed": seed,
        "center": c_vec.tolist(),
        "n_cont": n_cont,
        "n_ocean": n_ocean,
        "t0_largest_component": round(t0_comp, 4),
        "plates": plates,
    }


def precompute_t0_fragments(setup: dict, px, py, pz):
    """512x256 veya çalışma ızgarasında T=0 süperkitasını kesintisiz parçalara ayırır."""
    h, w = px.shape
    seed = setup["seed"]
    c_vec = np.array(setup["center"], dtype=np.float32)
    rng = np.random.default_rng(seed)
    s0 = build_supercontinent_field(px, py, pz, rng, seed, c_vec)

    # Çok oktavlı dikiş bükülmesi: Voronoi düz kenarlarını doğal koy ve körfezlere kır
    wx = (
        (fbm3(px, py, pz, 4.2, 3, seed + 201) - 0.5) * 0.22
        + (fbm3(px, py, pz, 11.5, 2, seed + 241) - 0.5) * 0.085
        + (fbm3(px, py, pz, 26.0, 2, seed + 277) - 0.5) * 0.032
    )
    wy = (
        (fbm3(px, py, pz, 4.2, 3, seed + 211) - 0.5) * 0.22
        + (fbm3(px, py, pz, 11.5, 2, seed + 251) - 0.5) * 0.085
        + (fbm3(px, py, pz, 26.0, 2, seed + 281) - 0.5) * 0.032
    )
    wz = (
        (fbm3(px, py, pz, 4.2, 3, seed + 223) - 0.5) * 0.22
        + (fbm3(px, py, pz, 11.5, 2, seed + 263) - 0.5) * 0.085
        + (fbm3(px, py, pz, 26.0, 2, seed + 293) - 0.5) * 0.032
    )
    pw_len = np.sqrt((px + wx) ** 2 + (py + wy) ** 2 + (pz + wz) ** 2) + 1e-6
    pwx, pwy, pwz = (px + wx) / pw_len, (py + wy) / pw_len, (pz + wz) / pw_len

    n_cont = setup["n_cont"]
    dots = np.empty((n_cont, h, w), dtype=np.float32)
    for i in range(n_cont):
        sv = setup["plates"][i]["seed"]
        dots[i] = pwx * sv[0] + pwy * sv[1] + pwz * sv[2]

    order = np.argsort(dots, axis=0)
    best_i = order[-1]
    second_i = order[-2]
    d1 = np.take_along_axis(dots, best_i[None, :, :], axis=0)[0]
    d2 = np.take_along_axis(dots, second_i[None, :, :], axis=0)[0]
    suture_margin = np.sqrt(np.maximum(0.0, 2.0 * (1.0 - d2))) - np.sqrt(np.maximum(0.0, 2.0 * (1.0 - d1)))

    # Her kıta parçası için işaretli kıta alanı (>0 kıta içi, ~0.04 yumuşak kıta sahanlığı)
    frag_fields = np.empty((n_cont, h, w), dtype=np.float32)
    for i in range(n_cont):
        is_owner = (best_i == i)
        # Parçanın içindeki diğer süturlara olan uzaklık; dışında negatif
        margin_i = np.where(is_owner, suture_margin * 0.85, -suture_margin * 0.85 - 0.012)
        frag_fields[i] = np.minimum(s0, margin_i).astype(np.float32)

    return s0, frag_fields


# ---------------------------------------------------------------------------
# 2. Jeofiziksel Tektonik Çözücü (Cortial 2019 + Parsons-Sclater + Airy İzostazi)
# ---------------------------------------------------------------------------

def geodesic_distance_km(
    seed_mask: np.ndarray,
    seed_val: np.ndarray,
    mh: int,
    mw: int,
    max_km: float = 1600.0,
    iters: int = 22,
):
    """Küre üzerinde 8-komşu en kısa jeodezik mesafe (km) ve en yakın sınır hızı yayılımı."""
    lat_1d = 0.5 * math.pi - (np.arange(mh, dtype=np.float32) + 0.5) / mh * math.pi
    cos_lat = np.maximum(0.15, np.cos(lat_1d))[:, None]
    dy_km = np.float32(math.pi * 6371.0 / mh)
    dx_km = (float(2.0 * math.pi * 6371.0 / mw) * cos_lat).astype(np.float32)
    diag_km = np.sqrt(dx_km * dx_km + dy_km * dy_km).astype(np.float32)

    dist = np.where(seed_mask, np.float32(0.0), np.float32(max_km)).astype(np.float32)
    val = np.where(seed_mask, seed_val.astype(np.float32), np.float32(0.0)).astype(np.float32)

    shifts = (
        (0, -1, dx_km),
        (0, 1, dx_km),
        (-1, 0, dy_km),
        (1, 0, dy_km),
        (-1, -1, diag_km),
        (-1, 1, diag_km),
        (1, -1, diag_km),
        (1, 1, diag_km),
    )
    inf_row = np.full((1, mw), np.float32(max_km), dtype=np.float32)
    for _ in range(iters):
        best_d = dist
        best_v = val
        for sy, sx, step in shifts:
            d_n = np.roll(dist, -sx, axis=1)
            v_n = np.roll(val, -sx, axis=1)
            if sy == -1:
                d_n = np.vstack([inf_row, d_n[:-1, :]])
                v_n = np.vstack([v_n[0:1, :], v_n[:-1, :]])
            elif sy == 1:
                d_n = np.vstack([d_n[1:, :], inf_row])
                v_n = np.vstack([v_n[1:, :], v_n[-1:, :]])
            cand_d = d_n + step
            better = cand_d < best_d
            if np.any(better):
                best_d = np.where(better, cand_d, best_d)
                best_v = np.where(better, v_n, best_v)
        dist = best_d
        val = best_v
    return np.clip(dist, 0.0, max_km), val


def evaluate_tectonics(setup: dict, t_myr: float, out_w: int, out_h: int, sea_level_m: float):
    seed = setup["seed"]
    n_cont = setup["n_cont"]
    plates = setup["plates"]

    # T=0 parça alanlarını 512x256'da çıkar; jeodezik sınır mesafelerini de 512x256'da çöz
    mw, mh = 512, 256
    mpx, mpy, mpz, _, _ = sphere_grid(mw, mh)
    _, m_frags = precompute_t0_fragments(setup, mpx, mpy, mpz)

    # Her kıta parçasını -t_myr geri döndürüp ham işaretli kıta uzaklığını (radyan) örnekle
    r_raw = np.empty((n_cont, mh, mw), dtype=np.float32)
    w_vecs = np.zeros((n_cont, 3), dtype=np.float32)
    seeds_rot = np.zeros((n_cont, 3), dtype=np.float32)
    for i in range(n_cont):
        pl = plates[i]
        ang = -pl["omega"] * t_myr
        Rinv = rot_matrix(np.array(pl["pole"], dtype=np.float32), ang)
        Rfwd = rot_matrix(np.array(pl["pole"], dtype=np.float32), -ang)
        w_vecs[i] = np.array(pl["pole"], dtype=np.float32) * float(pl["omega"])
        seeds_rot[i] = Rfwd @ np.array(pl["seed"], dtype=np.float32)

        bx, by, bz = rotate_vec_grid(mpx, mpy, mpz, Rinv)
        blat = np.arcsin(np.clip(by, -1.0, 1.0))
        blon = np.arctan2(bx, bz)
        fu = (blon + math.pi) / (2.0 * math.pi) * mw - 0.5
        fv = (0.5 * math.pi - blat) / math.pi * mh - 0.5
        x0 = np.floor(fu).astype(np.int32) % mw
        y0 = np.clip(np.floor(fv).astype(np.int32), 0, mh - 1)
        x1 = (x0 + 1) % mw
        y1 = np.clip(y0 + 1, 0, mh - 1)
        fx = fu - np.floor(fu)
        fy = fv - np.floor(fv)
        src = m_frags[i]
        r_raw[i] = (
            (src[y0, x0] * (1.0 - fx) + src[y0, x1] * fx) * (1.0 - fy)
            + (src[y1, x0] * (1.0 - fx) + src[y1, x1] * fx) * fy
        )

    # En yüksek iki ham kıta uzaklığı: yalnızca gerçek iç içe geçme (Cortial 2019 overlap > 20 km & v_conv > 3 km/Myr)
    r_sort_idx = np.argsort(r_raw, axis=0)
    top_cont = r_sort_idx[-1]
    sec_cont = r_sort_idx[-2]
    r1 = np.take_along_axis(r_raw, top_cont[None, :, :], axis=0)[0]
    r2 = np.take_along_axis(r_raw, sec_cont[None, :, :], axis=0)[0]
    c_max = smoothstep(-0.045, 0.045, r1)

    overlap_km = np.maximum(np.float32(0.0), np.minimum(r1, r2)) * np.float32(6371.0)
    w_top = w_vecs[top_cont]
    w_sec = w_vecs[sec_cont]
    dw_x = w_top[:, :, 0] - w_sec[:, :, 0]
    dw_y = w_top[:, :, 1] - w_sec[:, :, 1]
    dw_z = w_top[:, :, 2] - w_sec[:, :, 2]
    vr_x = dw_y * mpz - dw_z * mpy
    vr_y = dw_z * mpx - dw_x * mpz
    vr_z = dw_x * mpy - dw_y * mpx
    s_top = seeds_rot[top_cont]
    s_sec = seeds_rot[sec_cont]
    dx_s = s_sec[:, :, 0] - s_top[:, :, 0]
    dy_s = s_sec[:, :, 1] - s_top[:, :, 1]
    dz_s = s_sec[:, :, 2] - s_top[:, :, 2]
    ds_len = np.sqrt(dx_s * dx_s + dy_s * dy_s + dz_s * dz_s) + 1e-6
    v_conv_km = ((vr_x * dx_s + vr_y * dy_s + vr_z * dz_s) / ds_len) * np.float32(6371.0)

    coll_active = (overlap_km > 20.0) & (v_conv_km > 3.0)
    coll_str = np.clip((overlap_km - 15.0) / 260.0, 0.0, 1.0) * smoothstep(2.0, 20.0, v_conv_km)

    # Aktif levha kimliği
    plate_id = np.empty((mh, mw), dtype=np.int32)
    n_tot = len(plates)
    ocean_dots = np.empty((n_tot - n_cont, mh, mw), dtype=np.float32)
    wx = (fbm3(mpx, mpy, mpz, 4.4, 2, seed + 307) - 0.5) * 0.09
    wy = (fbm3(mpx, mpy, mpz, 4.4, 2, seed + 313) - 0.5) * 0.09
    wz = (fbm3(mpx, mpy, mpz, 4.4, 2, seed + 317) - 0.5) * 0.09
    wlen = np.sqrt((mpx + wx) ** 2 + (mpy + wy) ** 2 + (mpz + wz) ** 2) + 1e-6
    opx, opy, opz = (mpx + wx) / wlen, (mpy + wy) / wlen, (mpz + wz) / wlen

    for j in range(n_cont, n_tot):
        pl = plates[j]
        Rfwd = rot_matrix(np.array(pl["pole"], dtype=np.float32), pl["omega"] * t_myr)
        s_rot = Rfwd @ np.array(pl["seed"], dtype=np.float32)
        ocean_dots[j - n_cont] = opx * s_rot[0] + opy * s_rot[1] + opz * s_rot[2]

    best_ocean = np.argmax(ocean_dots, axis=0) + n_cont
    is_cont_dom = r1 > -0.01
    plate_id = np.where(is_cont_dom, top_cont, best_ocean)

    # Her pikselde levha hızı v_p = omega * (pole x p)
    vx = np.zeros((mh, mw), dtype=np.float32)
    vy = np.zeros((mh, mw), dtype=np.float32)
    vz = np.zeros((mh, mw), dtype=np.float32)
    for pid, pl in enumerate(plates):
        mask = plate_id == pid
        if not np.any(mask):
            continue
        wvec = np.array(pl["pole"], dtype=np.float32) * pl["omega"]
        cx = wvec[1] * mpz[mask] - wvec[2] * mpy[mask]
        cy = wvec[2] * mpx[mask] - wvec[0] * mpz[mask]
        cz = wvec[0] * mpy[mask] - wvec[1] * mpx[mask]
        vx[mask], vy[mask], vz[mask] = cx, cy, cz

    # Sınır yakınsama (conv_km_myr > 0) ve ayrılma (< 0) akısı
    pid_e = np.roll(plate_id, -1, axis=1)
    pid_w = np.roll(plate_id, 1, axis=1)
    pid_n = np.vstack([plate_id[0:1, :], plate_id[:-1, :]])
    pid_s = np.vstack([plate_id[1:, :], plate_id[-1:, :]])

    def flux_pair(pn, ox, oy):
        diff_mask = plate_id != pn
        dvx = vx - np.roll(vx, ox, axis=1) if ox else (vx - (np.vstack([vx[0:1, :], vx[:-1, :]]) if oy == 1 else np.vstack([vx[1:, :], vx[-1:, :]])))
        dvy = vy - np.roll(vy, ox, axis=1) if ox else (vy - (np.vstack([vy[0:1, :], vy[:-1, :]]) if oy == 1 else np.vstack([vy[1:, :], vy[-1:, :]])))
        dvz = vz - np.roll(vz, ox, axis=1) if ox else (vz - (np.vstack([vz[0:1, :], vz[:-1, :]]) if oy == 1 else np.vstack([vz[1:, :], vz[-1:, :]])))
        if ox:
            nx = np.roll(mpx, ox, axis=1) - mpx
            ny = np.roll(mpy, ox, axis=1) - mpy
            nz = np.roll(mpz, ox, axis=1) - mpz
        else:
            nx = (np.vstack([mpx[0:1, :], mpx[:-1, :]]) if oy == 1 else np.vstack([mpx[1:, :], mpx[-1:, :]])) - mpx
            ny = (np.vstack([mpy[0:1, :], mpy[:-1, :]]) if oy == 1 else np.vstack([mpy[1:, :], mpy[-1:, :]])) - mpy
            nz = (np.vstack([mpz[0:1, :], mpz[:-1, :]]) if oy == 1 else np.vstack([mpz[1:, :], mpz[-1:, :]])) - mpz
        nlen = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
        conv = (dvx * nx + dvy * ny + dvz * nz) / nlen
        return np.where(diff_mask, conv, 0.0), diff_mask

    ce, be = flux_pair(pid_e, -1, 0)
    cw, bw = flux_pair(pid_w, 1, 0)
    cn, bn = flux_pair(pid_n, 0, 1)
    cs, bs = flux_pair(pid_s, 0, -1)

    boundary_any = be | bw | bn | bs
    raw_conv = np.where(np.abs(ce) >= np.abs(cw), ce, cw)
    raw_conv_ns = np.where(np.abs(cn) >= np.abs(cs), cn, cs)
    raw_conv = np.where(np.abs(raw_conv) >= np.abs(raw_conv_ns), raw_conv, raw_conv_ns)
    conv_km_myr = raw_conv * np.float32(6371.0)

    neighbor_ocean = (
        (be & (pid_e >= n_cont)) | (bw & (pid_w >= n_cont)) | (bn & (pid_n >= n_cont)) | (bs & (pid_s >= n_cont))
    )
    ridge_mask = boundary_any & (~is_cont_dom) & (conv_km_myr < -12.0)
    trench_mask = boundary_any & (~is_cont_dom) & (conv_km_myr > 12.0)

    over_e = be & (ce * 6371.0 > 12.0) & (is_cont_dom & (pid_e >= n_cont) | ((~is_cont_dom) & (pid_e >= n_cont) & (plate_id < pid_e)))
    over_w = bw & (cw * 6371.0 > 12.0) & (is_cont_dom & (pid_w >= n_cont) | ((~is_cont_dom) & (pid_w >= n_cont) & (plate_id < pid_w)))
    over_n = bn & (cn * 6371.0 > 12.0) & (is_cont_dom & (pid_n >= n_cont) | ((~is_cont_dom) & (pid_n >= n_cont) & (plate_id < pid_n)))
    over_s = bs & (cs * 6371.0 > 12.0) & (is_cont_dom & (pid_s >= n_cont) | ((~is_cont_dom) & (pid_s >= n_cont) & (plate_id < pid_s)))
    over_mask = over_e | over_w | over_n | over_s
    rift_mask = boundary_any & is_cont_dom & (conv_km_myr < -8.0)

    # Küresel jeodezik mesafe + sınır yakınsama hızı yayılımı
    d_ridge_km, v_ridge = geodesic_distance_km(
        ridge_mask, np.maximum(20.0, -conv_km_myr), mh, mw, max_km=3600.0, iters=38
    )
    d_tr_oc, v_tr_oc = geodesic_distance_km(
        trench_mask, np.maximum(0.0, conv_km_myr), mh, mw, max_km=900.0, iters=14
    )
    d_sub_ov, v_sub_ov = geodesic_distance_km(
        over_mask, np.maximum(0.0, conv_km_myr), mh, mw, max_km=1200.0, iters=18
    )
    d_coll_km, v_coll = geodesic_distance_km(
        coll_active, np.maximum(15.0, v_conv_km) * (0.4 + 0.6 * coll_str), mh, mw, max_km=1200.0, iters=18
    )
    d_rift_km, v_rift = geodesic_distance_km(
        rift_mask, np.maximum(0.0, -conv_km_myr), mh, mw, max_km=700.0, iters=11
    )

    age_active = np.float32(smoothstep(4.0, 30.0, float(t_myr)))

    # 1. Parsons & Sclater (1977) okyanus yaş-derinlik soğuma yasası + hendek/dış sırt
    oc_age = np.clip(d_ridge_km / np.maximum(22.0, v_ridge * 0.55), 0.5, 180.0)
    d_young = 2500.0 + 350.0 * np.sqrt(oc_age)
    d_old = 6400.0 - 3200.0 * np.exp(-oc_age / 62.8)
    w_old = smoothstep(45.0, 85.0, oc_age)
    ocean_m = -(d_young * (1.0 - w_old) + d_old * w_old)
    v_sub_f = np.clip(v_tr_oc / 55.0, 0.0, 1.35) * age_active
    ocean_m -= 3400.0 * np.exp(-((d_tr_oc / 68.0) ** 2)) * v_sub_f
    ocean_m += 220.0 * np.exp(-(((d_tr_oc - 220.0) / 85.0) ** 2)) * v_sub_f

    # 2. Kıtasal kabuk kalınlaşması (Cortial 2019 profilleri) + Airy İzostazi (rho_c=2750, rho_m=3300 -> 1/6)
    v_ov_f = np.clip(v_sub_ov / 55.0, 0.0, 1.35) * age_active
    and_sigma = np.where(d_sub_ov < 260.0, 105.0, 210.0)
    and_prof = np.exp(-(((d_sub_ov - 260.0) / and_sigma) ** 2))
    dH_and = 23.0 * and_prof * v_ov_f
    fore_and = -260.0 * np.exp(-(((d_sub_ov - 720.0) / 150.0) ** 2)) * v_ov_f

    v_co_f = np.clip(v_coll / 45.0, 0.0, 1.45) * age_active
    coll_prof = np.exp(-((d_coll_km / 340.0) ** 1.8))
    dH_coll = 31.0 * coll_prof * v_co_f
    fore_coll = -300.0 * np.exp(-(((d_coll_km - 620.0) / 145.0) ** 2)) * v_co_f

    v_rf_f = np.clip(v_rift / 35.0, 0.0, 1.1) * age_active * math.exp(-max(0.0, float(t_myr) - 20.0) / 85.0)
    rift_m = (
        -480.0 * np.exp(-((d_rift_km / 65.0) ** 2)) * v_rf_f
        + 780.0 * np.exp(-(((d_rift_km - 150.0) / 90.0) ** 2)) * v_rf_f
    )

    # Doğrultu boyunca tektonik segmentasyon + kıvrımlı bindirme silsileleri (tekdüze beyaz şeridi kırar)
    d_oro = np.minimum(d_sub_ov, d_coll_km)
    fold_warp = (fbm3(mpx, mpy, mpz, 7.5, 3, seed + 503) - 0.5) * 4.0
    fold_ridges = np.power(0.5 + 0.5 * np.abs(np.sin((d_oro / 115.0) * (2.0 * math.pi) + fold_warp)), 1.3)
    strike_seg = 0.32 + 1.05 * fbm3(mpx, mpy, mpz, 6.2, 3, seed + 521) * (
        0.50 + 0.50 * ridged3(mpx, mpy, mpz, 13.5, 3, seed + 541)
    )
    dH_oro = (dH_and + dH_coll) * strike_seg * (0.55 + 0.55 * fold_ridges)

    # Antik Prekambriyen / Apalaş-Ural iç kalkan orojenleri + doğal koy/yarımada kıyı girintileri
    shield_n = fbm3(mpx, mpy, mpz, 3.6, 3, seed + 401)
    n_bay_m = fbm3(mpx, mpy, mpz, 8.5, 4, seed + 389)
    n_pen_m = fbm3(mpx, mpy, mpz, 17.0, 3, seed + 393)
    c_coast_m = np.clip(
        c_max
        + (n_bay_m - 0.50) * 0.24 * (1.0 - smoothstep(0.62, 0.88, c_max))
        + (n_pen_m - 0.50) * 0.11 * smoothstep(0.15, 0.72, c_max),
        0.0,
        1.0,
    )
    anc_ridge = ridged3(mpx, mpy, mpz, 4.4, 4, seed + 409)
    anc_belt = smoothstep(0.42, 0.76, fbm3(mpx, mpy, mpz, 2.8, 3, seed + 413))
    dH_ancient = smoothstep(0.48, 0.82, c_coast_m) * (anc_ridge * anc_belt * 11.5 + (shield_n - 0.35) * 3.4)
    H_c = 33.6 + 1.8 * smoothstep(0.46, 0.94, c_coast_m) + dH_ancient + dH_oro
    airy_ratio = np.float32(550.0 / 3300.0)
    cont_m = (H_c - 33.5) * 1000.0 * airy_ratio + fore_and + fore_coll + rift_m

    # Okyanus ada yayı kabartısı (yalnız okyanus-okyanus yakınsama yayında volkanik adalar)
    island_arc_m = np.where((~is_cont_dom) & (v_ov_f > 0.25), 2600.0 * and_prof * v_ov_f, 0.0)
    shelf_w = smoothstep(0.06, 0.44, c_coast_m)
    elev_512 = np.clip(ocean_m * (1.0 - shelf_w) + island_arc_m * (1.0 - shelf_w) + cont_m * shelf_w - sea_level_m, -9600.0, 6400.0).astype(np.float32)

    # Tektonik yükselme hızı (FastScape U alanı) ve volkanik yay ön cephesi (190..330 km)
    uplift_512 = np.clip(dH_oro * 14.0 + dH_ancient * 3.5 + np.maximum(0.0, rift_m) * 0.25, 0.0, 420.0).astype(np.float32)
    volc_front_512 = np.where((d_sub_ov >= 190.0) & (d_sub_ov <= 330.0), np.clip(v_ov_f, 0.0, 1.0), 0.0).astype(np.float32)

    # Sınır gerginlik tanısı (diag.g)
    trench_g = np.exp(-((d_tr_oc / 95.0) ** 2)) * np.clip(v_sub_f, 0.0, 1.0)
    ridge_g = np.exp(-((d_ridge_km / 140.0) ** 2)) * age_active
    coll_g = np.clip(dH_coll / 24.0, 0.0, 1.0)
    arc_g = np.clip(dH_and / 20.0, 0.0, 1.0)
    rift_g = np.exp(-((d_rift_km / 110.0) ** 2)) * v_rf_f
    stress = np.full((mh, mw), 0.5, dtype=np.float32)
    stress -= np.clip(ridge_g * 0.42 + rift_g * 0.35, 0.0, 0.45)
    stress += np.clip(trench_g * 0.36 + coll_g * 0.48 + arc_g * 0.32, 0.0, 0.48)

    return {
        "elev_512": elev_512,
        "uplift_512": uplift_512,
        "volc_front_512": volc_front_512,
        "c_coast_m": c_coast_m.astype(np.float32),
        "plate_id_512": plate_id.astype(np.float32),
        "stress_512": np.clip(stress, 0.0, 1.0).astype(np.float32),
        "m_frags_t0": m_frags,
    }


def warped_cubic(arr: np.ndarray, px, py, pz, seed: int):
    """Kaba alanı bikübik (basamaksız) örnekler; örnekleme koordinatı çok ölçekli fraktal kıvrımla bozulur,
    böylece kaba ızgara hücre izi (kıyıda basamak) yerine doğal fraktal kıyı çıkar."""
    from scipy import ndimage as ndi
    ih, iw = arr.shape
    h, w = px.shape
    gx = (np.arange(w, dtype=np.float32) + 0.5) * (iw / w) - 0.5
    gy = (np.arange(h, dtype=np.float32) + 0.5) * (ih / h) - 0.5
    X = np.broadcast_to(gx[None, :], (h, w)).copy()
    Y = np.broadcast_to(gy[:, None], (h, w)).copy()
    # kaba hücre cinsinden kıvrım genliği: uzun dalga ~1,6 hücre, orta ~0,8, ince ~0,4
    for f, a, sd in ((38.0, 1.6, 701), (95.0, 0.8, 709), (230.0, 0.4, 719)):
        X += (fbm3(px, py, pz, f, 2, seed + sd) - 0.5) * 2.0 * a
        Y += (fbm3(px, py, pz, f, 2, seed + sd + 50) - 0.5) * 2.0 * a
    # boylamda sar: x'i [0,iw) aralığına al, kübik spline için yatayda dolgu ekle
    pad = 4
    ext = np.concatenate([arr[:, -pad:], arr, arr[:, :pad]], axis=1).astype(np.float32)
    out = ndi.map_coordinates(ext, [np.clip(Y, 0, ih - 1), X + pad], order=3, mode='wrap', prefilter=True)
    lo, hi = float(arr.min()), float(arr.max())
    return np.clip(out, lo, hi).astype(np.float32)


def synthesize_highres_terrain(tect: dict, elev_fs_512: np.ndarray, out_w: int, out_h: int, seed: int):
    """512x256 FastScape yontulmuş kabuğu yüksek çözünürlüğe (width x height) çıkartır ve sırt/volkan detayı ekler."""
    px, py, pz, _, _ = sphere_grid(out_w, out_h)
    z_hi = warped_cubic(elev_fs_512, px, py, pz, seed)
    c_hi = bilinear_upsample(tect["c_coast_m"], out_h, out_w)
    vfront_hi = bilinear_upsample(tect["volc_front_512"], out_h, out_w)
    pid_hi = bilinear_upsample(tect["plate_id_512"], out_h, out_w)
    stress_hi = bilinear_upsample(tect["stress_512"], out_h, out_w)

    # İnce kıyı fiyordu ve alplerin keskin kaya dokusu (vadi/ovalarda düz kalır, dağ sırtında keskinleşir)
    n_fjord = fbm3(px, py, pz, 26.0, 3, seed + 397)
    n_crag = ridged3(px, py, pz, 18.0, 3, seed + 419)
    n_fine = fbm3(px, py, pz, 38.0, 3, seed + 433)
    volc_cones = np.power(np.clip(ridged3(px, py, pz, 30.0, 3, seed + 457), 0.0, 1.0), 1.65)

    land_mask = z_hi > -120.0
    mtn_scale = smoothstep(350.0, 2200.0, np.maximum(0.0, z_hi)) * 0.85 + 0.15
    fjord_delta = (n_fjord - 0.50) * 140.0 * smoothstep(-320.0, 120.0, z_hi) * (1.0 - smoothstep(140.0, 520.0, z_hi))
    crag_delta = ((n_crag - 0.42) * 340.0 + (n_fine - 0.5) * 130.0) * mtn_scale
    sea_delta = (n_fine - 0.5) * 120.0
    # Kıyı bandı fraktalı (±~160 m, yalnız deniz seviyesine yakın): kıyı çizgisi her ölçekte girintili
    n_shore = fbm3(px, py, pz, 150.0, 3, seed + 761)
    shore_band = np.exp(-((z_hi / 260.0) ** 2))
    shore_delta = (n_shore - 0.5) * 320.0 * shore_band

    # Ayrık stratovolkan konileri (yalnız volkanik yay ön cephesinde: 190..330 km & güçlü koni zirvesi)
    cone_peak = smoothstep(0.60, 0.90, volc_cones) * smoothstep(0.38, 0.85, vfront_hi)
    cone_delta = cone_peak * 950.0

    elev = np.where(land_mask, z_hi + crag_delta + fjord_delta + cone_delta, z_hi + sea_delta) + shore_delta
    elev = np.clip(elev, -9600.0, 5950.0).astype(np.float32)

    volc_mask = (vfront_hi > 0.45) & (elev > 900.0) & (volc_cones > 0.66)
    return {
        "elev": elev,
        "volc_arc": np.where(volc_mask, vfront_hi, 0.0).astype(np.float32),
        "plate_id": pid_hi,
        "stress": stress_hi,
        "c_coast": c_hi,
    }


# ---------------------------------------------------------------------------
# 3. Fiziksel Mevsimsel İklim Çözücüsü (256x128: Sıcaklık, Rüzgâr, Nem Adveksiyonu)
# ---------------------------------------------------------------------------

def solve_climate(elev_hi: np.ndarray, tilt_deg: float):
    cw, ch = 256, 128
    # Alan ortalamalı alt-örnekleme
    elev_c = area_down(elev_hi, ch, cw)

    lat = 0.5 * math.pi - (np.arange(ch, dtype=np.float32) + 0.5) / ch * math.pi
    lat2 = lat[:, None]
    land = elev_c >= 0.0
    alt_km = np.maximum(0.0, elev_c) * 0.001

    # Kıyıdan içeri doğru karasallık (continentality): su ısıl dengeyi yumuşatır
    inland = smooth_sphere_box(land.astype(np.float32), passes=6)

    # 3 hücreli küresel dolaşım rüzgârı (m/s cinsinden göreli birim) + okyanus akıntıları
    def season_step(decl_deg: float):
        decl = math.radians(decl_deg)
        itcz_lat = math.radians(decl_deg * 0.42)
        cos_eff = np.maximum(0.05, np.cos(lat2 - decl * 0.85))
        t_solar = -23.0 + 51.0 * np.power(cos_eff, 0.84)
        # Karalar yazın daha sıcak, kışın daha soğuk (karasal salınım)
        hem_sig = np.sin(lat2) * math.sin(decl) * 2.2
        t_surf_base = t_solar + inland * hem_sig * 11.0 - alt_km * 6.0

        # Deniz yüzey akıntıları (subtropikal doğu kıyısı sıcak, batı kıyısı serin)
        dland_dlon = np.roll(inland, -2, axis=1) - np.roll(inland, 2, axis=1)
        gyre = np.sin(np.abs(lat2) * 3.0) * dland_dlon * 3.2
        t_surf = t_surf_base + np.where(~land, gyre, 0.0)

        # Gezegensel rüzgârlar: Hadley alizeleri (doğu→batı), Ferrel batı rüzgârları (batı→doğu)
        rel_lat = lat2 - itcz_lat
        abs_l = np.abs(rel_lat)
        u_band = np.where(abs_l < math.radians(30.0), -1.0, np.where(abs_l < math.radians(60.0), 1.05, -0.65))
        # Hadley/Ferrel meridyenel dönüş akışı
        v_band = -np.sign(rel_lat) * np.sin(np.clip(abs_l / math.radians(30.0), 0.0, 1.0) * math.pi) * 0.55
        # Kara muson basınç çekimi: sıcak karaya doğru kıyı esintisi
        t_grad_x = (np.roll(t_surf, -1, axis=1) - np.roll(t_surf, 1, axis=1)) * 0.5
        t_grad_y = (np.vstack([t_surf[0:1, :], t_surf[:-1, :]]) - np.vstack([t_surf[1:, :], t_surf[-1:, :]])) * 0.5
        u_wind = u_band + np.clip(t_grad_x * 0.08, -0.45, 0.45)
        v_wind = v_band + np.clip(t_grad_y * 0.08, -0.45, 0.45)

        # Topografik eğim: rüzgâra dönük yamaçta yoğuşma, rüzgâraltı yamaçta fön kuruluğu
        dz_dx = (np.roll(elev_c, -1, axis=1) - np.roll(elev_c, 1, axis=1)) * 0.00045
        dz_dy = (np.vstack([elev_c[0:1, :], elev_c[:-1, :]]) - np.vstack([elev_c[1:, :], elev_c[-1:, :]])) * 0.00045
        oro_dot = u_wind * dz_dx + v_wind * dz_dy
        oro_lift = np.maximum(0.0, oro_dot)
        oro_lee = np.maximum(0.0, -oro_dot)

        # Yarı-Lagrangecı nem taşınımı (32 iterasyon; okyanusta Clausius-Clapeyron doyma yenilemesi)
        q_sat = (0.28 + 1.45 * np.exp(0.052 * np.clip(t_surf, -22.0, 34.0))).astype(np.float32)
        vapor = np.where(~land, q_sat, q_sat * 0.42).astype(np.float32)

        itcz_boost = np.exp(-((rel_lat / math.radians(11.0)) ** 2))
        ferrel_storm = np.exp(-(((abs_l - math.radians(47.0)) / math.radians(11.5)) ** 2))
        subtrop_dry = np.exp(-(((abs_l - math.radians(24.5)) / math.radians(9.0)) ** 2))

        grid_x = np.arange(cw, dtype=np.float32)[None, :]
        grid_y = np.arange(ch, dtype=np.float32)[:, None]
        inv_cos = 1.0 / np.maximum(0.25, np.cos(lat2))

        precip_acc = np.zeros((ch, cw), dtype=np.float32)
        for _ in range(32):
            sx = (grid_x - u_wind * 1.35 * inv_cos) % cw
            sy = np.clip(grid_y + v_wind * 0.95, 0.0, ch - 1.001)
            x0 = np.floor(sx).astype(np.int32)
            y0 = np.floor(sy).astype(np.int32)
            x1 = (x0 + 1) % cw
            y1 = np.clip(y0 + 1, 0, ch - 1)
            fx, fy = sx - x0, sy - y0
            v_adv = (
                (vapor[y0, x0] * (1.0 - fx) + vapor[y0, x1] * fx) * (1.0 - fy)
                + (vapor[y1, x0] * (1.0 - fx) + vapor[y1, x1] * fx) * fy
            )
            # Okyanus nem havuzu sürekli doyuma yaklaşır; kara içlerinde yağış ve orman besleyen dengeli nem
            vapor = np.where(~land, 0.58 * v_adv + 0.42 * q_sat, 0.945 * v_adv + 0.055 * (q_sat * 0.30))
            base_rain = np.where(land, 0.062, 0.036)
            cond_rate = np.clip(
                base_rain
                + 0.20 * itcz_boost
                + 0.13 * ferrel_storm
                + oro_lift * 0.72
                - 0.095 * subtrop_dry
                - oro_lee * 0.32
                - 0.015 * inland * land,
                0.004,
                0.55,
            )
            rain = vapor * cond_rate * np.where(t_surf < -12.0, 0.35, 1.0)
            rain = np.maximum(rain, np.maximum(0.0, vapor - q_sat * 1.15) * 0.40)
            precip_acc += rain
            vapor = np.maximum(0.02, vapor - rain)

        p_season = precip_acc * 148.0  # mm/yıl eşdeğerine kalibre (~800-950 mm/yıl kara ort.)
        return t_surf.astype(np.float32), p_season.astype(np.float32)

    t_jan, p_jan = season_step(-tilt_deg)
    t_jul, p_jul = season_step(+tilt_deg)
    t_mean = 0.5 * (t_jan + t_jul)
    p_ann = smooth_sphere_box(0.5 * (p_jan + p_jul), passes=1)

    # Potansiyel evapotranspirasyon (Holdridge/Thornthwaite yaklaşık mm/yıl) ve Kuraklık İndeksi
    t_bio = np.maximum(0.5, t_mean + 2.0)
    pet_mm = np.clip(58.93 * t_bio, 80.0, 2400.0).astype(np.float32)
    ai = (p_ann / np.maximum(110.0, pet_mm)).astype(np.float32)

    return {
        "t_mean_c": t_mean,
        "t_jan_c": t_jan,
        "t_jul_c": t_jul,
        "p_ann_c": p_ann,
        "pet_c": pet_mm,
        "ai_c": ai,
    }


# ---------------------------------------------------------------------------
# 4. Braun & Willett (2013) FastScape Örtük Aşınma + D8 Havza Hidrolojisi
# ---------------------------------------------------------------------------

def run_fastscape(
    elev_512: np.ndarray,
    uplift_512: np.ndarray,
    p_ann_c: np.ndarray,
    pet_c: np.ndarray,
    t_mean_c: np.ndarray,
    erosion_steps: int,
    seed: int = 42,
):
    """Örtük Akarsu Gücü (SPIM, m=0.45, n=1) + Yamaç Difüzyonu ile doğal sırt ve V-vadi yontumu."""
    hh, hw = elev_512.shape
    z = elev_512.astype(np.float64).copy()
    p_h = bilinear_upsample(p_ann_c, hh, hw)
    pet_h = bilinear_upsample(pet_c, hh, hw)
    t_h = bilinear_upsample(t_mean_c, hh, hw)

    et_scale = 0.50 * smoothstep(-4.0, 24.0, t_h)
    elev_boost = 1.0 + 0.55 * smoothstep(900.0, 3200.0, np.maximum(0.0, elev_512))
    runoff_m = np.clip(((p_h - et_scale * pet_h) * elev_boost) / 1000.0, 0.04, 3.0).astype(np.float64)

    lat_1d = 0.5 * math.pi - (np.arange(hh, dtype=np.float64) + 0.5) / hh * math.pi
    dy_m = float(math.pi * 6371000.0 / hh)
    dx_m = (dy_m * np.maximum(0.18, np.cos(lat_1d)))[:, None]
    cell_area_km2 = (dx_m * dy_m) * 1e-6

    mx, my, mz, _, _ = sphere_grid(hw, hh)
    meander_m = (
        (fbm3(mx, my, mz, 16.0, 2, seed + 607) - 0.5) * 24.0
        * (1.0 - smoothstep(200.0, 900.0, np.maximum(0.0, elev_512)))
    )

    n_steps = max(4, min(14, int(round(erosion_steps / 3.5))))
    u_step = uplift_512.astype(np.float64) * 0.08
    k_fs = 165.0
    k_diff = 0.06
    nbrs = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1))
    ys_all = np.arange(hh, dtype=np.int32)[:, None]
    xs_all = np.arange(hw, dtype=np.int32)[None, :]
    heappop = heapq.heappop
    heappush = heapq.heappush

    for _ in range(n_steps):
        is_sea = z < 0.0
        z_r = np.where(is_sea, z, np.maximum(0.5, z + meander_m))
        filled = z_r.copy()
        visited = is_sea.copy()
        coastal = np.zeros((hh, hw), dtype=bool)
        land_mask = ~is_sea
        for dy, dx in nbrs:
            sh_land = np.roll(land_mask, -dx, axis=1)
            if dy > 0:
                sh_land = np.vstack([sh_land[dy:, :], np.zeros((dy, hw), dtype=bool)])
            elif dy < 0:
                sh_land = np.vstack([np.zeros((-dy, hw), dtype=bool), sh_land[:dy, :]])
            coastal |= is_sea & sh_land
        coastal[0, :] = True
        coastal[hh - 1, :] = True

        sea_y, sea_x = np.where(coastal)
        heap = [(float(z_r[y, x]), y, x) for y, x in zip(sea_y.tolist(), sea_x.tolist())]
        for y, x in zip(sea_y.tolist(), sea_x.tolist()):
            visited[y, x] = True
        heapq.heapify(heap)
        while heap:
            cz, cy, cx = heappop(heap)
            for dx, dy in nbrs:
                ny = cy + dy
                if ny < 0 or ny >= hh:
                    continue
                nx = (cx + dx) % hw
                if not visited[ny, nx]:
                    visited[ny, nx] = True
                    nz = float(z_r[ny, nx])
                    if nz <= cz + 0.02:
                        nz = cz + 0.02
                        filled[ny, nx] = nz
                    heappush(heap, (nz, ny, nx))

        best_slope = np.full((hh, hw), -1.0, dtype=np.float64)
        recv_idx = np.full((hh, hw), -1, dtype=np.int32)
        step_dist = np.full((hh, hw), dy_m, dtype=np.float64)
        for dx, dy in nbrs:
            ny = np.clip(ys_all + dy, 0, hh - 1)
            nx = (xs_all + dx) % hw
            dist_xy = np.sqrt((dx * dx_m) ** 2 + (dy * dy_m) ** 2)
            sl = (filled - filled[ny, nx]) / np.maximum(1.0, dist_xy)
            better = land_mask & (sl > best_slope) & ((ys_all + dy >= 0) & (ys_all + dy < hh))
            best_slope = np.where(better, sl, best_slope)
            recv_idx = np.where(better, ny * hw + nx, recv_idx)
            step_dist = np.where(better, dist_xy, step_dist)

        order = np.argsort(-filled.ravel())
        q_acc = (cell_area_km2 * runoff_m).ravel().copy()
        flat_r = recv_idx.ravel()
        flat_land = land_mask.ravel()
        for idx in order:
            if not flat_land[idx]:
                continue
            r_i = int(flat_r[idx])
            if r_i >= 0:
                q_acc[r_i] += q_acc[idx]

        # Örtük geri Euler çözümü (aşağıdan yukarıya / ters topolojik sırada)
        z_flat = z.ravel().copy()
        u_flat = u_step.ravel()
        d_flat = np.maximum(1.0, step_dist.ravel())
        coef_flat = k_fs * np.power(np.maximum(0.01, q_acc), 0.45) / d_flat
        for idx in order[::-1]:
            if not flat_land[idx]:
                continue
            r_i = int(flat_r[idx])
            if r_i >= 0:
                c_i = float(coef_flat[idx])
                z_flat[idx] = max(1.0, (z_flat[idx] + u_flat[idx] + c_i * z_flat[r_i]) / (1.0 + c_i))

        z = z_flat.reshape(hh, hw)
        # Hafif yamaç difüzyonu (K_d * laplacian)
        z_avg = 0.25 * (
            np.roll(z, 1, axis=1) + np.roll(z, -1, axis=1)
            + np.vstack([z[0:1, :], z[:-1, :]]) + np.vstack([z[1:, :], z[-1:, :]])
        )
        z = np.where(land_mask, np.maximum(1.0, z + k_diff * (z_avg - z)), z)

    return np.clip(z, -9600.0, 5950.0).astype(np.float32)


def solve_hydrology(
    elev_hi: np.ndarray,
    p_ann_c: np.ndarray,
    pet_c: np.ndarray,
    t_mean_c: np.ndarray,
    erosion_steps: int,
    seed: int = 42,
):
    """Tam çözünürlükte (4320x2160): fraktal rota gürültüsü + Priority-Flood + D8 + akış birikimi + vadi oyması."""
    from scipy import ndimage as ndi
    hh, hw = elev_hi.shape
    z = elev_hi.astype(np.float64)
    area_k = (1024.0 / hw) ** 2   # hücre alanı oranı: birikim eşikleri 1024 ızgarasıyla fiziksel olarak eşdeğer kalsın

    p_h = bilinear_upsample(p_ann_c, hh, hw)
    pet_h = bilinear_upsample(pet_c, hh, hw)
    t_h = bilinear_upsample(t_mean_c, hh, hw)

    et_scale = 0.50 * smoothstep(-4.0, 24.0, t_h)
    elev_boost = 1.0 + 0.55 * smoothstep(900.0, 3200.0, z.astype(np.float32))
    net_runoff = (np.maximum(0.04, (p_h - et_scale * pet_h) * elev_boost) * area_k).astype(np.float64)

    # Rota gürültüsü: ovalarda nehirler 45° / ızgara çizgisi yerine doğal kıvrılsın (dağda sönümlü)
    mx, my, mz, _, _ = sphere_grid(hw, hh)
    zf = z.astype(np.float32)
    low = (1.0 - smoothstep(180.0, 950.0, np.maximum(0.0, zf))) * smoothstep(4.0, 40.0, zf)
    meander = (
        (fbm3(mx, my, mz, 24.0, 3, seed + 613) - 0.5) * 60.0
        + (fbm3(mx, my, mz, 110.0, 3, seed + 617) - 0.5) * 26.0
        + (fbm3(mx, my, mz, 420.0, 2, seed + 621) - 0.5) * 9.0
    ) * low
    # Düzlük dolgusu eğimi: sabit eps 45°/dikey düz akış çizgileri üretir; gürültülü eps düzlükte akışı kıvırır
    rng_f = np.random.default_rng(seed + 641)
    eps_arr = (0.004 + 0.07 * (0.6 * fbm3(mx, my, mz, 260.0, 2, seed + 631) + 0.4 * rng_f.random((hh, hw), dtype=np.float32))).astype(np.float64)
    del mx, my, mz
    z_route = np.where(z < 0.0, z, np.maximum(0.5, z + meander)).astype(np.float64)

    # Priority-Flood (Barnes 2014): yalnız kıyı denizi kuyruğa girer, kara hücreleri tek tek açılır
    filled = z_route.copy()
    is_sea = z < 0.0
    visited = is_sea.copy()
    land_mask = ~is_sea
    nbrs = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1))
    coastal = np.zeros((hh, hw), dtype=bool)
    for dy, dx in nbrs:
        sh_land = np.roll(land_mask, -dx, axis=1)
        if dy > 0:
            sh_land = np.vstack([sh_land[dy:, :], np.zeros((dy, hw), dtype=bool)])
        elif dy < 0:
            sh_land = np.vstack([np.zeros((-dy, hw), dtype=bool), sh_land[:dy, :]])
        coastal |= is_sea & sh_land
    coastal[0, :] = True
    coastal[hh - 1, :] = True

    sea_y, sea_x = np.where(coastal)
    heap = [(float(z_route[y, x]), int(y), int(x)) for y, x in zip(sea_y.tolist(), sea_x.tolist())]
    heapq.heapify(heap)

    heappop = heapq.heappop
    heappush = heapq.heappush
    vis = visited
    zr = z_route
    while heap:
        cz, cy, cx = heappop(heap)
        for dx, dy in nbrs:
            ny = cy + dy
            if ny < 0 or ny >= hh:
                continue
            nx = (cx + dx) % hw
            if not vis[ny, nx]:
                vis[ny, nx] = True
                nz = zr[ny, nx]
                if nz <= cz + eps_arr[ny, nx]:
                    nz = cz + eps_arr[ny, nx]
                    filled[ny, nx] = nz
                heappush(heap, (nz, ny, nx))

    # D8 en dik iniş (diagonal sqrt(2) ağırlıklı)
    best_slope = np.full((hh, hw), -1.0, dtype=np.float32)
    recv = np.full((hh, hw), -1, dtype=np.int64)
    ys_all = np.arange(hh, dtype=np.int64)[:, None]
    xs_all = np.arange(hw, dtype=np.int64)[None, :]
    filled32 = filled.astype(np.float32)
    land_b = z >= 0.0
    for dx, dy in nbrs:
        dist = 1.41421356 if (dx != 0 and dy != 0) else 1.0
        ny = np.clip(ys_all + dy, 0, hh - 1)
        nx = (xs_all + dx) % hw
        sl = (filled32 - filled32[ny, nx]) / dist
        better = land_b & (sl > best_slope) & ((ys_all + dy >= 0) & (ys_all + dy < hh))
        best_slope = np.where(better, sl, best_slope)
        recv = np.where(better, ny * hw + nx, recv)
    del best_slope, filled32

    # Yukarıdan aşağı akış birikimi (yalnız kara hücreleri)
    land_idx = np.flatnonzero(land_b.ravel())
    order = land_idx[np.argsort(-filled.ravel()[land_idx], kind='stable')]
    flat_acc = net_runoff.ravel().copy()
    flat_recv = recv.ravel()
    for idx in order.tolist():
        r = flat_recv[idx]
        if r >= 0:
            flat_acc[r] += flat_acc[idx]
    acc = flat_acc.reshape(hh, hw)

    # Doğal kapalı iç göl / havza
    dep_depth = np.maximum(0.0, filled - z)
    raw_lake = (z >= 140.0) & (dep_depth > 65.0) & (p_h > 420.0) & (p_h > 0.65 * pet_h)
    lake_f = ndi.uniform_filter(raw_lake.astype(np.float32), size=3, mode=('nearest', 'wrap')) * 9.0
    lake_mask = raw_lake & (lake_f >= 3.5)

    riv_raw = np.where(land_b & (~lake_mask), np.maximum(0.0, acc - 420.0), 0.0).astype(np.float32)
    riv_norm = np.clip(np.log1p(riv_raw * 0.0052) / 4.35, 0.0, 1.0).astype(np.float32)
    # Nehir çizgisi görünür genişlik: ana kollar 2-3 piksele yayılır, doğal kıvrım korunur
    riv_wide = ndi.gaussian_filter(ndi.grey_dilation(riv_norm, size=(3, 3), mode=('nearest', 'wrap')), 0.9, mode=('nearest', 'wrap'))
    riv_norm = np.clip(np.maximum(riv_norm, 0.85 * riv_wide * (riv_norm > 0.12).astype(np.float32) + 0.0), 0.0, 1.0)

    # Vadi oyması tam çözünürlükte, kanaldan yumuşak yamaçlara yayılır
    incision = -np.minimum(140.0, np.power(riv_norm, 0.85) * (erosion_steps * 3.4)).astype(np.float32)
    incision = ndi.gaussian_filter(incision, 1.6, mode=('nearest', 'wrap'))
    incision *= smoothstep(10.0, 260.0, zf)
    elev_eroded = np.where(zf > 4.0, np.maximum(2.0, zf + incision), zf).astype(np.float32)

    riv_hi = np.where(elev_eroded >= -10.0, riv_norm, 0.0)
    return elev_eroded, np.clip(riv_hi, 0.0, 1.0).astype(np.float32), lake_mask


# ---------------------------------------------------------------------------
# 5. Doğal Biyomlar ve İkili Çıktı Paketleme
# ---------------------------------------------------------------------------

def build_planet(args):
    t0 = time.perf_counter()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    setup = init_plates(args.seed, args.plates)
    tect = evaluate_tectonics(setup, args.myr, args.width, args.height, args.sea_level)
    clim = solve_climate(tect["elev_512"], args.tilt)
    elev_fs_512 = run_fastscape(
        tect["elev_512"], tect["uplift_512"], clim["p_ann_c"], clim["pet_c"], clim["t_mean_c"], args.erosion, args.seed
    )
    hi_terrain = synthesize_highres_terrain(tect, elev_fs_512, args.width, args.height, args.seed)
    elev_final, river_hi, lake_hi = solve_hydrology(
        hi_terrain["elev"], clim["p_ann_c"], clim["pet_c"], clim["t_mean_c"], args.erosion, args.seed
    )
    tect["volc_arc"] = hi_terrain["volc_arc"]
    tect["plate_id"] = hi_terrain["plate_id"]
    tect["stress"] = hi_terrain["stress"]

    # İklim alanlarını yüksek çözünürlüğe çıkart (2048x1024)
    w, h = args.width, args.height
    t_mean_hi = bilinear_upsample(clim["t_mean_c"], h, w)
    t_jan_hi = bilinear_upsample(clim["t_jan_c"], h, w)
    t_jul_hi = bilinear_upsample(clim["t_jul_c"], h, w)
    p_ann_hi = bilinear_upsample(clim["p_ann_c"], h, w)
    ai_hi = bilinear_upsample(clim["ai_c"], h, w)

    # Doğal ağaç sınırı ve eğim
    land = elev_final >= 0.0
    dz_x = np.abs(np.roll(elev_final, -1, axis=1) - np.roll(elev_final, 1, axis=1))
    dz_y = np.abs(np.vstack([elev_final[0:1, :], elev_final[:-1, :]]) - np.vstack([elev_final[1:, :], elev_final[-1:, :]]))
    slope_approx = np.sqrt(dz_x * dz_x + dz_y * dz_y)

    # Orman yoğunluğu: AI >= 0.55, sıcak mevsim > 7°C, eğim aşırısı ve volkan konisi hariç
    warm_max = np.maximum(t_jan_hi, t_jul_hi)
    forest = (
        smoothstep(0.45, 1.35, ai_hi)
        * smoothstep(5.0, 14.0, warm_max)
        * (1.0 - smoothstep(1400.0, 2600.0, slope_approx))
        * (1.0 - smoothstep(0.28, 0.55, tect["volc_arc"]))
        * land.astype(np.float32)
    )
    forest = np.clip(forest, 0.0, 1.0)

    # Doğal kuraklık / çöl (AI < 0.40, donmuş tundra hariç)
    desert = smoothstep(0.42, 0.16, ai_hi) * smoothstep(-2.0, 7.0, t_mean_hi) * land.astype(np.float32)
    desert = np.clip(desert, 0.0, 1.0)

    # Doğal kalıcı kar, yüksek dağ buzulları ve kutup deniz buzu (-1.8°C eşiği)
    cold_month = np.minimum(t_jan_hi, t_jul_hi)
    alpine_glacier = smoothstep(-4.0, -11.0, cold_month) * smoothstep(3350.0, 4700.0, elev_final)
    polar_land = smoothstep(-1.0, -8.5, t_mean_hi)
    sea_ice = (~land).astype(np.float32) * smoothstep(-1.5, -6.5, t_mean_hi)
    snow = np.where(land, np.maximum(polar_land, alpine_glacier * 0.85), sea_ice)
    snow = np.clip(snow, 0.0, 1.0)

    # Aktif volkan konisi (meta.r == 2), iç göl/havza (meta.r == 3), normal kara (1), deniz (0)
    forest = np.where(lake_hi, 0.0, forest)
    desert = np.where(lake_hi, 0.0, desert)
    meta = np.zeros((h, w, 4), dtype=np.uint8)
    reg_u8 = np.where(land, np.where(lake_hi, 3, np.where(tect["volc_arc"] > 0.35, 2, 1)), 0).astype(np.uint8)
    meta[:, :, 0] = reg_u8
    meta[:, :, 1] = np.clip(forest * 255.0 + 0.5, 0, 255).astype(np.uint8)
    meta[:, :, 2] = np.clip(desert * 255.0 + 0.5, 0, 255).astype(np.uint8)
    meta[:, :, 3] = np.clip(snow * 255.0 + 0.5, 0, 255).astype(np.uint8)

    # Bilimsel tanı dokusu: R=levha kimliği, G=sınır gerginliği, B=yağış, A=sıcaklık
    diag = np.zeros((h, w, 4), dtype=np.uint8)
    diag[:, :, 0] = np.clip((tect["plate_id"] / max(1, args.plates - 1)) * 240.0 + 10.0, 0, 255).astype(np.uint8)
    diag[:, :, 1] = np.clip(tect["stress"] * 255.0 + 0.5, 0, 255).astype(np.uint8)
    diag[:, :, 2] = np.clip((p_ann_hi / 2800.0) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    diag[:, :, 3] = np.clip(((t_mean_hi + 28.0) / 64.0) * 255.0 + 0.5, 0, 255).astype(np.uint8)

    elev_i16 = np.clip(np.rint(elev_final), -32000, 32000).astype("<i2")
    river_u8 = np.clip(river_hi * 255.0 + 0.5, 0, 255).astype(np.uint8)

    # Gzip binary çıkışlar
    with gzip.open(out_dir / "elev.i16.gz", "wb", compresslevel=6) as f:
        f.write(elev_i16.tobytes())
    with gzip.open(out_dir / "meta.u8.gz", "wb", compresslevel=6) as f:
        f.write(meta.tobytes())
    with gzip.open(out_dir / "river.u8.gz", "wb", compresslevel=6) as f:
        f.write(river_u8.tobytes())
    with gzip.open(out_dir / "diag.u8.gz", "wb", compresslevel=6) as f:
        f.write(diag.tobytes())

    # Aktif dalma-batma volkanik bacalarını çıkart (otomatik koordinatlar, elle yazılmış liste yok)
    vents = []
    vy, vx = np.where((tect["volc_arc"] > 0.42) & (elev_final > 700.0))
    if len(vy) > 0:
        stride = max(1, len(vy) // 48)
        cand = []
        for idx in range(0, len(vy), stride):
            yy, xx = int(vy[idx]), int(vx[idx])
            vlat = 90.0 - (yy + 0.5) / h * 180.0
            vlon = (xx + 0.5) / w * 360.0 - 180.0
            cand.append((float(tect["volc_arc"][yy, xx] * elev_final[yy, xx]), vlat, vlon))
        cand.sort(reverse=True)
        for _, vlat, vlon in cand:
            if all((vlat - a["lat"]) ** 2 + (vlon - a["lon"]) ** 2 > 36.0 for a in vents):
                vents.append({"lat": round(vlat, 2), "lon": round(vlon, 2)})
            if len(vents) >= 12:
                break

    # Jeofiziksel ölçümler ve doğrulama assert'leri
    lat_w = np.cos(np.deg2rad(np.linspace(90.0 - 90.0 / h, -90.0 + 90.0 / h, h)))[:, None]
    area_tot = float(lat_w.sum() * w)
    land_frac = float((land * lat_w).sum() / area_tot)
    desert_land_frac = float(((desert > 0.5) & land).astype(np.float32).sum()) / max(1.0, float(land.sum()))
    forest_land_frac = float(((forest > 0.45) & land).astype(np.float32).sum()) / max(1.0, float(land.sum()))

    lat_deg = np.linspace(90.0 - 90.0 / h, -90.0 + 90.0 / h, h)[:, None]
    trop_mask = np.abs(lat_deg) < 12.0
    subtrop_mask = (np.abs(lat_deg) >= 18.0) & (np.abs(lat_deg) <= 32.0)
    trop_p = float(np.broadcast_to(p_ann_hi, (h, w))[trop_mask.repeat(w, axis=1)].mean())
    subtrop_p = float(np.broadcast_to(p_ann_hi, (h, w))[subtrop_mask.repeat(w, axis=1)].mean())
    land_p_mean = float(p_ann_hi[land].mean()) if np.any(land) else 0.0

    # Akarsu yükseklikten alçağa akış doğrulaması (kaynak > orta çığır > ağız)
    hw_mask = land & (~lake_hi) & (river_hi >= 0.08) & (river_hi < 0.25)
    mid_mask = land & (~lake_hi) & (river_hi >= 0.25) & (river_hi < 0.52)
    mouth_mask = land & (~lake_hi) & (river_hi >= 0.52)
    headwater_mean = float(elev_final[hw_mask].mean()) if np.any(hw_mask) else 0.0
    midstream_mean = float(elev_final[mid_mask].mean()) if np.any(mid_mask) else 0.0
    mouth_mean = float(elev_final[mouth_mask].mean()) if np.any(mouth_mask) else 0.0
    headwater_p80 = float(np.percentile(elev_final[hw_mask], 80)) if np.any(hw_mask) else 0.0
    mouth_p20 = float(np.percentile(elev_final[mouth_mask], 20)) if np.any(mouth_mask) else 0.0
    lake_land_frac = float((lake_hi & land).astype(np.float32).sum()) / max(1.0, float(land.sum()))
    land_median_m = float(np.median(elev_final[land])) if np.any(land) else 0.0
    high_mtn_frac = float(((elev_final > 2000.0) & land).astype(np.float32).sum()) / max(1.0, float(land.sum()))
    polar_mask_62 = np.broadcast_to(np.abs(lat_deg) > 62.0, (h, w))
    polar_ice_pct = float((snow > 0.45)[polar_mask_62].mean() * 100.0) if np.any(polar_mask_62) else 0.0

    assert not np.isnan(elev_final).any(), "Yükseklik dizisinde NaN tespit edildi"
    assert setup["t0_largest_component"] >= 0.88, f"T=0 süperkıtası bütünleşik değil: {setup['t0_largest_component']}"
    assert 0.18 <= land_frac <= 0.42, f"Kara oranı fiziksel aralık dışı: {land_frac:.3f}"
    assert float(elev_final.min()) < -5800.0, f"Yeterli dalma-batma hendeği oluşmadı: {elev_final.min()}"
    assert float(elev_final.max()) > 3800.0, f"Yeterli orojenik doruk oluşmadı: {elev_final.max()}"
    assert 100.0 <= land_median_m <= 1100.0, f"Kara ortanca yüksekliği hipsometrik aralık dışı: {land_median_m:.1f}"
    assert 0.02 <= high_mtn_frac <= 0.28, f"Yüksek dağ (>2000m) oranı gerçekçi değil: {high_mtn_frac:.3f}"
    assert polar_ice_pct > 25.0, f"Kutup buz örtüsü yeterince oluşmadı: {polar_ice_pct:.1f}%"
    assert trop_p > subtrop_p, f"Tropik yağış ({trop_p:.1f}) subtropik yağıştan ({subtrop_p:.1f}) büyük olmalı"
    assert 0.02 <= desert_land_frac <= 0.40, f"Doğal çöl oranı beklenmeyen aralıkta: {desert_land_frac:.3f}"
    assert np.any(hw_mask) and np.any(mid_mask) and np.any(mouth_mask), "Yeterli dallanan akarsu ağı oluşmadı"
    assert headwater_mean > midstream_mean > mouth_mean, (
        f"Akarsular yüksekten alçağa akmıyor: head={headwater_mean:.1f}, mid={midstream_mean:.1f}, mouth={mouth_mean:.1f}"
    )
    assert headwater_p80 > 550.0, f"Kaynak akarsuları yeterince dağlık değil: p80={headwater_p80:.1f}"
    assert mouth_p20 < 220.0, f"Nehir ağızları denize/alçağa inmiyor: p20={mouth_p20:.1f}"

    # Açılış kamerasını orta enlemlerdeki (cos(lat) ağırlıklı) en yoğun kıta kümesine odakla
    land_c = smooth_sphere_box(land[::8, ::8].astype(np.float32), passes=5)
    c_lat = np.linspace(90.0 - 90.0 / land_c.shape[0], -90.0 + 90.0 / land_c.shape[0], land_c.shape[0])[:, None]
    view_score = land_c * np.cos(np.deg2rad(c_lat)) * np.where(np.abs(c_lat) <= 48.0, 1.0, 0.05)
    by, bx = np.unravel_index(int(np.argmax(view_score)), land_c.shape)
    init_lat = round(90.0 - (by + 0.5) / land_c.shape[0] * 180.0, 2)
    init_lon = round((bx + 0.5) / land_c.shape[1] * 360.0 - 180.0, 2)

    meta_json = {
        "schema": "weavers-world-tectonic-v1",
        "radiusKm": 6371.0,
        "width": w,
        "height": h,
        "elevMinM": int(elev_i16.min()),
        "elevMaxM": int(elev_i16.max()),
        "hasRivers": True,
        "initialView": {"lat": float(np.clip(init_lat, -48.0, 48.0)), "lon": init_lon},
        "countries": [],
        "params": {
            "seed": args.seed,
            "plates": args.plates,
            "myr": args.myr,
            "seaLevelM": args.sea_level,
            "axialTiltDeg": args.tilt,
            "erosionSteps": args.erosion,
        },
        "setup": setup,
        "vents": vents,
        "metrics": {
            "t0LargestComponent": setup["t0_largest_component"],
            "landPct": round(land_frac * 100.0, 2),
            "landMedianM": round(land_median_m, 1),
            "highMtnPct": round(high_mtn_frac * 100.0, 2),
            "polarIcePct": round(polar_ice_pct, 1),
            "desertLandPct": round(desert_land_frac * 100.0, 2),
            "forestLandPct": round(forest_land_frac * 100.0, 2),
            "lakeLandPct": round(lake_land_frac * 100.0, 2),
            "riverHeadMeanM": round(headwater_mean, 1),
            "riverMidMeanM": round(midstream_mean, 1),
            "riverMouthMeanM": round(mouth_mean, 1),
            "riverHeadP80M": round(headwater_p80, 1),
            "riverMouthP20M": round(mouth_p20, 1),
            "landPrecipMeanMm": round(land_p_mean, 1),
            "tropPrecipMeanMm": round(trop_p, 1),
            "subtropPrecipMeanMm": round(subtrop_p, 1),
            "minElevM": int(elev_i16.min()),
            "maxElevM": int(elev_i16.max()),
            "buildSec": round(time.perf_counter() - t0, 2),
        },
    }
    (out_dir / "world_tectonic.json").write_text(
        json.dumps(meta_json, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(meta_json["metrics"], ensure_ascii=False))


def main():
    p = argparse.ArgumentParser(description="Saf tektonik + iklim + havza gezegen üreticisi")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--plates", type=int, default=12)
    p.add_argument("--myr", type=float, default=150.0)
    p.add_argument("--sea-level", type=float, default=0.0)
    p.add_argument("--tilt", type=float, default=23.4)
    p.add_argument("--erosion", type=int, default=35)
    p.add_argument("--width", type=int, default=2048)
    p.add_argument("--height", type=int, default=1024)
    p.add_argument("--out", type=str, default=str(DEFAULT_OUT))
    args = p.parse_args()
    build_planet(args)


if __name__ == "__main__":
    main()
