"""Export active G0 (v0.5) Weavers world map to 2D DXF/DWG in kilometers (Z = 0.0).

Uses exact Miller cylindrical projection matching `public/src/flatProj.js` scaled
to planetary radius R = 6371.0 km, extracts coastlines, elevation contours,
bathymetry, thinned river centerlines, country borders, forest/snow limits,
graticule, scale bar, and country labels, and writes an AC1009 (R12) DXF with
all Z coordinates strictly set to 0.0 plus a raster vector preview PNG.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw

R_KM = 6371.0
FLAT_W = 4096.0
FLAT_H = 2160.0
FLAT_YMAX = math.pi * FLAT_H / FLAT_W


def miller_y_unit(phi_rad: float) -> float:
    return 1.25 * math.log(math.tan(math.pi / 4.0 + 0.4 * phi_rad))


M_POLE = miller_y_unit(math.pi / 2.0)


def lat_lon_to_km(lat_deg: float, lon_deg: float) -> tuple[float, float]:
    lon = max(-math.pi, min(math.pi, math.radians(lon_deg)))
    lat = max(-math.pi / 2.0 + 1e-5, min(math.pi / 2.0 - 1e-5, math.radians(lat_deg)))
    x_km = lon * R_KM
    y_km = (FLAT_YMAX * miller_y_unit(lat) / M_POLE) * R_KM
    return x_km, y_km


def grid_to_km(r: float, c: float, width: int, height: int) -> tuple[float, float]:
    lon = ((c / width) - 0.5) * 2.0 * math.pi
    lat = (0.5 - (r / height)) * math.pi
    lat = max(-math.pi / 2.0 + 1e-5, min(math.pi / 2.0 - 1e-5, lat))
    x_km = lon * R_KM
    y_km = (FLAT_YMAX * miller_y_unit(lat) / M_POLE) * R_KM
    return x_km, y_km


def polyline_length_km(pts: list[tuple[float, float]]) -> float:
    if len(pts) < 2:
        return 0.0
    total = 0.0
    for i in range(len(pts) - 1):
        dx = pts[i + 1][0] - pts[i][0]
        dy = pts[i + 1][1] - pts[i][1]
        total += math.hypot(dx, dy)
    return total


def rdp_simplify(pts: list[tuple[float, float]], eps: float) -> list[tuple[float, float]]:
    if len(pts) <= 2 or eps <= 0.0:
        return pts
    closed = (pts[0] == pts[-1]) and len(pts) > 3
    work = pts[:-1] if closed else pts
    n = len(work)
    if n <= 2:
        return pts

    keep = np.zeros(n, dtype=bool)
    keep[0] = True
    keep[-1] = True
    stack: list[tuple[int, int]] = [(0, n - 1)]

    while stack:
        i0, i1 = stack.pop()
        if i1 - i0 <= 1:
            continue
        x0, y0 = work[i0]
        x1, y1 = work[i1]
        dx = x1 - x0
        dy = y1 - y0
        seg_len = math.hypot(dx, dy)

        max_d = -1.0
        max_idx = -1
        if seg_len < 1e-9:
            for k in range(i0 + 1, i1):
                d = math.hypot(work[k][0] - x0, work[k][1] - y0)
                if d > max_d:
                    max_d = d
                    max_idx = k
        else:
            for k in range(i0 + 1, i1):
                px, py = work[k]
                d = abs(dy * (px - x0) - dx * (py - y0)) / seg_len
                if d > max_d:
                    max_d = d
                    max_idx = k

        if max_d > eps and max_idx != -1:
            keep[max_idx] = True
            stack.append((i0, max_idx))
            stack.append((max_idx, i1))

    out = [work[i] for i in range(n) if keep[i]]
    if closed:
        if len(out) < 3:
            return []
        out.append(out[0])
    return out


# Marching Squares edge lookup for edges (0=top, 1=right, 2=bottom, 3=left)
_MS_TABLE: dict[int, list[tuple[int, int]]] = {
    0: [],
    1: [(3, 2)],
    2: [(2, 1)],
    3: [(3, 1)],
    4: [(0, 1)],
    5: [(3, 0), (2, 1)],  # saddle base
    6: [(0, 2)],
    7: [(3, 0)],
    8: [(3, 0)],
    9: [(0, 2)],
    10: [(3, 2), (0, 1)],  # saddle base
    11: [(0, 1)],
    12: [(3, 1)],
    13: [(2, 1)],
    14: [(3, 2)],
    15: [],
}


def extract_contours(field: np.ndarray, level: float) -> list[list[tuple[float, float]]]:
    """Vectorized Marching Squares returning chained (row, col) polylines."""
    v00 = field[:-1, :-1]  # TL (bit 8)
    v10 = field[:-1, 1:]   # TR (bit 4)
    v11 = field[1:, 1:]    # BR (bit 2)
    v01 = field[1:, :-1]   # BL (bit 1)

    b0 = (v00 >= level).astype(np.uint8)
    b1 = (v10 >= level).astype(np.uint8)
    b2 = (v11 >= level).astype(np.uint8)
    b3 = (v01 >= level).astype(np.uint8)
    cases = (b0 << 3) | (b1 << 2) | (b2 << 1) | b3

    rows_nz, cols_nz = np.nonzero((cases != 0) & (cases != 15))
    if len(rows_nz) == 0:
        return []

    def interp(va: float, vb: float) -> float:
        denom = vb - va
        if abs(denom) < 1e-12:
            return 0.5
        t = (level - va) / denom
        return 0.0 if t < 0.0 else (1.0 if t > 1.0 else float(t))

    segments: list[tuple[tuple[float, float], tuple[float, float]]] = []
    f_arr = field
    for r_i, c_i in zip(rows_nz.tolist(), cols_nz.tolist()):
        case = int(cases[r_i, c_i])
        tl = float(f_arr[r_i, c_i])
        tr = float(f_arr[r_i, c_i + 1])
        br = float(f_arr[r_i + 1, c_i + 1])
        bl = float(f_arr[r_i + 1, c_i])

        if case == 5:
            center = 0.25 * (tl + tr + br + bl)
            pairs = [(3, 0), (2, 1)] if center >= level else [(3, 2), (0, 1)]
        elif case == 10:
            center = 0.25 * (tl + tr + br + bl)
            pairs = [(3, 2), (0, 1)] if center >= level else [(3, 0), (2, 1)]
        else:
            pairs = _MS_TABLE[case]

        for e0, e1 in pairs:
            pts_e = []
            for e in (e0, e1):
                if e == 0:
                    pts_e.append((float(r_i), c_i + interp(tl, tr)))
                elif e == 1:
                    pts_e.append((r_i + interp(tr, br), float(c_i + 1)))
                elif e == 2:
                    pts_e.append((float(r_i + 1), c_i + interp(bl, br)))
                else:
                    pts_e.append((r_i + interp(tl, bl), float(c_i)))
            if pts_e[0] != pts_e[1]:
                segments.append((pts_e[0], pts_e[1]))

    return chain_segments(segments)


def _pt_key(pt: tuple[float, float]) -> tuple[int, int]:
    return (int(round(pt[0] * 1000.0)), int(round(pt[1] * 1000.0)))


def chain_segments(
    segments: list[tuple[tuple[float, float], tuple[float, float]]]
) -> list[list[tuple[float, float]]]:
    if not segments:
        return []
    adj: dict[tuple[int, int], list[int]] = defaultdict(list)
    for idx, (p0, p1) in enumerate(segments):
        k0 = _pt_key(p0)
        k1 = _pt_key(p1)
        if k0 == k1:
            continue
        adj[k0].append(idx)
        adj[k1].append(idx)

    used = bytearray(len(segments))
    polylines: list[list[tuple[float, float]]] = []

    def next_unused(key: tuple[int, int]) -> int | None:
        for s_idx in adj.get(key, ()):
            if not used[s_idx]:
                return s_idx
        return None

    for start_idx in range(len(segments)):
        if used[start_idx]:
            continue
        used[start_idx] = 1
        p0, p1 = segments[start_idx]
        chain = [p0, p1]

        # Extend forward from chain[-1]
        while True:
            k_end = _pt_key(chain[-1])
            s_idx = next_unused(k_end)
            if s_idx is None:
                break
            used[s_idx] = 1
            a, b = segments[s_idx]
            ka = _pt_key(a)
            nxt = b if ka == k_end else a
            chain.append(nxt)
            if _pt_key(chain[-1]) == _pt_key(chain[0]) and len(chain) >= 3:
                chain[-1] = chain[0]
                break

        # Extend backward from chain[0] if open
        if _pt_key(chain[0]) != _pt_key(chain[-1]):
            front: list[tuple[float, float]] = []
            cur = chain[0]
            while True:
                k_start = _pt_key(cur)
                s_idx = next_unused(k_start)
                if s_idx is None:
                    break
                used[s_idx] = 1
                a, b = segments[s_idx]
                ka = _pt_key(a)
                nxt = b if ka == k_start else a
                front.append(nxt)
                cur = nxt
                if _pt_key(cur) == _pt_key(chain[-1]):
                    break
            if front:
                front.reverse()
                chain = front + chain

        if len(chain) >= 2:
            if _pt_key(chain[0]) == _pt_key(chain[-1]) and len(chain) >= 4:
                chain[-1] = chain[0]
            polylines.append(chain)

    return polylines


def zhang_suen_thin(binary_mask: np.ndarray) -> np.ndarray:
    """Fast vectorized Zhang-Suen morphological thinning on boolean mask."""
    img = binary_mask.astype(np.uint8).copy()
    changing = True
    iters = 0
    while changing and iters < 32:
        changing = False
        iters += 1
        for step in (0, 1):
            p2 = img[:-2, 1:-1]
            p3 = img[:-2, 2:]
            p4 = img[1:-1, 2:]
            p5 = img[2:, 2:]
            p6 = img[2:, 1:-1]
            p7 = img[2:, :-2]
            p8 = img[1:-1, :-2]
            p9 = img[:-2, :-2]
            center = img[1:-1, 1:-1]

            nb = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            transitions = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            )
            if step == 0:
                cond = (center == 1) & (nb >= 2) & (nb <= 6) & (transitions == 1) & ((p2 * p4 * p6) == 0) & ((p4 * p6 * p8) == 0)
            else:
                cond = (center == 1) & (nb >= 2) & (nb <= 6) & (transitions == 1) & ((p2 * p4 * p8) == 0) & ((p2 * p6 * p8) == 0)

            if np.any(cond):
                center[cond] = 0
                changing = True
    return img.astype(bool)


def trace_skeleton_branches(
    skel: np.ndarray,
    riv: np.ndarray,
) -> tuple[list[list[tuple[float, float]]], list[list[tuple[float, float]]]]:
    """Trace 8-connected skeleton pixels into smoothed river main & tributary branches."""
    h, w = skel.shape
    ys, xs = np.nonzero(skel)
    pix_set = set(zip(ys.tolist(), xs.tolist()))
    if not pix_set:
        return [], []

    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    nbrs: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for p in pix_set:
        r, c = p
        lst = []
        for dr, dc in offsets:
            nr = r + dr
            nc = (c + dc) % w
            if 0 <= nr < h and (nr, nc) in pix_set:
                lst.append((nr, nc))
        nbrs[p] = lst

    visited_edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    nodes = [p for p, lst in nbrs.items() if len(lst) != 2]
    branches: list[tuple[list[tuple[int, int]], float]] = []

    def edge_key(a: tuple[int, int], b: tuple[int, int]) -> tuple[tuple[int, int], tuple[int, int]]:
        return (a, b) if a <= b else (b, a)

    def trace_from(start: tuple[int, int], nxt: tuple[int, int]) -> None:
        ek = edge_key(start, nxt)
        if ek in visited_edges:
            return
        visited_edges.add(ek)
        path = [start, nxt]
        prev = start
        cur = nxt
        while len(nbrs[cur]) == 2:
            a, b = nbrs[cur]
            cand = b if a == prev else a
            ek2 = edge_key(cur, cand)
            if ek2 in visited_edges:
                break
            visited_edges.add(ek2)
            path.append(cand)
            prev = cur
            cur = cand
            if cur == start:
                break
        mean_riv = float(np.mean([riv[r, c] for r, c in path]))
        branches.append((path, mean_riv))

    for p in nodes:
        for nb in nbrs[p]:
            trace_from(p, nb)

    for p in list(pix_set):
        for nb in nbrs[p]:
            if edge_key(p, nb) not in visited_edges:
                trace_from(p, nb)

    main_lines: list[list[tuple[float, float]]] = []
    trib_lines: list[list[tuple[float, float]]] = []

    for path, mean_riv in branches:
        if len(path) < 3 and mean_riv < 90:
            continue
        # Unwrap periodic longitude across seam and convert to continuous (r, c)
        pts_rc: list[tuple[float, float]] = [(float(path[0][0]) + 0.5, float(path[0][1]) + 0.5)]
        for r, c in path[1:]:
            prev_c = pts_rc[-1][1] - 0.5
            dc = c - prev_c
            if dc > w * 0.5:
                c_adj = c - w
            elif dc < -w * 0.5:
                c_adj = c + w
            else:
                c_adj = float(c)
            pts_rc.append((float(r) + 0.5, float(c_adj) + 0.5))

        # 1-pass gentle smoothing preserving endpoints
        if len(pts_rc) >= 4:
            smoothed = [pts_rc[0]]
            for i in range(1, len(pts_rc) - 1):
                sr = 0.25 * pts_rc[i - 1][0] + 0.50 * pts_rc[i][0] + 0.25 * pts_rc[i + 1][0]
                sc = 0.25 * pts_rc[i - 1][1] + 0.50 * pts_rc[i][1] + 0.25 * pts_rc[i + 1][1]
                smoothed.append((sr, sc))
            smoothed.append(pts_rc[-1])
            pts_rc = smoothed

        # Clamp longitude unwrapped segments at 0..w bounds cleanly
        pts_km = [grid_to_km(r, max(0.0, min(float(w), c)), w, h) for r, c in pts_rc]
        pts_km = rdp_simplify(pts_km, eps=5.0)
        if len(pts_km) >= 2 and polyline_length_km(pts_km) >= 20.0:
            if mean_riv >= 105.0:
                main_lines.append(pts_km)
            else:
                trib_lines.append(pts_km)

    return main_lines, trib_lines


def extract_region_borders(
    reg: np.ndarray, elev: np.ndarray, width: int, height: int
) -> list[list[tuple[float, float]]]:
    """Extract land-to-land country boundary segments and chain/smooth them."""
    land = elev >= 0
    valid = (reg >= 1) & (reg <= 8) & land
    segments: list[tuple[tuple[float, float], tuple[float, float]]] = []

    # Horizontal boundaries between row r and row r+1 at col c..c+1
    diff_v = (
        valid[:-1, :]
        & valid[1:, :]
        & (reg[:-1, :] != reg[1:, :])
        & ((reg[:-1, :] <= 7) | (reg[1:, :] <= 7))
    )
    vr, vc = np.nonzero(diff_v)
    for r, c in zip(vr.tolist(), vc.tolist()):
        segments.append(((float(r + 1), float(c)), (float(r + 1), float(c + 1))))

    # Vertical boundaries between col c and col c+1 at row r..r+1
    diff_h = (
        valid[:, :-1]
        & valid[:, 1:]
        & (reg[:, :-1] != reg[:, 1:])
        & ((reg[:, :-1] <= 7) | (reg[:, 1:] <= 7))
    )
    hr, hc = np.nonzero(diff_h)
    for r, c in zip(hr.tolist(), hc.tolist()):
        segments.append(((float(r), float(c + 1)), (float(r + 1), float(c + 1))))

    chains = chain_segments(segments)
    out: list[list[tuple[float, float]]] = []
    for ch in chains:
        if len(ch) < 4:
            continue
        # 1-pass Laplacian smoothing on pixel boundary corners to remove staircase
        closed = ch[0] == ch[-1]
        if len(ch) >= 5:
            sm = [ch[0]]
            for i in range(1, len(ch) - 1):
                sm.append((
                    0.25 * ch[i - 1][0] + 0.5 * ch[i][0] + 0.25 * ch[i + 1][0],
                    0.25 * ch[i - 1][1] + 0.5 * ch[i][1] + 0.25 * ch[i + 1][1],
                ))
            sm.append(sm[0] if closed else ch[-1])
            ch = sm
        pts_km = [grid_to_km(r, c, width, height) for r, c in ch]
        pts_km = rdp_simplify(pts_km, eps=8.0)
        if len(pts_km) >= 2 and polyline_length_km(pts_km) >= 40.0:
            out.append(pts_km)
    return out


def project_and_filter(
    chains_rc: list[list[tuple[float, float]]],
    width: int,
    height: int,
    eps_km: float,
    min_len_km: float,
) -> list[list[tuple[float, float]]]:
    out: list[list[tuple[float, float]]] = []
    for ch in chains_rc:
        if len(ch) < 2:
            continue
        closed = ch[0] == ch[-1] and len(ch) >= 4
        pts_km = [grid_to_km(r, c, width, height) for r, c in ch]
        if closed:
            pts_km[-1] = pts_km[0]
        simp = rdp_simplify(pts_km, eps=eps_km)
        if len(simp) < (4 if closed else 2):
            continue
        if polyline_length_km(simp) < min_len_km:
            continue
        out.append(simp)
    return out


def build_frame_and_graticule() -> tuple[
    list[list[tuple[float, float]]],
    list[tuple[tuple[float, float], tuple[float, float]]],
    list[tuple[float, float, str, float, int]],
]:
    """Return polylines, lines, and labels=(x, y, text, height, halign) for frame/grid/scalebar."""
    x_min, _ = lat_lon_to_km(0.0, -180.0)
    x_max, _ = lat_lon_to_km(0.0, 180.0)
    _, y_min = lat_lon_to_km(-90.0, 0.0)
    _, y_max = lat_lon_to_km(90.0, 0.0)

    polys: list[list[tuple[float, float]]] = [
        [(x_min, y_min), (x_max, y_min), (x_max, y_max), (x_min, y_max), (x_min, y_min)]
    ]
    lines: list[tuple[tuple[float, float], tuple[float, float]]] = []
    labels: list[tuple[float, float, str, float, int]] = []

    # 15 deg meridians (-165..165 inside frame)
    for lon_deg in range(-165, 180, 15):
        xk, _ = lat_lon_to_km(0.0, float(lon_deg))
        lines.append(((xk, y_min), (xk, y_max)))
        if lon_deg % 30 == 0:
            lbl = "0°" if lon_deg == 0 else (f"{abs(lon_deg)}°B" if lon_deg < 0 else f"{lon_deg}°D")
            labels.append((xk, y_max + 220.0, lbl, 180.0, 1))

    # 15 deg parallels (-75..75)
    for lat_deg in range(-75, 90, 15):
        _, yk = lat_lon_to_km(float(lat_deg), 0.0)
        lines.append(((x_min, yk), (x_max, yk)))
        lbl = "0° EKV" if lat_deg == 0 else (f"{abs(lat_deg)}°G" if lat_deg < 0 else f"{lat_deg}°K")
        labels.append((x_min - 240.0, yk, lbl, 180.0, 2))

    # 0 - 1000 - 2500 - 5000 km scale bar below southern border
    sb_y = y_min - 650.0
    sb_h = 140.0
    sb_x0 = -2500.0
    ticks = [0.0, 1000.0, 2500.0, 5000.0]
    lines.append(((sb_x0, sb_y), (sb_x0 + 5000.0, sb_y)))
    lines.append(((sb_x0, sb_y + sb_h), (sb_x0 + 5000.0, sb_y + sb_h)))
    for t in ticks:
        xt = sb_x0 + t
        lines.append(((xt, sb_y), (xt, sb_y + sb_h)))
        lbl = f"{int(t)} km" if t == 5000.0 else f"{int(t)}"
        labels.append((xt, sb_y - 260.0, lbl, 180.0, 1))
    labels.append((0.0, sb_y + 240.0, "AG CAGI DUNYA HARITASI · MILLER KILOMETRE (1 BIRIM = 1 KM, Z=0)", 220.0, 1))

    return polys, lines, labels


def dxf_unicode_escape(text: str) -> str:
    out = []
    for ch in text:
        code = ord(ch)
        if code < 128:
            out.append(ch)
        else:
            out.append(f"\\U+{code:04X}")
    return "".join(out)


def write_r12_dxf(
    path: str,
    layers: list[tuple[str, int]],
    poly_by_layer: dict[str, list[list[tuple[float, float]]]],
    lines_by_layer: dict[str, list[tuple[tuple[float, float], tuple[float, float]]]],
    circles_by_layer: dict[str, list[tuple[float, float, float]]],
    texts_by_layer: dict[str, list[tuple[float, float, str, float, int]]],
    ext_min: tuple[float, float],
    ext_max: tuple[float, float],
) -> int:
    """Write strictly 2D AC1009 (R12) DXF where every vertex & entity has Z = 0.0."""
    buf: list[str] = []
    add = buf.append

    def w(code: int | str, val: object) -> None:
        add(f"{code}\n{val}\n")

    # HEADER
    w(0, "SECTION")
    w(2, "HEADER")
    w(9, "$ACADVER"); w(1, "AC1009")
    w(9, "$INSUNITS"); w(70, 7)       # Kilometers
    w(9, "$MEASUREMENT"); w(70, 1)    # Metric
    w(9, "$LUNITS"); w(70, 2)         # Decimal
    w(9, "$ELEVATION"); w(40, "0.0")
    w(9, "$EXTMIN"); w(10, f"{ext_min[0]:.4f}"); w(20, f"{ext_min[1]:.4f}"); w(30, "0.0")
    w(9, "$EXTMAX"); w(10, f"{ext_max[0]:.4f}"); w(20, f"{ext_max[1]:.4f}"); w(30, "0.0")
    w(0, "ENDSEC")

    # TABLES
    w(0, "SECTION")
    w(2, "TABLES")

    w(0, "TABLE")
    w(2, "LTYPE")
    w(70, 1)
    w(0, "LTYPE")
    w(2, "CONTINUOUS")
    w(70, 0)
    w(3, "Solid line")
    w(72, 65)
    w(73, 0)
    w(40, "0.0")
    w(0, "ENDTAB")

    w(0, "TABLE")
    w(2, "LAYER")
    w(70, len(layers))
    for lname, aci in layers:
        w(0, "LAYER")
        w(2, lname)
        w(70, 0)
        w(62, aci)
        w(6, "CONTINUOUS")
    w(0, "ENDTAB")

    w(0, "TABLE")
    w(2, "STYLE")
    w(70, 1)
    w(0, "STYLE")
    w(2, "STANDARD")
    w(70, 0)
    w(40, "0.0")
    w(41, "1.0")
    w(50, "0.0")
    w(71, 0)
    w(42, "100.0")
    w(3, "txt")
    w(4, "")
    w(0, "ENDTAB")

    w(0, "ENDSEC")

    # ENTITIES
    w(0, "SECTION")
    w(2, "ENTITIES")

    ent_count = 0

    for lname, _ in layers:
        for pts in poly_by_layer.get(lname, ()):
            if len(pts) < 2:
                continue
            closed = pts[0] == pts[-1] and len(pts) >= 4
            emit_pts = pts[:-1] if closed else pts
            if len(emit_pts) < (3 if closed else 2):
                continue
            w(0, "POLYLINE")
            w(8, lname)
            w(66, 1)
            w(10, "0.0"); w(20, "0.0"); w(30, "0.0")
            w(70, 1 if closed else 0)
            for x, y in emit_pts:
                w(0, "VERTEX")
                w(8, lname)
                w(10, f"{x:.4f}")
                w(20, f"{y:.4f}")
                w(30, "0.0")
            w(0, "SEQEND")
            w(8, lname)
            ent_count += 1

        for (x0, y0), (x1, y1) in lines_by_layer.get(lname, ()):
            w(0, "LINE")
            w(8, lname)
            w(10, f"{x0:.4f}"); w(20, f"{y0:.4f}"); w(30, "0.0")
            w(11, f"{x1:.4f}"); w(21, f"{y1:.4f}"); w(31, "0.0")
            ent_count += 1

        for cx, cy, rad in circles_by_layer.get(lname, ()):
            w(0, "CIRCLE")
            w(8, lname)
            w(10, f"{cx:.4f}"); w(20, f"{cy:.4f}"); w(30, "0.0")
            w(40, f"{rad:.4f}")
            ent_count += 1

        for tx, ty, txt, h_txt, halign in texts_by_layer.get(lname, ()):
            esc = dxf_unicode_escape(txt)
            w(0, "TEXT")
            w(8, lname)
            w(10, f"{tx:.4f}"); w(20, f"{ty:.4f}"); w(30, "0.0")
            w(40, f"{h_txt:.2f}")
            w(1, esc)
            w(72, halign)
            w(73, 2)  # middle vertical align
            w(11, f"{tx:.4f}"); w(21, f"{ty:.4f}"); w(31, "0.0")
            ent_count += 1

    w(0, "ENDSEC")
    w(0, "EOF")

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="ascii", newline="\n") as f:
        f.write("".join(buf))
    return ent_count


def render_preview_png(
    out_png: str,
    poly_by_layer: dict[str, list[list[tuple[float, float]]]],
    lines_by_layer: dict[str, list[tuple[tuple[float, float], tuple[float, float]]]],
    circles_by_layer: dict[str, list[tuple[float, float, float]]],
    texts_by_layer: dict[str, list[tuple[float, float, str, float, int]]],
) -> None:
    pw, ph = 2048, 1200
    x0, x1 = -21500.0, 21500.0
    y0, y1 = -12200.0, 11400.0

    def to_px(x: float, y: float) -> tuple[float, float]:
        px = (x - x0) / (x1 - x0) * (pw - 1)
        py = (y1 - y) / (y1 - y0) * (ph - 1)
        return px, py

    img = Image.new("RGB", (pw, ph), (12, 16, 24))
    draw = ImageDraw.Draw(img)

    palette = {
        "00_CERCEVE_IZGARA": ((58, 68, 86), 1),
        "03_BATIMETRI": ((38, 92, 148), 1),
        "07_KAR_BUZ_SINIRI": ((170, 200, 224), 1),
        "06_ORMAN_SINIRI": ((52, 138, 88), 1),
        "02_KOT_ARA_500M": ((132, 114, 78), 1),
        "02_KOT_ANA_1000M": ((196, 152, 92), 1),
        "04_NEHIR_KOL": ((68, 178, 210), 1),
        "04_NEHIR_ANA": ((96, 224, 242), 2),
        "05_ULKE_SINIRLARI": ((224, 96, 84), 2),
        "01_KIYI_CIZGISI": ((244, 244, 238), 2),
        "08_ULKE_ETIKETLERI": ((250, 224, 120), 2),
    }

    draw_order = [
        "00_CERCEVE_IZGARA",
        "03_BATIMETRI",
        "07_KAR_BUZ_SINIRI",
        "06_ORMAN_SINIRI",
        "02_KOT_ARA_500M",
        "02_KOT_ANA_1000M",
        "04_NEHIR_KOL",
        "04_NEHIR_ANA",
        "05_ULKE_SINIRLARI",
        "01_KIYI_CIZGISI",
        "08_ULKE_ETIKETLERI",
    ]

    for lname in draw_order:
        col, width = palette.get(lname, ((200, 200, 200), 1))
        for pts in poly_by_layer.get(lname, ()):
            pxs = [to_px(x, y) for x, y in pts]
            if len(pxs) >= 2:
                draw.line(pxs, fill=col, width=width)
        for p0, p1 in lines_by_layer.get(lname, ()):
            draw.line([to_px(*p0), to_px(*p1)], fill=col, width=width)
        for cx, cy, rad in circles_by_layer.get(lname, ()):
            px, py = to_px(cx, cy)
            r_px = max(3.0, rad / (x1 - x0) * pw)
            draw.ellipse([px - r_px, py - r_px, px + r_px, py + r_px], outline=col, width=2)
        for tx, ty, txt, _, _ in texts_by_layer.get(lname, ()):
            px, py = to_px(tx, ty)
            draw.text((px - 22, py - 14), txt, fill=col)

    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    img.save(out_png)


def main() -> int:
    parser = argparse.ArgumentParser(description="Export Weavers G0 map to DXF (kilometers, Z=0)")
    parser.add_argument(
        "--data-dir",
        default=r"C:\Users\yurda\Desktop\Antigravity\Weavers\web\public\data",
        help="Path to G0 data directory containing world_meta.json and binary grids",
    )
    parser.add_argument("--out-dxf", required=True, help="Output AC1009 DXF file path")
    parser.add_argument("--preview-png", default="", help="Optional raster vector preview PNG path")
    args = parser.parse_args()

    t0 = time.time()
    meta_path = os.path.join(args.data_dir, "world_meta.json")
    with open(meta_path, encoding="utf-8") as f:
        world_meta = json.load(f)

    W = int(world_meta["width"])
    H = int(world_meta["height"])
    elev = np.fromfile(os.path.join(args.data_dir, "planet_elev.i16"), dtype="<i2").reshape(H, W)
    meta = np.fromfile(os.path.join(args.data_dir, "planet_meta.u8"), dtype=np.uint8).reshape(H, W, 4)
    riv = np.fromfile(os.path.join(args.data_dir, "planet_river.u8"), dtype=np.uint8).reshape(H, W)

    elev_f = elev.astype(np.float32)
    reg = meta[:, :, 0]
    forest_f = np.where(elev >= 0, meta[:, :, 1].astype(np.float32), 0.0)
    snow_f = meta[:, :, 3].astype(np.float32)

    poly_by_layer: dict[str, list[list[tuple[float, float]]]] = defaultdict(list)
    lines_by_layer: dict[str, list[tuple[tuple[float, float], tuple[float, float]]]] = defaultdict(list)
    circles_by_layer: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    texts_by_layer: dict[str, list[tuple[float, float, str, float, int]]] = defaultdict(list)

    # 00: Frame, 15 deg graticule, scale bar
    frame_polys, frame_lines, frame_labels = build_frame_and_graticule()
    poly_by_layer["00_CERCEVE_IZGARA"].extend(frame_polys)
    lines_by_layer["00_CERCEVE_IZGARA"].extend(frame_lines)
    texts_by_layer["00_CERCEVE_IZGARA"].extend(frame_labels)

    # 01: Coastline (0.0 m)
    coast_rc = extract_contours(elev_f, 0.0)
    poly_by_layer["01_KIYI_CIZGISI"] = project_and_filter(coast_rc, W, H, eps_km=4.0, min_len_km=15.0)

    # 02: Major and minor land contours
    for lvl in (1000.0, 2000.0, 3000.0, 4000.0):
        ch = extract_contours(elev_f, lvl)
        poly_by_layer["02_KOT_ANA_1000M"].extend(project_and_filter(ch, W, H, eps_km=10.0, min_len_km=40.0))

    for lvl in (250.0, 500.0, 1500.0, 2500.0, 3500.0):
        ch = extract_contours(elev_f, lvl)
        poly_by_layer["02_KOT_ARA_500M"].extend(project_and_filter(ch, W, H, eps_km=14.0, min_len_km=50.0))

    # 03: Ocean bathymetry
    for lvl in (-200.0, -1000.0, -3000.0, -5000.0):
        ch = extract_contours(elev_f, lvl)
        poly_by_layer["03_BATIMETRI"].extend(project_and_filter(ch, W, H, eps_km=18.0, min_len_km=80.0))

    # 04: Rivers (Zhang-Suen skeletonization + branch tracing)
    riv_mask = (riv >= 55) & (elev >= 0)  # delta kanalları (deniz hücresi) nehir dokusunda; yalnız kara nehri
    skel = zhang_suen_thin(riv_mask)
    riv_main, riv_trib = trace_skeleton_branches(skel, riv)
    poly_by_layer["04_NEHIR_ANA"] = riv_main
    poly_by_layer["04_NEHIR_KOL"] = riv_trib

    # 05: Country land borders
    poly_by_layer["05_ULKE_SINIRLARI"] = extract_region_borders(reg, elev, W, H)

    # 06: Forest canopy bounds
    forest_rc = extract_contours(forest_f, 110.0)
    poly_by_layer["06_ORMAN_SINIRI"] = project_and_filter(forest_rc, W, H, eps_km=18.0, min_len_km=80.0)

    # 07: Snow / ice bounds
    snow_rc = extract_contours(snow_f, 110.0)
    poly_by_layer["07_KAR_BUZ_SINIRI"] = project_and_filter(snow_rc, W, H, eps_km=18.0, min_len_km=80.0)

    # 08: Country & unknown region labels/markers
    for c in world_meta.get("countries", ()):
        xk, yk = lat_lon_to_km(float(c["centerLat"]), float(c["centerLon"]))
        circles_by_layer["08_ULKE_ETIKETLERI"].append((xk, yk, 80.0))
        texts_by_layer["08_ULKE_ETIKETLERI"].append((xk, yk + 190.0, c["name"], 240.0, 1))
    for u in world_meta.get("unknownRegions", ()):
        xk, yk = lat_lon_to_km(float(u["lat"]), float(u["lon"]))
        circles_by_layer["08_ULKE_ETIKETLERI"].append((xk, yk, 80.0))
        texts_by_layer["08_ULKE_ETIKETLERI"].append((xk, yk + 190.0, u["name"], 200.0, 1))

    layers = [
        ("00_CERCEVE_IZGARA", 8),
        ("01_KIYI_CIZGISI", 7),
        ("02_KOT_ANA_1000M", 30),
        ("02_KOT_ARA_500M", 42),
        ("03_BATIMETRI", 150),
        ("04_NEHIR_ANA", 140),
        ("04_NEHIR_KOL", 132),
        ("05_ULKE_SINIRLARI", 1),
        ("06_ORMAN_SINIRI", 94),
        ("07_KAR_BUZ_SINIRI", 9),
        ("08_ULKE_ETIKETLERI", 2),
    ]

    ext_min = (-21500.0, -11600.0)
    ext_max = (21000.0, 11000.0)
    ent_count = write_r12_dxf(
        args.out_dxf,
        layers,
        poly_by_layer,
        lines_by_layer,
        circles_by_layer,
        texts_by_layer,
        ext_min,
        ext_max,
    )

    if args.preview_png:
        render_preview_png(
            args.preview_png,
            poly_by_layer,
            lines_by_layer,
            circles_by_layer,
            texts_by_layer,
        )

    dt = time.time() - t0
    print(f"DXF_OK entities={ent_count} elapsed={dt:.2f}s path={args.out_dxf}")
    for lname, _ in layers:
        np_cnt = len(poly_by_layer.get(lname, ()))
        nl_cnt = len(lines_by_layer.get(lname, ()))
        nc_cnt = len(circles_by_layer.get(lname, ()))
        nt_cnt = len(texts_by_layer.get(lname, ()))
        print(f"  {lname}: polys={np_cnt} lines={nl_cnt} circles={nc_cnt} texts={nt_cnt}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
