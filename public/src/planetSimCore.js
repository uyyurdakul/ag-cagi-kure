// Tarayıcı içi saf tektonik evrim + küresel akışkan atmosfer çekirdeği.
// Sıfır DOM, sıfır WebGL, sıfır sabit senaryolu fırtına havuzu (SPAWN_POOLS yok).
// Tüm bulutlar, siklonlar, rüzgârlar, yağış/kar, toz fırtınaları ve dalma-batma
// püskürmeleri yerel fizik alanlarından kendiliğinden doğar.

export const ATMO_W = 128;
export const ATMO_H = 64;
export const GEOL_W = 256;
export const GEOL_H = 128;
export const REFINE_W = 512;
export const REFINE_H = 256;

const DEG2RAD = Math.PI / 180;
const RAD2DEG = 180 / Math.PI;
const TAU = Math.PI * 2;

function clamp(v, a, b) { return v < a ? a : (v > b ? b : v); }
function smoothstep(e0, e1, x) {
  let d = e1 - e0;
  if (Math.abs(d) < 1e-6) d = d >= 0 ? 1e-6 : -1e-6;
  const t = clamp((x - e0) / d, 0, 1);
  return t * t * (3 - 2 * t);
}

// Deterministik Mulberry32 PRNG
function mulberry32(seed) {
  let a = (seed >>> 0) || 1;
  return function () {
    a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function hash3(ix, iy, iz, seed) {
  let n = (Math.imul(ix, 374761393) + Math.imul(iy, 668265263) + Math.imul(iz, 1442695041) + Math.imul(seed, 1664525)) | 0;
  n = Math.imul(n ^ (n >>> 13), 1274126177);
  n = (n ^ (n >>> 16)) >>> 0;
  return n / 4294967295;
}

function vnoise3(x, y, z, freq, seed) {
  const sx = x * freq + 13.7 * ((seed % 17) + 1);
  const sy = y * freq + 29.3 * ((seed % 11) + 1);
  const sz = z * freq + 41.1 * ((seed % 13) + 1);
  const ix = Math.floor(sx), iy = Math.floor(sy), iz = Math.floor(sz);
  const fx = sx - ix, fy = sy - iy, fz = sz - iz;
  const ux = fx * fx * (3 - 2 * fx);
  const uy = fy * fy * (3 - 2 * fy);
  const uz = fz * fz * (3 - 2 * fz);
  const c000 = hash3(ix, iy, iz, seed), c100 = hash3(ix + 1, iy, iz, seed);
  const c010 = hash3(ix, iy + 1, iz, seed), c110 = hash3(ix + 1, iy + 1, iz, seed);
  const c001 = hash3(ix, iy, iz + 1, seed), c101 = hash3(ix + 1, iy, iz + 1, seed);
  const c011 = hash3(ix, iy + 1, iz + 1, seed), c111 = hash3(ix + 1, iy + 1, iz + 1, seed);
  const x00 = c000 + (c100 - c000) * ux, x10 = c010 + (c110 - c010) * ux;
  const x01 = c001 + (c101 - c001) * ux, x11 = c011 + (c111 - c011) * ux;
  const y0 = x00 + (x10 - x00) * uy, y1 = x01 + (x11 - x01) * uy;
  return y0 + (y1 - y0) * uz;
}

function fbm3(x, y, z, baseFreq, oct, seed) {
  let val = 0, amp = 0.5, norm = 0, f = baseFreq;
  for (let o = 0; o < oct; o++) {
    val += vnoise3(x, y, z, f, seed + o * 97) * amp;
    norm += amp; amp *= 0.5; f *= 2.07;
  }
  return val / norm;
}

function ridged3(x, y, z, baseFreq, oct, seed) {
  let val = 0, amp = 0.55, w = 1, norm = 0, f = baseFreq;
  for (let o = 0; o < oct; o++) {
    const n = vnoise3(x, y, z, f, seed + o * 131);
    const t = 2 * n - 1;
    let r = 1 - Math.sqrt(t * t + 0.004);
    r = r * r;
    val += r * w * amp;
    w = clamp(r * 1.4, 0.25, 1.0);
    norm += amp; amp *= 0.48; f *= 2.13;
  }
  return val / norm;
}

function normVec3(v) {
  const l = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0] / l, v[1] / l, v[2] / l];
}

function cross3(a, b) {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

function rotMat(axis, ang) {
  const [kx, ky, kz] = normVec3(axis);
  const c = Math.cos(ang), s = Math.sin(ang), oc = 1 - c;
  return [
    c + kx * kx * oc, kx * ky * oc - kz * s, kx * kz * oc + ky * s,
    ky * kx * oc + kz * s, c + ky * ky * oc, ky * kz * oc - kx * s,
    kz * kx * oc - ky * s, kz * ky * oc + kx * s, c + kz * kz * oc
  ];
}

function smoothBox(src, w, h, passes) {
  let cur = new Float32Array(src);
  let nxt = new Float32Array(w * h);
  for (let p = 0; p < passes; p++) {
    for (let y = 0; y < h; y++) {
      const ym = y > 0 ? y - 1 : 0;
      const yp = y + 1 < h ? y + 1 : h - 1;
      const row = y * w, rm = ym * w, rp = yp * w;
      for (let x = 0; x < w; x++) {
        const xm = x > 0 ? x - 1 : w - 1;
        const xp = x + 1 < w ? x + 1 : 0;
        nxt[row + x] = 0.5 * cur[row + x] + 0.125 * (cur[row + xm] + cur[row + xp] + cur[rm + x] + cur[rp + x]);
      }
    }
    const tmp = cur; cur = nxt; nxt = tmp;
  }
  return cur;
}

// Bilinear yeniden örnekleme
function resampleGrid(src, sw, sh, dw, dh) {
  if (sw === dw && sh === dh) return new Float32Array(src);
  const dst = new Float32Array(dw * dh);
  const rx = sw / dw, ry = sh / dh;
  for (let y = 0; y < dh; y++) {
    const gy = (y + 0.5) * ry - 0.5;
    const y0 = clamp(Math.floor(gy), 0, sh - 1);
    const y1 = Math.min(sh - 1, y0 + 1);
    const fy = clamp(gy - y0, 0, 1);
    for (let x = 0; x < dw; x++) {
      const gx = (x + 0.5) * rx - 0.5;
      const ix = Math.floor(gx);
      const x0 = ((ix % sw) + sw) % sw;
      const x1 = (x0 + 1) % sw;
      const fx = gx - ix;
      const v00 = src[y0 * sw + x0], v10 = src[y0 * sw + x1];
      const v01 = src[y1 * sw + x0], v11 = src[y1 * sw + x1];
      dst[y * dw + x] = (v00 * (1 - fx) + v10 * fx) * (1 - fy) + (v01 * (1 - fx) + v11 * fx) * fy;
    }
  }
  return dst;
}

// Küre birim vektör önbelleği
function makeSphereCache(w, h) {
  const n = w * h;
  const px = new Float32Array(n), py = new Float32Array(n), pz = new Float32Array(n);
  const lat = new Float32Array(h), lon = new Float32Array(w);
  for (let x = 0; x < w; x++) lon[x] = ((x + 0.5) / w) * TAU - Math.PI;
  for (let y = 0; y < h; y++) {
    const la = Math.PI * 0.5 - ((y + 0.5) / h) * Math.PI;
    lat[y] = la;
    const cl = Math.cos(la), sl = Math.sin(la);
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      px[i] = cl * Math.sin(lon[x]);
      py[i] = sl;
      pz[i] = cl * Math.cos(lon[x]);
    }
  }
  return { px, py, pz, lat, lon };
}

// Öncelikli Taşma (Priority-Flood) ikili min-yığını
class MinHeap {
  constructor() { this.z = []; this.i = []; }
  get size() { return this.z.length; }
  push(zVal, idxVal) {
    const z = this.z, idx = this.i;
    let k = z.length;
    z.push(zVal); idx.push(idxVal);
    while (k > 0) {
      const p = (k - 1) >> 1;
      if (z[p] <= zVal) break;
      z[k] = z[p]; idx[k] = idx[p];
      k = p;
    }
    z[k] = zVal; idx[k] = idxVal;
  }
  pop() {
    const z = this.z, idx = this.i;
    const topZ = z[0], topI = idx[0];
    const lastZ = z.pop(), lastI = idx.pop();
    const n = z.length;
    if (n > 0) {
      let k = 0;
      while (true) {
        let l = (k << 1) + 1;
        if (l >= n) break;
        let r = l + 1, s = (r < n && z[r] < z[l]) ? r : l;
        if (z[s] >= lastZ) break;
        z[k] = z[s]; idx[k] = idx[s];
        k = s;
      }
      z[k] = lastZ; idx[k] = lastI;
    }
    return [topZ, topI];
  }
}

export function createPlanetSimCore() {
  const sphereCache = {
    [ATMO_W]: makeSphereCache(ATMO_W, ATMO_H),
    [GEOL_W]: makeSphereCache(GEOL_W, GEOL_H),
    [REFINE_W]: makeSphereCache(REFINE_W, REFINE_H)
  };

  let params = {
    seed: 42,
    plates: 12,
    myr: 150.0,
    seaLevelM: 0.0,
    axialTiltDeg: 23.4,
    erosionSteps: 35
  };

  let setup = null;
  let fragCache = null; // 256x128 T=0 kıta parçaları önbelleği
  let refineFragCache = null; // 512x256 T=0 kıta parçaları önbelleği

  // Aktif küresel saat
  let dayOfYear = 18;
  let hourOfDay = 12.0;

  // 128x64 akışkan atmosfer durum dizileri
  const N = ATMO_W * ATMO_H;
  const temp = new Float32Array(N);
  const press = new Float32Array(N);
  const uWind = new Float32Array(N);
  const vWind = new Float32Array(N);
  const vapor = new Float32Array(N);
  const cloud = new Float32Array(N);
  const precip = new Float32Array(N);
  const dustAsh = new Float32Array(N);
  const snowPack = new Float32Array(N);
  const soilMoist = new Float32Array(N);
  const stormErupt = new Float32Array(N);

  const tmpA = new Float32Array(N);
  const tmpB = new Float32Array(N);
  const tmpC = new Float32Array(N);
  const tmpD = new Float32Array(N);

  // Atmosferin üzerinde aktığı topoğrafik taban (128x64)
  const atmoElev = new Float32Array(N);
  const atmoDzDx = new Float32Array(N);
  const atmoDzDy = new Float32Array(N);
  const atmoArid = new Float32Array(N);
  const atmoInland = new Float32Array(N);
  const atmoVolc = new Float32Array(N);

  // Dalma-batma volkanik baca döngüsü (organik magma basıncı)
  let vents = []; // { lat, lon, stress, erupting, eruptHoursLeft }

  // Küreye aktarılacak RGBA paketler
  const atmoRgba = new Uint8Array(N * 4);
  const windRgba = new Uint8Array(N * 4);
  let lastMetrics = {
    landPct: 28.0, desertLandPct: 12.0, forestLandPct: 30.0,
    minElevM: -7500, maxElevM: 4500, landPrecipMeanMm: 780,
    activeSystems: 0
  };

  // --- Süperkıta & Levha Başlatma ---
  function supercontinentField(x, y, z, seed, cVec) {
    const up = [0, 1, 0];
    let east = cross3(up, cVec);
    east = normVec3(east);
    const north = cross3(cVec, east);
    const lobes = [
      [cVec, 0.96],
      [normVec3([cVec[0] + east[0] * 0.56 + north[0] * 0.30, cVec[1] + east[1] * 0.56 + north[1] * 0.30, cVec[2] + east[2] * 0.56 + north[2] * 0.30]), 0.66],
      [normVec3([cVec[0] - east[0] * 0.48 - north[0] * 0.36, cVec[1] - east[1] * 0.48 - north[1] * 0.36, cVec[2] - east[2] * 0.48 - north[2] * 0.36]), 0.68],
      [normVec3([cVec[0] + east[0] * 0.22 - north[0] * 0.56, cVec[1] + east[1] * 0.22 - north[1] * 0.56, cVec[2] + east[2] * 0.22 - north[2] * 0.56]), 0.56]
    ];
    let best = -2.0;
    for (let k = 0; k < lobes.length; k++) {
      const lv = lobes[k][0], rad = lobes[k][1];
      const dot = clamp(x * lv[0] + y * lv[1] + z * lv[2], -1, 1);
      const val = rad - Math.acos(dot);
      if (val > best) best = val;
    }
    const cn = (fbm3(x, y, z, 2.8, 4, seed + 19) - 0.5) * 0.42;
    const fn = (fbm3(x, y, z, 9.2, 3, seed + 53) - 0.5) * 0.11;
    return best + cn + fn;
  }

  function buildSetup(seed, totalPlates) {
    const rng = mulberry32(seed);
    const nCont = Math.max(5, Math.floor(totalPlates / 2));
    const nOcean = Math.max(3, totalPlates - nCont);
    const lat0 = (4 + rng() * 14) * DEG2RAD;
    const lon0 = (-14 + rng() * 28) * DEG2RAD;
    const cVec = [Math.cos(lat0) * Math.sin(lon0), Math.sin(lat0), Math.cos(lat0) * Math.cos(lon0)];

    const sc = sphereCache[GEOL_W];
    const contCands = [], oceanCands = [];
    for (let i = 0; i < GEOL_W * GEOL_H; i++) {
      const s0 = supercontinentField(sc.px[i], sc.py[i], sc.pz[i], seed, cVec);
      if (s0 > 0.10) contCands.push([sc.px[i], sc.py[i], sc.pz[i]]);
      else if (s0 < -0.20) oceanCands.push([sc.px[i], sc.py[i], sc.pz[i]]);
    }

    const contSeeds = [contCands[Math.floor(rng() * contCands.length)]];
    for (let k = 1; k < nCont; k++) {
      let bestP = contCands[0], bestD = -1;
      const step = Math.max(1, Math.floor(contCands.length / 260));
      for (let i = 0; i < contCands.length; i += step) {
        const p = contCands[i];
        let minD = 99;
        for (const s of contSeeds) {
          const d = (p[0] - s[0]) ** 2 + (p[1] - s[1]) ** 2 + (p[2] - s[2]) ** 2;
          if (d < minD) minD = d;
        }
        if (minD > bestD) { bestD = minD; bestP = p; }
      }
      contSeeds.push(bestP);
    }

    // İlk okyanus çekirdeği antipoda yakın
    let anti = oceanCands[0], minDot = 99;
    for (let i = 0; i < oceanCands.length; i += 4) {
      const p = oceanCands[i];
      const dot = p[0] * cVec[0] + p[1] * cVec[1] + p[2] * cVec[2];
      if (dot < minDot) { minDot = dot; anti = p; }
    }
    const oceanSeeds = [anti];
    const allSeeds = [...contSeeds, anti];
    for (let k = 1; k < nOcean; k++) {
      let bestP = oceanCands[0], bestD = -1;
      const step = Math.max(1, Math.floor(oceanCands.length / 280));
      for (let i = 0; i < oceanCands.length; i += step) {
        const p = oceanCands[i];
        let minD = 99;
        for (const s of allSeeds) {
          const d = (p[0] - s[0]) ** 2 + (p[1] - s[1]) ** 2 + (p[2] - s[2]) ** 2;
          if (d < minD) minD = d;
        }
        if (minD > bestD) { bestD = minD; bestP = p; }
      }
      oceanSeeds.push(bestP);
      allSeeds.push(bestP);
    }

    const up = [0, 1, 0];
    const ceast = normVec3(cross3(up, cVec));
    let minE = 99, maxE = -99, minI = 0, maxI = 0;
    for (let i = 0; i < contSeeds.length; i++) {
      const e = contSeeds[i][0] * ceast[0] + contSeeds[i][1] * ceast[1] + contSeeds[i][2] * ceast[2];
      if (e < minE) { minE = e; minI = i; }
      if (e > maxE) { maxE = e; maxI = i; }
    }

    let convA = -1, convB = -1;
    for (let i = 0; i < contSeeds.length; i++) {
      if (i !== minI && i !== maxI) { convA = i; break; }
    }
    if (convA >= 0 && contSeeds.length > 1) {
      let bestD = 9e9;
      for (let i = 0; i < contSeeds.length; i++) {
        if (i === convA) continue;
        const d = (contSeeds[i][0] - contSeeds[convA][0]) ** 2 +
                  (contSeeds[i][1] - contSeeds[convA][1]) ** 2 +
                  (contSeeds[i][2] - contSeeds[convA][2]) ** 2;
        if (d < bestD) { bestD = d; convB = i; }
      }
    }

    const plates = [];
    for (let i = 0; i < contSeeds.length; i++) {
      const s = contSeeds[i];
      let out, pole, omega;
      if (i === convA && convB >= 0) {
        const sb = contSeeds[convB];
        const db = sb[0] * s[0] + sb[1] * s[1] + sb[2] * s[2];
        let tb = [sb[0] - s[0] * db, sb[1] - s[1] * db, sb[2] - s[2] * db];
        if (Math.hypot(tb[0], tb[1], tb[2]) < 1e-4) tb = ceast;
        out = normVec3(tb);
        pole = cross3(s, out);
        const sw = -0.18 + rng() * 0.36;
        pole = normVec3([pole[0] + cVec[0] * sw, pole[1] + cVec[1] * sw, pole[2] + cVec[2] * sw]);
        omega = 0.0055 + rng() * 0.0030;
      } else {
        const d = s[0] * cVec[0] + s[1] * cVec[1] + s[2] * cVec[2];
        out = [s[0] - cVec[0] * d, s[1] - cVec[1] * d, s[2] - cVec[2] * d];
        if (Math.hypot(out[0], out[1], out[2]) < 1e-4) out = ceast;
        out = normVec3(out);
        pole = cross3(s, out);
        const sw = -0.35 + rng() * 0.70;
        pole = normVec3([pole[0] + cVec[0] * sw, pole[1] + cVec[1] * sw, pole[2] + cVec[2] * sw]);
        const isFar = (i === minI || i === maxI);
        omega = isFar ? (0.0095 + rng() * 0.0032) : (0.0042 + rng() * 0.0042);
      }
      plates.push({ id: i, kind: 'continental', seed: s, pole, omega });
    }
    for (let j = 0; j < oceanSeeds.length; j++) {
      const s = oceanSeeds[j];
      const pid = nCont + j;
      const d = s[0] * cVec[0] + s[1] * cVec[1] + s[2] * cVec[2];
      let dirV = [cVec[0] - s[0] * d, cVec[1] - s[1] * d, cVec[2] - s[2] * d];
      if (j % 2 !== 0 || Math.hypot(dirV[0], dirV[1], dirV[2]) < 1e-3) {
        dirV = cross3(s, Math.abs(s[1]) < 0.9 ? up : ceast);
      }
      dirV = normVec3(dirV);
      let pole = cross3(s, dirV);
      pole = normVec3([pole[0] + (rng() - 0.5) * 0.5, pole[1] + (rng() - 0.5) * 0.5, pole[2] + (rng() - 0.5) * 0.5]);
      const omega = 0.0042 + rng() * 0.0050;
      plates.push({ id: pid, kind: 'oceanic', seed: s, pole, omega });
    }
    return { seed, center: cVec, n_cont: nCont, n_ocean: nOcean, plates };
  }

  function buildFragCache(stp, w, h) {
    const sc = sphereCache[w];
    const m = w * h;
    const nc = stp.n_cont;
    const frags = Array.from({ length: nc }, () => new Float32Array(m));
    const seed = stp.seed;
    const cVec = stp.center;

    for (let i = 0; i < m; i++) {
      const px = sc.px[i], py = sc.py[i], pz = sc.pz[i];
      const s0 = supercontinentField(px, py, pz, seed, cVec);
      const wx = (
        (fbm3(px, py, pz, 4.2, 3, seed + 201) - 0.5) * 0.22 +
        (fbm3(px, py, pz, 11.5, 2, seed + 241) - 0.5) * 0.085 +
        (fbm3(px, py, pz, 26.0, 2, seed + 277) - 0.5) * 0.032
      );
      const wy = (
        (fbm3(px, py, pz, 4.2, 3, seed + 211) - 0.5) * 0.22 +
        (fbm3(px, py, pz, 11.5, 2, seed + 251) - 0.5) * 0.085 +
        (fbm3(px, py, pz, 26.0, 2, seed + 281) - 0.5) * 0.032
      );
      const wz = (
        (fbm3(px, py, pz, 4.2, 3, seed + 223) - 0.5) * 0.22 +
        (fbm3(px, py, pz, 11.5, 2, seed + 263) - 0.5) * 0.085 +
        (fbm3(px, py, pz, 26.0, 2, seed + 293) - 0.5) * 0.032
      );
      const l = Math.hypot(px + wx, py + wy, pz + wz) || 1;
      const pwx = (px + wx) / l, pwy = (py + wy) / l, pwz = (pz + wz) / l;

      let bestI = 0, d1 = -99, d2 = -99;
      for (let k = 0; k < nc; k++) {
        const sv = stp.plates[k].seed;
        const dot = pwx * sv[0] + pwy * sv[1] + pwz * sv[2];
        if (dot > d1) { d2 = d1; d1 = dot; bestI = k; }
        else if (dot > d2) { d2 = dot; }
      }
      const margin = Math.sqrt(Math.max(0, 2 * (1 - d2))) - Math.sqrt(Math.max(0, 2 * (1 - d1)));
      for (let k = 0; k < nc; k++) {
        const mk = (k === bestI) ? (margin * 0.85) : (-margin * 0.85 - 0.012);
        frags[k][i] = Math.min(s0, mk);
      }
    }
    return { w, h, frags };
  }

  function geodesicDistanceKmJS(seedMask, seedVal, w, h, maxKm, iters, latArr) {
    const m = w * h;
    const dist = new Float32Array(m);
    const val = new Float32Array(m);
    for (let i = 0; i < m; i++) {
      if (seedMask[i]) { dist[i] = 0; val[i] = seedVal[i]; }
      else { dist[i] = maxKm; val[i] = 0; }
    }
    const dyKm = (Math.PI * 6371.0) / h;
    const baseDx = (2 * Math.PI * 6371.0) / w;
    const dxRow = new Float32Array(h);
    const diagRow = new Float32Array(h);
    for (let y = 0; y < h; y++) {
      const dx = baseDx * Math.max(0.15, Math.cos(latArr[y]));
      dxRow[y] = dx;
      diagRow[y] = Math.hypot(dx, dyKm);
    }
    const nxtD = new Float32Array(m);
    const nxtV = new Float32Array(m);
    for (let it = 0; it < iters; it++) {
      nxtD.set(dist);
      nxtV.set(val);
      let changed = false;
      for (let y = 0; y < h; y++) {
        const dx = dxRow[y], dg = diagRow[y];
        const row = y * w;
        const ym = y > 0 ? y - 1 : -1;
        const yp = y + 1 < h ? y + 1 : -1;
        for (let x = 0; x < w; x++) {
          const i = row + x;
          let bd = nxtD[i], bv = nxtV[i];
          const xm = x > 0 ? x - 1 : w - 1;
          const xp = x + 1 < w ? x + 1 : 0;
          let cand, j;
          j = row + xm; cand = dist[j] + dx; if (cand < bd) { bd = cand; bv = val[j]; }
          j = row + xp; cand = dist[j] + dx; if (cand < bd) { bd = cand; bv = val[j]; }
          if (ym >= 0) {
            const rm = ym * w;
            j = rm + x; cand = dist[j] + dyKm; if (cand < bd) { bd = cand; bv = val[j]; }
            j = rm + xm; cand = dist[j] + dg; if (cand < bd) { bd = cand; bv = val[j]; }
            j = rm + xp; cand = dist[j] + dg; if (cand < bd) { bd = cand; bv = val[j]; }
          }
          if (yp >= 0) {
            const rp = yp * w;
            j = rp + x; cand = dist[j] + dyKm; if (cand < bd) { bd = cand; bv = val[j]; }
            j = rp + xm; cand = dist[j] + dg; if (cand < bd) { bd = cand; bv = val[j]; }
            j = rp + xp; cand = dist[j] + dg; if (cand < bd) { bd = cand; bv = val[j]; }
          }
          if (bd < nxtD[i]) { nxtD[i] = bd; nxtV[i] = bv; changed = true; }
        }
      }
      dist.set(nxtD);
      val.set(nxtV);
      if (!changed) break;
    }
    return { dist, val };
  }

  function evaluateTectonics(stp, fcache, tMyr, w, h, seaLevelM, doFlood) {
    const sc = sphereCache[w];
    const m = w * h;
    const nc = stp.n_cont;
    const nTot = stp.plates.length;
    const seed = stp.seed;
    const ageActive = smoothstep(4, 30, tMyr);

    // Ters döndürme matrisleri ve ileri hız vektörleri
    const rInvs = [];
    const wVecs = [];
    const contSeedsRot = [];
    for (let k = 0; k < nc; k++) {
      const pl = stp.plates[k];
      rInvs.push(rotMat(pl.pole, -pl.omega * tMyr));
      wVecs.push([pl.pole[0] * pl.omega, pl.pole[1] * pl.omega, pl.pole[2] * pl.omega]);
      const R = rotMat(pl.pole, pl.omega * tMyr);
      const s = pl.seed;
      contSeedsRot.push([
        R[0] * s[0] + R[1] * s[1] + R[2] * s[2],
        R[3] * s[0] + R[4] * s[1] + R[5] * s[2],
        R[6] * s[0] + R[7] * s[1] + R[8] * s[2]
      ]);
    }
    const oceanSeedsRot = [];
    for (let j = nc; j < nTot; j++) {
      const pl = stp.plates[j];
      const R = rotMat(pl.pole, pl.omega * tMyr);
      const s = pl.seed;
      oceanSeedsRot.push([
        R[0] * s[0] + R[1] * s[1] + R[2] * s[2],
        R[3] * s[0] + R[4] * s[1] + R[5] * s[2],
        R[6] * s[0] + R[7] * s[1] + R[8] * s[2]
      ]);
    }
    const fw = fcache.w, fh = fcache.h;

    const cMaxArr = new Float32Array(m);
    const isContDom = new Uint8Array(m);
    const pidArr = new Uint8Array(m);
    const collSeedMask = new Uint8Array(m);
    const collSeedVal = new Float32Array(m);

    for (let i = 0; i < m; i++) {
      const x = sc.px[i], y = sc.py[i], z = sc.pz[i];
      let r1 = -99, r2 = -99, topK = 0, secK = 0;
      for (let k = 0; k < nc; k++) {
        const R = rInvs[k];
        const bx = R[0] * x + R[1] * y + R[2] * z;
        const by = R[3] * x + R[4] * y + R[5] * z;
        const bz = R[6] * x + R[7] * y + R[8] * z;
        const blat = Math.asin(clamp(by, -1, 1));
        const blon = Math.atan2(bx, bz);
        const fu = ((blon + Math.PI) / TAU) * fw - 0.5;
        const fv = ((Math.PI * 0.5 - blat) / Math.PI) * fh - 0.5;
        const x0 = ((Math.floor(fu) % fw) + fw) % fw;
        const y0 = clamp(Math.floor(fv), 0, fh - 1);
        const x1 = (x0 + 1) % fw;
        const y1 = Math.min(fh - 1, y0 + 1);
        const fx = fu - Math.floor(fu), fy = fv - Math.floor(fv);
        const src = fcache.frags[k];
        const raw = (src[y0 * fw + x0] * (1 - fx) + src[y0 * fw + x1] * fx) * (1 - fy) +
                    (src[y1 * fw + x0] * (1 - fx) + src[y1 * fw + x1] * fx) * fy;
        if (raw > r1) { r2 = r1; secK = topK; r1 = raw; topK = k; }
        else if (raw > r2) { r2 = raw; secK = k; }
      }
      cMaxArr[i] = smoothstep(-0.045, 0.045, r1);
      isContDom[i] = r1 > -0.01 ? 1 : 0;

      const overlapKm = Math.max(0, Math.min(r1, r2)) * 6371.0;
      if (overlapKm > 20.0) {
        const wt = wVecs[topK], ws = wVecs[secK];
        const dwx = wt[0] - ws[0], dwy = wt[1] - ws[1], dwz = wt[2] - ws[2];
        const vrx = dwy * z - dwz * y, vry = dwz * x - dwx * z, vrz = dwx * y - dwy * x;
        const stpS = contSeedsRot[topK], secS = contSeedsRot[secK];
        const dxs = secS[0] - stpS[0], dys = secS[1] - stpS[1], dzs = secS[2] - stpS[2];
        const dlen = Math.hypot(dxs, dys, dzs) || 1e-6;
        const vConvKm = ((vrx * dxs + vry * dys + vrz * dzs) / dlen) * 6371.0;
        if (vConvKm > 3.0) {
          collSeedMask[i] = 1;
          const cStr = clamp((overlapKm - 15) / 260, 0, 1) * smoothstep(2, 20, vConvKm);
          collSeedVal[i] = Math.max(15, vConvKm) * (0.4 + 0.6 * cStr);
        }
      }

      if (isContDom[i]) {
        pidArr[i] = topK;
      } else {
        const wx = (fbm3(x, y, z, 4.4, 2, seed + 307) - 0.5) * 0.09;
        const wy = (fbm3(x, y, z, 4.4, 2, seed + 313) - 0.5) * 0.09;
        const wz = (fbm3(x, y, z, 4.4, 2, seed + 317) - 0.5) * 0.09;
        const wl = Math.hypot(x + wx, y + wy, z + wz) || 1;
        const ox = (x + wx) / wl, oy = (y + wy) / wl, oz = (z + wz) / wl;
        let bestO = nc, bestD = -99;
        for (let j = 0; j < oceanSeedsRot.length; j++) {
          const s = oceanSeedsRot[j];
          const d = ox * s[0] + oy * s[1] + oz * s[2];
          if (d > bestD) { bestD = d; bestO = nc + j; }
        }
        pidArr[i] = bestO;
      }
    }

    // Levha hızları & sınır yakınsama / ayrılma tohum maskeleri
    const vx = new Float32Array(m), vy = new Float32Array(m), vz = new Float32Array(m);
    for (let i = 0; i < m; i++) {
      const pl = stp.plates[pidArr[i]];
      const wv = pl.pole, om = pl.omega;
      const wx = wv[0] * om, wy = wv[1] * om, wz = wv[2] * om;
      vx[i] = wy * sc.pz[i] - wz * sc.py[i];
      vy[i] = wz * sc.px[i] - wx * sc.pz[i];
      vz[i] = wx * sc.py[i] - wy * sc.px[i];
    }

    const ridgeMask = new Uint8Array(m), ridgeVal = new Float32Array(m);
    const trenchMask = new Uint8Array(m), trenchVal = new Float32Array(m);
    const overMask = new Uint8Array(m), overVal = new Float32Array(m);
    const riftMask = new Uint8Array(m), riftVal = new Float32Array(m);

    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = y * w + x;
        const pHere = pidArr[i];
        const isCont = isContDom[i] > 0;
        const nbrs = [
          [y, (x + 1) % w],
          [y, (x - 1 + w) % w],
          [Math.max(0, y - 1), x],
          [Math.min(h - 1, y + 1), x]
        ];
        let bestConv = 0, hasDiff = false, bestOvKm = 0;
        for (const [ny, nx] of nbrs) {
          const j = ny * w + nx;
          const pOther = pidArr[j];
          if (pOther === pHere) continue;
          hasDiff = true;
          const dx = sc.px[j] - sc.px[i], dy = sc.py[j] - sc.py[i], dz = sc.pz[j] - sc.pz[i];
          const nl = Math.hypot(dx, dy, dz) || 1;
          const conv = ((vx[i] - vx[j]) * dx + (vy[i] - vy[j]) * dy + (vz[i] - vz[j]) * dz) / nl;
          if (Math.abs(conv) > Math.abs(bestConv)) bestConv = conv;
          const convKm = conv * 6371.0;
          if (convKm > 12.0 && pOther >= nc && (isCont || pHere < pOther)) {
            if (convKm > bestOvKm) bestOvKm = convKm;
          }
        }
        if (!hasDiff) continue;
        const cKm = bestConv * 6371.0;
        if (!isCont && cKm < -12.0) { ridgeMask[i] = 1; ridgeVal[i] = Math.max(20, -cKm); }
        if (!isCont && cKm > 12.0) { trenchMask[i] = 1; trenchVal[i] = cKm; }
        if (bestOvKm > 12.0) { overMask[i] = 1; overVal[i] = bestOvKm; }
        if (isCont && cKm < -8.0) { riftMask[i] = 1; riftVal[i] = -cKm; }
      }
    }

    const itS = w >= 512 ? 18 : 11;
    const itR = w >= 512 ? 36 : 20;
    const dRidge = geodesicDistanceKmJS(ridgeMask, ridgeVal, w, h, 3600, itR, sc.lat);
    const dTrench = geodesicDistanceKmJS(trenchMask, trenchVal, w, h, 900, itS, sc.lat);
    const dSubOv = geodesicDistanceKmJS(overMask, overVal, w, h, 1200, itS, sc.lat);
    const dColl = geodesicDistanceKmJS(collSeedMask, collSeedVal, w, h, 1200, itS, sc.lat);
    const dRift = geodesicDistanceKmJS(riftMask, riftVal, w, h, 700, Math.max(7, itS - 4), sc.lat);

    const elevFloat = new Float32Array(m);
    const upliftFloat = new Float32Array(m);
    const volcArc = new Float32Array(m);
    const stressArr = new Float32Array(m);
    const airyRatio = 550.0 / 3300.0;
    const riftDecay = Math.exp(-Math.max(0, tMyr - 20) / 85);

    for (let i = 0; i < m; i++) {
      const x = sc.px[i], y = sc.py[i], z = sc.pz[i];
      const cVal = cMaxArr[i];
      const nBay = fbm3(x, y, z, 8.5, 4, seed + 389);
      const nPen = fbm3(x, y, z, 17.0, 3, seed + 393);
      const cCoast = clamp(
        cVal +
        (nBay - 0.50) * 0.24 * (1 - smoothstep(0.62, 0.88, cVal)) +
        (nPen - 0.50) * 0.11 * smoothstep(0.15, 0.72, cVal),
        0, 1
      );

      // Parsons & Sclater (1977)
      const ocAge = clamp(dRidge.dist[i] / Math.max(22, dRidge.val[i] * 0.55), 0.5, 180);
      const dYoung = 2500 + 350 * Math.sqrt(ocAge);
      const dOld = 6400 - 3200 * Math.exp(-ocAge / 62.8);
      const wOld = smoothstep(45, 85, ocAge);
      let oceanM = -(dYoung * (1 - wOld) + dOld * wOld);
      const vSubF = clamp(dTrench.val[i] / 55, 0, 1.35) * ageActive;
      oceanM -= 3400 * Math.exp(-((dTrench.dist[i] / 68) ** 2)) * vSubF;
      oceanM += 220 * Math.exp(-(((dTrench.dist[i] - 220) / 85) ** 2)) * vSubF;

      // Cortial (2019) + Airy İzostazi + Doğrultu segmentasyonu
      const dS = dSubOv.dist[i];
      const vOvF = clamp(dSubOv.val[i] / 55, 0, 1.35) * ageActive;
      const andSigma = dS < 260 ? 105 : 210;
      const andProf = Math.exp(-(((dS - 260) / andSigma) ** 2));
      const dHAnd = 23.0 * andProf * vOvF;
      const foreAnd = -260 * Math.exp(-(((dS - 720) / 150) ** 2)) * vOvF;

      const dC = dColl.dist[i];
      const vCoF = clamp(dColl.val[i] / 45, 0, 1.45) * ageActive;
      const dHColl = 31.0 * Math.exp(-(Math.pow(dC / 340, 1.8))) * vCoF;
      const foreColl = -300 * Math.exp(-(((dC - 620) / 145) ** 2)) * vCoF;

      const dRf = dRift.dist[i];
      const vRfF = clamp(dRift.val[i] / 35, 0, 1.1) * ageActive * riftDecay;
      const riftM = -480 * Math.exp(-((dRf / 65) ** 2)) * vRfF + 780 * Math.exp(-(((dRf - 150) / 90) ** 2)) * vRfF;

      const dOro = Math.min(dS, dC);
      const foldWarp = (fbm3(x, y, z, 7.5, 3, seed + 503) - 0.5) * 4.0;
      const foldRidges = Math.pow(0.5 + 0.5 * Math.abs(Math.sin((dOro / 115) * TAU + foldWarp)), 1.3);
      const strikeSeg = 0.32 + 1.05 * fbm3(x, y, z, 6.2, 3, seed + 521) * (0.50 + 0.50 * ridged3(x, y, z, 13.5, 3, seed + 541));
      const dHOro = (dHAnd + dHColl) * strikeSeg * (0.55 + 0.55 * foldRidges);

      const shieldN = fbm3(x, y, z, 3.6, 3, seed + 401);
      const ancRidge = ridged3(x, y, z, 4.4, 4, seed + 409);
      const ancBelt = smoothstep(0.42, 0.76, fbm3(x, y, z, 2.8, 3, seed + 413));
      const dHAncient = smoothstep(0.48, 0.82, cCoast) * (ancRidge * ancBelt * 11.5 + (shieldN - 0.35) * 3.4);
      const Hc = 33.6 + 1.8 * smoothstep(0.46, 0.94, cCoast) + dHAncient + dHOro;
      const contM = (Hc - 33.5) * 1000 * airyRatio + foreAnd + foreColl + riftM;
      const islandArc = (!isContDom[i] && vOvF > 0.25) ? (2600 * andProf * vOvF) : 0;
      const shelfW = smoothstep(0.06, 0.44, cCoast);
      const baseEl = clamp(oceanM * (1 - shelfW) + islandArc * (1 - shelfW) + contM * shelfW - seaLevelM, -9600, 6400);

      elevFloat[i] = baseEl;
      upliftFloat[i] = clamp(dHOro * 14.0 + dHAncient * 3.5 + Math.max(0, riftM) * 0.25, 0, 420);

      const trenchG = Math.exp(-((dTrench.dist[i] / 95) ** 2)) * clamp(vSubF, 0, 1);
      const ridgeG = Math.exp(-((dRidge.dist[i] / 140) ** 2)) * ageActive;
      const collG = clamp(dHColl / 24, 0, 1);
      const arcG = clamp(dHAnd / 20, 0, 1);
      const riftG = Math.exp(-((dRf / 110) ** 2)) * vRfF;
      stressArr[i] = clamp(0.5 - clamp(ridgeG * 0.42 + riftG * 0.35, 0, 0.45) + clamp(trenchG * 0.36 + collG * 0.48 + arcG * 0.32, 0, 0.48), 0, 1);

      const vFront = (dS >= 190 && dS <= 330) ? clamp(vOvF, 0, 1) : 0;
      volcArc[i] = vFront;
    }

    // Hızlı iklim (128x64) -> FastScape örtük aşınma -> Yüksek çözünürlük sırt/volkan -> Son D8 hidrolojisi
    const cw = 128, ch = 64;
    const eC = resampleGrid(elevFloat, w, h, cw, ch);
    const { tMean, pAnn, ai } = solveQuickClimate(eC, cw, ch, params.axialTiltDeg);

    const pHi = resampleGrid(pAnn, cw, ch, w, h);
    const tHi = resampleGrid(tMean, cw, ch, w, h);
    const aiHi = resampleGrid(ai, cw, ch, w, h);

    const fsSteps = doFlood ? 7 : 3;
    const elevFS = runFastScapeJS(elevFloat, upliftFloat, pHi, tHi, w, h, fsSteps, seed, sc);

    for (let i = 0; i < m; i++) {
      const zfs = elevFS[i];
      const x = sc.px[i], y = sc.py[i], z = sc.pz[i];
      const nf = fbm3(x, y, z, 36.0, 2, seed + 433);
      if (zfs > -120) {
        const nFj = fbm3(x, y, z, 26.0, 2, seed + 397);
        const nCrag = ridged3(x, y, z, 18.0, 3, seed + 419);
        const vCone = Math.pow(clamp(ridged3(x, y, z, 28.0, 3, seed + 457), 0, 1), 1.65);
        const mScale = smoothstep(350, 2200, Math.max(0, zfs)) * 0.85 + 0.15;
        const fjD = (nFj - 0.50) * 140 * smoothstep(-320, 120, zfs) * (1 - smoothstep(140, 520, zfs));
        const cragD = ((nCrag - 0.42) * 320 + (nf - 0.5) * 120) * mScale;
        const conePk = smoothstep(0.60, 0.90, vCone) * smoothstep(0.38, 0.85, volcArc[i]);
        const el = clamp(zfs + cragD + fjD + conePk * 920, -9600, 5950);
        elevFS[i] = el;
        volcArc[i] = (volcArc[i] > 0.45 && el > 900 && vCone > 0.66) ? volcArc[i] : 0;
      } else {
        elevFS[i] = clamp(zfs + (nf - 0.5) * 120, -9600, 5950);
        volcArc[i] = 0;
      }
    }

    const { elevOut, riverHi, lakeMask } = solveHydrologyJS(
      elevFS, pHi, tHi, w, h, params.erosionSteps, doFlood, seed, sc
    );

    const elevI16 = new Int16Array(m);
    const metaU8 = new Uint8Array(m * 4);
    const riverU8 = new Uint8Array(m);
    const diagU8 = new Uint8Array(m * 4);

    let minE = 9999, maxE = -9999, landArea = 0, totArea = 0, desertSum = 0, forestSum = 0, landCount = 0, pLandSum = 0;
    const ventCands = [];

    for (let yy = 0; yy < h; yy++) {
      const cosL = Math.cos(sc.lat[yy]);
      const row = yy * w;
      for (let x = 0; x < w; x++) {
        const i = row + x;
        const el = elevOut[i];
        elevI16[i] = Math.round(clamp(el, -32000, 32000));
        if (el < minE) minE = el;
        if (el > maxE) maxE = el;

        const isLand = el >= 0;
        totArea += cosL;
        if (isLand) { landArea += cosL; landCount++; pLandSum += pHi[i]; }

        const tM = tHi[i], pM = pHi[i], aM = aiHi[i];
        const va = volcArc[i];
        const isLake = isLand && lakeMask[i] > 0;
        const fo = (isLand && !isLake) ? clamp(smoothstep(0.45, 1.35, aM) * smoothstep(3.0, 13.0, tM + 6.0) * (1 - smoothstep(0.28, 0.55, va)), 0, 1) : 0;
        const de = (isLand && !isLake) ? clamp(smoothstep(0.42, 0.16, aM) * smoothstep(-2.0, 7.0, tM), 0, 1) : 0;
        const alpineGlac = smoothstep(-4.0, -11.0, tM - 5.0) * smoothstep(3350, 4700, el);
        const polarLand = smoothstep(-1.0, -8.5, tM);
        const seaIce = smoothstep(-1.5, -6.5, tM);
        const sn = clamp(isLand ? Math.max(polarLand, alpineGlac * 0.85) : seaIce, 0, 1);

        if (isLand && de > 0.5) desertSum++;
        if (isLand && fo > 0.45) forestSum++;

        metaU8[i * 4]     = isLand ? (isLake ? 3 : (va > 0.35 ? 2 : 1)) : 0;
        metaU8[i * 4 + 1] = Math.round(fo * 255);
        metaU8[i * 4 + 2] = Math.round(de * 255);
        metaU8[i * 4 + 3] = Math.round(sn * 255);

        riverU8[i] = Math.round(clamp(riverHi[i], 0, 1) * 255);

        diagU8[i * 4]     = Math.round((pidArr[i] / Math.max(1, nTot - 1)) * 240 + 10);
        diagU8[i * 4 + 1] = Math.round(stressArr[i] * 255);
        diagU8[i * 4 + 2] = Math.round(clamp(pM / 2800, 0, 1) * 255);
        diagU8[i * 4 + 3] = Math.round(clamp((tM + 28) / 64, 0, 1) * 255);

        if (va > 0.42 && el > 700 && (x % 3 === 0) && (yy % 3 === 0)) {
          ventCands.push({ score: va * el, lat: sc.lat[yy] * RAD2DEG, lon: sc.lon[x] * RAD2DEG });
        }
      }
    }

    ventCands.sort((a, b) => b.score - a.score);
    const chosenVents = [];
    for (const c of ventCands) {
      if (chosenVents.every((v) => (c.lat - v.lat) ** 2 + (c.lon - v.lon) ** 2 > 36)) {
        chosenVents.push({ lat: +c.lat.toFixed(2), lon: +c.lon.toFixed(2) });
      }
      if (chosenVents.length >= 12) break;
    }

    lastMetrics = {
      landPct: +(landArea / Math.max(1, totArea) * 100).toFixed(2),
      desertLandPct: +(desertSum / Math.max(1, landCount) * 100).toFixed(2),
      forestLandPct: +(forestSum / Math.max(1, landCount) * 100).toFixed(2),
      landPrecipMeanMm: +(pLandSum / Math.max(1, landCount)).toFixed(1),
      minElevM: Math.round(minE),
      maxElevM: Math.round(maxE),
      activeSystems: lastMetrics.activeSystems
    };

    return { width: w, height: h, elev: elevI16, meta: metaU8, river: riverU8, diag: diagU8, vents: chosenVents, metrics: lastMetrics };
  }

  function solveQuickClimate(eC, w, h, tiltDeg) {
    const m = w * h;
    const land = new Uint8Array(m);
    for (let i = 0; i < m; i++) land[i] = eC[i] >= 0 ? 1 : 0;
    const inland = smoothBox(land, w, h, 3);
    const sc = sphereCache[w];

    function season(declDeg) {
      const decl = declDeg * DEG2RAD;
      const itcz = declDeg * 0.42 * DEG2RAD;
      const tS = new Float32Array(m), uW = new Float32Array(m), vW = new Float32Array(m);
      const vap = new Float32Array(m), qSat = new Float32Array(m), oro = new Float32Array(m), lee = new Float32Array(m);

      for (let y = 0; y < h; y++) {
        const la = sc.lat[y];
        const cosE = Math.max(0.05, Math.cos(la - decl * 0.85));
        const tSol = -23 + 51.0 * Math.pow(cosE, 0.84);
        const hem = Math.sin(la) * Math.sin(decl) * 2.2;
        const absL = Math.abs(la - itcz);
        const uB = absL < 30 * DEG2RAD ? -1.0 : (absL < 60 * DEG2RAD ? 1.05 : -0.65);
        const vB = -Math.sign(la - itcz) * Math.sin(clamp(absL / (30 * DEG2RAD), 0, 1) * Math.PI) * 0.55;
        const gyK = Math.sin(Math.abs(la) * 3);
        const row = y * w;
        for (let x = 0; x < w; x++) {
          const i = row + x;
          const xm2 = (x - 2 + w) % w, xp2 = (x + 2) % w;
          const dLand = inland[row + xp2] - inland[row + xm2];
          const altKm = Math.max(0, eC[i]) * 0.001;
          const ts = tSol + inland[i] * hem * 11.0 - altKm * 6.0 + (land[i] ? 0 : gyK * dLand * 3.2);
          tS[i] = ts;
          uW[i] = uB; vW[i] = vB;
          const qs = 0.28 + 1.45 * Math.exp(0.052 * clamp(ts, -22, 34));
          qSat[i] = qs;
          vap[i] = land[i] ? qs * 0.42 : qs;
        }
      }
      for (let y = 0; y < h; y++) {
        const ym = y > 0 ? y - 1 : 0, yp = y + 1 < h ? y + 1 : h - 1;
        const row = y * w;
        for (let x = 0; x < w; x++) {
          const i = row + x;
          const xm = x > 0 ? x - 1 : w - 1, xp = x + 1 < w ? x + 1 : 0;
          uW[i] += clamp((tS[row + xp] - tS[row + xm]) * 0.04, -0.42, 0.42);
          vW[i] += clamp((tS[ym * w + x] - tS[yp * w + x]) * 0.04, -0.42, 0.42);
          const dzx = (eC[row + xp] - eC[row + xm]) * 0.00045;
          const dzy = (eC[ym * w + x] - eC[yp * w + x]) * 0.00045;
          const od = uW[i] * dzx + vW[i] * dzy;
          oro[i] = Math.max(0, od);
          lee[i] = Math.max(0, -od);
        }
      }

      const pAcc = new Float32Array(m);
      const nextV = new Float32Array(m);
      for (let it = 0; it < 20; it++) {
        for (let y = 0; y < h; y++) {
          const la = sc.lat[y];
          const absL = Math.abs(la - itcz);
          const invC = 1 / Math.max(0.25, Math.cos(la));
          const dIt = (la - itcz) / (11.0 * DEG2RAD);
          const dFer = (absL - 47 * DEG2RAD) / (11.5 * DEG2RAD);
          const dSub = (absL - 24.5 * DEG2RAD) / (9.0 * DEG2RAD);
          const itB = Math.exp(-(dIt * dIt));
          const ferB = Math.exp(-(dFer * dFer));
          const subD = Math.exp(-(dSub * dSub));
          const row = y * w;
          for (let x = 0; x < w; x++) {
            const i = row + x;
            const sx = ((x - uW[i] * 1.35 * invC) % w + w) % w;
            const sy = clamp(y + vW[i] * 0.95, 0, h - 1.001);
            const x0 = Math.floor(sx), y0 = Math.floor(sy);
            const x1 = (x0 + 1) % w, y1 = Math.min(h - 1, y0 + 1);
            const fx = sx - x0, fy = sy - y0;
            const vAdv = (vap[y0 * w + x0] * (1 - fx) + vap[y0 * w + x1] * fx) * (1 - fy) +
                         (vap[y1 * w + x0] * (1 - fx) + vap[y1 * w + x1] * fx) * fy;
            const vCur = land[i] ? (0.945 * vAdv + 0.055 * qSat[i] * 0.30) : (0.58 * vAdv + 0.42 * qSat[i]);
            const baseRain = land[i] ? 0.062 : 0.036;
            const cRate = clamp(baseRain + 0.20 * itB + 0.13 * ferB + oro[i] * 0.72 - 0.095 * subD - lee[i] * 0.32 - 0.015 * inland[i] * land[i], 0.004, 0.55);
            let rain = vCur * cRate * (tS[i] < -12 ? 0.35 : 1.0);
            rain = Math.max(rain, Math.max(0, vCur - qSat[i] * 1.15) * 0.40);
            pAcc[i] += rain;
            nextV[i] = Math.max(0.02, vCur - rain);
          }
        }
        vap.set(nextV);
      }
      for (let i = 0; i < m; i++) pAcc[i] *= 210;
      return { tS, pAcc };
    }

    const s1 = season(-tiltDeg), s2 = season(+tiltDeg);
    const tMean = new Float32Array(m), pRaw = new Float32Array(m);
    for (let i = 0; i < m; i++) {
      tMean[i] = 0.5 * (s1.tS[i] + s2.tS[i]);
      pRaw[i] = 0.5 * (s1.pAcc[i] + s2.pAcc[i]);
    }
    const pAnn = smoothBox(pRaw, w, h, 1);
    const ai = new Float32Array(m);
    for (let i = 0; i < m; i++) {
      const pet = clamp(58.93 * Math.max(0.5, tMean[i] + 2), 80, 2400);
      ai[i] = pAnn[i] / Math.max(110, pet);
    }
    return { tMean, pAnn, ai };
  }

  function runFastScapeJS(elevF, upliftF, pHi, tHi, w, h, nSteps, seed, sc) {
    const m = w * h;
    let z = new Float32Array(elevF);
    const runoffM = new Float32Array(m);
    const dyM = (Math.PI * 6371000.0) / h;
    const dxRow = new Float32Array(h);
    const areaKm2 = new Float32Array(h);
    const meanderM = new Float32Array(m);

    for (let y = 0; y < h; y++) {
      const dxM = dyM * Math.max(0.18, Math.cos(sc.lat[y]));
      dxRow[y] = dxM;
      areaKm2[y] = (dxM * dyM) * 1e-6;
    }
    for (let i = 0; i < m; i++) {
      const tVal = tHi[i];
      const pet = clamp(58.93 * Math.max(0.5, tVal + 2), 80, 2400);
      const etScale = 0.50 * smoothstep(-4.0, 24.0, tVal);
      const elevBoost = 1.0 + 0.55 * smoothstep(900, 3200, Math.max(0, elevF[i]));
      runoffM[i] = clamp(((pHi[i] - etScale * pet) * elevBoost) / 1000.0, 0.04, 3.0);
      meanderM[i] = (fbm3(sc.px[i], sc.py[i], sc.pz[i], 16.0, 2, seed + 607) - 0.5) * 24.0 * (1 - smoothstep(200, 900, Math.max(0, elevF[i])));
    }

    const nbrs = [[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [-1, 1], [1, -1], [-1, -1]];
    const filled = new Float32Array(m);
    const visited = new Uint8Array(m);
    const recv = new Int32Array(m);
    const stepDist = new Float32Array(m);
    const qAcc = new Float32Array(m);
    const zNext = new Float32Array(m);
    const kFs = 165.0;
    const kDiff = 0.06;

    for (let st = 0; st < nSteps; st++) {
      visited.fill(0);
      recv.fill(-1);
      const heap = new MinHeap();
      const landIdx = [];

      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          const i = y * w + x;
          if (z[i] < 0) {
            filled[i] = z[i];
            visited[i] = 1;
            heap.push(z[i], i);
          } else {
            const zr = Math.max(0.5, z[i] + meanderM[i]);
            filled[i] = zr;
            if (y === 0 || y === h - 1) { visited[i] = 1; heap.push(zr, i); }
            landIdx.push(i);
          }
          qAcc[i] = areaKm2[y] * runoffM[i];
        }
      }

      while (heap.size > 0) {
        const [cz, ci] = heap.pop();
        const cy = (ci / w) | 0, cx = ci % w;
        for (const [dx, dy] of nbrs) {
          const ny = cy + dy;
          if (ny < 0 || ny >= h) continue;
          const nx = (cx + dx + w) % w;
          const ni = ny * w + nx;
          if (!visited[ni]) {
            visited[ni] = 1;
            let nz = filled[ni];
            if (nz <= cz + 0.02) { nz = cz + 0.02; filled[ni] = nz; }
            heap.push(nz, ni);
          }
        }
      }

      for (let k = 0; k < landIdx.length; k++) {
        const i = landIdx[k];
        const y = (i / w) | 0, x = i % w;
        const dxM = dxRow[y];
        let bestSl = -1, bestNi = -1, bestD = dyM;
        for (const [dx, dy] of nbrs) {
          const ny = y + dy;
          if (ny < 0 || ny >= h) continue;
          const nx = (x + dx + w) % w;
          const ni = ny * w + nx;
          const dist = Math.hypot(dx * dxM, dy * dyM) || 1;
          const sl = (filled[i] - filled[ni]) / dist;
          if (sl > bestSl) { bestSl = sl; bestNi = ni; bestD = dist; }
        }
        recv[i] = bestNi;
        stepDist[i] = bestD;
      }

      landIdx.sort((a, b) => filled[b] - filled[a]);
      for (let k = 0; k < landIdx.length; k++) {
        const i = landIdx[k], r = recv[i];
        if (r >= 0) qAcc[r] += qAcc[i];
      }

      zNext.set(z);
      for (let k = landIdx.length - 1; k >= 0; k--) {
        const i = landIdx[k], r = recv[i];
        if (r >= 0) {
          const c = kFs * Math.pow(Math.max(0.01, qAcc[i]), 0.45) / Math.max(1, stepDist[i]);
          zNext[i] = Math.max(1, (zNext[i] + upliftF[i] * 0.08 + c * zNext[r]) / (1 + c));
        }
      }

      for (let y = 0; y < h; y++) {
        const ym = y > 0 ? y - 1 : 0, yp = y + 1 < h ? y + 1 : h - 1;
        const row = y * w, rm = ym * w, rp = yp * w;
        for (let x = 0; x < w; x++) {
          const i = row + x;
          if (z[i] < 0) { z[i] = zNext[i]; continue; }
          const xm = x > 0 ? x - 1 : w - 1, xp = x + 1 < w ? x + 1 : 0;
          const avg = 0.25 * (zNext[row + xm] + zNext[row + xp] + zNext[rm + x] + zNext[rp + x]);
          z[i] = clamp(Math.max(1, zNext[i] + kDiff * (avg - zNext[i])), -9600, 5950);
        }
      }
    }
    return z;
  }

  function solveHydrologyJS(elevF, pHi, tHi, w, h, erosionSteps, doFlood, seed = 42, sc = null) {
    const m = w * h;
    const zRoute = new Float32Array(m);
    for (let i = 0; i < m; i++) {
      const el = elevF[i];
      if (el < 0) {
        zRoute[i] = el;
      } else {
        const mNoise = sc ? (fbm3(sc.px[i], sc.py[i], sc.pz[i], 22.0, 2, seed + 613) - 0.5) * 48.0 : 0;
        const damp = (1 - smoothstep(180, 950, el)) * smoothstep(4, 40, el);
        zRoute[i] = Math.max(0.5, el + mNoise * damp);
      }
    }

    const filled = new Float32Array(zRoute);
    const visited = new Uint8Array(m);
    const heap = new MinHeap();
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = y * w + x;
        if (elevF[i] < 0 || y === 0 || y === h - 1) {
          visited[i] = 1;
          heap.push(zRoute[i], i);
        }
      }
    }
    const nbrs = [[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [-1, 1], [1, -1], [-1, -1]];
    if (doFlood || m <= 256 * 128) {
      while (heap.size > 0) {
        const [cz, ci] = heap.pop();
        const cy = (ci / w) | 0, cx = ci % w;
        for (const [dx, dy] of nbrs) {
          const ny = cy + dy;
          if (ny < 0 || ny >= h) continue;
          const nx = (cx + dx + w) % w;
          const ni = ny * w + nx;
          if (!visited[ni]) {
            visited[ni] = 1;
            let nz = zRoute[ni];
            if (nz <= cz + 0.015) { nz = cz + 0.015; filled[ni] = nz; }
            heap.push(nz, ni);
          }
        }
      }
    }

    // D8 yön & sıralama
    const recv = new Int32Array(m).fill(-1);
    const nbrs8 = [[1, 0, 1], [-1, 0, 1], [0, 1, 1], [0, -1, 1], [1, 1, 1.4142], [-1, 1, 1.4142], [1, -1, 1.4142], [-1, -1, 1.4142]];
    const acc = new Float32Array(m);
    const landIdx = [];
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = y * w + x;
        const tVal = tHi[i];
        const pet = clamp(58.93 * Math.max(0.5, tVal + 2), 80, 2400);
        const etScale = 0.50 * smoothstep(-4.0, 24.0, tVal);
        const elevBoost = 1.0 + 0.55 * smoothstep(900, 3200, Math.max(0, elevF[i]));
        acc[i] = Math.max(0.04, (pHi[i] - etScale * pet) * elevBoost);
        if (elevF[i] < 0) continue;
        landIdx.push(i);
        let bestSl = -1, bestNi = -1;
        for (const [dx, dy, dist] of nbrs8) {
          const ny = y + dy;
          if (ny < 0 || ny >= h) continue;
          const nx = (x + dx + w) % w;
          const ni = ny * w + nx;
          const sl = (filled[i] - filled[ni]) / dist;
          if (sl > bestSl) { bestSl = sl; bestNi = ni; }
        }
        recv[i] = bestNi;
      }
    }

    landIdx.sort((a, b) => filled[b] - filled[a]);
    for (let k = 0; k < landIdx.length; k++) {
      const i = landIdx[k];
      const r = recv[i];
      if (r >= 0) acc[r] += acc[i];
    }

    const rivThresh = w >= 512 ? 220 : 95;
    const rivGain = w >= 512 ? 0.0068 : 0.011;
    const rawLake = new Uint8Array(m);
    const lakeMask = new Uint8Array(m);
    for (let i = 0; i < m; i++) {
      if (elevF[i] < 0) continue;
      const depDepth = filled[i] - elevF[i];
      const pet = clamp(58.93 * Math.max(0.5, tHi[i] + 2), 80, 2400);
      if (elevF[i] >= 130 && depDepth > 58 && pHi[i] > 420 && pHi[i] > 0.65 * pet) {
        rawLake[i] = 1;
      }
    }
    for (let y = 0; y < h; y++) {
      const ym = Math.max(0, y - 1), yp = Math.min(h - 1, y + 1);
      for (let x = 0; x < w; x++) {
        const i = y * w + x;
        if (!rawLake[i]) continue;
        const xm = (x - 1 + w) % w, xp = (x + 1) % w;
        const cnt = rawLake[ym * w + xm] + rawLake[ym * w + x] + rawLake[ym * w + xp] +
                    rawLake[y * w + xm] + rawLake[i] + rawLake[y * w + xp] +
                    rawLake[yp * w + xm] + rawLake[yp * w + x] + rawLake[yp * w + xp];
        if (cnt >= 4) lakeMask[i] = 1;
      }
    }
    const riv = new Float32Array(m);
    for (let i = 0; i < m; i++) {
      if (elevF[i] >= 0 && !lakeMask[i]) {
        riv[i] = clamp(Math.log1p(Math.max(0, acc[i] - rivThresh) * rivGain) / 4.25, 0, 1);
      }
    }
    const smRiv = smoothBox(riv, w, h, 1);
    const elevOut = new Float32Array(elevF);
    for (let i = 0; i < m; i++) {
      const rVal = lakeMask[i] ? 0 : Math.max(riv[i], smRiv[i] * 0.34);
      riv[i] = elevF[i] >= -10 ? rVal : 0;
      if (elevF[i] > 4) {
        const inc = Math.min(130, Math.pow(rVal, 0.85) * erosionSteps * 3.2) * smoothstep(10, 260, elevF[i]);
        elevOut[i] = Math.max(2, elevF[i] - inc);
      }
    }
    return { elevOut, riverHi: riv, lakeMask };
  }

  // --- Atmosfer tabanını güncel araziden besle ---
  function syncTerrainToAtmo(elevSrc, metaSrc, w, h, ventList) {
    const sc = sphereCache[ATMO_W];
    const rx = w / ATMO_W, ry = h / ATMO_H;
    const landMask = new Float32Array(N);
    for (let y = 0; y < ATMO_H; y++) {
      const sy = clamp(Math.floor((y + 0.5) * ry), 0, h - 1);
      for (let x = 0; x < ATMO_W; x++) {
        const sx = clamp(Math.floor((x + 0.5) * rx), 0, w - 1);
        const si = sy * w + sx;
        const i = y * ATMO_W + x;
        const el = elevSrc[si];
        atmoElev[i] = el;
        landMask[i] = el >= 0 ? 1 : 0;
        atmoArid[i] = metaSrc[si * 4 + 2] / 255;
        atmoVolc[i] = metaSrc[si * 4] === 2 ? 1 : 0;
      }
    }
    const smIn = smoothBox(landMask, ATMO_W, ATMO_H, 4);
    atmoInland.set(smIn);

    for (let y = 0; y < ATMO_H; y++) {
      const ym = y > 0 ? y - 1 : 0, yp = y + 1 < ATMO_H ? y + 1 : ATMO_H - 1;
      for (let x = 0; x < ATMO_W; x++) {
        const i = y * ATMO_W + x;
        const xm = x > 0 ? x - 1 : ATMO_W - 1, xp = x + 1 < ATMO_W ? x + 1 : 0;
        atmoDzDx[i] = (atmoElev[y * ATMO_W + xp] - atmoElev[y * ATMO_W + xm]) * 0.0005;
        atmoDzDy[i] = (atmoElev[ym * ATMO_W + x] - atmoElev[yp * ATMO_W + x]) * 0.0005;
      }
    }

    // Aktif magma bacalarını eşitle
    const rng = mulberry32(params.seed + 911);
    vents = (ventList || []).map((v) => ({
      lat: v.lat, lon: v.lon,
      stress: 0.25 + rng() * 0.72,
      erupting: false,
      eruptHoursLeft: 0
    }));
    if (vents.length > 0 && !vents.some((v) => v.erupting)) {
      vents[0].stress = 1.02;
    }
  }

  function initAtmosphereFields() {
    const sc = sphereCache[ATMO_W];
    const rng = mulberry32(params.seed + 777);
    for (let y = 0; y < ATMO_H; y++) {
      const la = sc.lat[y];
      const eqT = -12 + 42 * Math.pow(Math.max(0.05, Math.cos(la)), 0.8);
      for (let x = 0; x < ATMO_W; x++) {
        const i = y * ATMO_W + x;
        const altKm = Math.max(0, atmoElev[i]) * 0.001;
        temp[i] = eqT - altKm * 6.5;
        press[i] = (rng() - 0.5) * 0.25;
        vapor[i] = atmoElev[i] < 0 ? 0.85 : 0.35;
        cloud[i] = 0.08 * rng();
        precip[i] = 0;
        dustAsh[i] = 0;
        snowPack[i] = temp[i] < -3 ? 0.8 : 0;
        soilMoist[i] = atmoElev[i] < 0 ? 1.0 : Math.max(0.05, 0.55 - atmoArid[i] * 0.5);
        stormErupt[i] = 0;
      }
    }
    for (let s = 0; s < 18; s++) stepAtmosphere(6.0);
  }

  // --- Gerçek Zamanlı Küresel Akışkan Atmosfer Adımı (tamamı alandan doğar) ---
  function stepAtmosphere(dtHours) {
    const dt = clamp(dtHours, 0.05, 12.0);
    const sc = sphereCache[ATMO_W];
    dayOfYear = (dayOfYear + dt / 24.0) % 365.0;
    hourOfDay = (hourOfDay + dt) % 24.0;

    const decl = params.axialTiltDeg * Math.sin(TAU * (dayOfYear - 79.0) / 365.0) * DEG2RAD;
    const itczLat = decl * 0.42;
    const sunLon = (12.0 - hourOfDay) * 15.0 * DEG2RAD;
    const stepFrac = clamp(dt * 0.14, 0.01, 0.45);

    // 1. Sıcaklık + Gezegen Rüzgârı + Organik Siklogenez (CISK) + Basınç Gradyanı
    for (let y = 0; y < ATMO_H; y++) {
      const la = sc.lat[y];
      const absL = Math.abs(la - itczLat);
      const fCor = Math.sin(la);
      const zonalBase = absL < 30 * DEG2RAD ? -0.85 : (absL < 60 * DEG2RAD ? 1.05 : -0.58);
      const merBase = -Math.sign(la - itczLat) * Math.sin(clamp(absL / (30 * DEG2RAD), 0, 1) * Math.PI) * 0.38;
      // Gezegen ölçeğinde Rossby/Baroklinik dalga zayıf tohumu (4-5. harmonik)
      const dWave = (absL - 44 * DEG2RAD) / (14 * DEG2RAD);
      const waveAmp = Math.exp(-(dWave * dWave));
      const row = y * ATMO_W;
      for (let x = 0; x < ATMO_W; x++) {
        const i = row + x;
        const isLand = atmoElev[i] >= 0;
        const cosZ = Math.sin(la) * Math.sin(decl) + Math.cos(la) * Math.cos(decl) * Math.cos(sc.lon[x] - sunLon);
        const daily = Math.max(0, cosZ);
        const latEquil = -13 + 42.5 * Math.pow(Math.max(0.05, Math.cos(la - decl * 0.85)), 0.82);
        const targetT = latEquil - Math.max(0, atmoElev[i]) * 0.0065 + (isLand ? (daily - 0.32) * 11.0 : (daily - 0.32) * 1.6);
        const inertia = isLand ? 0.25 : 0.035;
        temp[i] += (targetT - temp[i]) * clamp(stepFrac * inertia * 4.0, 0.01, 0.5);

        // Baroklinik + termal basınç eğilimi
        const rossby = Math.sin(sc.lon[x] * 4.0 + dayOfYear * 0.38 + la * 2.0) * 0.28 * waveAmp;
        const thermLow = isLand ? -0.04 * (temp[i] - 18.0) : 0;
        const dSubH = (absL - 26 * DEG2RAD) / (8 * DEG2RAD);
        const subtropH = 0.55 * Math.exp(-(dSubH * dSubH));

        // Tropik siklogenez (CISK): sıcak okyanus (>26°C) + yüksek nem + düşük sürtünme -> alçak basınç derinleşir!
        let cisk = 0;
        if (!isLand && temp[i] > 25.5 && Math.abs(la) > 7 * DEG2RAD && Math.abs(la) < 30 * DEG2RAD && vapor[i] > 0.78) {
          cisk = -0.14 * (temp[i] - 25.5) * (vapor[i] - 0.72);
        }
        press[i] = clamp(press[i] * (1 - 0.14 * stepFrac) + (rossby + thermLow * 0.2 + subtropH * 0.18 + cisk) * stepFrac * 1.4, -2.6, 2.2);

        // Basınç gradyanı + Coriolis saptırması + dağ sürtünmesi
        const xm = x > 0 ? x - 1 : ATMO_W - 1, xp = x + 1 < ATMO_W ? x + 1 : 0;
        const ym = y > 0 ? y - 1 : 0, yp = y + 1 < ATMO_H ? y + 1 : ATMO_H - 1;
        const dpx = press[row + xp] - press[row + xm];
        const dpy = press[ym * ATMO_W + x] - press[yp * ATMO_W + x];
        // Jeostrofik dönüş: Coriolis alçak basınç çevresinde Kuzey'de saatin tersi, Güney'de saat yönü çevirir
        const geoU = -dpx * 0.85 + dpy * fCor * 1.65;
        const geoV = -dpy * 0.85 - dpx * fCor * 1.65;
        const drag = isLand ? 0.74 : 0.96;
        uWind[i] = clamp((zonalBase + geoU) * drag, -2.8, 2.8);
        vWind[i] = clamp((merBase + geoV) * drag, -2.4, 2.4);
      }
    }

    // 2. Yarı-Lagrangecı Adveksiyon (nem, bulut, toz/kül, basınç)
    for (let y = 0; y < ATMO_H; y++) {
      const invC = 1 / Math.max(0.28, Math.cos(sc.lat[y]));
      for (let x = 0; x < ATMO_W; x++) {
        const i = y * ATMO_W + x;
        const sx = ((x - uWind[i] * stepFrac * 2.1 * invC) % ATMO_W + ATMO_W) % ATMO_W;
        const sy = clamp(y + vWind[i] * stepFrac * 1.6, 0, ATMO_H - 1.001);
        const x0 = Math.floor(sx), y0 = Math.floor(sy);
        const x1 = (x0 + 1) % ATMO_W, y1 = Math.min(ATMO_H - 1, y0 + 1);
        const fx = sx - x0, fy = sy - y0;
        const i00 = y0 * ATMO_W + x0, i10 = y0 * ATMO_W + x1;
        const i01 = y1 * ATMO_W + x0, i11 = y1 * ATMO_W + x1;
        const w00 = (1 - fx) * (1 - fy), w10 = fx * (1 - fy), w01 = (1 - fx) * fy, w11 = fx * fy;
        tmpA[i] = vapor[i00] * w00 + vapor[i10] * w10 + vapor[i01] * w01 + vapor[i11] * w11;
        tmpB[i] = cloud[i00] * w00 + cloud[i10] * w10 + cloud[i01] * w01 + cloud[i11] * w11;
        tmpC[i] = dustAsh[i00] * w00 + dustAsh[i10] * w10 + dustAsh[i01] * w01 + dustAsh[i11] * w11;
        tmpD[i] = press[i00] * w00 + press[i10] * w10 + press[i01] * w01 + press[i11] * w11;
      }
    }

    // 3. Organik Volkan Magma Basıncı (dalma-batma konilerinden kül enjeksiyonu)
    for (let k = 0; k < vents.length; k++) {
      const v = vents[k];
      if (v.erupting) {
        v.eruptHoursLeft -= dt;
        if (v.eruptHoursLeft <= 0) { v.erupting = false; v.stress = 0.05; }
      } else {
        v.stress += dt * (0.0018 + (k % 3) * 0.0005);
        if (v.stress >= 1.0) {
          v.erupting = true;
          v.eruptHoursLeft = 36 + (k % 5) * 14;
        }
      }
    }

    // 4. Buharlaşma, Orografik Yoğuşma, Yağış/Kar, Toz Fırtınası ve Konvektif Şimşek
    stormErupt.fill(0);
    for (let y = 0; y < ATMO_H; y++) {
      const la = sc.lat[y];
      const absL = Math.abs(la - itczLat);
      const dIt2 = (la - itczLat) / (11 * DEG2RAD);
      const dSub2 = (absL - 25 * DEG2RAD) / (8 * DEG2RAD);
      const itcz = Math.exp(-(dIt2 * dIt2));
      const subtropDry = Math.exp(-(dSub2 * dSub2));
      const row = y * ATMO_W;
      for (let x = 0; x < ATMO_W; x++) {
        const i = row + x;
        const isLand = atmoElev[i] >= 0;
        const t = temp[i];

        // Buharlaşma
        const ev = isLand
          ? 0.06 * soilMoist[i] * clamp((t + 5) / 30, 0, 1)
          : 0.26 * Math.exp(0.045 * clamp(t, -10, 32));
        let vap = clamp(tmpA[i] * (1 - 0.08 * stepFrac) + ev * stepFrac, 0.02, 2.2);

        // Orografik yükselme + siklonik yakınsama (düşük basınç çekirdeği)
        const oro = Math.max(0, uWind[i] * atmoDzDx[i] + vWind[i] * atmoDzDy[i]);
        const lowP = Math.max(0, -tmpD[i] * 0.45);
        const satCap = 0.34 + 0.92 * Math.exp(0.05 * clamp(t, -22, 32));
        const overSat = Math.max(0, vap - satCap);
        const cond = (overSat * 0.72 + vap * (0.03 + 0.19 * itcz + oro * 0.78 + lowP * 0.25 - 0.07 * subtropDry)) * stepFrac;
        const condClamped = Math.max(0, Math.min(vap - 0.02, cond));
        vap -= condClamped;

        let cld = clamp(tmpB[i] * (1 - 0.22 * stepFrac) + condClamped * 1.45, 0, 1.35);
        const pr = Math.max(0, cld - 0.38) * 1.15;
        cld = Math.max(0, cld - pr * 0.45 * stepFrac);

        vapor[i] = vap;
        cloud[i] = cld;
        precip[i] = clamp(pr, 0, 1.0);

        if (isLand) {
          if (t < 0.5 && pr > 0.06) snowPack[i] = clamp(snowPack[i] + pr * stepFrac * 0.8, 0, 1);
          else if (t > 2.5) snowPack[i] = Math.max(0, snowPack[i] - (t - 2.5) * 0.02 * stepFrac);
          soilMoist[i] = clamp(soilMoist[i] * (1 - 0.03 * stepFrac) + (t > 0 ? pr * 0.35 * stepFrac : 0), 0.03, 1.0);
        }

        // Çöl toz fırtınası: kurak + düşük nemli arazide güçlü rüzgâr tozu havalandırır
        const spd = Math.hypot(uWind[i], vWind[i]);
        let dustLift = 0;
        if (isLand && atmoArid[i] > 0.40 && soilMoist[i] < 0.32 && spd > 1.02) {
          dustLift = (spd - 1.02) * atmoArid[i] * 0.55;
        }
        dustAsh[i] = clamp(tmpC[i] * (1 - 0.28 * stepFrac) + dustLift * stepFrac, 0, 1.0);
        press[i] = tmpD[i];

        // Konvektif fırtına şiddeti (sıcak yükselme + yüksek yağış / siklon)
        if (pr > 0.32 && (t > 12 || lowP > 0.30)) {
          stormErupt[i] = clamp((pr - 0.28) * 1.5 + lowP * 0.6, 0, 1.0);
        }
      }
    }

    // Aktif volkan bacalarından rüzgâra gerçek kül/duman pompalama
    for (const v of vents) {
      if (!v.erupting) continue;
      const vx = ((Math.round(((v.lon + 180) / 360) * ATMO_W - 0.5)) % ATMO_W + ATMO_W) % ATMO_W;
      const vy = clamp(Math.round(((90 - v.lat) / 180) * ATMO_H - 0.5), 0, ATMO_H - 1);
      for (let dy = -1; dy <= 1; dy++) {
        const yy = clamp(vy + dy, 0, ATMO_H - 1);
        for (let dx = -1; dx <= 1; dx++) {
          const xx = (vx + dx + ATMO_W) % ATMO_W;
          const idx = yy * ATMO_W + xx;
          const w = (dx === 0 && dy === 0) ? 1.0 : 0.45;
          dustAsh[idx] = clamp(dustAsh[idx] + w * 0.55, 0, 1);
          cloud[idx] = clamp(cloud[idx] + w * 0.35, 0, 1.3);
          stormErupt[idx] = Math.max(stormErupt[idx], w * 0.92);
        }
      }
    }

    // 5. WebGL RGBA8 dokularına paketle + gerçek ızgara doruklarından quad FX çıkar
    const rawFx = [];
    for (let y = 0; y < ATMO_H; y++) {
      const latDeg = 90 - ((y + 0.5) / ATMO_H) * 180;
      const row = y * ATMO_W;
      for (let x = 0; x < ATMO_W; x++) {
        const i = row + x;
        const p4 = i * 4;
        atmoRgba[p4]     = Math.round(clamp(cloud[i], 0, 1) * 255);
        atmoRgba[p4 + 1] = Math.round(clamp(precip[i], 0, 1) * 255);
        atmoRgba[p4 + 2] = Math.round(clamp((temp[i] + 28) / 64, 0, 1) * 255);
        atmoRgba[p4 + 3] = Math.round(clamp(dustAsh[i], 0, 1) * 255);

        windRgba[p4]     = Math.round(clamp(uWind[i] / 6.0 + 0.5, 0, 1) * 255);
        windRgba[p4 + 1] = Math.round(clamp(vWind[i] / 6.0 + 0.5, 0, 1) * 255);
        windRgba[p4 + 2] = Math.round(clamp(press[i] / 5.0 + 0.5, 0, 1) * 255);
        windRgba[p4 + 3] = Math.round(clamp(stormErupt[i], 0, 1) * 255);

        // Organik FX odak noktaları (yalnız komşularına göre yerel pik olan yerler)
        const pr = precip[i], da = dustAsh[i], st = stormErupt[i];
        const score = Math.max(pr, da * 0.9, st * 0.95);
        if (score > 0.34 && x % 2 === 0 && y % 2 === 0) {
          const lonDeg = ((x + 0.5) / ATMO_W) * 360 - 180;
          let type = 'rain';
          if (press[i] < -1.05 && Math.abs(latDeg) > 6 && atmoElev[i] < 0) type = 'cyclone';
          else if (pr > 0.25 && temp[i] < 0.0) type = 'blizzard';
          else if (da > 0.42 && atmoArid[i] > 0.35) type = 'sandstorm';
          else if (st > 0.45 && pr > 0.28) type = 'storm';
          else if (pr > 0.28) type = 'rain';
          else continue;
          rawFx.push({
            type, lat: latDeg, lon: lonDeg,
            radiusRad: type === 'cyclone' ? 0.16 : 0.10,
            intensity: clamp(score, 0.25, 1.0),
            flash: st > 0.55 ? st : 0,
            windE: uWind[i], windN: vWind[i]
          });
        }
      }
    }

    // Aktif püsküren bacaları ekle
    for (const v of vents) {
      if (!v.erupting) continue;
      rawFx.push({
        type: 'volcano', lat: v.lat, lon: v.lon,
        radiusRad: 0.085, intensity: 0.95,
        flash: 0.85 + 0.15 * Math.sin(hourOfDay * 1.9 + v.lon),
        windE: 0.6, windN: 0.25
      });
    }

    rawFx.sort((a, b) => b.intensity - a.intensity);
    const fxEvents = [];
    for (const c of rawFx) {
      if (fxEvents.every((e) => (c.lat - e.lat) ** 2 + (c.lon - e.lon) ** 2 > 140)) {
        fxEvents.push(c);
      }
      if (fxEvents.length >= 14) break;
    }
    lastMetrics.activeSystems = fxEvents.length;

    return {
      dayOfYear, hourOfDay, myr: params.myr,
      metrics: lastMetrics,
      fxEvents
    };
  }

  return {
    getParams: () => ({ ...params }),
    setParams(patch) { Object.assign(params, patch); },
    initFromBaked(data) {
      if (data.params) Object.assign(params, data.params);
      if (data.setup) setup = data.setup;
      if (data.metrics) Object.assign(lastMetrics, data.metrics);
      syncTerrainToAtmo(data.elev, data.meta, data.width, data.height, data.vents || []);
      initAtmosphereFields();
      return stepAtmosphere(0.5);
    },
    resetSupercontinent(cfg = {}) {
      Object.assign(params, cfg);
      params.myr = 0.0;
      setup = buildSetup(params.seed, params.plates);
      fragCache = buildFragCache(setup, GEOL_W, GEOL_H);
      refineFragCache = null;
      const res = evaluateTectonics(setup, fragCache, 0.0, GEOL_W, GEOL_H, params.seaLevelM, false);
      syncTerrainToAtmo(res.elev, res.meta, res.width, res.height, res.vents);
      initAtmosphereFields();
      const atmoState = stepAtmosphere(0.5);
      return { terrain: res, atmoState };
    },
    stepGeology(dMyr) {
      if (!setup) {
        setup = buildSetup(params.seed, params.plates);
        fragCache = buildFragCache(setup, GEOL_W, GEOL_H);
      }
      if (!fragCache) fragCache = buildFragCache(setup, GEOL_W, GEOL_H);
      params.myr = clamp(params.myr + dMyr, 0, 240);
      const res = evaluateTectonics(setup, fragCache, params.myr, GEOL_W, GEOL_H, params.seaLevelM, false);
      syncTerrainToAtmo(res.elev, res.meta, res.width, res.height, res.vents);
      const atmoState = stepAtmosphere(1.0);
      return { terrain: res, atmoState };
    },
    refineHydrology() {
      if (!setup) setup = buildSetup(params.seed, params.plates);
      if (!refineFragCache) refineFragCache = buildFragCache(setup, REFINE_W, REFINE_H);
      const res = evaluateTectonics(setup, refineFragCache, params.myr, REFINE_W, REFINE_H, params.seaLevelM, true);
      syncTerrainToAtmo(res.elev, res.meta, res.width, res.height, res.vents);
      const atmoState = stepAtmosphere(1.0);
      return { terrain: res, atmoState };
    },
    stepAtmosphere,
    getBuffers: () => ({ atmoRgba, windRgba })
  };
}
