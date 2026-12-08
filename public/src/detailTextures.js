// Mipmapped procedural texture synthesis for painterly terrain, bathymetric AO,
// underwater caustics, and atmospheric weather quads (zero network assets).

function clamp01(v) {
  return v < 0 ? 0 : (v > 1 ? 1 : v);
}

function clamp255(v) {
  return v < 0 ? 0 : (v > 255 ? 255 : (v + 0.5) | 0);
}

function hash2(ix, iy, seed) {
  let n = Math.imul(ix, 374761393) + Math.imul(iy, 668265263) + Math.imul(seed, 1442695041);
  n = (n ^ (n >>> 13)) | 0;
  n = Math.imul(n, 1274126177);
  n = (n ^ (n >>> 16)) >>> 0;
  return n / 4294967295;
}

// Seamless toroidal Voronoi evaluation on [0, 1)^2 with periodic cell count N.
function voronoiPeriodic(u, v, n, seed) {
  const gx = u * n;
  const gy = v * n;
  const ix = Math.floor(gx);
  const iy = Math.floor(gy);
  const fx = gx - ix;
  const fy = gy - iy;

  let d1 = 99.0;
  let d2 = 99.0;
  let id = 0.0;

  for (let oy = -1; oy <= 1; oy++) {
    const cy = (((iy + oy) % n) + n) % n;
    for (let ox = -1; ox <= 1; ox++) {
      const cx = (((ix + ox) % n) + n) % n;
      const jx = 0.14 + 0.72 * hash2(cx, cy, seed);
      const jy = 0.14 + 0.72 * hash2(cx, cy, seed + 71);
      const dx = ox + jx - fx;
      const dy = oy + jy - fy;
      const d = Math.hypot(dx, dy);
      if (d < d1) {
        d2 = d1;
        d1 = d;
        id = hash2(cx, cy, seed + 193);
      } else if (d < d2) {
        d2 = d;
      }
    }
  }
  return { d1, d2, edge: d2 - d1, id };
}

function valueNoisePeriodic(u, v, n, seed) {
  const gx = u * n;
  const gy = v * n;
  const ix = Math.floor(gx);
  const iy = Math.floor(gy);
  const fx = gx - ix;
  const fy = gy - iy;
  const sx = fx * fx * (3 - 2 * fx);
  const sy = fy * fy * (3 - 2 * fy);

  const x0 = ((ix % n) + n) % n;
  const y0 = ((iy % n) + n) % n;
  const x1 = (x0 + 1) % n;
  const y1 = (y0 + 1) % n;

  const v00 = hash2(x0, y0, seed);
  const v10 = hash2(x1, y0, seed);
  const v01 = hash2(x0, y1, seed);
  const v11 = hash2(x1, y1, seed);

  const a = v00 + (v10 - v00) * sx;
  const b = v01 + (v11 - v01) * sx;
  return a + (b - a) * sy;
}

// Seamless periodic gouache stroke pattern along rotated axes (integer periods on torus).
function brushLayer(u, v, freqU, freqV, kU, kV, seed) {
  const su = ((u * kU + v * kV) % 1 + 1) % 1;
  const sv = ((-u * kV + v * kU) % 1 + 1) % 1;
  const body = valueNoisePeriodic(su, sv, freqU, seed);
  const bristle = valueNoisePeriodic(su, sv, freqV, seed + 37);
  // Elongate brush streaks along primary axis
  const cell = valueNoisePeriodic(su, sv * 0.5, freqU, seed + 97);
  return 0.52 * body + 0.28 * bristle + 0.20 * cell;
}

function applyMaxAniso(gl) {
  const ext =
    gl.getExtension('EXT_texture_filter_anisotropic') ||
    gl.getExtension('MOZ_EXT_texture_filter_anisotropic') ||
    gl.getExtension('WEBKIT_EXT_texture_filter_anisotropic');
  if (!ext) return;
  const maxAniso = gl.getParameter(ext.MAX_TEXTURE_MAX_ANISOTROPY_EXT) || 1;
  gl.texParameterf(gl.TEXTURE_2D, ext.TEXTURE_MAX_ANISOTROPY_EXT, Math.min(16, maxAniso));
}

export function enableAnisotropy(gl, tex) {
  gl.bindTexture(gl.TEXTURE_2D, tex);
  applyMaxAniso(gl);
}

// 512x512 seamless toroidal RGBA8 detail texture:
// R: chiseled Voronoi limestone/rock facets & fractures
// G: directional gouache brushstroke grain
// B: sculpted tree crown clusters & dark canopy crevices
// A: crisp dual-layer underwater caustics web
export function buildDetailTexture(gl) {
  const S = 512;
  const data = new Uint8Array(S * S * 4);

  for (let y = 0; y < S; y++) {
    const v = y / S;
    for (let x = 0; x < S; x++) {
      const u = x / S;
      const idx = (y * S + x) * 4;

      // R: Faceted stone (Voronoi plane tilt + sharp F2-F1 crevice cracks + sedimentary strata)
      const c0 = voronoiPeriodic(u, v, 8, 11);
      const c1 = voronoiPeriodic(u, v, 18, 29);
      const c2 = voronoiPeriodic(u, v, 36, 53);
      const crack0 = clamp01((c0.edge - 0.010) / 0.095);
      const crack1 = clamp01((c1.edge - 0.014) / 0.115);
      const planeVal = 0.55 * (0.35 + 0.65 * c0.id) + 0.30 * (0.35 + 0.65 * c1.id) + 0.15 * c2.id;
      const b1 = brushLayer(u, v, 10, 26, 2, 1, 101);
      const strata = 0.5 + 0.5 * Math.sin((v * 24.0 + (b1 - 0.5) * 1.6) * Math.PI * 2.0);
      const rockRaw = planeVal * (0.28 + 0.72 * crack0) * (0.58 + 0.42 * crack1) + 0.09 * (1.0 - c1.d1);
      const rock = clamp01(rockRaw * 0.78 + strata * 0.22);

      // G: Painterly directional gouache brushwork (centered ~0.5)
      const b2 = brushLayer(u, v, 16, 42, -1, 2, 211);
      const fine = valueNoisePeriodic(u, v, 64, 313);
      const brush = clamp01(0.5 + (b1 - 0.5) * 0.92 + (b2 - 0.5) * 0.64 + (fine - 0.5) * 0.34);

      // B: Sculpted canopy crowns (clustered domes + deep shadow gaps)
      const t0 = voronoiPeriodic(u, v, 14, 401);
      const t1 = voronoiPeriodic(u, v, 28, 509);
      const crown0 = clamp01(1.0 - t0.d1 * 1.48);
      const crown1 = clamp01(1.0 - t1.d1 * 1.45);
      const rimGap = clamp01((t0.edge - 0.01) / 0.12);
      const foliage = clamp01((0.64 * Math.pow(crown0, 0.72) + 0.36 * Math.pow(crown1, 0.8)) * (0.22 + 0.78 * rimGap) + 0.14 * t0.id);

      // A: Crisp Mediterranean Voronoi caustics web
      const w0 = voronoiPeriodic(u, v, 11, 617);
      const w1 = voronoiPeriodic(u + 0.23, v + 0.41, 19, 733);
      const web0 = Math.exp(-w0.edge * 26.0);
      const web1 = Math.exp(-w1.edge * 28.0);
      const caustic = clamp01(0.72 * web0 + 0.64 * web1);

      data[idx]     = clamp255(rock * 255);
      data[idx + 1] = clamp255(brush * 255);
      data[idx + 2] = clamp255(foliage * 255);
      data[idx + 3] = clamp255(caustic * 255);
    }
  }

  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, S, S, 0, gl.RGBA, gl.UNSIGNED_BYTE, data);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.generateMipmap(gl.TEXTURE_2D);
  applyMaxAniso(gl);
  return tex;
}

// 2048x1024 bathymetry + multi-scale terrain AO + smoothed littoral shelf:
// R,G: smooth central-diff elevation gradients encoded around 0.5
// B:   multi-radius (1/3/7 px) valley AO (<0.5) & ridge highlight (>0.5)
// A:   pre-smoothed coastal shelf / wet surf mask (-450m .. +350m)
export function buildTopoAuxTexture(gl, elevArr, metaArr, width, height) {
  const N = width * height;
  const out = new Uint8Array(N * 4);

  function idx(x, y) {
    const xx = (x + width) % width;
    const yy = y < 0 ? 0 : (y >= height ? height - 1 : y);
    return yy * width + xx;
  }

  for (let y = 0; y < height; y++) {
    const ym1 = y > 0 ? y - 1 : 0;
    const yp1 = y + 1 < height ? y + 1 : height - 1;
    const ym3 = y >= 3 ? y - 3 : 0;
    const yp3 = y + 3 < height ? y + 3 : height - 1;
    const ym7 = y >= 7 ? y - 7 : 0;
    const yp7 = y + 7 < height ? y + 7 : height - 1;

    const row = y * width;
    const rowM1 = ym1 * width;
    const rowP1 = yp1 * width;
    const rowM3 = ym3 * width;
    const rowP3 = yp3 * width;
    const rowM7 = ym7 * width;
    const rowP7 = yp7 * width;

    for (let x = 0; x < width; x++) {
      const xm1 = x > 0 ? x - 1 : width - 1;
      const xp1 = x + 1 < width ? x + 1 : 0;
      const xm3 = x >= 3 ? x - 3 : width + x - 3;
      const xp3 = x + 3 < width ? x + 3 : x + 3 - width;
      const xm7 = x >= 7 ? x - 7 : width + x - 7;
      const xp7 = x + 7 < width ? x + 7 : x + 7 - width;

      const cIdx = row + x;
      const hC = elevArr[cIdx];

      // Smooth Sobel-like elevation slope
      const hL = elevArr[row + xm1] * 2 + elevArr[rowM1 + xm1] + elevArr[rowP1 + xm1];
      const hR = elevArr[row + xp1] * 2 + elevArr[rowM1 + xp1] + elevArr[rowP1 + xp1];
      const hD = elevArr[rowM1 + x] * 2 + elevArr[rowM1 + xm1] + elevArr[rowM1 + xp1];
      const hU = elevArr[rowP1 + x] * 2 + elevArr[rowP1 + xm1] + elevArr[rowP1 + xp1];

      const gx = (hR - hL) * 0.00074;
      const gy = (hU - hD) * 0.00074;

      // Multi-radius neighborhood elevation average (1, 3, 7 px) -> valley AO vs ridge highlight
      const avg1 = (
        elevArr[row + xm1] + elevArr[row + xp1] +
        elevArr[rowM1 + x] + elevArr[rowP1 + x]
      ) * 0.25;
      const avg3 = (
        elevArr[row + xm3] + elevArr[row + xp3] +
        elevArr[rowM3 + x] + elevArr[rowP3 + x] +
        elevArr[rowM3 + xm3] + elevArr[rowM3 + xp3] +
        elevArr[rowP3 + xm3] + elevArr[rowP3 + xp3]
      ) * 0.125;
      const avg7 = (
        elevArr[row + xm7] + elevArr[row + xp7] +
        elevArr[rowM7 + x] + elevArr[rowP7 + x] +
        elevArr[rowM7 + xm7] + elevArr[rowM7 + xp7] +
        elevArr[rowP7 + xm7] + elevArr[rowP7 + xp7]
      ) * 0.125;

      const diff = (hC - avg1) * 0.45 + (hC - avg3) * 0.35 + (hC - avg7) * 0.20;
      const ao = clamp01(0.52 + Math.tanh(diff / 220.0) * 0.46);

      // Smooth littoral coastal band (-450m .. +350m) using 3x3 average elevation + land fraction
      const eAvg = (
        hC * 2 +
        elevArr[row + xm1] + elevArr[row + xp1] +
        elevArr[rowM1 + x] + elevArr[rowP1 + x] +
        elevArr[rowM1 + xm1] + elevArr[rowM1 + xp1] +
        elevArr[rowP1 + xm1] + elevArr[rowP1 + xp1]
      ) * 0.1;

      const landC = (metaArr[idx(x, y)] & 1);
      const landFrac = (
        landC * 2 +
        (metaArr[row + xm1] & 1) + (metaArr[row + xp1] & 1) +
        (metaArr[rowM1 + x] & 1) + (metaArr[rowP1 + x] & 1) +
        (metaArr[rowM1 + xm1] & 1) + (metaArr[rowM1 + xp1] & 1) +
        (metaArr[rowP1 + xm1] & 1) + (metaArr[rowP1 + xp1] & 1)
      ) * 0.1;

      let coastal;
      if (eAvg < -520) {
        coastal = 0.0;
      } else if (eAvg < -10) {
        coastal = ((eAvg + 520) / 510) * 0.62;
      } else {
        coastal = 0.62 + clamp01((eAvg + 10) / 360) * 0.38;
      }
      coastal = clamp01(coastal * 0.72 + landFrac * 0.28);

      const o = cIdx * 4;
      out[o]     = clamp255((0.5 + Math.max(-0.48, Math.min(0.48, gx))) * 255);
      out[o + 1] = clamp255((0.5 + Math.max(-0.48, Math.min(0.48, gy))) * 255);
      out[o + 2] = clamp255(ao * 255);
      out[o + 3] = clamp255(coastal * 255);
    }
  }

  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, out);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.generateMipmap(gl.TEXTURE_2D);
  applyMaxAniso(gl);
  return tex;
}

// 256x256 2x2 weather sprite atlas (RGBA8, mipmapped):
// Quadrant (0,0) u:[0.00..0.50] v:[0.00..0.50]: Turbulent ash / smoke wisp
// Quadrant (1,0) u:[0.50..1.00] v:[0.00..0.50]: Volumetric slanted rain curtain streaks
// Quadrant (0,1) u:[0.00..0.50] v:[0.50..1.00]: Tapered incandescent ember streak
// Quadrant (1,1) u:[0.50..1.00] v:[0.50..1.00]: Wind-blown dust / snow veil smear
export function buildWeatherSpriteTexture(gl) {
  const S = 256;
  const H = 128;
  const data = new Uint8Array(S * S * 4);

  function setPx(x, y, r, g, b, a) {
    const i = (y * S + x) * 4;
    data[i]     = clamp255(r * 255);
    data[i + 1] = clamp255(g * 255);
    data[i + 2] = clamp255(b * 255);
    data[i + 3] = clamp255(a * 255);
  }

  // (0,0) Bottom-left: Turbulent multi-lobe smoke/ash puff (not a flat circle)
  for (let y = 0; y < H; y++) {
    const ny = (y + 0.5) / H;
    for (let x = 0; x < H; x++) {
      const nx = (x + 0.5) / H;
      const dx = nx - 0.5;
      const dy = ny - 0.5;
      const n1 = valueNoisePeriodic(nx, ny, 5, 811);
      const n2 = valueNoisePeriodic(nx, ny, 11, 823);
      const warp = (n1 - 0.5) * 0.24 + (n2 - 0.5) * 0.12;
      const rad = Math.hypot(dx * 1.1, dy * 0.92) + warp;
      const alpha = clamp01(1.0 - smoothRange(0.18, 0.48, rad)) * (0.55 + 0.45 * n1);
      // Painterly shading inside puff: slightly brighter top-right rim, soot belly bottom-left
      const shade = clamp01(0.56 + 0.26 * (dx + dy) + 0.24 * (n2 - 0.5));
      setPx(x, y, shade, shade * 0.96, shade * 0.92, alpha);
    }
  }

  // (1,0) Bottom-right: Volumetric slanted rain curtain sheet (diagonal soft streaks)
  for (let y = 0; y < H; y++) {
    const ny = (y + 0.5) / H;
    const vEnv = Math.sin(ny * Math.PI);
    const vFade = vEnv * vEnv;
    for (let x = 0; x < H; x++) {
      const nx = (x + 0.5) / H;
      const hEnv = Math.sin(nx * Math.PI);
      // Slant along u - 0.36 * v
      const su = nx - (ny - 0.5) * 0.34;
      const streak =
        0.55 * Math.pow(0.5 + 0.5 * Math.sin(su * Math.PI * 16.0 + 0.4), 6.0) +
        0.45 * Math.pow(0.5 + 0.5 * Math.sin(su * Math.PI * 28.0 + 1.9), 8.0);
      const breakUp = valueNoisePeriodic(su, ny * 0.6, 8, 853);
      const curtain = (0.14 + 0.86 * streak) * (0.45 + 0.55 * breakUp);
      const alpha = clamp01(hEnv * vFade * curtain * 1.15);
      const tone = 0.82 + 0.18 * streak;
      setPx(H + x, y, tone * 0.86, tone * 0.94, tone, alpha);
    }
  }

  // (0,1) Top-left: Tapered incandescent ember / spark streak (vertical teardrop comet)
  for (let y = 0; y < H; y++) {
    const ny = (y + 0.5) / H;
    for (let x = 0; x < H; x++) {
      const nx = (x + 0.5) / H;
      const dx = Math.abs(nx - 0.5) * 2.0;
      // Head at top (ny ~ 0.72), long tapered tail downward
      const head = Math.exp(-((ny - 0.72) * (ny - 0.72) * 28.0 + dx * dx * 18.0));
      const tailLen = ny < 0.74 ? Math.pow(clamp01(ny / 0.74), 1.45) : Math.max(0, 1.0 - (ny - 0.74) / 0.20);
      const tailW = 0.08 + 0.24 * Math.pow(clamp01(ny / 0.74), 0.7);
      const tail = Math.exp(-(dx * dx) / (tailW * tailW)) * tailLen;
      const core = clamp01(head * 1.35 + tail * 0.75);
      const r = clamp01(core * 1.45);
      const g = clamp01(Math.pow(core, 1.25) * 1.15);
      const b = clamp01(Math.pow(core, 2.3) * 0.95);
      setPx(x, H + y, r, g, b, clamp01(core * 1.15));
    }
  }

  // (1,1) Top-right: Wind-swept snow / dust veil smear
  for (let y = 0; y < H; y++) {
    const ny = (y + 0.5) / H;
    const vEnv = Math.sin(ny * Math.PI);
    for (let x = 0; x < H; x++) {
      const nx = (x + 0.5) / H;
      const hEnv = Math.sin(nx * Math.PI);
      const wisp1 = valueNoisePeriodic(nx * 0.45, ny * 1.4, 7, 907);
      const wisp2 = valueNoisePeriodic(nx * 0.8 + 0.2, ny * 2.2, 12, 919);
      const streak = 0.58 * wisp1 + 0.42 * wisp2;
      const alpha = clamp01(hEnv * hEnv * vEnv * Math.pow(streak, 1.2) * 1.35);
      setPx(H + x, H + y, 1.0, 0.99, 0.97, alpha);
    }
  }

  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, S, S, 0, gl.RGBA, gl.UNSIGNED_BYTE, data);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.generateMipmap(gl.TEXTURE_2D);
  return tex;
}

function smoothRange(e0, e1, x) {
  const t = clamp01((x - e0) / (e1 - e0));
  return t * t * (3 - 2 * t);
}
