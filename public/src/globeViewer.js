import {
  STAR_VS, STAR_FS,
  TERRAIN_VS, TERRAIN_FS,
  WATER_VS, WATER_FS,
  CLOUD_VS, CLOUD_FS,
  ATMO_VS, ATMO_FS,
  FX_LINE_VS, FX_LINE_FS,
  FX_QUAD_VS, FX_QUAD_FS,
  SOLID_VS, SOLID_FS,
  TREE_VS, TREE_FS,
  OVERLAY_VS, OVERLAY_FS
} from './shaders.js';
import { createWeatherSim, MAX_EVENTS } from './weatherSim.js';
import { buildDetailTexture, buildTopoAuxTexture, buildWeatherSpriteTexture, enableAnisotropy } from './detailTextures.js';
import { TOWER_STATUS, SETTLEMENT_KIND } from './store.js';
import { createFlow } from './flowLayer.js';
import { FLAT_W, FLAT_H, FLAT_YMAX, flatYOf, latOfFlatY } from './flatProj.js';

const DEG2RAD = Math.PI / 180;
const RAD2DEG = 180 / Math.PI;
const EARTH_R_KM = 6371.0;
const FLAT_SUN = [-0.45, 0.55, 0.70]; // düz harita sabit ışık: (doğu, kuzey, yukarı)

function hexToRgb01(hex) {
  const n = parseInt(hex.replace('#', ''), 16);
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
}

function mat4Identity() {
  const m = new Float32Array(16);
  m[0] = m[5] = m[10] = m[15] = 1;
  return m;
}

function mat4Multiply(a, b) {
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      out[c * 4 + r] =
        a[0 * 4 + r] * b[c * 4 + 0] +
        a[1 * 4 + r] * b[c * 4 + 1] +
        a[2 * 4 + r] * b[c * 4 + 2] +
        a[3 * 4 + r] * b[c * 4 + 3];
    }
  }
  return out;
}

function mat4Invert(m) {
  const inv = new Float32Array(16);
  const a = m;
  inv[0] = a[5]*a[10]*a[15] - a[5]*a[11]*a[14] - a[9]*a[6]*a[15] + a[9]*a[7]*a[14] + a[13]*a[6]*a[11] - a[13]*a[7]*a[10];
  inv[4] = -a[4]*a[10]*a[15] + a[4]*a[11]*a[14] + a[8]*a[6]*a[15] - a[8]*a[7]*a[14] - a[12]*a[6]*a[11] + a[12]*a[7]*a[10];
  inv[8] = a[4]*a[9]*a[15] - a[4]*a[11]*a[13] - a[8]*a[5]*a[15] + a[8]*a[7]*a[13] + a[12]*a[5]*a[11] - a[12]*a[7]*a[9];
  inv[12] = -a[4]*a[9]*a[14] + a[4]*a[10]*a[13] + a[8]*a[5]*a[14] - a[8]*a[6]*a[13] - a[12]*a[5]*a[10] + a[12]*a[6]*a[9];
  inv[1] = -a[1]*a[10]*a[15] + a[1]*a[11]*a[14] + a[9]*a[2]*a[15] - a[9]*a[3]*a[14] - a[13]*a[2]*a[11] + a[13]*a[3]*a[10];
  inv[5] = a[0]*a[10]*a[15] - a[0]*a[11]*a[14] - a[8]*a[2]*a[15] + a[8]*a[3]*a[14] + a[12]*a[2]*a[11] - a[12]*a[3]*a[10];
  inv[9] = -a[0]*a[9]*a[15] + a[0]*a[11]*a[13] + a[8]*a[1]*a[15] - a[8]*a[3]*a[13] - a[12]*a[1]*a[11] + a[12]*a[3]*a[9];
  inv[13] = a[0]*a[9]*a[14] - a[0]*a[10]*a[13] - a[8]*a[1]*a[14] + a[8]*a[2]*a[13] + a[12]*a[1]*a[10] - a[12]*a[2]*a[9];
  inv[2] = a[1]*a[6]*a[15] - a[1]*a[7]*a[14] - a[5]*a[2]*a[15] + a[5]*a[3]*a[14] + a[13]*a[2]*a[7] - a[13]*a[3]*a[6];
  inv[6] = -a[0]*a[6]*a[15] + a[0]*a[7]*a[14] + a[4]*a[2]*a[15] - a[4]*a[3]*a[14] - a[12]*a[2]*a[7] + a[12]*a[3]*a[6];
  inv[10] = a[0]*a[5]*a[15] - a[0]*a[7]*a[13] - a[4]*a[1]*a[15] + a[4]*a[3]*a[13] + a[12]*a[1]*a[7] - a[12]*a[3]*a[5];
  inv[14] = -a[0]*a[5]*a[14] + a[0]*a[6]*a[13] + a[4]*a[1]*a[14] - a[4]*a[2]*a[13] - a[12]*a[1]*a[6] + a[12]*a[2]*a[5];
  inv[3] = -a[1]*a[6]*a[11] + a[1]*a[7]*a[10] + a[5]*a[2]*a[11] - a[5]*a[3]*a[10] - a[9]*a[2]*a[7] + a[9]*a[3]*a[6];
  inv[7] = a[0]*a[6]*a[11] - a[0]*a[7]*a[10] - a[4]*a[2]*a[11] + a[4]*a[3]*a[10] + a[8]*a[2]*a[7] - a[8]*a[3]*a[6];
  inv[11] = -a[0]*a[5]*a[11] + a[0]*a[7]*a[9] + a[4]*a[1]*a[11] - a[4]*a[3]*a[9] - a[8]*a[1]*a[7] + a[8]*a[3]*a[5];
  inv[15] = a[0]*a[5]*a[10] - a[0]*a[6]*a[9] - a[4]*a[1]*a[10] + a[4]*a[2]*a[9] + a[8]*a[1]*a[6] - a[8]*a[2]*a[5];
  const det = a[0]*inv[0] + a[1]*inv[4] + a[2]*inv[8] + a[3]*inv[12];
  if (Math.abs(det) < 1e-12) return mat4Identity();
  const s = 1.0 / det;
  for (let i = 0; i < 16; i++) inv[i] *= s;
  return inv;
}

function mat4Perspective(fovRad, aspect, near, far) {
  const f = 1.0 / Math.tan(fovRad * 0.5);
  const m = new Float32Array(16);
  m[0] = f / Math.max(aspect, 0.01);
  m[5] = f;
  m[10] = (far + near) / (near - far);
  m[11] = -1;
  m[14] = (2 * far * near) / (near - far);
  return m;
}

function mat4Ortho(l, r, b, t, n, f) {
  const m = new Float32Array(16);
  m[0] = 2 / (r - l);
  m[5] = 2 / (t - b);
  m[10] = -2 / (f - n);
  m[12] = -(r + l) / (r - l);
  m[13] = -(t + b) / (t - b);
  m[14] = -(f + n) / (f - n);
  m[15] = 1;
  return m;
}

function mat4LookAt(eye, target, up) {
  let zx = eye[0] - target[0], zy = eye[1] - target[1], zz = eye[2] - target[2];
  let len = Math.hypot(zx, zy, zz) || 1;
  zx /= len; zy /= len; zz /= len;
  let xx = up[1]*zz - up[2]*zy, xy = up[2]*zx - up[0]*zz, xz = up[0]*zy - up[1]*zx;
  len = Math.hypot(xx, xy, xz) || 1;
  xx /= len; xy /= len; xz /= len;
  const yx = zy*xz - zz*xy, yy = zz*xx - zx*xz, yz = zx*xy - zy*xx;
  const m = new Float32Array(16);
  m[0]=xx; m[1]=yx; m[2]=zx; m[3]=0;
  m[4]=xy; m[5]=yy; m[6]=zy; m[7]=0;
  m[8]=xz; m[9]=yz; m[10]=zz; m[11]=0;
  m[12]=-(xx*eye[0]+xy*eye[1]+xz*eye[2]);
  m[13]=-(yx*eye[0]+yy*eye[1]+yz*eye[2]);
  m[14]=-(zx*eye[0]+zy*eye[1]+zz*eye[2]);
  m[15]=1;
  return m;
}

function compileShader(gl, type, src) {
  const sh = gl.createShader(type);
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    throw new Error(gl.getShaderInfoLog(sh) || 'Shader derleme hatası');
  }
  return sh;
}

function createProgram(gl, vsSrc, fsSrc) {
  const p = gl.createProgram();
  gl.attachShader(p, compileShader(gl, gl.VERTEX_SHADER, vsSrc));
  gl.attachShader(p, compileShader(gl, gl.FRAGMENT_SHADER, fsSrc));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
    throw new Error(gl.getProgramInfoLog(p) || 'Program bağlama hatası');
  }
  return p;
}

const DBG_VIEW = Number(new URLSearchParams(location.search).get('dbg')) || 0; // yalnız geliştirme: ?dbg=N gri ara görüntü
export function greatCircleKm(lat1Deg, lon1Deg, lat2Deg, lon2Deg, rKm = EARTH_R_KM) {
  const p1 = lat1Deg * DEG2RAD, p2 = lat2Deg * DEG2RAD;
  const dp = (lat2Deg - lat1Deg) * DEG2RAD;
  const dl = (lon2Deg - lon1Deg) * DEG2RAD;
  const a = Math.sin(dp / 2) ** 2 + Math.cos(p1) * Math.cos(p2) * Math.sin(dl / 2) ** 2;
  return 2 * rKm * Math.atan2(Math.sqrt(a), Math.sqrt(Math.max(0, 1 - a)));
}

function cross(a, b) {
  return [a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]];
}

function norm3(v) {
  const l = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0] / l, v[1] / l, v[2] / l];
}

export function createGlobeViewer({ canvas, pinOverlay, store, onCursor, onSection, onSelectItem, onToast, onLodChange = () => {}, onCompass = () => {}, onSimUpdate = () => {} }) {
  const gl = canvas.getContext('webgl2', { antialias: (window.devicePixelRatio || 1) < 1.5, alpha: false, powerPreference: 'high-performance' });
  if (!gl) throw new Error('WebGL2 desteklenmiyor');

  // Uniform konumu önbelleği: her karede yüzlerce getUniformLocation çağrısı kalktı
  {
    const ulCache = new WeakMap();
    const rawUL = gl.getUniformLocation.bind(gl);
    gl.getUniformLocation = (prog, name) => {
      let m = ulCache.get(prog);
      if (!m) { m = new Map(); ulCache.set(prog, m); }
      let v = m.get(name);
      if (v === undefined) { v = rawUL(prog, name); m.set(name, v); }
      return v;
    };
  }

  // Mobil cihaz ve dokunmatik algılama (iPhone / Android GPU & ekran uyumu)
  const isMobile = (typeof window !== 'undefined') && (
    (window.matchMedia && window.matchMedia('(pointer: coarse)').matches) ||
    /iPhone|iPad|iPod|Android/i.test(navigator.userAgent || '')
  );

  const viewState = {
    projTarget: 0,
    projMix: 0,
    mode: 0,
    relief: 36.0,
    showRivers: true,
    showWater: true,
    showClouds: true,
    showEvents: true,
    showForest: true,
    showGrid: false,
    showCountries: false,
    showContours: false,
    showRings: true,
    showArcs: true,
    showWind: false,
    showCurrent: false,
    flowMonth: 0.5,
    sunAzDeg: 300,
    sunElDeg: 24,
    tool: 'orbit',
    defaultTowerStatus: 'active',
    defaultSettlementKind: 'city',
    targetLat: 16 * DEG2RAD,
    targetLon: 4 * DEG2RAD,
    range: 2.22,
    heading: 0,
    tilt: 0,
    flatX: 0.0,
    flatY: 0.0,
    flatHalfH: FLAT_YMAX * 1.06,
    flyAnim: null,
    sectionA: null,
    sectionB: null
  };

  let WORLD = null;
  let gridW = 2048, gridH = 1024;
  let elevArr = null;
  let metaArr = null;
  let riverArr = null;
  let diagArr = null;
  let regionByCode = [];
  // Örneklemeli orman: yalnız yakın yamada, dünyaya sabitlenmiş hücre ızgarasından (meta.g yoğunluğu)
  const TREE_N = isMobile ? 64 : 96, TREE_MAX = isMobile ? 4000 : 11000;
  let treeProg, treeVao, treeBuf, treeCount = 0, treeKey = '';
  const treeData = new Float32Array(TREE_MAX * 4);
  function hash2i(i, j, k) {
    let h = (Math.imul(i, 374761393) + Math.imul(j, 668265263) + Math.imul(k, 2147483647)) | 0;
    h = Math.imul(h ^ (h >>> 13), 1274126177);
    return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
  }
  function updateTrees(rect) {
    const W = gridW, H = gridH;
    const latSpanDeg = rect[3] * 180;
    const d = Math.pow(2, Math.round(Math.log2(Math.max(1e-4, latSpanDeg / TREE_N)))); // hücre (derece)
    const cLat = (0.5 - (rect[1] + rect[3] * 0.5)) * Math.PI;
    const cosL = Math.max(0.28, Math.round(Math.cos(cLat) * 20) / 20);
    const dv = d / 180, du = d / 360 / cosL;
    const i0 = Math.floor(rect[0] / du), i1 = Math.ceil((rect[0] + rect[2]) / du);
    const j0 = Math.floor(rect[1] / dv), j1 = Math.ceil((rect[1] + rect[3]) / dv);
    const key = i0 + '|' + i1 + '|' + j0 + '|' + j1 + '|' + d + '|' + dataKind + '|' + W + 'x' + H + '|' + Math.round(simState.myr * 5);
    if (key === treeKey) return;
    treeKey = key;
    let n = 0;
    const metaSimOff = dataKind === 'g15' || dataKind === 'tectonic';
    for (let j = j0; j <= j1 && n < TREE_MAX; j++) {
      for (let i = i0; i <= i1 && n < TREE_MAX; i++) {
        const r1 = hash2i(i, j, 1), r2 = hash2i(i, j, 2), r3 = hash2i(i, j, 3), r4 = hash2i(i, j, 4);
        const u = (i + r1) * du, v = (j + r2) * dv;
        if (v < 0.01 || v > 0.99) continue;
        const ix = Math.min(W - 1, Math.floor((u - Math.floor(u)) * W)), iy = Math.min(H - 1, Math.floor(v * H));
        const mi = (iy * W + ix) * 4;
        const g = metaArr[mi + 1] / 255;
        if (g < 0.12) continue;
        if (metaSimOff ? metaArr[mi + 2] > 100 : (metaArr[mi] === 6 || metaArr[mi] === 2)) continue;
        const e = elevArr[iy * W + ix];
        if (e < 10 || e > 1900) continue;
        if (riverArr[iy * W + ix] > 48) continue;
        const ex = elevArr[iy * W + Math.min(W - 1, ix + 1)] - elevArr[iy * W + Math.max(0, ix - 1)];
        if (e < 140 && Math.abs(ex) < 35) continue; // düz bereketli ovada ağaç yok
        if (Math.abs(ex) > 520) continue; // dik yamada ağaç yok
        const p = Math.min(1, (g - 0.12) / 0.35);
        if (r3 > p * 1.15) continue;
        const o = n * 4;
        treeData[o] = u; treeData[o + 1] = v; treeData[o + 2] = dv * Math.PI * 1.45; treeData[o + 3] = r4;
        n++;
      }
    }
    treeCount = n;
    gl.bindBuffer(gl.ARRAY_BUFFER, treeBuf);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, treeData, 0, n * 4);
  }
  let terrainProg, waterProg, solidProg, overlayProg, starProg, cloudProg, atmoProg, fxLineProg, fxQuadProg;
  let terrainLo, terrainMid, terrainPatch;
  let waterLo, waterMid, waterHi, cloudMesh, emptyVao;
  let lastLodLabel = '';
  let lastCompassKey = '';
  let panVelLat = 0;
  let panVelLon = 0;
  let solidVao, solidBuf, solidVertCount = 0;
  let overlayVao, overlayBuf, overlayVertCount = 0;
  let flowVao, flowBuf;
  const flow = createFlow();
  let fxLineVao, fxLineBuf, fxLineVertCount = 0;
  let fxQuadVao, fxQuadBuf, fxQuadCount = 0;
  let lastFrameMs = 0;
  const weatherSim = createWeatherSim();
  const eventPosRadBuf = new Float32Array(MAX_EVENTS * 4);
  const eventDataBuf = new Float32Array(MAX_EVENTS * 4);
  let elevTex, metaTex, riverTex, detailTex, topoAuxTex, fxAtlasTex;
  let atmoTex, windTex, diagTex;
  let dataKind = 'tectonic';
  let tectonicData = null, g0Data = null, g15Data = null;
  let simWorker = null;
  let simState = {
    mode: 'weather',
    mult: 1,
    myr: 150.0,
    dayOfYear: 18,
    hourOfDay: 12,
    metrics: {
      landPct: 25.73, desertLandPct: 15.13, forestLandPct: 16.48,
      landPrecipMeanMm: 293.9, minElevM: -9600, maxElevM: 5950, activeSystems: 0
    }
  };
  let emergentFx = [];
  let countryUniformVec = new Float32Array(30);
  let lastMVP = mat4Identity();
  let lastCamPos = [0, 0, 2.5];
  let overlayDirty = true;

  const pinNodes = new Map();
  let countryNodes = [];

  function latLonToSphere(latDeg, lonDeg, r = 1.0) {
    const la = latDeg * DEG2RAD, lo = lonDeg * DEG2RAD;
    const cl = Math.cos(la);
    return [r * cl * Math.sin(lo), r * Math.sin(la), r * cl * Math.cos(lo)];
  }

  function sampleDataAt(latDeg, lonDeg) {
    if (!WORLD || !elevArr || !metaArr) return null;
    const W = gridW, H = gridH;
    let u = lonDeg / 360 + 0.5;
    u = ((u % 1) + 1) % 1;
    const v = Math.max(0, Math.min(1, 0.5 - latDeg / 180));

    const px = u * W - 0.5;
    const py = v * H - 0.5;
    const fx = px - Math.floor(px);
    const fy = py - Math.floor(py);
    const x0 = ((Math.floor(px) % W) + W) % W;
    const x1 = (x0 + 1) % W;
    const y0 = Math.max(0, Math.min(H - 1, Math.floor(py)));
    const y1 = Math.max(0, Math.min(H - 1, y0 + 1));

    const z00 = elevArr[y0 * W + x0], z10 = elevArr[y0 * W + x1];
    const z01 = elevArr[y1 * W + x0], z11 = elevArr[y1 * W + x1];
    const elevM = (z00 * (1 - fx) + z10 * fx) * (1 - fy) + (z01 * (1 - fx) + z11 * fx) * fy;

    const ix = Math.max(0, Math.min(W - 1, Math.floor(u * W)));
    const iy = Math.max(0, Math.min(H - 1, Math.floor(v * H)));
    const off = (iy * W + ix) * 4;
    const regionCode = metaArr[off];
    const forest = metaArr[off + 1] / 255;
    const shallow = metaArr[off + 2] / 255;
    const river = riverArr ? riverArr[iy * W + ix] / 255 : 0;

    const ixL = (ix - 1 + W) % W, ixR = (ix + 1) % W;
    const iyU = Math.max(0, iy - 1), iyD = Math.min(H - 1, iy + 1);
    const cosL = Math.max(0.18, Math.cos(latDeg * DEG2RAD));
    const stepX = (2 * Math.PI * WORLD.radiusKm * 1000 * cosL) * (2 / W);
    const stepY = (Math.PI * WORLD.radiusKm * 1000) * (2 / H);
    const gx = (elevArr[iy * W + ixR] - elevArr[iy * W + ixL]) / stepX;
    const gy = (elevArr[iyU * W + ix] - elevArr[iyD * W + ix]) / stepY;
    const slopeDeg = Math.atan(Math.hypot(gx, gy)) * RAD2DEG;

    let regionName = 'Açık Deniz';
    let countryId = null;
    if (dataKind === 'tectonic') {
      if (elevM < 0) regionName = elevM > -250 ? 'Kıta Sahanlığı' : (elevM < -6000 ? 'Dalma-Batma Hendeği' : 'Açık Deniz');
      else if (regionCode === 3) regionName = 'İç Göl / Havza';
      else if (regionCode === 2) regionName = 'Volkanik Yay';
      else if (metaArr[off + 3] > 140) regionName = 'Buzul / Yüksek Dağ';
      else if (metaArr[off + 2] > 128) regionName = 'Kurak Kuşak / Çöl';
      else if (metaArr[off + 1] > 110) regionName = 'Orman Havzası';
      else regionName = 'Anakara';
      if (elevM >= 0 && river > 0.36) regionName += ' · Nehir';
      return { lat: latDeg, lon: lonDeg, elevM, slopeDeg, regionCode, countryId: null, regionName, forest, shallow, river };
    }
    if (regionCode >= 1 && regionCode <= 7 && regionByCode[regionCode]) {
      regionName = regionByCode[regionCode].name;
      countryId = regionByCode[regionCode].id;
    } else if (regionCode === 8) {
      regionName = 'Bilinmeyen Topraklar';
      countryId = 'unknown';
    } else if (regionCode === 9) {
      regionName = 'Kutup Buzu';
      countryId = 'polar';
    } else if (shallow > 0.25) {
      regionName = 'Kıta Sahanlığı';
    }
    if (elevM >= 0 && river > 0.36) regionName += ' · Nehir';

    return { lat: latDeg, lon: lonDeg, elevM, slopeDeg, regionCode, countryId, regionName, forest, shallow, river };
  }

  function dispRadiusAt(latDeg, lonDeg) {
    const s = sampleDataAt(latDeg, lonDeg);
    if (!s) return 1.0;
    const canopy = s.elevM > 4 && viewState.showForest ? s.forest * 55 : 0;
    const dispM = s.elevM >= 0
      ? (s.elevM + canopy)
      : Math.max(s.elevM * (viewState.mode === 1 ? 0.52 : 0.35), -4200);
    return 1.0 + (dispM / 1000) * viewState.relief / EARTH_R_KM;
  }

  function flatZAt(latDeg, lonDeg) {
    return (dispRadiusAt(latDeg, lonDeg) - 1.0) * Math.PI;
  }

  function buildUvGridMesh(prog, segU, segV) {
    const verts = new Float32Array((segU + 1) * (segV + 1) * 2);
    let vp = 0;
    for (let y = 0; y <= segV; y++) {
      const v = y / segV;
      for (let x = 0; x <= segU; x++) {
        verts[vp++] = x / segU;
        verts[vp++] = v;
      }
    }
    const indices = new Uint32Array(segU * segV * 6);
    let ip = 0;
    for (let y = 0; y < segV; y++) {
      for (let x = 0; x < segU; x++) {
        const a = y * (segU + 1) + x, b = a + 1, c = a + (segU + 1), d = c + 1;
        indices[ip++] = a; indices[ip++] = c; indices[ip++] = b;
        indices[ip++] = b; indices[ip++] = c; indices[ip++] = d;
      }
    }
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const vbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);
    const loc = gl.getAttribLocation(prog, 'aUV');
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
    const ibo = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);
    gl.bindVertexArray(null);
    return { vao, idxCount: indices.length, free: () => { gl.deleteVertexArray(vao); gl.deleteBuffer(vbo); gl.deleteBuffer(ibo); } };
  }

  function initSolidAndOverlay() {
    solidVao = gl.createVertexArray();
    gl.bindVertexArray(solidVao);
    solidBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, solidBuf);
    for (const [name, offset] of [['aSpherePos', 0], ['aFlatPos', 12], ['aSphereNorm', 24], ['aFlatNorm', 36], ['aColor', 48]]) {
      const loc = gl.getAttribLocation(solidProg, name);
      if (loc >= 0) {
        gl.enableVertexAttribArray(loc);
        gl.vertexAttribPointer(loc, 3, gl.FLOAT, false, 60, offset);
      }
    }
    gl.bindVertexArray(null);

    overlayVao = gl.createVertexArray();
    gl.bindVertexArray(overlayVao);
    overlayBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, overlayBuf);
    for (const [name, size, offset] of [['aSpherePos', 3, 0], ['aFlatPos', 3, 12], ['aColor', 4, 24]]) {
      const loc = gl.getAttribLocation(overlayProg, name);
      if (loc >= 0) {
        gl.enableVertexAttribArray(loc);
        gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 40, offset);
      }
    }
    gl.bindVertexArray(null);

    flowVao = gl.createVertexArray();
    gl.bindVertexArray(flowVao);
    flowBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, flowBuf);
    for (const [name, size, offset] of [['aSpherePos', 3, 0], ['aFlatPos', 3, 12], ['aColor', 4, 24]]) {
      const loc = gl.getAttribLocation(overlayProg, name);
      if (loc >= 0) {
        gl.enableVertexAttribArray(loc);
        gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 40, offset);
      }
    }
    gl.bindVertexArray(null);

    fxLineVao = gl.createVertexArray();
    gl.bindVertexArray(fxLineVao);
    fxLineBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, fxLineBuf);
    for (const [name, size, offset] of [['aSpherePos', 3, 0], ['aFlatPos', 3, 12], ['aColor', 4, 24]]) {
      const loc = gl.getAttribLocation(fxLineProg, name);
      if (loc >= 0) {
        gl.enableVertexAttribArray(loc);
        gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 40, offset);
      }
    }
    gl.bindVertexArray(null);

    fxQuadVao = gl.createVertexArray();
    gl.bindVertexArray(fxQuadVao);
    fxQuadBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, fxQuadBuf);
    for (const [name, size, offset] of [['aSpherePos', 3, 0], ['aFlatPos', 3, 12], ['aUV', 2, 24], ['aColor', 4, 32]]) {
      const loc = gl.getAttribLocation(fxQuadProg, name);
      if (loc >= 0) {
        gl.enableVertexAttribArray(loc);
        gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 48, offset);
      }
    }
    gl.bindVertexArray(null);
  }

  function pushSolidTri(out, spA, spB, spC, flA, flB, flC, col) {
    const spN = norm3(cross([spB[0]-spA[0], spB[1]-spA[1], spB[2]-spA[2]], [spC[0]-spA[0], spC[1]-spA[1], spC[2]-spA[2]]));
    const flN = norm3(cross([flB[0]-flA[0], flB[1]-flA[1], flB[2]-flA[2]], [flC[0]-flA[0], flC[1]-flA[1], flC[2]-flA[2]]));
    for (const [sp, fl] of [[spA, flA], [spB, flB], [spC, flC]]) {
      out.push(sp[0], sp[1], sp[2], fl[0], fl[1], fl[2], spN[0], spN[1], spN[2], flN[0], flN[1], flN[2], col[0], col[1], col[2]);
    }
  }

  function addFrustum(out, lat, lon, h0, h1, r0, r1, sides, colBody, colTop) {
    const baseR = dispRadiusAt(lat, lon);
    const spN = norm3(latLonToSphere(lat, lon, 1));
    const upAx = Math.abs(spN[1]) < 0.99 ? [0, 1, 0] : [1, 0, 0];
    const spE = norm3(cross(upAx, spN));
    const spNo = norm3(cross(spN, spE));
    const flCenter = [lon * DEG2RAD, flatYOf(lat * DEG2RAD), (baseR - 1.0) * Math.PI];

    function ptPair(ang, rad, h) {
      const ca = Math.cos(ang) * rad, sa = Math.sin(ang) * rad;
      const rs = baseR + h;
      const sp = [
        spN[0]*rs + spE[0]*ca + spNo[0]*sa,
        spN[1]*rs + spE[1]*ca + spNo[1]*sa,
        spN[2]*rs + spE[2]*ca + spNo[2]*sa
      ];
      const fl = [flCenter[0] + ca * 1.4, flCenter[1] + sa * 1.4, flCenter[2] + h * Math.PI];
      return { sp, fl };
    }

    const topCenter = {
      sp: [spN[0]*(baseR+h1), spN[1]*(baseR+h1), spN[2]*(baseR+h1)],
      fl: [flCenter[0], flCenter[1], flCenter[2] + h1 * Math.PI]
    };

    for (let i = 0; i < sides; i++) {
      const a0 = (i / sides) * Math.PI * 2;
      const a1 = ((i + 1) / sides) * Math.PI * 2;
      const b0 = ptPair(a0, r0, h0), b1 = ptPair(a1, r0, h0);
      const t0 = ptPair(a0, r1, h1), t1 = ptPair(a1, r1, h1);
      pushSolidTri(out, b0.sp, b1.sp, t1.sp, b0.fl, b1.fl, t1.fl, colBody);
      pushSolidTri(out, b0.sp, t1.sp, t0.sp, b0.fl, t1.fl, t0.fl, colBody);
      pushSolidTri(out, t0.sp, t1.sp, topCenter.sp, t0.fl, t1.fl, topCenter.fl, colTop);
    }
  }

  function rebuildSolids() {
    if (!WORLD) return;
    const out = [];
    const { towers, settlements } = store.state;
    const plinthCol = [0.78, 0.74, 0.65];
    const stoneCol = [0.93, 0.89, 0.80];
    const brassCol = [0.90, 0.74, 0.36];
    for (const t of towers) {
      const col = hexToRgb01(TOWER_STATUS[t.status]?.color || '#38a8b8');
      addFrustum(out, t.lat, t.lon, -0.0025, 0.0045, 0.0090, 0.0072, 8, plinthCol, plinthCol);
      const topH = t.status === 'broken' ? 0.017 : 0.032;
      addFrustum(out, t.lat, t.lon, 0.0045, topH * 0.78, 0.0052, 0.0024, 8, stoneCol, brassCol);
      addFrustum(out, t.lat, t.lon, topH * 0.78, topH, 0.0026, 0.0010, 6, brassCol, col);
    }
    const wallCol = [0.92, 0.88, 0.80], roofCol = [0.79, 0.37, 0.25];
    for (const s of settlements) {
      const hScale = s.settlementType === 'capital' ? 1.5 : s.settlementType === 'bastion' ? 1.25 : 1.0;
      addFrustum(out, s.lat, s.lon, -0.0025, 0.007 * hScale, 0.0072, 0.0064, 4, wallCol, roofCol);
      addFrustum(out, s.lat + 0.35, s.lon + 0.45, -0.0025, 0.005 * hScale, 0.0045, 0.0042, 4, wallCol, roofCol);
    }
    solidVertCount = out.length / 15;
    gl.bindBuffer(gl.ARRAY_BUFFER, solidBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(out), gl.DYNAMIC_DRAW);
  }

  function fxPos(spN, east, north, offE, offN, alt, lonOriginRad, latOriginRad) {
    const px = spN[0] + east[0] * offE + north[0] * offN;
    const py = spN[1] + east[1] * offE + north[1] * offN;
    const pz = spN[2] + east[2] * offE + north[2] * offN;
    const len = Math.hypot(px, py, pz) || 1;
    const r = 1.0 + alt;
    return {
      sp: [(px / len) * r, (py / len) * r, (pz / len) * r],
      fl: [lonOriginRad + offE, flatYOf(latOriginRad) + offN, alt * Math.PI]
    };
  }

  // Atlas dörtgenleri (uv payı mipmap taşmasına karşı): duman, yağmur perdesi, kor, toz/kar
  const FX_UV = {
    smoke: [0.012, 0.012, 0.488, 0.488],
    rain: [0.512, 0.012, 0.988, 0.488],
    ember: [0.012, 0.512, 0.488, 0.988],
    dust: [0.512, 0.512, 0.988, 0.988]
  };

  function rebuildWeatherFx(timeSec) {
    if (!WORLD || !viewState.showEvents || viewState.mode >= 0.5) {
      fxLineVertCount = 0;
      fxQuadCount = 0;
      return;
    }
    const lines = [];
    const quads = [];
    const events = (dataKind === 'tectonic')
      ? emergentFx.map((e, idx) => ({ ...e, id: idx + 1 }))
      : weatherSim.getEvents();
    const cam = lastCamPos;
    const camN = norm3(cam);
    const camDist = Math.max(1.02, Math.hypot(cam[0], cam[1], cam[2]));
    const horizonDot = 1.0 / camDist;
    const farW = Math.max(0, Math.min(1, (viewState.range - 0.9) / 0.7));
    const farS = 1 + 0.25 * farW;
    const orbitPuffFade = 1 - 0.85 * farW;

    function pushLine(a, b, r, g, bl, al) {
      lines.push(
        a.sp[0], a.sp[1], a.sp[2], a.fl[0], a.fl[1], a.fl[2], r, g, bl, al,
        b.sp[0], b.sp[1], b.sp[2], b.fl[0], b.fl[1], b.fl[2], r, g, bl, al
      );
    }

    // Billboard: dirS = küre uzayında teğet/eksen yönü, dirF = düz harita açısı.
    // asRight=true: dirS dörtgenin yatay (u) ekseni (rüzgâr/duman şeridi); false: dikey (v) ekseni (perde, kor).
    // Yakında (range<~0.3) yağmur şeritleri dev dikey çizgi olur: görünürlüğü ince/seyrek tut
    const rainNear = window.__rainOld ? 1 : 0.06 + 0.94 * Math.max(0, Math.min(1, (viewState.range - 0.06) / 0.25)); // __rainOld: yalnız A/B
    function pushSprite(c, uv, hw, hh, dirS, dirF, asRight, r, g, b, a) {
      if (a < 0.012) return;
      hw *= farS; hh *= farS;
      const v = norm3([cam[0] - c.sp[0], cam[1] - c.sp[1], cam[2] - c.sp[2]]);
      let rS, uS;
      if (asRight) { rS = dirS; uS = norm3(cross(rS, v)); }
      else { uS = dirS; rS = norm3(cross(uS, v)); }
      const cs = Math.cos(dirF), sn = Math.sin(dirF);
      const rF = asRight ? [cs, sn, 0] : [sn, -cs, 0];
      const uF = asRight ? [-sn, cs, 0] : [cs, sn, 0];
      const corners = [[-1, -1], [1, -1], [1, 1], [-1, -1], [1, 1], [-1, 1]];
      for (const [kx, ky] of corners) {
        quads.push(
          c.sp[0] + rS[0] * hw * kx + uS[0] * hh * ky,
          c.sp[1] + rS[1] * hw * kx + uS[1] * hh * ky,
          c.sp[2] + rS[2] * hw * kx + uS[2] * hh * ky,
          c.fl[0] + rF[0] * hw * kx + uF[0] * hh * ky,
          c.fl[1] + rF[1] * hw * kx + uF[1] * hh * ky,
          c.fl[2],
          kx < 0 ? uv[0] : uv[2], ky < 0 ? uv[1] : uv[3],
          r, g, b, a
        );
      }
    }

    for (const ev of events) {
      if (ev.intensity < 0.04) continue;
      const spN = norm3(latLonToSphere(ev.lat, ev.lon, 1));
      const camDot = spN[0] * camN[0] + spN[1] * camN[1] + spN[2] * camN[2];
      const limbFade = viewState.flatMix > 0.5 ? 1.0 : Math.max(0, Math.min(1, (camDot - (horizonDot + 0.12)) / 0.24));
      if (limbFade < 0.05) continue;
      const baseR = dispRadiusAt(ev.lat, ev.lon);
      const baseAlt = Math.max(0.0, baseR - 1.0);
      const upAx = Math.abs(spN[1]) < 0.99 ? [0, 1, 0] : [1, 0, 0];
      const east = norm3(cross(upAx, spN));
      const north = norm3(cross(spN, east));
      const laR = ev.lat * DEG2RAD;
      const loR = ev.lon * DEG2RAD;
      const rad = ev.radiusRad;
      const I = ev.intensity;
      // yerel teğet yön: açı th (doğudan kuzeye)
      const tan3 = (th) => [
        east[0] * Math.cos(th) + north[0] * Math.sin(th),
        east[1] * Math.cos(th) + north[1] * Math.sin(th),
        east[2] * Math.cos(th) + north[2] * Math.sin(th)
      ];
      // kameraya dönük dörtgen için dönmüş "yukarı"
      const camUp = (rot, p) => {
        const v = norm3([cam[0] - p.sp[0], cam[1] - p.sp[1], cam[2] - p.sp[2]]);
        const r0 = norm3(cross([0, 1, 0], v));
        const u0 = cross(v, r0);
        return [u0[0] * Math.cos(rot) + r0[0] * Math.sin(rot), u0[1] * Math.cos(rot) + r0[1] * Math.sin(rot), u0[2] * Math.cos(rot) + r0[2] * Math.sin(rot)];
      };
      const puff = (p, size, rot, tone, a) => pushSprite(p, FX_UV.smoke, size * (1 - 0.30 * farW), size * 0.86 * (1 - 0.30 * farW), camUp(rot, p), rot + Math.PI / 2, false, tone[0], tone[1], tone[2], a * limbFade * orbitPuffFade);
      // Hacimli bulut kütlesi: kubbe biçimli kümeler, tabanı koyu, tepesi güneş alan açık ton; alttan üste çizilir
      const cloudMass = (R, H, n, dark, light, a, seed0, sizeK = 1, lift = 0.008, lightBoost = 0) => {
        const items = [];
        for (let i = 0; i < n; i++) {
          const sd = seed0 + i * 13.7;
          const u = (i * 0.618034 + sd * 0.01) % 1;
          const dome = Math.pow(Math.max(0, 1 - u), 0.6);
          const hf = (0.15 + 0.85 * ((i * 0.381966 + sd * 0.02) % 1)) * dome;
          items.push({ ang: (sd * 2.39996 + timeSec * 0.03) % (Math.PI * 2), rr: R * Math.sqrt(u), alt: baseAlt + lift + H * 0.45 * hf, hf, sd, u });
        }
        items.sort((p, q) => p.alt - q.alt);
        for (const it of items) {
          const t = Math.min(1, it.hf * 1.2 + lightBoost);
          const jt = ((it.sd * 7.31) % 1) - 0.5;
          const tone = [dark[0] + (light[0] - dark[0]) * t + jt * 0.14, dark[1] + (light[1] - dark[1]) * t + jt * 0.06, dark[2] + (light[2] - dark[2]) * t - jt * 0.10];
          const size = (0.032 + 0.022 * (1 - it.u) + 0.012 * it.hf) * sizeK;
          puff(fxPos(spN, east, north, Math.cos(it.ang) * it.rr * 1.45, Math.sin(it.ang) * it.rr * 0.8, it.alt, loR, laR), size * (0.8 + 0.5 * ((it.sd * 3.7) % 1)), it.sd, tone, a * (0.78 + 0.22 * it.hf));
        }
      };

      if (ev.type === 'rain' || ev.type === 'storm') {
        const storm = ev.type === 'storm';
        const count = storm ? 20 : 12;
        for (let i = 0; i < count; i++) {
          const seed = ev.id * 97 + i * 31.7;
          const ang = (seed * 2.39996) % (Math.PI * 2);
          const rr = rad * 0.84 * Math.sqrt(((i * 0.618034 + seed * 0.01) % 1));
          const fall = (timeSec * (storm ? 0.55 : 0.42) + seed * 0.37) % 1;
          const alt = baseAlt + 0.030 * (1 - fall) + 0.007;
          const c = fxPos(spN, east, north, Math.cos(ang) * rr, Math.sin(ang) * rr, alt, loR, laR);
          const al = Math.sin(fall * Math.PI) * 0.62 * I;
          pushSprite(c, FX_UV.rain, 0.0105 * (0.4 + 0.6 * rainNear), 0.0125 * (0.4 + 0.6 * rainNear), spN, Math.PI / 2, false, 1, 1, 1, al * rainNear);
        }
        // yağmur perdeleri: bulut tabanından yere inen geniş, hafif eğik şeritler
        const nCur = storm ? 14 : 10;
        for (let i = 0; i < nCur; i++) {
          const seed = ev.id * 61 + i * 29.3;
          const ang = (seed * 2.39996) % (Math.PI * 2);
          const rr = rad * 0.62 * Math.sqrt(((i * 0.618034 + seed * 0.01) % 1));
          const fl = 0.55 + 0.45 * Math.sin(timeSec * (0.9 + (i % 3) * 0.3) + seed);
          const cc = fxPos(spN, east, north, Math.cos(ang) * rr, Math.sin(ang) * rr, baseAlt + 0.030, loR, laR);
          pushSprite(cc, FX_UV.rain, 0.022, 0.030, spN, Math.PI / 2, false, 0.80, 0.90, 1.0, 0.40 * fl * I * rainNear);
        }
        // hacimli bulut kütlesi (fırtınada kuleli ve koyu, yağmurda yayvan ve gri)
        if (storm) cloudMass(rad * 0.66, 0.085, 34, [0.22, 0.25, 0.34], [0.80, 0.82, 0.90], 0.66 * I, ev.id * 41, 1.05, 0.008, ev.flash * 0.7);
        else cloudMass(rad * 0.70, 0.045, 22, [0.46, 0.52, 0.62], [0.90, 0.92, 0.95], 0.58 * I, ev.id * 41, 1.0, 0.008, 0);
        if (storm && ev.flash > 0.28) {
          for (let bIdx = 0; bIdx < 2; bIdx++) {
            const bx = (Math.sin(timeSec * 37.0 + bIdx * 4.1 + ev.id) * 0.42) * rad;
            const by = (Math.cos(timeSec * 29.0 + bIdx * 2.7 + ev.id) * 0.42) * rad;
            let cx = bx, cy = by, ch = baseAlt + 0.040;
            for (let s2 = 0; s2 < 7; s2++) {
              const nx = cx + Math.sin(s2 * 5.2 + timeSec * 19.0 + bIdx) * 0.006;
              const ny = cy + Math.cos(s2 * 4.7 + timeSec * 17.0) * 0.006;
              const nh = Math.max(baseAlt, ch - 0.0075);
              pushLine(fxPos(spN, east, north, cx, cy, ch, loR, laR), fxPos(spN, east, north, nx, ny, nh, loR, laR), 1.0, 0.97, 0.80, ev.flash);
              if (s2 === 2 || s2 === 4) {
                // çatal
                const sgn = s2 === 2 ? 1 : -1;
                let fx = nx, fy = ny, fh = nh;
                for (let f = 0; f < 3; f++) {
                  const gx = fx + sgn * (0.004 + 0.002 * Math.sin(f * 3.1 + timeSec * 23.0));
                  const gy = fy + 0.0025 * Math.cos(f * 2.3 + bIdx);
                  const gh = Math.max(baseAlt, fh - 0.0045);
                  pushLine(fxPos(spN, east, north, fx, fy, fh, loR, laR), fxPos(spN, east, north, gx, gy, gh, loR, laR), 0.92, 0.94, 1.0, ev.flash * 0.75);
                  fx = gx; fy = gy; fh = gh;
                }
              }
              cx = nx; cy = ny; ch = nh;
            }
          }
        }
      } else if (ev.type === 'cyclone') {
        for (let arm = 0; arm < 4; arm++) {
          const baseAng = (arm / 4) * Math.PI * 2 + timeSec * 0.9;
          for (let s2 = 0; s2 < 9; s2++) {
            const t0 = s2 / 9;
            const r0 = rad * (0.16 + t0 * 0.72);
            const a0 = baseAng + t0 * 2.6;
            const c = fxPos(spN, east, north, Math.cos(a0) * r0, Math.sin(a0) * r0, baseAlt + 0.020, loR, laR);
            const th = a0 + Math.PI / 2 + 0.35; // teğet (sarmal yönü)
            pushSprite(c, FX_UV.dust, (0.026 + 0.012 * t0) * (1 + 0.5 * farW), (0.012 + 0.006 * t0) * (1 + 0.3 * farW), tan3(th), th, true, 0.95, 0.98, 1.0, (1 - t0 * 0.45) * (0.60 + 0.35 * farW) * I);
          }
        }
        // spiral kollar boyunca hacimli bulut kümeleri + göz duvarı
        for (let arm = 0; arm < 4; arm++) {
          const baseAng = (arm / 4) * Math.PI * 2 + timeSec * 0.9;
          for (let s2 = 0; s2 < 7; s2++) {
            const t0 = s2 / 7;
            const r0 = rad * (0.20 + t0 * 0.70);
            const a0 = baseAng + t0 * 2.6 + 0.18;
            const lt = 0.55 + 0.35 * (1 - t0);
            puff(fxPos(spN, east, north, Math.cos(a0) * r0, Math.sin(a0) * r0, baseAlt + 0.030 + 0.012 * (1 - t0), loR, laR), 0.026 + 0.016 * t0, a0 * 3.0 + arm, [lt, lt + 0.04, lt + 0.08], (0.62 - t0 * 0.28) * I);
          }
        }
        for (let i = 0; i < 12; i++) {
          const a0 = (i / 12) * Math.PI * 2 + timeSec * 0.5;
          const r0 = rad * 0.17;
          puff(fxPos(spN, east, north, Math.cos(a0) * r0, Math.sin(a0) * r0, baseAlt + 0.040, loR, laR), 0.024, a0 * 5.0, [0.78 + 0.1 * Math.sin(a0), 0.84, 0.90], 0.70 * I);
        }
      } else if (ev.type === 'volcano') {
        const windTh = 0.35;
        const pulse = 0.65 + 0.35 * ev.flash;
        // sütun: dipte koyu, yükseldikçe açılan ve rüzgârla eğilen kül sütunu (alttan üste)
        const smoke = [];
        for (let i = 0; i < 26; i++) {
          const seed = ev.id * 53 + i * 19.3;
          const rise = (timeSec * 0.16 + seed * 0.137) % 1;
          smoke.push({ rise, seed });
        }
        smoke.sort((p, q) => p.rise - q.rise);
        for (const m of smoke) {
          const sp2 = 0.004 + m.rise * rad * 0.42;
          const ang = m.seed * 1.7 + m.rise * 2.2;
          const ox = Math.cos(ang) * sp2 * 0.6 + m.rise * m.rise * 0.075;
          const oy = Math.sin(ang) * sp2 * 0.6 + m.rise * m.rise * 0.030;
          const alt = baseAlt + 0.006 + m.rise * (0.085 + 0.05 * farW);
          const c = fxPos(spN, east, north, ox, oy, alt, loR, laR);
          const g = 0.12 + 0.30 * m.rise;
          const lit = Math.max(0, 0.5 - m.rise) * pulse; // dipte kor ışığıyla turuncu kızıllık
          puff(c, 0.020 + m.rise * (0.052 - 0.020 * farW), m.seed, [g + 0.55 * lit, g + 0.20 * lit, g - 0.05 * lit], Math.sin(Math.min(1, m.rise * 1.15) * Math.PI) * 0.84 * I);
        }
        // krater parıltısı
        puff(fxPos(spN, east, north, 0, 0, baseAlt + 0.005, loR, laR), 0.034, timeSec * 0.3, [1.0, 0.50 + 0.2 * pulse, 0.14], 0.60 * pulse * I * (1 - farW));
        // kıvılcım ve kor yağmuru
        const axis = norm3([spN[0] * 0.9 + tan3(windTh)[0] * 0.3, spN[1] * 0.9 + tan3(windTh)[1] * 0.3, spN[2] * 0.9 + tan3(windTh)[2] * 0.3]);
        for (let i = 0; i < 16; i++) {
          const seed = ev.id * 29 + i * 11.3;
          const rise = (timeSec * 0.55 + seed * 0.173) % 1;
          const ang = seed * 2.1;
          const sp2 = 0.003 + rise * 0.030;
          const alt = baseAlt + 0.004 + Math.sin(rise * Math.PI * 0.9) * 0.055;
          const c = fxPos(spN, east, north, Math.cos(ang) * sp2 + rise * 0.020, Math.sin(ang) * sp2 + rise * 0.008, alt, loR, laR);
          const sz = 0.0034 * (1 - rise * 0.45);
          pushSprite(c, FX_UV.ember, sz, sz * 4.2, axis, 1.15, false, 1.0, 0.62 + 0.30 * (1 - rise), 0.30, (1 - rise * rise) * 0.95 * I);
        }
      } else if (ev.type === 'sandstorm') {
        const windTh = 0.2;
        cloudMass(rad * 0.74, 0.030, 26, [0.62, 0.46, 0.26], [0.96, 0.80, 0.52], 0.58 * I, ev.id * 71, 1.15, 0.010, 0);
        for (let i = 0; i < 14; i++) {
          const seed = ev.id * 71 + i * 17.9;
          const p = (timeSec * 0.55 + seed * 0.19) % 1;
          const oy = ((seed * 0.41) % 2 - 1) * rad * 0.70;
          const ox = (p * 2 - 1) * rad * 0.85;
          const alt = baseAlt + 0.007 + Math.sin(p * Math.PI) * 0.014;
          const c = fxPos(spN, east, north, ox, oy, alt, loR, laR);
          const a = Math.sin(p * Math.PI) * 0.62 * I;
          pushSprite(c, FX_UV.dust, 0.034, 0.014, tan3(windTh), windTh, true, 0.94, 0.76, 0.46, a);
          if (i % 3 === 0) puff(fxPos(spN, east, north, ox, oy, alt + 0.004, loR, laR), 0.020, seed, [0.90, 0.72, 0.44], a * 0.55);
        }
      } else if (ev.type === 'blizzard') {
        const windTh = -0.25;
        cloudMass(rad * 0.66, 0.030, 18, [0.62, 0.70, 0.80], [0.97, 0.99, 1.0], 0.50 * I, ev.id * 43, 1.0, 0.012, 0);
        for (let i = 0; i < 22; i++) {
          const seed = ev.id * 43 + i * 23.1;
          const fall = (timeSec * 0.55 + seed * 0.21) % 1;
          const ox = Math.sin(seed * 1.9 + timeSec * 1.1) * rad * 0.72 + fall * 0.018;
          const oy = Math.cos(seed * 2.3) * rad * 0.70 - fall * 0.010;
          const alt = baseAlt + 0.026 * (1 - fall) + 0.003;
          const c = fxPos(spN, east, north, ox, oy, alt, loR, laR);
          const a = Math.sin(fall * Math.PI) * 0.70 * I;
          pushSprite(c, FX_UV.dust, 0.030, 0.013, tan3(windTh), windTh, true, 0.95, 0.98, 1.0, a);
          if (i % 2 === 0) puff(c, 0.0050 + (i % 4) * 0.0012, seed, [0.97, 0.99, 1.0], a * 0.85);
        }
      }
    }

    fxLineVertCount = lines.length / 10;
    gl.bindBuffer(gl.ARRAY_BUFFER, fxLineBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(lines), gl.DYNAMIC_DRAW);

    fxQuadCount = quads.length / 12;
    gl.bindBuffer(gl.ARRAY_BUFFER, fxQuadBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(quads), gl.DYNAMIC_DRAW);
  }

  function pushLineSeg(out, lat1, lon1, elevOff1, lat2, lon2, elevOff2, rgba) {
    const r1 = dispRadiusAt(lat1, lon1) + elevOff1;
    const r2 = dispRadiusAt(lat2, lon2) + elevOff2;
    const sp1 = latLonToSphere(lat1, lon1, r1);
    const sp2 = latLonToSphere(lat2, lon2, r2);
    const fl1 = [lon1 * DEG2RAD, flatYOf(lat1 * DEG2RAD), (r1 - 1.0) * Math.PI];
    const fl2 = [lon2 * DEG2RAD, flatYOf(lat2 * DEG2RAD), (r2 - 1.0) * Math.PI];
    out.push(
      sp1[0], sp1[1], sp1[2], fl1[0], fl1[1], fl1[2], rgba[0], rgba[1], rgba[2], rgba[3],
      sp2[0], sp2[1], sp2[2], fl2[0], fl2[1], fl2[2], rgba[0], rgba[1], rgba[2], rgba[3]
    );
  }

  function slerpDir(a, b, t) {
    const dot = Math.max(-1, Math.min(1, a[0]*b[0] + a[1]*b[1] + a[2]*b[2]));
    const omega = Math.acos(dot);
    if (omega < 1e-4) return [a[0]*(1-t)+b[0]*t, a[1]*(1-t)+b[1]*t, a[2]*(1-t)+b[2]*t];
    const s = Math.sin(omega);
    const w1 = Math.sin((1 - t) * omega) / s, w2 = Math.sin(t * omega) / s;
    return [a[0]*w1 + b[0]*w2, a[1]*w1 + b[1]*w2, a[2]*w1 + b[2]*w2];
  }

  function dirToLatLon(d) {
    const len = Math.hypot(d[0], d[1], d[2]) || 1;
    return { lat: Math.asin(Math.max(-1, Math.min(1, d[1] / len))) * RAD2DEG, lon: Math.atan2(d[0], d[2]) * RAD2DEG };
  }

  function addGeoCircle(out, cLat, cLon, radiusKm, rgba, segs = 48) {
    const ang = radiusKm / EARTH_R_KM;
    const lat1 = cLat * DEG2RAD, lon1 = cLon * DEG2RAD;
    const pts = [];
    for (let i = 0; i <= segs; i++) {
      const brg = (i / segs) * Math.PI * 2;
      const lat2 = Math.asin(Math.sin(lat1) * Math.cos(ang) + Math.cos(lat1) * Math.sin(ang) * Math.cos(brg));
      const lon2 = lon1 + Math.atan2(Math.sin(brg) * Math.sin(ang) * Math.cos(lat1), Math.cos(ang) - Math.sin(lat1) * Math.sin(lat2));
      let lDeg = lon2 * RAD2DEG;
      while (lDeg > 180) lDeg -= 360;
      while (lDeg < -180) lDeg += 360;
      pts.push({ lat: lat2 * RAD2DEG, lon: lDeg });
    }
    for (let i = 0; i < segs; i++) {
      if (Math.abs(pts[i].lon - pts[i + 1].lon) > 180) continue;
      pushLineSeg(out, pts[i].lat, pts[i].lon, 0.003, pts[i + 1].lat, pts[i + 1].lon, 0.003, rgba);
    }
  }

  function rebuildOverlays() {
    overlayDirty = false;
    if (!WORLD) return;
    rebuildSolids();

    const out = [];
    const { towers, settlements, selectedId } = store.state;

    if (viewState.showArcs) {
      const byCountry = new Map();
      for (const t of towers) {
        if (t.status !== 'active') continue;
        if (!byCountry.has(t.country)) byCountry.set(t.country, []);
        byCountry.get(t.country).push(t);
      }
      for (const group of byCountry.values()) {
        for (let i = 0; i < group.length; i++) {
          for (let j = i + 1; j < group.length; j++) {
            const a = group[i], b = group[j];
            if (greatCircleKm(a.lat, a.lon, b.lat, b.lon, WORLD.radiusKm) > 3400) continue;
            const steps = 20;
            const v1 = latLonToSphere(a.lat, a.lon, 1), v2 = latLonToSphere(b.lat, b.lon, 1);
            for (let k = 0; k < steps; k++) {
              const t0 = k / steps, t1 = (k + 1) / steps;
              const g0 = dirToLatLon(slerpDir(v1, v2, t0)), g1 = dirToLatLon(slerpDir(v1, v2, t1));
              const lift0 = 0.025 + Math.sin(t0 * Math.PI) * 0.022;
              const lift1 = 0.025 + Math.sin(t1 * Math.PI) * 0.022;
              pushLineSeg(out, g0.lat, g0.lon, lift0, g1.lat, g1.lon, lift1, [0.22, 0.72, 0.80, 0.78]);
            }
          }
        }
      }
    }

    if (viewState.showRings) {
      for (const t of towers) {
        const isSel = t.id === selectedId;
        const rk = Number(t.radiusKm) || 0;
        if (rk <= 0 && !isSel) continue;
        const col = isSel ? [0.35, 0.85, 0.94, 0.95] :
          (t.status === 'active' ? [0.22, 0.66, 0.72, 0.55] :
            t.status === 'unclaimed' ? [0.83, 0.60, 0.23, 0.50] : [0.72, 0.29, 0.26, 0.40]);
        if (rk > 0) addGeoCircle(out, t.lat, t.lon, rk, col, 48);
        if (isSel) addGeoCircle(out, t.lat, t.lon, 55, [0.98, 0.96, 0.92, 0.95], 28);
      }
    } else if (selectedId) {
      const sel = towers.find((t) => t.id === selectedId);
      if (sel) addGeoCircle(out, sel.lat, sel.lon, 55, [0.98, 0.96, 0.92, 0.95], 28);
    }

    for (const s of settlements) {
      if (s.id === selectedId) addGeoCircle(out, s.lat, s.lon, 48, [0.35, 0.85, 0.94, 0.95], 24);
    }

    if (viewState.sectionA && viewState.sectionB) {
      const v1 = latLonToSphere(viewState.sectionA.lat, viewState.sectionA.lon, 1);
      const v2 = latLonToSphere(viewState.sectionB.lat, viewState.sectionB.lon, 1);
      const steps = 64;
      for (let k = 0; k < steps; k++) {
        const g0 = dirToLatLon(slerpDir(v1, v2, k / steps)), g1 = dirToLatLon(slerpDir(v1, v2, (k + 1) / steps));
        pushLineSeg(out, g0.lat, g0.lon, 0.004, g1.lat, g1.lon, 0.004, [0.95, 0.52, 0.24, 0.98]);
      }
    }

    overlayVertCount = out.length / 10;
    gl.bindBuffer(gl.ARRAY_BUFFER, overlayBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(out), gl.DYNAMIC_DRAW);
  }

  let exporting = null; // {w,h}: dışa aktarım sırasında ekran boyutundan bağımsız tuval ölçüsü
  // Tüm gezegen (4096:2160 oranı) ekrana sığar: yükseklik veya genişlik hangisi sınırlıyorsa
  const flatFitH = () => Math.max(FLAT_YMAX, Math.PI / ((canvas.clientWidth || 16) / (canvas.clientHeight || 9)));
  const vpW = () => exporting ? exporting.w : (canvas.clientWidth || 1);
  const vpH = () => exporting ? exporting.h : (canvas.clientHeight || 1);

  function computeMatrices() {
    const w = vpW(), h = vpH();
    const aspect = w / h;

    const tgtLatDeg = viewState.targetLat * RAD2DEG;
    const tgtLonDeg = viewState.targetLon * RAD2DEG;
    const rGround = Math.max(1.0, dispRadiusAt(tgtLatDeg, tgtLonDeg));
    const P = latLonToSphere(tgtLatDeg, tgtLonDeg, rGround);
    const Up = norm3(P);
    const upPole = Math.abs(Up[1]) < 0.995 ? [0, 1, 0] : [0, 0, 1];
    const East = norm3(cross(upPole, Up));
    const North = norm3(cross(Up, East));

    const ch = Math.cos(viewState.heading), sh = Math.sin(viewState.heading);
    const fwd = [
      North[0] * ch + East[0] * sh,
      North[1] * ch + East[1] * sh,
      North[2] * ch + East[2] * sh
    ];
    const maxTilt = Math.min(1.22, Math.max(0.25, 1.22 * Math.min(1, 1.35 / Math.max(viewState.range, 0.2))));
    // Yaklaştıkça kamera kademeli olarak yere doğru eğilir (Bannerlord gezinti hissi); eşik yok
    const rr = viewState.range;
    const k = Math.max(0, Math.min(1, (0.66 - rr) / (0.66 - 0.09)));
    const autoTilt = 1.12 * k * k * (3 - 2 * k) * (1 - viewState.projMix);
    const effTilt = Math.min(Math.max(viewState.tilt, autoTilt), maxTilt);
    const ct = Math.cos(effTilt), st = Math.sin(effTilt);

    const eyeDir = [
      Up[0] * ct - fwd[0] * st,
      Up[1] * ct - fwd[1] * st,
      Up[2] * ct - fwd[2] * st
    ];
    const eyeSp = [
      P[0] + eyeDir[0] * viewState.range,
      P[1] + eyeDir[1] * viewState.range,
      P[2] + eyeDir[2] * viewState.range
    ];
    const eyeR = Math.hypot(eyeSp[0], eyeSp[1], eyeSp[2]) || 1;
    const eyeLL = dirToLatLon([eyeSp[0] / eyeR, eyeSp[1] / eyeR, eyeSp[2] / eyeR]);
    const minEyeR = Math.max(1.0, dispRadiusAt(eyeLL.lat, eyeLL.lon)) + 0.0022;
    if (eyeR < minEyeR) {
      const k = minEyeR / eyeR;
      eyeSp[0] *= k; eyeSp[1] *= k; eyeSp[2] *= k;
    }

    const spaceBlend = Math.max(0, Math.min(1, (viewState.range - 0.55) / 0.85));
    const lookAt = [
      P[0] * (1 - spaceBlend),
      P[1] * (1 - spaceBlend),
      P[2] * (1 - spaceBlend)
    ];
    const camUp = norm3([
      Up[0] * st + fwd[0] * ct,
      Up[1] * st + fwd[1] * ct,
      Up[2] * st + fwd[2] * ct
    ]);

    const near = Math.max(0.00035, Math.min(0.03, viewState.range * 0.04));
    const far = Math.max(6.0, viewState.range + 8.0);
    const mvpSphere = mat4Multiply(
      mat4Perspective(42 * DEG2RAD, aspect, near, far),
      mat4LookAt(eyeSp, lookAt, camUp)
    );
    const hh = viewState.flatHalfH, hw = hh * aspect;
    const mvpFlat = mat4Ortho(viewState.flatX - hw, viewState.flatX + hw, viewState.flatY - hh, viewState.flatY + hh, -4, 4);
    const mix = viewState.projMix;
    const mvp = new Float32Array(16);
    for (let i = 0; i < 16; i++) mvp[i] = mvpSphere[i] * (1 - mix) + mvpFlat[i] * mix;
    const camPos = [
      eyeSp[0] * (1 - mix) + viewState.flatX * mix,
      eyeSp[1] * (1 - mix) + viewState.flatY * mix,
      eyeSp[2] * (1 - mix) + 2.5 * mix
    ];

    const cKey = `${(viewState.heading * RAD2DEG).toFixed(1)}_${(effTilt * RAD2DEG).toFixed(1)}`;
    if (cKey !== lastCompassKey) {
      lastCompassKey = cKey;
      onCompass(viewState.heading * RAD2DEG, effTilt * RAD2DEG);
    }

    return { mvp, camPos };
  }

  function screenToLatLon(clientX, clientY) {
    const rect = canvas.getBoundingClientRect();
    const nx = ((clientX - rect.left) / rect.width) * 2 - 1;
    const ny = 1 - ((clientY - rect.top) / rect.height) * 2;
    const inv = mat4Invert(lastMVP);

    function unproj(nz) {
      const v = [nx, ny, nz, 1], o = [0, 0, 0, 0];
      for (let r = 0; r < 4; r++) o[r] = inv[r]*v[0] + inv[4+r]*v[1] + inv[8+r]*v[2] + inv[12+r]*v[3];
      const iw = Math.abs(o[3]) > 1e-8 ? 1 / o[3] : 1;
      return [o[0]*iw, o[1]*iw, o[2]*iw];
    }

    const pNear = unproj(-1), pFar = unproj(1);
    const dx = pFar[0] - pNear[0], dy = pFar[1] - pNear[1], dz = pFar[2] - pNear[2];

    if (viewState.projMix >= 0.5) {
      if (Math.abs(dz) < 1e-6) return null;
      let t = -pNear[2] / dz;
      for (let it = 0; it < 3; it++) {
        const x = pNear[0] + t * dx, y = pNear[1] + t * dy;
        if (Math.abs(y) > FLAT_YMAX) return null;
        const lonDeg = x * RAD2DEG, latDeg = latOfFlatY(y) * RAD2DEG;
        if (lonDeg < -180 || lonDeg > 180) return null;
        t = (flatZAt(latDeg, lonDeg) - pNear[2]) / dz;
      }
      const x = pNear[0] + t * dx, y = pNear[1] + t * dy;
      if (Math.abs(y) > FLAT_YMAX) return null;
      const lonDeg = x * RAD2DEG, latDeg = latOfFlatY(y) * RAD2DEG;
      if (lonDeg < -180 || lonDeg > 180) return null;
      return { lat: latDeg, lon: lonDeg };
    }

    const dLen = Math.hypot(dx, dy, dz) || 1;
    const ux = dx / dLen, uy = dy / dLen, uz = dz / dLen;
    let r = 1.0, hit = null;
    for (let it = 0; it < 6; it++) {
      const b = pNear[0]*ux + pNear[1]*uy + pNear[2]*uz;
      const c = (pNear[0]*pNear[0] + pNear[1]*pNear[1] + pNear[2]*pNear[2]) - r * r;
      const disc = b * b - c;
      if (disc < 0) return it > 0 ? hit : null;
      const t = -b - Math.sqrt(disc);
      if (t < 0) return null;
      const ll = dirToLatLon([pNear[0] + t * ux, pNear[1] + t * uy, pNear[2] + t * uz]);
      hit = ll;
      r = dispRadiusAt(ll.lat, ll.lon);
    }
    return hit;
  }

  function worldToScreen(latDeg, lonDeg, elevOffset = 0.002) {
    const r = dispRadiusAt(latDeg, lonDeg) + elevOffset;
    const sp = latLonToSphere(latDeg, lonDeg, r);
    const fl = [lonDeg * DEG2RAD, flatYOf(latDeg * DEG2RAD), (r - 1.0) * Math.PI];
    const m = viewState.projMix;
    const px = sp[0]*(1-m) + fl[0]*m, py = sp[1]*(1-m) + fl[1]*m, pz = sp[2]*(1-m) + fl[2]*m;
    if (m < 0.5) {
      const vx = lastCamPos[0] - px, vy = lastCamPos[1] - py, vz = lastCamPos[2] - pz;
      if (sp[0]*vx + sp[1]*vy + sp[2]*vz < -0.04) return null;
    }
    const clipX = lastMVP[0]*px + lastMVP[4]*py + lastMVP[8]*pz + lastMVP[12];
    const clipY = lastMVP[1]*px + lastMVP[5]*py + lastMVP[9]*pz + lastMVP[13];
    const clipW = lastMVP[3]*px + lastMVP[7]*py + lastMVP[11]*pz + lastMVP[15];
    if (clipW <= 0.01) return null;
    const ndcX = clipX / clipW, ndcY = clipY / clipW;
    if (ndcX < -1.1 || ndcX > 1.1 || ndcY < -1.1 || ndcY > 1.1) return null;
    return { x: (ndcX * 0.5 + 0.5) * canvas.clientWidth, y: (0.5 - ndcY * 0.5) * canvas.clientHeight };
  }

  function syncPinsDOM() {
    if (!WORLD) return;
    const noHit = viewState.tool !== 'orbit';

    if (countryNodes.length === 0) {
      for (const c of WORLD.countries) {
        const el = document.createElement('button');
        el.type = 'button';
        el.className = 'country-pin';
        el.innerHTML = `<span class="country-pin-name">${c.name}</span><span class="country-pin-sub mono" data-csub="${c.id}">0 kule</span>`;
        el.addEventListener('click', (e) => { e.stopPropagation(); flyToCountry(c.id); });
        pinOverlay.appendChild(el);
        countryNodes.push({ el, lat: c.centerLat, lon: c.centerLon, id: c.id, unknown: false });
      }
      for (const u of (WORLD.unknownRegions || [])) {
        const el = document.createElement('button');
        el.type = 'button';
        el.className = 'country-pin unknown';
        el.innerHTML = `<span class="country-pin-name">${u.name}</span>`;
        el.addEventListener('click', (e) => { e.stopPropagation(); flyTo(u.lat, u.lon, 2.35); });
        pinOverlay.appendChild(el);
        countryNodes.push({ el, lat: u.lat, lon: u.lon, id: u.id, unknown: true });
      }
    }

    for (const cn of countryNodes) {
      cn.el.classList.toggle('no-hit', noHit);
      if (dataKind === 'tectonic') {
        cn.el.style.display = 'none';
        continue;
      }
      const pt = worldToScreen(cn.lat, cn.lon, 0.012);
      if (!pt) cn.el.style.display = 'none';
      else {
        cn.el.style.display = 'inline-flex';
        cn.el.style.left = `${pt.x.toFixed(1)}px`;
        cn.el.style.top = `${pt.y.toFixed(1)}px`;
      }
      if (!cn.unknown) {
        const st = store.getCountryStats(cn.id);
        const sub = cn.el.querySelector('[data-csub]');
        if (sub) sub.textContent = st.settlements > 0 ? `${st.totalTowers} kule · ${st.settlements} y.` : `${st.totalTowers} kule`;
      }
    }

    const activeIds = new Set();
    for (const item of [...store.state.towers, ...store.state.settlements]) {
      activeIds.add(item.id);
      let el = pinNodes.get(item.id);
      if (!el) {
        el = document.createElement('div');
        el.className = 'map-pin';
        el.dataset.id = item.id;
        el.addEventListener('pointerdown', (e) => {
          if (viewState.tool === 'section') return;
          e.stopPropagation();
          store.select(item.id);
          onSelectItem(item);
          if (viewState.tool === 'orbit') { overlayDirty = true; return; } // gezinmede ad yalnız seçilir, taşınmaz
          dragMoveId = item.id; // taşıma yalnız düzenleme (kule/yerleşim koyma) kipinde
          dragUndoKey = `drag:${item.id}:${performance.now()}`;
          dragMoved = false;
          canvas.setPointerCapture(e.pointerId);
        });
        pinOverlay.appendChild(el);
        pinNodes.set(item.id, el);
      }

      el.classList.toggle('selected', item.id === store.state.selectedId);
      el.classList.toggle('no-hit', viewState.tool === 'section');

      if (item.kind === 'tower') {
        const col = TOWER_STATUS[item.status]?.color || '#38a8b8';
        el.innerHTML = `<span class="pin-glyph-tower" style="background:${col}"></span><span class="pin-label">${escapeHtml(item.name)}</span>`;
      } else {
        const sh = SETTLEMENT_KIND[item.settlementType]?.short || 'Y';
        el.innerHTML = `<span class="pin-glyph-settlement">${sh}</span><span class="pin-label">${escapeHtml(item.name)}</span>`;
      }

      const pt = worldToScreen(item.lat, item.lon, item.kind === 'tower' ? 0.036 : 0.012);
      if (!pt) el.style.display = 'none';
      else {
        el.style.display = 'inline-flex';
        el.style.left = `${pt.x.toFixed(1)}px`;
        el.style.top = `${pt.y.toFixed(1)}px`;
      }
    }

    for (const [id, el] of pinNodes.entries()) {
      if (!activeIds.has(id)) { el.remove(); pinNodes.delete(id); }
    }
  }

  function escapeHtml(s) {
    return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  }

  function computeSectionData() {
    const a = viewState.sectionA, b = viewState.sectionB;
    if (!a || !b) return null;
    const distKm = greatCircleKm(a.lat, a.lon, b.lat, b.lon, WORLD.radiusKm);
    const v1 = latLonToSphere(a.lat, a.lon, 1), v2 = latLonToSphere(b.lat, b.lon, 1);
    const n = 160, samples = [];
    let minE = Infinity, maxE = -Infinity;
    for (let i = 0; i <= n; i++) {
      const t = i / n;
      const g = dirToLatLon(slerpDir(v1, v2, t));
      const d = sampleDataAt(g.lat, g.lon);
      const elev = d ? d.elevM : 0;
      if (elev < minE) minE = elev;
      if (elev > maxE) maxE = elev;
      samples.push({ t, km: t * distKm, elevM: elev, regionName: d?.regionName || '' });
    }
    return { distKm, minE, maxE, samples, a, b };
  }

  let schemeBgCache = null, schemeBgT = 0;
  function getSchemeBg() {
    const nowT = performance.now();
    if (schemeBgCache && nowT - schemeBgT < 750) return schemeBgCache;
    schemeBgT = nowT;
    schemeBgCache = computeSchemeBg();
    return schemeBgCache;
  }
  function computeSchemeBg() {
    const scheme = document.querySelector('meta[name="color-scheme"]')?.content || 'light dark';
    const sysDark = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
    const isLight = scheme === 'light' || (scheme === 'light dark' && !sysDark);
    return isLight ? [1.0, 1.0, 1.0] : [0.0, 0.0, 0.0];
  }

  let renderScale = 1;
  function resize() {
    if (exporting) return;
    const maxDpr = isMobile ? 1.15 : 1.35;
    const dpr = Math.min(window.devicePixelRatio || 1, maxDpr) * renderScale;
    const w = Math.max(1, Math.floor(canvas.clientWidth * dpr));
    const h = Math.max(1, Math.floor(canvas.clientHeight * dpr));
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  }

  function computeDetailLod() {
    const lodSphere = Math.max(0, Math.min(1, (1.72 - viewState.range) / (1.72 - 0.10)));
    const lodFlat = Math.max(0, Math.min(1, (1.55 - viewState.flatHalfH) / (1.55 - 0.14)));
    const lod = lodSphere * (1 - viewState.projMix) + lodFlat * viewState.projMix;

    const closeSphere = Math.max(0, Math.min(1, (0.50 - viewState.range) / (0.50 - 0.018)));
    const closeFlat = Math.max(0, Math.min(1, (0.25 - viewState.flatHalfH) / (0.25 - 0.03)));
    const closeBoost = closeSphere * (1 - viewState.projMix) + closeFlat * viewState.projMix;

    const isFlat = viewState.projMix >= 0.5;
    const centerLatDeg = isFlat ? (latOfFlatY(viewState.flatY) * RAD2DEG) : (viewState.targetLat * RAD2DEG);
    const centerLonDeg = isFlat ? (viewState.flatX * RAD2DEG) : (viewState.targetLon * RAD2DEG);
    const spanLatDeg = isFlat
      ? Math.max(1.5, Math.min(85, viewState.flatHalfH / FLAT_YMAX * 90 * 2.2))
      : Math.max(1.35, Math.min(68, viewState.range * 98));

    const vSpan = Math.max(0.008, Math.min(0.48, spanLatDeg / 180));
    const cosL = Math.max(0.28, Math.cos(centerLatDeg * DEG2RAD));
    const aspect = (vpW() || 16) / (vpH() || 9);
    const uSpan = Math.max(0.010, Math.min(0.85, (vSpan * 0.5 * aspect * 1.15) / (isFlat ? 1.0 : cosL)));
    const vCenter = Math.max(0.01, Math.min(0.99, 0.5 - centerLatDeg / 180));
    const vMin = Math.max(0.004, Math.min(0.996 - vSpan, vCenter - vSpan * 0.5));
    const uCenter = centerLonDeg / 360 + 0.5;
    const uMin = isFlat ? Math.max(0.0, Math.min(1.0 - uSpan, uCenter - uSpan * 0.5)) : (uCenter - uSpan * 0.5);

    let tier = 0, label = 'Uzak · 256×128', usePatch = false;
    if (closeBoost >= 0.25) {
      const altKm = Math.max(20, Math.round((isFlat ? viewState.flatHalfH : viewState.range) * EARTH_R_KM));
      tier = 3; label = `Yerel · 256² (${altKm} km)`; usePatch = true;
    } else if (lod >= 0.58) {
      tier = 2; label = 'Yakın · 256² Odak Yaması'; usePatch = true;
    } else if (lod >= 0.22) {
      tier = 1; label = 'Orta · 384×192 + Yama'; usePatch = true;
    }
    return { lod, closeBoost, tier, label, usePatch, patchRect: [uMin, vMin, uSpan, vSpan] };
  }

  let lastTotH = null, flatSkew = 0, flatFitted = false;
  let lastSig = '', lastMoveT = 0, lastDrawT = 0, emaDt = 16, lastScaleT = 0;
  function render(now) {
    // Hareketsiz/boşta: 2,5 sn sonra ~15 kare/sn'ye kıs (hava/dalga animasyonu sürer)
    const sig = viewState.targetLat + '|' + viewState.targetLon + '|' + viewState.range + '|' + viewState.heading + '|' + viewState.tilt + '|' + viewState.projMix + '|' + viewState.projTarget + '|' + viewState.flatX + '|' + viewState.flatY + '|' + viewState.flatHalfH + '|' + viewState.sunAzDeg + '|' + viewState.sunElDeg + '|' + viewState.mode + '|' + viewState.relief + '|' + viewState.showForest + viewState.showRivers + viewState.showWater + viewState.showClouds + viewState.showEvents + viewState.showGrid + viewState.showCountries + viewState.showContours + '|' + dataKind + '|' + (viewState.flyAnim ? 1 : 0) + '|' + dragging + '|' + overlayDirty + '|' + (Math.abs(panVelLat) + Math.abs(panVelLon) > 1e-6) + '|' + simState.myr + '|' + Math.round(simState.hourOfDay * 4);
    if (sig !== lastSig) { lastSig = sig; lastMoveT = now; }
    const moving = now - lastMoveT < 350 || simState.mode === 'geology' || ((viewState.showWind || viewState.showCurrent) && dataKind !== 'tectonic');
    if (!moving && !window.__noIdle && now - lastMoveT > 2500 && now - lastDrawT < 50) {
      requestAnimationFrame(render);
      return;
    }
    // Hareket sırasında ağır karelerde çözünürlüğü geçici düşür, duruncu tam çözünürlük
    if (lastDrawT) emaDt = emaDt * 0.9 + Math.min(200, now - lastDrawT) * 0.1;
    lastDrawT = now;
    // Uyarlamalı çözünürlük: mobilde taban 0,52; masaüstünde 0,58; 800ms sonra tam çözünürlük
    const minScale = isMobile ? 0.52 : 0.58;
    if (window.__fullRes) renderScale = 1;
    else if (now - lastMoveT < 800 && now - lastScaleT > 250) {
      lastScaleT = now;
      const want = Math.max(minScale, Math.min(1, renderScale * Math.sqrt(18 / Math.max(8, emaDt))));
      renderScale += Math.max(-0.14, Math.min(0.08, want - renderScale));
      renderScale = Math.round(renderScale * 100) / 100;
    } else if (now - lastMoveT >= 800) renderScale = 1; // durunca tam çözünürlük
    resize();
    drawFrame(now);
    requestAnimationFrame(render);
  }

  function drawFrame(now) {
    if (!exporting) viewState.projMix += (viewState.projTarget - viewState.projMix) * 0.14;
    if (Math.abs(viewState.projTarget - viewState.projMix) < 0.001) viewState.projMix = viewState.projTarget;

    const dtFrame = lastFrameMs ? Math.min(0.05, (now - lastFrameMs) * 0.001) : 0.016;
    if (viewState.flyAnim) {
      const f = viewState.flyAnim;
      const p = Math.min(1, (now - f.t0) / f.dur);
      const e = 1 - Math.pow(1 - p, 3);
      if (viewState.projTarget === 0) {
        viewState.targetLon = f.lon0 + f.dLon * e;
        viewState.targetLat = f.lat0 + (f.lat1 - f.lat0) * e;
        viewState.range = f.r0 + (f.r1 - f.r0) * e;
        viewState.heading = f.h0 + f.dH * e;
        viewState.tilt = f.tStart + (f.tEnd - f.tStart) * e;
      } else {
        viewState.flatX = f.fx0 + (f.fx1 - f.fx0) * e;
        viewState.flatY = f.fy0 + (f.fy1 - f.fy0) * e;
        viewState.flatHalfH = f.fh0 + (f.fh1 - f.fh0) * e;
      }
      if (p >= 1) viewState.flyAnim = null;
    } else if (!dragging && viewState.projTarget === 0) {
      if (Math.abs(panVelLat) > 1e-6 || Math.abs(panVelLon) > 1e-6) {
        viewState.targetLat = Math.max(-1.48, Math.min(1.48, viewState.targetLat + panVelLat));
        viewState.targetLon += panVelLon;
        panVelLat *= 0.88;
        panVelLon *= 0.88;
      } else if (dataKind === 'tectonic' && simState.mode !== 'paused' && viewState.range > 0.52) {
        const spinRate = (simState.mode === 'geology' || simState.mode === 'geol')
          ? 0.14
          : (simState.mult >= 100 ? 0.22 : (simState.mult >= 10 ? 0.11 : 0.055));
        viewState.targetLon -= spinRate * dtFrame;
      }
    }

    const bg = getSchemeBg();
    const isLight = bg[0] > 0.5 ? 1.0 : 0.0;
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(bg[0], bg[1], bg[2], 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);

    if (WORLD && elevTex && metaTex && riverTex && detailTex && topoAuxTex && fxAtlasTex) {
      const { mvp, camPos } = computeMatrices();
      lastMVP = mvp;
      lastCamPos = camPos;
      const invMVP = mat4Invert(mvp);
      const lodInfo = computeDetailLod();
      if (lodInfo.label !== lastLodLabel) {
        lastLodLabel = lodInfo.label;
        onLodChange(lodInfo);
      }
      const timeSec = now * 0.001;
      const dtSec = lastFrameMs ? Math.min(0.05, (now - lastFrameMs) * 0.001) : 0.016;
      lastFrameMs = now;
      weatherSim.update(dtSec, timeSec);
      weatherSim.packUniforms(eventPosRadBuf, eventDataBuf);

      let sunDir;
      // Düz haritadayken gün döngüsü donar: geçen sim saati flatSkew'e yazılır, küreye dönünce kaldığı yerden sürer
      const totH = simState.dayOfYear * 24 + (simState.hourOfDay || 12);
      if (lastTotH !== null) {
        let d = totH - lastTotH;
        if (d < -4000) d += 365 * 24;
        if (viewState.projTarget === 1) flatSkew += d;
      }
      lastTotH = totH;
      const effH = totH - flatSkew;
      const effDay = (((effH / 24) % 365) + 365) % 365, effHour = ((effH % 24) + 24) % 24;
      if (dataKind === 'tectonic' && simState.mode !== 'paused') {
        const tiltR = (simState.params?.axialTiltDeg ?? 23.4) * DEG2RAD;
        const decl = Math.sin(((effDay - 80) / 365) * Math.PI * 2) * tiltR;
        const sunLon = viewState.sunAzDeg * DEG2RAD + ((effHour - 12) / 24) * Math.PI * 2;
        sunDir = [Math.cos(decl) * Math.sin(sunLon), Math.sin(decl), Math.cos(decl) * Math.cos(sunLon)];
      } else {
        const az = viewState.sunAzDeg * DEG2RAD, el = viewState.sunElDeg * DEG2RAD;
        sunDir = [Math.cos(el) * Math.sin(az), Math.sin(el), Math.cos(el) * Math.cos(az)];
      }
      // Düz harita: gece-gündüz yok, sabit yönlü (KB, yüksek) hillshade; küreyle yumuşak geçiş
      if (viewState.projMix > 0.001) {
        const m = viewState.projMix;
        const mx = sunDir[0] * (1 - m) + FLAT_SUN[0] * m, my = sunDir[1] * (1 - m) + FLAT_SUN[1] * m, mz = sunDir[2] * (1 - m) + FLAT_SUN[2] * m;
        const ml = Math.hypot(mx, my, mz) || 1;
        sunDir = [mx / ml, my / ml, mz / ml];
      }

      // 0. Derin uzay yıldız alanı (koyu kip + 3B küre)
      if (viewState.projMix < 0.45 && isLight < 0.5) {
        gl.disable(gl.DEPTH_TEST);
        gl.depthMask(false);
        gl.useProgram(starProg);
        gl.bindVertexArray(emptyVao);
        gl.uniformMatrix4fv(gl.getUniformLocation(starProg, 'uInvMVP'), false, invMVP);
        gl.uniform1f(gl.getUniformLocation(starProg, 'uProjMix'), viewState.projMix);
        gl.uniform1f(gl.getUniformLocation(starProg, 'uIsLight'), isLight);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
        gl.depthMask(true);
        gl.enable(gl.DEPTH_TEST);
      }

      // 1. Katı Arazi + Deniz Tabanı (dinamik çözünürlük)
      gl.depthMask(true);
      gl.useProgram(terrainProg);
      const baseMesh = exporting?.terrain || ((lodInfo.tier === 0 || lodInfo.usePatch) ? terrainLo : terrainMid);
      gl.bindVertexArray(baseMesh.vao);
      gl.uniformMatrix4fv(gl.getUniformLocation(terrainProg, 'uMVP'), false, mvp);
      gl.uniform4f(gl.getUniformLocation(terrainProg, 'uUvRect'), 0.0, 0.0, 1.0, 1.0);
      gl.uniform1f(gl.getUniformLocation(terrainProg, 'uProjMix'), viewState.projMix);
      gl.uniform1f(gl.getUniformLocation(terrainProg, 'uRelief'), viewState.relief);
      gl.uniform1f(gl.getUniformLocation(terrainProg, 'uMode'), viewState.mode);
      gl.uniform1f(gl.getUniformLocation(terrainProg, 'uShowForest'), viewState.showForest ? 1 : 0);
      gl.uniform1f(gl.getUniformLocation(terrainProg, 'uShowRivers'), viewState.showRivers ? 1 : 0);
      gl.uniform1f(gl.getUniformLocation(terrainProg, 'uDbg'), DBG_VIEW);
      gl.uniform1f(gl.getUniformLocation(terrainProg, 'uShowClouds'), viewState.showClouds ? 1 : 0);
      gl.uniform1f(gl.getUniformLocation(terrainProg, 'uShowEvents'), viewState.showEvents ? 1 : 0);
      gl.uniform1f(gl.getUniformLocation(terrainProg, 'uShowGrid'), viewState.showGrid ? 1 : 0);
      gl.uniform1f(gl.getUniformLocation(terrainProg, 'uShowCountries'), viewState.showCountries ? 1 : 0);
      gl.uniform1f(gl.getUniformLocation(terrainProg, 'uSimBiome'), (dataKind === 'g15' || dataKind === 'tectonic') ? 1 : 0);
      gl.uniform1f(gl.getUniformLocation(terrainProg, 'uUseSimAtmo'), dataKind === 'tectonic' ? 1 : 0);
      gl.uniform1f(gl.getUniformLocation(terrainProg, 'uShowContours'), viewState.showContours ? 1 : 0);
      gl.uniform1f(gl.getUniformLocation(terrainProg, 'uDetailLod'), lodInfo.lod);
      gl.uniform1f(gl.getUniformLocation(terrainProg, 'uCloseBoost'), lodInfo.closeBoost);
      gl.uniform1f(gl.getUniformLocation(terrainProg, 'uIsPatch'), 0.0);
      gl.uniform1f(gl.getUniformLocation(terrainProg, 'uTime'), timeSec);
      gl.uniform3fv(gl.getUniformLocation(terrainProg, 'uSunDir'), sunDir);
      gl.uniform3fv(gl.getUniformLocation(terrainProg, 'uCamPos'), camPos);
      gl.uniform3fv(gl.getUniformLocation(terrainProg, 'uCountryCols'), countryUniformVec);
      gl.uniform4fv(gl.getUniformLocation(terrainProg, 'uEventPosRad'), eventPosRadBuf);
      gl.uniform4fv(gl.getUniformLocation(terrainProg, 'uEventData'), eventDataBuf);

      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, elevTex);
      gl.uniform1i(gl.getUniformLocation(terrainProg, 'uElevTex'), 0);
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, metaTex);
      gl.uniform1i(gl.getUniformLocation(terrainProg, 'uMetaTex'), 1);
      gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, riverTex);
      gl.uniform1i(gl.getUniformLocation(terrainProg, 'uRiverTex'), 2);
      gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, detailTex);
      gl.uniform1i(gl.getUniformLocation(terrainProg, 'uDetailTex'), 3);
      gl.activeTexture(gl.TEXTURE4); gl.bindTexture(gl.TEXTURE_2D, topoAuxTex);
      gl.uniform1i(gl.getUniformLocation(terrainProg, 'uTopoAuxTex'), 4);
      gl.activeTexture(gl.TEXTURE6); gl.bindTexture(gl.TEXTURE_2D, atmoTex);
      gl.uniform1i(gl.getUniformLocation(terrainProg, 'uAtmoTex'), 6);
      gl.activeTexture(gl.TEXTURE7); gl.bindTexture(gl.TEXTURE_2D, windTex);
      gl.uniform1i(gl.getUniformLocation(terrainProg, 'uWindTex'), 7);
      gl.activeTexture(gl.TEXTURE8); gl.bindTexture(gl.TEXTURE_2D, diagTex);
      gl.uniform1i(gl.getUniformLocation(terrainProg, 'uDiagTex'), 8);
      gl.drawElements(gl.TRIANGLES, baseMesh.idxCount, gl.UNSIGNED_INT, 0);

      // 1b. Kamera Merkezli Yüksek Çözünürlüklü Yerel Yama (256x256)
      if (lodInfo.usePatch) {
        gl.enable(gl.POLYGON_OFFSET_FILL);
        gl.polygonOffset(-1.5, -2.0);
        gl.bindVertexArray(terrainPatch.vao);
        gl.uniform4fv(gl.getUniformLocation(terrainProg, 'uUvRect'), lodInfo.patchRect);
        gl.uniform1f(gl.getUniformLocation(terrainProg, 'uIsPatch'), 1.0);
        gl.drawElements(gl.TRIANGLES, terrainPatch.idxCount, gl.UNSIGNED_INT, 0);
        gl.disable(gl.POLYGON_OFFSET_FILL);
      }

      // 1c. Örneklemeli ağaç tepesi kümeleri (yalnız yakın yama)
      const treeK = Math.max(0, Math.min(1, (Math.max(0, Math.min(1, ((lodInfo.lod + lodInfo.closeBoost * 0.5) - 0.30) / 0.48))) * 2.2 - 0.9));
      if (lodInfo.usePatch && treeK > 0.02 && viewState.showForest && viewState.projMix < 0.05 && viewState.mode < 0.5) {
        updateTrees(lodInfo.patchRect);
        if (treeCount > 0) {
          const tgt = latLonToSphere(viewState.targetLat * RAD2DEG, viewState.targetLon * RAD2DEG, 1.0);
          const fwdV = norm3([tgt[0] - camPos[0], tgt[1] - camPos[1], tgt[2] - camPos[2]]);
          const upV = norm3(tgt);
          const rightV = norm3(cross(fwdV, upV));
          const upB = cross(rightV, fwdV);
          gl.useProgram(treeProg);
          gl.bindVertexArray(treeVao);
          const U = (n) => gl.getUniformLocation(treeProg, n);
          gl.uniformMatrix4fv(U('uMVP'), false, mvp);
          gl.uniform4fv(U('uUvRect'), lodInfo.patchRect);
          gl.uniform1f(U('uRelief'), viewState.relief);
          gl.uniform1f(U('uMode'), viewState.mode);
          gl.uniform1f(U('uShowForest'), 1);
          gl.uniform1f(U('uDetailLod'), lodInfo.lod);
          gl.uniform1f(U('uCloseBoost'), lodInfo.closeBoost);
          gl.uniform1f(U('uIsPatch'), 1.0);
          gl.uniform1f(U('uTreeK'), treeK);
          gl.uniform1f(U('uTreeScale'), 1.0 - 0.45 * lodInfo.closeBoost);
          gl.uniform3fv(U('uCamRight'), rightV);
          gl.uniform3fv(U('uCamUp'), upB);
          gl.uniform3fv(U('uCamFwd'), fwdV);
          gl.uniform3fv(U('uCamPos'), camPos);
          gl.uniform3fv(U('uSunDir'), sunDir);
          gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, elevTex);
          gl.uniform1i(U('uElevTex'), 0);
          gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, metaTex);
          gl.uniform1i(U('uMetaTex'), 1);
          // gölge geçişi: derinlik yazmadan, yumuşak karışımla; sonra taçlar
          gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA); gl.depthMask(false);
          gl.uniform1f(U('uShadowPass'), 1.0);
          gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, treeCount);
          gl.depthMask(true); gl.disable(gl.BLEND);
          gl.uniform1f(U('uShadowPass'), 0.0);
          gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, treeCount);
        }
      }

      // 2. Ayrı Fiziksel 3B Deniz Suyu Kabuğu (dinamik LOD)
      if (viewState.showWater) {
        const waterMesh = exporting?.water || (lodInfo.tier === 0 ? waterLo : (lodInfo.tier === 1 ? waterMid : waterHi));
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
        gl.depthMask(false);
        gl.useProgram(waterProg);
        gl.bindVertexArray(waterMesh.vao);
        gl.uniformMatrix4fv(gl.getUniformLocation(waterProg, 'uMVP'), false, mvp);
        gl.uniform1f(gl.getUniformLocation(waterProg, 'uProjMix'), viewState.projMix);
        gl.uniform1f(gl.getUniformLocation(waterProg, 'uMode'), viewState.mode);
        gl.uniform1f(gl.getUniformLocation(waterProg, 'uShowClouds'), viewState.showClouds ? 1 : 0);
        gl.uniform1f(gl.getUniformLocation(waterProg, 'uShowEvents'), viewState.showEvents ? 1 : 0);
        gl.uniform1f(gl.getUniformLocation(waterProg, 'uShowGrid'), viewState.showGrid ? 1 : 0);
        gl.uniform1f(gl.getUniformLocation(waterProg, 'uDetailLod'), lodInfo.lod);
        gl.uniform1f(gl.getUniformLocation(waterProg, 'uCloseBoost'), lodInfo.closeBoost);
        gl.uniform1f(gl.getUniformLocation(waterProg, 'uTime'), timeSec);
        gl.uniform1f(gl.getUniformLocation(waterProg, 'uUseSimAtmo'), dataKind === 'tectonic' ? 1 : 0);
        gl.uniform3fv(gl.getUniformLocation(waterProg, 'uSunDir'), sunDir);
        gl.uniform3fv(gl.getUniformLocation(waterProg, 'uCamPos'), camPos);
        gl.uniform4fv(gl.getUniformLocation(waterProg, 'uEventPosRad'), eventPosRadBuf);
        gl.uniform4fv(gl.getUniformLocation(waterProg, 'uEventData'), eventDataBuf);
        gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, elevTex);
        gl.uniform1i(gl.getUniformLocation(waterProg, 'uElevTex'), 0);
        gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, metaTex);
        gl.uniform1i(gl.getUniformLocation(waterProg, 'uMetaTex'), 1);
        gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, riverTex);
        gl.uniform1i(gl.getUniformLocation(waterProg, 'uRiverTex'), 2);
        gl.uniform1i(gl.getUniformLocation(waterProg, 'uDetailTex'), 3);
        gl.uniform1i(gl.getUniformLocation(waterProg, 'uTopoAuxTex'), 4);
        gl.uniform1i(gl.getUniformLocation(waterProg, 'uAtmoTex'), 6);
        gl.uniform1i(gl.getUniformLocation(waterProg, 'uWindTex'), 7);
        gl.uniform1i(gl.getUniformLocation(waterProg, 'uDiagTex'), 8);
        gl.drawElements(gl.TRIANGLES, waterMesh.idxCount, gl.UNSIGNED_INT, 0);
        gl.depthMask(true);
        gl.disable(gl.BLEND);
      }

      // 2b. Yörünge Bulut Kabuğu
      if (viewState.showClouds && viewState.mode < 0.5 && viewState.projMix < 0.45 && lodInfo.lod <= 0.72) {
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
        gl.depthMask(false);
        gl.useProgram(cloudProg);
        gl.bindVertexArray(cloudMesh.vao);
        gl.uniformMatrix4fv(gl.getUniformLocation(cloudProg, 'uMVP'), false, mvp);
        gl.uniform1f(gl.getUniformLocation(cloudProg, 'uProjMix'), viewState.projMix);
        gl.uniform1f(gl.getUniformLocation(cloudProg, 'uShowEvents'), viewState.showEvents ? 1 : 0);
        gl.uniform1f(gl.getUniformLocation(cloudProg, 'uRelief'), viewState.relief);
        gl.uniform1f(gl.getUniformLocation(cloudProg, 'uDetailLod'), lodInfo.lod);
        gl.uniform1f(gl.getUniformLocation(cloudProg, 'uTime'), timeSec);
        gl.uniform1f(gl.getUniformLocation(cloudProg, 'uUseSimAtmo'), dataKind === 'tectonic' ? 1 : 0);
        gl.uniform3fv(gl.getUniformLocation(cloudProg, 'uSunDir'), sunDir);
        gl.uniform3fv(gl.getUniformLocation(cloudProg, 'uCamPos'), camPos);
        gl.uniform4fv(gl.getUniformLocation(cloudProg, 'uEventPosRad'), eventPosRadBuf);
        gl.uniform4fv(gl.getUniformLocation(cloudProg, 'uEventData'), eventDataBuf);
        gl.uniform1i(gl.getUniformLocation(cloudProg, 'uAtmoTex'), 6);
        gl.uniform1i(gl.getUniformLocation(cloudProg, 'uWindTex'), 7);
        gl.drawElements(gl.TRIANGLES, cloudMesh.idxCount, gl.UNSIGNED_INT, 0);
        gl.depthMask(true);
        gl.disable(gl.BLEND);
      }

      // 2b2. Canlı 3B Doğa Olayı ve Afet Parçacıkları / Çizgileri
      rebuildWeatherFx(timeSec);
      if (fxLineVertCount > 0 || fxQuadCount > 0) {
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
        gl.depthMask(false);
        if (fxLineVertCount > 0) {
          gl.useProgram(fxLineProg);
          gl.bindVertexArray(fxLineVao);
          gl.uniformMatrix4fv(gl.getUniformLocation(fxLineProg, 'uMVP'), false, mvp);
          gl.uniform1f(gl.getUniformLocation(fxLineProg, 'uProjMix'), viewState.projMix);
          gl.drawArrays(gl.LINES, 0, fxLineVertCount);
        }
        if (fxQuadCount > 0) {
          gl.useProgram(fxQuadProg);
          gl.bindVertexArray(fxQuadVao);
          gl.uniformMatrix4fv(gl.getUniformLocation(fxQuadProg, 'uMVP'), false, mvp);
          gl.uniform1f(gl.getUniformLocation(fxQuadProg, 'uProjMix'), viewState.projMix);
          gl.activeTexture(gl.TEXTURE5); gl.bindTexture(gl.TEXTURE_2D, fxAtlasTex);
          gl.uniform1i(gl.getUniformLocation(fxQuadProg, 'uFxAtlas'), 5);
          gl.uniform1f(gl.getUniformLocation(fxQuadProg, 'uFxSharp'), Math.max(0, Math.min(1, (viewState.range - 0.9) / 0.7)));
          gl.drawArrays(gl.TRIANGLES, 0, fxQuadCount);
        }
        gl.depthMask(true);
        gl.disable(gl.BLEND);
      }

      // 2c. Dış Atmosfer Halesi (analitik ışın-küre)
      if (viewState.projMix < 0.40) {
        gl.disable(gl.DEPTH_TEST);
        gl.depthMask(false);
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE);
        gl.useProgram(atmoProg);
        gl.bindVertexArray(emptyVao);
        gl.uniformMatrix4fv(gl.getUniformLocation(atmoProg, 'uInvMVP'), false, invMVP);
        gl.uniform3fv(gl.getUniformLocation(atmoProg, 'uCamPos'), camPos);
        gl.uniform3fv(gl.getUniformLocation(atmoProg, 'uSunDir'), sunDir);
        gl.uniform1f(gl.getUniformLocation(atmoProg, 'uProjMix'), viewState.projMix);
        gl.uniform1f(gl.getUniformLocation(atmoProg, 'uIsLight'), isLight);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
        gl.disable(gl.BLEND);
        gl.depthMask(true);
        gl.enable(gl.DEPTH_TEST);
      }

      if (overlayDirty) rebuildOverlays();

      // 3. Katı 3B Kule ve Yerleşim Hacimleri
      if (solidVertCount > 0) {
        gl.useProgram(solidProg);
        gl.bindVertexArray(solidVao);
        gl.uniformMatrix4fv(gl.getUniformLocation(solidProg, 'uMVP'), false, mvp);
        gl.uniform1f(gl.getUniformLocation(solidProg, 'uProjMix'), viewState.projMix);
        gl.uniform3fv(gl.getUniformLocation(solidProg, 'uSunDir'), sunDir);
        gl.drawArrays(gl.TRIANGLES, 0, solidVertCount);
      }

      // 4. Kapsama halkaları, ağ yayları ve kesit hattı
      if (overlayVertCount > 0) {
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
        gl.useProgram(overlayProg);
        gl.bindVertexArray(overlayVao);
        gl.uniformMatrix4fv(gl.getUniformLocation(overlayProg, 'uMVP'), false, mvp);
        gl.uniform1f(gl.getUniformLocation(overlayProg, 'uProjMix'), viewState.projMix);
        gl.drawArrays(gl.LINES, 0, overlayVertCount);
        gl.disable(gl.BLEND);
      }

      // 5. Rüzgâr / akıntı akış izleri (yalnız G0/G1.5; sphere↔flat aynı köşe düzeniyle)
      if ((viewState.showWind || viewState.showCurrent) && dataKind !== 'tectonic' && !exporting) {
        const __t0 = performance.now(); const r = flow.build({ wind: viewState.showWind, cur: viewState.showCurrent }, viewState.flowMonth, dtSec, { latLonToSphere, flatYOf, dispRadiusAt });
        window.__flowV = r.verts; window.__flowMs = (window.__flowMs || 0) * 0.9 + (performance.now() - __t0) * 0.1; if (r.verts > 0) {
          gl.enable(gl.BLEND);
          gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
          gl.depthMask(false);
          gl.useProgram(overlayProg);
          gl.bindVertexArray(flowVao);
          gl.bindBuffer(gl.ARRAY_BUFFER, flowBuf);
          gl.bufferData(gl.ARRAY_BUFFER, r.data.subarray(0, r.floats), gl.DYNAMIC_DRAW);
          gl.uniformMatrix4fv(gl.getUniformLocation(overlayProg, 'uMVP'), false, mvp);
          gl.uniform1f(gl.getUniformLocation(overlayProg, 'uProjMix'), viewState.projMix);
          gl.drawArrays(gl.LINES, 0, r.verts);
          gl.depthMask(true); gl.enable(gl.DEPTH_TEST);
          gl.disable(gl.BLEND);
        }
      }

      if (!exporting) syncPinsDOM();
    }
  }

  let dragging = false, dragMode = null, dragMoveId = null, dragMoved = false, dragUndoKey = null;
  let lastPx = 0, lastPy = 0, downPx = 0, downPy = 0;
  const activePointers = new Map();
  let pinchActive = false, prevPinchDist = 0, prevPinchAngle = 0, prevPinchMidX = 0, prevPinchMidY = 0;
  let lastTapT = 0, lastTapX = 0, lastTapY = 0;

  function twoFingerMetrics() {
    const it = activePointers.values();
    const a = it.next().value, b = it.next().value;
    const dx = b.x - a.x, dy = b.y - a.y;
    return {
      dist: Math.hypot(dx, dy) || 1,
      angle: Math.atan2(dy, dx),
      midX: (a.x + b.x) * 0.5,
      midY: (a.y + b.y) * 0.5
    };
  }

  canvas.addEventListener('contextmenu', (e) => e.preventDefault());

  canvas.addEventListener('pointerdown', (e) => {
    activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    try { canvas.setPointerCapture(e.pointerId); } catch {}
    if (activePointers.size >= 2) {
      pinchActive = true;
      dragging = false;
      dragMoved = true;
      dragMoveId = null;
      panVelLat = panVelLon = 0;
      viewState.flyAnim = null;
      const m = twoFingerMetrics();
      prevPinchDist = m.dist;
      prevPinchAngle = m.angle;
      prevPinchMidX = m.midX;
      prevPinchMidY = m.midY;
      return;
    }
    if (pinchActive) return;
    lastPx = downPx = e.clientX;
    lastPy = downPy = e.clientY;
    dragging = true;
    dragMoved = false;
    panVelLat = panVelLon = 0;
    viewState.flyAnim = null;
    dragMode = (e.button === 2 || e.button === 1 || e.shiftKey || e.ctrlKey) ? 'orbit' : 'pan';
  });

  canvas.addEventListener('pointermove', (e) => {
    if (activePointers.has(e.pointerId)) {
      activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    }
    if (activePointers.size >= 2) {
      pinchActive = true;
      const m = twoFingerMetrics();
      const factor = Math.max(0.75, Math.min(1.33, prevPinchDist / Math.max(m.dist, 1)));
      if (viewState.projTarget === 0) {
        viewState.range = Math.max(0.010, Math.min(3.2, viewState.range * factor));
        let dAng = m.angle - prevPinchAngle;
        while (dAng > Math.PI) dAng -= Math.PI * 2;
        while (dAng < -Math.PI) dAng += Math.PI * 2;
        viewState.heading = (viewState.heading + dAng) % (Math.PI * 2);
        const dMidY = m.midY - prevPinchMidY;
        viewState.tilt = Math.max(0, Math.min(1.22, viewState.tilt - dMidY * 0.0055));
      } else {
        const rect = canvas.getBoundingClientRect();
        const aspect = (rect.width || 1) / Math.max(rect.height || 1, 1);
        const nx = ((m.midX - rect.left) / Math.max(rect.width, 1)) * 2 - 1;
        const ny = 1 - ((m.midY - rect.top) / Math.max(rect.height, 1)) * 2;
        const wx = viewState.flatX + nx * viewState.flatHalfH * aspect;
        const wy = viewState.flatY + ny * viewState.flatHalfH;
        viewState.flatHalfH = Math.max(0.025, Math.min(flatFitH() * 1.04, viewState.flatHalfH * factor));
        const dMidX = m.midX - prevPinchMidX;
        const dMidY = m.midY - prevPinchMidY;
        const worldPerPx = (2 * viewState.flatHalfH) / Math.max(canvas.clientHeight, 1);
        viewState.flatX = Math.max(-Math.PI, Math.min(Math.PI, wx - nx * viewState.flatHalfH * aspect - dMidX * worldPerPx));
        viewState.flatY = Math.max(-FLAT_YMAX, Math.min(FLAT_YMAX, wy - ny * viewState.flatHalfH + dMidY * worldPerPx));
      }
      prevPinchDist = m.dist;
      prevPinchAngle = m.angle;
      prevPinchMidX = m.midX;
      prevPinchMidY = m.midY;
      return;
    }
    if (pinchActive) return;

    const dx = e.clientX - lastPx, dy = e.clientY - lastPy;
    if (dragging && Math.hypot(e.clientX - downPx, e.clientY - downPy) > (e.pointerType === 'touch' ? 6 : 3)) dragMoved = true;

    if (dragMoveId) {
      const hit = screenToLatLon(e.clientX, e.clientY);
      if (hit) {
        const d = sampleDataAt(hit.lat, hit.lon);
        if (d && (d.elevM >= -10 || d.regionCode > 0)) {
          dragMoved = true;
          const item = store.updateItem(dragMoveId, {
            lat: Number(hit.lat.toFixed(4)),
            lon: Number(hit.lon.toFixed(4)),
            elevM: Math.round(d.elevM),
            country: d.countryId || 'unknown'
          }, dragUndoKey);
          overlayDirty = true;
          if (item) onSelectItem(item);
        }
      }
      lastPx = e.clientX; lastPy = e.clientY;
      return;
    }

    if (dragging) {
      if (viewState.projTarget === 0) {
        if (dragMode === 'orbit') {
          viewState.heading = (viewState.heading - dx * 0.0065) % (Math.PI * 2);
          viewState.tilt = Math.max(0, Math.min(1.22, viewState.tilt + dy * 0.0055));
        } else {
          const radPerPx = (Math.min(viewState.range, 1.8) * 2.0 * Math.tan(21 * DEG2RAD)) / Math.max(canvas.clientHeight, 1);
          const ch = Math.cos(viewState.heading), sh = Math.sin(viewState.heading);
          const dNorth = dy * radPerPx;
          const dEast = -dx * radPerPx;
          const dLat = dNorth * ch - dEast * sh;
          const dLon = (dNorth * sh + dEast * ch) / Math.max(0.22, Math.cos(viewState.targetLat));
          viewState.targetLat = Math.max(-1.48, Math.min(1.48, viewState.targetLat + dLat));
          viewState.targetLon += dLon;
          panVelLat = dLat * 0.55;
          panVelLon = dLon * 0.55;
        }
      } else {
        const worldPerPx = (2 * viewState.flatHalfH) / Math.max(canvas.clientHeight, 1);
        viewState.flatX = Math.max(-Math.PI, Math.min(Math.PI, viewState.flatX - dx * worldPerPx));
        viewState.flatY = Math.max(-FLAT_YMAX, Math.min(FLAT_YMAX, viewState.flatY + dy * worldPerPx));
      }
    } else if (e.pointerType !== 'touch') {
      const hit = screenToLatLon(e.clientX, e.clientY);
      onCursor(hit ? sampleDataAt(hit.lat, hit.lon) : null);
    }
    lastPx = e.clientX; lastPy = e.clientY;
  });

  function clearPointer(e) {
    activePointers.delete(e.pointerId);
    if (pinchActive) {
      if (activePointers.size === 0) pinchActive = false;
      dragging = false;
      dragMode = null;
      return true;
    }
    return false;
  }

  canvas.addEventListener('pointercancel', (e) => {
    clearPointer(e);
    dragMoveId = null;
  });

  canvas.addEventListener('pointerup', (e) => {
    if (clearPointer(e)) return;
    if (dragMoveId) { dragMoveId = null; dragMode = null; dragging = false; overlayDirty = true; return; }
    const wasDrag = dragMoved || dragMode === 'orbit';
    dragMode = null;
    dragging = false;
    if (wasDrag) return;

    const hit = screenToLatLon(e.clientX, e.clientY);
    if (!hit) {
      if (viewState.tool === 'orbit') { store.select(null); onSelectItem(null); overlayDirty = true; }
      return;
    }
    const d = sampleDataAt(hit.lat, hit.lon);
    if (!d) return;

    if (e.pointerType === 'touch' && viewState.tool === 'orbit') {
      const nowT = performance.now();
      if (nowT - lastTapT < 320 && Math.hypot(e.clientX - lastTapX, e.clientY - lastTapY) < 36) {
        lastTapT = 0;
        if (viewState.projTarget === 0) flyTo(hit.lat, hit.lon, 1.0 + Math.max(0.014, viewState.range * 0.42));
        else flyTo(hit.lat, hit.lon, 2.0, Math.max(0.03, viewState.flatHalfH * 0.45));
        return;
      }
      lastTapT = nowT; lastTapX = e.clientX; lastTapY = e.clientY;
      onCursor(d);
    }

    if (viewState.tool === 'tower') {
      if (d.elevM < -5 && d.regionCode === 0) { onToast('Kule yalnızca kara parçasına konabilir'); return; }
      const t = store.addTower({ lat: d.lat, lon: d.lon, elevM: d.elevM, countryId: d.countryId || 'unknown', status: viewState.defaultTowerStatus });
      overlayDirty = true;
      onSelectItem(t);
    } else if (viewState.tool === 'settlement') {
      if (d.elevM < -5 && d.regionCode === 0) { onToast('Yerleşim yalnızca kara parçasına konabilir'); return; }
      const s = store.addSettlement({ lat: d.lat, lon: d.lon, elevM: d.elevM, countryId: d.countryId || 'unknown', settlementType: viewState.defaultSettlementKind });
      overlayDirty = true;
      onSelectItem(s);
    } else if (viewState.tool === 'section') {
      if (!viewState.sectionA || viewState.sectionB) {
        viewState.sectionA = { lat: d.lat, lon: d.lon };
        viewState.sectionB = null;
        overlayDirty = true;
        onToast('Kesit B noktasını seç');
      } else {
        viewState.sectionB = { lat: d.lat, lon: d.lon };
        overlayDirty = true;
        onSection(computeSectionData());
      }
    } else {
      store.select(null);
      onSelectItem(null);
      overlayDirty = true;
    }
  });

  canvas.addEventListener('wheel', (e) => {
    e.preventDefault();
    viewState.flyAnim = null;
    panVelLat = panVelLon = 0;
    const factor = Math.exp(e.deltaY * 0.0012);
    if (viewState.projTarget === 0) {
      const hit = e.deltaY < 0 ? screenToLatLon(e.clientX, e.clientY) : null;
      const oldR = viewState.range;
      viewState.range = Math.max(0.010, Math.min(3.2, oldR * factor));
      if (hit && e.deltaY < 0) {
        const pull = Math.min(0.42, (1 - viewState.range / oldR) * 0.72);
        const latR = hit.lat * DEG2RAD;
        let dLon = hit.lon * DEG2RAD - viewState.targetLon;
        while (dLon > Math.PI) dLon -= Math.PI * 2;
        while (dLon < -Math.PI) dLon += Math.PI * 2;
        viewState.targetLat = Math.max(-1.48, Math.min(1.48, viewState.targetLat + (latR - viewState.targetLat) * pull));
        viewState.targetLon += dLon * pull;
      } else if (viewState.range > 1.35) {
        viewState.tilt *= 0.92;
      }
    } else {
      const rect = canvas.getBoundingClientRect();
      const aspect = (rect.width || 1) / Math.max(rect.height || 1, 1);
      const nx = ((e.clientX - rect.left) / Math.max(rect.width, 1)) * 2 - 1;
      const ny = 1 - ((e.clientY - rect.top) / Math.max(rect.height, 1)) * 2;
      const wx = viewState.flatX + nx * viewState.flatHalfH * aspect;
      const wy = viewState.flatY + ny * viewState.flatHalfH;
      viewState.flatHalfH = Math.max(0.025, Math.min(flatFitH() * 1.04, viewState.flatHalfH * factor));
      viewState.flatX = Math.max(-Math.PI, Math.min(Math.PI, wx - nx * viewState.flatHalfH * aspect));
      viewState.flatY = Math.max(-FLAT_YMAX, Math.min(FLAT_YMAX, wy - ny * viewState.flatHalfH));
    }
  }, { passive: false });

  canvas.addEventListener('dblclick', (e) => {
    if (viewState.tool !== 'orbit') return;
    const hit = screenToLatLon(e.clientX, e.clientY);
    if (!hit) return;
    if (viewState.projTarget === 0) flyTo(hit.lat, hit.lon, 1.0 + Math.max(0.014, viewState.range * 0.42));
    else flyTo(hit.lat, hit.lon, 2.0, Math.max(0.03, viewState.flatHalfH * 0.45));
  });

  window.addEventListener('keydown', (e) => {
    if (['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement?.tagName)) return;
    if (viewState.projTarget !== 0) return;
    const k = e.key.toLowerCase();
    const panStep = Math.min(0.28, Math.max(0.004, viewState.range * 0.14));
    const ch = Math.cos(viewState.heading), sh = Math.sin(viewState.heading);
    let dn = 0, de = 0;
    if (k === 'w' || e.key === 'ArrowUp') dn = panStep;
    else if (k === 's' || e.key === 'ArrowDown') dn = -panStep;
    else if (k === 'a' || e.key === 'ArrowLeft') de = -panStep;
    else if (k === 'd' || e.key === 'ArrowRight') de = panStep;
    else if (k === 'q') viewState.heading = (viewState.heading - 0.12) % (Math.PI * 2);
    else if (k === 'e') viewState.heading = (viewState.heading + 0.12) % (Math.PI * 2);
    else if (k === 'r') viewState.tilt = Math.min(1.22, viewState.tilt + 0.10);
    else if (k === 'f') viewState.tilt = Math.max(0, viewState.tilt - 0.10);
    else if (e.key === '+' || e.key === '=') viewState.range = Math.max(0.010, viewState.range * 0.84);
    else if (e.key === '-' || e.key === '_') viewState.range = Math.min(3.2, viewState.range * 1.19);
    else return;
    if (dn !== 0 || de !== 0) {
      viewState.targetLat = Math.max(-1.48, Math.min(1.48, viewState.targetLat + (dn * ch - de * sh)));
      viewState.targetLon += (dn * sh + de * ch) / Math.max(0.22, Math.cos(viewState.targetLat));
    }
  });

  function flyTo(latDeg, lonDeg, dist = 2.15, flatH = null, headingDeg = null, tiltDeg = null) {
    const lon1 = lonDeg * DEG2RAD, lat1 = Math.max(-1.48, Math.min(1.48, latDeg * DEG2RAD));
    let dLon = lon1 - viewState.targetLon;
    while (dLon > Math.PI) dLon -= Math.PI * 2;
    while (dLon < -Math.PI) dLon += Math.PI * 2;
    const h1 = headingDeg !== null ? headingDeg * DEG2RAD : viewState.heading;
    let dH = h1 - viewState.heading;
    while (dH > Math.PI) dH -= Math.PI * 2;
    while (dH < -Math.PI) dH += Math.PI * 2;
    const tEnd = tiltDeg !== null ? Math.max(0, Math.min(1.22, tiltDeg * DEG2RAD)) : viewState.tilt;
    viewState.flyAnim = {
      t0: performance.now(), dur: 650,
      lon0: viewState.targetLon, dLon, lat0: viewState.targetLat, lat1,
      r0: viewState.range, r1: Math.max(0.010, dist - 1.0),
      h0: viewState.heading, dH, tStart: viewState.tilt, tEnd,
      fx0: viewState.flatX, fx1: lon1, fy0: viewState.flatY, fy1: flatYOf(lat1),
      fh0: viewState.flatHalfH, fh1: flatH !== null ? flatH : Math.min(0.65, Math.max(0.28, (dist - 1.0) * 0.45))
    };
  }

  function flyToCountry(id) {
    const c = WORLD?.countries.find((x) => x.id === id);
    if (c) flyTo(c.centerLat, c.centerLon, c.zoomDist || 2.15);
  }



  // PNG'ye pHYs bloğu ekle (300 dpi = 11811 piksel/m); IHDR'den hemen sonra
  function pngWithDpi(buf, ppm = 11811) {
    const src = new Uint8Array(buf);
    const crcT = new Uint32Array(256);
    for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; crcT[n] = c >>> 0; }
    const crc = (u8) => { let c = 0xffffffff; for (let i = 0; i < u8.length; i++) c = crcT[(c ^ u8[i]) & 255] ^ (c >>> 8); return (c ^ 0xffffffff) >>> 0; };
    const chunk = new Uint8Array(21), dv = new DataView(chunk.buffer);
    dv.setUint32(0, 9); chunk.set([0x70, 0x48, 0x59, 0x73], 4);
    dv.setUint32(8, ppm); dv.setUint32(12, ppm); chunk[16] = 1;
    dv.setUint32(17, crc(chunk.subarray(4, 17)));
    const at = 8 + 25; // imza + IHDR(4+4+13+4)
    const out = new Uint8Array(src.length + 21);
    out.set(src.subarray(0, at)); out.set(chunk, at); out.set(src.subarray(at), at + 21);
    return out;
  }

  // Düz harita PNG: 4096x2160, 300 dpi, ekran boyutundan bağımsız, sabit ışık (gece-gündüz yok), metin etiketi yok
  async function exportFlatPng() {
    if (exporting || !WORLD || !elevTex) return null;
    if (gl.getParameter(gl.MAX_RENDERBUFFER_SIZE) < FLAT_W) {
      onToast('Bu cihaz 4096×2160 dışa aktarmayı desteklemiyor');
      return null;
    }
    const keep = { ...viewState };
    const cw0 = canvas.width, ch0 = canvas.height;
    // Ekran ağlarından ~3 kat sık ağ: kıyı/basamak 16 px bloklarına dönmesin
    exporting = { w: FLAT_W, h: FLAT_H, terrain: buildUvGridMesh(terrainProg, 1365, 720), water: buildUvGridMesh(waterProg, 1365, 720) };
    try {
      canvas.width = FLAT_W; canvas.height = FLAT_H;
      if (gl.drawingBufferWidth < FLAT_W || gl.drawingBufferHeight < FLAT_H) throw new Error('Bu GPU 4096x2160 çizim tamponu vermiyor');
      Object.assign(viewState, { projMix: 1, projTarget: 1, flatX: 0, flatY: 0, flatHalfH: FLAT_YMAX, flyAnim: null });
      drawFrame(performance.now());
      const blob = await new Promise((res) => canvas.toBlob(res, 'image/png'));
      return new Blob([pngWithDpi(await blob.arrayBuffer())], { type: 'image/png' });
    } finally {
      Object.assign(viewState, keep);
      exporting?.terrain.free(); exporting?.water.free();
      exporting = null;
      canvas.width = cw0; canvas.height = ch0;
      overlayDirty = true;
    }
  }

  async function fetchBinGz(path) {
    const r = await fetch(path);
    if (!r.ok) throw new Error('gzip veri yok: ' + path);
    if (typeof DecompressionStream === 'undefined' || !r.body) throw new Error('DecompressionStream yok');
    return new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
  }

  function makeDynamicTex(w, h, data = null) {
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, data);
    return tex;
  }

  function uploadAtmoTextures(w, h, atmoBuf, windBuf) {
    if (!atmoTex || !windTex) return;
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.bindTexture(gl.TEXTURE_2D, atmoTex);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(atmoBuf));
    gl.bindTexture(gl.TEXTURE_2D, windTex);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(windBuf));
  }

  function startSimWorker(initPayload) {
    if (simWorker) { simWorker.terminate(); simWorker = null; }
    simWorker = new Worker(new URL('./simWorker.js', import.meta.url), { type: 'module' });
    simWorker.onerror = (err) => {
      console.error('simWorker error:', err.message, err);
    };
    simWorker.onmessage = (ev) => {
      const m = ev.data;
      if (!m) return;
      if (m.type === 'atmoFrame') {
        uploadAtmoTextures(m.width, m.height, m.atmo, m.wind);
        if (m.state) {
          emergentFx = m.state.fxEvents || [];
          Object.assign(simState, {
            myr: m.state.myr,
            dayOfYear: m.state.dayOfYear,
            hourOfDay: m.state.hourOfDay,
            metrics: m.state.metrics || simState.metrics
          });
          onSimUpdate({ ...simState });
        }
      } else if (m.type === 'geologyStep' || m.type === 'terrainReset' || m.type === 'terrainRefine') {
        const e = new Int16Array(m.elev);
        const mt = new Uint8Array(m.meta);
        const r = new Uint8Array(m.river);
        const dg = new Uint8Array(m.diag);
        if (m.type === 'terrainRefine' && m.width === 512) {
          onToast?.(`İnce hidroloji tamamlandı (${m.width}×${m.height})`);
        }
        if (dataKind === 'tectonic') {
          uploadData(e, mt, r, m.width, m.height, dg);
          tectonicData = { e, m: mt, r, d: dg, w: m.width, h: m.height, setup: WORLD.setup, vents: m.vents, params: WORLD.params, metrics: m.state?.metrics };
        }
        uploadAtmoTextures(m.atmoWidth, m.atmoHeight, m.atmo, m.wind);
        if (m.state) {
          emergentFx = m.state.fxEvents || [];
          Object.assign(simState, {
            myr: m.state.myr,
            dayOfYear: m.state.dayOfYear,
            hourOfDay: m.state.hourOfDay,
            metrics: m.state.metrics || simState.metrics
          });
          onSimUpdate({ ...simState });
        }
      } else if (m.type === 'speedSync') {
        simState.mode = m.mode;
        simState.mult = m.mult;
        onSimUpdate({ ...simState });
      }
    };
    if (initPayload) simWorker.postMessage(initPayload, [initPayload.elev, initPayload.meta, initPayload.river]);
  }

  // Yayın alanı ikili dosya sunmuyor: yoksa aynı verinin base64 .txt kopyasını oku.
  async function fetchBin(path) {
    const r = await fetch(path);
    if (r.ok) return r.arrayBuffer();
    const t = await fetch(path + '.b64.txt');
    if (!t.ok) throw new Error('veri yok: ' + path);
    const txt = (await t.text()).trim();
    if (Uint8Array.fromBase64) return Uint8Array.fromBase64(txt).buffer;
    const bin = atob(txt), out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out.buffer;
  }

  const DEFAULT_DATASET = 'g0'; // Utku kararı (2026-12-08): varsayılan v0.4/v0.5 coğrafyası; 'tectonic' menüden seçilir

  async function init() {
    starProg = createProgram(gl, STAR_VS, STAR_FS);
    terrainProg = createProgram(gl, TERRAIN_VS, TERRAIN_FS);
    waterProg = createProgram(gl, WATER_VS, WATER_FS);
    cloudProg = createProgram(gl, CLOUD_VS, CLOUD_FS);
    atmoProg = createProgram(gl, ATMO_VS, ATMO_FS);
    fxLineProg = createProgram(gl, FX_LINE_VS, FX_LINE_FS);
    fxQuadProg = createProgram(gl, FX_QUAD_VS, FX_QUAD_FS);
    solidProg = createProgram(gl, SOLID_VS, SOLID_FS);
    overlayProg = createProgram(gl, OVERLAY_VS, OVERLAY_FS);
    treeProg = createProgram(gl, TREE_VS, TREE_FS);
    treeVao = gl.createVertexArray();
    treeBuf = gl.createBuffer();
    gl.bindVertexArray(treeVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, treeBuf);
    gl.bufferData(gl.ARRAY_BUFFER, TREE_MAX * 16, gl.DYNAMIC_DRAW);
    const aInstLoc = gl.getAttribLocation(treeProg, 'aInst');
    gl.enableVertexAttribArray(aInstLoc);
    gl.vertexAttribPointer(aInstLoc, 4, gl.FLOAT, false, 16, 0);
    gl.vertexAttribDivisor(aInstLoc, 1);
    gl.bindVertexArray(null);

    emptyVao = gl.createVertexArray();
    terrainLo = buildUvGridMesh(terrainProg, isMobile ? 160 : 256, isMobile ? 80 : 128);
    terrainMid = buildUvGridMesh(terrainProg, isMobile ? 240 : 384, isMobile ? 120 : 192);
    terrainPatch = buildUvGridMesh(terrainProg, isMobile ? 144 : 256, isMobile ? 144 : 256);
    waterLo = buildUvGridMesh(waterProg, isMobile ? 128 : 192, isMobile ? 64 : 96);
    waterMid = buildUvGridMesh(waterProg, isMobile ? 160 : 256, isMobile ? 80 : 128);
    waterHi = buildUvGridMesh(waterProg, isMobile ? 256 : 512, isMobile ? 128 : 256);
    cloudMesh = buildUvGridMesh(cloudProg, isMobile ? 96 : 128, isMobile ? 48 : 64);
    initSolidAndOverlay();

    atmoTex = makeDynamicTex(128, 64);
    windTex = makeDynamicTex(128, 64);

    let g0Meta = null;
    try {
      if (DEFAULT_DATASET === 'g0') throw new Error('varsayılan: v0.4/v0.5 coğrafyası (G0)');
      const [tMetaRes, tElBuf, tMtBuf, tRvBuf, tDgBuf] = await Promise.all([
        fetch('./data/tectonic/world_tectonic.json'),
        fetchBinGz('./data/tectonic/elev.i16.gz'),
        fetchBinGz('./data/tectonic/meta.u8.gz'),
        fetchBinGz('./data/tectonic/river.u8.gz'),
        fetchBinGz('./data/tectonic/diag.u8.gz')
      ]);
      if (!tMetaRes.ok) throw new Error('world_tectonic.json yok');
      WORLD = await tMetaRes.json();
      gridW = WORLD.width; gridH = WORLD.height;
      elevArr = new Int16Array(tElBuf);
      metaArr = new Uint8Array(tMtBuf);
      riverArr = new Uint8Array(tRvBuf);
      diagArr = new Uint8Array(tDgBuf);
      dataKind = 'tectonic';
      if (WORLD.params?.myr !== undefined) simState.myr = WORLD.params.myr;
      if (WORLD.metrics) simState.metrics = { ...WORLD.metrics, activeSystems: 0 };
      if (WORLD.initialView) {
        viewState.targetLat = WORLD.initialView.lat * DEG2RAD;
        viewState.targetLon = WORLD.initialView.lon * DEG2RAD;
      }
      tectonicData = { e: elevArr, m: metaArr, r: riverArr, d: diagArr, w: gridW, h: gridH, setup: WORLD.setup, vents: WORLD.vents, params: WORLD.params, metrics: simState.metrics };
      // Geri dönüş ve ülke paleti için arka planda G0 meta yükle
      fetch('./data/world_meta.json').then((r) => r.ok ? r.json() : null).then((gm) => {
        if (!gm) return;
        g0Meta = gm;
        const cols = new Array(10).fill([0.1, 0.15, 0.22]);
        for (const c of gm.countries) { regionByCode[c.code] = c; cols[c.code] = hexToRgb01(c.color); }
        cols[8] = [0.46, 0.43, 0.37]; cols[9] = [0.85, 0.88, 0.91];
        cols.forEach((rgb, i) => { countryUniformVec[i*3] = rgb[0]; countryUniformVec[i*3+1] = rgb[1]; countryUniformVec[i*3+2] = rgb[2]; });
        if (!WORLD.countries || WORLD.countries.length === 0) WORLD.countries = gm.countries;
      }).catch(() => {});
    } catch {
      const [metaRes, elevBuf, mbinBuf, rivBuf] = await Promise.all([
        fetch('./data/world_meta.json'),
        fetchBin('./data/planet_elev.i16'),
        fetchBin('./data/planet_meta.u8'),
        fetchBin('./data/planet_river.u8')
      ]);
      WORLD = await metaRes.json();
      gridW = WORLD.width; gridH = WORLD.height;
      elevArr = new Int16Array(elevBuf);
      metaArr = new Uint8Array(mbinBuf);
      riverArr = new Uint8Array(rivBuf);
      diagArr = new Uint8Array(gridW * gridH * 4);
      dataKind = 'g0';
    }

    if (WORLD.countries?.length) {
      const cols = new Array(10).fill([0.1, 0.15, 0.22]);
      for (const c of WORLD.countries) { regionByCode[c.code] = c; cols[c.code] = hexToRgb01(c.color); }
      cols[8] = [0.46, 0.43, 0.37];
      cols[9] = [0.85, 0.88, 0.91];
      cols.forEach((rgb, i) => {
        countryUniformVec[i*3] = rgb[0]; countryUniformVec[i*3+1] = rgb[1]; countryUniformVec[i*3+2] = rgb[2];
      });
    }

    const W = gridW, H = gridH;
    const elevRgba = new Uint8Array(W * H * 4);
    for (let i = 0; i < W * H; i++) {
      const uval = Math.max(0, Math.min(65535, elevArr[i] + 32768));
      elevRgba[i*4] = (uval >> 8) & 255;
      elevRgba[i*4+1] = uval & 255;
      elevRgba[i*4+2] = 0;
      elevRgba[i*4+3] = 255;
    }

    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);

    elevTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, elevTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, W, H, 0, gl.RGBA, gl.UNSIGNED_BYTE, elevRgba);

    metaTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, metaTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, W, H, 0, gl.RGBA, gl.UNSIGNED_BYTE, metaArr);

    riverTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, riverTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, W, H, 0, gl.RED, gl.UNSIGNED_BYTE, riverArr);

    diagTex = makeDynamicTex(W, H, diagArr);

    // Mipmap + anizotropi: eğik bakışta bulanıklık/titreşim azalır
    for (const t of [metaTex, riverTex]) {
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
      gl.generateMipmap(gl.TEXTURE_2D);
      enableAnisotropy(gl, t);
    }

    // Detay dokuları (tamamen yerel, sıfır ağ): kaya/fırça/taç/kostik, vadi AO + kıyı rafı, hava atlası
    const landMask = new Uint8Array(W * H);
    for (let i = 0; i < W * H; i++) landMask[i] = elevArr[i] >= 0 ? 1 : 0;
    detailTex = buildDetailTexture(gl);
    topoAuxTex = buildTopoAuxTexture(gl, elevArr, landMask, W, H);
    fxAtlasTex = buildWeatherSpriteTexture(gl);

    if (dataKind === 'g0') g0Data = { e: elevArr, m: metaArr, r: riverArr };
    if (dataKind === 'tectonic') {
      startSimWorker({
        type: 'initBaked',
        width: W, height: H,
        elev: elevArr.buffer.slice(0),
        meta: metaArr.buffer.slice(0),
        river: riverArr.buffer.slice(0),
        setup: WORLD.setup,
        vents: WORLD.vents,
        params: WORLD.params,
        metrics: WORLD.metrics
      });
    }
    overlayDirty = true;
    requestAnimationFrame(render);
    return WORLD;
  }

  // Varsayılan veri G0'dır; tektonik veri yalnız kullanıcı Tektonik seçeneğini açtığında yüklenir
  let tectonicLoadPromise = null;
  function loadTectonicBackground() {
    if (tectonicData) return Promise.resolve(tectonicData);
    if (tectonicLoadPromise) return tectonicLoadPromise;
    tectonicLoadPromise = (async () => {
      try {
        const [tMetaRes, tElBuf, tMtBuf, tRvBuf, tDgBuf] = await Promise.all([
          fetch('./data/tectonic/world_tectonic.json'),
          fetchBinGz('./data/tectonic/elev.i16.gz'),
          fetchBinGz('./data/tectonic/meta.u8.gz'),
          fetchBinGz('./data/tectonic/river.u8.gz'),
          fetchBinGz('./data/tectonic/diag.u8.gz')
        ]);
        if (!tMetaRes.ok) return null;
        const tw = await tMetaRes.json();
        tectonicData = { e: new Int16Array(tElBuf), m: new Uint8Array(tMtBuf), r: new Uint8Array(tRvBuf), d: new Uint8Array(tDgBuf), w: tw.width, h: tw.height, setup: tw.setup, vents: tw.vents, params: tw.params, metrics: tw.metrics ? { ...tw.metrics, activeSystems: 0 } : undefined };
        return tectonicData;
      } catch (err) {
        console.warn('Tektonik veri yüklenemedi:', err.message);
        return null;
      } finally {
        tectonicLoadPromise = null;
      }
    })();
    return tectonicLoadPromise;
  }

  function uploadData(e, m, r, w = WORLD?.width || 2048, h = WORLD?.height || 1024, d = null) {
    gridW = w; gridH = h;
    if (WORLD) { WORLD.width = w; WORLD.height = h; }
    elevArr = e; metaArr = m; riverArr = r;
    if (d) diagArr = d;
    treeKey = '';
    const rgba = new Uint8Array(w * h * 4);
    for (let i = 0; i < w * h; i++) {
      const u = Math.max(0, Math.min(65535, e[i] + 32768));
      rgba[i*4] = (u >> 8) & 255; rgba[i*4+1] = u & 255; rgba[i*4+3] = 255;
    }
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.bindTexture(gl.TEXTURE_2D, elevTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, rgba);
    gl.bindTexture(gl.TEXTURE_2D, metaTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, m);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.bindTexture(gl.TEXTURE_2D, riverTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, w, h, 0, gl.RED, gl.UNSIGNED_BYTE, r);
    gl.generateMipmap(gl.TEXTURE_2D);
    if (d && diagTex) {
      gl.bindTexture(gl.TEXTURE_2D, diagTex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, d);
    }
    const land = new Uint8Array(w * h);
    for (let i = 0; i < w * h; i++) land[i] = e[i] >= 0 ? 1 : 0;
    gl.deleteTexture(topoAuxTex);
    topoAuxTex = buildTopoAuxTexture(gl, e, land, w, h);
    overlayDirty = true;
  }

  // Veri kümesi: 'tectonic' | 'g0' | 'g15'
  async function setDataset(kind) {
    if (!WORLD || kind === dataKind) return true;
    if (kind === 'tectonic') {
      if (!tectonicData) {
        onToast?.('Tektonik veri yükleniyor…');
        await loadTectonicBackground();
      }
      if (!tectonicData) return false;
      uploadData(tectonicData.e, tectonicData.m, tectonicData.r, tectonicData.w, tectonicData.h, tectonicData.d);
      dataKind = 'tectonic';
      if (!simWorker) {
        startSimWorker({
          type: 'initBaked',
          width: tectonicData.w, height: tectonicData.h,
          elev: tectonicData.e.buffer.slice(0),
          meta: tectonicData.m.buffer.slice(0),
          river: tectonicData.r.buffer.slice(0),
          setup: tectonicData.setup, vents: tectonicData.vents, params: tectonicData.params, metrics: tectonicData.metrics
        });
      }
      return true;
    }
    try {
      if (!g0Data) {
        const [metaRes, elevBuf, mbinBuf, rivBuf] = await Promise.all([
          fetch('./data/world_meta.json'),
          fetchBin('./data/planet_elev.i16'),
          fetchBin('./data/planet_meta.u8'),
          fetchBin('./data/planet_river.u8')
        ]);
        const gm = await metaRes.json();
        WORLD.countries = gm.countries;
        g0Data = { e: new Int16Array(elevBuf), m: new Uint8Array(mbinBuf), r: new Uint8Array(rivBuf) };
      }
      if (kind === 'g0') { uploadData(g0Data.e, g0Data.m, g0Data.r, 2048, 1024); dataKind = 'g0'; return true; }
      if (!g15Data) {
        const [er, rr, br] = await Promise.all([fetchBin('./data/sim/elev_sim.i16'), fetchBin('./data/sim/river_sim.u8'), fetchBin('./data/sim/biyom.u8')]);
        const e = new Int16Array(er);
        const r = new Uint8Array(rr);
        const bm = new Uint8Array(br);
        const n = 2048 * 1024;
        if (e.length !== n || r.length !== n || bm.length !== n) throw new Error('sim boyutu uyumsuz');
        const m = new Uint8Array(g0Data.m);
        const FOREST = [0, 0, 0, 200, 230, 20, 60, 0, 255];
        for (let i = 0; i < n; i++) {
          const b = bm[i];
          m[i*4+1] = FOREST[b] || 0;
          m[i*4+3] = b === 1 ? 255 : (b === 2 ? 70 : 0);
          m[i*4+2] = b === 7 ? 255 : 0;
        }
        g15Data = { e, m, r };
      }
      uploadData(g15Data.e, g15Data.m, g15Data.r, 2048, 1024);
      dataKind = 'g15';
      return true;
    } catch (err) {
      console.warn('Veri yüklenemedi:', err.message);
      return false;
    }
  }

  return {
    setDataset,
    async setFlowLayer(kind, on) {
      if (kind === 'wind') viewState.showWind = on; else viewState.showCurrent = on;
      if (!on) return true;
      try { await (kind === 'wind' ? flow.loadWind() : flow.loadCur()); return true; }
      catch (err) { console.warn('Akış verisi yüklenemedi:', err.message); if (kind === 'wind') viewState.showWind = false; else viewState.showCurrent = false; return false; }
    },
    setFlowMonth(m) { viewState.flowMonth = m; },
    getTreeCount: () => treeCount, getDataset: () => dataKind,
    getSimState: () => ({ ...simState }),
    setSimSpeed(mode, mult) {
      simState.mode = mode;
      simState.mult = mult;
      simWorker?.postMessage({ type: 'setSpeed', mode, mult });
      onSimUpdate({ ...simState });
    },
    toggleSimPause() {
      if (simState.mode === 'paused') {
        const prevM = simState._prevMode || 'weather';
        const prevX = simState._prevMult || 1;
        this.setSimSpeed(prevM, prevX);
      } else {
        simState._prevMode = simState.mode;
        simState._prevMult = simState.mult;
        this.setSimSpeed('paused', simState.mult);
      }
    },
    resetSupercontinent(cfg) {
      if (dataKind !== 'tectonic') { dataKind = 'tectonic'; }
      if (!simWorker) startSimWorker(null);
      simState.myr = 0;
      simWorker.postMessage({ type: 'resetSupercontinent', params: cfg });
      if (cfg?.autoStart !== false) this.setSimSpeed('geology', cfg?.startMult || 5);
    },
    refineTectonics() {
      simWorker?.postMessage({ type: 'refine' });
    },
    setSimParams(patch) {
      simWorker?.postMessage({ type: 'setParams', params: patch });
    },
    init,
    viewState,
    markOverlayDirty: () => { overlayDirty = true; },
    flatFitH,
    setProjection: (proj) => {
      viewState.projTarget = proj === 'flat' ? 1 : 0;
      if (proj === 'flat' && !flatFitted) { flatFitted = true; viewState.flatHalfH = flatFitH(); viewState.flatX = 0; viewState.flatY = 0; }
    },
    setMode: (m) => { viewState.mode = m; overlayDirty = true; },
    setRelief: (r) => { viewState.relief = r; overlayDirty = true; },
    setTool: (t) => { viewState.tool = t; canvas.classList.toggle('tool-place', t !== 'orbit'); },
    clearSection: () => { viewState.sectionA = null; viewState.sectionB = null; overlayDirty = true; },
    flyTo,
    flyToCountry,
    exportFlatPng
  };
}
