// RÜZGÂR / AKINTI akış katmanı: iklim2 verisinden (sim_ruzgar_akinti.py) akan parçacık izleri.
// Veri: ./data/iklim2/ (1024x512 eşdikdörtgen, satır0=90°K, sütun0=-180°). Yalnız G0/G1.5 veri kümelerinde anlamlıdır.
const W = 1024, H = 512, N = W * H;
const TRAIL = 7;                       // iz uzunluğu (nokta)
const WIND = { n: 5200, k: 90000, life: [2.2, 4.2] };
const CUR = { n: 3800, k: 2200000, life: [3.0, 6.0] };
const SAMPLE_DT = 0.1;                 // iz noktası aralığı (sn)
const COL_WIND = [0.99, 0.97, 0.90];
const COL_WARM = [1.0, 0.42, 0.26], COL_COLD = [0.30, 0.58, 1.0], COL_NEUT = [0.82, 0.90, 0.96];

async function bin(path) {
  const r = await fetch(path);
  if (!r.ok) throw new Error('veri yok: ' + path);
  return r.arrayBuffer();
}

function makeSet(count) {
  return {
    count,
    lat: new Float32Array(count), lon: new Float32Array(count),
    age: new Float32Array(count), life: new Float32Array(count),
    hist: new Float32Array(count * TRAIL * 3),  // lat, lon, r
    hn: new Uint8Array(count), acc: new Float32Array(count),
    seeded: false
  };
}

export function createFlow() {
  let wind = null, cur = null;                  // wind: {u:Float32Array[12], v}; cur: {u:[3], v:[3], cls:Int8Array[3]}
  let loading = { wind: null, cur: null };
  const sets = { wind: makeSet(WIND.n), cur: makeSet(CUR.n) };
  let buf = new Float32Array(0);
  const tmpPts = new Float32Array((TRAIL + 1) * 3);

  async function loadWind() {
    if (wind) return;
    if (!loading.wind) {
      loading.wind = (async () => {
        const [ub, vb] = await Promise.all([bin('./data/iklim2/ruzgar_u_aylik.i8'), bin('./data/iklim2/ruzgar_v_aylik.i8')]);
        const u8 = new Int8Array(ub), v8 = new Int8Array(vb);
        if (u8.length !== 12 * N) throw new Error('rüzgâr boyutu uyumsuz');
        const u = [], v = [];
        for (let m = 0; m < 12; m++) {
          const a = new Float32Array(N), b = new Float32Array(N);
          for (let i = 0; i < N; i++) { a[i] = u8[m * N + i] * 0.2; b[i] = v8[m * N + i] * 0.2; }
          u.push(a); v.push(b);
        }
        wind = { u, v };
      })();
    }
    return loading.wind;
  }

  async function loadCur() {
    if (cur) return;
    if (!loading.cur) {
      loading.cur = (async () => {
        const [ub, vb, cb] = await Promise.all([bin('./data/iklim2/akinti_u.i16'), bin('./data/iklim2/akinti_v.i16'), bin('./data/iklim2/akinti_sinif.i8')]);
        const u16 = new Int16Array(ub), v16 = new Int16Array(vb), c8 = new Int8Array(cb);
        if (u16.length !== 3 * N) throw new Error('akıntı boyutu uyumsuz');
        const u = [], v = [], cls = [];
        for (let k = 0; k < 3; k++) {
          const a = new Float32Array(N), b = new Float32Array(N);
          for (let i = 0; i < N; i++) { a[i] = u16[k * N + i] * 0.001; b[i] = v16[k * N + i] * 0.001; }
          u.push(a); v.push(b); cls.push(c8.subarray(k * N, (k + 1) * N));
        }
        cur = { u, v, cls };
      })();
    }
    return loading.cur;
  }

  // alan örnekleme (çift doğrusal, boylamda sarmal)
  function bil(f, lat, lon) {
    const y = (90 - lat) / 180 * H - 0.5;
    let x = (lon + 180) / 360 * W - 0.5;
    const y0 = Math.max(0, Math.min(H - 2, Math.floor(y))), fy = Math.max(0, Math.min(1, y - y0));
    x = ((x % W) + W) % W;
    const x0 = Math.floor(x), fx = x - x0, x1 = (x0 + 1) % W;
    const a = f[y0 * W + x0], b = f[y0 * W + x1], c = f[(y0 + 1) * W + x0], d = f[(y0 + 1) * W + x1];
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy;
  }
  const nearestCls = (f, lat, lon) => {
    const y = Math.max(0, Math.min(H - 1, Math.floor((90 - lat) / 180 * H)));
    const x = (((Math.floor((lon + 180) / 360 * W)) % W) + W) % W;
    return f[y * W + x];
  };

  // ay (0..12 sürekli, Ocak ortası 0,5): rüzgâr iki aylık, akıntı Ocak/Temmuz karışımı
  function windAt(month, lat, lon, out) {
    const t = month - 0.5;
    const m0 = ((Math.floor(t) % 12) + 12) % 12, m1 = (m0 + 1) % 12, f = t - Math.floor(t);
    out[0] = bil(wind.u[m0], lat, lon) * (1 - f) + bil(wind.u[m1], lat, lon) * f;
    out[1] = bil(wind.v[m0], lat, lon) * (1 - f) + bil(wind.v[m1], lat, lon) * f;
  }
  function curW(month) { return 0.5 + 0.5 * Math.cos((month - 0.5) / 12 * Math.PI * 2); } // 1: Ocak, 0: Temmuz
  function curAt(month, lat, lon, out) {
    const w = curW(month);
    out[0] = bil(cur.u[1], lat, lon) * w + bil(cur.u[2], lat, lon) * (1 - w);
    out[1] = bil(cur.v[1], lat, lon) * w + bil(cur.v[2], lat, lon) * (1 - w);
  }

  const tmp = [0, 0];
  function respawn(set, i, isCur, month, dr) {
    for (let tries = 0; tries < 24; tries++) {
      const lat = Math.asin(Math.random() * 2 - 1) * 180 / Math.PI;
      const lon = Math.random() * 360 - 180;
      if (isCur) {
        curAt(month, lat, lon, tmp);
        if (Math.hypot(tmp[0], tmp[1]) < 0.025) continue;
      }
      set.lat[i] = lat; set.lon[i] = lon;
      break;
    }
    set.age[i] = 0;
    set.life[i] = (isCur ? CUR.life : WIND.life)[0] + Math.random() * ((isCur ? CUR.life : WIND.life)[1] - (isCur ? CUR.life : WIND.life)[0]);
    set.hn[i] = 0; set.acc[i] = 0;
    pushHist(set, i, dr);
  }
  function pushHist(set, i, dr) {
    const b = i * TRAIL * 3;
    const n = set.hn[i];
    if (n >= TRAIL) { set.hist.copyWithin(b, b + 3, b + TRAIL * 3); }
    const k = Math.min(n, TRAIL - 1);
    set.hist[b + k * 3] = set.lat[i]; set.hist[b + k * 3 + 1] = set.lon[i]; set.hist[b + k * 3 + 2] = dr(set.lat[i], set.lon[i]);
    if (n < TRAIL) set.hn[i] = n + 1;
  }

  function step(set, isCur, month, dt, dr) {
    const cfg = isCur ? CUR : WIND;
    for (let i = 0; i < set.count; i++) {
      if (!set.seeded || set.age[i] >= set.life[i]) {
        respawn(set, i, isCur, month, dr);
        if (!set.seeded) set.age[i] = Math.random() * set.life[i] * 0.9;
        continue;
      }
      set.age[i] += dt;
      const lat = set.lat[i], lon = set.lon[i];
      if (isCur) curAt(month, lat, lon, tmp); else windAt(month, lat, lon, tmp);
      let u = tmp[0], v = tmp[1];
      let sp = Math.hypot(u, v);
      if (isCur) {
        if (sp < 0.02) { set.age[i] = set.life[i]; continue; } // kara/durgun: yeniden doğ
        const f = 0.3 / Math.sqrt(sp); u *= f; v *= f;       // görsel hız sqrt sıkıştırmalı
      } else if (sp < 0.2) { set.age[i] = set.life[i]; continue; }
      const dlat = v * cfg.k * dt / 111000;
      const cl = Math.max(0.12, Math.cos(lat * Math.PI / 180));
      const dlon = u * cfg.k * dt / (111000 * cl);
      let nl = lat + dlat, no = lon + dlon;
      if (nl > 88 || nl < -88) { set.age[i] = set.life[i]; continue; }
      if (no > 180) no -= 360; else if (no < -180) no += 360;
      set.lat[i] = nl; set.lon[i] = no;
      set.acc[i] += dt;
      if (set.acc[i] >= SAMPLE_DT) { set.acc[i] = 0; pushHist(set, i, dr); }
    }
    set.seeded = true;
  }

  // Vertex dizisi (sphere xyz, flat xyz, rgba = 10 float) üretir; dönüş: köşe sayısı
  function build(kinds, month, dt, deps) {
    const { latLonToSphere, flatYOf, dispRadiusAt } = deps;
    const dr = (la, lo) => Math.max(dispRadiusAt(la, lo), 1.0) + 0.004;
    const need = (kinds.wind ? WIND.n : 0) + (kinds.cur ? CUR.n : 0);
    const cap = need * TRAIL * 20;
    if (buf.length < cap) buf = new Float32Array(cap);
    let o = 0;
    const D2R = Math.PI / 180;
    for (const [kind, set, isCur] of [['wind', sets.wind, false], ['cur', sets.cur, true]]) {
      if (!kinds[kind]) continue;
      if (isCur ? !cur : !wind) continue;
      step(set, isCur, month, dt, dr);
      for (let i = 0; i < set.count; i++) {
        let n = set.hn[i];
        if (n < 1) continue;
        const b = i * TRAIL * 3;
        // baş: anlık konum (iz noktalarının sonuna eklenir)
        const hb = i * (TRAIL + 1) * 3;
        for (let q = 0; q < n * 3; q++) tmpPts[q] = set.hist[b + q];
        tmpPts[n * 3] = set.lat[i]; tmpPts[n * 3 + 1] = set.lon[i]; tmpPts[n * 3 + 2] = tmpPts[(n - 1) * 3 + 2];
        n += 1;
        const fadeLife = Math.sin(Math.PI * Math.min(1, set.age[i] / set.life[i]));
        let col = COL_WIND, base = 0.9;
        if (isCur) {
          const c = nearestCls(cur.cls[1], set.lat[i], set.lon[i]);
          col = c > 0 ? COL_WARM : (c < 0 ? COL_COLD : COL_NEUT);
          base = c === 0 ? 0.7 : 0.95;
        }
        for (let k = 0; k < n - 1; k++) {
          const la1 = tmpPts[k * 3], lo1 = tmpPts[k * 3 + 1], r1 = tmpPts[k * 3 + 2];
          const la2 = tmpPts[k * 3 + 3], lo2 = tmpPts[k * 3 + 4], r2 = tmpPts[k * 3 + 5];
          if (Math.abs(lo2 - lo1) > 180) continue;
          const t0 = (k + 1) / n, t1 = (k + 2) / n;          // kuyruk saydam, baş parlak
          const a0 = base * fadeLife * t0 * t0, a1 = base * fadeLife * t1 * t1;
          const s1 = latLonToSphere(la1, lo1, r1), s2 = latLonToSphere(la2, lo2, r2);
          buf[o++] = s1[0]; buf[o++] = s1[1]; buf[o++] = s1[2];
          buf[o++] = lo1 * D2R; buf[o++] = flatYOf(la1 * D2R); buf[o++] = (r1 - 1) * Math.PI;
          buf[o++] = col[0]; buf[o++] = col[1]; buf[o++] = col[2]; buf[o++] = a0;
          buf[o++] = s2[0]; buf[o++] = s2[1]; buf[o++] = s2[2];
          buf[o++] = lo2 * D2R; buf[o++] = flatYOf(la2 * D2R); buf[o++] = (r2 - 1) * Math.PI;
          buf[o++] = col[0]; buf[o++] = col[1]; buf[o++] = col[2]; buf[o++] = a1;
        }
      }
    }
    return { data: buf, floats: o, verts: o / 10 };
  }

  return { loadWind, loadCur, build, isReady: (k) => (k === 'wind' ? !!wind : !!cur), reset() { sets.wind.seeded = false; sets.cur.seeded = false; } };
}
