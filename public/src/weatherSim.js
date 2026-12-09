export const MAX_EVENTS = 8;

const DEG2RAD = Math.PI / 180;

export const EVENT_TYPES = {
  rain:      { code: 1, label: 'SAĞANAK YAĞMUR',   color: '#6ec8e8', zoomDist: 1.48 },
  storm:     { code: 2, label: 'ŞİMŞEKLİ FIRTINA', color: '#f5d061', zoomDist: 1.45 },
  cyclone:   { code: 3, label: 'KASIRGA',          color: '#7de2d1', zoomDist: 1.56 },
  volcano:   { code: 4, label: 'VOLKAN PATLAMASI', color: '#ff6b35', zoomDist: 1.38 },
  sandstorm: { code: 5, label: 'KUM FIRTINASI',    color: '#e8a855', zoomDist: 1.50 },
  blizzard:  { code: 6, label: 'KAR FIRTINASI',    color: '#d8f0ff', zoomDist: 1.50 }
};

const TAMUK_CONES = [
  { lat: 35.2, lon: 51.8, hint: 'Tamuk Kuzey Konisi' },
  { lat: 28.1, lon: 54.6, hint: 'Tamuk Merkez Kaldera' },
  { lat: 19.4, lon: 56.2, hint: 'Tamuk Güney Konisi' }
];

const SPAWN_POOLS = {
  rain: [
    { lat: 19.0, lon: -34.0, dLat: 0.08, dLon: 0.34, hint: 'Alazken Kıyıları' },
    { lat: 2.0,  lon: 24.0,  dLat: -0.06, dLon: 0.30, hint: 'Umayri Deltası' },
    { lat: 44.0, lon: 2.0,   dLat: 0.07, dLon: 0.38, hint: 'Edilva Havzası' },
    { lat: 26.0, lon: 11.0,  dLat: -0.05, dLon: 0.32, hint: 'Burkudor Vadisi' }
  ],
  storm: [
    { lat: 24.0, lon: -18.0, dLat: 0.10, dLon: 0.42, hint: 'İç Deniz Geçidi' },
    { lat: 31.0, lon: 8.0,   dLat: -0.09, dLon: 0.36, hint: 'Burkudor Sırtları' },
    { lat: 13.0, lon: -37.0, dLat: 0.12, dLon: 0.38, hint: 'Alazken Açıkları' },
    { lat: 39.0, lon: 26.0,  dLat: -0.08, dLon: 0.40, hint: 'Doğu Denizi' }
  ],
  cyclone: [
    { lat: 14.0, lon: -8.0,  dLat: 0.12, dLon: 0.24, hint: 'Merkez İç Deniz' },
    { lat: -22.0, lon: -24.0, dLat: -0.10, dLon: 0.28, hint: 'Güneybatı Okyanusu' },
    { lat: 8.0, lon: 39.0,   dLat: 0.09, dLon: 0.22, hint: 'Tamuk Batı Denizi' },
    { lat: -36.0, lon: 120.0, dLat: 0.08, dLon: 0.32, hint: 'Dış Güney Okyanusu' }
  ],
  sandstorm: [
    { lat: -4.0, lon: -5.0,  dLat: 0.06, dLon: 0.42, hint: 'Kumi Büyük Çölü' },
    { lat: -9.0, lon: 2.0,   dLat: 0.08, dLon: -0.36, hint: 'Kumi Güney Kumulları' },
    { lat: 2.0,  lon: -10.0, dLat: -0.06, dLon: 0.46, hint: 'Kumi Batı Eşiği' }
  ],
  blizzard: [
    { lat: 57.0, lon: -4.0,  dLat: -0.05, dLon: 0.40, hint: 'K1 Kuzey Yaylası' },
    { lat: 63.0, lon: -12.0, dLat: -0.07, dLon: 0.44, hint: 'Kuzey Fiyortları' },
    { lat: 53.0, lon: 7.0,   dLat: 0.06, dLon: 0.34, hint: 'Edilva–K1 Boğazı' }
  ]
};

const ROTATION_TYPES = ['rain', 'storm', 'cyclone', 'volcano', 'sandstorm', 'blizzard'];

function randRange(a, b) {
  return a + Math.random() * (b - a);
}

function pick(arr) {
  return arr[Math.floor(Math.random() * arr.length)];
}

export function createWeatherSim() {
  let nextId = 1;
  const events = [];

  function spawnEvent(typeKey, initialProgress = 0) {
    const meta = EVENT_TYPES[typeKey] || EVENT_TYPES.rain;
    let lat, lon, dLat, dLon, radiusRad, duration, regionHint;

    if (typeKey === 'volcano') {
      const cone = pick(TAMUK_CONES);
      lat = cone.lat + randRange(-0.4, 0.4);
      lon = cone.lon + randRange(-0.4, 0.4);
      dLat = 0;
      dLon = 0;
      radiusRad = randRange(0.082, 0.112);
      duration = randRange(42, 68);
      regionHint = cone.hint;
    } else {
      const seed = pick(SPAWN_POOLS[typeKey] || SPAWN_POOLS.rain);
      lat = seed.lat + randRange(-2.5, 2.5);
      lon = seed.lon + randRange(-3.5, 3.5);
      dLat = seed.dLat + randRange(-0.04, 0.04);
      dLon = seed.dLon + randRange(-0.06, 0.06);
      radiusRad = typeKey === 'cyclone'
        ? randRange(0.165, 0.225)
        : randRange(0.125, 0.185);
      duration = typeKey === 'cyclone' ? randRange(52, 78) : randRange(34, 58);
      regionHint = seed.hint;
    }

    return {
      id: nextId++,
      type: typeKey,
      typeCode: meta.code,
      label: meta.label,
      color: meta.color,
      zoomDist: meta.zoomDist,
      regionHint,
      lat,
      lon,
      dLat,
      dLon,
      radiusRad,
      duration,
      age: duration * initialProgress,
      intensity: 0.0,
      flash: 0.0,
      nextFlashAt: randRange(1.0, 3.2),
      phase: Math.random() * Math.PI * 2
    };
  }

  // Açılış anında 6 farklı bölgede canlı hava olayı & afet hazır doğar
  const initialSeeds = [
    ['volcano',   0.30],
    ['cyclone',   0.25],
    ['storm',     0.20],
    ['rain',      0.35],
    ['sandstorm', 0.28],
    ['blizzard',  0.22]
  ];
  for (const [k, p] of initialSeeds) {
    events.push(spawnEvent(k, p));
  }

  function computeIntensity(ev) {
    const p = ev.age / Math.max(ev.duration, 1);
    const fadeIn = Math.min(1, p / 0.12);
    const fadeOut = Math.min(1, Math.max(0, (1 - p) / 0.18));
    return fadeIn * fadeOut;
  }

  // İlk frame'de intensity hazır olsun
  for (const ev of events) ev.intensity = computeIntensity(ev);

  function update(dtSec, timeSec) {
    const dt = Math.max(0, Math.min(0.1, dtSec));
    for (let i = 0; i < events.length; i++) {
      const ev = events[i];
      ev.age += dt;
      ev.phase = (ev.phase + dt * (ev.type === 'cyclone' ? 1.8 : 1.1)) % (Math.PI * 200);

      if (ev.type !== 'volcano') {
        ev.lat += ev.dLat * dt;
        ev.lon += ev.dLon * dt;
        if (ev.lat > 72) { ev.lat = 72; ev.dLat = -Math.abs(ev.dLat); }
        if (ev.lat < -64) { ev.lat = -64; ev.dLat = Math.abs(ev.dLat); }
        if (ev.lon > 180) ev.lon -= 360;
        if (ev.lon < -180) ev.lon += 360;
      }

      if (ev.type === 'storm' || ev.type === 'cyclone') {
        ev.nextFlashAt -= dt;
        if (ev.nextFlashAt <= 0) {
          ev.flash = 1.0;
          ev.nextFlashAt = randRange(1.4, 3.8);
        } else {
          ev.flash = Math.max(0, ev.flash - dt * 3.4);
        }
      } else if (ev.type === 'volcano') {
        ev.flash = 0.5 + 0.5 * Math.sin(timeSec * 3.6 + ev.id);
      } else {
        ev.flash = 0;
      }

      ev.intensity = computeIntensity(ev);

      if (ev.age >= ev.duration) {
        const idx = ROTATION_TYPES.indexOf(ev.type);
        const nextType = Math.random() < 0.65 ? ev.type : ROTATION_TYPES[(idx + 1 + Math.floor(Math.random() * 5)) % ROTATION_TYPES.length];
        events[i] = spawnEvent(nextType, 0);
        events[i].intensity = 0.05;
      }
    }
  }

  function packUniforms(posRadArr, dataArr) {
    posRadArr.fill(0);
    dataArr.fill(0);
    const count = Math.min(MAX_EVENTS, events.length);
    for (let i = 0; i < count; i++) {
      const ev = events[i];
      const la = ev.lat * DEG2RAD;
      const lo = ev.lon * DEG2RAD;
      const cl = Math.cos(la);
      const b = i * 4;
      posRadArr[b] = cl * Math.sin(lo);
      posRadArr[b + 1] = Math.sin(la);
      posRadArr[b + 2] = cl * Math.cos(lo);
      posRadArr[b + 3] = ev.radiusRad;

      dataArr[b] = ev.typeCode;
      dataArr[b + 1] = ev.intensity;
      dataArr[b + 2] = ev.flash;
      dataArr[b + 3] = ev.phase;
    }
  }

  return {
    update,
    packUniforms,
    getEvents: () => events
  };
}
