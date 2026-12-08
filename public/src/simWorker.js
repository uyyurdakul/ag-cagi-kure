import { createPlanetSimCore, ATMO_W, ATMO_H } from './planetSimCore.js';

const core = createPlanetSimCore();
let speedMode = 'weather'; // 'paused' | 'weather' | 'geology'
let speedMult = 1;         // weather: 1 | 10 | 100 (saat/sn); geology: 1 | 5 | 15 (My/sn)
let timerId = null;
let lastTickMs = performance.now();
let geolAccMs = 0;

function sendAtmoFrame(atmoState) {
  const { atmoRgba, windRgba } = core.getBuffers();
  const aCopy = new Uint8Array(atmoRgba);
  const wCopy = new Uint8Array(windRgba);
  self.postMessage({
    type: 'atmoFrame',
    width: ATMO_W,
    height: ATMO_H,
    atmo: aCopy.buffer,
    wind: wCopy.buffer,
    state: atmoState
  }, [aCopy.buffer, wCopy.buffer]);
}

function sendTerrainFrame(terrain, atmoState, kind = 'geologyStep') {
  const eBuf = terrain.elev.buffer.slice(0);
  const mBuf = terrain.meta.buffer.slice(0);
  const rBuf = terrain.river.buffer.slice(0);
  const dBuf = terrain.diag.buffer.slice(0);
  const { atmoRgba, windRgba } = core.getBuffers();
  const aCopy = new Uint8Array(atmoRgba);
  const wCopy = new Uint8Array(windRgba);

  self.postMessage({
    type: kind,
    width: terrain.width,
    height: terrain.height,
    elev: eBuf,
    meta: mBuf,
    river: rBuf,
    diag: dBuf,
    vents: terrain.vents,
    atmoWidth: ATMO_W,
    atmoHeight: ATMO_H,
    atmo: aCopy.buffer,
    wind: wCopy.buffer,
    state: atmoState
  }, [eBuf, mBuf, rBuf, dBuf, aCopy.buffer, wCopy.buffer]);
}

function tick() {
  if (speedMode === 'paused') return;
  const now = performance.now();
  const dtSec = Math.min(0.15, Math.max(0.01, (now - lastTickMs) / 1000));
  lastTickMs = now;

  if (speedMode === 'geology') {
    geolAccMs += dtSec * 1000;
    const stepDt = dtSec;
    if (geolAccMs >= 260) {
      const elapsedSec = geolAccMs / 1000;
      geolAccMs = 0;
      const { terrain, atmoState } = core.stepGeology(speedMult * elapsedSec);
      sendTerrainFrame(terrain, atmoState, 'geologyStep');
      if (atmoState.myr >= 240) {
        speedMode = 'weather';
        speedMult = 1;
        self.postMessage({ type: 'speedSync', mode: speedMode, mult: speedMult });
      }
      return;
    }
    const atmoState = core.stepAtmosphere(stepDt * 3.0);
    sendAtmoFrame(atmoState);
  } else {
    // Gerçek zaman + hız kat sayısı (1x -> sakin 0.8 saat/sn görsel akış, 10x -> 6 sa/sn, 100x -> 48 sa/sn)
    const hoursPerSec = speedMult <= 1 ? 0.6 : (speedMult <= 10 ? 6.0 : 48.0);
    const atmoState = core.stepAtmosphere(dtSec * hoursPerSec);
    sendAtmoFrame(atmoState);
  }
}

function ensureLoop() {
  if (timerId !== null) clearInterval(timerId);
  timerId = setInterval(tick, 65);
  lastTickMs = performance.now();
}

self.onmessage = (e) => {
  const msg = e.data;
  if (!msg) return;
  if (msg.type === 'initBaked') {
    const atmoState = core.initFromBaked({
      width: msg.width,
      height: msg.height,
      elev: new Int16Array(msg.elev),
      meta: new Uint8Array(msg.meta),
      river: new Uint8Array(msg.river),
      setup: msg.setup,
      vents: msg.vents,
      params: msg.params,
      metrics: msg.metrics
    });
    sendAtmoFrame(atmoState);
    ensureLoop();
  } else if (msg.type === 'resetSupercontinent') {
    const { terrain, atmoState } = core.resetSupercontinent(msg.params || {});
    sendTerrainFrame(terrain, atmoState, 'terrainReset');
    ensureLoop();
  } else if (msg.type === 'refine') {
    const { terrain, atmoState } = core.refineHydrology();
    sendTerrainFrame(terrain, atmoState, 'terrainRefine');
  } else if (msg.type === 'setSpeed') {
    speedMode = msg.mode || 'weather';
    speedMult = msg.mult || 1;
    geolAccMs = 0;
    lastTickMs = performance.now();
  } else if (msg.type === 'setParams') {
    core.setParams(msg.params || {});
  }
};
