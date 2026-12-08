// Miller düz harita dönüşümü: elle hesaplanmış sabitlerle assert (node scripts/test_miller.mjs)
import assert from 'node:assert/strict';
import { FLAT_W, FLAT_H, FLAT_YMAX, latToPxY, lonToPxX, flatYOf, latOfFlatY } from '../public/src/flatProj.js';

const near = (a, b, eps = 1e-3) => assert.ok(Math.abs(a - b) < eps, `${a} != ${b}`);
assert.equal(FLAT_W, 4096); assert.equal(FLAT_H, 2160);
near(FLAT_W / FLAT_H, 1.8963, 1e-4);
near(FLAT_YMAX, 1.6566992509, 1e-9);            // π·2160/4096
near(latToPxY(0), 1080);                         // ekvator
near(latToPxY(90), 0); near(latToPxY(-90), 2160); // kutuplar: ilk satır üst kenarı, son satır alt kenarı
assert.equal(Math.min(FLAT_H - 1, Math.floor(latToPxY(-90))), 2159);
near(latToPxY(45), 684.8159512659827);           // elle: 1080·(1−M(45°)/M(90°)), M=1,25·ln tan(π/4+0,4φ)
near(latToPxY(-45), 2160 - 684.8159512659827);
near(latToPxY(60), 518.8411790053422);
near(lonToPxX(0), 2048); near(lonToPxX(-180), 0); near(lonToPxX(180), 4096);
for (const d of [-89, -60, -10, 0, 33, 77]) near(latOfFlatY(flatYOf(d * Math.PI / 180)) * 180 / Math.PI, d, 1e-9);
console.log('Miller testleri geçti');
