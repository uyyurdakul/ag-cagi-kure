// Düz harita: Miller silindirik izdüşümü, 4096x2160 (≈1,896:1) tuvale kutuplar kenarda olacak biçimde oranlı.
// x = boylam (rad); y = YMAX * miller(lat)/miller(90°). Tek sabit: FLAT_W/FLAT_H.
export const FLAT_W = 4096;
export const FLAT_H = 2160;
export const FLAT_YMAX = Math.PI * FLAT_H / FLAT_W;            // dünya birimi, yarı yükseklik (1,6566)
const MILLER = (phi) => 1.25 * Math.log(Math.tan(Math.PI / 4 + 0.4 * phi));
const M_POLE = MILLER(Math.PI / 2);                              // 2,3030
export const flatYOf = (latRad) => FLAT_YMAX * MILLER(latRad) / M_POLE;
export const latOfFlatY = (y) => (2 * Math.atan(Math.exp(y / FLAT_YMAX * M_POLE / 1.25)) - Math.PI / 2) / 0.8;
// Piksel (0..FLAT_W, 0..FLAT_H sürekli koordinat; ekvator y=FLAT_H/2, kutuplar 0 ve FLAT_H)
export const latToPxY = (latDeg) => FLAT_H / 2 - flatYOf(latDeg * Math.PI / 180) / FLAT_YMAX * (FLAT_H / 2);
export const lonToPxX = (lonDeg) => (lonDeg + 180) / 360 * FLAT_W;
// GLSL: shader'lar aynı sabiti kullanır
export const FLAT_GLSL = `
const float FLAT_YMAX = ${FLAT_YMAX.toFixed(8)};
const float MILLER_POLE = ${M_POLE.toFixed(8)};
float flatYOf(float lat) { return FLAT_YMAX * 1.25 * log(tan(0.78539816 + 0.4 * lat)) / MILLER_POLE; }
`;
