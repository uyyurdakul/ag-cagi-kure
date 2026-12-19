// node scripts/test_store.mjs  — store geri alma ve içe aktarma denetimi
import assert from 'node:assert/strict';
import { createStore } from '../public/src/store.js';

const s = createStore(() => {});
const a = s.addSettlement({ lat: 1, lon: 2, elevM: 10, countryId: 'umayri' });
const b = s.addSettlement({ lat: 3, lon: 4, elevM: 10, countryId: 'umayri' });

// sürükleme: çok hareket, tek geri alma adımı; son eklenen yerleşim silinmez
for (let i = 1; i <= 5; i++) s.updateItem(b.id, { lat: 3 + i, lon: 4 }, 'drag:b:1');
assert.equal(s.state.settlements.find((x) => x.id === b.id).lat, 8);
s.undo();
assert.equal(s.state.settlements.length, 2, 'undo after drag must not delete the last added item');
assert.equal(s.state.settlements.find((x) => x.id === b.id).lat, 3);

// yazma: bir ad düzenlemesi tek adım
s.select(a.id);
for (const n of ['K', 'Ka', 'Kam']) s.updateItem(a.id, { name: n }, `name:${a.id}`);
s.undo();
assert.notEqual(s.state.settlements.find((x) => x.id === a.id).name, 'Kam');
assert.equal(s.state.settlements.length, 2);

// içe aktarma: konumu geçersiz öğe atlanır
s.importJson(JSON.stringify({
  towers: [{ name: 'T', lat: 'x', lon: 1 }],
  settlements: [{ name: 'Ok', lat: 5, lon: 6 }, { name: 'Bad' }],
}));
assert.equal(s.state.towers.length, 0);
assert.deepEqual(s.state.settlements.map((x) => x.name), ['Ok']);

console.log('store test OK');
