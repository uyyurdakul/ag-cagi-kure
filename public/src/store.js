const STORAGE_KEY = 'weavers_world_g0_v1';

export const TOWER_STATUS = {
  active: { label: 'Aktif', color: '#38a8b8' },
  unclaimed: { label: 'Sahipsiz', color: '#d49a3a' },
  broken: { label: 'Kırık', color: '#b84a42' }
};

export const SETTLEMENT_KIND = {
  capital: { label: 'Başkent', short: 'B' },
  city: { label: 'Şehir', short: 'Ş' },
  port: { label: 'Liman', short: 'L' },
  bastion: { label: 'Tabya', short: 'T' },
  mine: { label: 'Maden', short: 'M' }
};

export function createStore(onChange) {
  const state = {
    towers: [],
    settlements: [],
    selectedId: null,
    nextTowerSeq: 1,
    nextSettlementSeq: 1,
    history: []
  };
  let undoGroup = null; // aynı anahtarla gelen ardışık düzenlemeler (sürükleme, yazma) tek geri alma adımı


  function snapshot() {
    return JSON.stringify({
      towers: state.towers,
      settlements: state.settlements,
      nextTowerSeq: state.nextTowerSeq,
      nextSettlementSeq: state.nextSettlementSeq
    });
  }

  function pushUndo() {
    undoGroup = null;
    state.history.push(snapshot());
    if (state.history.length > 25) state.history.shift();
  }

  function save() {
    try {
      localStorage.setItem(STORAGE_KEY, snapshot());
    } catch {}
  }

  function emit(persist = true) {
    if (persist) save();
    onChange(state);
  }

  function load() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (!raw) return;
      const data = JSON.parse(raw);
      if (Array.isArray(data.towers)) state.towers = data.towers;
      if (Array.isArray(data.settlements)) state.settlements = data.settlements;
      if (Number.isFinite(data.nextTowerSeq)) state.nextTowerSeq = data.nextTowerSeq;
      if (Number.isFinite(data.nextSettlementSeq)) state.nextSettlementSeq = data.nextSettlementSeq;
    } catch {}
  }

  function addTower({ lat, lon, elevM, countryId, status }) {
    pushUndo();
    const id = `t_${Date.now().toString(36)}_${state.nextTowerSeq}`;
    const tower = {
      id,
      kind: 'tower',
      name: `Kule ${String(state.nextTowerSeq).padStart(2, '0')}`,
      country: countryId || 'unknown',
      lat: Number(lat.toFixed(4)),
      lon: Number(lon.toFixed(4)),
      elevM: Math.round(elevM),
      status: status || 'active',
      radiusKm: 320,
      notes: ''
    };
    state.nextTowerSeq += 1;
    state.towers.push(tower);
    state.selectedId = id;
    emit();
    return tower;
  }

  function addSettlement({ lat, lon, elevM, countryId, settlementType }) {
    pushUndo();
    const id = `s_${Date.now().toString(36)}_${state.nextSettlementSeq}`;
    const stType = settlementType || 'city';
    const typeLabel = SETTLEMENT_KIND[stType]?.label || 'Yerleşim';
    const item = {
      id,
      kind: 'settlement',
      name: `${typeLabel} ${String(state.nextSettlementSeq).padStart(2, '0')}`,
      country: countryId || 'unknown',
      lat: Number(lat.toFixed(4)),
      lon: Number(lon.toFixed(4)),
      elevM: Math.round(elevM),
      settlementType: stType,
      notes: ''
    };
    state.nextSettlementSeq += 1;
    state.settlements.push(item);
    state.selectedId = id;
    emit();
    return item;
  }

  function getSelected() {
    if (!state.selectedId) return null;
    return state.towers.find((t) => t.id === state.selectedId) ||
      state.settlements.find((s) => s.id === state.selectedId) ||
      null;
  }

  function select(id) {
    undoGroup = null;
    state.selectedId = id;
    emit(false);
  }

  function updateItem(id, patch, recordUndo = true) {
    const item = state.towers.find((t) => t.id === id) || state.settlements.find((s) => s.id === id);
    if (!item) return null;
    // recordUndo: true = yeni adım, false = adım yok, metin = grup anahtarı (anahtar değişince bir adım)
    if (typeof recordUndo === 'string') {
      if (recordUndo !== undoGroup) { pushUndo(); undoGroup = recordUndo; }
    } else if (recordUndo) pushUndo();
    Object.assign(item, patch);
    emit();
    return item;
  }

  function removeItem(id) {
    const tIdx = state.towers.findIndex((t) => t.id === id);
    const sIdx = state.settlements.findIndex((s) => s.id === id);
    if (tIdx === -1 && sIdx === -1) return false;
    pushUndo();
    if (tIdx !== -1) state.towers.splice(tIdx, 1);
    else state.settlements.splice(sIdx, 1);
    if (state.selectedId === id) state.selectedId = null;
    emit();
    return true;
  }

  function clearAll() {
    if (state.towers.length === 0 && state.settlements.length === 0) return;
    pushUndo();
    state.towers = [];
    state.settlements = [];
    state.selectedId = null;
    emit();
  }

  function undo() {
    if (state.history.length === 0) return false;
    try {
      const prev = JSON.parse(state.history.pop());
      state.towers = prev.towers || [];
      state.settlements = prev.settlements || [];
      state.nextTowerSeq = prev.nextTowerSeq || 1;
      state.nextSettlementSeq = prev.nextSettlementSeq || 1;
      if (state.selectedId && !getSelected()) state.selectedId = null;
      emit();
      return true;
    } catch {
      return false;
    }
  }

  function exportJson(radiusKm = 6371) {
    return JSON.stringify({
      schema: 'weavers-geo-v1',
      planetRadiusKm: radiusKm,
      exportedAt: new Date().toISOString(),
      towers: state.towers.map((t) => ({
        id: t.id,
        name: t.name,
        country: t.country,
        lat: t.lat,
        lon: t.lon,
        elevM: t.elevM,
        status: t.status,
        radiusKm: t.radiusKm,
        notes: t.notes
      })),
      settlements: state.settlements.map((s) => ({
        id: s.id,
        name: s.name,
        country: s.country,
        lat: s.lat,
        lon: s.lon,
        elevM: s.elevM,
        type: s.settlementType,
        notes: s.notes
      }))
    }, null, 2);
  }

  function importJson(text) {
    const parsed = JSON.parse(text);
    if (!parsed || !Array.isArray(parsed.towers) || !Array.isArray(parsed.settlements)) {
      throw new Error('Geçersiz JSON şeması');
    }
    const okPos = (p) => p && Number.isFinite(Number(p.lat)) && Number.isFinite(Number(p.lon));
    pushUndo();
    state.towers = parsed.towers.filter(okPos).map((t, i) => ({
      id: t.id || `t_imp_${i + 1}`,
      kind: 'tower',
      name: String(t.name || `Kule ${i + 1}`),
      country: String(t.country || 'unknown'),
      lat: Number(t.lat),
      lon: Number(t.lon),
      elevM: Math.round(Number(t.elevM) || 0),
      status: TOWER_STATUS[t.status] ? t.status : 'active',
      radiusKm: Number.isFinite(Number(t.radiusKm)) ? Number(t.radiusKm) : 320,
      notes: String(t.notes || '')
    }));
    state.settlements = parsed.settlements.filter(okPos).map((s, i) => {
      const st = s.type || s.settlementType || 'city';
      return {
        id: s.id || `s_imp_${i + 1}`,
        kind: 'settlement',
        name: String(s.name || `Yerleşim ${i + 1}`),
        country: String(s.country || 'unknown'),
        lat: Number(s.lat),
        lon: Number(s.lon),
        elevM: Math.round(Number(s.elevM) || 0),
        settlementType: SETTLEMENT_KIND[st] ? st : 'city',
        notes: String(s.notes || '')
      };
    });
    state.nextTowerSeq = state.towers.length + 1;
    state.nextSettlementSeq = state.settlements.length + 1;
    state.selectedId = null;
    emit();
  }

  function getCountryStats(countryId) {
    const towers = state.towers.filter((t) => t.country === countryId);
    const active = towers.filter((t) => t.status === 'active').length;
    const settlements = state.settlements.filter((s) => s.country === countryId).length;
    return { totalTowers: towers.length, activeTowers: active, settlements };
  }

  load();
  return {
    state,
    addTower,
    addSettlement,
    getSelected,
    select,
    updateItem,
    removeItem,
    clearAll,
    undo,
    exportJson,
    importJson,
    getCountryStats
  };
}
