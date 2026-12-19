import { createStore, TOWER_STATUS, SETTLEMENT_KIND } from './store.js';
import { createGlobeViewer } from './globeViewer.js';

const $ = (id) => document.getElementById(id);

function showToast(msg) {
  const el = $('toast');
  if (!el) return;
  el.textContent = msg;
  el.classList.add('show');
  clearTimeout(el._t);
  el._t = setTimeout(() => el.classList.remove('show'), 2100);
}

function getSystemPreference() {
  return window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}

function getEffectiveScheme() {
  let stored = null;
  try { stored = localStorage.getItem('color-scheme'); } catch {}
  return (stored === 'light' || stored === 'dark') ? stored : 'dark';
}

function applyMetaScheme(scheme) {
  const meta = document.querySelector('meta[name="color-scheme"]');
  if (meta) meta.content = scheme;
}

let WORLD = null;
let viewer = null;

const store = createStore(() => {
  refreshLists();
  refreshInspector();
  if (viewer) viewer.markOverlayDirty();
});

const TOOL_HINTS = {
  orbit: 'Gezinme kipi: pini seçmek için tıkla, yerini değiştirmek için sürükle.',
  tower: 'Kule kipi: arazi üzerinde istediğin noktaya tıklayarak kule ekle.',
  settlement: 'Yerleşim kipi: arazi üzerinde tıklayarak yerleşim noktası ekle.',
  section: 'Kesit kipi: küre/harita üzerinde A ve B noktalarına tıkla.'
};

function setActiveTool(tool) {
  if (!viewer) return;
  viewer.setTool(tool);
  document.querySelectorAll('.tool-btn').forEach((b) => b.classList.toggle('active', b.dataset.tool === tool));
  $('rail-btn-kule').classList.toggle('mode-armed', tool === 'tower');
  $('rail-btn-yerlesim').classList.toggle('mode-armed', tool === 'settlement');
  const armT = $('btn-arm-tower');
  if (armT) armT.textContent = tool === 'tower' ? 'Kule Koymayı Bitir (Esc)' : 'Haritaya Kule Koy';
  const armS = $('btn-arm-settlement');
  if (armS) armS.textContent = tool === 'settlement' ? 'Yerleşim Koymayı Bitir (Esc)' : 'Haritaya Yerleşim Koy';
  $('tool-hint').textContent = TOOL_HINTS[tool] || '';
}

function bindPopovers() {
  const btns = [...document.querySelectorAll('[data-pop]')];
  const pops = [...document.querySelectorAll('[data-popover]')];
  const toolsWrap = $('nav-tools-wrap');
  const toggleTools = $('btn-toggle-tools');

  const closeAll = () => {
    btns.forEach((b) => { b.classList.remove('active'); b.setAttribute('aria-expanded', 'false'); });
    pops.forEach((p) => {
      p.classList.add('hidden');
      p.style.setProperty('--shift-x', '0px');
    });
  };

  btns.forEach((b) => {
    b.addEventListener('click', (e) => {
      e.stopPropagation();
      const key = b.dataset.pop;
      const wasOpen = b.classList.contains('active');
      closeAll();
      if (!wasOpen) {
        if (key !== 'view' && toolsWrap?.classList.contains('tools-collapsed')) {
          toolsWrap.classList.remove('tools-collapsed');
          toggleTools?.setAttribute('aria-expanded', 'true');
        }
        b.classList.add('active');
        b.setAttribute('aria-expanded', 'true');
        const p = pops.find((x) => x.dataset.popover === key);
        if (p) {
          p.style.setProperty('--shift-x', '0px');
          p.classList.remove('hidden');
          const r = p.getBoundingClientRect();
          let shift = 0;
          if (r.left < 12) shift = 12 - r.left;
          else if (r.right > window.innerWidth - 12) shift = (window.innerWidth - 12) - r.right;
          if (shift !== 0) p.style.setProperty('--shift-x', `${Math.round(shift)}px`);
        }
      }
    });
  });

  if (toolsWrap && toggleTools) {
    toggleTools.addEventListener('click', (e) => {
      e.stopPropagation();
      const willCollapse = !toolsWrap.classList.contains('tools-collapsed');
      if (willCollapse) closeAll();
      toolsWrap.classList.toggle('tools-collapsed', willCollapse);
      toggleTools.setAttribute('aria-expanded', String(!willCollapse));
    });
  }

  window.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      closeAll();
      setActiveTool('orbit');
    }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z' && !['INPUT', 'TEXTAREA'].includes(document.activeElement?.tagName)) {
      e.preventDefault();
      if (store.undo()) showToast('Son işlem geri alındı');
    }
  });
  document.addEventListener('click', (e) => {
    if (!e.target.closest('.top-nav')) closeAll();
  });
  return closeAll;
}

const closePopovers = bindPopovers();

function refreshLists() {
  const { towers, settlements, selectedId } = store.state;
  $('hdr-tower-count').textContent = String(towers.length);
  $('hdr-sett-count').textContent = String(settlements.length);
  $('lbl-tower-n').textContent = String(towers.length);
  $('lbl-sett-n').textContent = String(settlements.length);

  // Ülkeler listesi
  if (WORLD) {
    const cl = $('country-list');
    cl.innerHTML = '';
    if (viewer?.getDataset?.() === 'tectonic' || !(WORLD.countries || []).length) {
      const p = document.createElement('p');
      p.className = 'tool-hint';
      p.textContent = 'Saf tektonik mod etkin — ana kütleden yeni kıtalar ve iklim netleşince ülkeleri bu dünyaya yerleştireceğiz.';
      cl.appendChild(p);
    } else {
      for (const c of WORLD.countries) {
        const st = store.getCountryStats(c.id);
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'country-row';
        btn.innerHTML = `
          <div class="country-row-main">
            <span class="country-swatch" style="background:${c.color}"></span>
            <div>
              <div class="country-name">${c.name}</div>
              <div class="country-sub">${c.energy}</div>
            </div>
          </div>
          <div class="country-counts mono">${st.totalTowers}/${c.targetInstalled} · ${st.settlements} y.</div>
        `;
        btn.addEventListener('click', () => {
          viewer.flyToCountry(c.id);
        });
        cl.appendChild(btn);
      }
    }
  }

  // Kule listesi
  const tl = $('tower-list');
  tl.innerHTML = '';
  if (towers.length === 0) {
    tl.innerHTML = '<div class="item-empty">Henüz kule yok. Yukarıdan durum seçip haritaya tıkla.</div>';
  } else {
    for (const t of towers) {
      const row = document.createElement('button');
      row.type = 'button';
      row.className = `item-row${t.id === selectedId ? ' selected' : ''}`;
      const col = TOWER_STATUS[t.status]?.color || '#38a8b8';
      const cName = WORLD?.countries.find((x) => x.id === t.country)?.name || t.country;
      row.innerHTML = `
        <span class="country-row-main">
          <span class="status-dot" style="background:${col}"></span>
          <span class="country-name">${escapeHtml(t.name)}</span>
        </span>
        <span class="country-counts mono">${escapeHtml(cName)}</span>
      `;
      row.addEventListener('click', () => {
        store.select(t.id);
        refreshInspector();
        viewer.flyTo(t.lat, t.lon, 1.75);
      });
      tl.appendChild(row);
    }
  }

  // Yerleşim listesi
  const sl = $('settlement-list');
  sl.innerHTML = '';
  if (settlements.length === 0) {
    sl.innerHTML = '<div class="item-empty">Henüz yerleşim yok. Tür seçip haritaya tıkla.</div>';
  } else {
    for (const s of settlements) {
      const row = document.createElement('button');
      row.type = 'button';
      row.className = `item-row${s.id === selectedId ? ' selected' : ''}`;
      const stLbl = SETTLEMENT_KIND[s.settlementType]?.label || 'Yerleşim';
      const cName = WORLD?.countries.find((x) => x.id === s.country)?.name || s.country;
      row.innerHTML = `
        <span class="country-row-main">
          <span class="pin-glyph-settlement">${SETTLEMENT_KIND[s.settlementType]?.short || 'Y'}</span>
          <span class="country-name">${escapeHtml(s.name)}</span>
        </span>
        <span class="country-counts mono">${stLbl} · ${escapeHtml(cName)}</span>
      `;
      row.addEventListener('click', () => {
        store.select(s.id);
        refreshInspector();
        viewer.flyTo(s.lat, s.lon, 1.75);
      });
      sl.appendChild(row);
    }
  }
}

function populateCountrySelect() {
  const sel = $('insp-country');
  sel.innerHTML = '';
  if (WORLD) {
    for (const c of WORLD.countries) {
      const opt = document.createElement('option');
      opt.value = c.id;
      opt.textContent = c.name;
      sel.appendChild(opt);
    }
  }
  for (const [val, label] of [['unknown', 'Bilinmeyen Topraklar'], ['polar', 'Kutup']]) {
    const opt = document.createElement('option');
    opt.value = val;
    opt.textContent = label;
    sel.appendChild(opt);
  }
}

function refreshInspector() {
  const item = store.getSelected();
  const card = $('inspector-card');
  if (!item) {
    card.classList.add('hidden');
    return;
  }
  card.classList.remove('hidden');
  $('insp-type').textContent = item.kind === 'tower' ? 'VERİCİ KULESİ' : 'YERLEŞİM';
  $('insp-name').value = item.name;
  const latStr = `${Math.abs(item.lat).toFixed(2)}° ${item.lat >= 0 ? 'K' : 'G'}`;
  const lonStr = `${Math.abs(item.lon).toFixed(2)}° ${item.lon >= 0 ? 'D' : 'B'}`;
  $('insp-coords').textContent = `${latStr} · ${lonStr} · ${item.elevM} m`;
  $('insp-country').value = item.country;

  const sub = $('insp-subtype');
  sub.innerHTML = '';
  if (item.kind === 'tower') {
    for (const [k, v] of Object.entries(TOWER_STATUS)) {
      const o = document.createElement('option');
      o.value = k; o.textContent = v.label;
      sub.appendChild(o);
    }
    sub.value = item.status;
    $('insp-radius-wrap').classList.remove('hidden');
    $('rng-insp-radius').value = String(item.radiusKm || 0);
    $('val-insp-radius').textContent = `${item.radiusKm || 0} km`;
  } else {
    for (const [k, v] of Object.entries(SETTLEMENT_KIND)) {
      const o = document.createElement('option');
      o.value = k; o.textContent = v.label;
      sub.appendChild(o);
    }
    sub.value = item.settlementType;
    $('insp-radius-wrap').classList.add('hidden');
  }
  $('insp-notes').value = item.notes || '';
}

function updateLegend(mode) {
  const leg = $('hud-legend');
  const title = $('legend-title');
  const body = $('legend-body');
  if (mode === 0) {
    leg.classList.add('hidden');
    return;
  }
  leg.classList.remove('hidden');
  if (mode === 1) {
    title.textContent = 'Kot (m)';
    body.innerHTML = `
      <span class="legend-chip"><span class="legend-swatch" style="background:#0f1a38"></span>-8000</span>
      <span class="legend-chip"><span class="legend-swatch" style="background:#4794a6"></span>0</span>
      <span class="legend-chip"><span class="legend-swatch" style="background:#b09e61"></span>1500</span>
      <span class="legend-chip"><span class="legend-swatch" style="background:#ebebef"></span>4000+</span>
    `;
  } else if (mode === 2) {
    title.textContent = 'Eğim (°)';
    body.innerHTML = `
      <span class="legend-chip"><span class="legend-swatch" style="background:#408c6b"></span>0–6°</span>
      <span class="legend-chip"><span class="legend-swatch" style="background:#d4a140"></span>6–15°</span>
      <span class="legend-chip"><span class="legend-swatch" style="background:#c24038"></span>22°+</span>
    `;
  } else if (mode === 3) {
    if (viewer?.getDataset?.() === 'tectonic') {
      title.textContent = 'Tektonik';
      body.innerHTML = `
        <span class="legend-chip"><span class="legend-swatch" style="background:#f2a338"></span>Ayrılma / Sırt</span>
        <span class="legend-chip"><span class="legend-swatch" style="background:#e03857"></span>Dalma / Çarpışma</span>
        <span class="legend-chip"><span class="legend-swatch" style="background:#ff732e"></span>Volkanik Yay</span>
      `;
    } else {
      title.textContent = 'Ülkeler';
      body.innerHTML = (WORLD?.countries || []).map((c) =>
        `<span class="legend-chip"><span class="legend-swatch" style="background:${c.color}"></span>${c.name}</span>`
      ).join('');
    }
  } else {
    title.textContent = 'İklim · Yağış & SST';
    body.innerHTML = `
      <span class="legend-chip"><span class="legend-swatch" style="background:#dbb370"></span>Kurak</span>
      <span class="legend-chip"><span class="legend-swatch" style="background:#adc05c"></span>Step</span>
      <span class="legend-chip"><span class="legend-swatch" style="background:#3d9e57"></span>Orman</span>
      <span class="legend-chip"><span class="legend-swatch" style="background:#147a94"></span>Muson</span>
      <span class="legend-chip"><span class="legend-swatch" style="background:#d6e8f5"></span>Kar/Buz</span>
    `;
  }
}

function renderSectionSvg(data) {
  const drawer = $('section-drawer');
  if (!data) {
    drawer.classList.add('hidden');
    return;
  }
  drawer.classList.remove('hidden');
  $('sec-metrics').textContent = `${data.distKm.toFixed(0)} km · min ${Math.round(data.minE)} m · maks ${Math.round(data.maxE)} m`;

  const svg = $('sec-svg');
  const W = 500, H = 112, padL = 42, padR = 12, padT = 10, padB = 18;
  const lo = Math.min(data.minE, 0);
  const hi = Math.max(data.maxE, 250);
  const span = Math.max(200, hi - lo);
  const xOf = (t) => padL + t * (W - padL - padR);
  const yOf = (e) => padT + (1 - (e - lo) / span) * (H - padT - padB);

  const pts = data.samples.map((s) => `${xOf(s.t).toFixed(1)},${yOf(s.elevM).toFixed(1)}`).join(' ');
  const y0 = yOf(0).toFixed(1);
  const poly = `${padL},${yOf(lo).toFixed(1)} ${pts} ${W - padR},${yOf(lo).toFixed(1)}`;

  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.innerHTML = `
    <line x1="${padL}" y1="${y0}" x2="${W - padR}" y2="${y0}" stroke="var(--accent)" stroke-dasharray="3 3" stroke-width="1" opacity="0.7" />
    <polygon points="${poly}" fill="var(--accent)" opacity="0.16" />
    <polyline points="${pts}" fill="none" stroke="var(--accent)" stroke-width="1.8" />
    <text x="${padL - 4}" y="${padT + 8}" text-anchor="end" font-size="9" fill="var(--muted)" class="mono">${Math.round(hi)}m</text>
    <text x="${padL - 4}" y="${Number(y0) + 3}" text-anchor="end" font-size="9" fill="var(--accent)" class="mono">0m</text>
    <text x="${padL}" y="${H - 4}" text-anchor="start" font-size="9" fill="var(--muted)" class="mono">A</text>
    <text x="${W - padR}" y="${H - 4}" text-anchor="end" font-size="9" fill="var(--muted)" class="mono">B (${data.distKm.toFixed(0)} km)</text>
  `;
}

function escapeHtml(s) {
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

async function boot() {
  applyMetaScheme(getEffectiveScheme());

  viewer = createGlobeViewer({
    canvas: $('gl-canvas'),
    pinOverlay: $('pin-overlay'),
    store,
    onCursor: (d) => {
      if (!d) {
        $('hud-latlon').textContent = '—';
        $('hud-elev').textContent = '—';
        $('hud-slope').textContent = '—';
        $('hud-region').textContent = 'Uzay';
        return;
      }
      const latS = `${Math.abs(d.lat).toFixed(2)}°${d.lat >= 0 ? 'K' : 'G'}`;
      const lonS = `${Math.abs(d.lon).toFixed(2)}°${d.lon >= 0 ? 'D' : 'B'}`;
      $('hud-latlon').textContent = `${latS} ${lonS}`;
      $('hud-elev').textContent = `${Math.round(d.elevM)} m`;
      $('hud-slope').textContent = `${d.slopeDeg.toFixed(1)}°`;
      $('hud-region').textContent = d.regionName;
    },
    onSection: renderSectionSvg,
    onSelectItem: () => {
      refreshLists();
      refreshInspector();
    },
    onLodChange: (info) => {
      const el = $('val-lod');
      if (el) el.textContent = info.label;
      const hl = $('hud-lod');
      if (hl) hl.textContent = info.label.toUpperCase();
    },
    onCompass: (headingDeg) => {
      const svg = $('compass-svg');
      if (svg) svg.style.transform = `rotate(${(-headingDeg).toFixed(1)}deg)`;
    },
    onSimUpdate: (st) => {
      syncSimUI(st);
    },
    onToast: showToast
  });

  function seasonName(day) {
    if (day < 80 || day >= 355) return 'Kış';
    if (day < 172) return 'İlkbahar';
    if (day < 264) return 'Yaz';
    return 'Sonbahar';
  }

  let showTectonicUi = true;

  function syncSimUI(st) {
    if (!st) return;
    const dock = $('sim-dock');
    const navSim = $('nav-item-sim');
    const isTect = viewer.getDataset() === 'tectonic';
    const visTect = isTect && showTectonicUi;
    if (dock) dock.classList.toggle('hidden', !visTect);
    if (navSim) navSim.classList.toggle('hidden', !visTect);
    const lblState = $('lbl-tectonic-ui-state');
    if (lblState) lblState.textContent = showTectonicUi ? 'AÇIK' : 'KAPALI';
    const btnTect = $('btn-toggle-tectonic-ui');
    if (btnTect) btnTect.setAttribute('aria-pressed', String(showTectonicUi));
    const bm = $('nav-brand-mode');
    if (bm) bm.textContent = isTect ? 'TEKTONİK' : viewer.getDataset().toUpperCase();
    const pb = $('btn-sim-play');
    if (pb) pb.textContent = st.mode === 'paused' ? '▶' : '⏸';
    document.querySelectorAll('.sim-spd-btn').forEach((b) => {
      const active = st.mode !== 'paused' && b.dataset.smode === st.mode && Number(b.dataset.smult) === Number(st.mult);
      b.classList.toggle('active', active);
    });
    const clk = $('sim-clock');
    if (clk) {
      const d = Math.floor(st.dayOfYear) + 1;
      clk.textContent = `T = ${Number(st.myr || 0).toFixed(1)} My · Gün ${d} · ${seasonName(st.dayOfYear)}`;
    }
    const met = $('sim-metrics');
    if (met && st.metrics) {
      const m = st.metrics;
      met.innerHTML = `
        <span>Kara: <strong>${m.landPct}%</strong></span>
        <span>Doruk: <strong>+${m.maxElevM} m</strong></span>
        <span>Hendek: <strong>${m.minElevM} m</strong></span>
        <span>Çöl: <strong>${m.desertLandPct}%</strong></span>
        <span>Orman: <strong>${m.forestLandPct}%</strong></span>
        <span>Sistem: <strong>${m.activeSystems ?? 0}</strong></span>
      `;
    }
  }

  // UI bağlamaları
  $('btn-export-flat')?.addEventListener('click', async () => {
    const btn = $('btn-export-flat');
    btn.disabled = true;
    try {
      const blob = await viewer.exportFlatPng();
      if (!blob) return;
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = 'ag-cagi-duz-harita-4096x2160.png';
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 4000);
    } catch (err) { console.warn('Dışa aktarma başarısız:', err); }
    finally { btn.disabled = false; closePopovers(); }
  });
  document.querySelectorAll('.proj-btn').forEach((b) => {
    b.addEventListener('click', () => {
      document.querySelectorAll('.proj-btn').forEach((x) => x.classList.remove('active'));
      b.classList.add('active');
      const lbl = $('lbl-active-view');
      if (lbl) lbl.textContent = b.dataset.proj === 'flat' ? 'DÜZ HARİTA' : '3B KÜRE';
      viewer.setProjection(b.dataset.proj);
      $('btn-export-flat')?.classList.toggle('hidden', b.dataset.proj !== 'flat');
      closePopovers();
    });
  });

  $('btn-toggle-tectonic-ui')?.addEventListener('click', (e) => {
    e.stopPropagation();
    showTectonicUi = !showTectonicUi;
    syncSimUI(viewer.getSimState());
  });

  document.querySelectorAll('.mode-btn').forEach((b) => {
    b.addEventListener('click', () => {
      const m = Number(b.dataset.mode);
      document.querySelectorAll('.mode-btn').forEach((x) => x.classList.toggle('active', Number(x.dataset.mode) === m));
      viewer.setMode(m);
      updateLegend(m);
    });
  });

  $('rng-relief').addEventListener('input', (e) => {
    const r = Number(e.target.value);
    $('val-relief').textContent = `${r}×`;
    viewer.setRelief(r);
  });

  $('rng-sun-az').addEventListener('input', (e) => {
    const az = Number(e.target.value);
    $('val-sun-az').textContent = `${az}°`;
    viewer.viewState.sunAzDeg = az;
  });

  $('rng-sun-el').addEventListener('input', (e) => {
    const el = Number(e.target.value);
    $('val-sun-el').textContent = `${el}°`;
    viewer.viewState.sunElDeg = el;
  });

  $('chk-rivers').addEventListener('change', (e) => { viewer.viewState.showRivers = e.target.checked; });
  $('chk-water').addEventListener('change', (e) => { viewer.viewState.showWater = e.target.checked; });
  $('chk-clouds').addEventListener('change', (e) => { viewer.viewState.showClouds = e.target.checked; });
  function syncEventsUI() {
    const on = $('chk-events').checked;
    viewer.viewState.showEvents = on;
    $('btn-toggle-events')?.setAttribute('aria-pressed', String(on));
    if ($('lbl-events-state')) $('lbl-events-state').textContent = on ? 'AÇIK' : 'KAPALI';
  }
  $('chk-events').addEventListener('change', syncEventsUI);
  $('btn-toggle-events')?.addEventListener('click', () => { $('chk-events').checked = !$('chk-events').checked; syncEventsUI(); });
  $('chk-forest').addEventListener('change', (e) => { viewer.viewState.showForest = e.target.checked; viewer.markOverlayDirty(); });
  $('chk-grid').addEventListener('change', (e) => { viewer.viewState.showGrid = e.target.checked; });
  document.querySelectorAll('.data-btn').forEach((b) => {
    b.addEventListener('click', async () => {
      const ok = await viewer.setDataset(b.dataset.dataset);
      const cur = viewer.getDataset();
      document.querySelectorAll('.data-btn').forEach((x) => x.classList.toggle('active', x.dataset.dataset === cur));
      refreshLists();
      updateLegend(viewer.viewState.mode);
      syncSimUI(viewer.getSimState());
      if (!ok) b.title = 'Veri yüklenemedi';
    });
  });

  // RÜZGÂR / AKINTI katmanları (yalnız G0/G1.5; tektonikte anlamsız)
  const MONTHS_TR = ['Ocak', 'Şubat', 'Mart', 'Nisan', 'Mayıs', 'Haziran', 'Temmuz', 'Ağustos', 'Eylül', 'Ekim', 'Kasım', 'Aralık'];
  const flowOn = { wind: false, cur: false };
  function syncFlowUI() {
    for (const [k, btn, lbl] of [['wind', 'btn-toggle-wind', 'lbl-wind-state'], ['cur', 'btn-toggle-current', 'lbl-current-state']]) {
      $(btn)?.setAttribute('aria-pressed', String(flowOn[k]));
      if ($(lbl)) $(lbl).textContent = flowOn[k] ? 'AÇIK' : 'KAPALI';
    }
  }
  for (const [k, btn] of [['wind', 'btn-toggle-wind'], ['cur', 'btn-toggle-current']]) {
    $(btn)?.addEventListener('click', async () => {
      if (viewer.getDataset() === 'tectonic') { showToast('Rüzgâr/akıntı yalnız G0 ve G1.5 verisinde'); return; }
      flowOn[k] = !flowOn[k];
      syncFlowUI();
      const ok = await viewer.setFlowLayer(k === 'wind' ? 'wind' : 'cur', flowOn[k]);
      if (!ok) { flowOn[k] = false; syncFlowUI(); showToast('İklim verisi yüklenemedi'); }
    });
  }
  $('rng-flow-month')?.addEventListener('input', (e) => {
    const m = Number(e.target.value);
    $('val-flow-month').textContent = MONTHS_TR[m];
    viewer.setFlowMonth(m + 0.5);
  });

  // Simülasyon zaman denetimi & parametreleri
  function readSimParams() {
    return {
      seed: Math.max(1, parseInt($('inp-sim-seed').value || '42', 10) || 42),
      plates: Number($('rng-sim-plates').value || 12),
      seaLevelM: Number($('rng-sim-sea').value || 0),
      axialTiltDeg: Number($('rng-sim-tilt').value || 23.4)
    };
  }

  $('btn-sim-play')?.addEventListener('click', () => viewer.toggleSimPause());
  document.querySelectorAll('.sim-spd-btn').forEach((b) => {
    b.addEventListener('click', () => {
      viewer.setSimSpeed(b.dataset.smode, Number(b.dataset.smult));
    });
  });
  $('btn-sim-t0')?.addEventListener('click', () => {
    const p = readSimParams();
    viewer.resetSupercontinent({ ...p, autoStart: true, startMult: 5 });
    showToast(`T=0 Ana Süperkıta başlatıldı (tohum ${p.seed})`);
  });
  $('btn-sim-rand')?.addEventListener('click', () => {
    $('inp-sim-seed').value = String(1 + Math.floor(Math.random() * 99999));
  });
  $('rng-sim-plates')?.addEventListener('input', (e) => {
    $('val-sim-plates').textContent = e.target.value;
    viewer.setSimParams({ plates: Number(e.target.value) });
  });
  $('rng-sim-sea')?.addEventListener('input', (e) => {
    $('val-sim-sea').textContent = `${e.target.value} m`;
    viewer.setSimParams({ seaLevelM: Number(e.target.value) });
  });
  $('rng-sim-tilt')?.addEventListener('input', (e) => {
    $('val-sim-tilt').textContent = `${Number(e.target.value).toFixed(1)}°`;
    viewer.setSimParams({ axialTiltDeg: Number(e.target.value) });
  });
  $('btn-sim-start-t0')?.addEventListener('click', () => {
    const p = readSimParams();
    viewer.resetSupercontinent({ ...p, autoStart: true, startMult: 5 });
    closePopovers();
    showToast(`Ana kütleden tektonik evrim başladı (tohum ${p.seed})`);
  });
  $('btn-sim-refine')?.addEventListener('click', () => {
    viewer.refineTectonics();
    showToast('512×256 Priority-Flood hidrolojisi hesaplanıyor…');
  });
  $('btn-sim-gh')?.addEventListener('click', async () => {
    const p = readSimParams();
    const myr = Math.round(viewer.getSimState().myr || 150);
    const summary = `seed=${p.seed}, plates=${p.plates}, myr=${myr}, sea_level=${p.seaLevelM}, tilt=${p.axialTiltDeg}, erosion=35`;
    try { await navigator.clipboard.writeText(summary); } catch {}
    showToast(`Parametreler kopyalandı — GitHub Actions açılıyor`);
    window.open('https://github.com/uyyurdakul/ag-cagi-kure/actions/workflows/simulate-planet.yml', '_blank', 'noopener');
  });
  $('chk-countries').addEventListener('change', (e) => { viewer.viewState.showCountries = e.target.checked; });
  $('chk-contours').addEventListener('change', (e) => { viewer.viewState.showContours = e.target.checked; });
  $('chk-rings').addEventListener('change', (e) => { viewer.viewState.showRings = e.target.checked; viewer.markOverlayDirty(); });
  $('chk-arcs').addEventListener('change', (e) => { viewer.viewState.showArcs = e.target.checked; viewer.markOverlayDirty(); });

  document.querySelectorAll('.tstatus-btn').forEach((b) => {
    b.addEventListener('click', () => {
      document.querySelectorAll('.tstatus-btn').forEach((x) => x.classList.remove('active'));
      b.classList.add('active');
      viewer.viewState.defaultTowerStatus = b.dataset.tstatus;
    });
  });

  document.querySelectorAll('.skind-btn').forEach((b) => {
    b.addEventListener('click', () => {
      document.querySelectorAll('.skind-btn').forEach((x) => x.classList.remove('active'));
      b.classList.add('active');
      viewer.viewState.defaultSettlementKind = b.dataset.skind;
    });
  });

  $('btn-arm-tower').addEventListener('click', () => {
    if (viewer.viewState.tool === 'tower') {
      setActiveTool('orbit');
      showToast('Gezinme kipine dönüldü');
      return;
    }
    setActiveTool('tower');
    closePopovers();
    showToast('Haritada kule koyacağın yere tıkla (Esc ile çık)');
  });

  $('btn-arm-settlement').addEventListener('click', () => {
    if (viewer.viewState.tool === 'settlement') {
      setActiveTool('orbit');
      showToast('Gezinme kipine dönüldü');
      return;
    }
    setActiveTool('settlement');
    closePopovers();
    showToast('Haritada yerleşim koyacağın yere tıkla (Esc ile çık)');
  });

  document.querySelectorAll('.tool-btn').forEach((b) => {
    b.addEventListener('click', () => {
      setActiveTool(b.dataset.tool);
    });
  });

  $('btn-reset-cam').addEventListener('click', () => {
    const vs = viewer.viewState;
    if (vs.projTarget === 0 && (Math.abs(vs.heading) > 0.05 || vs.tilt > 0.05)) {
      viewer.flyTo(vs.targetLat * (180 / Math.PI), vs.targetLon * (180 / Math.PI), 1.0 + vs.range, null, 0, 0);
      return;
    }
    if (vs.projTarget === 1) viewer.flyTo(0, 0, 3.22, viewer.flatFitH(), 0, 0);
    else viewer.flyTo(16, 4, 3.22, 1.7, 0, 0);
  });

  $('btn-undo').addEventListener('click', () => {
    if (store.undo()) showToast('Son işlem geri alındı');
    else showToast('Geri alınacak işlem yok');
  });

  $('btn-theme').addEventListener('click', () => {
    const next = getEffectiveScheme() === 'dark' ? 'light' : 'dark';
    try { localStorage.setItem('color-scheme', next); } catch {}
    applyMetaScheme(next);
  });

  // Seçili öğe denetleyicisi
  $('btn-close-insp').addEventListener('click', () => {
    store.select(null);
    refreshInspector();
  });
  $('insp-name').addEventListener('input', (e) => {
    const sel = store.getSelected();
    if (sel) store.updateItem(sel.id, { name: e.target.value }, `name:${sel.id}`);
  });
  $('insp-country').addEventListener('change', (e) => {
    const sel = store.getSelected();
    if (sel) store.updateItem(sel.id, { country: e.target.value });
  });
  $('insp-subtype').addEventListener('change', (e) => {
    const sel = store.getSelected();
    if (!sel) return;
    if (sel.kind === 'tower') store.updateItem(sel.id, { status: e.target.value });
    else store.updateItem(sel.id, { settlementType: e.target.value });
  });
  $('rng-insp-radius').addEventListener('input', (e) => {
    const sel = store.getSelected();
    const val = Number(e.target.value);
    $('val-insp-radius').textContent = `${val} km`;
    if (sel && sel.kind === 'tower') store.updateItem(sel.id, { radiusKm: val }, `radius:${sel.id}`);
  });
  $('insp-notes').addEventListener('input', (e) => {
    const sel = store.getSelected();
    if (sel) store.updateItem(sel.id, { notes: e.target.value }, `notes:${sel.id}`);
  });
  $('btn-insp-focus').addEventListener('click', () => {
    const sel = store.getSelected();
    if (sel) viewer.flyTo(sel.lat, sel.lon, 1.65);
  });
  $('btn-insp-delete').addEventListener('click', () => {
    const sel = store.getSelected();
    if (sel) {
      store.removeItem(sel.id);
      showToast('Öğe silindi');
    }
  });

  // Kesit temizleme
  $('btn-clear-section').addEventListener('click', () => {
    viewer.clearSection();
    renderSectionSvg(null);
  });
  $('btn-close-section').addEventListener('click', () => {
    viewer.clearSection();
    renderSectionSvg(null);
  });

  // JSON dışa / içe aktarma
  $('btn-export-json').addEventListener('click', () => {
    const json = store.exportJson(WORLD?.radiusKm || 6371);
    const blob = new Blob([json], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'weavers_yerlesim.json';
    a.click();
    URL.revokeObjectURL(url);
    showToast('weavers_yerlesim.json indirildi');
  });

  $('btn-copy-json').addEventListener('click', async () => {
    const json = store.exportJson(WORLD?.radiusKm || 6371);
    try {
      await navigator.clipboard.writeText(json);
      showToast('JSON panoya kopyalandı');
    } catch {
      showToast('Kopyalama tarayıcıda engellendi');
    }
  });

  $('btn-import-json').addEventListener('click', () => $('file-import').click());
  $('file-import').addEventListener('change', async (e) => {
    const f = e.target.files?.[0];
    if (!f) return;
    try {
      store.importJson(await f.text());
      showToast('Yerleşim verisi yüklendi');
    } catch (err) {
      showToast(`Hata: ${err.message}`);
    }
    e.target.value = '';
  });

  $('btn-clear-all').addEventListener('click', () => {
    store.clearAll();
    showToast('Tüm kule ve yerleşimler temizlendi');
  });

  try {
    WORLD = await viewer.init();
    window.__agViewer = viewer; // canlı doğrulama ve FPS ölçümü için
    const curDs = viewer.getDataset();
    document.querySelectorAll('.data-btn').forEach((x) => x.classList.toggle('active', x.dataset.dataset === curDs));
    populateCountrySelect();
    refreshLists();
    syncSimUI(viewer.getSimState());
    $('status-overlay').classList.add('hidden');
  } catch (err) {
    $('status-title').textContent = 'Başlatma Hatası';
    $('status-desc').textContent = err.message;
  }
}

boot();
