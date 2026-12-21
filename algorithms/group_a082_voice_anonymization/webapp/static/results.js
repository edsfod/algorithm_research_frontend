// Results page: Table 1, privacy-utility scatter (with pairing lines & tooltip), and admixture bars.
const GROUP_COLOR = (row) => row === '0' ? '#15202B' : ['1', '2', '3'].includes(row) ? '#1F5FA8'
  : (row === '4' || row.startsWith('mix')) ? '#C25B12' : '#6B4FA0';
const SHORT = (row) => row.startsWith('mix') ? 'p' + row.slice(3).replace('0.', '.') : row;
const fmt = (x) => (x === null || x === undefined) ? null : Number(x).toFixed(2);
const xPct = (eer) => 4 + Math.max(0, Math.min(50, eer)) / 50 * 92;
const yPct = (uar) => 6 + Math.max(0, Math.min(50, 75 - uar)) / 50 * 86;

// Exact per-point label offsets [dx_px, dy_px, tx_pct, ty_pct] to avoid overlaps on overlay plot
const LBL_OFF = {
  '0_p': [-9,   0, -100, -50], '0_o': [ 9,   0,    0, -50],
  '1_p': [-6, -10, -100, -50], '1_o': [-2, -12,  -50, -50],
  '2_p': [-9,   4, -100, -50], '2_o': [ 9,  -8,    0, -50],
  '5_p': [ 9,   7,    0, -50], '5_o': [-9,   7, -100, -50],
  '6_p': [-9,  -3, -100, -50], '6_o': [ 9,   2,    0, -50],
  '7_p': [-9,   2, -100, -50], '7_o': [-9,   0, -100, -50],
  '8_p': [ 9,   2,    0, -50], '8_o': [ 0,  11,  -50, -50],
  '3_p': [ 9,   6,    0, -50], '3_o': [ 9,  -7,    0, -50],
  'mix0.2_p':   [ 9, -4, 0, -50], 'mix0.2_o':   [ 9,  5, 0, -50],
  'mix0.325_p': [ 9, -4, 0, -50], 'mix0.325_o': [ 9,  5, 0, -50],
  'mix0.4_p':   [ 9, -4, 0, -50], 'mix0.4_o':   [ 9,  6, 0, -50],
  '4_p': [-9,   6, -100, -50], '4_o': [-9,  -8, -100, -50],
};

let DATA = null;
let VIEW = 'both';
let ACTIVE_ROW = null;

function cell(text, cls) {
  const td = document.createElement('td');
  td.className = cls || '';
  td.textContent = text;
  return td;
}

function verdictCell(v) {
  const td = document.createElement('td');
  td.className = 'col-sep';
  const badge = document.createElement('span');
  if (!v) {
    badge.className = 'vbadge na';
    badge.textContent = '待测';
  } else {
    const keys = Object.entries(v).filter(([k]) => ['EER', 'UAR', 'WER'].includes(k));
    const incomplete = Boolean(v.incomplete) || keys.length < 3;
    const missingRef = v.qualitative === 'missing ref';
    const okAll = !incomplete && keys.every(([, s]) => s === 'ok');
    const qFail = v.qualitative === 'not met';
    if (okAll && !qFail && !missingRef) {
      badge.className = 'vbadge ok';
      badge.textContent = '复现';
    } else {
      const parts = keys.filter(([, s]) => s !== 'ok').map(([k, s]) => `${k} ${s.replace(/^off by\s*/i, '')}`);
      if (incomplete) parts.unshift('指标不完整');
      if (missingRef) parts.push('缺少对照系统');
      if (qFail) parts.push('定性判据不通过');
      badge.className = 'vbadge ' + ((incomplete || missingRef) && parts.length === 1 ? 'na' : 'warn');
      badge.textContent = parts.join(' · ');
    }
  }
  td.append(badge);
  return td;
}

function renderTable(rows) {
  const body = document.getElementById('rows');
  body.replaceChildren(...rows.map(r => {
    const tr = document.createElement('tr');
    tr.append(
      cell(r.row.startsWith('mix') ? '1+4' : r.row, 'sticky-1 id'),
      cell(r.name, 'sticky-2 sys-col')
    );
    for (const k of ['EER', 'UAR', 'WER']) {
      tr.append(cell(fmt(r.paper[k]), 'num col-sep'));
      const o = r.ours ? fmt(r.ours[k]) : null;
      tr.append(cell(o ?? '待测', 'num col-ours' + (o ? '' : ' pending')));
    }
    tr.append(verdictCell(r.verdict));
    return tr;
  }));
}

function svgEl(tag, attrs) {
  const n = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, String(v));
  return n;
}

function showTip(plot, r, anchorX, anchorY) {
  let tip = plot.querySelector('.plot-tip');
  if (!tip) { tip = document.createElement('div'); tip.className = 'plot-tip'; plot.append(tip); }
  const id = r.row.startsWith('mix') ? '1+4' : r.row;
  const pStr = `论文：EER ${fmt(r.paper.EER)} / UAR ${fmt(r.paper.UAR)} / WER ${fmt(r.paper.WER)}`;
  const oStr = r.ours ? `我们：EER ${fmt(r.ours.EER) ?? '待测'} / UAR ${fmt(r.ours.UAR) ?? '待测'} / WER ${fmt(r.ours.WER) ?? '待测'}` : '我们：待测';
  tip.innerHTML = `<b>ID ${id} · ${r.name}</b><div class="mono">${pStr}</div><div class="mono">${oStr}</div>`;
  tip.hidden = false;
  tip.style.left = anchorX > 62 ? `${anchorX - 3}%` : `${anchorX + 3}%`;
  tip.style.top = anchorY < 24 ? `${anchorY + 6}%` : `${anchorY - 4}%`;
  tip.style.transform = `translate(${anchorX > 62 ? '-100%' : '0'}, ${anchorY < 24 ? '0' : '-100%'})`;
}

function setHighlight(plot, rowKey) {
  ACTIVE_ROW = rowKey;
  plot.querySelectorAll('.pt').forEach(pt => {
    const match = !rowKey || pt.dataset.row === rowKey;
    pt.classList.toggle('dim', !match);
    pt.classList.toggle('active', Boolean(rowKey) && pt.dataset.row === rowKey);
  });
  if (!rowKey) {
    const tip = plot.querySelector('.plot-tip');
    if (tip) tip.hidden = true;
  }
}

function makePoint(plot, r, eer, uar, color, ours) {
  const x = xPct(eer), y = yPct(uar);
  const d = document.createElement('div');
  d.className = 'pt' + (ours ? ' ours' : '');
  d.dataset.row = r.row;
  d.style.left = `${x}%`;
  d.style.top = `${y}%`;
  const off = LBL_OFF[`${r.row}_${ours ? 'o' : 'p'}`];
  if (off) {
    d.style.setProperty('--dx', `${off[0]}px`);
    d.style.setProperty('--dy', `${off[1]}px`);
    d.style.setProperty('--tx', `${off[2]}%`);
    d.style.setProperty('--ty', `${off[3]}%`);
  }
  const dot = document.createElement('i');
  dot.style.background = color; dot.style.boxShadow = `0 0 0 1px ${color}`;
  if (ours) dot.style.borderColor = color;
  const lbl = document.createElement('b');
  lbl.textContent = SHORT(r.row) + (ours ? '′' : '');
  d.append(dot, lbl);
  d.addEventListener('mouseenter', () => { setHighlight(plot, r.row); showTip(plot, r, x, y); });
  d.addEventListener('mouseleave', () => setHighlight(plot, null));
  d.addEventListener('click', (e) => {
    e.stopPropagation();
    if (ACTIVE_ROW === r.row) setHighlight(plot, null);
    else { setHighlight(plot, r.row); showTip(plot, r, x, y); }
  });
  return d;
}

function renderPlot() {
  const plot = document.getElementById('plot');
  const svg = svgEl('svg', { class: 'plot-svg', viewBox: '0 0 100 100', preserveAspectRatio: 'none' });
  const byRow = Object.fromEntries(DATA.rows.map(r => [r.row, r]));

  // Linear tradeoff reference line between ID 1 (kNN-VC) and ID 4 (Cascade)
  const r1 = byRow['1'], r4 = byRow['4'];
  if (r1 && r4) {
    if (VIEW !== 'ours') {
      svg.append(svgEl('line', {
        x1: xPct(r1.paper.EER), y1: yPct(r1.paper.UAR), x2: xPct(r4.paper.EER), y2: yPct(r4.paper.UAR),
        stroke: '#94A3B8', 'stroke-width': '0.38', 'stroke-dasharray': '1.6 1.2', 'stroke-opacity': '0.85'
      }));
    } else if (r1.ours && r4.ours && r1.ours.EER != null && r1.ours.UAR != null && r4.ours.EER != null && r4.ours.UAR != null) {
      svg.append(svgEl('line', {
        x1: xPct(r1.ours.EER), y1: yPct(r1.ours.UAR), x2: xPct(r4.ours.EER), y2: yPct(r4.ours.UAR),
        stroke: '#94A3B8', 'stroke-width': '0.38', 'stroke-dasharray': '1.6 1.2', 'stroke-opacity': '0.85'
      }));
    }
  }

  const pts = [];
  let anyOurs = false;
  for (const r of DATA.rows) {
    const c = GROUP_COLOR(r.row);
    const hasOurs = r.ours && r.ours.EER != null && r.ours.UAR != null;
    if (VIEW !== 'ours') pts.push(makePoint(plot, r, r.paper.EER, r.paper.UAR, c, false));
    if (VIEW !== 'paper' && hasOurs) {
      pts.push(makePoint(plot, r, r.ours.EER, r.ours.UAR, c, true));
      anyOurs = true;
    }
  }
  const yticks = document.createElement('div');
  yticks.className = 'plot-yticks';
  yticks.innerHTML = '<span>75</span><span>65</span><span>55</span><span>45</span><span>35</span><span>25</span>';

  plot.replaceChildren(svg, yticks, ...pts);
  plot.onclick = () => setHighlight(plot, null);
  document.getElementById('nodata').hidden = VIEW === 'paper' || anyOurs;
  document.getElementById('leg-ours').hidden = VIEW === 'paper';
  document.querySelectorAll('.seg button').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.view === VIEW)));
}

function makeBar(label, val, color) {
  const row = document.createElement('div');
  row.className = 'bar-item' + (val === null ? ' na' : '');
  const lab = document.createElement('span');
  lab.className = 'blab'; lab.textContent = label;
  const track = document.createElement('div');
  track.className = 'btrack';
  if (val !== null) {
    const fill = document.createElement('span');
    fill.className = 'bfill';
    fill.style.width = `${Math.max(0, Math.min(100, val / 50 * 100)).toFixed(1)}%`;
    fill.style.background = color;
    track.append(fill);
  }
  const v = document.createElement('span');
  v.className = 'bval';
  v.textContent = val === null ? '待测' : `${Number(val).toFixed(2)}%`;
  row.append(lab, track, v);
  return row;
}

// Admixture: our own endpoints and measurements throughout (the paper's numbers are in the table above).
function renderMix() {
  const byRow = Object.fromEntries(DATA.rows.map(r => [r.row, r]));
  if (!byRow['1'] || !byRow['4'] || !byRow['1'].ours || !byRow['4'].ours
      || byRow['1'].ours.EER == null || byRow['4'].ours.EER == null) return;
  const k = byRow['1'].ours.EER, t = byRow['4'].ours.EER;
  const b = DATA.bonus || {};
  const knnOnly = b.mix_knn_only || {}, routed = b.mix_separated || {}, layers = b.mix_layers || {};
  const out = ['0.2', '0.325', '0.4'].map(p => {
    const lin = (1 - Number(p)) * k + Number(p) * t;
    const act = (byRow['mix' + p] && byRow['mix' + p].ours && byRow['mix' + p].ours.EER != null)
      ? byRow['mix' + p].ours.EER : null;
    const row = document.createElement('div');
    row.className = 'mixrow';
    const lab = document.createElement('div');
    lab.className = 'plab'; lab.textContent = `p = ${p}`;
    const bars = document.createElement('div');
    bars.className = 'bars';
    bars.append(makeBar('线性插值', lin, '#94A3B8'), makeBar('官方攻击者（实测）', act, '#C25B12'));
    if (knnOnly[p] !== undefined) bars.append(makeBar('只训 kNN-VC 部分', Number(knnOnly[p]), '#D97706'));
    if (routed[p] !== undefined) bars.append(makeBar('按系统路由（见注）', Number(routed[p]), '#5B6670'));
    if (layers[p]) bars.append(makeBar('理性攻击者（估计）', Number(layers[p].rational_estimate), '#1D7A46'));
    row.append(lab, bars);
    return row;
  });
  document.getElementById('mix').replaceChildren(...out);
  const L = layers['0.4'];
  if (L) {
    document.getElementById('layers').textContent =
      `p = 0.4：线性插值 ${L.linear.toFixed(2)} → ①注册模板稀释 +${L.dilution.toFixed(2)} → ②训练集投毒 +${L.poisoning.toFixed(2)}` +
      ` → ③单一全局阈值 +${L.threshold.toFixed(2)} = 实测 ${(L.linear + L.dilution + L.poisoning + L.threshold).toFixed(2)}`;
  }
}

document.querySelectorAll('.seg button').forEach(b => b.addEventListener('click', () => { VIEW = b.dataset.view; renderPlot(); }));
fetch('api/results').then(r => r.json()).then(d => { DATA = d; renderTable(d.rows); renderPlot(); renderMix(); })
  .catch(e => { document.getElementById('rows').innerHTML = ''; alert('加载结果失败：' + e.message); });
