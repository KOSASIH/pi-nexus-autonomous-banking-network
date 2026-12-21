const TOKEN_KEY = 'pinexus_token';
const USER_KEY = 'pinexus_user';
const REDUCED_MOTION = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

const state = {
  view: 'observatorium',
  analytics: null,
  accounts: [],
  transactions: [],
  blocks: [],
  nodes: [],
  currencies: [
    { id: 1, name: 'Pi', symbol: 'PI', exchange_rate: 1 },
    { id: 2, name: 'US Dollar', symbol: 'USD', exchange_rate: 31.41 },
    { id: 3, name: 'Ether', symbol: 'ETH', exchange_rate: 0.01 },
  ],
  txFilter: 'all',
  txSearch: '',
  activeWalletAddress: '',
  selectedNodeId: null,
  scpRunning: false,
  scpPhase: -1,
  scpBeams: [],
  meshZoom: 1,
  lastSignBundle: null,
};

// ---------------------------------------------------------------------------
// Utility & Storage Helpers
// ---------------------------------------------------------------------------
function getToken() {
  try {
    return localStorage.getItem(TOKEN_KEY) || '';
  } catch {
    return '';
  }
}

function getStoredUser() {
  try {
    const raw = localStorage.getItem(USER_KEY);
    return raw ? JSON.parse(raw) : null;
  } catch {
    return null;
  }
}

function setSession(token, user) {
  try {
    localStorage.setItem(TOKEN_KEY, token);
    localStorage.setItem(USER_KEY, JSON.stringify(user));
  } catch {
    // ignore storage limits
  }
}

function clearSession() {
  try {
    localStorage.removeItem(TOKEN_KEY);
    localStorage.removeItem(USER_KEY);
  } catch {
    // ignore storage errors
  }
}

async function apiFetch(url, options = {}) {
  const headers = { 'Content-Type': 'application/json', ...(options.headers || {}) };
  const token = getToken();
  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }
  const res = await fetch(url, { ...options, headers });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.error || `Permintaan gagal (${res.status})`);
  }
  return data;
}

function toast(message, kind = 'ok') {
  const container = document.getElementById('toast-container');
  if (!container) return;
  const el = document.createElement('div');
  el.className = `toast ${kind}`;
  el.textContent = message;
  container.appendChild(el);
  window.setTimeout(() => {
    el.remove();
  }, 3600);
}

function showInline(id, message, isError = false) {
  const el = document.getElementById(id);
  if (!el) return;
  el.textContent = message;
  el.hidden = false;
  el.className = `inline-msg ${isError ? 'err' : 'ok'}`;
}

function shortAddr(addr) {
  if (!addr || addr.length <= 16) return addr || '-';
  return `${addr.slice(0, 7)}...${addr.slice(-6)}`;
}

function formatNum(value, decimals = 2) {
  const num = Number(value);
  if (!Number.isFinite(num)) return '-';
  return num.toLocaleString('id-ID', {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });
}

function formatTime(iso) {
  try {
    return new Date(iso).toLocaleString('id-ID', {
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
      day: '2-digit',
      month: 'short',
    });
  } catch {
    return iso || '-';
  }
}

async function copyText(text, label = 'Teks') {
  if (!text) return;
  try {
    await navigator.clipboard.writeText(text);
    toast(`${label} berhasil disalin.`);
  } catch {
    toast(`Tidak dapat menyalin ${label.toLowerCase()}.`, 'err');
  }
}

function appendCell(row, text, className = '') {
  const td = document.createElement('td');
  td.textContent = String(text ?? '');
  if (className) td.className = className;
  row.appendChild(td);
  return td;
}

// ---------------------------------------------------------------------------
// Deterministic SVG Star Constellation Identicon for Stellar G... Address
// ---------------------------------------------------------------------------
function renderIdenticon(container, address) {
  if (!container) return;
  container.replaceChildren();
  const ns = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(ns, 'svg');
  svg.setAttribute('viewBox', '0 0 64 64');
  svg.setAttribute('width', '64');
  svg.setAttribute('height', '64');

  const seed = address || 'PINEXUS_DEFAULT';
  let hash = 2166136261;
  for (let i = 0; i < seed.length; i++) {
    hash ^= seed.charCodeAt(i);
    hash = Math.imul(hash, 16777619);
  }

  const rand = () => {
    hash ^= hash << 13;
    hash ^= hash >>> 17;
    hash ^= hash << 5;
    return ((hash >>> 0) % 1000) / 1000;
  };

  const points = [];
  for (let i = 0; i < 6; i++) {
    points.push({
      x: 10 + rand() * 44,
      y: 10 + rand() * 44,
      r: 1.8 + rand() * 2.1,
    });
  }

  for (let i = 0; i < points.length; i++) {
    const next = points[(i + 1) % points.length];
    const line = document.createElementNS(ns, 'line');
    line.setAttribute('x1', points[i].x.toFixed(1));
    line.setAttribute('y1', points[i].y.toFixed(1));
    line.setAttribute('x2', next.x.toFixed(1));
    line.setAttribute('y2', next.y.toFixed(1));
    line.setAttribute('stroke', i % 2 === 0 ? '#22D3EE' : '#94A3B8');
    line.setAttribute('stroke-opacity', i % 2 === 0 ? '0.65' : '0.35');
    line.setAttribute('stroke-width', '1.1');
    svg.appendChild(line);
  }

  for (let i = 0; i < points.length; i++) {
    const circle = document.createElementNS(ns, 'circle');
    circle.setAttribute('cx', points[i].x.toFixed(1));
    circle.setAttribute('cy', points[i].y.toFixed(1));
    circle.setAttribute('r', points[i].r.toFixed(1));
    circle.setAttribute('fill', i === 0 ? '#F59E0B' : '#F1F5F9');
    svg.appendChild(circle);
  }

  container.appendChild(svg);
}

// ---------------------------------------------------------------------------
// View Navigation
// ---------------------------------------------------------------------------
const VALID_VIEWS = new Set(['observatorium', 'dompet', 'konsensus', 'buku-besar', 'kriptografi']);

function switchView(viewName, updateHash = true) {
  const target = VALID_VIEWS.has(viewName) ? viewName : 'observatorium';
  state.view = target;

  document.querySelectorAll('.view').forEach((sec) => {
    sec.classList.toggle('active', sec.dataset.view === target);
  });
  document.querySelectorAll('.nav-link').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.nav === target);
  });

  if (updateHash && window.location.hash !== `#${target}`) {
    window.history.replaceState(null, '', `#${target}`);
  }
  window.scrollTo({ top: 0, behavior: REDUCED_MOTION ? 'auto' : 'smooth' });

  if (target === 'observatorium') {
    resizeMeshCanvas();
    renderBlockChart();
  }
}

// ---------------------------------------------------------------------------
// Live Data Loading & Rendering
// ---------------------------------------------------------------------------
async function refreshAllData() {
  try {
    const [analytics, accounts, transactions, blocks, nodes, currencies] = await Promise.all([
      apiFetch('/api/analytics'),
      apiFetch('/api/accounts'),
      apiFetch('/api/transactions'),
      apiFetch('/api/blocks'),
      apiFetch('/api/nodes'),
      apiFetch('/api/currencies'),
    ]);
    state.analytics = analytics;
    state.accounts = accounts;
    state.transactions = transactions;
    state.blocks = blocks;
    state.nodes = nodes;
    state.currencies = currencies;

    if (!state.activeWalletAddress && accounts.length > 0) {
      const preferred = accounts.find((a) => a.user_identity !== 'pinexus-treasury') || accounts[0];
      setActiveWallet(preferred.address, preferred.user_identity);
    }

    renderMetrics();
    renderWalletAccounts();
    renderNodesTable();
    renderBlocksTable();
    renderTransactionsTable();
    renderTopSpenders();
    renderBlockChart();
    renderConverter();
    updateMeshNodeCount();
    renderSelectedNodeInspector();
  } catch (err) {
    toast(err.message || 'Gagal memuat data jaringan.', 'err');
  }
}

function renderMetrics() {
  const a = state.analytics;
  if (!a) return;

  const setText = (id, val) => {
    const el = document.getElementById(id);
    if (el) el.textContent = String(val);
  };

  setText('kpi-accounts', a.account_count);
  setText('kpi-transactions', a.transaction_count);
  setText('kpi-volume', formatNum(a.transaction_volume, 2));
  setText('kpi-blocks', a.block_count);

  const pendingCount = state.transactions.filter((t) => t.status === 'pending').length;
  setText(
    'kpi-pending-note',
    pendingCount > 0 ? `${pendingCount} transaksi menunggu konsensus` : 'Seluruh transaksi terfinalisasi'
  );

  const n = state.nodes.length;
  const f = n > 0 ? Math.floor((n - 1) / 3) : 0;
  const q = n > 0 ? n - f : 0;
  setText('bft-n', n);
  setText('bft-f', f);
  setText('bft-q', q);
  setText('hero-node-summary', `${n} node validator aktif`);
}

function setActiveWallet(address, label) {
  state.activeWalletAddress = address;
  const labelEl = document.getElementById('active-wallet-label');
  const addrEl = document.getElementById('active-wallet-addr');
  const copyBtn = document.getElementById('copy-active-addr');
  const iconBox = document.getElementById('active-identicon');

  if (labelEl) labelEl.textContent = label ? `Dompet aktif · ${label}` : 'Dompet aktif';
  if (addrEl) addrEl.textContent = address;
  if (copyBtn) copyBtn.hidden = !address;
  renderIdenticon(iconBox, address);

  const setIfEmpty = (id, val) => {
    const el = document.getElementById(id);
    if (el && !el.value) el.value = val;
  };
  setIfEmpty('tx-from', address);
  setIfEmpty('dep-addr', address);
  setIfEmpty('wd-addr', address);
  setIfEmpty('bal-addr', address);
  setIfEmpty('inspect-addr-input', address);
}

function renderWalletAccounts() {
  const body = document.getElementById('wallet-accounts-body');
  if (!body) return;
  body.replaceChildren();

  if (state.accounts.length === 0) {
    const tr = document.createElement('tr');
    const td = document.createElement('td');
    td.colSpan = 4;
    td.className = 'empty-state';
    td.textContent = 'Belum ada akun terdaftar.';
    tr.appendChild(td);
    body.appendChild(tr);
    return;
  }

  for (const acc of state.accounts) {
    const tr = document.createElement('tr');
    tr.className = 'clickable';
    appendCell(tr, acc.user_identity);
    appendCell(tr, acc.address, 'mono');
    appendCell(tr, `${formatNum(acc.balance, 2)} ${acc.currency}`, 'num');

    const actionTd = document.createElement('td');
    const useBtn = document.createElement('button');
    useBtn.type = 'button';
    useBtn.className = 'btn btn-ghost btn-sm';
    useBtn.textContent = 'Gunakan';
    useBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      applyAddressToForms(acc.address, acc.user_identity);
    });
    actionTd.appendChild(useBtn);
    tr.appendChild(actionTd);

    tr.addEventListener('click', () => applyAddressToForms(acc.address, acc.user_identity));
    body.appendChild(tr);
  }
}

function applyAddressToForms(address, identity) {
  setActiveWallet(address, identity);
  const fields = ['tx-from', 'dep-addr', 'wd-addr', 'bal-addr'];
  for (const id of fields) {
    const el = document.getElementById(id);
    if (el) el.value = address;
  }
  toast(`Alamat ${identity} dipilih ke formulir dompet.`);
}

function renderNodesTable() {
  const body = document.getElementById('nodes-table-body');
  if (!body) return;
  body.replaceChildren();

  if (state.nodes.length === 0) {
    const tr = document.createElement('tr');
    const td = document.createElement('td');
    td.colSpan = 4;
    td.className = 'empty-state';
    td.textContent = 'Belum ada node validator.';
    tr.appendChild(td);
    body.appendChild(tr);
    return;
  }

  for (const node of state.nodes) {
    const tr = document.createElement('tr');
    appendCell(tr, node.id, 'mono');
    appendCell(tr, node.name);
    appendCell(tr, node.region, 'text-muted');
    const actionTd = document.createElement('td');
    const rmBtn = document.createElement('button');
    rmBtn.type = 'button';
    rmBtn.className = 'btn btn-danger btn-sm';
    rmBtn.textContent = 'Hapus';
    rmBtn.addEventListener('click', async () => {
      try {
        await apiFetch('/api/nodes/unregister', {
          method: 'POST',
          body: JSON.stringify({ node_id: node.id }),
        });
        if (state.selectedNodeId === node.id) state.selectedNodeId = null;
        toast(`Node ${node.name} dihapus dari kuorum.`);
        await refreshAllData();
      } catch (err) {
        toast(err.message, 'err');
      }
    });
    actionTd.appendChild(rmBtn);
    tr.appendChild(actionTd);
    body.appendChild(tr);
  }
}

function renderBlocksTable() {
  const body = document.getElementById('blocks-table-body');
  if (!body) return;
  body.replaceChildren();

  for (const block of state.blocks) {
    const tr = document.createElement('tr');
    tr.className = 'clickable';
    appendCell(tr, `#${block.index}`, 'mono');
    appendCell(tr, shortAddr(block.hash), 'mono');
    appendCell(tr, shortAddr(block.previous_hash), 'mono text-muted');
    appendCell(tr, block.nonce, 'num');
    appendCell(tr, block.transaction_count, 'num');
    appendCell(tr, formatTime(block.timestamp), 'text-muted');
    tr.addEventListener('click', () => openBlockModal(block));
    body.appendChild(tr);
  }
}

function renderTransactionsTable() {
  const body = document.getElementById('transactions-table-body');
  if (!body) return;
  body.replaceChildren();

  const q = state.txSearch.trim().toLowerCase();
  const filtered = state.transactions.filter((tx) => {
    if (state.txFilter !== 'all' && tx.status !== state.txFilter) return false;
    if (!q) return true;
    return (
      String(tx.id).includes(q) ||
      String(tx.sender_address || '').toLowerCase().includes(q) ||
      String(tx.receiver_address || '').toLowerCase().includes(q) ||
      String(tx.memo || '').toLowerCase().includes(q) ||
      String(tx.tx_hash || '').toLowerCase().includes(q)
    );
  });

  if (filtered.length === 0) {
    const tr = document.createElement('tr');
    const td = document.createElement('td');
    td.colSpan = 6;
    td.className = 'empty-state';
    td.textContent = 'Tidak ada transaksi yang cocok dengan filter saat ini.';
    tr.appendChild(td);
    body.appendChild(tr);
    return;
  }

  for (const tx of filtered) {
    const tr = document.createElement('tr');
    tr.className = 'clickable';
    appendCell(tr, `#${tx.id}`, 'mono');
    appendCell(tr, shortAddr(tx.sender_address), 'mono');
    appendCell(tr, shortAddr(tx.receiver_address), 'mono');
    appendCell(tr, `${formatNum(tx.amount, 2)} ${tx.currency}`, 'num');
    const statusLabel = tx.status === 'confirmed' ? 'Terkonfirmasi' : 'Menunggu';
    appendCell(
      tr,
      statusLabel,
      tx.status === 'confirmed' ? 'state-text-ok' : 'state-text-pending'
    );
    appendCell(tr, formatTime(tx.timestamp), 'text-muted');
    tr.addEventListener('click', () => openTxModal(tx));
    body.appendChild(tr);
  }
}

function renderTopSpenders() {
  const container = document.getElementById('top-spenders-chart');
  if (!container) return;
  container.replaceChildren();

  const spenders = state.analytics?.top_spenders || [];
  if (spenders.length === 0) {
    const empty = document.createElement('p');
    empty.className = 'empty-state';
    empty.textContent = 'Belum ada aktivitas pengiriman dana untuk ditampilkan.';
    container.appendChild(empty);
    return;
  }

  const max = Math.max(...spenders.map((s) => s.total), 1);
  for (const item of spenders) {
    const row = document.createElement('div');
    row.className = 'bar-row';

    const label = document.createElement('div');
    label.className = 'mono text-muted';
    label.style.fontSize = '0.8rem';
    label.textContent = shortAddr(item.address);

    const track = document.createElement('div');
    track.className = 'bar-track';
    const fill = document.createElement('div');
    fill.className = 'bar-fill';
    fill.style.width = `${Math.max(4, (item.total / max) * 100)}%`;
    track.appendChild(fill);

    const val = document.createElement('div');
    val.className = 'mono';
    val.style.textAlign = 'right';
    val.style.fontSize = '0.84rem';
    val.textContent = `${formatNum(item.total, 2)} PI`;

    row.appendChild(label);
    row.appendChild(track);
    row.appendChild(val);
    container.appendChild(row);
  }
}

function renderConverter() {
  const container = document.getElementById('converter-results');
  const amountEl = document.getElementById('conv-amount');
  const fromEl = document.getElementById('conv-from');
  if (!container || !amountEl || !fromEl) return;

  const amount = Math.max(0, Number(amountEl.value) || 0);
  const fromSym = fromEl.value;
  const fromRate = state.currencies.find((c) => c.symbol === fromSym)?.exchange_rate || 1;
  const piValue = amount / fromRate;

  container.replaceChildren();
  for (const cur of state.currencies) {
    const box = document.createElement('div');
    const lbl = document.createElement('div');
    lbl.className = 'byte-item-label';
    lbl.textContent = `${cur.name} (${cur.symbol})`;
    const val = document.createElement('div');
    val.className = 'formula-item-val';
    const converted = piValue * cur.exchange_rate;
    val.textContent = formatNum(converted, cur.symbol === 'ETH' ? 4 : 2);
    box.appendChild(lbl);
    box.appendChild(val);
    container.appendChild(box);
  }
}

// ---------------------------------------------------------------------------
// Interactive SVG Block Throughput Chart with Crosshair Tooltip
// ---------------------------------------------------------------------------
function renderBlockChart() {
  const svg = document.getElementById('block-chart-svg');
  const tooltip = document.getElementById('block-chart-tooltip');
  if (!svg) return;

  const ns = 'http://www.w3.org/2000/svg';
  svg.replaceChildren();
  const blocks = [...state.blocks].reverse();
  if (blocks.length === 0) return;

  const width = 640;
  const height = 220;
  const pad = { top: 20, right: 24, bottom: 32, left: 38 };
  svg.setAttribute('viewBox', `0 0 ${width} ${height}`);

  const maxTx = Math.max(2, ...blocks.map((b) => b.transaction_count));
  const innerW = width - pad.left - pad.right;
  const innerH = height - pad.top - pad.bottom;

  // Horizontal grid lines
  for (let i = 0; i <= 2; i++) {
    const y = pad.top + (innerH * i) / 2;
    const grid = document.createElementNS(ns, 'line');
    grid.setAttribute('x1', String(pad.left));
    grid.setAttribute('x2', String(width - pad.right));
    grid.setAttribute('y1', String(y));
    grid.setAttribute('y2', String(y));
    grid.setAttribute('stroke', 'rgba(148,163,184,0.14)');
    grid.setAttribute('stroke-width', '1');
    svg.appendChild(grid);

    const lbl = document.createElementNS(ns, 'text');
    lbl.setAttribute('x', String(pad.left - 8));
    lbl.setAttribute('y', String(y + 4));
    lbl.setAttribute('text-anchor', 'end');
    lbl.setAttribute('fill', '#64748B');
    lbl.setAttribute('font-size', '11');
    lbl.setAttribute('font-family', 'JetBrains Mono, monospace');
    lbl.textContent = String(Math.round(maxTx - (maxTx * i) / 2));
    svg.appendChild(lbl);
  }

  const stepX = blocks.length > 1 ? innerW / (blocks.length - 1) : 0;
  const pts = blocks.map((b, idx) => ({
    x: blocks.length > 1 ? pad.left + idx * stepX : pad.left + innerW / 2,
    y: pad.top + innerH - (b.transaction_count / maxTx) * innerH,
    block: b,
  }));

  if (pts.length > 1) {
    const areaPath = [
      `M ${pts[0].x} ${pad.top + innerH}`,
      ...pts.map((p) => `L ${p.x} ${p.y}`),
      `L ${pts[pts.length - 1].x} ${pad.top + innerH}`,
      'Z',
    ].join(' ');
    const area = document.createElementNS(ns, 'path');
    area.setAttribute('d', areaPath);
    area.setAttribute('fill', 'rgba(34,211,238,0.12)');
    svg.appendChild(area);

    const linePath = pts.map((p, i) => `${i === 0 ? 'M' : 'L'} ${p.x} ${p.y}`).join(' ');
    const line = document.createElementNS(ns, 'path');
    line.setAttribute('d', linePath);
    line.setAttribute('fill', 'none');
    line.setAttribute('stroke', '#22D3EE');
    line.setAttribute('stroke-width', '2');
    svg.appendChild(line);
  }

  for (const p of pts) {
    const label = document.createElementNS(ns, 'text');
    label.setAttribute('x', String(p.x));
    label.setAttribute('y', String(height - 10));
    label.setAttribute('text-anchor', 'middle');
    label.setAttribute('fill', '#94A3B8');
    label.setAttribute('font-size', '11');
    label.setAttribute('font-family', 'JetBrains Mono, monospace');
    label.textContent = `#${p.block.index}`;
    svg.appendChild(label);

    const dot = document.createElementNS(ns, 'circle');
    dot.setAttribute('cx', String(p.x));
    dot.setAttribute('cy', String(p.y));
    dot.setAttribute('r', '5');
    dot.setAttribute('fill', '#07090E');
    dot.setAttribute('stroke', '#22D3EE');
    dot.setAttribute('stroke-width', '2');
    dot.style.cursor = 'pointer';
    dot.addEventListener('mouseenter', () => {
      if (!tooltip) return;
      tooltip.hidden = false;
      tooltip.textContent = `Blok #${p.block.index} · ${p.block.transaction_count} tx · ${p.block.hash.slice(0, 10)}...`;
      tooltip.style.left = `${(p.x / width) * 100}%`;
      tooltip.style.top = `${(p.y / height) * 100}%`;
    });
    dot.addEventListener('mouseleave', () => {
      if (tooltip) tooltip.hidden = true;
    });
    dot.addEventListener('click', () => openBlockModal(p.block));
    svg.appendChild(dot);
  }
}

// ---------------------------------------------------------------------------
// Detail Modal (Tx Receipt & Block Proof)
// ---------------------------------------------------------------------------
function openDetailModal(title, rows) {
  const overlay = document.getElementById('detail-overlay');
  const titleEl = document.getElementById('detail-title');
  const bodyEl = document.getElementById('detail-body');
  if (!overlay || !titleEl || !bodyEl) return;

  titleEl.textContent = title;
  bodyEl.replaceChildren();
  for (const [key, value, mono = false, copyable = false] of rows) {
    const row = document.createElement('div');
    row.className = 'kv-row';
    const k = document.createElement('div');
    k.className = 'kv-key';
    k.textContent = key;
    const v = document.createElement('div');
    v.className = `kv-val${mono ? ' mono' : ''}`;
    v.textContent = value;
    row.appendChild(k);
    row.appendChild(v);

    if (copyable && value && value !== '-') {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'btn btn-ghost btn-sm';
      btn.style.marginTop = '6px';
      btn.textContent = `Salin ${key}`;
      btn.addEventListener('click', () => copyText(value, key));
      row.appendChild(btn);
    }
    bodyEl.appendChild(row);
  }
  overlay.classList.add('open');
}

function openTxModal(tx) {
  openDetailModal(`Bukti Transaksi #${tx.id}`, [
    ['Status', tx.status === 'confirmed' ? 'Terkonfirmasi dalam blok' : 'Menunggu konsensus SCP'],
    ['Pengirim', tx.sender_address, true, true],
    ['Penerima', tx.receiver_address, true, true],
    ['Nominal', `${formatNum(tx.amount, 4)} ${tx.currency}`, true],
    ['Memo', tx.memo || '-'],
    ['Hash SHA-256', tx.tx_hash || '-', true, Boolean(tx.tx_hash)],
    ['Waktu', formatTime(tx.timestamp)],
  ]);
}

function openBlockModal(block) {
  openDetailModal(`Detail Blok #${block.index}`, [
    ['Hash Blok (SHA-256)', block.hash, true, true],
    ['Previous Hash', block.previous_hash, true, true],
    ['Nonce', String(block.nonce), true],
    ['Jumlah Transaksi', String(block.transaction_count), true],
    ['ID Transaksi', block.transactions.length ? block.transactions.map((id) => `#${id}`).join(', ') : 'Tidak ada transaksi', true],
    ['Waktu Finalisasi', formatTime(block.timestamp)],
    ['Catatan', block.note || 'Blok konsensus standar'],
  ]);
}

// ---------------------------------------------------------------------------
// Command Palette (Ctrl/Cmd + K)
// ---------------------------------------------------------------------------
const COMMANDS = [
  { label: 'Buka Observatorium', hint: 'Navigasi', run: () => switchView('observatorium') },
  { label: 'Buka Dompet SCP', hint: 'Navigasi', run: () => switchView('dompet') },
  { label: 'Buka Konsensus & Penjelajah Blok', hint: 'Navigasi', run: () => switchView('konsensus') },
  { label: 'Buka Buku Besar Transaksi', hint: 'Navigasi', run: () => switchView('buku-besar') },
  { label: 'Buka Laboratorium Kriptografi', hint: 'Navigasi', run: () => switchView('kriptografi') },
  {
    label: 'Buat Akun Stellar Baru (G...)',
    hint: 'Aksi',
    run: () => {
      switchView('dompet');
      document.getElementById('new-identity')?.focus();
    },
  },
  {
    label: 'Jalankan Putaran Konsensus SCP',
    hint: 'Aksi',
    run: () => {
      switchView('observatorium');
      runScpRound();
    },
  },
  {
    label: 'Validasi Integritas Rantai Blok',
    hint: 'Aksi',
    run: () => validateChain(),
  },
];

function renderCommandList(filter = '') {
  const listEl = document.getElementById('cmd-list');
  if (!listEl) return;
  listEl.replaceChildren();
  const q = filter.trim().toLowerCase();
  const matches = COMMANDS.filter((c) => !q || c.label.toLowerCase().includes(q));
  for (const cmd of matches) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'cmd-item';
    const left = document.createElement('span');
    left.textContent = cmd.label;
    const right = document.createElement('span');
    right.className = 'text-dim';
    right.style.fontSize = '0.78rem';
    right.textContent = cmd.hint;
    btn.appendChild(left);
    btn.appendChild(right);
    btn.addEventListener('click', () => {
      closeCommandPalette();
      cmd.run();
    });
    listEl.appendChild(btn);
  }
}

function openCommandPalette() {
  const overlay = document.getElementById('cmd-overlay');
  const input = document.getElementById('cmd-input');
  if (!overlay) return;
  renderCommandList('');
  overlay.classList.add('open');
  if (input) {
    input.value = '';
    window.setTimeout(() => input.focus(), 20);
  }
}

function closeCommandPalette() {
  document.getElementById('cmd-overlay')?.classList.remove('open');
}

// ---------------------------------------------------------------------------
// SCP Consensus Round Simulation (connected to real /api/blockchain/mine)
// ---------------------------------------------------------------------------
async function runScpRound() {
  if (state.scpRunning) return;
  state.scpRunning = true;
  const phases = ['nominate', 'prepare', 'commit', 'externalize'];
  const statusEl = document.getElementById('mesh-status');
  const phaseEls = Array.from(document.querySelectorAll('#scp-phase-list .phase-step'));
  const btn = document.getElementById('run-scp-btn');
  if (btn) btn.disabled = true;

  const labels = [
    'Nominasi: Validator mengusulkan himpunan transaksi pending...',
    'Persiapan: Irisan kuorum bertukar pesan ballot...',
    'Komit: Kuorum federasi mengunci nilai blok kandidat...',
    'Finalisasi: Memublikasikan blok SHA-256 ke seluruh node...',
  ];

  try {
    for (let i = 0; i < phases.length; i++) {
      state.scpPhase = i;
      phaseEls.forEach((el, idx) => {
        el.classList.remove('active', 'done');
        if (idx < i) el.classList.add('done');
        else if (idx === i) el.classList.add('active');
      });
      if (statusEl) statusEl.textContent = labels[i];
      spawnScpBeams(i);
      await new Promise((r) => window.setTimeout(r, REDUCED_MOTION ? 120 : 650));
    }

    const res = await apiFetch('/api/blockchain/mine', { method: 'POST' });
    phaseEls.forEach((el) => {
      el.classList.remove('active');
      el.classList.add('done');
    });
    if (statusEl) {
      statusEl.textContent = `Blok #${res.block.index} difinalisasi (${res.block.transaction_count} transaksi terkonfirmasi).`;
    }
    toast(`Blok #${res.block.index} berhasil difinalisasi oleh kuorum SCP.`);
    await refreshAllData();
  } catch (err) {
    if (statusEl) statusEl.textContent = `Putaran konsensus gagal: ${err.message}`;
    toast(err.message, 'err');
  } finally {
    state.scpRunning = false;
    if (btn) btn.disabled = false;
  }
}

async function validateChain() {
  try {
    const res = await apiFetch('/api/blockchain/validate', { method: 'POST' });
    const msg = res.valid
      ? `Integritas valid: seluruh ${res.length} blok terhubung konsisten melalui SHA-256.`
      : `Peringatan: ditemukan ketidaksesuaian tautan hash pada rantai (${res.length} blok).`;
    showInline('consensus-msg', msg, !res.valid);
    toast(msg, res.valid ? 'ok' : 'err');
  } catch (err) {
    toast(err.message, 'err');
  }
}

// ---------------------------------------------------------------------------
// Background Parallax Galaxy Starfield Canvas
// ---------------------------------------------------------------------------
function initGalaxyCanvas() {
  const canvas = document.getElementById('galaxy-canvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  let width = 0;
  let height = 0;
  let pointerX = 0.5;
  let pointerY = 0.5;
  const stars = [];

  function resize() {
    width = canvas.width = window.innerWidth;
    height = canvas.height = window.innerHeight;
    stars.length = 0;
    const count = Math.min(180, Math.floor((width * height) / 9500));
    for (let i = 0; i < count; i++) {
      stars.push({
        x: Math.random() * width,
        y: Math.random() * height,
        r: Math.random() * 1.45 + 0.35,
        depth: Math.random() * 0.8 + 0.2,
        alpha: Math.random() * 0.55 + 0.2,
        tint: i % 9 === 0 ? '34,211,238' : i % 13 === 0 ? '245,158,11' : '226,232,240',
        twinkle: Math.random() * Math.PI * 2,
      });
    }
  }

  function draw(t) {
    ctx.clearRect(0, 0, width, height);

    // Subtle deep-space nebula veil
    const grad = ctx.createRadialGradient(
      width * 0.72,
      height * 0.18,
      20,
      width * 0.72,
      height * 0.18,
      Math.max(width, height) * 0.65
    );
    grad.addColorStop(0, 'rgba(34, 211, 238, 0.055)');
    grad.addColorStop(0.5, 'rgba(15, 23, 42, 0.04)');
    grad.addColorStop(1, 'rgba(7, 9, 14, 0)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, width, height);

    const offsetX = (pointerX - 0.5) * 28;
    const offsetY = (pointerY - 0.5) * 20;

    for (const s of stars) {
      const px = (s.x + offsetX * s.depth + width) % width;
      const py = (s.y + offsetY * s.depth + height) % height;
      const twinkle = REDUCED_MOTION ? 1 : 0.75 + 0.25 * Math.sin(t * 0.0012 + s.twinkle);
      ctx.beginPath();
      ctx.arc(px, py, s.r, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(${s.tint}, ${(s.alpha * twinkle).toFixed(3)})`;
      ctx.fill();
    }

    if (!REDUCED_MOTION) {
      window.requestAnimationFrame(draw);
    }
  }

  resize();
  window.addEventListener('resize', resize);
  if (!REDUCED_MOTION) {
    window.addEventListener(
      'pointermove',
      (e) => {
        pointerX = e.clientX / Math.max(1, width);
        pointerY = e.clientY / Math.max(1, height);
      },
      { passive: true }
    );
  }
  window.requestAnimationFrame(draw);
}

// ---------------------------------------------------------------------------
// Interactive SCP Orbital Mesh Canvas
// ---------------------------------------------------------------------------
let meshCanvas;
let meshCtx;
let meshPositions = [];

function resizeMeshCanvas() {
  if (!meshCanvas) return;
  const rect = meshCanvas.getBoundingClientRect();
  if (rect.width === 0 || rect.height === 0) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  meshCanvas.width = rect.width * dpr;
  meshCanvas.height = rect.height * dpr;
  meshCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
}

function updateMeshNodeCount() {
  const el = document.getElementById('mesh-node-count');
  if (el) el.textContent = `${state.nodes.length} node`;
}

function spawnScpBeams(phaseIdx) {
  if (meshPositions.length < 2) return;
  const color = phaseIdx === 3 ? '#10B981' : phaseIdx >= 1 ? '#F59E0B' : '#22D3EE';
  for (let i = 0; i < meshPositions.length; i++) {
    for (let j = i + 1; j < meshPositions.length; j++) {
      state.scpBeams.push({
        from: i,
        to: j,
        progress: 0,
        speed: 0.018 + Math.random() * 0.018,
        color,
      });
    }
  }
}

function renderSelectedNodeInspector() {
  const box = document.getElementById('selected-node-inspector');
  if (!box) return;
  box.replaceChildren();

  const heading = document.createElement('div');
  heading.className = 'kpi-label';
  heading.textContent = 'Inspektor Node Validator';
  box.appendChild(heading);

  const node = state.nodes.find((n) => n.id === state.selectedNodeId);
  if (!node) {
    const p = document.createElement('p');
    p.className = 'text-muted';
    p.style.fontSize = '0.84rem';
    p.style.margin = '6px 0 0';
    p.textContent = 'Pilih salah satu node pada peta orbit di sebelah kanan untuk melihat rincian region dan ambang kuorumnya.';
    box.appendChild(p);
    return;
  }

  const others = state.nodes.filter((n) => n.id !== node.id);
  const rows = [
    ['Nama Node', node.name],
    ['ID Node', node.id, true],
    ['Region', node.region, true],
    ['Protokol', 'SCP (Federated Byzantine Agreement)'],
    ['Irisan Kuorum', others.length ? others.map((o) => o.id).join(', ') : 'Node tunggal', true],
  ];
  for (const [k, v, mono] of rows) {
    const r = document.createElement('div');
    r.className = 'kv-row';
    r.style.padding = '8px 0';
    const ke = document.createElement('div');
    ke.className = 'kv-key';
    ke.textContent = k;
    const ve = document.createElement('div');
    ve.className = `kv-val${mono ? ' mono' : ''}`;
    ve.style.fontSize = '0.82rem';
    ve.textContent = v;
    r.appendChild(ke);
    r.appendChild(ve);
    box.appendChild(r);
  }
}

function initMeshCanvas() {
  meshCanvas = document.getElementById('scp-mesh-canvas');
  if (!meshCanvas) return;
  meshCtx = meshCanvas.getContext('2d');
  if (!meshCtx) return;

  let angleOffset = 0;

  function drawMesh() {
    const rect = meshCanvas.getBoundingClientRect();
    const w = rect.width;
    const h = rect.height;
    if (w > 0 && h > 0) {
      meshCtx.clearRect(0, 0, w, h);
      const cx = w / 2;
      const cy = h / 2;
      const rx = Math.min(w * 0.36, 260) * state.meshZoom;
      const ry = Math.min(h * 0.32, 160) * state.meshZoom;

      const showOrbits = document.getElementById('layer-orbits')?.checked ?? true;
      const showQuorum = document.getElementById('layer-quorum')?.checked ?? true;
      const showBeams = document.getElementById('layer-beams')?.checked ?? true;

      if (showOrbits) {
        for (const mult of [0.55, 1.0, 1.28]) {
          meshCtx.beginPath();
          meshCtx.ellipse(cx, cy, rx * mult, ry * mult, 0, 0, Math.PI * 2);
          meshCtx.strokeStyle = 'rgba(148, 163, 184, 0.14)';
          meshCtx.lineWidth = 1;
          meshCtx.stroke();
        }
      }

      // Compute orbital validator positions
      const count = state.nodes.length;
      meshPositions = state.nodes.map((node, i) => {
        const theta = angleOffset + (i / Math.max(1, count)) * Math.PI * 2 - Math.PI / 2;
        return {
          x: cx + Math.cos(theta) * rx,
          y: cy + Math.sin(theta) * ry,
          node,
        };
      });

      // Central SCP consensus core
      meshCtx.beginPath();
      meshCtx.arc(cx, cy, 18, 0, Math.PI * 2);
      meshCtx.fillStyle = '#0D121C';
      meshCtx.fill();
      meshCtx.strokeStyle = state.scpRunning ? '#F59E0B' : '#22D3EE';
      meshCtx.lineWidth = 1.5;
      meshCtx.stroke();

      meshCtx.fillStyle = '#F1F5F9';
      meshCtx.font = '600 10px JetBrains Mono, monospace';
      meshCtx.textAlign = 'center';
      meshCtx.textBaseline = 'middle';
      meshCtx.fillText('SCP', cx, cy);

      // Quorum slice connections
      if (showQuorum) {
        for (let i = 0; i < meshPositions.length; i++) {
          const a = meshPositions[i];
          meshCtx.beginPath();
          meshCtx.moveTo(cx, cy);
          meshCtx.lineTo(a.x, a.y);
          meshCtx.strokeStyle = 'rgba(34, 211, 238, 0.18)';
          meshCtx.lineWidth = 1;
          meshCtx.stroke();

          for (let j = i + 1; j < meshPositions.length; j++) {
            const b = meshPositions[j];
            const isSelected =
              state.selectedNodeId === a.node.id || state.selectedNodeId === b.node.id;
            meshCtx.beginPath();
            meshCtx.moveTo(a.x, a.y);
            meshCtx.lineTo(b.x, b.y);
            meshCtx.strokeStyle = isSelected
              ? 'rgba(34, 211, 238, 0.6)'
              : 'rgba(148, 163, 184, 0.16)';
            meshCtx.lineWidth = isSelected ? 1.5 : 1;
            meshCtx.stroke();
          }
        }
      }

      // Animated consensus beams
      if (showBeams && state.scpBeams.length > 0) {
        const nextBeams = [];
        for (const beam of state.scpBeams) {
          const from = meshPositions[beam.from];
          const to = meshPositions[beam.to];
          if (!from || !to) continue;
          const bx = from.x + (to.x - from.x) * beam.progress;
          const by = from.y + (to.y - from.y) * beam.progress;
          meshCtx.beginPath();
          meshCtx.arc(bx, by, 3.2, 0, Math.PI * 2);
          meshCtx.fillStyle = beam.color;
          meshCtx.fill();
          beam.progress += beam.speed;
          if (beam.progress < 1) nextBeams.push(beam);
        }
        state.scpBeams = nextBeams;
      }

      // Draw validator nodes
      for (const p of meshPositions) {
        const selected = p.node.id === state.selectedNodeId;
        meshCtx.beginPath();
        meshCtx.arc(p.x, p.y, selected ? 11 : 8, 0, Math.PI * 2);
        meshCtx.fillStyle = selected ? '#22D3EE' : '#0D121C';
        meshCtx.fill();
        meshCtx.strokeStyle = selected ? '#F1F5F9' : '#22D3EE';
        meshCtx.lineWidth = selected ? 2 : 1.5;
        meshCtx.stroke();

        meshCtx.fillStyle = '#F1F5F9';
        meshCtx.font = '500 11px Plus Jakarta Sans, sans-serif';
        meshCtx.textAlign = 'center';
        meshCtx.textBaseline = 'top';
        meshCtx.fillText(p.node.name.split(' ').slice(0, 2).join(' '), p.x, p.y + 14);

        meshCtx.fillStyle = '#94A3B8';
        meshCtx.font = '400 10px JetBrains Mono, monospace';
        meshCtx.fillText(p.node.region, p.x, p.y + 28);
      }

      if (!REDUCED_MOTION) {
        angleOffset += state.scpRunning ? 0.0055 : 0.0014;
      }
    }

    window.requestAnimationFrame(drawMesh);
  }

  meshCanvas.addEventListener('pointermove', (e) => {
    const rect = meshCanvas.getBoundingClientRect();
    const nx = ((e.clientX - rect.left) / Math.max(1, rect.width) - 0.5) * 2;
    const ny = ((e.clientY - rect.top) / Math.max(1, rect.height) - 0.5) * 2;
    const el = document.getElementById('mesh-coords');
    if (el) el.textContent = `Koordinat orbit: ${nx.toFixed(2)}, ${ny.toFixed(2)}`;
  });

  meshCanvas.addEventListener('click', (e) => {
    const rect = meshCanvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    const hit = meshPositions.find((p) => Math.hypot(p.x - x, p.y - y) <= 22);
    if (hit) {
      state.selectedNodeId = hit.node.id;
      renderSelectedNodeInspector();
      toast(`Validator dipilih: ${hit.node.name}`);
    }
  });

  meshCanvas.addEventListener(
    'wheel',
    (e) => {
      e.preventDefault();
      state.meshZoom = Math.max(0.7, Math.min(1.4, state.meshZoom - e.deltaY * 0.0008));
    },
    { passive: false }
  );

  document.getElementById('reset-mesh-btn')?.addEventListener('click', () => {
    state.meshZoom = 1;
    state.selectedNodeId = null;
    renderSelectedNodeInspector();
  });

  resizeMeshCanvas();
  window.addEventListener('resize', resizeMeshCanvas);
  window.requestAnimationFrame(drawMesh);
}

// ---------------------------------------------------------------------------
// Auth UI
// ---------------------------------------------------------------------------
function updateAuthUI() {
  const summary = document.getElementById('auth-summary');
  const logoutBtn = document.getElementById('logout-btn');
  const profInput = document.getElementById('profile-username');
  const user = getStoredUser();

  if (user && getToken()) {
    if (summary) summary.textContent = `Masuk sebagai ${user.username} (${user.email}).`;
    if (logoutBtn) logoutBtn.hidden = false;
    if (profInput) profInput.value = user.username;
  } else {
    if (summary) summary.textContent = 'Belum masuk. Daftar atau masuk untuk mendapatkan token sesi JWT.';
    if (logoutBtn) logoutBtn.hidden = true;
  }
}

// ---------------------------------------------------------------------------
// Browser Web Crypto API SHA-256 Live Hasher
// ---------------------------------------------------------------------------
async function updateLiveSha256() {
  const input = document.getElementById('sha-input');
  const output = document.getElementById('sha-output');
  if (!input || !output) return;
  try {
    const bytes = new TextEncoder().encode(input.value);
    const digest = await window.crypto.subtle.digest('SHA-256', bytes);
    const hex = Array.from(new Uint8Array(digest))
      .map((b) => b.toString(16).padStart(2, '0'))
      .join('');
    output.value = hex;
  } catch {
    output.value = 'Web Crypto API tidak tersedia di lingkungan ini.';
  }
}

// ---------------------------------------------------------------------------
// Event Wiring
// ---------------------------------------------------------------------------
document.addEventListener('DOMContentLoaded', () => {
  initGalaxyCanvas();
  initMeshCanvas();
  updateAuthUI();
  updateLiveSha256();

  const initialHash = window.location.hash.replace('#', '');
  if (VALID_VIEWS.has(initialHash)) {
    switchView(initialHash, false);
  }
  window.addEventListener('hashchange', () => {
    const h = window.location.hash.replace('#', '');
    if (VALID_VIEWS.has(h)) switchView(h, false);
  });

  // Navigation buttons
  document.querySelectorAll('[data-nav]').forEach((el) => {
    el.addEventListener('click', (e) => {
      e.preventDefault();
      switchView(el.dataset.nav);
    });
  });

  document.getElementById('topbar-cta')?.addEventListener('click', () => {
    switchView('dompet');
    document.getElementById('new-identity')?.focus();
  });

  document.querySelector('[data-action="go-create-wallet"]')?.addEventListener('click', () => {
    switchView('dompet');
    document.getElementById('new-identity')?.focus();
  });

  // Wallet action tabs
  document.querySelectorAll('[data-wallet-tab]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const target = btn.dataset.walletTab;
      document.querySelectorAll('[data-wallet-tab]').forEach((b) =>
        b.classList.toggle('active', b === btn)
      );
      document.querySelectorAll('[data-wallet-pane]').forEach((p) =>
        p.classList.toggle('active', p.dataset.walletPane === target)
      );
    });
  });

  // Auth tabs
  document.querySelectorAll('[data-auth-tab]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const target = btn.dataset.authTab;
      document.querySelectorAll('[data-auth-tab]').forEach((b) =>
        b.classList.toggle('active', b === btn)
      );
      document.querySelectorAll('[data-auth-pane]').forEach((p) =>
        p.classList.toggle('active', p.dataset.authPane === target)
      );
    });
  });

  // Copy active address
  document.getElementById('copy-active-addr')?.addEventListener('click', () => {
    copyText(state.activeWalletAddress, 'Alamat Stellar');
  });

  // SCP Consensus buttons
  document.getElementById('run-scp-btn')?.addEventListener('click', runScpRound);
  document.getElementById('mine-block-btn')?.addEventListener('click', runScpRound);
  document.getElementById('validate-chain-btn')?.addEventListener('click', validateChain);

  // Create account
  document.getElementById('create-account-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    const identity = document.getElementById('new-identity').value.trim();
    try {
      const data = await apiFetch('/create-account', {
        method: 'POST',
        body: JSON.stringify({ user_identity: identity }),
      });
      applyAddressToForms(data.account.address, identity);
      showInline(
        'create-account-msg',
        `Akun Stellar SCP berhasil dibuat: ${data.account.address}`
      );
      toast(`Dompet ${identity} siap digunakan.`);
      await refreshAllData();
    } catch (err) {
      showInline('create-account-msg', err.message, true);
    }
  });

  // Transfer
  document.getElementById('transfer-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    const from = document.getElementById('tx-from').value.trim();
    const to = document.getElementById('tx-to').value.trim();
    const amount = Number(document.getElementById('tx-amount').value);
    const memo = document.getElementById('tx-memo').value.trim();
    try {
      const data = await apiFetch('/api/transfer', {
        method: 'POST',
        body: JSON.stringify({ from_address: from, to_address: to, amount, memo }),
      });
      showInline(
        'transfer-msg',
        `${data.message} Saldo pengirim tersisa: ${formatNum(data.sender_balance, 2)} PI.`
      );
      toast(`Transfer ${formatNum(amount, 2)} PI masuk antrean konsensus.`);
      await refreshAllData();
    } catch (err) {
      showInline('transfer-msg', err.message, true);
    }
  });

  // Deposit
  document.getElementById('deposit-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    const addr = document.getElementById('dep-addr').value.trim();
    const amount = Number(document.getElementById('dep-amount').value);
    try {
      const data = await apiFetch('/deposit-funds', {
        method: 'POST',
        body: JSON.stringify({ account_address: addr, amount }),
      });
      showInline(
        'deposit-msg',
        `Deposit berhasil. Saldo terbaru: ${formatNum(data.balance, 2)} PI.`
      );
      toast(`Deposit ${formatNum(amount, 2)} PI berhasil.`);
      await refreshAllData();
    } catch (err) {
      showInline('deposit-msg', err.message, true);
    }
  });

  // Withdraw
  document.getElementById('withdraw-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    const addr = document.getElementById('wd-addr').value.trim();
    const amount = Number(document.getElementById('wd-amount').value);
    try {
      const data = await apiFetch('/withdraw-funds', {
        method: 'POST',
        body: JSON.stringify({ account_address: addr, amount }),
      });
      showInline(
        'withdraw-msg',
        `Penarikan berhasil. Saldo terbaru: ${formatNum(data.balance, 2)} PI.`
      );
      toast(`Penarikan ${formatNum(amount, 2)} PI berhasil.`);
      await refreshAllData();
    } catch (err) {
      showInline('withdraw-msg', err.message, true);
    }
  });

  // Check balance
  document.getElementById('balance-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    const addr = document.getElementById('bal-addr').value.trim();
    try {
      const data = await apiFetch(`/get-balance?account_address=${encodeURIComponent(addr)}`);
      showInline('balance-msg', `Saldo terverifikasi: ${formatNum(data.balance, 4)} PI`);
    } catch (err) {
      showInline('balance-msg', err.message, true);
    }
  });

  // Converter inputs
  document.getElementById('conv-amount')?.addEventListener('input', renderConverter);
  document.getElementById('conv-from')?.addEventListener('change', renderConverter);

  // Register / Login / Profile
  document.getElementById('register-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    try {
      const data = await apiFetch('/api/register', {
        method: 'POST',
        body: JSON.stringify({
          username: document.getElementById('reg-username').value.trim(),
          email: document.getElementById('reg-email').value.trim(),
          password: document.getElementById('reg-password').value,
        }),
      });
      setSession(data.access_token, data.user);
      updateAuthUI();
      applyAddressToForms(data.account.address, data.user.username);
      showInline('register-msg', `Akun terdaftar. Alamat Stellar: ${data.account.address}`);
      toast(`Selamat datang, ${data.user.username}.`);
      await refreshAllData();
    } catch (err) {
      showInline('register-msg', err.message, true);
    }
  });

  document.getElementById('login-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    try {
      const data = await apiFetch('/api/login', {
        method: 'POST',
        body: JSON.stringify({
          username: document.getElementById('login-identifier').value.trim(),
          password: document.getElementById('login-password').value,
        }),
      });
      setSession(data.access_token, data.user);
      updateAuthUI();
      showInline('login-msg', `Berhasil masuk sebagai ${data.user.username}.`);
      toast(`Sesi aktif untuk ${data.user.username}.`);
    } catch (err) {
      showInline('login-msg', err.message, true);
    }
  });

  document.getElementById('settings-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    try {
      const data = await apiFetch('/api/settings', {
        method: 'PUT',
        body: JSON.stringify({
          username: document.getElementById('profile-username').value.trim(),
        }),
      });
      setSession(getToken(), data.user);
      updateAuthUI();
      showInline('profile-msg', `Username diperbarui menjadi ${data.user.username}.`);
      await refreshAllData();
    } catch (err) {
      showInline('profile-msg', err.message, true);
    }
  });

  document.getElementById('logout-btn')?.addEventListener('click', () => {
    clearSession();
    updateAuthUI();
    toast('Sesi ditutup.');
  });

  // Register validator node
  document.getElementById('register-node-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    try {
      const node = await apiFetch('/api/nodes/register', {
        method: 'POST',
        body: JSON.stringify({
          name: document.getElementById('node-name').value.trim(),
          url: document.getElementById('node-url').value.trim(),
          region: document.getElementById('node-region').value,
        }),
      });
      document.getElementById('register-node-form').reset();
      showInline('consensus-msg', `Node ${node.name} berhasil bergabung ke jaringan kuorum.`);
      toast(`Validator ${node.name} ditambahkan.`);
      await refreshAllData();
    } catch (err) {
      showInline('consensus-msg', err.message, true);
    }
  });

  // Ledger filtering & export
  document.querySelectorAll('[data-tx-filter]').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.txFilter = btn.dataset.txFilter;
      document.querySelectorAll('[data-tx-filter]').forEach((b) =>
        b.classList.toggle('active', b === btn)
      );
      renderTransactionsTable();
    });
  });

  document.getElementById('tx-search')?.addEventListener('input', (e) => {
    state.txSearch = e.target.value;
    renderTransactionsTable();
  });

  document.getElementById('export-json-btn')?.addEventListener('click', () => {
    const blob = new Blob([JSON.stringify(state.transactions, null, 2)], {
      type: 'application/json',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'pinexus-ledger.json';
    a.click();
    URL.revokeObjectURL(url);
    toast('Buku besar JSON diunduh.');
  });

  // Cryptography Lab: StrKey Inspector
  async function runInspectAddress() {
    const addr = document.getElementById('inspect-addr-input').value.trim();
    try {
      const res = await apiFetch(`/api/crypto/inspect-address?address=${encodeURIComponent(addr)}`);
      showInline('inspect-result-msg', res.reason, !res.valid);
      const grid = document.getElementById('inspect-byte-grid');
      if (grid) grid.hidden = false;
      document.getElementById('byte-version').textContent = res.version_byte_hex || '-';
      document.getElementById('byte-length').textContent = `${res.length} karakter`;
      document.getElementById('byte-crc-actual').textContent = res.actual_crc16_hex || '-';
      document.getElementById('byte-crc-expected').textContent = res.expected_crc16_hex || '-';
      document.getElementById('byte-pubkey').textContent = res.public_key_hex || '-';
    } catch (err) {
      showInline('inspect-result-msg', err.message, true);
    }
  }

  document.getElementById('inspect-addr-form')?.addEventListener('submit', (e) => {
    e.preventDefault();
    runInspectAddress();
  });

  document.getElementById('tamper-addr-btn')?.addEventListener('click', () => {
    const input = document.getElementById('inspect-addr-input');
    if (!input || !input.value) return;
    const v = input.value.trim();
    const last = v.slice(-1);
    input.value = v.slice(0, -1) + (last === 'A' ? 'B' : 'A');
    runInspectAddress();
  });

  document.getElementById('sample-addr-btn')?.addEventListener('click', () => {
    const input = document.getElementById('inspect-addr-input');
    if (!input || state.accounts.length === 0) return;
    input.value = state.accounts[0].address;
    runInspectAddress();
  });

  // Cryptography Lab: Ed25519 Sign & Verify
  document.getElementById('sign-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    const message = document.getElementById('sign-message').value;
    try {
      const data = await apiFetch('/api/crypto/sign-demo', {
        method: 'POST',
        body: JSON.stringify({ message }),
      });
      state.lastSignBundle = data;
      document.getElementById('sig-address-out').value = data.stellar_address;
      document.getElementById('sig-hex-out').value = data.signature_hex;
      document.getElementById('verify-sig-btn').disabled = false;
      showInline('sign-verify-msg', 'Pesan berhasil ditandatangani dengan kunci Ed25519 baru.');
    } catch (err) {
      showInline('sign-verify-msg', err.message, true);
    }
  });

  document.getElementById('verify-sig-btn')?.addEventListener('click', async () => {
    if (!state.lastSignBundle) return;
    try {
      const message = document.getElementById('sign-message').value;
      const signatureHex = document.getElementById('sig-hex-out').value.trim();
      const res = await apiFetch('/api/crypto/verify-signature', {
        method: 'POST',
        body: JSON.stringify({
          public_key_spki_pem: state.lastSignBundle.public_key_spki_pem,
          message,
          signature_hex: signatureHex,
        }),
      });
      showInline(
        'sign-verify-msg',
        res.valid
          ? 'Verifikasi valid: tanda tangan Ed25519 cocok dengan pesan dan alamat publik.'
          : 'Verifikasi gagal: pesan atau tanda tangan telah berubah.',
        !res.valid
      );
    } catch (err) {
      showInline('sign-verify-msg', err.message, true);
    }
  });

  // Live SHA-256
  document.getElementById('sha-input')?.addEventListener('input', updateLiveSha256);
  document.getElementById('copy-sha-btn')?.addEventListener('click', () => {
    copyText(document.getElementById('sha-output').value, 'Digest SHA-256');
  });

  // Modals & Command Palette
  document.getElementById('detail-close')?.addEventListener('click', () => {
    document.getElementById('detail-overlay')?.classList.remove('open');
  });
  document.getElementById('detail-overlay')?.addEventListener('click', (e) => {
    if (e.target.id === 'detail-overlay') e.currentTarget.classList.remove('open');
  });

  document.getElementById('cmd-close')?.addEventListener('click', closeCommandPalette);
  document.getElementById('footer-cmd-btn')?.addEventListener('click', openCommandPalette);
  document.getElementById('cmd-overlay')?.addEventListener('click', (e) => {
    if (e.target.id === 'cmd-overlay') closeCommandPalette();
  });
  document.getElementById('cmd-input')?.addEventListener('input', (e) => {
    renderCommandList(e.target.value);
  });

  document.addEventListener('keydown', (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
      e.preventDefault();
      openCommandPalette();
    } else if (e.key === 'Escape') {
      closeCommandPalette();
      document.getElementById('detail-overlay')?.classList.remove('open');
    }
  });

  refreshAllData();
});
