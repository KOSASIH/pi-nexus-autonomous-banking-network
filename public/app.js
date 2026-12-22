const TOKEN_KEY = 'pinexus_token';
const USER_KEY = 'pinexus_user';
const SIDEBAR_KEY = 'pinexus_sidebar_collapsed';
const REDUCED_MOTION = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

const state = {
  view: 'observatorium',
  analytics: null,
  accounts: [],
  transactions: [],
  blocks: [],
  nodes: [],
  loans: [],
  escrows: [],
  riskData: null,
  goals: [],
  compliance: null,
  aegisMetrics: null,
  cacheEntries: [],
  persistence: null,
  proposals: [],
  impactPools: [],
  impactStakes: [],
  swapHistory: [],
  bridgeTransfers: [],
  identities: [],
  rbacMatrix: null,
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
  predictive: null,
  automationRules: [],
  lastZkpBundle: null,
  lastLamportBundle: null,
  multisigVaults: [],
  multisigProposals: [],
  oracleFeeds: [],
  insurancePolicies: [],
  lastAudit: null,
  auditHistory: [],
  royaltyContracts: [],
  royaltyDistributions: [],
  lastBench: null,
  ammPools: [],
  events: [],
  unreadEvents: 0,
  webhooks: [],
  webhookDeliveries: [],
  founderData: null,
  vestingData: { summary: null, schedules: [] },
  batchHistory: [],
  invoicesData: { summary: null, invoices: [] },
  contacts: [],
  merkleBlocks: [],
  currentMerkle: null,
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
// View Navigation & Sleek Sidebar Controller
// ---------------------------------------------------------------------------
const VIEW_TITLES = {
  observatorium: 'Observatorium',
  dompet: 'Dompet SCP',
  founder: 'Founder Vault',
  kontak: 'Buku Alamat SCP',
  konsensus: 'Konsensus',
  'buku-besar': 'Buku Besar',
  pinjaman: 'Pinjaman & Escrow',
  risiko: 'Deteksi Risiko',
  keuangan: 'Tujuan Keuangan',
  kepatuhan: 'PSD2 & GDPR',
  'tata-kelola': 'Tata Kelola DAO',
  jembatan: 'Swap & Bridge',
  identitas: 'DID & Akses',
  kriptografi: 'Kriptografi',
  analitik: 'Analitik Prediktif',
  otomasi: 'Otomasi Otonom',
  multisig: 'Vault Multi-Sig',
  oracle: 'Oracle & Asuransi',
  royalti: 'Royalti & Split',
  likuiditas: 'Likuiditas AMM',
  vesting: 'Vesting & Kunci',
  batch: 'Batch Payout',
  tagihan: 'Tagihan Pi',
  kuantum: 'Lab Kuantum & ZKP',
  audit: 'Audit Keamanan',
  merkle: 'Bukti Merkle',
  beban: 'Uji Beban & Kinerja',
  notifikasi: 'Notifikasi & Webhook',
  aegispi: 'AegisPi',
};

const VALID_VIEWS = new Set(Object.keys(VIEW_TITLES));

function closeMobileSidebar() {
  document.getElementById('sidebar')?.classList.remove('mobile-open');
  document.getElementById('sidebar-backdrop')?.classList.remove('open');
}

function applySidebarCollapsed(collapsed) {
  const shell = document.getElementById('app-shell');
  const toggleBtn = document.getElementById('sidebar-toggle');
  if (shell) shell.classList.toggle('sidebar-collapsed', collapsed);
  if (toggleBtn) {
    toggleBtn.setAttribute('aria-label', collapsed ? 'Perluas sidebar' : 'Ciutkan sidebar');
    toggleBtn.setAttribute('aria-expanded', String(!collapsed));
  }
  try {
    localStorage.setItem(SIDEBAR_KEY, collapsed ? '1' : '0');
  } catch {
    // ignore storage limits
  }
  if (state.view === 'observatorium') {
    window.setTimeout(() => {
      resizeMeshCanvas();
      renderBlockChart();
    }, 220);
  }
}

function switchView(viewName, updateHash = true) {
  const target = VALID_VIEWS.has(viewName) ? viewName : 'observatorium';
  state.view = target;

  document.querySelectorAll('.view').forEach((sec) => {
    sec.classList.toggle('active', sec.dataset.view === target);
  });
  document.querySelectorAll('.sidebar-item[data-nav]').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.nav === target);
  });

  const breadcrumb = document.getElementById('active-breadcrumb');
  if (breadcrumb) {
    breadcrumb.textContent = VIEW_TITLES[target] || 'Observatorium';
  }

  closeMobileSidebar();

  if (updateHash && window.location.hash !== `#${target}`) {
    window.history.replaceState(null, '', `#${target}`);
  }
  window.scrollTo({ top: 0, behavior: REDUCED_MOTION ? 'auto' : 'smooth' });

  if (target === 'observatorium') {
    resizeMeshCanvas();
    renderBlockChart();
  } else if (target === 'analitik') {
    renderPredictiveView();
  } else if (target === 'kuantum') {
    const hexEl = document.getElementById('entropy-hex');
    if (hexEl && hexEl.textContent === '-') fetchEntropy();
  } else if (target === 'audit') {
    if (!state.lastAudit) runSecurityAudit();
  }
}

// ---------------------------------------------------------------------------
// Live Data Loading & Rendering
// ---------------------------------------------------------------------------
async function refreshLoansAndEscrows() {
  try {
    const [loans, escrows] = await Promise.all([
      apiFetch('/api/loans'),
      apiFetch('/api/escrows'),
    ]);
    state.loans = loans;
    state.escrows = escrows;
    renderLoansTable();
    renderEscrowsTable();
  } catch (err) {
    toast(err.message || 'Gagal memuat pinjaman dan escrow.', 'err');
  }
}

async function refreshRisk() {
  try {
    const riskData = await apiFetch('/api/risk/alerts');
    state.riskData = riskData;
    renderRiskView();
  } catch (err) {
    toast(err.message || 'Gagal memindai risiko transaksi.', 'err');
  }
}

async function refreshGoals() {
  try {
    const goals = await apiFetch('/api/goals');
    state.goals = goals;
    renderGoalsList();
  } catch (err) {
    toast(err.message || 'Gagal memuat tujuan keuangan.', 'err');
  }
}

async function refreshCompliance() {
  try {
    const compliance = await apiFetch('/api/compliance/gdpr/audit');
    state.compliance = compliance;
    renderComplianceAudit();
  } catch (err) {
    toast(err.message || 'Gagal memuat catatan audit kepatuhan.', 'err');
  }
}

async function refreshAegis() {
  try {
    const [metrics, cacheEntries, persistence] = await Promise.all([
      apiFetch('/performance-metrics'),
      apiFetch('/api/cache'),
      apiFetch('/api/system/persistence'),
    ]);
    state.aegisMetrics = metrics;
    state.cacheEntries = cacheEntries;
    state.persistence = persistence;
    renderAegisView();
    renderPersistenceView();
  } catch (err) {
    toast(err.message || 'Gagal memuat metrik AegisPi.', 'err');
  }
}

async function refreshGovernance() {
  try {
    const [proposals, impact] = await Promise.all([
      apiFetch('/api/governance/proposals'),
      apiFetch('/api/impact/pools'),
    ]);
    state.proposals = proposals;
    state.impactPools = impact.pools || [];
    state.impactStakes = impact.stakes || [];
    renderImpactPools();
    renderProposalsList();
    renderStakesTable();
  } catch (err) {
    toast(err.message || 'Gagal memuat tata kelola DAO.', 'err');
  }
}

async function refreshBridgeAndSwap() {
  try {
    const [swapHistory, bridgeTransfers] = await Promise.all([
      apiFetch('/api/swap/history'),
      apiFetch('/api/bridge/transfers'),
    ]);
    state.swapHistory = swapHistory;
    state.bridgeTransfers = bridgeTransfers;
    renderActiveAssetBalances();
    updateSwapQuote();
    renderSwapHistory();
    renderBridgeTable();
  } catch (err) {
    toast(err.message || 'Gagal memuat data swap dan bridge.', 'err');
  }
}

async function refreshIdentitiesAndRbac() {
  try {
    const [identities, rbacMatrix] = await Promise.all([
      apiFetch('/api/identities'),
      apiFetch('/api/rbac/matrix'),
    ]);
    state.identities = identities;
    state.rbacMatrix = rbacMatrix;
    renderDidTable();
    renderRbacMatrix();
  } catch (err) {
    toast(err.message || 'Gagal memuat identitas DID & RBAC.', 'err');
  }
}

async function refreshPredictive() {
  try {
    state.predictive = await apiFetch('/api/analytics/predictive');
    renderPredictiveView();
  } catch (err) {
    toast(err.message || 'Gagal memuat analitik prediktif.', 'err');
  }
}

async function refreshAutomation() {
  try {
    state.automationRules = await apiFetch('/api/automation/rules');
    renderAutomationTable();
  } catch (err) {
    toast(err.message || 'Gagal memuat aturan otomasi.', 'err');
  }
}

async function fetchEntropy() {
  try {
    const res = await apiFetch('/api/quantum/entropy');
    const setText = (id, val) => {
      const el = document.getElementById(id);
      if (el) el.textContent = val;
    };
    setText('entropy-hex', res.hex);
    setText('entropy-shannon', `${res.shannon_entropy_per_byte} / ${res.theoretical_max_for_32_bytes} bit/byte`);
    setText('entropy-b64', res.base64);
  } catch (err) {
    toast(err.message || 'Gagal membangkitkan entropi CSPRNG.', 'err');
  }
}

async function refreshMultisig() {
  try {
    const res = await apiFetch('/api/multisig/vaults');
    state.multisigVaults = res.vaults || [];
    state.multisigProposals = res.proposals || [];
    renderMultisigView();
  } catch (err) {
    toast(err.message || 'Gagal memuat vault multi-sig.', 'err');
  }
}

async function refreshOracleAndInsurance() {
  try {
    const [feeds, policies] = await Promise.all([
      apiFetch('/api/oracle/feeds'),
      apiFetch('/api/insurance/policies'),
    ]);
    state.oracleFeeds = feeds || [];
    state.insurancePolicies = policies || [];
    renderOracleFeeds();
    renderInsuranceTable();
  } catch (err) {
    toast(err.message || 'Gagal memuat oracle & asuransi.', 'err');
  }
}

async function runSecurityAudit() {
  try {
    const report = await apiFetch('/api/audit/run', { method: 'POST' });
    state.lastAudit = report;
    state.auditHistory = await apiFetch('/api/audit/history');
    renderAuditView();
  } catch (err) {
    toast(err.message || 'Gagal menjalankan audit keamanan.', 'err');
  }
}

async function refreshAuditHistory() {
  try {
    state.auditHistory = await apiFetch('/api/audit/history');
    renderAuditHistory();
  } catch (err) {
    toast(err.message || 'Gagal memuat riwayat audit.', 'err');
  }
}

async function refreshRoyalties() {
  try {
    const res = await apiFetch('/api/royalties');
    state.royaltyContracts = res.contracts || [];
    state.royaltyDistributions = res.distributions || [];
    renderRoyaltiesView();
  } catch (err) {
    toast(err.message || 'Gagal memuat kontrak royalti.', 'err');
  }
}

async function refreshAmm() {
  try {
    state.ammPools = await apiFetch('/api/amm/pools');
    renderAmmView();
    await updateAmmQuotePreview();
  } catch (err) {
    toast(err.message || 'Gagal memuat pool AMM.', 'err');
  }
}

async function refreshEventsAndWebhooks() {
  const sev = document.getElementById('event-filter-severity')?.value || 'all';
  try {
    const [evRes, whRes] = await Promise.all([
      apiFetch(`/api/events?severity=${encodeURIComponent(sev)}`),
      apiFetch('/api/webhooks'),
    ]);
    state.events = evRes.events || [];
    state.unreadEvents = evRes.unread_count || 0;
    state.webhooks = whRes.subscriptions || [];
    state.webhookDeliveries = whRes.deliveries || [];
    renderEventsAndWebhooks();
  } catch (err) {
    toast(err.message || 'Gagal memuat notifikasi & webhook.', 'err');
  }
}

async function refreshFounder() {
  try {
    state.founderData = await apiFetch('/api/founder');
    renderFounderView();
  } catch (err) {
    toast(err.message || 'Gagal memuat data Founder Vault.', 'err');
  }
}

async function refreshVesting() {
  try {
    state.vestingData = await apiFetch('/api/vesting');
    renderVestingView();
  } catch (err) {
    toast(err.message || 'Gagal memuat jadwal vesting.', 'err');
  }
}

async function refreshBatch() {
  try {
    state.batchHistory = await apiFetch('/api/batch');
    renderBatchView();
  } catch (err) {
    toast(err.message || 'Gagal memuat riwayat batch.', 'err');
  }
}

async function refreshInvoices() {
  try {
    state.invoicesData = await apiFetch('/api/invoices');
    renderInvoicesView();
  } catch (err) {
    toast(err.message || 'Gagal memuat tagihan Pi.', 'err');
  }
}

async function refreshContacts() {
  try {
    state.contacts = await apiFetch('/api/contacts');
    renderContactsView();
  } catch (err) {
    toast(err.message || 'Gagal memuat Buku Alamat.', 'err');
  }
}

async function loadMerkleBlock(blockIndex, leafIndex = 0) {
  try {
    state.currentMerkle = await apiFetch(`/api/merkle/blocks/${encodeURIComponent(blockIndex)}?leaf=${encodeURIComponent(leafIndex)}`);
    renderMerkleDetail();
  } catch (err) {
    toast(err.message || 'Gagal memuat pohon Merkle.', 'err');
  }
}

async function refreshMerkleBlocks() {
  try {
    state.merkleBlocks = await apiFetch('/api/merkle/blocks');
    const sel = document.getElementById('merkle-block-select');
    if (sel) {
      const prev = sel.value;
      sel.replaceChildren();
      for (const b of state.merkleBlocks) {
        const opt = document.createElement('option');
        opt.value = String(b.index);
        opt.textContent = `Blok #${b.index} (${b.transaction_count} tx)`;
        sel.appendChild(opt);
      }
      if (prev && state.merkleBlocks.some((b) => String(b.index) === prev)) {
        sel.value = prev;
      }
      if (state.merkleBlocks.length > 0) {
        await loadMerkleBlock(sel.value || state.merkleBlocks[0].index, 0);
      }
    }
  } catch (err) {
    toast(err.message || 'Gagal memuat daftar blok Merkle.', 'err');
  }
}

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
      const preferred =
        accounts.find((a) => a.is_founder) ||
        accounts.find((a) => a.user_identity !== 'pinexus-treasury') ||
        accounts[0];
      setActiveWallet(
        preferred.address,
        preferred.is_founder ? `${preferred.owner_name || 'KOSASIH'} (Founder)` : preferred.user_identity
      );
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
    renderActiveAssetBalances();

    await Promise.all([
      refreshFounder(),
      refreshVesting(),
      refreshBatch(),
      refreshInvoices(),
      refreshContacts(),
      refreshMerkleBlocks(),
      refreshLoansAndEscrows(),
      refreshRisk(),
      refreshGoals(),
      refreshCompliance(),
      refreshGovernance(),
      refreshBridgeAndSwap(),
      refreshIdentitiesAndRbac(),
      refreshPredictive(),
      refreshAutomation(),
      refreshMultisig(),
      refreshOracleAndInsurance(),
      refreshAuditHistory(),
      refreshRoyalties(),
      refreshAmm(),
      refreshEventsAndWebhooks(),
      refreshAegis(),
    ]);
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
  setIfEmpty('loan-borrower', address);
  setIfEmpty('escrow-sender', address);
  setIfEmpty('risk-sender', address);
  setIfEmpty('goal-account', address);
  setIfEmpty('psd2-recipient', address);
  setIfEmpty('prop-proposer', address);
  setIfEmpty('stake-address', address);
  setIfEmpty('swap-address', address);
  setIfEmpty('bridge-sender', address);
  setIfEmpty('rbac-address', address);
  setIfEmpty('auto-source', address);
  setIfEmpty('msig-funder', address);
  setIfEmpty('ins-holder', address);
  setIfEmpty('roy-r1-addr', address);
  setIfEmpty('roy-dist-payer', address);
  setIfEmpty('vest-beneficiary', address);
  setIfEmpty('amm-account', address);
  const alt = state.accounts.find((a) => a.address !== address);
  if (alt) {
    setIfEmpty('auto-target', alt.address);
    setIfEmpty('msig-prop-dest', alt.address);
    setIfEmpty('roy-r2-addr', alt.address);
  }
  const signersEl = document.getElementById('msig-signers');
  if (signersEl && !signersEl.value && state.accounts.length >= 2) {
    signersEl.value = state.accounts
      .slice(0, 3)
      .map((a) => a.address)
      .join('\n');
  }
  renderActiveAssetBalances();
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

  const ordered = [...state.accounts].sort((a, b) => Number(Boolean(b.is_founder)) - Number(Boolean(a.is_founder)));
  for (const acc of ordered) {
    const tr = document.createElement('tr');
    tr.className = 'clickable';
    const identityLabel = acc.is_founder
      ? `${acc.owner_name || 'KOSASIH'} (Founder) · ${acc.owner_email || ''}`
      : acc.user_identity;
    appendCell(tr, identityLabel, acc.is_founder ? 'state-text-ok' : '');
    appendCell(tr, acc.address, 'mono');
    appendCell(tr, `${formatNum(acc.balance, 2)} ${acc.currency}`, 'num');

    const actionTd = document.createElement('td');
    const useBtn = document.createElement('button');
    useBtn.type = 'button';
    useBtn.className = 'btn btn-ghost btn-sm';
    useBtn.textContent = 'Gunakan';
    useBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      applyAddressToForms(acc.address, acc.is_founder ? 'KOSASIH (Founder)' : acc.user_identity);
    });
    actionTd.appendChild(useBtn);
    tr.appendChild(actionTd);

    tr.addEventListener('click', () =>
      applyAddressToForms(acc.address, acc.is_founder ? 'KOSASIH (Founder)' : acc.user_identity)
    );
    body.appendChild(tr);
  }
}

function applyAddressToForms(address, identity) {
  setActiveWallet(address, identity);
  const fields = [
    'tx-from',
    'dep-addr',
    'wd-addr',
    'bal-addr',
    'loan-borrower',
    'escrow-sender',
    'risk-sender',
    'goal-account',
    'prop-proposer',
    'stake-address',
    'swap-address',
    'bridge-sender',
    'rbac-address',
  ];
  for (const id of fields) {
    const el = document.getElementById(id);
    if (el) el.value = address;
  }
  renderActiveAssetBalances();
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
// Repository Protocol Module Renderers
// ---------------------------------------------------------------------------
function renderLoansTable() {
  const body = document.getElementById('loans-table-body');
  if (!body) return;
  body.replaceChildren();

  if (state.loans.length === 0) {
    const tr = document.createElement('tr');
    const td = document.createElement('td');
    td.colSpan = 6;
    td.className = 'empty-state';
    td.textContent = 'Belum ada pengajuan pinjaman.';
    tr.appendChild(td);
    body.appendChild(tr);
    return;
  }

  const labels = { pending: 'Menunggu', active: 'Aktif', repaid: 'Lunas' };
  const classes = {
    pending: 'state-text-pending',
    active: 'state-text-ok',
    repaid: 'text-muted',
  };

  for (const loan of state.loans) {
    const tr = document.createElement('tr');
    appendCell(tr, `#${loan.id}`, 'mono');
    appendCell(tr, shortAddr(loan.borrower_address), 'mono');
    appendCell(tr, `${formatNum(loan.principal, 2)} PI`, 'num');
    appendCell(tr, `${formatNum(loan.total_repayable, 2)} PI`, 'num');
    appendCell(tr, labels[loan.status] || loan.status, classes[loan.status] || '');

    const actionTd = document.createElement('td');
    if (loan.status === 'pending') {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'btn btn-primary btn-sm';
      btn.textContent = 'Setujui';
      btn.addEventListener('click', async () => {
        try {
          const res = await apiFetch(`/api/loans/${loan.id}/approve`, { method: 'POST' });
          toast(res.message);
          await refreshAllData();
        } catch (err) {
          toast(err.message, 'err');
        }
      });
      actionTd.appendChild(btn);
    } else if (loan.status === 'active') {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'btn btn-secondary btn-sm';
      btn.textContent = 'Lunasi';
      btn.addEventListener('click', async () => {
        try {
          const res = await apiFetch(`/api/loans/${loan.id}/repay`, { method: 'POST' });
          toast(res.message);
          await refreshAllData();
        } catch (err) {
          toast(err.message, 'err');
        }
      });
      actionTd.appendChild(btn);
    } else {
      actionTd.className = 'text-dim';
      actionTd.textContent = 'Selesai';
    }
    tr.appendChild(actionTd);
    body.appendChild(tr);
  }
}

function renderEscrowsTable() {
  const body = document.getElementById('escrows-table-body');
  if (!body) return;
  body.replaceChildren();

  if (state.escrows.length === 0) {
    const tr = document.createElement('tr');
    const td = document.createElement('td');
    td.colSpan = 6;
    td.className = 'empty-state';
    td.textContent = 'Belum ada kontrak escrow.';
    tr.appendChild(td);
    body.appendChild(tr);
    return;
  }

  const labels = { locked: 'Terkunci', released: 'Dilepas', refunded: 'Dikembalikan' };
  const classes = {
    locked: 'state-text-pending',
    released: 'state-text-ok',
    refunded: 'text-muted',
  };

  for (const esc of state.escrows) {
    const tr = document.createElement('tr');
    appendCell(tr, `#${esc.id}`, 'mono');
    appendCell(tr, shortAddr(esc.sender_address), 'mono');
    appendCell(tr, shortAddr(esc.recipient_address), 'mono');
    appendCell(tr, `${formatNum(esc.amount, 2)} PI`, 'num');
    appendCell(tr, labels[esc.status] || esc.status, classes[esc.status] || '');

    const actionTd = document.createElement('td');
    if (esc.status === 'locked') {
      const wrap = document.createElement('div');
      wrap.className = 'toolbar-group';

      const releaseBtn = document.createElement('button');
      releaseBtn.type = 'button';
      releaseBtn.className = 'btn btn-primary btn-sm';
      releaseBtn.textContent = 'Lepas';
      releaseBtn.addEventListener('click', async () => {
        try {
          const res = await apiFetch('/api/resolve-escrow', {
            method: 'POST',
            body: JSON.stringify({ escrow_id: esc.id, action: 'release' }),
          });
          toast(res.message);
          await refreshAllData();
        } catch (err) {
          toast(err.message, 'err');
        }
      });

      const refundBtn = document.createElement('button');
      refundBtn.type = 'button';
      refundBtn.className = 'btn btn-ghost btn-sm';
      refundBtn.textContent = 'Refund';
      refundBtn.addEventListener('click', async () => {
        try {
          const res = await apiFetch('/api/resolve-escrow', {
            method: 'POST',
            body: JSON.stringify({ escrow_id: esc.id, action: 'refund' }),
          });
          toast(res.message);
          await refreshAllData();
        } catch (err) {
          toast(err.message, 'err');
        }
      });

      wrap.appendChild(releaseBtn);
      wrap.appendChild(refundBtn);
      actionTd.appendChild(wrap);
    } else {
      actionTd.className = 'text-dim';
      actionTd.textContent = 'Ditutup';
    }
    tr.appendChild(actionTd);
    body.appendChild(tr);
  }
}

function renderRiskView() {
  const data = state.riskData;
  if (!data) return;
  const setText = (id, val) => {
    const el = document.getElementById(id);
    if (el) el.textContent = String(val);
  };
  setText('risk-scanned', data.total_scanned);
  setText('risk-flagged', data.flagged_count);
  setText('risk-avg', formatNum(data.average_score, 1));

  const body = document.getElementById('risk-alerts-body');
  if (!body) return;
  body.replaceChildren();

  if (!data.alerts || data.alerts.length === 0) {
    const tr = document.createElement('tr');
    const td = document.createElement('td');
    td.colSpan = 5;
    td.className = 'empty-state';
    td.textContent = 'Tidak ada transaksi berisiko terdeteksi pada buku besar.';
    tr.appendChild(td);
    body.appendChild(tr);
    return;
  }

  for (const item of data.alerts) {
    const tr = document.createElement('tr');
    tr.className = 'clickable';
    appendCell(tr, `#${item.id}`, 'mono');
    appendCell(tr, shortAddr(item.sender_address), 'mono');
    appendCell(tr, `${formatNum(item.amount, 2)} PI`, 'num');
    appendCell(tr, `${item.risk.score}/100`, 'num');
    const lvlClass =
      item.risk.level === 'Tinggi'
        ? 'state-text-err'
        : item.risk.level === 'Sedang'
        ? 'state-text-pending'
        : 'state-text-ok';
    appendCell(tr, item.risk.level, lvlClass);
    tr.addEventListener('click', () => {
      openDetailModal(`Analisis Risiko Transaksi #${item.id}`, [
        ['Pengirim', item.sender_address, true, true],
        ['Nominal', `${formatNum(item.amount, 2)} ${item.currency || 'PI'}`, true],
        ['Skor Risiko', `${item.risk.score} / 100 (${item.risk.level})`, true],
        ['Faktor Terdeteksi', item.risk.factors.join('; ')],
      ]);
    });
    body.appendChild(tr);
  }
}

function renderGoalsList() {
  const container = document.getElementById('goals-list');
  if (!container) return;
  container.replaceChildren();

  if (!state.goals || state.goals.length === 0) {
    const empty = document.createElement('p');
    empty.className = 'empty-state';
    empty.textContent = 'Belum ada tujuan keuangan yang ditetapkan.';
    container.appendChild(empty);
    return;
  }

  for (const goal of state.goals) {
    const row = document.createElement('div');
    row.className = 'goal-row';

    const head = document.createElement('div');
    head.className = 'goal-head';
    const title = document.createElement('strong');
    title.textContent = goal.title;
    const pct = document.createElement('span');
    pct.className = 'mono';
    pct.textContent = `${formatNum(goal.progress_pct, 1)}%`;
    head.appendChild(title);
    head.appendChild(pct);

    const track = document.createElement('div');
    track.className = 'bar-track';
    const fill = document.createElement('div');
    fill.className = 'bar-fill';
    fill.style.width = `${Math.max(2, Math.min(100, Number(goal.progress_pct) || 0))}%`;
    track.appendChild(fill);

    const meta = document.createElement('div');
    meta.className = 'goal-meta';
    const left = document.createElement('span');
    left.textContent = `${formatNum(goal.current_amount, 2)} / ${formatNum(goal.target_amount, 2)} PI`;
    const right = document.createElement('span');
    right.className = 'mono';
    right.textContent = `Horizon ${goal.horizon_months} bln · Setoran ${formatNum(goal.monthly_saving, 2)} PI/bln`;
    meta.appendChild(left);
    meta.appendChild(right);

    row.appendChild(head);
    row.appendChild(track);
    row.appendChild(meta);
    container.appendChild(row);
  }
}

function renderComplianceAudit() {
  const container = document.getElementById('compliance-audit-list');
  if (!container) return;
  container.replaceChildren();

  const logs = state.compliance?.audit_log || [];
  if (logs.length === 0) {
    const empty = document.createElement('p');
    empty.className = 'empty-state';
    empty.textContent = 'Belum ada catatan audit kepatuhan.';
    container.appendChild(empty);
    return;
  }

  for (const entry of logs) {
    const item = document.createElement('div');
    item.className = 'audit-item';

    const left = document.createElement('div');
    const std = document.createElement('span');
    std.className = 'mono text-muted';
    std.style.marginRight = '10px';
    std.textContent = entry.standard;
    const action = document.createElement('span');
    action.textContent = `${entry.action} · ${entry.subject_id}`;
    left.appendChild(std);
    left.appendChild(action);

    const time = document.createElement('span');
    time.className = 'mono text-dim';
    time.style.fontSize = '0.78rem';
    time.textContent = formatTime(entry.timestamp);

    item.appendChild(left);
    item.appendChild(time);
    container.appendChild(item);
  }
}

function renderAegisView() {
  const m = state.aegisMetrics;
  if (m) {
    const setText = (id, val) => {
      const el = document.getElementById(id);
      if (el) el.textContent = String(val);
    };
    setText('aegis-replicas', m.replicas);
    setText('aegis-rss', formatNum(m.memory_rss_mb, 2));
    setText('aegis-heap', formatNum(m.memory_heap_used_mb, 2));
    setText('aegis-cache-count', m.cache_entries);
  }

  const body = document.getElementById('cache-table-body');
  if (!body) return;
  body.replaceChildren();

  if (!state.cacheEntries || state.cacheEntries.length === 0) {
    const tr = document.createElement('tr');
    const td = document.createElement('td');
    td.colSpan = 3;
    td.className = 'empty-state';
    td.textContent = 'Cache dalam memori saat ini kosong.';
    tr.appendChild(td);
    body.appendChild(tr);
    return;
  }

  for (const entry of state.cacheEntries) {
    const tr = document.createElement('tr');
    appendCell(tr, entry.key, 'mono');
    const valStr = typeof entry.value === 'string' ? entry.value : JSON.stringify(entry.value);
    const valPreview = valStr.length > 64 ? `${valStr.slice(0, 61)}...` : valStr;
    appendCell(tr, valPreview, 'mono text-muted');

    const actionTd = document.createElement('td');
    const rmBtn = document.createElement('button');
    rmBtn.type = 'button';
    rmBtn.className = 'btn btn-danger btn-sm';
    rmBtn.textContent = 'Hapus';
    rmBtn.addEventListener('click', async () => {
      try {
        const res = await apiFetch('/invalidate-cache', {
          method: 'POST',
          body: JSON.stringify({ key: entry.key }),
        });
        toast(res.message);
        await refreshAegis();
      } catch (err) {
        toast(err.message, 'err');
      }
    });
    actionTd.appendChild(rmBtn);
    tr.appendChild(actionTd);
    body.appendChild(tr);
  }
}

function renderPersistenceView() {
  const p = state.persistence;
  if (!p) return;
  const setText = (id, val) => {
    const el = document.getElementById(id);
    if (el) el.textContent = String(val);
  };
  setText('persist-path', p.path || 'data/pinexus-state.json');
  setText('persist-size', `${formatNum(p.size_kb || 0, 2)} KB`);
  setText('persist-count', `${p.save_count || 0} kali`);
  setText('persist-restored', p.restored_from_disk ? 'Ya (aktif)' : 'Sesi baru');
}

// ---------------------------------------------------------------------------
// Upgrade Suite Renderers: DAO & Impact Vault, Swap & Bridge, DID & RBAC
// ---------------------------------------------------------------------------
function renderImpactPools() {
  const grid = document.getElementById('impact-pools-grid');
  if (!grid) return;
  grid.replaceChildren();

  for (const pool of state.impactPools) {
    const card = document.createElement('div');
    card.className = 'pool-card';

    const head = document.createElement('div');
    head.className = 'pool-card-head';
    const titleWrap = document.createElement('div');
    const name = document.createElement('strong');
    name.textContent = pool.name;
    const cat = document.createElement('div');
    cat.className = 'text-dim';
    cat.style.fontSize = '0.78rem';
    cat.textContent = pool.category;
    titleWrap.appendChild(name);
    titleWrap.appendChild(cat);

    const apy = document.createElement('span');
    apy.className = 'pool-apy';
    apy.textContent = `${formatNum(pool.apy_bps / 100, 1)}% APY`;
    head.appendChild(titleWrap);
    head.appendChild(apy);

    const desc = document.createElement('p');
    desc.className = 'text-muted';
    desc.style.fontSize = '0.83rem';
    desc.style.margin = '0';
    desc.textContent = pool.description;

    const tvl = document.createElement('div');
    tvl.className = 'mono';
    tvl.style.fontSize = '0.84rem';
    tvl.textContent = `TVL: ${formatNum(pool.total_staked, 2)} PI`;

    card.appendChild(head);
    card.appendChild(desc);
    card.appendChild(tvl);
    grid.appendChild(card);
  }
}

function renderProposalsList() {
  const container = document.getElementById('proposals-list');
  if (!container) return;
  container.replaceChildren();

  if (state.proposals.length === 0) {
    const empty = document.createElement('p');
    empty.className = 'empty-state';
    empty.textContent = 'Belum ada proposal tata kelola.';
    container.appendChild(empty);
    return;
  }

  const statusLabels = { active: 'Aktif', executed: 'Dieksekusi', rejected: 'Ditolak' };
  const statusClasses = {
    active: 'state-text-pending',
    executed: 'state-text-ok',
    rejected: 'state-text-err',
  };

  for (const prop of state.proposals) {
    const card = document.createElement('div');
    card.className = 'proposal-card';

    const head = document.createElement('div');
    head.className = 'proposal-head';
    const title = document.createElement('strong');
    title.textContent = `#${prop.id} · ${prop.title}`;
    const st = document.createElement('span');
    st.className = statusClasses[prop.status] || 'text-muted';
    st.style.fontSize = '0.82rem';
    st.textContent = `${prop.category} · ${statusLabels[prop.status] || prop.status}`;
    head.appendChild(title);
    head.appendChild(st);

    const desc = document.createElement('p');
    desc.className = 'text-muted';
    desc.style.fontSize = '0.85rem';
    desc.style.margin = '0';
    desc.textContent = prop.description;

    const totalVotes = Number(prop.votes_for || 0) + Number(prop.votes_against || 0);
    const pct = prop.quorum_required > 0 ? Math.min(100, (totalVotes / prop.quorum_required) * 100) : 0;

    const track = document.createElement('div');
    track.className = 'bar-track';
    const fill = document.createElement('div');
    fill.className = 'bar-fill';
    fill.style.width = `${Math.max(2, pct)}%`;
    track.appendChild(fill);

    const meta = document.createElement('div');
    meta.className = 'proposal-meta';
    const stats = document.createElement('span');
    stats.className = 'mono';
    stats.textContent = `Setuju: ${formatNum(prop.votes_for, 2)} PI · Tolak: ${formatNum(prop.votes_against, 2)} PI · Kuorum: ${formatNum(totalVotes, 2)}/${formatNum(prop.quorum_required, 0)} PI`;
    meta.appendChild(stats);

    if (prop.status === 'active') {
      const actions = document.createElement('div');
      actions.className = 'toolbar-group';

      const voteFor = document.createElement('button');
      voteFor.type = 'button';
      voteFor.className = 'btn btn-primary btn-sm';
      voteFor.textContent = 'Setuju';
      voteFor.addEventListener('click', () => castProposalVote(prop.id, true));

      const voteAgainst = document.createElement('button');
      voteAgainst.type = 'button';
      voteAgainst.className = 'btn btn-ghost btn-sm';
      voteAgainst.textContent = 'Tolak';
      voteAgainst.addEventListener('click', () => castProposalVote(prop.id, false));

      const execBtn = document.createElement('button');
      execBtn.type = 'button';
      execBtn.className = 'btn btn-secondary btn-sm';
      execBtn.textContent = 'Eksekusi';
      execBtn.addEventListener('click', async () => {
        try {
          const res = await apiFetch(`/api/governance/proposals/${prop.id}/execute`, {
            method: 'POST',
          });
          toast(res.message);
          await refreshGovernance();
        } catch (err) {
          toast(err.message, 'err');
        }
      });

      actions.appendChild(voteFor);
      actions.appendChild(voteAgainst);
      actions.appendChild(execBtn);
      meta.appendChild(actions);
    }

    card.appendChild(head);
    card.appendChild(desc);
    card.appendChild(track);
    card.appendChild(meta);
    container.appendChild(card);
  }
}

async function castProposalVote(proposalId, support) {
  const voterAddress =
    state.activeWalletAddress ||
    (state.accounts[0] ? state.accounts[0].address : '');
  if (!voterAddress) {
    toast('Pilih akun aktif terlebih dahulu untuk memberi suara.', 'err');
    return;
  }
  try {
    const res = await apiFetch(`/api/governance/proposals/${proposalId}/vote`, {
      method: 'POST',
      body: JSON.stringify({ voter_address: voterAddress, support }),
    });
    toast(res.message);
    await refreshGovernance();
  } catch (err) {
    toast(err.message, 'err');
  }
}

function renderStakesTable() {
  const body = document.getElementById('stakes-table-body');
  if (!body) return;
  body.replaceChildren();

  if (state.impactStakes.length === 0) {
    const tr = document.createElement('tr');
    const td = document.createElement('td');
    td.colSpan = 6;
    td.className = 'empty-state';
    td.textContent = 'Belum ada posisi staking pada Impact Vault.';
    tr.appendChild(td);
    body.appendChild(tr);
    return;
  }

  for (const stake of state.impactStakes) {
    const tr = document.createElement('tr');
    appendCell(tr, `#${stake.id}`, 'mono');
    appendCell(tr, stake.pool_name);
    appendCell(tr, shortAddr(stake.staker_address), 'mono');
    appendCell(tr, `${formatNum(stake.amount, 2)} PI`, 'num');
    appendCell(
      tr,
      stake.status === 'active' ? 'Aktif' : 'Dicairkan',
      stake.status === 'active' ? 'state-text-ok' : 'text-muted'
    );

    const actionTd = document.createElement('td');
    if (stake.status === 'active') {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'btn btn-secondary btn-sm';
      btn.textContent = 'Cairkan';
      btn.addEventListener('click', async () => {
        try {
          const res = await apiFetch('/api/impact/redeem', {
            method: 'POST',
            body: JSON.stringify({ stake_id: stake.id }),
          });
          toast(res.message);
          await refreshAllData();
        } catch (err) {
          toast(err.message, 'err');
        }
      });
      actionTd.appendChild(btn);
    } else {
      actionTd.className = 'text-dim mono';
      actionTd.textContent = stake.yield_earned ? `+${formatNum(stake.yield_earned, 4)} PI` : 'Selesai';
    }
    tr.appendChild(actionTd);
    body.appendChild(tr);
  }
}

function renderActiveAssetBalances() {
  const addrInput = document.getElementById('swap-address')?.value?.trim();
  const targetAddr = addrInput || state.activeWalletAddress;
  const acc = state.accounts.find((a) => a.address === targetAddr) || state.accounts[0];
  const balances = acc?.balances || { PI: acc?.balance || 0, USD: 0, ETH: 0 };

  const setText = (id, val) => {
    const el = document.getElementById(id);
    if (el) el.textContent = String(val);
  };
  setText('asset-bal-pi', formatNum(balances.PI, 4));
  setText('asset-bal-usd', formatNum(balances.USD, 2));
  setText('asset-bal-eth', formatNum(balances.ETH, 6));
}

function updateSwapQuote() {
  const el = document.getElementById('swap-quote-preview');
  const fromSym = document.getElementById('swap-from')?.value || 'PI';
  const toSym = document.getElementById('swap-to')?.value || 'USD';
  const amount = Number(document.getElementById('swap-amount')?.value) || 0;
  if (!el) return;

  if (fromSym === toSym || amount <= 0) {
    el.textContent = 'Pilih dua aset berbeda dan nominal lebih dari 0.';
    return;
  }
  const fromCur = state.currencies.find((c) => c.symbol === fromSym);
  const toCur = state.currencies.find((c) => c.symbol === toSym);
  if (!fromCur || !toCur) return;

  const fee = amount * 0.0015;
  const piVal = (amount - fee) / fromCur.exchange_rate;
  const out = piVal * toCur.exchange_rate;
  const dec = toSym === 'ETH' ? 6 : 4;
  el.textContent = `Estimasi hasil: ${formatNum(out, dec)} ${toSym} (biaya protokol: ${formatNum(fee, 6)} ${fromSym})`;
}

function renderSwapHistory() {
  const body = document.getElementById('swap-history-body');
  if (!body) return;
  body.replaceChildren();

  if (state.swapHistory.length === 0) {
    const tr = document.createElement('tr');
    const td = document.createElement('td');
    td.colSpan = 5;
    td.className = 'empty-state';
    td.textContent = 'Belum ada riwayat swap atomik.';
    tr.appendChild(td);
    body.appendChild(tr);
    return;
  }

  for (const s of state.swapHistory) {
    const tr = document.createElement('tr');
    appendCell(tr, `#${s.id}`, 'mono');
    appendCell(tr, `${s.from_asset} → ${s.to_asset}`, 'mono');
    appendCell(tr, `${formatNum(s.amount_in, s.from_asset === 'ETH' ? 6 : 2)} ${s.from_asset}`, 'num');
    appendCell(tr, `${formatNum(s.amount_out, s.to_asset === 'ETH' ? 6 : 2)} ${s.to_asset}`, 'num');
    appendCell(tr, shortAddr(s.receipt_hash), 'mono text-muted');
    body.appendChild(tr);
  }
}

function renderBridgeTable() {
  const body = document.getElementById('bridge-table-body');
  if (!body) return;
  body.replaceChildren();

  if (state.bridgeTransfers.length === 0) {
    const tr = document.createElement('tr');
    const td = document.createElement('td');
    td.colSpan = 6;
    td.className = 'empty-state';
    td.textContent = 'Belum ada transfer lintas-rantai.';
    tr.appendChild(td);
    body.appendChild(tr);
    return;
  }

  const labels = { pending: 'Menunggu Relay', relayed: 'Teruskan', finalized: 'Final' };
  const classes = {
    pending: 'state-text-pending',
    relayed: 'state-text-ok',
    finalized: 'text-muted',
  };

  for (const t of state.bridgeTransfers) {
    const tr = document.createElement('tr');
    appendCell(tr, `#${t.id}`, 'mono');
    appendCell(tr, t.destination_chain);
    appendCell(tr, shortAddr(t.proof_hash), 'mono text-muted');
    appendCell(tr, `${formatNum(t.net_amount, 2)} PI`, 'num');
    appendCell(tr, labels[t.status] || t.status, classes[t.status] || '');

    const actionTd = document.createElement('td');
    if (t.status !== 'finalized') {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'btn btn-secondary btn-sm';
      btn.textContent = t.status === 'pending' ? 'Relay' : 'Finalisasi';
      btn.addEventListener('click', async () => {
        try {
          const res = await apiFetch(`/api/bridge/relay/${t.id}`, { method: 'POST' });
          toast(res.message);
          await refreshBridgeAndSwap();
        } catch (err) {
          toast(err.message, 'err');
        }
      });
      actionTd.appendChild(btn);
    } else {
      actionTd.className = 'text-dim';
      actionTd.textContent = 'Selesai';
    }
    tr.appendChild(actionTd);
    body.appendChild(tr);
  }
}

function renderDidTable() {
  const body = document.getElementById('did-table-body');
  if (!body) return;
  body.replaceChildren();

  if (state.identities.length === 0) {
    const tr = document.createElement('tr');
    const td = document.createElement('td');
    td.colSpan = 5;
    td.className = 'empty-state';
    td.textContent = 'Belum ada identitas DID diterbitkan.';
    tr.appendChild(td);
    body.appendChild(tr);
    return;
  }

  for (const d of state.identities) {
    const tr = document.createElement('tr');
    appendCell(tr, d.label);
    appendCell(tr, shortAddr(d.did), 'mono');
    appendCell(tr, d.role, 'mono');
    appendCell(
      tr,
      d.status === 'active' ? 'Aktif' : 'Dicabut',
      d.status === 'active' ? 'state-text-ok' : 'state-text-err'
    );

    const actionTd = document.createElement('td');
    const wrap = document.createElement('div');
    wrap.className = 'toolbar-group';

    const verifyBtn = document.createElement('button');
    verifyBtn.type = 'button';
    verifyBtn.className = 'btn btn-ghost btn-sm';
    verifyBtn.textContent = 'Verifikasi';
    verifyBtn.addEventListener('click', async () => {
      try {
        const res = await apiFetch(`/api/identities/${d.id}/verify`, { method: 'POST' });
        toast(res.message, res.valid ? 'ok' : 'err');
      } catch (err) {
        toast(err.message, 'err');
      }
    });
    wrap.appendChild(verifyBtn);

    if (d.status === 'active') {
      const revBtn = document.createElement('button');
      revBtn.type = 'button';
      revBtn.className = 'btn btn-danger btn-sm';
      revBtn.textContent = 'Cabut';
      revBtn.addEventListener('click', async () => {
        try {
          const res = await apiFetch(`/api/identities/${d.id}/revoke`, { method: 'POST' });
          toast(res.message);
          await refreshIdentitiesAndRbac();
        } catch (err) {
          toast(err.message, 'err');
        }
      });
      wrap.appendChild(revBtn);
    }

    actionTd.appendChild(wrap);
    tr.appendChild(actionTd);
    body.appendChild(tr);
  }
}

function renderRbacMatrix() {
  const body = document.getElementById('rbac-matrix-body');
  if (!body || !state.rbacMatrix?.roles) return;
  body.replaceChildren();

  const roles = ['admin', 'validator', 'auditor', 'member'];
  const allPerms = [
    'transfer',
    'approve_loan',
    'mine_block',
    'manage_compliance',
    'scale_cluster',
    'governance_execute',
    'manage_rbac',
  ];

  for (const perm of allPerms) {
    const tr = document.createElement('tr');
    appendCell(tr, perm, 'mono');
    for (const role of roles) {
      const has = (state.rbacMatrix.roles[role] || []).includes(perm);
      appendCell(tr, has ? 'Diizinkan' : '—', has ? 'matrix-yes' : 'matrix-no');
    }
    body.appendChild(tr);
  }
}

function renderPredictiveView() {
  const p = state.predictive;
  if (!p) return;

  const setText = (id, val) => {
    const el = document.getElementById(id);
    if (el) el.textContent = String(val);
  };
  setText('pred-trend', p.trend);
  setText('pred-slope', `${p.slope >= 0 ? '+' : ''}${p.slope}/tx`);
  setText('pred-r2', p.r_squared.toFixed(4));
  setText('pred-mean', formatNum(p.mean_amount, 2));
  setText('pred-samples', p.sample_size);
  setText('pred-std', formatNum(p.volatility_std, 2));
  setText('pred-gini', p.gini_coefficient.toFixed(4));
  setText('pred-hhi', `HHI ${formatNum(p.hhi_index, 1)}`);

  // Forecast table
  const tbody = document.getElementById('forecast-table-body');
  if (tbody) {
    tbody.replaceChildren();
    for (const row of p.forecast || []) {
      const tr = document.createElement('tr');
      appendCell(tr, row.period, 'mono');
      appendCell(tr, `${formatNum(row.predicted_amount, 2)} PI`, 'num mono');
      tbody.appendChild(tr);
    }
  }

  // SVG chart: actual bars + OLS regression line + dashed amber forecast T+1..T+5
  const svg = document.getElementById('predictive-chart-svg');
  if (!svg) return;
  const ns = 'http://www.w3.org/2000/svg';
  svg.replaceChildren();

  const series = p.series || [];
  const forecast = p.forecast || [];
  const totalCols = series.length + forecast.length;
  if (totalCols === 0) return;

  const width = 680;
  const height = 240;
  const pad = { top: 20, right: 20, bottom: 34, left: 48 };
  svg.setAttribute('viewBox', `0 0 ${width} ${height}`);

  const allVals = [
    ...series.map((s) => Math.max(s.actual, s.trend_value)),
    ...forecast.map((f) => f.predicted_amount),
  ];
  const maxVal = Math.max(10, ...allVals) * 1.12;
  const innerW = width - pad.left - pad.right;
  const innerH = height - pad.top - pad.bottom;
  const slotW = innerW / totalCols;
  const yPos = (v) => pad.top + innerH - (Math.max(0, v) / maxVal) * innerH;

  // Grid lines & Y ticks
  for (let i = 0; i <= 2; i++) {
    const gy = pad.top + (innerH * i) / 2;
    const grid = document.createElementNS(ns, 'line');
    grid.setAttribute('x1', String(pad.left));
    grid.setAttribute('x2', String(width - pad.right));
    grid.setAttribute('y1', String(gy));
    grid.setAttribute('y2', String(gy));
    grid.setAttribute('stroke', 'rgba(148,163,184,0.16)');
    grid.setAttribute('stroke-width', '1');
    svg.appendChild(grid);

    const lbl = document.createElementNS(ns, 'text');
    lbl.setAttribute('x', String(pad.left - 8));
    lbl.setAttribute('y', String(gy + 4));
    lbl.setAttribute('text-anchor', 'end');
    lbl.setAttribute('fill', '#94A3B8');
    lbl.setAttribute('font-size', '10');
    lbl.setAttribute('font-family', 'JetBrains Mono, monospace');
    lbl.textContent = formatNum(maxVal - (maxVal * i) / 2, 0);
    svg.appendChild(lbl);
  }

  // Forecast divider
  if (series.length > 0 && forecast.length > 0) {
    const splitX = pad.left + series.length * slotW;
    const divLine = document.createElementNS(ns, 'line');
    divLine.setAttribute('x1', String(splitX));
    divLine.setAttribute('x2', String(splitX));
    divLine.setAttribute('y1', String(pad.top));
    divLine.setAttribute('y2', String(pad.top + innerH));
    divLine.setAttribute('stroke', 'rgba(245,158,11,0.35)');
    divLine.setAttribute('stroke-dasharray', '4 4');
    svg.appendChild(divLine);
  }

  // Actual bars
  const barW = Math.max(8, Math.min(26, slotW * 0.58));
  const trendPts = [];
  series.forEach((pt, idx) => {
    const cx = pad.left + idx * slotW + slotW / 2;
    const barTop = yPos(pt.actual);
    const barH = Math.max(2, pad.top + innerH - barTop);

    const rect = document.createElementNS(ns, 'rect');
    rect.setAttribute('x', String(cx - barW / 2));
    rect.setAttribute('y', String(barTop));
    rect.setAttribute('width', String(barW));
    rect.setAttribute('height', String(barH));
    rect.setAttribute('rx', '3');
    rect.setAttribute('fill', 'rgba(56,189,248,0.42)');
    rect.setAttribute('stroke', 'rgba(56,189,248,0.85)');
    rect.setAttribute('stroke-width', '1');
    svg.appendChild(rect);

    trendPts.push({ x: cx, y: yPos(pt.trend_value) });

    if (series.length <= 10 || idx % 2 === 0 || idx === series.length - 1) {
      const tx = document.createElementNS(ns, 'text');
      tx.setAttribute('x', String(cx));
      tx.setAttribute('y', String(height - 12));
      tx.setAttribute('text-anchor', 'middle');
      tx.setAttribute('fill', '#94A3B8');
      tx.setAttribute('font-size', '10');
      tx.setAttribute('font-family', 'JetBrains Mono, monospace');
      tx.textContent = pt.label;
      svg.appendChild(tx);
    }
  });

  // OLS trend line
  if (trendPts.length > 0) {
    const path = document.createElementNS(ns, 'path');
    path.setAttribute('d', trendPts.map((pt, i) => `${i === 0 ? 'M' : 'L'} ${pt.x} ${pt.y}`).join(' '));
    path.setAttribute('fill', 'none');
    path.setAttribute('stroke', '#22D3EE');
    path.setAttribute('stroke-width', '2.2');
    svg.appendChild(path);
  }

  // Forecast dashed amber line + nodes
  const forecastPts = [];
  if (trendPts.length > 0) {
    forecastPts.push(trendPts[trendPts.length - 1]);
  }
  forecast.forEach((f, idx) => {
    const cx = pad.left + (series.length + idx) * slotW + slotW / 2;
    const fy = yPos(f.predicted_amount);
    forecastPts.push({ x: cx, y: fy });

    const lbl = document.createElementNS(ns, 'text');
    lbl.setAttribute('x', String(cx));
    lbl.setAttribute('y', String(height - 12));
    lbl.setAttribute('text-anchor', 'middle');
    lbl.setAttribute('fill', '#FBBF24');
    lbl.setAttribute('font-size', '10');
    lbl.setAttribute('font-family', 'JetBrains Mono, monospace');
    lbl.textContent = f.period;
    svg.appendChild(lbl);
  });

  if (forecastPts.length > 1) {
    const fPath = document.createElementNS(ns, 'path');
    fPath.setAttribute('d', forecastPts.map((pt, i) => `${i === 0 ? 'M' : 'L'} ${pt.x} ${pt.y}`).join(' '));
    fPath.setAttribute('fill', 'none');
    fPath.setAttribute('stroke', '#F59E0B');
    fPath.setAttribute('stroke-width', '2.2');
    fPath.setAttribute('stroke-dasharray', '6 4');
    svg.appendChild(fPath);
  }

  forecast.forEach((f, idx) => {
    const cx = pad.left + (series.length + idx) * slotW + slotW / 2;
    const fy = yPos(f.predicted_amount);
    const dot = document.createElementNS(ns, 'circle');
    dot.setAttribute('cx', String(cx));
    dot.setAttribute('cy', String(fy));
    dot.setAttribute('r', '4');
    dot.setAttribute('fill', '#07090E');
    dot.setAttribute('stroke', '#F59E0B');
    dot.setAttribute('stroke-width', '2');
    svg.appendChild(dot);
  });
}

function renderAutomationTable() {
  const body = document.getElementById('automation-table-body');
  if (!body) return;
  body.replaceChildren();

  if (state.automationRules.length === 0) {
    const tr = document.createElement('tr');
    const td = document.createElement('td');
    td.colSpan = 6;
    td.className = 'empty-state';
    td.textContent = 'Belum ada aturan otomasi terdaftar.';
    tr.appendChild(td);
    body.appendChild(tr);
    return;
  }

  for (const rule of state.automationRules) {
    const tr = document.createElement('tr');

    const nameTd = document.createElement('td');
    const titleDiv = document.createElement('div');
    titleDiv.style.fontWeight = '600';
    titleDiv.style.color = '#F1F5F9';
    titleDiv.textContent = rule.name;
    const metaDiv = document.createElement('div');
    metaDiv.className = 'mono text-muted';
    metaDiv.style.fontSize = '0.72rem';
    metaDiv.textContent = `${rule.interval_label || '-'} · ${shortAddr(rule.source_address, 5)} → ${shortAddr(rule.target_address, 5)}`;
    nameTd.appendChild(titleDiv);
    nameTd.appendChild(metaDiv);
    tr.appendChild(nameTd);

    appendCell(tr, rule.type === 'auto_sweep' ? 'Auto-Sweep' : 'Berkala', 'mono');
    appendCell(tr, `${formatNum(rule.amount, 2)} PI`, 'num mono');
    appendCell(tr, `${rule.executions}x`, 'num mono');
    appendCell(tr, rule.active ? 'Aktif' : 'Dijeda', rule.active ? 'status-confirmed' : 'status-pending');

    const actionTd = document.createElement('td');
    const wrap = document.createElement('div');
    wrap.className = 'toolbar-group';

    const runBtn = document.createElement('button');
    runBtn.type = 'button';
    runBtn.className = 'btn btn-primary btn-sm';
    runBtn.textContent = 'Jalankan';
    runBtn.disabled = !rule.active;
    runBtn.addEventListener('click', async () => {
      try {
        const res = await apiFetch(`/api/automation/rules/${rule.id}/run`, { method: 'POST' });
        toast(res.message);
        await refreshAllData();
      } catch (err) {
        toast(err.message, 'err');
      }
    });

    const toggleBtn = document.createElement('button');
    toggleBtn.type = 'button';
    toggleBtn.className = 'btn btn-secondary btn-sm';
    toggleBtn.textContent = rule.active ? 'Jeda' : 'Aktifkan';
    toggleBtn.addEventListener('click', async () => {
      try {
        const res = await apiFetch(`/api/automation/rules/${rule.id}/toggle`, { method: 'POST' });
        toast(res.message);
        await refreshAutomation();
      } catch (err) {
        toast(err.message, 'err');
      }
    });

    const delBtn = document.createElement('button');
    delBtn.type = 'button';
    delBtn.className = 'btn btn-danger btn-sm';
    delBtn.textContent = 'Hapus';
    delBtn.addEventListener('click', async () => {
      try {
        const res = await apiFetch(`/api/automation/rules/${rule.id}`, { method: 'DELETE' });
        toast(res.message);
        await refreshAutomation();
      } catch (err) {
        toast(err.message, 'err');
      }
    });

    wrap.appendChild(runBtn);
    wrap.appendChild(toggleBtn);
    wrap.appendChild(delBtn);
    actionTd.appendChild(wrap);
    tr.appendChild(actionTd);
    body.appendChild(tr);
  }
}

// ---------------------------------------------------------------------------
// Multi-Signature Vaults, Oracle & Insurance, and Security Audit Renderers
// ---------------------------------------------------------------------------
function populateMultisigSignerSelect(selectEl, addresses, keepValue = '') {
  if (!selectEl) return;
  selectEl.replaceChildren();
  for (const addr of addresses) {
    const acc = state.accounts.find((a) => a.address === addr);
    const opt = document.createElement('option');
    opt.value = addr;
    opt.textContent = acc ? `${acc.user_identity} (${shortAddr(addr, 5)})` : shortAddr(addr, 8);
    selectEl.appendChild(opt);
  }
  if (keepValue && addresses.includes(keepValue)) {
    selectEl.value = keepValue;
  }
}

function renderMultisigView() {
  const vaultsGrid = document.getElementById('msig-vaults-grid');
  const propVaultSel = document.getElementById('msig-prop-vault');
  const propProposerSel = document.getElementById('msig-prop-proposer');
  const activeSignerSel = document.getElementById('msig-active-signer');
  const propBody = document.getElementById('msig-proposals-body');

  if (propVaultSel) {
    const prev = propVaultSel.value;
    propVaultSel.replaceChildren();
    for (const v of state.multisigVaults) {
      const opt = document.createElement('option');
      opt.value = String(v.id);
      opt.textContent = `${v.name} · ${formatNum(v.balance, 2)} PI`;
      propVaultSel.appendChild(opt);
    }
    if (prev && state.multisigVaults.some((v) => String(v.id) === prev)) {
      propVaultSel.value = prev;
    }
  }

  const selectedVault =
    state.multisigVaults.find((v) => String(v.id) === propVaultSel?.value) || state.multisigVaults[0];
  if (selectedVault) {
    populateMultisigSignerSelect(propProposerSel, selectedVault.signers, propProposerSel?.value);
  }

  const allSigners = [
    ...new Set([
      ...state.multisigVaults.flatMap((v) => v.signers || []),
      ...state.accounts.map((a) => a.address),
    ]),
  ];
  populateMultisigSignerSelect(activeSignerSel, allSigners, activeSignerSel?.value || state.activeWalletAddress);

  if (vaultsGrid) {
    vaultsGrid.replaceChildren();
    if (state.multisigVaults.length === 0) {
      const empty = document.createElement('div');
      empty.className = 'empty-state';
      empty.textContent = 'Belum ada vault multi-sig aktif.';
      vaultsGrid.appendChild(empty);
    } else {
      for (const v of state.multisigVaults) {
        const card = document.createElement('div');
        card.className = 'pool-card';

        const head = document.createElement('div');
        head.className = 'pool-card-head';
        const title = document.createElement('strong');
        title.style.color = '#F8FAFC';
        title.textContent = v.name;
        const quorum = document.createElement('span');
        quorum.className = 'pool-apy';
        quorum.textContent = `${v.threshold}-of-${v.signers.length}`;
        head.appendChild(title);
        head.appendChild(quorum);
        card.appendChild(head);

        const bal = document.createElement('div');
        bal.className = 'oracle-price';
        bal.style.fontSize = '1.2rem';
        bal.textContent = `${formatNum(v.balance, 2)} PI`;
        card.appendChild(bal);

        const addr = document.createElement('div');
        addr.className = 'mono text-muted';
        addr.style.fontSize = '0.72rem';
        addr.textContent = shortAddr(v.address, 8);
        card.appendChild(addr);

        const sigNote = document.createElement('div');
        sigNote.className = 'text-dim';
        sigNote.style.fontSize = '0.76rem';
        sigNote.textContent = `${v.signers.length} penandatangan terdaftar`;
        card.appendChild(sigNote);

        vaultsGrid.appendChild(card);
      }
    }
  }

  if (propBody) {
    propBody.replaceChildren();
    if (state.multisigProposals.length === 0) {
      const tr = document.createElement('tr');
      const td = document.createElement('td');
      td.colSpan = 6;
      td.className = 'empty-state';
      td.textContent = 'Belum ada proposal pencairan multi-sig.';
      tr.appendChild(td);
      propBody.appendChild(tr);
      return;
    }

    for (const p of state.multisigProposals) {
      const vault = state.multisigVaults.find((v) => v.id === p.vault_id);
      const reqCount = vault?.threshold ?? 2;
      const tr = document.createElement('tr');

      const idTd = document.createElement('td');
      const idMain = document.createElement('div');
      idMain.style.fontWeight = '600';
      idMain.textContent = `#${p.id} · ${p.vault_name}`;
      idTd.appendChild(idMain);
      tr.appendChild(idTd);

      const dstTd = document.createElement('td');
      const memoEl = document.createElement('div');
      memoEl.textContent = p.memo;
      const addrEl = document.createElement('div');
      addrEl.className = 'mono text-muted';
      addrEl.style.fontSize = '0.72rem';
      addrEl.textContent = `Ke ${shortAddr(p.destination_address, 6)}`;
      dstTd.appendChild(memoEl);
      dstTd.appendChild(addrEl);
      tr.appendChild(dstTd);

      appendCell(tr, `${formatNum(p.amount, 2)} PI`, 'num mono');
      appendCell(tr, `${p.approvals.length}/${reqCount}`, 'num mono');
      appendCell(
        tr,
        p.status === 'executed' ? 'Dieksekusi' : 'Menunggu',
        p.status === 'executed' ? 'status-confirmed' : 'status-pending'
      );

      const actTd = document.createElement('td');
      if (p.status === 'pending') {
        const signBtn = document.createElement('button');
        signBtn.type = 'button';
        signBtn.className = 'btn btn-primary btn-sm';
        signBtn.textContent = 'Setujui';
        signBtn.addEventListener('click', async () => {
          const signer = document.getElementById('msig-active-signer')?.value || state.activeWalletAddress;
          try {
            const res = await apiFetch(`/api/multisig/proposals/${p.id}/sign`, {
              method: 'POST',
              body: JSON.stringify({ signer_address: signer }),
            });
            toast(res.message);
            await refreshAllData();
          } catch (err) {
            toast(err.message, 'err');
          }
        });
        actTd.appendChild(signBtn);
      } else {
        const span = document.createElement('span');
        span.className = 'text-dim mono';
        span.style.fontSize = '0.75rem';
        span.textContent = p.tx_hash ? `${p.tx_hash.slice(0, 10)}...` : 'Selesai';
        actTd.appendChild(span);
      }
      tr.appendChild(actTd);
      propBody.appendChild(tr);
    }
  }
}

function renderOracleFeeds() {
  const grid = document.getElementById('oracle-feeds-grid');
  if (!grid) return;
  grid.replaceChildren();
  const ns = 'http://www.w3.org/2000/svg';

  for (const feed of state.oracleFeeds) {
    const card = document.createElement('div');
    card.className = 'oracle-card';

    const head = document.createElement('div');
    head.style.display = 'flex';
    head.style.justifyContent = 'space-between';
    head.style.alignItems = 'center';
    const pairEl = document.createElement('span');
    pairEl.className = 'mono';
    pairEl.style.fontSize = '0.82rem';
    pairEl.style.color = '#94A3B8';
    pairEl.textContent = feed.pair;
    const chgEl = document.createElement('span');
    chgEl.className = `mono ${feed.change_pct >= 0 ? 'state-text-ok' : 'state-text-err'}`;
    chgEl.style.fontSize = '0.78rem';
    chgEl.textContent = `${feed.change_pct >= 0 ? '+' : ''}${feed.change_pct}%`;
    head.appendChild(pairEl);
    head.appendChild(chgEl);
    card.appendChild(head);

    const priceEl = document.createElement('div');
    priceEl.className = 'oracle-price';
    priceEl.textContent = `$${formatNum(feed.median_price, feed.median_price > 100 ? 2 : 4)}`;
    card.appendChild(priceEl);

    // Sparkline SVG
    const svg = document.createElementNS(ns, 'svg');
    svg.setAttribute('viewBox', '0 0 180 36');
    svg.setAttribute('class', 'oracle-spark');
    const hist = feed.history || [];
    if (hist.length > 1) {
      const min = Math.min(...hist);
      const max = Math.max(...hist);
      const range = max - min || 1;
      const pts = hist.map((val, i) => {
        const x = (i / (hist.length - 1)) * 180;
        const y = 32 - ((val - min) / range) * 26;
        return `${i === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`;
      });
      const path = document.createElementNS(ns, 'path');
      path.setAttribute('d', pts.join(' '));
      path.setAttribute('fill', 'none');
      path.setAttribute('stroke', feed.change_pct >= 0 ? '#10B981' : '#F43F5E');
      path.setAttribute('stroke-width', '2');
      svg.appendChild(path);
    }
    card.appendChild(svg);

    const foot = document.createElement('div');
    foot.className = 'text-dim mono';
    foot.style.fontSize = '0.7rem';
    foot.textContent = `Median ${feed.reporters.length} node oracle`;
    card.appendChild(foot);

    grid.appendChild(card);
  }
}

function renderInsuranceTable() {
  const body = document.getElementById('insurance-table-body');
  if (!body) return;
  body.replaceChildren();

  if (state.insurancePolicies.length === 0) {
    const tr = document.createElement('tr');
    const td = document.createElement('td');
    td.colSpan = 5;
    td.className = 'empty-state';
    td.textContent = 'Belum ada polis asuransi parametrik terdaftar.';
    tr.appendChild(td);
    body.appendChild(tr);
    return;
  }

  for (const p of state.insurancePolicies) {
    const tr = document.createElement('tr');
    const nameTd = document.createElement('td');
    const title = document.createElement('div');
    title.style.fontWeight = '600';
    title.textContent = p.name;
    const holder = document.createElement('div');
    holder.className = 'mono text-muted';
    holder.style.fontSize = '0.72rem';
    holder.textContent = shortAddr(p.holder_address, 6);
    nameTd.appendChild(title);
    nameTd.appendChild(holder);
    tr.appendChild(nameTd);

    appendCell(
      tr,
      `${p.pair} ${p.condition === 'below' ? '<' : '>'} $${formatNum(p.trigger_price, 2)}`,
      'mono'
    );
    appendCell(tr, `${formatNum(p.premium, 2)} PI`, 'num mono');
    appendCell(tr, `${formatNum(p.payout, 2)} PI`, 'num mono');
    appendCell(
      tr,
      p.status === 'paid_out' ? `Dibayar @ $${formatNum(p.triggered_price || 0, 2)}` : 'Aktif',
      p.status === 'paid_out' ? 'status-confirmed' : 'status-pending'
    );
    body.appendChild(tr);
  }
}

function renderAuditView() {
  const r = state.lastAudit;
  if (!r) return;
  const setText = (id, val) => {
    const el = document.getElementById(id);
    if (el) el.textContent = String(val);
  };
  setText('audit-score', r.score);
  setText('audit-status-text', `Status: ${r.status}`);
  setText('audit-passed', r.passed_checks);
  setText('audit-total', `/ ${r.total_checks}`);
  setText('audit-blocks', r.blocks_audited);
  setText('audit-txs', `${r.transactions_audited} tx`);
  setText('audit-merkle', `${r.merkle_root.slice(0, 16)}...`);

  const list = document.getElementById('audit-checks-list');
  if (list) {
    list.replaceChildren();
    for (const c of r.checks || []) {
      const row = document.createElement('div');
      row.className = 'audit-check-row';
      const left = document.createElement('div');
      const title = document.createElement('div');
      title.style.fontWeight = '600';
      title.style.color = '#F1F5F9';
      title.textContent = c.name;
      const detail = document.createElement('div');
      detail.className = 'text-muted';
      detail.style.fontSize = '0.82rem';
      detail.textContent = c.detail;
      left.appendChild(title);
      left.appendChild(detail);

      const status = document.createElement('span');
      status.className = `mono ${c.passed ? 'status-confirmed' : 'status-err'}`;
      status.style.fontSize = '0.8rem';
      status.style.whiteSpace = 'nowrap';
      status.textContent = c.passed ? 'LULUS' : 'GAGAL';

      row.appendChild(left);
      row.appendChild(status);
      list.appendChild(row);
    }
  }
  renderAuditHistory();
}

function renderAuditHistory() {
  const body = document.getElementById('audit-history-body');
  if (!body) return;
  body.replaceChildren();

  if (state.auditHistory.length === 0) {
    const tr = document.createElement('tr');
    const td = document.createElement('td');
    td.colSpan = 4;
    td.className = 'empty-state';
    td.textContent = 'Belum ada riwayat audit. Klik Jalankan Audit Penuh.';
    tr.appendChild(td);
    body.appendChild(tr);
    return;
  }

  for (const h of state.auditHistory) {
    const tr = document.createElement('tr');
    appendCell(tr, formatTime(h.timestamp), 'mono');
    appendCell(tr, String(h.score), 'num mono');
    appendCell(tr, h.status, h.score === 100 ? 'status-confirmed' : 'status-pending');
    appendCell(tr, `${h.passed_checks}/${h.total_checks}`, 'num mono');
    body.appendChild(tr);
  }
}

function renderRoyaltiesView() {
  const grid = document.getElementById('royalty-contracts-grid');
  const sel = document.getElementById('roy-dist-contract');
  const body = document.getElementById('royalty-dist-body');

  if (sel) {
    const prev = sel.value;
    sel.replaceChildren();
    for (const c of state.royaltyContracts) {
      const opt = document.createElement('option');
      opt.value = String(c.id);
      opt.textContent = `${c.name} (${c.recipients.length} penerima)`;
      sel.appendChild(opt);
    }
    if (prev && state.royaltyContracts.some((c) => String(c.id) === prev)) {
      sel.value = prev;
    }
  }

  if (grid) {
    grid.replaceChildren();
    if (state.royaltyContracts.length === 0) {
      const empty = document.createElement('div');
      empty.className = 'empty-state';
      empty.textContent = 'Belum ada kontrak royalti aktif.';
      grid.appendChild(empty);
    } else {
      for (const c of state.royaltyContracts) {
        const card = document.createElement('div');
        card.className = 'pool-card';

        const head = document.createElement('div');
        head.className = 'pool-card-head';
        const title = document.createElement('strong');
        title.style.color = '#F8FAFC';
        title.textContent = c.name;
        const tot = document.createElement('span');
        tot.className = 'pool-apy';
        tot.textContent = `${formatNum(c.total_distributed, 2)} PI`;
        head.appendChild(title);
        head.appendChild(tot);
        card.appendChild(head);

        for (const r of c.recipients || []) {
          const line = document.createElement('div');
          line.className = 'mono text-muted';
          line.style.fontSize = '0.76rem';
          line.textContent = `${r.share_pct}% · ${r.label} (${shortAddr(r.address, 4)})`;
          card.appendChild(line);
        }
        grid.appendChild(card);
      }
    }
  }

  if (body) {
    body.replaceChildren();
    if (state.royaltyDistributions.length === 0) {
      const tr = document.createElement('tr');
      const td = document.createElement('td');
      td.colSpan = 4;
      td.className = 'empty-state';
      td.textContent = 'Belum ada distribusi pendapatan yang dijalankan.';
      tr.appendChild(td);
      body.appendChild(tr);
      return;
    }

    for (const d of state.royaltyDistributions) {
      const tr = document.createElement('tr');
      appendCell(tr, formatTime(d.timestamp), 'mono');
      appendCell(tr, d.contract_name);
      appendCell(
        tr,
        (d.payouts || []).map((p) => `${p.label}: ${formatNum(p.amount, 2)} PI`).join(' · '),
        'mono text-muted'
      );
      appendCell(tr, `${formatNum(d.total_amount, 2)} PI`, 'num mono');
      body.appendChild(tr);
    }
  }
}

function renderBenchmarkView(res) {
  if (!res) return;
  const setText = (id, val) => {
    const el = document.getElementById(id);
    if (el) el.textContent = String(val);
  };
  setText('bench-ops', formatNum(res.ops_per_sec, 0));
  setText('bench-total', `Total durasi: ${res.total_ms} ms (${res.iterations} iterasi)`);
  setText('bench-p50', res.p50_ms.toFixed(4));
  setText('bench-p95', `${res.p95_ms.toFixed(3)}ms`);
  setText('bench-p99', `p99 ${res.p99_ms.toFixed(3)}ms`);
  setText('bench-heap', `${res.heap_mb} MB`);
  setText('bench-rss', `RSS ${res.rss_mb} MB`);

  const svg = document.getElementById('bench-chart-svg');
  if (!svg) return;
  const ns = 'http://www.w3.org/2000/svg';
  svg.replaceChildren();

  const buckets = res.histogram || [];
  if (buckets.length === 0) return;

  const width = 680;
  const height = 220;
  const pad = { top: 20, right: 20, bottom: 38, left: 46 };
  svg.setAttribute('viewBox', `0 0 ${width} ${height}`);

  const maxCount = Math.max(1, ...buckets.map((b) => b.count));
  const innerW = width - pad.left - pad.right;
  const innerH = height - pad.top - pad.bottom;
  const slotW = innerW / buckets.length;
  const barW = Math.max(18, slotW * 0.62);

  buckets.forEach((b, idx) => {
    const cx = pad.left + idx * slotW + slotW / 2;
    const barH = Math.max(2, (b.count / maxCount) * innerH);
    const barY = pad.top + innerH - barH;

    const rect = document.createElementNS(ns, 'rect');
    rect.setAttribute('x', String(cx - barW / 2));
    rect.setAttribute('y', String(barY));
    rect.setAttribute('width', String(barW));
    rect.setAttribute('height', String(barH));
    rect.setAttribute('rx', '4');
    rect.setAttribute('fill', 'rgba(34,211,238,0.45)');
    rect.setAttribute('stroke', '#22D3EE');
    rect.setAttribute('stroke-width', '1');
    svg.appendChild(rect);

    const valLbl = document.createElementNS(ns, 'text');
    valLbl.setAttribute('x', String(cx));
    valLbl.setAttribute('y', String(barY - 5));
    valLbl.setAttribute('text-anchor', 'middle');
    valLbl.setAttribute('fill', '#E2E8F0');
    valLbl.setAttribute('font-size', '10');
    valLbl.setAttribute('font-family', 'JetBrains Mono, monospace');
    valLbl.textContent = String(b.count);
    svg.appendChild(valLbl);

    const xLbl = document.createElementNS(ns, 'text');
    xLbl.setAttribute('x', String(cx));
    xLbl.setAttribute('y', String(height - 14));
    xLbl.setAttribute('text-anchor', 'middle');
    xLbl.setAttribute('fill', '#94A3B8');
    xLbl.setAttribute('font-size', '9.5');
    xLbl.setAttribute('font-family', 'JetBrains Mono, monospace');
    xLbl.textContent = b.label;
    svg.appendChild(xLbl);
  });
}

function renderAmmView() {
  const grid = document.getElementById('amm-pools-grid');
  if (grid) {
    grid.replaceChildren();
    for (const pool of state.ammPools) {
      const card = document.createElement('div');
      card.className = 'pool-card';

      const head = document.createElement('div');
      head.className = 'pool-card-head';
      const title = document.createElement('strong');
      title.style.color = '#F8FAFC';
      title.textContent = `Pool ${pool.pair}`;
      const fee = document.createElement('span');
      fee.className = 'pool-apy';
      fee.textContent = `${(pool.fee_bps / 100).toFixed(2)}% fee`;
      head.appendChild(title);
      head.appendChild(fee);
      card.appendChild(head);

      const spot = document.createElement('div');
      spot.className = 'oracle-price';
      spot.style.fontSize = '1.2rem';
      spot.textContent = `1 ${pool.base_asset} = ${formatNum(pool.spot_price, 4)} ${pool.quote_asset}`;
      card.appendChild(spot);

      const resLine = document.createElement('div');
      resLine.className = 'mono text-muted';
      resLine.style.fontSize = '0.76rem';
      resLine.textContent = `Cadangan: ${formatNum(pool.reserve_base, 2)} ${pool.base_asset} / ${formatNum(pool.reserve_quote, 2)} ${pool.quote_asset}`;
      card.appendChild(resLine);

      const kLine = document.createElement('div');
      kLine.className = 'mono text-dim';
      kLine.style.fontSize = '0.72rem';
      kLine.textContent = `LP: ${formatNum(pool.total_lp_shares, 2)} · Swap: ${pool.swaps_count}x`;
      card.appendChild(kLine);

      grid.appendChild(card);
    }
  }
  renderAmmCurve();
}

function renderAmmCurve() {
  const svg = document.getElementById('amm-curve-svg');
  if (!svg) return;
  const selId = document.getElementById('amm-pool-select')?.value || 'amm-pi-usd';
  const pool = state.ammPools.find((p) => p.id === selId) || state.ammPools[0];
  if (!pool) return;

  const ns = 'http://www.w3.org/2000/svg';
  svg.replaceChildren();
  const width = 620;
  const height = 240;
  const pad = { top: 20, right: 24, bottom: 36, left: 56 };
  svg.setAttribute('viewBox', `0 0 ${width} ${height}`);

  const innerW = width - pad.left - pad.right;
  const innerH = height - pad.top - pad.bottom;
  const k = pool.reserve_base * pool.reserve_quote;

  const xMin = pool.reserve_base * 0.4;
  const xMax = pool.reserve_base * 2.1;
  const yMax = k / xMin;

  const toX = (x) => pad.left + ((x - xMin) / (xMax - xMin)) * innerW;
  const toY = (y) => pad.top + innerH - Math.min(1, y / yMax) * innerH;

  // Axes
  const ax = document.createElementNS(ns, 'path');
  ax.setAttribute('d', `M ${pad.left} ${pad.top} L ${pad.left} ${pad.top + innerH} L ${width - pad.right} ${pad.top + innerH}`);
  ax.setAttribute('fill', 'none');
  ax.setAttribute('stroke', 'rgba(148,163,184,0.35)');
  svg.appendChild(ax);

  // Hyperbola y = k / x
  const pts = [];
  for (let i = 0; i <= 40; i++) {
    const x = xMin + ((xMax - xMin) * i) / 40;
    const y = k / x;
    pts.push(`${i === 0 ? 'M' : 'L'} ${toX(x).toFixed(1)} ${toY(y).toFixed(1)}`);
  }
  const curve = document.createElementNS(ns, 'path');
  curve.setAttribute('d', pts.join(' '));
  curve.setAttribute('fill', 'none');
  curve.setAttribute('stroke', '#22D3EE');
  curve.setAttribute('stroke-width', '2.4');
  svg.appendChild(curve);

  // Current reserve dot
  const cx = toX(pool.reserve_base);
  const cy = toY(pool.reserve_quote);
  const dot = document.createElementNS(ns, 'circle');
  dot.setAttribute('cx', cx.toFixed(1));
  dot.setAttribute('cy', cy.toFixed(1));
  dot.setAttribute('r', '6');
  dot.setAttribute('fill', '#F59E0B');
  dot.setAttribute('stroke', '#07090E');
  dot.setAttribute('stroke-width', '2');
  svg.appendChild(dot);

  const lbl = document.createElementNS(ns, 'text');
  lbl.setAttribute('x', String(Math.min(width - pad.right - 80, cx + 10)));
  lbl.setAttribute('y', String(Math.max(pad.top + 14, cy - 8)));
  lbl.setAttribute('fill', '#FBBF24');
  lbl.setAttribute('font-size', '10.5');
  lbl.setAttribute('font-family', 'JetBrains Mono, monospace');
  lbl.textContent = `${formatNum(pool.reserve_base, 0)} ${pool.base_asset} · ${formatNum(pool.reserve_quote, 0)} ${pool.quote_asset}`;
  svg.appendChild(lbl);

  const xAxis = document.createElementNS(ns, 'text');
  xAxis.setAttribute('x', String(pad.left + innerW / 2));
  xAxis.setAttribute('y', String(height - 10));
  xAxis.setAttribute('text-anchor', 'middle');
  xAxis.setAttribute('fill', '#94A3B8');
  xAxis.setAttribute('font-size', '10.5');
  xAxis.setAttribute('font-family', 'JetBrains Mono, monospace');
  xAxis.textContent = `Cadangan ${pool.base_asset} (x)`;
  svg.appendChild(xAxis);
}

async function updateAmmQuotePreview() {
  const box = document.getElementById('amm-quote-box');
  if (!box) return;
  const poolId = document.getElementById('amm-pool-select')?.value || 'amm-pi-usd';
  const direction = document.getElementById('amm-direction')?.value || 'base_to_quote';
  const amountIn = Number(document.getElementById('amm-amount')?.value) || 0;
  if (amountIn <= 0) {
    box.textContent = 'Estimasi output: -';
    return;
  }
  try {
    const q = await apiFetch('/api/amm/quote', {
      method: 'POST',
      body: JSON.stringify({ pool_id: poolId, direction, amount_in: amountIn }),
    });
    box.textContent = `Output: ${formatNum(q.amount_out, 4)} ${q.out_asset} · Fee: ${formatNum(q.fee_amount, 4)} ${q.in_asset} · Dampak harga: ${q.price_impact_pct}%`;
  } catch {
    box.textContent = 'Estimasi output: -';
  }
}

function renderEventsAndWebhooks() {
  const badge = document.getElementById('sidebar-unread-count');
  if (badge) {
    badge.textContent = String(state.unreadEvents);
    badge.hidden = state.unreadEvents <= 0;
  }

  const list = document.getElementById('events-list');
  if (list) {
    list.replaceChildren();
    if (state.events.length === 0) {
      const empty = document.createElement('div');
      empty.className = 'empty-state';
      empty.textContent = 'Tidak ada peristiwa pada tingkat ini.';
      list.appendChild(empty);
    } else {
      for (const ev of state.events) {
        const row = document.createElement('div');
        row.className = 'audit-check-row';
        const left = document.createElement('div');
        const head = document.createElement('div');
        head.style.fontWeight = ev.read ? '500' : '700';
        head.style.color = ev.read ? '#CBD5E1' : '#FFFFFF';
        head.textContent = `${ev.category} · ${ev.title}`;
        const detail = document.createElement('div');
        detail.className = 'text-muted';
        detail.style.fontSize = '0.8rem';
        detail.textContent = ev.detail;
        const ts = document.createElement('div');
        ts.className = 'mono text-dim';
        ts.style.fontSize = '0.7rem';
        ts.textContent = formatTime(ev.timestamp);
        left.appendChild(head);
        left.appendChild(detail);
        left.appendChild(ts);

        const sev = document.createElement('span');
        sev.className = `mono ${ev.severity === 'critical' ? 'status-err' : ev.severity === 'warning' ? 'status-pending' : 'state-text-ok'}`;
        sev.style.fontSize = '0.72rem';
        sev.style.textTransform = 'uppercase';
        sev.textContent = ev.severity;

        row.appendChild(left);
        row.appendChild(sev);
        list.appendChild(row);
      }
    }
  }

  const whBody = document.getElementById('webhooks-body');
  if (whBody) {
    whBody.replaceChildren();
    if (state.webhooks.length === 0) {
      const tr = document.createElement('tr');
      const td = document.createElement('td');
      td.colSpan = 3;
      td.className = 'empty-state';
      td.textContent = 'Belum ada webhook terdaftar.';
      tr.appendChild(td);
      whBody.appendChild(tr);
    } else {
      for (const w of state.webhooks) {
        const tr = document.createElement('tr');
        const tdName = document.createElement('td');
        const nameEl = document.createElement('div');
        nameEl.style.fontWeight = '600';
        nameEl.textContent = w.name;
        const urlEl = document.createElement('div');
        urlEl.className = 'mono text-muted';
        urlEl.style.fontSize = '0.7rem';
        urlEl.textContent = `${w.url} · ${w.secret_preview}`;
        tdName.appendChild(nameEl);
        tdName.appendChild(urlEl);
        tr.appendChild(tdName);

        appendCell(tr, w.event_type, 'mono');

        const tdAct = document.createElement('td');
        const grp = document.createElement('div');
        grp.className = 'toolbar-group';

        const testBtn = document.createElement('button');
        testBtn.type = 'button';
        testBtn.className = 'btn btn-secondary btn-sm';
        testBtn.textContent = 'Uji';
        testBtn.addEventListener('click', async () => {
          try {
            const res = await apiFetch(`/api/webhooks/${w.id}/test`, { method: 'POST' });
            showInline('wh-msg', `${res.message} Signature: ${res.delivery.signature_header}`);
            toast(res.message);
            await refreshEventsAndWebhooks();
          } catch (err) {
            showInline('wh-msg', err.message, true);
          }
        });

        const delBtn = document.createElement('button');
        delBtn.type = 'button';
        delBtn.className = 'btn btn-danger btn-sm';
        delBtn.textContent = 'Hapus';
        delBtn.addEventListener('click', async () => {
          try {
            const res = await apiFetch(`/api/webhooks/${w.id}`, { method: 'DELETE' });
            toast(res.message);
            await refreshEventsAndWebhooks();
          } catch (err) {
            toast(err.message, 'err');
          }
        });

        grp.appendChild(testBtn);
        grp.appendChild(delBtn);
        tdAct.appendChild(grp);
        tr.appendChild(tdAct);
        whBody.appendChild(tr);
      }
    }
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

function renderFounderView() {
  const data = state.founderData;
  if (!data || !data.founder) return;
  const f = data.founder;
  const st = data.stats || {};

  const setText = (id, val) => {
    const el = document.getElementById(id);
    if (el) el.textContent = String(val);
  };

  setText('obs-founder-name', f.name);
  setText('obs-founder-email', f.email);
  setText('obs-founder-addr', f.wallet_address);

  setText('founder-name', f.name);
  setText('founder-email', f.email);
  setText('founder-role', `${f.role} · ${f.network || 'Pi Mainnet'}`);
  setText('founder-wallet-addr', f.wallet_address);
  setText('founder-payment-uri', f.payment_uri || `pi://pay?to=${f.wallet_address}`);
  setText('founder-did-id', f.did_id || '-');
  setText('founder-bal-pi', formatNum(f.balances?.PI || 0, 2));
  setText('founder-strkey-status', f.strkey_valid ? 'StrKey Ed25519 · CRC16-XModem Valid' : 'Format tidak valid');
  setText('founder-royalty-count', st.royalty_contracts || 0);
  setText('founder-vesting-count', st.vesting_schedules || 0);
  setText('founder-open-inv-count', st.open_invoices || 0);
  setText('founder-decree-count', st.decrees_count || 0);
  setText('founder-tx-count', st.total_tx_count || 0);

  const sharePct = Number.isFinite(Number(f.pi_share_pct)) ? Number(f.pi_share_pct) : 100;
  setText('founder-pi-share-pct', sharePct);
  setText(
    'founder-pi-share-label',
    `${sharePct}% PI Mainnet (${formatNum(f.balances?.USD || 0, 2)} USD · ${formatNum(f.balances?.ETH || 0, 4)} ETH)`
  );
  const bar = document.getElementById('founder-pi-share-bar');
  if (bar) bar.style.width = `${Math.min(100, Math.max(0, sharePct))}%`;

  const m = data.mainnet || {};
  setText('founder-mainnet-mode', m.connection_mode === 'configured' ? 'API Mainnet Terkonfigurasi' : 'Mode: Buku Besar Pi Mainnet');
  setText('founder-mainnet-note', m.note || '');

  const ftxTo = document.getElementById('ftx-to');
  if (ftxTo && !ftxTo.value) {
    const alt = state.accounts.find((a) => a.address !== f.wallet_address);
    if (alt) ftxTo.value = alt.address;
  }
  const batchSender = document.getElementById('batch-sender');
  if (batchSender && !batchSender.value) batchSender.value = f.wallet_address;
  const invRec = document.getElementById('inv-recipient');
  if (invRec && !invRec.value) invRec.value = f.wallet_address;
  const invPayer = document.getElementById('inv-payer');
  if (invPayer && !invPayer.value) {
    const alt = state.accounts.find((a) => a.address !== f.wallet_address);
    if (alt) invPayer.value = alt.address;
  }

  const claimStatus = document.getElementById('founder-claim-status');
  if (claimStatus) {
    if (f.linked_user_id) {
      claimStatus.textContent = `Terverifikasi & ditautkan ke ID pengguna #${f.linked_user_id}.`;
      claimStatus.style.color = '#34D399';
    } else {
      claimStatus.textContent = `Belum ditautkan ke sesi login. Masuk menggunakan ${f.email} untuk mengunci otorisasi Founder.`;
      claimStatus.style.color = '#94A3B8';
    }
  }

  const decreeList = document.getElementById('founder-decrees-list');
  if (decreeList) {
    decreeList.replaceChildren();
    for (const d of data.decrees || []) {
      const row = document.createElement('div');
      row.className = 'audit-check-row';
      row.style.flexDirection = 'column';
      row.style.alignItems = 'flex-start';
      row.style.gap = '4px';

      const head = document.createElement('div');
      head.style.fontWeight = '700';
      head.style.color = '#FFFFFF';
      head.textContent = `${d.code} · ${d.title}`;

      const body = document.createElement('div');
      body.className = 'text-muted';
      body.style.fontSize = '0.84rem';
      body.textContent = d.content;

      const meta = document.createElement('div');
      meta.className = 'mono text-dim';
      meta.style.fontSize = '0.72rem';
      meta.textContent = `Segel SHA-256: ${String(d.seal_hash || '').slice(0, 24)}... · ${formatTime(d.created_at)}`;

      row.appendChild(head);
      row.appendChild(body);
      row.appendChild(meta);
      decreeList.appendChild(row);
    }
  }

  const txBody = document.getElementById('founder-tx-body');
  if (txBody) {
    txBody.replaceChildren();
    const list = data.recent_transactions || [];
    if (list.length === 0) {
      const tr = document.createElement('tr');
      const td = document.createElement('td');
      td.colSpan = 5;
      td.className = 'empty-state';
      td.textContent = 'Belum ada transaksi pada Dompet Founder.';
      tr.appendChild(td);
      txBody.appendChild(tr);
    } else {
      for (const tx of list) {
        const tr = document.createElement('tr');
        appendCell(tr, shortAddr(tx.sender_address), 'mono');
        appendCell(tr, shortAddr(tx.receiver_address), 'mono');
        appendCell(tr, `${formatNum(tx.amount, 2)} ${tx.currency || 'PI'}`, 'num');
        appendCell(tr, tx.memo || '-');
        appendCell(tr, tx.status || 'confirmed', tx.status === 'confirmed' ? 'status-confirmed' : 'status-pending');
        txBody.appendChild(tr);
      }
    }
  }
}

function renderVestingView() {
  const data = state.vestingData || { summary: null, schedules: [] };
  const s = data.summary || { total_locked: 0, total_claimable: 0, total_claimed: 0, count: 0 };
  const setText = (id, val) => {
    const el = document.getElementById(id);
    if (el) el.textContent = String(val);
  };
  setText('vest-total-locked', formatNum(s.total_locked, 2));
  setText('vest-total-claimable', formatNum(s.total_claimable, 2));
  setText('vest-total-claimed', formatNum(s.total_claimed, 2));
  setText('vest-count', s.count);

  const list = document.getElementById('vesting-list');
  if (!list) return;
  list.replaceChildren();
  const schedules = data.schedules || [];
  if (schedules.length === 0) {
    const empty = document.createElement('div');
    empty.className = 'empty-state';
    empty.textContent = 'Belum ada jadwal vesting aktif.';
    list.appendChild(empty);
    return;
  }

  for (const v of schedules) {
    const card = document.createElement('div');
    card.className = 'oracle-card';
    card.style.marginBottom = '14px';

    const top = document.createElement('div');
    top.style.display = 'flex';
    top.style.justifyContent = 'space-between';
    top.style.alignItems = 'flex-start';
    top.style.gap = '12px';

    const titleWrap = document.createElement('div');
    const title = document.createElement('div');
    title.style.fontWeight = '700';
    title.style.color = '#FFFFFF';
    title.textContent = v.label;
    const sub = document.createElement('div');
    sub.className = 'mono text-dim';
    sub.style.fontSize = '0.75rem';
    sub.textContent = `${v.beneficiary_name} · ${shortAddr(v.beneficiary_address)}`;
    titleWrap.appendChild(title);
    titleWrap.appendChild(sub);

    const statusEl = document.createElement('span');
    statusEl.className = `mono ${v.status === 'completed' ? 'state-text-ok' : v.status === 'cliff_locked' ? 'status-pending' : 'state-text-ok'}`;
    statusEl.style.fontSize = '0.72rem';
    statusEl.style.textTransform = 'uppercase';
    statusEl.textContent =
      v.status === 'completed' ? 'Selesai' : v.status === 'cliff_locked' ? 'Terkunci Cliff' : 'Vesting Aktif';

    top.appendChild(titleWrap);
    top.appendChild(statusEl);

    const barOuter = document.createElement('div');
    barOuter.style.height = '6px';
    barOuter.style.background = 'rgba(255,255,255,0.08)';
    barOuter.style.borderRadius = '3px';
    barOuter.style.margin = '10px 0';
    barOuter.style.overflow = 'hidden';
    const barInner = document.createElement('div');
    barInner.style.height = '100%';
    barInner.style.width = `${Math.min(100, Math.max(0, v.progress_pct))}%`;
    barInner.style.background = 'linear-gradient(90deg, #06b6d4, #22d3ee)';
    barOuter.appendChild(barInner);

    const metrics = document.createElement('div');
    metrics.className = 'mono text-muted';
    metrics.style.fontSize = '0.76rem';
    metrics.style.display = 'flex';
    metrics.style.flexWrap = 'wrap';
    metrics.style.gap = '12px';
    metrics.textContent =
      `Progres: ${v.progress_pct}% (${v.elapsed_days}/${v.duration_days}h · cliff ${v.cliff_days}h) · ` +
      `Siap Klaim: ${formatNum(v.claimable_amount, 2)} PI · Diklaim: ${formatNum(v.claimed_amount, 2)}/${formatNum(v.total_amount, 2)} PI`;

    const actions = document.createElement('div');
    actions.className = 'toolbar-group';
    actions.style.marginTop = '10px';

    const advBtn = document.createElement('button');
    advBtn.type = 'button';
    advBtn.className = 'btn btn-secondary btn-sm';
    advBtn.textContent = 'Simulasi +30 Hari';
    advBtn.disabled = v.status === 'completed';
    advBtn.addEventListener('click', async () => {
      try {
        const res = await apiFetch(`/api/vesting/${v.id}/advance`, {
          method: 'POST',
          body: JSON.stringify({ days: 30 }),
        });
        toast(res.message);
        await refreshVesting();
      } catch (err) {
        toast(err.message, 'err');
      }
    });

    const claimBtn = document.createElement('button');
    claimBtn.type = 'button';
    claimBtn.className = 'btn btn-primary btn-sm';
    claimBtn.textContent = 'Klaim Token';
    claimBtn.disabled = v.claimable_amount <= 0;
    claimBtn.addEventListener('click', async () => {
      try {
        const res = await apiFetch(`/api/vesting/${v.id}/claim`, { method: 'POST' });
        toast(res.message);
        await refreshAllData();
      } catch (err) {
        toast(err.message, 'err');
      }
    });

    actions.appendChild(advBtn);
    actions.appendChild(claimBtn);

    card.appendChild(top);
    card.appendChild(barOuter);
    card.appendChild(metrics);
    card.appendChild(actions);
    list.appendChild(card);
  }
}

function renderBatchView() {
  const body = document.getElementById('batch-history-body');
  if (!body) return;
  body.replaceChildren();
  const list = state.batchHistory || [];
  if (list.length === 0) {
    const tr = document.createElement('tr');
    const td = document.createElement('td');
    td.colSpan = 4;
    td.className = 'empty-state';
    td.textContent = 'Belum ada riwayat batch payout.';
    tr.appendChild(td);
    body.appendChild(tr);
    return;
  }
  for (const b of list) {
    const tr = document.createElement('tr');
    appendCell(tr, b.title);
    appendCell(tr, String(b.recipients_count), 'num');
    appendCell(tr, `${formatNum(b.total_amount, 2)} PI`, 'num');
    appendCell(tr, `#${b.block_index}`, 'mono');
    body.appendChild(tr);
  }
}

function renderInvoicesView() {
  const data = state.invoicesData || { summary: null, invoices: [] };
  const s = data.summary || { open_count: 0, open_volume_pi: 0, paid_count: 0, total_count: 0 };
  const setText = (id, val) => {
    const el = document.getElementById(id);
    if (el) el.textContent = String(val);
  };
  setText('inv-open-count', s.open_count);
  setText('inv-open-volume', formatNum(s.open_volume_pi, 2));
  setText('inv-paid-count', s.paid_count);
  setText('inv-total-count', s.total_count);

  const listEl = document.getElementById('invoices-list');
  if (!listEl) return;
  listEl.replaceChildren();
  const list = data.invoices || [];
  if (list.length === 0) {
    const empty = document.createElement('div');
    empty.className = 'empty-state';
    empty.textContent = 'Belum ada tagihan on-chain.';
    listEl.appendChild(empty);
    return;
  }

  for (const inv of list) {
    const card = document.createElement('div');
    card.className = 'oracle-card';
    card.style.marginBottom = '12px';

    const top = document.createElement('div');
    top.style.display = 'flex';
    top.style.justifyContent = 'space-between';
    top.style.gap = '10px';

    const titleWrap = document.createElement('div');
    const title = document.createElement('div');
    title.style.fontWeight = '700';
    title.style.color = '#FFFFFF';
    title.textContent = `${inv.code} · ${formatNum(inv.amount, 2)} PI`;
    const memo = document.createElement('div');
    memo.className = 'text-muted';
    memo.style.fontSize = '0.84rem';
    memo.textContent = `${inv.memo} → ${inv.recipient_name}`;
    titleWrap.appendChild(title);
    titleWrap.appendChild(memo);

    const status = document.createElement('span');
    status.className = `mono ${inv.status === 'paid' ? 'state-text-ok' : inv.status === 'cancelled' ? 'status-err' : 'status-pending'}`;
    status.style.fontSize = '0.72rem';
    status.style.textTransform = 'uppercase';
    status.textContent = inv.status === 'paid' ? 'Lunas' : inv.status === 'cancelled' ? 'Batal' : 'Terbuka';

    top.appendChild(titleWrap);
    top.appendChild(status);

    const uri = document.createElement('div');
    uri.className = 'mono text-dim';
    uri.style.fontSize = '0.72rem';
    uri.style.marginTop = '6px';
    uri.style.wordBreak = 'break-all';
    uri.textContent = inv.payment_uri;

    const actions = document.createElement('div');
    actions.className = 'toolbar-group';
    actions.style.marginTop = '10px';

    const copyBtn = document.createElement('button');
    copyBtn.type = 'button';
    copyBtn.className = 'btn btn-ghost btn-sm';
    copyBtn.textContent = 'Salin URI';
    copyBtn.addEventListener('click', () => copyText(inv.payment_uri, `URI ${inv.code}`));
    actions.appendChild(copyBtn);

    if (inv.status === 'open') {
      const payBtn = document.createElement('button');
      payBtn.type = 'button';
      payBtn.className = 'btn btn-primary btn-sm';
      payBtn.textContent = 'Bayar Sekarang';
      payBtn.addEventListener('click', async () => {
        const payerAddr =
          document.getElementById('inv-payer')?.value.trim() ||
          state.activeWalletAddress ||
          '';
        try {
          const res = await apiFetch(`/api/invoices/${inv.id}/pay`, {
            method: 'POST',
            body: JSON.stringify({ payer_address: payerAddr }),
          });
          toast(res.message);
          await refreshAllData();
        } catch (err) {
          toast(err.message, 'err');
        }
      });
      actions.appendChild(payBtn);

      const cancelBtn = document.createElement('button');
      cancelBtn.type = 'button';
      cancelBtn.className = 'btn btn-secondary btn-sm';
      cancelBtn.textContent = 'Batalkan';
      cancelBtn.addEventListener('click', async () => {
        try {
          const res = await apiFetch(`/api/invoices/${inv.id}/cancel`, { method: 'POST' });
          toast(res.message);
          await refreshInvoices();
        } catch (err) {
          toast(err.message, 'err');
        }
      });
      actions.appendChild(cancelBtn);
    }

    card.appendChild(top);
    card.appendChild(uri);
    card.appendChild(actions);
    listEl.appendChild(card);
  }
}

function renderContactsView() {
  const listEl = document.getElementById('contacts-list');
  if (!listEl) return;
  listEl.replaceChildren();
  const list = state.contacts || [];
  if (list.length === 0) {
    const empty = document.createElement('div');
    empty.className = 'empty-state';
    empty.textContent = 'Belum ada kontak SCP tersimpan.';
    listEl.appendChild(empty);
    return;
  }

  for (const c of list) {
    const card = document.createElement('div');
    card.className = 'oracle-card';
    card.style.marginBottom = '12px';

    const top = document.createElement('div');
    top.style.display = 'flex';
    top.style.justifyContent = 'space-between';
    top.style.alignItems = 'flex-start';
    top.style.gap = '10px';

    const info = document.createElement('div');
    const name = document.createElement('div');
    name.style.fontWeight = '700';
    name.style.color = '#FFFFFF';
    name.textContent = `${c.label} · ${c.category}`;
    const addr = document.createElement('div');
    addr.className = 'mono text-dim';
    addr.style.fontSize = '0.73rem';
    addr.style.wordBreak = 'break-all';
    addr.textContent = c.address;
    info.appendChild(name);
    info.appendChild(addr);
    if (c.note) {
      const note = document.createElement('div');
      note.className = 'text-muted';
      note.style.fontSize = '0.8rem';
      note.style.marginTop = '4px';
      note.textContent = c.note;
      info.appendChild(note);
    }

    const badge = document.createElement('span');
    badge.className = `mono ${c.strkey_valid ? 'state-text-ok' : 'status-err'}`;
    badge.style.fontSize = '0.72rem';
    badge.textContent = c.strkey_valid ? 'VALID' : 'INVALID';

    top.appendChild(info);
    top.appendChild(badge);

    const actions = document.createElement('div');
    actions.className = 'toolbar-group';
    actions.style.marginTop = '10px';

    const copyBtn = document.createElement('button');
    copyBtn.type = 'button';
    copyBtn.className = 'btn btn-ghost btn-sm';
    copyBtn.textContent = 'Salin';
    copyBtn.addEventListener('click', () => copyText(c.address, `Alamat ${c.label}`));

    const sendFounderBtn = document.createElement('button');
    sendFounderBtn.type = 'button';
    sendFounderBtn.className = 'btn btn-secondary btn-sm';
    sendFounderBtn.textContent = 'Kirim dari Founder';
    sendFounderBtn.addEventListener('click', () => {
      switchView('founder');
      const el = document.getElementById('ftx-to');
      if (el) el.value = c.address;
      document.getElementById('ftx-amount')?.focus();
    });

    const billBtn = document.createElement('button');
    billBtn.type = 'button';
    billBtn.className = 'btn btn-secondary btn-sm';
    billBtn.textContent = 'Tagih';
    billBtn.addEventListener('click', () => {
      switchView('tagihan');
      const el = document.getElementById('inv-recipient');
      if (el) el.value = c.address;
      document.getElementById('inv-amount')?.focus();
    });

    const delBtn = document.createElement('button');
    delBtn.type = 'button';
    delBtn.className = 'btn btn-ghost btn-sm';
    delBtn.textContent = 'Hapus';
    delBtn.addEventListener('click', async () => {
      try {
        const res = await apiFetch(`/api/contacts/${c.id}`, { method: 'DELETE' });
        toast(res.message);
        await refreshContacts();
      } catch (err) {
        toast(err.message, 'err');
      }
    });

    actions.appendChild(copyBtn);
    actions.appendChild(sendFounderBtn);
    actions.appendChild(billBtn);
    actions.appendChild(delBtn);

    card.appendChild(top);
    card.appendChild(actions);
    listEl.appendChild(card);
  }
}

function renderMerkleDetail() {
  const m = state.currentMerkle;
  if (!m) return;
  const rootEl = document.getElementById('merkle-root-display');
  if (rootEl) rootEl.textContent = m.merkle_root;

  const leavesEl = document.getElementById('merkle-leaves-list');
  if (leavesEl) {
    leavesEl.replaceChildren();
    m.leaves.forEach((leaf, idx) => {
      const row = document.createElement('div');
      row.className = 'audit-check-row';
      row.style.cursor = 'pointer';
      row.style.borderColor = idx === m.selected_leaf_index ? 'rgba(34,211,238,0.55)' : '';

      const left = document.createElement('div');
      const title = document.createElement('div');
      title.style.fontWeight = '600';
      title.style.color = idx === m.selected_leaf_index ? '#22D3EE' : '#FFFFFF';
      title.textContent = leaf.tx_id ? `TX #${leaf.tx_id} · ${formatNum(leaf.amount, 2)} ${leaf.currency}` : leaf.memo;
      const hash = document.createElement('div');
      hash.className = 'mono text-dim';
      hash.style.fontSize = '0.7rem';
      hash.textContent = `${String(leaf.hash).slice(0, 28)}...`;
      left.appendChild(title);
      left.appendChild(hash);

      const tag = document.createElement('span');
      tag.className = `mono ${idx === m.selected_leaf_index ? 'state-text-ok' : 'text-dim'}`;
      tag.style.fontSize = '0.72rem';
      tag.textContent = idx === m.selected_leaf_index ? 'DIPILIH' : 'PILIH';

      row.appendChild(left);
      row.appendChild(tag);
      row.addEventListener('click', () => loadMerkleBlock(m.block_index, idx));
      leavesEl.appendChild(row);
    });
  }

  // Render minimal inline SVG Merkle tree diagram
  const svgWrap = document.getElementById('merkle-svg-wrap');
  if (svgWrap) {
    svgWrap.replaceChildren();
    const ns = 'http://www.w3.org/2000/svg';
    const levels = m.tree_levels || [];
    const width = 460;
    const levelH = 56;
    const height = Math.max(120, levels.length * levelH + 24);
    const svg = document.createElementNS(ns, 'svg');
    svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
    svg.setAttribute('width', '100%');
    svg.style.background = 'rgba(7,11,20,0.55)';
    svg.style.border = '1px solid rgba(255,255,255,0.08)';
    svg.style.borderRadius = '6px';

    const coords = [];
    for (let l = 0; l < levels.length; l++) {
      const y = height - 28 - l * levelH;
      const count = levels[l].length;
      const row = [];
      for (let i = 0; i < count; i++) {
        const x = (width / (count + 1)) * (i + 1);
        row.push({ x, y, hash: levels[l][i] });
      }
      coords.push(row);
    }

    for (let l = 0; l < coords.length - 1; l++) {
      const children = coords[l];
      const parents = coords[l + 1];
      for (let i = 0; i < children.length; i++) {
        const parent = parents[Math.floor(i / 2)];
        const line = document.createElementNS(ns, 'line');
        line.setAttribute('x1', String(children[i].x));
        line.setAttribute('y1', String(children[i].y));
        line.setAttribute('x2', String(parent.x));
        line.setAttribute('y2', String(parent.y));
        line.setAttribute('stroke', 'rgba(34,211,238,0.35)');
        line.setAttribute('stroke-width', '1.5');
        svg.appendChild(line);
      }
    }

    for (let l = 0; l < coords.length; l++) {
      const isRoot = l === coords.length - 1;
      for (let i = 0; i < coords[l].length; i++) {
        const node = coords[l][i];
        const isSelected = l === 0 && i === m.selected_leaf_index;
        const rect = document.createElementNS(ns, 'rect');
        rect.setAttribute('x', String(node.x - 36));
        rect.setAttribute('y', String(node.y - 12));
        rect.setAttribute('width', '72');
        rect.setAttribute('height', '24');
        rect.setAttribute('rx', '4');
        rect.setAttribute('fill', isRoot ? '#0e7490' : isSelected ? '#0f766e' : '#0f172a');
        rect.setAttribute('stroke', isRoot || isSelected ? '#22d3ee' : 'rgba(255,255,255,0.2)');
        rect.setAttribute('stroke-width', '1.2');
        svg.appendChild(rect);

        const text = document.createElementNS(ns, 'text');
        text.setAttribute('x', String(node.x));
        text.setAttribute('y', String(node.y + 4));
        text.setAttribute('text-anchor', 'middle');
        text.setAttribute('fill', '#e2e8f0');
        text.setAttribute('font-size', '9');
        text.setAttribute('font-family', 'JetBrains Mono, monospace');
        text.textContent = isRoot ? `ROOT ${node.hash.slice(0, 4)}` : node.hash.slice(0, 8);
        svg.appendChild(text);
      }
    }
    svgWrap.appendChild(svg);
  }
}

// ---------------------------------------------------------------------------
// Command Palette (Ctrl/Cmd + K)
// ---------------------------------------------------------------------------
const COMMANDS = [
  { label: 'Buka Observatorium', hint: 'Navigasi', run: () => switchView('observatorium') },
  { label: 'Buka Dompet SCP', hint: 'Navigasi', run: () => switchView('dompet') },
  { label: 'Buka Founder Vault (KOSASIH)', hint: 'Navigasi', run: () => switchView('founder') },
  { label: 'Buka Buku Alamat SCP', hint: 'Navigasi', run: () => switchView('kontak') },
  { label: 'Buka Konsensus & Penjelajah Blok', hint: 'Navigasi', run: () => switchView('konsensus') },
  { label: 'Buka Buku Besar Transaksi', hint: 'Navigasi', run: () => switchView('buku-besar') },
  { label: 'Buka Pinjaman & Kontrak Escrow', hint: 'Navigasi', run: () => switchView('pinjaman') },
  { label: 'Buka Deteksi Risiko & Anomali', hint: 'Navigasi', run: () => switchView('risiko') },
  { label: 'Buka Tujuan & Perencanaan Keuangan', hint: 'Navigasi', run: () => switchView('keuangan') },
  { label: 'Buka Kepatuhan PSD2 & GDPR', hint: 'Navigasi', run: () => switchView('kepatuhan') },
  { label: 'Buka Tata Kelola DAO & Impact Vault', hint: 'Navigasi', run: () => switchView('tata-kelola') },
  { label: 'Buka Swap Multi-Aset & Bridge', hint: 'Navigasi', run: () => switchView('jembatan') },
  { label: 'Buka Identitas DID & Akses RBAC', hint: 'Navigasi', run: () => switchView('identitas') },
  { label: 'Buka Laboratorium Kriptografi', hint: 'Navigasi', run: () => switchView('kriptografi') },
  { label: 'Buka Analitik Prediktif (OLS & Gini)', hint: 'Navigasi', run: () => switchView('analitik') },
  { label: 'Buka Otomasi Perbankan Otonom', hint: 'Navigasi', run: () => switchView('otomasi') },
  { label: 'Buka Vault Multi-Signature (M-of-N)', hint: 'Navigasi', run: () => switchView('multisig') },
  { label: 'Buka Oracle Harga & Asuransi Parametrik', hint: 'Navigasi', run: () => switchView('oracle') },
  { label: 'Buka Royalti & Bagi Hasil Otomatis', hint: 'Navigasi', run: () => switchView('royalti') },
  { label: 'Buka Pool Likuiditas AMM (x·y=k)', hint: 'Navigasi', run: () => switchView('likuiditas') },
  { label: 'Buka Vesting & Kunci Waktu Token', hint: 'Navigasi', run: () => switchView('vesting') },
  { label: 'Buka Batch Payout Atomik', hint: 'Navigasi', run: () => switchView('batch') },
  { label: 'Buka Tagihan & Permintaan Pembayaran Pi', hint: 'Navigasi', run: () => switchView('tagihan') },
  { label: 'Buka Laboratorium Kuantum & ZKP', hint: 'Navigasi', run: () => switchView('kuantum') },
  { label: 'Buka Audit Keamanan Rantai', hint: 'Navigasi', run: () => switchView('audit') },
  { label: 'Buka Bukti Merkle & Verifikasi Blok', hint: 'Navigasi', run: () => switchView('merkle') },
  { label: 'Buka Uji Beban & Kinerja', hint: 'Navigasi', run: () => switchView('beban') },
  { label: 'Buka Pusat Notifikasi & Webhook', hint: 'Navigasi', run: () => switchView('notifikasi') },
  {
    label: 'Lupa Kata Sandi / Reset Akses',
    hint: 'Aksi',
    run: () => {
      switchView('dompet');
      document.querySelector('[data-auth-tab="reset"]')?.click();
      document.getElementById('forgot-identifier')?.focus();
    },
  },
  { label: 'Buka Skalabilitas & Cache AegisPi', hint: 'Navigasi', run: () => switchView('aegispi') },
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
    label: 'Sinkronisasi Blockchain Kuorum',
    hint: 'Aksi',
    run: () => syncChain(),
  },
  {
    label: 'Validasi Integritas Rantai Blok',
    hint: 'Aksi',
    run: () => validateChain(),
  },
  {
    label: 'Tingkatkan Skala Cluster AegisPi',
    hint: 'Aksi',
    run: async () => {
      switchView('aegispi');
      try {
        const res = await apiFetch('/scale-up', { method: 'POST' });
        toast(`${res.message} Replika aktif: ${res.replicas}`);
        await refreshAegis();
      } catch (err) {
        toast(err.message, 'err');
      }
    },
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

async function syncChain() {
  try {
    const res = await apiFetch('/api/blockchain/sync', { method: 'POST' });
    const msg = `${res.message} Tinggi blok: ${res.block_height}, validator: ${res.synced_nodes}.`;
    showInline('consensus-msg', msg);
    toast(msg);
    await refreshAllData();
  } catch (err) {
    showInline('consensus-msg', err.message, true);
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

  // Restore persisted sidebar collapsed preference
  try {
    if (localStorage.getItem(SIDEBAR_KEY) === '1') {
      applySidebarCollapsed(true);
    }
  } catch {
    // ignore storage errors
  }

  document.getElementById('sidebar-toggle')?.addEventListener('click', () => {
    const shell = document.getElementById('app-shell');
    const isCollapsed = shell?.classList.contains('sidebar-collapsed');
    applySidebarCollapsed(!isCollapsed);
  });

  document.getElementById('mobile-menu-btn')?.addEventListener('click', () => {
    document.getElementById('sidebar')?.classList.add('mobile-open');
    document.getElementById('sidebar-backdrop')?.classList.add('open');
  });

  document.getElementById('sidebar-backdrop')?.addEventListener('click', closeMobileSidebar);

  // Live sidebar menu filter
  document.getElementById('sidebar-filter')?.addEventListener('input', (e) => {
    const q = e.target.value.trim().toLowerCase();
    document.querySelectorAll('#sidebar-nav .sidebar-group').forEach((group) => {
      let visibleCount = 0;
      group.querySelectorAll('.sidebar-item[data-nav]').forEach((item) => {
        const label = (item.querySelector('.sidebar-label')?.textContent || item.textContent || '').toLowerCase();
        const navKey = (item.dataset.nav || '').toLowerCase();
        const match = !q || label.includes(q) || navKey.includes(q);
        item.hidden = !match;
        item.style.display = match ? '' : 'none';
        if (match) visibleCount += 1;
      });
      group.style.display = visibleCount > 0 ? '' : 'none';
    });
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
  document.getElementById('sync-chain-btn')?.addEventListener('click', syncChain);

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

  // Forgot / Reset / Change Password handlers
  const switchAuthTab = (tabName) => {
    const targetBtn = document.querySelector(`[data-auth-tab="${tabName}"]`);
    if (targetBtn) targetBtn.click();
  };

  document.getElementById('forgot-pw-link')?.addEventListener('click', () => {
    const loginId = document.getElementById('login-identifier')?.value.trim();
    const forgotInput = document.getElementById('forgot-identifier');
    if (loginId && forgotInput) forgotInput.value = loginId;
    switchAuthTab('reset');
    forgotInput?.focus();
  });

  document.getElementById('back-to-login-btn')?.addEventListener('click', () => {
    switchAuthTab('login');
    document.getElementById('login-identifier')?.focus();
  });

  document.getElementById('forgot-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    const identifier = document.getElementById('forgot-identifier').value.trim();
    try {
      const res = await apiFetch('/api/auth/forgot-password', {
        method: 'POST',
        body: JSON.stringify({ identifier }),
      });
      if (res.preview_mode && res.recovery_code_preview) {
        document.getElementById('reset-code').value = res.recovery_code_preview;
        showInline('forgot-msg', `${res.message} Kode pratinjau: ${res.recovery_code_preview}`);
      } else {
        showInline('forgot-msg', res.message);
      }
      toast('Permintaan pemulihan sandi diproses.');
    } catch (err) {
      showInline('forgot-msg', err.message, true);
    }
  });

  document.getElementById('reset-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    const identifier = document.getElementById('forgot-identifier').value.trim();
    const resetCode = document.getElementById('reset-code').value.trim();
    const newPassword = document.getElementById('reset-new-password').value;
    const confirmPassword = document.getElementById('reset-confirm-password').value;

    if (!identifier) {
      showInline('reset-msg', 'Isi username atau email pada langkah pertama terlebih dahulu.', true);
      return;
    }
    if (newPassword !== confirmPassword) {
      showInline('reset-msg', 'Konfirmasi kata sandi baru tidak cocok.', true);
      return;
    }
    try {
      const res = await apiFetch('/api/auth/reset-password', {
        method: 'POST',
        body: JSON.stringify({
          identifier,
          reset_code: resetCode,
          new_password: newPassword,
        }),
      });
      clearSession();
      updateAuthUI();
      document.getElementById('reset-form').reset();
      document.getElementById('login-identifier').value = identifier;
      showInline('login-msg', res.message);
      showInline('reset-msg', res.message);
      toast('Kata sandi berhasil direset. Silakan masuk.');
      switchAuthTab('login');
    } catch (err) {
      showInline('reset-msg', err.message, true);
    }
  });

  document.getElementById('change-password-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    try {
      const res = await apiFetch('/api/auth/change-password', {
        method: 'POST',
        body: JSON.stringify({
          current_password: document.getElementById('cp-current').value,
          new_password: document.getElementById('cp-new').value,
        }),
      });
      if (res.access_token) {
        setSession(res.access_token, getStoredUser() || {});
      }
      document.getElementById('change-password-form').reset();
      showInline('cp-msg', res.message);
      toast('Kata sandi berhasil diperbarui.');
    } catch (err) {
      showInline('cp-msg', err.message, true);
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

  // Loans & Escrow
  document.getElementById('loan-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    try {
      const loan = await apiFetch('/api/loans', {
        method: 'POST',
        body: JSON.stringify({
          borrower_address: document.getElementById('loan-borrower').value.trim(),
          principal: Number(document.getElementById('loan-principal').value),
          interest_rate_bps: Number(document.getElementById('loan-rate').value),
          duration_days: Number(document.getElementById('loan-days').value),
        }),
      });
      showInline(
        'loan-msg',
        `Pinjaman #${loan.id} diajukan. Estimasi pelunasan: ${formatNum(loan.total_repayable, 2)} PI.`
      );
      toast(`Pengajuan pinjaman #${loan.id} tercatat.`);
      await refreshLoansAndEscrows();
    } catch (err) {
      showInline('loan-msg', err.message, true);
    }
  });

  document.getElementById('escrow-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    try {
      const res = await apiFetch('/api/create-escrow', {
        method: 'POST',
        body: JSON.stringify({
          sender_address: document.getElementById('escrow-sender').value.trim(),
          recipient_address: document.getElementById('escrow-recipient').value.trim(),
          amount: Number(document.getElementById('escrow-amount').value),
          memo: document.getElementById('escrow-memo').value.trim(),
        }),
      });
      showInline('escrow-msg', `${res.message} ID Kontrak: #${res.escrow.id}.`);
      toast(`Dana escrow #${res.escrow.id} dikunci.`);
      await refreshAllData();
    } catch (err) {
      showInline('escrow-msg', err.message, true);
    }
  });

  // Risk & Fraud Detection
  document.getElementById('refresh-risk-btn')?.addEventListener('click', async () => {
    await refreshRisk();
    toast('Pemindaian risiko buku besar diperbarui.');
  });

  document.getElementById('risk-sim-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    try {
      const res = await apiFetch('/api/risk/analyze', {
        method: 'POST',
        body: JSON.stringify({
          sender_address: document.getElementById('risk-sender').value.trim(),
          amount: Number(document.getElementById('risk-amount').value),
          memo: document.getElementById('risk-memo').value.trim(),
        }),
      });
      showInline(
        'risk-sim-result',
        `Skor Risiko: ${res.score}/100 · Tingkat: ${res.level}${res.flagged ? ' (Ditandai untuk tinjauan)' : ''}`,
        res.flagged
      );
      const list = document.getElementById('risk-sim-factors');
      if (list) {
        list.replaceChildren();
        for (const f of res.factors || []) {
          const li = document.createElement('li');
          li.textContent = f;
          list.appendChild(li);
        }
        list.hidden = false;
      }
    } catch (err) {
      showInline('risk-sim-result', err.message, true);
    }
  });

  // Financial Goals & Rule-based Advisor
  document.getElementById('goal-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    try {
      const goal = await apiFetch('/api/financial-advisor/setGoal', {
        method: 'POST',
        body: JSON.stringify({
          title: document.getElementById('goal-title').value.trim(),
          target_amount: Number(document.getElementById('goal-target').value),
          horizon_months: Number(document.getElementById('goal-months').value),
          account_address: document.getElementById('goal-account').value.trim(),
        }),
      });
      showInline(
        'goal-msg',
        `Tujuan "${goal.title}" tersimpan. Rekomendasi alokasi: ${formatNum(goal.monthly_saving, 2)} PI/bulan.`
      );
      toast(`Tujuan "${goal.title}" ditambahkan.`);
      document.getElementById('goal-title').value = '';
      await refreshGoals();
    } catch (err) {
      showInline('goal-msg', err.message, true);
    }
  });

  document.getElementById('advisor-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    try {
      const res = await apiFetch('/api/financial-advisor/getAdvice', {
        method: 'POST',
        body: JSON.stringify({ text: document.getElementById('advisor-input').value.trim() }),
      });
      const ent = res.entities || {};
      const meta = [
        `Intent: ${res.intent}`,
        ent.amount ? `Nominal: ${ent.amount} ${ent.unit || 'PI'}` : null,
        ent.horizon_months ? `Horizon: ${ent.horizon_months} bulan` : null,
      ]
        .filter(Boolean)
        .join(' · ');
      showInline('advisor-result', `${meta} — ${res.advice}`);
    } catch (err) {
      showInline('advisor-result', err.message, true);
    }
  });

  // Compliance: GDPR & PSD2
  document.getElementById('gdpr-grant-btn')?.addEventListener('click', async () => {
    const userId = document.getElementById('gdpr-user-id').value.trim();
    try {
      await apiFetch('/api/compliance/gdpr/consent', {
        method: 'POST',
        body: JSON.stringify({ user_id: userId, granted: true }),
      });
      await apiFetch('/api/compliance/gdpr/data', {
        method: 'POST',
        body: JSON.stringify({
          user_id: userId,
          data: {
            profile: userId,
            stellar_address: state.activeWalletAddress || null,
            updated_at: new Date().toISOString(),
          },
        }),
      });
      showInline('gdpr-msg', `Persetujuan diberikan dan profil ${userId} disimpan.`);
      await refreshCompliance();
    } catch (err) {
      showInline('gdpr-msg', err.message, true);
    }
  });

  document.getElementById('gdpr-revoke-btn')?.addEventListener('click', async () => {
    const userId = document.getElementById('gdpr-user-id').value.trim();
    try {
      await apiFetch('/api/compliance/gdpr/consent', {
        method: 'POST',
        body: JSON.stringify({ user_id: userId, granted: false }),
      });
      showInline('gdpr-msg', `Persetujuan GDPR untuk ${userId} berhasil dicabut.`);
      await refreshCompliance();
    } catch (err) {
      showInline('gdpr-msg', err.message, true);
    }
  });

  document.getElementById('gdpr-access-btn')?.addEventListener('click', async () => {
    const userId = document.getElementById('gdpr-user-id').value.trim();
    try {
      const res = await apiFetch(`/api/compliance/gdpr/access?user_id=${encodeURIComponent(userId)}`);
      showInline('gdpr-msg', `DSAR ${userId}: ${JSON.stringify(res.data)}`);
      await refreshCompliance();
    } catch (err) {
      showInline('gdpr-msg', err.message, true);
    }
  });

  document.getElementById('gdpr-delete-btn')?.addEventListener('click', async () => {
    const userId = document.getElementById('gdpr-user-id').value.trim();
    try {
      const res = await apiFetch(`/api/compliance/gdpr/delete?user_id=${encodeURIComponent(userId)}`, {
        method: 'DELETE',
      });
      showInline('gdpr-msg', res.message);
      toast(res.message);
      await refreshCompliance();
    } catch (err) {
      showInline('gdpr-msg', err.message, true);
    }
  });

  document.getElementById('psd2-token-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    const customerId = document.getElementById('psd2-customer-id').value.trim();
    try {
      const res = await apiFetch('/api/compliance/psd2/auth-token', {
        method: 'POST',
        body: JSON.stringify({ customer_id: customerId }),
      });
      const input = document.getElementById('psd2-token-input');
      if (input) input.value = res.token;
      showInline('psd2-token-msg', `Token SCA (${res.customer_id}): ${res.token}`);
      toast(`Token SCA diterbitkan untuk ${customerId}.`);
      await refreshCompliance();
    } catch (err) {
      showInline('psd2-token-msg', err.message, true);
    }
  });

  document.getElementById('psd2-pay-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    try {
      const res = await apiFetch('/api/compliance/psd2/initiate-payment', {
        method: 'POST',
        body: JSON.stringify({
          customer_id: document.getElementById('psd2-customer-id').value.trim(),
          token: document.getElementById('psd2-token-input').value.trim(),
          recipient_address: document.getElementById('psd2-recipient').value.trim(),
          amount: Number(document.getElementById('psd2-amount').value),
        }),
      });
      showInline(
        'psd2-pay-msg',
        `${res.message} ID Pembayaran: ${res.payment.payment_id} (${formatNum(res.payment.amount, 2)} PI).`
      );
      toast('Pembayaran PSD2 berhasil diotorisasi.');
      await refreshCompliance();
    } catch (err) {
      showInline('psd2-pay-msg', err.message, true);
    }
  });

  // AegisPi Scalability & Cache
  document.getElementById('scale-up-btn')?.addEventListener('click', async () => {
    try {
      const res = await apiFetch('/scale-up', { method: 'POST' });
      toast(`${res.message} Replika aktif: ${res.replicas}`);
      await refreshAegis();
    } catch (err) {
      toast(err.message, 'err');
    }
  });

  document.getElementById('scale-down-btn')?.addEventListener('click', async () => {
    try {
      const res = await apiFetch('/scale-down', { method: 'POST' });
      toast(`${res.message} Replika aktif: ${res.replicas}`);
      await refreshAegis();
    } catch (err) {
      toast(err.message, 'err');
    }
  });

  document.getElementById('cache-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    const key = document.getElementById('cache-key').value.trim();
    const rawVal = document.getElementById('cache-val').value.trim();
    let parsedVal = rawVal;
    try {
      parsedVal = JSON.parse(rawVal);
    } catch {
      parsedVal = rawVal;
    }
    try {
      const res = await apiFetch('/cache-data', {
        method: 'POST',
        body: JSON.stringify({ key, value: parsedVal }),
      });
      showInline('cache-msg', res.message);
      toast(`Entri cache "${key}" disimpan.`);
      await refreshAegis();
    } catch (err) {
      showInline('cache-msg', err.message, true);
    }
  });

  document.getElementById('clear-cache-btn')?.addEventListener('click', async () => {
    try {
      const res = await apiFetch('/invalidate-cache', {
        method: 'POST',
        body: JSON.stringify({}),
      });
      showInline('cache-msg', res.message);
      toast(res.message);
      await refreshAegis();
    } catch (err) {
      showInline('cache-msg', err.message, true);
    }
  });

  // Manual Snapshot Persistence Save
  document.getElementById('save-snapshot-btn')?.addEventListener('click', async () => {
    try {
      const res = await apiFetch('/api/system/save-snapshot', { method: 'POST' });
      state.persistence = res;
      renderPersistenceView();
      showInline('persist-msg', res.message);
      toast(res.message);
    } catch (err) {
      showInline('persist-msg', err.message, true);
    }
  });

  // Governance DAO & Impact Vault
  document.getElementById('proposal-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    try {
      const prop = await apiFetch('/api/governance/proposals', {
        method: 'POST',
        body: JSON.stringify({
          title: document.getElementById('prop-title').value.trim(),
          category: document.getElementById('prop-category').value,
          quorum_required: Number(document.getElementById('prop-quorum').value),
          proposer_address: document.getElementById('prop-proposer').value.trim(),
          description: document.getElementById('prop-desc').value.trim(),
        }),
      });
      showInline('proposal-msg', `Proposal #${prop.id} "${prop.title}" berhasil dipublikasikan.`);
      toast(`Proposal #${prop.id} dibuka untuk voting.`);
      document.getElementById('prop-title').value = '';
      document.getElementById('prop-desc').value = '';
      await refreshGovernance();
    } catch (err) {
      showInline('proposal-msg', err.message, true);
    }
  });

  document.getElementById('stake-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    try {
      const res = await apiFetch('/api/impact/stake', {
        method: 'POST',
        body: JSON.stringify({
          pool_id: document.getElementById('stake-pool').value,
          staker_address: document.getElementById('stake-address').value.trim(),
          amount: Number(document.getElementById('stake-amount').value),
        }),
      });
      showInline('stake-msg', res.message);
      toast(res.message);
      await refreshAllData();
    } catch (err) {
      showInline('stake-msg', err.message, true);
    }
  });

  // Multi-Asset Atomic Swap & Cross-Chain Bridge
  ['swap-from', 'swap-to', 'swap-amount'].forEach((id) => {
    document.getElementById(id)?.addEventListener('input', updateSwapQuote);
    document.getElementById(id)?.addEventListener('change', updateSwapQuote);
  });
  document.getElementById('swap-address')?.addEventListener('input', renderActiveAssetBalances);

  document.getElementById('swap-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    try {
      const res = await apiFetch('/api/swap', {
        method: 'POST',
        body: JSON.stringify({
          address: document.getElementById('swap-address').value.trim(),
          from_asset: document.getElementById('swap-from').value,
          to_asset: document.getElementById('swap-to').value,
          amount: Number(document.getElementById('swap-amount').value),
        }),
      });
      showInline('swap-msg', `${res.message} Hash resi: ${shortAddr(res.receipt.receipt_hash)}.`);
      toast(res.message);
      await refreshAllData();
    } catch (err) {
      showInline('swap-msg', err.message, true);
    }
  });

  document.getElementById('bridge-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    try {
      const res = await apiFetch('/api/bridge/initiate', {
        method: 'POST',
        body: JSON.stringify({
          sender_address: document.getElementById('bridge-sender').value.trim(),
          destination_chain: document.getElementById('bridge-chain').value,
          destination_address: document.getElementById('bridge-dest').value.trim(),
          amount: Number(document.getElementById('bridge-amount').value),
        }),
      });
      showInline(
        'bridge-msg',
        `${res.message} Bukti hash: ${shortAddr(res.transfer.proof_hash)}.`
      );
      toast(res.message);
      await refreshAllData();
    } catch (err) {
      showInline('bridge-msg', err.message, true);
    }
  });

  // DID Registry & RBAC
  document.getElementById('did-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    try {
      const res = await apiFetch('/api/create-identity', {
        method: 'POST',
        body: JSON.stringify({
          label: document.getElementById('did-label').value.trim(),
          role: document.getElementById('did-role').value,
        }),
      });
      document.getElementById('rbac-address').value = res.stellar_address;
      showInline('did-msg', `DID diterbitkan: ${res.did} (peran: ${res.role}).`);
      toast(`Identitas "${res.label}" berhasil diterbitkan.`);
      document.getElementById('did-label').value = '';
      await refreshIdentitiesAndRbac();
    } catch (err) {
      showInline('did-msg', err.message, true);
    }
  });

  document.getElementById('rbac-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    try {
      const res = await apiFetch('/api/rbac/assign', {
        method: 'POST',
        body: JSON.stringify({
          address: document.getElementById('rbac-address').value.trim(),
          role: document.getElementById('rbac-role').value,
        }),
      });
      showInline('rbac-msg', res.message);
      toast(res.message);
      await refreshIdentitiesAndRbac();
    } catch (err) {
      showInline('rbac-msg', err.message, true);
    }
  });

  document.getElementById('rbac-check-btn')?.addEventListener('click', async () => {
    try {
      const res = await apiFetch('/api/rbac/check', {
        method: 'POST',
        body: JSON.stringify({
          address: document.getElementById('rbac-address').value.trim(),
          permission: document.getElementById('rbac-perm').value,
        }),
      });
      showInline('rbac-msg', res.message, !res.allowed);
    } catch (err) {
      showInline('rbac-msg', err.message, true);
    }
  });

  // Predictive Analytics
  document.getElementById('refresh-predictive-btn')?.addEventListener('click', async () => {
    await refreshPredictive();
    toast('Model regresi OLS dan indeks distribusi diperbarui.');
  });

  // Autonomous Banking Automation Engine
  document.getElementById('automation-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    try {
      const rule = await apiFetch('/api/automation/rules', {
        method: 'POST',
        body: JSON.stringify({
          name: document.getElementById('auto-name').value.trim(),
          type: document.getElementById('auto-type').value,
          amount: Number(document.getElementById('auto-amount').value),
          source_address: document.getElementById('auto-source').value.trim(),
          target_address: document.getElementById('auto-target').value.trim(),
          threshold: Number(document.getElementById('auto-threshold').value) || 0,
          interval_label: document.getElementById('auto-interval').value.trim(),
        }),
      });
      showInline('auto-msg', `Aturan "${rule.name}" berhasil disimpan.`);
      toast(`Aturan otomasi "${rule.name}" ditambahkan.`);
      document.getElementById('auto-name').value = '';
      await refreshAutomation();
    } catch (err) {
      showInline('auto-msg', err.message, true);
    }
  });

  // Quantum & Zero-Knowledge Lab — Schnorr NIZK ZKP
  document.getElementById('zkp-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    try {
      const statement = document.getElementById('zkp-statement').value.trim();
      const bundle = await apiFetch('/api/quantum/zkp/generate', {
        method: 'POST',
        body: JSON.stringify({ statement }),
      });
      state.lastZkpBundle = bundle;
      document.getElementById('zkp-proof-out').value = `c: ${bundle.challenge_c}\ns: ${bundle.response_s}`;
      document.getElementById('zkp-verify-btn').disabled = false;
      document.getElementById('zkp-tamper-btn').disabled = false;
      showInline('zkp-msg', `Bukti Schnorr ${bundle.group_bits}-bit dibuat. ${bundle.note}`);
      toast('Bukti Zero-Knowledge berhasil dihasilkan.');
    } catch (err) {
      showInline('zkp-msg', err.message, true);
    }
  });

  document.getElementById('zkp-verify-btn')?.addEventListener('click', async () => {
    if (!state.lastZkpBundle) return;
    try {
      const res = await apiFetch('/api/quantum/zkp/verify', {
        method: 'POST',
        body: JSON.stringify({
          statement: document.getElementById('zkp-statement').value.trim(),
          public_key_y: state.lastZkpBundle.public_key_y,
          commitment_t: state.lastZkpBundle.commitment_t,
          challenge_c: state.lastZkpBundle.challenge_c,
          response_s: state.lastZkpBundle.response_s,
        }),
      });
      showInline('zkp-msg', res.message, !res.valid);
    } catch (err) {
      showInline('zkp-msg', err.message, true);
    }
  });

  document.getElementById('zkp-tamper-btn')?.addEventListener('click', async () => {
    if (!state.lastZkpBundle) return;
    const orig = state.lastZkpBundle.response_s;
    const flippedLast = orig.endsWith('0') ? '1' : '0';
    const tamperedS = orig.slice(0, -1) + flippedLast;
    try {
      const res = await apiFetch('/api/quantum/zkp/verify', {
        method: 'POST',
        body: JSON.stringify({
          statement: document.getElementById('zkp-statement').value.trim(),
          public_key_y: state.lastZkpBundle.public_key_y,
          commitment_t: state.lastZkpBundle.commitment_t,
          challenge_c: state.lastZkpBundle.challenge_c,
          response_s: tamperedS,
        }),
      });
      showInline('zkp-msg', `Uji manipulasi (response_s diubah 1 nibble): ${res.message}`, !res.valid);
    } catch (err) {
      showInline('zkp-msg', err.message, true);
    }
  });

  // Quantum & Zero-Knowledge Lab — Lamport One-Time Signature
  document.getElementById('lamport-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    try {
      const message = document.getElementById('lamport-message').value.trim();
      const bundle = await apiFetch('/api/quantum/lamport/sign', {
        method: 'POST',
        body: JSON.stringify({ message }),
      });
      state.lastLamportBundle = bundle;
      document.getElementById('lamport-root-out').value = `PK Root: ${bundle.public_key_root}\nDigest: ${bundle.digest_sha256}`;
      document.getElementById('lamport-verify-btn').disabled = false;
      document.getElementById('lamport-tamper-btn').disabled = false;
      showInline('lamport-msg', `Tanda tangan Lamport 256-bit dibuat (${bundle.signature_bytes} byte).`);
      toast('Tanda tangan pasca-kuantum Lamport siap diverifikasi.');
    } catch (err) {
      showInline('lamport-msg', err.message, true);
    }
  });

  document.getElementById('lamport-verify-btn')?.addEventListener('click', async () => {
    if (!state.lastLamportBundle) return;
    try {
      const res = await apiFetch('/api/quantum/lamport/verify', {
        method: 'POST',
        body: JSON.stringify({
          message: document.getElementById('lamport-message').value.trim(),
          public_key_pairs: state.lastLamportBundle.public_key_pairs,
          signature: state.lastLamportBundle.signature,
        }),
      });
      showInline('lamport-msg', res.message, !res.valid);
    } catch (err) {
      showInline('lamport-msg', err.message, true);
    }
  });

  document.getElementById('lamport-tamper-btn')?.addEventListener('click', async () => {
    if (!state.lastLamportBundle) return;
    try {
      const tamperedMsg = `${document.getElementById('lamport-message').value.trim()}!`;
      const res = await apiFetch('/api/quantum/lamport/verify', {
        method: 'POST',
        body: JSON.stringify({
          message: tamperedMsg,
          public_key_pairs: state.lastLamportBundle.public_key_pairs,
          signature: state.lastLamportBundle.signature,
        }),
      });
      showInline('lamport-msg', `Uji ubah pesan ("${tamperedMsg}"): ${res.message}`, !res.valid);
    } catch (err) {
      showInline('lamport-msg', err.message, true);
    }
  });

  // Quantum & Zero-Knowledge Lab — Merkle Tree Inclusion Proof
  document.getElementById('merkle-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    const txId = Number(document.getElementById('merkle-tx-id').value);
    const detailsEl = document.getElementById('merkle-details');
    const listEl = document.getElementById('merkle-path-list');
    try {
      const proof = await apiFetch(`/api/quantum/merkle/proof/${encodeURIComponent(txId)}`);
      document.getElementById('merkle-root').textContent = proof.merkle_root;
      document.getElementById('merkle-depth').textContent = String(proof.tree_depth);
      document.getElementById('merkle-leaves').textContent = `${proof.total_leaves} tx (indeks #${proof.leaf_index})`;
      if (detailsEl) detailsEl.hidden = false;

      if (listEl) {
        listEl.replaceChildren();
        for (const step of proof.audit_path || []) {
          const li = document.createElement('li');
          li.className = 'mono';
          li.textContent = `Level ${step.level} [${step.position === 'left' ? 'KIRI' : 'KANAN'}] · ${step.sibling_hash.slice(0, 22)}...`;
          listEl.appendChild(li);
        }
        listEl.hidden = (proof.audit_path || []).length === 0;
      }

      showInline(
        'merkle-msg',
        proof.verified
          ? `Bukti inklusi Merkle terverifikasi untuk Transaksi #${proof.tx_id}.`
          : `Verifikasi Merkle gagal untuk Transaksi #${proof.tx_id}.`,
        !proof.verified
      );
    } catch (err) {
      if (detailsEl) detailsEl.hidden = true;
      if (listEl) listEl.hidden = true;
      showInline('merkle-msg', err.message, true);
    }
  });

  // Quantum & Zero-Knowledge Lab — CSPRNG Entropy
  document.getElementById('gen-entropy-btn')?.addEventListener('click', fetchEntropy);
  fetchEntropy();

  // Multi-Signature Vaults
  document.getElementById('msig-prop-vault')?.addEventListener('change', () => {
    const vaultId = document.getElementById('msig-prop-vault')?.value;
    const vault = state.multisigVaults.find((v) => String(v.id) === vaultId);
    if (vault) {
      populateMultisigSignerSelect(document.getElementById('msig-prop-proposer'), vault.signers);
    }
  });

  document.getElementById('msig-vault-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    try {
      const vault = await apiFetch('/api/multisig/vaults', {
        method: 'POST',
        body: JSON.stringify({
          name: document.getElementById('msig-name').value.trim(),
          threshold: Number(document.getElementById('msig-threshold').value),
          signers: document.getElementById('msig-signers').value,
          initial_deposit: Number(document.getElementById('msig-deposit').value) || 0,
          funder_address: document.getElementById('msig-funder').value.trim(),
        }),
      });
      showInline('msig-vault-msg', `Vault "${vault.name}" (${vault.threshold}-of-${vault.signers.length}) berhasil dibuat.`);
      toast(`Vault multi-sig "${vault.name}" aktif.`);
      document.getElementById('msig-name').value = '';
      await refreshAllData();
    } catch (err) {
      showInline('msig-vault-msg', err.message, true);
    }
  });

  document.getElementById('msig-prop-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    try {
      const res = await apiFetch('/api/multisig/proposals', {
        method: 'POST',
        body: JSON.stringify({
          vault_id: Number(document.getElementById('msig-prop-vault').value),
          proposer_address: document.getElementById('msig-prop-proposer').value,
          destination_address: document.getElementById('msig-prop-dest').value.trim(),
          amount: Number(document.getElementById('msig-prop-amount').value),
          memo: document.getElementById('msig-prop-memo').value.trim(),
        }),
      });
      showInline('msig-prop-msg', res.message);
      toast(res.message);
      await refreshAllData();
    } catch (err) {
      showInline('msig-prop-msg', err.message, true);
    }
  });

  // Oracle Feeds & Parametric Insurance
  document.getElementById('oracle-tick-btn')?.addEventListener('click', async () => {
    try {
      const res = await apiFetch('/api/oracle/tick', { method: 'POST', body: JSON.stringify({}) });
      toast(res.message);
      await refreshOracleAndInsurance();
    } catch (err) {
      toast(err.message, 'err');
    }
  });

  document.getElementById('oracle-shock-btn')?.addEventListener('click', async () => {
    try {
      const res = await apiFetch('/api/oracle/tick', {
        method: 'POST',
        body: JSON.stringify({ pair: 'PI/USD', shock_pct: -15 }),
      });
      toast(res.message);
      await refreshOracleAndInsurance();
    } catch (err) {
      toast(err.message, 'err');
    }
  });

  document.getElementById('insurance-eval-btn')?.addEventListener('click', async () => {
    try {
      const res = await apiFetch('/api/insurance/evaluate', { method: 'POST' });
      toast(res.message);
      showInline('ins-msg', res.message, false);
      await refreshAllData();
    } catch (err) {
      toast(err.message, 'err');
    }
  });

  document.getElementById('oracle-report-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    try {
      const res = await apiFetch('/api/oracle/report', {
        method: 'POST',
        body: JSON.stringify({
          pair: document.getElementById('oracle-pair').value,
          node: document.getElementById('oracle-node').value,
          price: Number(document.getElementById('oracle-price').value),
        }),
      });
      showInline('oracle-msg', res.message);
      toast(res.message);
      await refreshOracleAndInsurance();
    } catch (err) {
      showInline('oracle-msg', err.message, true);
    }
  });

  document.getElementById('insurance-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    try {
      const res = await apiFetch('/api/insurance/policies', {
        method: 'POST',
        body: JSON.stringify({
          name: document.getElementById('ins-name').value.trim(),
          pair: document.getElementById('ins-pair').value,
          condition: document.getElementById('ins-condition').value,
          trigger_price: Number(document.getElementById('ins-trigger').value),
          holder_address: document.getElementById('ins-holder').value.trim(),
          premium: Number(document.getElementById('ins-premium').value),
          payout: Number(document.getElementById('ins-payout').value),
        }),
      });
      showInline('ins-msg', res.message);
      toast(res.message);
      document.getElementById('ins-name').value = '';
      await refreshAllData();
    } catch (err) {
      showInline('ins-msg', err.message, true);
    }
  });

  // Cryptographic Chain Security Auditor
  document.getElementById('audit-run-btn')?.addEventListener('click', async () => {
    await runSecurityAudit();
    toast('Audit keamanan kriptografis penuh selesai.');
  });

  document.getElementById('audit-tamper-btn')?.addEventListener('click', async () => {
    try {
      const res = await apiFetch('/api/audit/tamper-demo', { method: 'POST' });
      showInline('audit-tamper-msg', res.message, res.detected);
      toast(res.message);
    } catch (err) {
      showInline('audit-tamper-msg', err.message, true);
    }
  });

  document.getElementById('audit-download-btn')?.addEventListener('click', async () => {
    try {
      const response = await fetch('/api/audit/report');
      if (!response.ok) throw new Error('Gagal mengunduh laporan audit.');
      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'pinexus-security-audit.json';
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
      toast('Laporan audit JSON berhasil diunduh.');
    } catch (err) {
      toast(err.message, 'err');
    }
  });

  // Royalty & Revenue Split Contracts
  document.getElementById('royalty-create-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    try {
      const contract = await apiFetch('/api/royalties', {
        method: 'POST',
        body: JSON.stringify({
          name: document.getElementById('roy-name').value.trim(),
          recipients: [
            {
              address: document.getElementById('roy-r1-addr').value.trim(),
              share_pct: Number(document.getElementById('roy-r1-pct').value),
            },
            {
              address: document.getElementById('roy-r2-addr').value.trim(),
              share_pct: Number(document.getElementById('roy-r2-pct').value),
            },
          ],
        }),
      });
      showInline('roy-create-msg', `Kontrak "${contract.name}" berhasil disimpan.`);
      toast(`Kontrak royalti "${contract.name}" aktif.`);
      document.getElementById('roy-name').value = '';
      await refreshRoyalties();
    } catch (err) {
      showInline('roy-create-msg', err.message, true);
    }
  });

  document.getElementById('royalty-dist-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    const id = Number(document.getElementById('roy-dist-contract').value);
    try {
      const res = await apiFetch(`/api/royalties/${id}/distribute`, {
        method: 'POST',
        body: JSON.stringify({
          payer_address: document.getElementById('roy-dist-payer').value.trim(),
          amount: Number(document.getElementById('roy-dist-amount').value),
          memo: document.getElementById('roy-dist-memo').value.trim(),
        }),
      });
      showInline('roy-dist-msg', res.message);
      toast(res.message);
      await refreshAllData();
    } catch (err) {
      showInline('roy-dist-msg', err.message, true);
    }
  });

  // Performance Stress Benchmark Simulator
  document.getElementById('bench-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    const btn = document.getElementById('bench-run-btn');
    if (btn) btn.disabled = true;
    try {
      const res = await apiFetch('/api/benchmark/run', {
        method: 'POST',
        body: JSON.stringify({
          operation: document.getElementById('bench-op').value,
          iterations: Number(document.getElementById('bench-iter').value) || 400,
        }),
      });
      state.lastBench = res;
      renderBenchmarkView(res);
      toast(`Benchmark ${res.operation} selesai: ${formatNum(res.ops_per_sec, 0)} ops/dtk.`);
    } catch (err) {
      toast(err.message, 'err');
    } finally {
      if (btn) btn.disabled = false;
    }
  });

  // AMM Liquidity Pools (x * y = k)
  document.getElementById('amm-pool-select')?.addEventListener('change', () => {
    renderAmmCurve();
    updateAmmQuotePreview();
  });
  document.getElementById('amm-direction')?.addEventListener('change', updateAmmQuotePreview);
  document.getElementById('amm-amount')?.addEventListener('input', updateAmmQuotePreview);

  document.getElementById('amm-swap-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    try {
      const res = await apiFetch('/api/amm/swap', {
        method: 'POST',
        body: JSON.stringify({
          pool_id: document.getElementById('amm-pool-select').value,
          direction: document.getElementById('amm-direction').value,
          amount_in: Number(document.getElementById('amm-amount').value),
          address: document.getElementById('amm-account').value.trim(),
        }),
      });
      showInline('amm-swap-msg', res.message);
      toast(res.message);
      await refreshAllData();
    } catch (err) {
      showInline('amm-swap-msg', err.message, true);
    }
  });

  document.getElementById('amm-liq-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    try {
      const res = await apiFetch('/api/amm/add-liquidity', {
        method: 'POST',
        body: JSON.stringify({
          pool_id: document.getElementById('amm-pool-select').value,
          amount_base: Number(document.getElementById('amm-liq-amount').value),
        }),
      });
      showInline('amm-liq-msg', res.message);
      toast(res.message);
      await refreshAmm();
      await refreshEventsAndWebhooks();
    } catch (err) {
      showInline('amm-liq-msg', err.message, true);
    }
  });

  // Event Log & Signed Webhook Center
  document.getElementById('event-filter-severity')?.addEventListener('change', refreshEventsAndWebhooks);
  document.getElementById('events-read-all-btn')?.addEventListener('click', async () => {
    try {
      const res = await apiFetch('/api/events/read-all', { method: 'POST' });
      toast(res.message);
      await refreshEventsAndWebhooks();
    } catch (err) {
      toast(err.message, 'err');
    }
  });

  document.getElementById('webhook-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    try {
      const res = await apiFetch('/api/webhooks', {
        method: 'POST',
        body: JSON.stringify({
          name: document.getElementById('wh-name').value.trim(),
          url: document.getElementById('wh-url').value.trim(),
          event_type: document.getElementById('wh-event').value,
        }),
      });
      showInline('wh-msg', res.message);
      toast(res.message);
      document.getElementById('wh-name').value = '';
      document.getElementById('wh-url').value = '';
      await refreshEventsAndWebhooks();
    } catch (err) {
      showInline('wh-msg', err.message, true);
    }
  });

  // Portable Sanitized Backup Export
  document.getElementById('export-backup-btn')?.addEventListener('click', async () => {
    try {
      const response = await fetch('/api/system/export-backup');
      if (!response.ok) throw new Error('Gagal mengunduh backup JSON.');
      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'pinexus-backup.json';
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
      toast('Backup snapshot portabel (tanpa hash sandi) berhasil diunduh.');
    } catch (err) {
      toast(err.message, 'err');
    }
  });

  // Founder Vault (KOSASIH) & Genesis Decrees
  document.getElementById('obs-copy-founder-btn')?.addEventListener('click', () => {
    const addr = state.founderData?.founder?.wallet_address;
    if (addr) copyText(addr, 'Alamat Dompet Founder');
  });
  document.getElementById('founder-copy-addr-btn')?.addEventListener('click', () => {
    const addr = state.founderData?.founder?.wallet_address;
    if (addr) copyText(addr, 'Alamat Dompet Founder');
  });
  document.getElementById('founder-activate-btn')?.addEventListener('click', () => {
    const f = state.founderData?.founder;
    if (f?.wallet_address) {
      applyAddressToForms(f.wallet_address, `${f.name} (Founder)`);
      toast(`Dompet Founder ${f.name} diaktifkan pada seluruh formulir.`);
    }
  });
  document.getElementById('founder-claim-btn')?.addEventListener('click', async () => {
    try {
      const res = await apiFetch('/api/founder/claim', { method: 'POST' });
      showInline('founder-claim-msg', res.message);
      toast(res.message);
      await refreshFounder();
      await refreshEventsAndWebhooks();
    } catch (err) {
      showInline('founder-claim-msg', err.message, true);
    }
  });
  document.getElementById('founder-decree-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    try {
      const res = await apiFetch('/api/founder/decrees', {
        method: 'POST',
        body: JSON.stringify({
          title: document.getElementById('decree-title').value.trim(),
          content: document.getElementById('decree-content').value.trim(),
        }),
      });
      showInline('decree-msg', res.message);
      toast(res.message);
      document.getElementById('decree-title').value = '';
      document.getElementById('decree-content').value = '';
      await refreshFounder();
      await refreshEventsAndWebhooks();
    } catch (err) {
      showInline('decree-msg', err.message, true);
    }
  });

  // Token Vesting & Time-Lock Vaults
  document.getElementById('vesting-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    try {
      const res = await apiFetch('/api/vesting', {
        method: 'POST',
        body: JSON.stringify({
          label: document.getElementById('vest-label').value.trim(),
          beneficiary_address: document.getElementById('vest-beneficiary').value.trim(),
          source_address: document.getElementById('vest-source').value.trim(),
          total_amount: Number(document.getElementById('vest-amount').value),
          cliff_days: Number(document.getElementById('vest-cliff').value),
          duration_days: Number(document.getElementById('vest-duration').value),
        }),
      });
      showInline('vest-msg', res.message);
      toast(res.message);
      document.getElementById('vest-label').value = '';
      await refreshAllData();
    } catch (err) {
      showInline('vest-msg', err.message, true);
    }
  });

  // Founder 100% Pi Mainnet direct operations
  document.getElementById('founder-transfer-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    try {
      const res = await apiFetch('/api/founder/transfer', {
        method: 'POST',
        body: JSON.stringify({
          to_address: document.getElementById('ftx-to').value.trim(),
          amount: Number(document.getElementById('ftx-amount').value),
          memo: document.getElementById('ftx-memo').value.trim(),
        }),
      });
      showInline('ftx-msg', res.message);
      toast(res.message);
      await refreshAllData();
    } catch (err) {
      showInline('ftx-msg', err.message, true);
    }
  });

  document.getElementById('founder-deposit-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    try {
      const res = await apiFetch('/api/founder/deposit', {
        method: 'POST',
        body: JSON.stringify({
          amount: Number(document.getElementById('fdep-amount').value),
          memo: document.getElementById('fdep-memo').value.trim(),
        }),
      });
      showInline('fdep-msg', res.message);
      toast(res.message);
      await refreshAllData();
    } catch (err) {
      showInline('fdep-msg', err.message, true);
    }
  });

  const downloadFounderStatement = async (format) => {
    try {
      const response = await fetch(`/api/founder/statement?format=${encodeURIComponent(format)}`);
      if (!response.ok) throw new Error('Gagal mengunduh rekening koran Founder.');
      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `kosasih-founder-pi-mainnet-statement.${format}`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
      toast(`Rekening koran Founder (${format.toUpperCase()}) berhasil diunduh.`);
    } catch (err) {
      toast(err.message, 'err');
    }
  };
  document.getElementById('founder-export-csv-btn')?.addEventListener('click', () => downloadFounderStatement('csv'));
  document.getElementById('founder-export-json-btn')?.addEventListener('click', () => downloadFounderStatement('json'));

  // Atomic Batch Payout & Airdrop Engine
  document.getElementById('batch-fill-sample-btn')?.addEventListener('click', () => {
    const fAddr = state.founderData?.founder?.wallet_address;
    const targets = state.accounts.filter((a) => a.address !== fAddr).slice(0, 2);
    if (targets.length === 0) return;
    const lines = targets.map((a, idx) => `${a.address},${idx === 0 ? 15 : 25},Insentif Node ${idx + 1}`);
    const el = document.getElementById('batch-lines');
    if (el) el.value = lines.join('\n');
    const sender = document.getElementById('batch-sender');
    if (sender && fAddr) sender.value = fAddr;
    toast('Contoh daftar penerima batch dimuat.');
  });

  document.getElementById('batch-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    const raw = document.getElementById('batch-lines').value || '';
    const recipients = raw
      .split('\n')
      .map((l) => l.trim())
      .filter(Boolean)
      .map((line) => {
        const [address, amount, ...memoParts] = line.split(',').map((x) => x.trim());
        return { address, amount: Number(amount), memo: memoParts.join(', ') };
      });
    try {
      const res = await apiFetch('/api/batch/execute', {
        method: 'POST',
        body: JSON.stringify({
          title: document.getElementById('batch-title').value.trim(),
          sender_address: document.getElementById('batch-sender').value.trim(),
          recipients,
        }),
      });
      showInline('batch-msg', res.message);
      toast(res.message);
      await refreshAllData();
    } catch (err) {
      showInline('batch-msg', err.message, true);
    }
  });

  // On-Chain Pi Invoices
  document.getElementById('invoice-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    try {
      const res = await apiFetch('/api/invoices', {
        method: 'POST',
        body: JSON.stringify({
          recipient_address: document.getElementById('inv-recipient').value.trim(),
          amount: Number(document.getElementById('inv-amount').value),
          memo: document.getElementById('inv-memo').value.trim(),
        }),
      });
      showInline('inv-msg', res.message);
      toast(res.message);
      document.getElementById('inv-memo').value = '';
      await refreshAllData();
    } catch (err) {
      showInline('inv-msg', err.message, true);
    }
  });

  // Verified SCP Address Book
  document.getElementById('contact-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    try {
      const res = await apiFetch('/api/contacts', {
        method: 'POST',
        body: JSON.stringify({
          label: document.getElementById('ct-label').value.trim(),
          address: document.getElementById('ct-address').value.trim(),
          category: document.getElementById('ct-category').value,
          note: document.getElementById('ct-note').value.trim(),
        }),
      });
      showInline('ct-msg', res.message);
      toast(res.message);
      document.getElementById('ct-label').value = '';
      document.getElementById('ct-address').value = '';
      document.getElementById('ct-note').value = '';
      await refreshContacts();
    } catch (err) {
      showInline('ct-msg', err.message, true);
    }
  });

  // Merkle Proof Verifier
  document.getElementById('merkle-block-select')?.addEventListener('change', (e) => {
    loadMerkleBlock(e.target.value, 0);
  });

  document.getElementById('merkle-verify-btn')?.addEventListener('click', async () => {
    const m = state.currentMerkle;
    if (!m) return;
    try {
      const res = await apiFetch('/api/merkle/verify', {
        method: 'POST',
        body: JSON.stringify({
          block_index: m.block_index,
          leaf_hash: m.selected_leaf_hash,
          proof: m.proof,
          merkle_root: m.merkle_root,
        }),
      });
      showInline(
        'merkle-verify-result',
        res.valid
          ? `VALID — Bukti inklusi cocok dengan Merkle Root blok #${res.block_index}.`
          : 'TIDAK VALID — Root hasil kalkulasi tidak cocok.',
        !res.valid
      );
      const stepsEl = document.getElementById('merkle-proof-steps');
      if (stepsEl) {
        stepsEl.replaceChildren();
        for (const st of res.steps || []) {
          const row = document.createElement('div');
          row.className = 'audit-check-row';
          const lbl = document.createElement('span');
          lbl.textContent = st.label;
          const h = document.createElement('span');
          h.className = 'mono text-dim';
          h.style.fontSize = '0.72rem';
          h.textContent = `${String(st.hash).slice(0, 20)}...`;
          row.appendChild(lbl);
          row.appendChild(h);
          stepsEl.appendChild(row);
        }
      }
    } catch (err) {
      showInline('merkle-verify-result', err.message, true);
    }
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
  document.getElementById('sidebar-cmd-btn')?.addEventListener('click', openCommandPalette);
  document.getElementById('topbar-cmd-btn')?.addEventListener('click', openCommandPalette);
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
      closeMobileSidebar();
      document.getElementById('detail-overlay')?.classList.remove('open');
    }
  });

  refreshAllData();
});
