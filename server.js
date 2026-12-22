import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import express from 'express';
import cors from 'cors';
import bcrypt from 'bcryptjs';
import jwt from 'jsonwebtoken';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
const PORT = Number(process.env.PORT) || 3000;
const HOST = '0.0.0.0';
const JWT_SECRET =
  process.env.JWT_SECRET_KEY ||
  process.env.JWT_SECRET ||
  process.env.SECRET_KEY ||
  crypto.randomBytes(32).toString('hex');

app.use(cors());
app.use(express.json({ limit: '1mb' }));
app.use(express.urlencoded({ extended: true }));

// Automatic atomic snapshot scheduling on any successful state mutation
app.use((req, res, next) => {
  if (
    (req.method === 'POST' || req.method === 'PUT' || req.method === 'DELETE' || req.method === 'PATCH') &&
    !req.path.startsWith('/api/system/save-snapshot')
  ) {
    res.on('finish', () => {
      if (res.statusCode < 400 && typeof scheduleSnapshotSave === 'function') {
        scheduleSnapshotSave();
      }
    });
  }
  next();
});

// ---------------------------------------------------------------------------
// In-memory state (replaces Python SQLAlchemy / MongoDB / Web3 backends)
// ---------------------------------------------------------------------------
let nextUserId = 1;
let nextAccountId = 1;
let nextTxId = 1;

const currencies = [
  { id: 1, name: 'Pi', symbol: 'PI', exchange_rate: 1.0 },
  { id: 2, name: 'US Dollar', symbol: 'USD', exchange_rate: 31.41 },
  { id: 3, name: 'Ether', symbol: 'ETH', exchange_rate: 0.01 },
];

const users = new Map(); // id -> user record
const usersByEmail = new Map(); // email -> user id
const usersByUsername = new Map(); // username -> user id
const accountsByAddress = new Map(); // address -> account record
const accountsById = new Map(); // id -> account record
const transactions = []; // array of tx records
const nodes = new Map(); // id -> node record
const blocks = []; // array of block records

// ---------------------------------------------------------------------------
// Stellar Consensus Protocol (SCP) StrKey Ed25519 Address Helpers (SEP-23)
// ---------------------------------------------------------------------------
const BASE32_ALPHABET = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ234567';
const STELLAR_ACCOUNT_VERSION = 6 << 3; // 0x30 -> leading 'G'

function base32Encode(buffer) {
  let bits = 0;
  let value = 0;
  let output = '';
  for (const byte of buffer) {
    value = (value << 8) | byte;
    bits += 8;
    while (bits >= 5) {
      output += BASE32_ALPHABET[(value >>> (bits - 5)) & 31];
      bits -= 5;
    }
  }
  if (bits > 0) {
    output += BASE32_ALPHABET[(value << (5 - bits)) & 31];
  }
  return output;
}

function base32Decode(str) {
  const clean = String(str || '').toUpperCase();
  if (!/^[A-Z2-7]+$/.test(clean)) return null;
  let bits = 0;
  let value = 0;
  const bytes = [];
  for (const ch of clean) {
    const idx = BASE32_ALPHABET.indexOf(ch);
    if (idx === -1) return null;
    value = (value << 5) | idx;
    bits += 5;
    if (bits >= 8) {
      bytes.push((value >>> (bits - 8)) & 0xff);
      bits -= 8;
    }
  }
  return Buffer.from(bytes);
}

function crc16Xmodem(buffer) {
  let crc = 0x0000;
  for (const byte of buffer) {
    let code = (crc >>> 8) & 0xff;
    code ^= byte & 0xff;
    code ^= code >>> 4;
    crc = (crc << 8) & 0xffff;
    crc ^= code;
    code = (code << 5) & 0xffff;
    crc ^= code;
    code = (code << 7) & 0xffff;
    crc ^= code;
  }
  return crc;
}

function encodeStellarPublicKey(rawKey32) {
  const payload = Buffer.alloc(33);
  payload[0] = STELLAR_ACCOUNT_VERSION;
  rawKey32.copy(payload, 1, 0, 32);
  const checksum = Buffer.alloc(2);
  checksum.writeUInt16LE(crc16Xmodem(payload), 0);
  return base32Encode(Buffer.concat([payload, checksum]));
}

function isValidStellarAddress(address) {
  if (typeof address !== 'string' || address.length !== 56 || !address.startsWith('G')) {
    return false;
  }
  const decoded = base32Decode(address);
  if (!decoded || decoded.length !== 35) return false;
  if (decoded[0] !== STELLAR_ACCOUNT_VERSION) return false;
  const payload = decoded.subarray(0, 33);
  const expectedCrc = decoded.readUInt16LE(33);
  return crc16Xmodem(payload) === expectedCrc;
}

function generateStellarAddress(seedLabel) {
  if (seedLabel) {
    const rawKey = crypto.createHash('sha256').update(seedLabel).digest();
    return encodeStellarPublicKey(rawKey);
  }
  const { publicKey } = crypto.generateKeyPairSync('ed25519');
  const spkiDer = publicKey.export({ type: 'spki', format: 'der' });
  const rawKey = spkiDer.subarray(spkiDer.length - 32);
  return encodeStellarPublicKey(rawKey);
}

function sha256(input) {
  return crypto.createHash('sha256').update(String(input)).digest('hex');
}

function generateWalletAddress(seedLabel) {
  return generateStellarAddress(seedLabel);
}

function generatePiAddress(seedLabel) {
  return generateStellarAddress(seedLabel);
}

function sanitizeUser(user) {
  return {
    id: user.id,
    username: user.username,
    email: user.email,
    wallet_address: user.wallet_address,
    is_founder: Boolean(user.is_founder),
    created_at: user.created_at,
  };
}

function ensureAssetBalances(account) {
  if (!account.balances || typeof account.balances !== 'object') {
    account.balances = { PI: Number(account.balance) || 0, USD: 0, ETH: 0 };
  }
  account.balances.PI = Number(account.balance) || 0;
  if (!Number.isFinite(Number(account.balances.USD))) account.balances.USD = 0;
  if (!Number.isFinite(Number(account.balances.ETH))) account.balances.ETH = 0;
  return {
    PI: Number(Number(account.balances.PI).toFixed(4)),
    USD: Number(Number(account.balances.USD).toFixed(2)),
    ETH: Number(Number(account.balances.ETH).toFixed(6)),
  };
}

function sanitizeAccount(account) {
  const currency = currencies.find((c) => c.id === account.currency_id) || currencies[0];
  const balances = ensureAssetBalances(account);
  return {
    id: account.id,
    user_id: account.user_id ?? null,
    user_identity: account.user_identity,
    username: account.username,
    owner_name: account.owner_name || null,
    owner_email: account.owner_email || null,
    account_type: account.account_type || 'standard',
    is_founder: Boolean(account.is_founder),
    address: account.address,
    wallet_address: account.wallet_address,
    balance: balances.PI,
    balances,
    currency: currency.symbol,
    currency_id: currency.id,
    created_at: account.created_at,
  };
}

function createBlock(txList) {
  const index = blocks.length;
  const previousHash = index === 0 ? '0'.repeat(64) : blocks[index - 1].hash;
  const timestamp = new Date().toISOString();
  const payload = JSON.stringify({ index, previousHash, timestamp, transactions: txList });
  const hash = sha256(payload);
  const block = {
    index,
    timestamp,
    previous_hash: previousHash,
    hash,
    nonce: Math.floor(Math.random() * 100000),
    transaction_count: txList.length,
    transactions: txList.map((t) => t.id),
  };
  blocks.push(block);
  return block;
}

function seedInitialData() {
  const genesisBlock = createBlock([]);
  genesisBlock.note = 'Genesis Block - Pi Nexus Autonomous Banking Network (SCP)';

  nodes.set('node-1', {
    id: 'node-1',
    name: 'PiNexus Primary SCP Validator',
    url: 'https://node-1.pinexus.local',
    region: 'ap-southeast-1',
    consensus: 'SCP',
    status: 'active',
    registered_at: new Date().toISOString(),
  });
  nodes.set('node-2', {
    id: 'node-2',
    name: 'QuantumNexus SCP Relay',
    url: 'https://node-2.pinexus.local',
    region: 'eu-central-1',
    consensus: 'SCP',
    status: 'active',
    registered_at: new Date().toISOString(),
  });
  nodes.set('node-3', {
    id: 'node-3',
    name: 'Helios Meridian Validator',
    url: 'https://node-3.pinexus.local',
    region: 'ap-northeast-1',
    consensus: 'SCP',
    status: 'active',
    registered_at: new Date().toISOString(),
  });
  nodes.set('node-4', {
    id: 'node-4',
    name: 'Lyra Quorum Archive Node',
    url: 'https://node-4.pinexus.local',
    region: 'us-east-1',
    consensus: 'SCP',
    status: 'active',
    registered_at: new Date().toISOString(),
  });

  const treasuryAddress = generateStellarAddress('pinexus-treasury-ed25519-v1');
  const treasury = {
    id: nextAccountId++,
    user_id: null,
    user_identity: 'pinexus-treasury',
    username: 'treasury',
    address: treasuryAddress,
    wallet_address: treasuryAddress,
    address_format: 'stellar-scp-ed25519',
    balance: 100000,
    currency_id: 1,
    created_at: new Date().toISOString(),
  };
  accountsByAddress.set(treasury.address, treasury);
  accountsById.set(treasury.id, treasury);

  const demoAddress = generateStellarAddress('quantum-member-ed25519-v1');
  const demoAccount = {
    id: nextAccountId++,
    user_id: null,
    user_identity: 'quantum-member',
    username: 'quantum_member',
    address: demoAddress,
    wallet_address: demoAddress,
    address_format: 'stellar-scp-ed25519',
    balance: 1250.5,
    currency_id: 1,
    created_at: new Date().toISOString(),
  };
  accountsByAddress.set(demoAddress, demoAccount);
  accountsById.set(demoAccount.id, demoAccount);

  const seedTxTime = new Date().toISOString();
  const seedTx = {
    id: nextTxId++,
    sender_id: treasury.id,
    sender_address: treasury.address,
    receiver_id: demoAccount.id,
    receiver_address: demoAccount.address,
    amount: 1250.5,
    currency_id: 1,
    currency: 'PI',
    memo: 'Alokasi awal observatorium',
    status: 'confirmed',
    timestamp: seedTxTime,
    tx_hash: sha256(`seed:${treasury.address}:${demoAccount.address}:1250.5:${seedTxTime}`),
  };
  transactions.push(seedTx);
  createBlock([seedTx]);

  const meridianAddress = generateStellarAddress('meridian-desk-ed25519-v1');
  const meridianAccount = {
    id: nextAccountId++,
    user_id: null,
    user_identity: 'meridian-desk',
    username: 'meridian_desk',
    address: meridianAddress,
    wallet_address: meridianAddress,
    address_format: 'stellar-scp-ed25519',
    balance: 4820.25,
    currency_id: 1,
    created_at: new Date().toISOString(),
  };
  accountsByAddress.set(meridianAddress, meridianAccount);
  accountsById.set(meridianAccount.id, meridianAccount);

  const tx2Time = new Date().toISOString();
  const tx2 = {
    id: nextTxId++,
    sender_id: treasury.id,
    sender_address: treasury.address,
    receiver_id: meridianAccount.id,
    receiver_address: meridianAccount.address,
    amount: 4820.25,
    currency_id: 1,
    currency: 'PI',
    memo: 'Cadangan likuiditas lintas-orbit',
    status: 'confirmed',
    timestamp: tx2Time,
    tx_hash: sha256(`seed2:${treasury.address}:${meridianAccount.address}:4820.25:${tx2Time}`),
  };
  transactions.push(tx2);
  createBlock([tx2]);
}

seedInitialData();

// Initialize extra multi-asset balances for seeded accounts
for (const acc of accountsById.values()) {
  if (acc.user_identity === 'pinexus-treasury') {
    acc.balances = { PI: acc.balance, USD: 250000, ETH: 120 };
  } else if (acc.user_identity === 'quantum-member') {
    acc.balances = { PI: acc.balance, USD: 850, ETH: 0.75 };
  } else if (acc.user_identity === 'meridian-desk') {
    acc.balances = { PI: acc.balance, USD: 12400, ETH: 4.2 };
  } else {
    ensureAssetBalances(acc);
  }
}

// ---------------------------------------------------------------------------
// Auth middleware
// ---------------------------------------------------------------------------
function requireAuth(req, res, next) {
  const authHeader = req.headers.authorization || '';
  const parts = authHeader.split(' ');
  if (parts.length !== 2 || parts[0] !== 'Bearer') {
    return res.status(401).json({ error: 'Authorization Bearer token required' });
  }
  try {
    const payload = jwt.verify(parts[1], JWT_SECRET);
    const user = users.get(payload.sub);
    if (!user) {
      return res.status(401).json({ error: 'User not found' });
    }
    const currentTv = user.token_version || 0;
    const tokenTv = payload.tv || 0;
    if (tokenTv !== currentTv) {
      return res.status(401).json({ error: 'Session invalidated after password change. Please log in again.' });
    }
    req.user = user;
    return next();
  } catch {
    return res.status(403).json({ error: 'Invalid or expired token' });
  }
}

// ---------------------------------------------------------------------------
// Core root banking routes (migrated from /app.js & BankingPlatform)
// ---------------------------------------------------------------------------
app.post('/create-account', (req, res) => {
  const userIdentity = String(req.body?.user_identity || '').trim();
  if (!userIdentity) {
    return res.status(400).json({ error: 'user_identity is required' });
  }

  const stellarAddress = generateStellarAddress();
  const account = {
    id: nextAccountId++,
    user_id: null,
    user_identity: userIdentity,
    username: userIdentity,
    address: stellarAddress,
    wallet_address: stellarAddress,
    address_format: 'stellar-scp-ed25519',
    balance: 0,
    currency_id: 1,
    created_at: new Date().toISOString(),
  };

  accountsByAddress.set(stellarAddress, account);
  accountsById.set(account.id, account);

  return res.status(201).json({
    account: sanitizeAccount(account),
    walletAddress: stellarAddress,
    format: 'stellar-scp-ed25519',
  });
});

app.post('/deposit-funds', (req, res) => {
  const accountAddress = String(req.body?.account_address || '').trim();
  const amount = Number(req.body?.amount);

  if (!accountAddress || !Number.isFinite(amount) || amount <= 0) {
    return res.status(400).json({ error: 'Valid account_address and positive amount are required' });
  }
  if (!isValidStellarAddress(accountAddress)) {
    return res.status(400).json({ error: 'Invalid Stellar SCP StrKey address (expected 56-char G... public key)' });
  }

  const account = accountsByAddress.get(accountAddress);
  if (!account) {
    return res.status(404).json({ error: 'Account not found' });
  }

  account.balance += amount;
  const tx = {
    id: nextTxId++,
    sender_id: null,
    sender_address: 'EXTERNAL_DEPOSIT',
    receiver_id: account.id,
    receiver_address: account.address,
    amount,
    currency_id: account.currency_id,
    currency: 'PI',
    status: 'pending',
    timestamp: new Date().toISOString(),
  };
  transactions.push(tx);

  return res.json({
    message: 'Funds deposited successfully',
    balance: Number(account.balance.toFixed(4)),
    transaction: tx,
  });
});

app.post('/withdraw-funds', (req, res) => {
  const accountAddress = String(req.body?.account_address || '').trim();
  const amount = Number(req.body?.amount);

  if (!accountAddress || !Number.isFinite(amount) || amount <= 0) {
    return res.status(400).json({ error: 'Valid account_address and positive amount are required' });
  }
  if (!isValidStellarAddress(accountAddress)) {
    return res.status(400).json({ error: 'Invalid Stellar SCP StrKey address (expected 56-char G... public key)' });
  }

  const account = accountsByAddress.get(accountAddress);
  if (!account) {
    return res.status(404).json({ error: 'Account not found' });
  }
  if (account.balance < amount) {
    return res.status(400).json({ error: 'Insufficient balance' });
  }

  account.balance -= amount;
  const tx = {
    id: nextTxId++,
    sender_id: account.id,
    sender_address: account.address,
    receiver_id: null,
    receiver_address: 'EXTERNAL_WITHDRAWAL',
    amount,
    currency_id: account.currency_id,
    currency: 'PI',
    status: 'pending',
    timestamp: new Date().toISOString(),
  };
  transactions.push(tx);

  return res.json({
    message: 'Funds withdrawn successfully',
    balance: Number(account.balance.toFixed(4)),
    transaction: tx,
  });
});

app.get('/get-balance', (req, res) => {
  const accountAddress = String(req.query?.account_address || '').trim();
  if (!accountAddress) {
    return res.status(400).json({ error: 'account_address query parameter is required' });
  }
  if (!isValidStellarAddress(accountAddress)) {
    return res.status(400).json({ error: 'Invalid Stellar SCP StrKey address (expected 56-char G... public key)' });
  }
  const account = accountsByAddress.get(accountAddress);
  if (!account) {
    return res.status(404).json({ error: 'Account not found' });
  }
  return res.json({
    account_address: account.address,
    wallet_address: account.wallet_address,
    format: 'stellar-scp-ed25519',
    balance: Number(account.balance.toFixed(4)),
  });
});

app.get('/api/validate-address', (req, res) => {
  const address = String(req.query?.address || '').trim();
  return res.json({
    address,
    valid: isValidStellarAddress(address),
    format: 'stellar-scp-ed25519',
  });
});

// Alias from /account-management/app.py
app.get('/accounts', (_req, res) => {
  const list = Array.from(accountsById.values()).map(sanitizeAccount);
  return res.json(list);
});

// ---------------------------------------------------------------------------
// Core /api/* routes (migrated from /app/main.py and /api/app.js)
// ---------------------------------------------------------------------------
app.get('/api/health', (_req, res) => {
  res.json({ status: 'ok', service: 'pi-nexus-autonomous-banking-network' });
});

app.get('/api/currencies', (_req, res) => {
  res.json(currencies);
});

app.post('/api/register', async (req, res) => {
  const username = String(req.body?.username || '').trim();
  const email = String(req.body?.email || '').trim().toLowerCase();
  const password = String(req.body?.password || '');

  if (!username || !email || password.length < 6) {
    return res.status(400).json({ error: 'Username, email, and password (min 6 chars) are required' });
  }
  if (usersByEmail.has(email) || usersByUsername.has(username)) {
    return res.status(409).json({ error: 'Username or email already exists' });
  }

  const passwordHash = await bcrypt.hash(password, 10);
  const stellarAddress = generateWalletAddress();
  const piAddress = stellarAddress;
  const user = {
    id: nextUserId++,
    username,
    email,
    password_hash: passwordHash,
    wallet_address: stellarAddress,
    token_version: 0,
    created_at: new Date().toISOString(),
  };
  users.set(user.id, user);
  usersByEmail.set(email, user.id);
  usersByUsername.set(username, user.id);

  const account = {
    id: nextAccountId++,
    user_id: user.id,
    user_identity: username,
    username,
    address: piAddress,
    wallet_address: stellarAddress,
    address_format: 'stellar-scp-ed25519',
    balance: 100, // initial sandbox balance for newly registered users
    currency_id: 1,
    created_at: new Date().toISOString(),
  };
  accountsByAddress.set(piAddress, account);
  accountsById.set(account.id, account);

  const accessToken = jwt.sign(
    { sub: user.id, username: user.username, tv: user.token_version || 0 },
    JWT_SECRET,
    { expiresIn: '12h' }
  );

  return res.status(201).json({
    message: 'User registered successfully',
    access_token: accessToken,
    user: sanitizeUser(user),
    account: sanitizeAccount(account),
  });
});

app.post('/api/login', async (req, res) => {
  const identifier = String(req.body?.username || req.body?.email || '').trim();
  const password = String(req.body?.password || '');

  const userId = usersByUsername.get(identifier) || usersByEmail.get(identifier.toLowerCase());
  const user = userId ? users.get(userId) : null;
  if (!user) {
    return res.status(401).json({ error: 'Invalid credentials' });
  }

  const valid = await bcrypt.compare(password, user.password_hash);
  if (!valid) {
    return res.status(401).json({ error: 'Invalid credentials' });
  }

  const accessToken = jwt.sign(
    { sub: user.id, username: user.username, tv: user.token_version || 0 },
    JWT_SECRET,
    { expiresIn: '12h' }
  );

  return res.json({
    access_token: accessToken,
    user: sanitizeUser(user),
  });
});

// Secure Forgot / Reset / Change Password flow
const passwordResetTokens = new Map(); // userId -> { code_hash, expires_at, attempts, requested_at }
const resetCooldowns = new Map(); // normalizedIdentifier -> timestamp
const RESET_TTL_MS = 10 * 60 * 1000;
const RESET_COOLDOWN_MS = 10 * 1000;
const RESET_MAX_ATTEMPTS = 5;

function timingSafeHexEqual(a, b) {
  const bufA = Buffer.from(String(a || ''), 'hex');
  const bufB = Buffer.from(String(b || ''), 'hex');
  if (bufA.length === 0 || bufA.length !== bufB.length) return false;
  return crypto.timingSafeEqual(bufA, bufB);
}

app.post('/api/auth/forgot-password', (req, res) => {
  const identifier = String(req.body?.identifier || req.body?.email || req.body?.username || '').trim();
  if (!identifier) {
    return res.status(400).json({ error: 'Masukkan username atau alamat email Anda.' });
  }
  const key = identifier.toLowerCase();
  const now = Date.now();
  const lastReq = resetCooldowns.get(key) || 0;
  if (now - lastReq < RESET_COOLDOWN_MS) {
    return res.status(429).json({
      error: 'Permintaan terlalu sering. Tunggu beberapa detik sebelum meminta kode baru.',
    });
  }
  resetCooldowns.set(key, now);

  const userId = usersByUsername.get(identifier) || usersByEmail.get(key);
  const user = userId ? users.get(userId) : null;

  const genericMessage =
    'Jika akun ditemukan, kode pemulihan 6-digit sekali pakai telah disiapkan (berlaku 10 menit).';

  if (!user) {
    return res.json({
      message: genericMessage,
      preview_mode: false,
      expires_in_seconds: 600,
    });
  }

  const resetCode = String(crypto.randomInt(100000, 1000000));
  const codeHash = sha256(`pwreset:${user.id}:${resetCode}`);
  passwordResetTokens.set(user.id, {
    code_hash: codeHash,
    expires_at: now + RESET_TTL_MS,
    attempts: 0,
    requested_at: now,
  });
  logCompliance('AUTH', 'Permintaan kode reset kata sandi dibuat', user.username);

  const smtpConfigured = Boolean(process.env.SMTP_HOST && process.env.SMTP_USER);
  const allowPreviewCode = !smtpConfigured && process.env.NODE_ENV !== 'production';

  return res.json({
    message: allowPreviewCode
      ? 'Kode pemulihan 6-digit siap digunakan (mode pratinjau lokal karena SMTP belum diatur).'
      : genericMessage,
    preview_mode: allowPreviewCode,
    recovery_code_preview: allowPreviewCode ? resetCode : undefined,
    expires_in_seconds: 600,
  });
});

app.post('/api/auth/reset-password', async (req, res) => {
  const identifier = String(req.body?.identifier || req.body?.email || req.body?.username || '').trim();
  const resetCode = String(req.body?.reset_code || '').trim();
  const newPassword = String(req.body?.new_password || '');

  if (!identifier || !resetCode) {
    return res.status(400).json({ error: 'Username/email dan kode pemulihan wajib diisi.' });
  }
  if (!/^\d{6}$/.test(resetCode)) {
    return res.status(400).json({ error: 'Kode pemulihan harus berupa 6 digit angka.' });
  }
  if (newPassword.length < 8 || newPassword.length > 128) {
    return res.status(400).json({ error: 'Kata sandi baru harus antara 8 hingga 128 karakter.' });
  }

  const userId = usersByUsername.get(identifier) || usersByEmail.get(identifier.toLowerCase());
  const user = userId ? users.get(userId) : null;
  if (!user) {
    return res.status(400).json({ error: 'Kode pemulihan tidak valid atau telah kedaluwarsa.' });
  }

  const record = passwordResetTokens.get(user.id);
  if (!record || Date.now() > record.expires_at) {
    passwordResetTokens.delete(user.id);
    return res.status(400).json({ error: 'Kode pemulihan tidak valid atau telah kedaluwarsa.' });
  }

  const providedHash = sha256(`pwreset:${user.id}:${resetCode}`);
  if (!timingSafeHexEqual(providedHash, record.code_hash)) {
    record.attempts += 1;
    if (record.attempts >= RESET_MAX_ATTEMPTS) {
      passwordResetTokens.delete(user.id);
      return res.status(429).json({
        error: 'Terlalu banyak percobaan salah. Kode telah dibatalkan, silakan minta kode baru.',
      });
    }
    return res.status(400).json({
      error: `Kode pemulihan salah. Sisa percobaan: ${RESET_MAX_ATTEMPTS - record.attempts}.`,
    });
  }

  user.password_hash = await bcrypt.hash(newPassword, 10);
  user.token_version = (user.token_version || 0) + 1;
  user.password_changed_at = new Date().toISOString();
  passwordResetTokens.delete(user.id);
  logCompliance('AUTH', 'Kata sandi direset & sesi lama dicabut', user.username);

  return res.json({
    message: 'Kata sandi berhasil diperbarui. Seluruh sesi lama dicabut; silakan masuk dengan sandi baru.',
  });
});

app.post('/api/auth/change-password', requireAuth, async (req, res) => {
  const currentPassword = String(req.body?.current_password || '');
  const newPassword = String(req.body?.new_password || '');

  if (!currentPassword || newPassword.length < 8 || newPassword.length > 128) {
    return res.status(400).json({ error: 'Sandi lama wajib diisi dan sandi baru minimal 8 karakter.' });
  }
  const ok = await bcrypt.compare(currentPassword, req.user.password_hash);
  if (!ok) {
    return res.status(401).json({ error: 'Kata sandi saat ini tidak cocok.' });
  }

  req.user.password_hash = await bcrypt.hash(newPassword, 10);
  req.user.token_version = (req.user.token_version || 0) + 1;
  req.user.password_changed_at = new Date().toISOString();
  const newToken = jwt.sign(
    { sub: req.user.id, username: req.user.username, tv: req.user.token_version },
    JWT_SECRET,
    { expiresIn: '12h' }
  );
  logCompliance('AUTH', 'Kata sandi diperbarui dari profil', req.user.username);

  return res.json({
    message: 'Kata sandi berhasil diubah. Token sesi Anda telah diperbarui.',
    access_token: newToken,
  });
});

app.get('/api/users', requireAuth, (_req, res) => {
  return res.json(Array.from(users.values()).map(sanitizeUser));
});

app.put('/api/settings', requireAuth, (req, res) => {
  const newUsername = String(req.body?.username || '').trim();
  if (!newUsername) {
    return res.status(400).json({ error: 'Username is required' });
  }
  const existingId = usersByUsername.get(newUsername);
  if (existingId && existingId !== req.user.id) {
    return res.status(409).json({ error: 'Username is already taken' });
  }
  usersByUsername.delete(req.user.username);
  req.user.username = newUsername;
  usersByUsername.set(newUsername, req.user.id);

  const account = Array.from(accountsById.values()).find((a) => a.user_id === req.user.id);
  if (account) {
    account.username = newUsername;
    account.user_identity = newUsername;
  }

  return res.json({ message: 'Settings updated', user: sanitizeUser(req.user) });
});

app.get('/api/accounts', (_req, res) => {
  return res.json(Array.from(accountsById.values()).map(sanitizeAccount));
});

app.get('/api/transactions', (_req, res) => {
  return res.json([...transactions].reverse());
});

app.get('/api/transactions/pending', (_req, res) => {
  return res.json(transactions.filter((t) => t.status === 'pending').reverse());
});

app.get('/api/transactions/confirmed', (_req, res) => {
  return res.json(transactions.filter((t) => t.status === 'confirmed').reverse());
});

app.get('/api/transactions/get', (req, res) => {
  const txId = Number(req.query?.transaction_id);
  const tx = transactions.find((t) => t.id === txId);
  if (!tx) {
    return res.status(404).json({ error: 'Transaction not found' });
  }
  return res.json(tx);
});

app.post('/api/make_payment', requireAuth, (req, res) => {
  const receiverAccountId = Number(req.body?.account_id);
  const receiverAddress = String(req.body?.receiver_address || '').trim();
  const amount = Number(req.body?.amount);

  if (!Number.isFinite(amount) || amount <= 0) {
    return res.status(400).json({ error: 'Positive amount is required' });
  }
  if (receiverAddress && !isValidStellarAddress(receiverAddress)) {
    return res.status(400).json({ error: 'Invalid Stellar SCP StrKey address (expected 56-char G... public key)' });
  }

  const senderAccount = Array.from(accountsById.values()).find((a) => a.user_id === req.user.id);
  const receiverAccount =
    (receiverAccountId ? accountsById.get(receiverAccountId) : null) ||
    (receiverAddress ? accountsByAddress.get(receiverAddress) : null);

  if (!senderAccount) {
    return res.status(404).json({ error: 'Sender account not found' });
  }
  if (!receiverAccount) {
    return res.status(404).json({ error: 'Recipient account not found' });
  }
  if (senderAccount.id === receiverAccount.id) {
    return res.status(400).json({ error: 'Cannot transfer to the same account' });
  }
  if (senderAccount.balance < amount) {
    return res.status(400).json({ error: 'Insufficient balance' });
  }

  senderAccount.balance -= amount;
  receiverAccount.balance += amount;
  const tx = {
    id: nextTxId++,
    sender_id: senderAccount.id,
    sender_address: senderAccount.address,
    receiver_id: receiverAccount.id,
    receiver_address: receiverAccount.address,
    amount,
    currency_id: senderAccount.currency_id,
    currency: 'PI',
    status: 'pending',
    timestamp: new Date().toISOString(),
  };
  transactions.push(tx);

  return res.json({
    message: 'Payment successful',
    transaction: tx,
    balance: Number(senderAccount.balance.toFixed(4)),
  });
});

app.get('/api/get_payment_history', requireAuth, (req, res) => {
  const account = Array.from(accountsById.values()).find((a) => a.user_id === req.user.id);
  if (!account) {
    return res.json([]);
  }
  const history = transactions
    .filter((t) => t.sender_id === account.id || t.receiver_id === account.id)
    .reverse();
  return res.json(history);
});

app.get('/api/analytics', (_req, res) => {
  const spendByAccount = new Map();
  let volume = 0;

  for (const tx of transactions) {
    volume += tx.amount;
    if (tx.sender_address && tx.sender_address !== 'EXTERNAL_DEPOSIT') {
      spendByAccount.set(
        tx.sender_address,
        (spendByAccount.get(tx.sender_address) || 0) + tx.amount
      );
    }
  }

  const topSpenders = Array.from(spendByAccount.entries())
    .map(([address, total]) => ({ address, total: Number(total.toFixed(4)) }))
    .sort((a, b) => b.total - a.total)
    .slice(0, 5);

  return res.json({
    top_spenders: topSpenders,
    transaction_volume: Number(volume.toFixed(4)),
    account_count: accountsById.size,
    transaction_count: transactions.length,
    block_count: blocks.length,
    node_count: nodes.size,
  });
});

app.get('/api/blockchain', (_req, res) => {
  return res.json({
    length: blocks.length,
    chain: blocks,
    pending_transactions: transactions.filter((t) => t.status === 'pending').length,
  });
});

app.get('/api/blocks', (_req, res) => {
  return res.json([...blocks].reverse());
});

app.get('/api/blocks/get', (req, res) => {
  const blockHash = String(req.query?.block_hash || '').trim();
  const block = blocks.find((b) => b.hash === blockHash);
  if (!block) {
    return res.status(404).json({ error: 'Block not found' });
  }
  return res.json(block);
});

app.post('/api/blockchain/mine', (_req, res) => {
  const pending = transactions.filter((t) => t.status === 'pending');
  for (const tx of pending) {
    tx.status = 'confirmed';
  }
  const block = createBlock(pending);
  return res.json({ message: 'Block mined successfully', block });
});

app.post('/api/blockchain/validate', (_req, res) => {
  let valid = true;
  for (let i = 1; i < blocks.length; i++) {
    if (blocks[i].previous_hash !== blocks[i - 1].hash) {
      valid = false;
      break;
    }
  }
  return res.json({ valid, length: blocks.length });
});

app.get('/api/nodes', (_req, res) => {
  return res.json(Array.from(nodes.values()));
});

app.post('/api/nodes/register', (req, res) => {
  const name = String(req.body?.name || '').trim();
  const url = String(req.body?.url || '').trim();
  if (!name || !url) {
    return res.status(400).json({ error: 'name and url are required' });
  }
  const id = 'node-' + crypto.randomBytes(4).toString('hex');
  const node = {
    id,
    name,
    url,
    region: String(req.body?.region || 'global'),
    status: 'active',
    registered_at: new Date().toISOString(),
  };
  nodes.set(id, node);
  return res.status(201).json(node);
});

app.post('/api/nodes/unregister', (req, res) => {
  const nodeId = String(req.body?.node_id || '').trim();
  if (!nodes.has(nodeId)) {
    return res.status(404).json({ error: 'Node not found' });
  }
  nodes.delete(nodeId);
  return res.json({ message: 'Node unregistered', node_id: nodeId });
});

app.get('/api/wallet', requireAuth, (req, res) => {
  const account = Array.from(accountsById.values()).find((a) => a.user_id === req.user.id);
  if (!account) {
    return res.status(404).json({ error: 'Wallet not found' });
  }
  return res.json(sanitizeAccount(account));
});

app.get('/api/wallet/balance', requireAuth, (req, res) => {
  const account = Array.from(accountsById.values()).find((a) => a.user_id === req.user.id);
  return res.json({ balance: account ? Number(account.balance.toFixed(4)) : 0 });
});

app.get('/api/wallet/transactions', requireAuth, (req, res) => {
  const account = Array.from(accountsById.values()).find((a) => a.user_id === req.user.id);
  if (!account) {
    return res.json([]);
  }
  return res.json(
    transactions
      .filter((t) => t.sender_id === account.id || t.receiver_id === account.id)
      .reverse()
  );
});

app.get('/api/dapps', (_req, res) => {
  return res.json([
    {
      name: 'Quantum Nexus Banking Core',
      category: 'Banking',
      status: 'Active',
      description: 'Account creation, deposits, withdrawals, and balance checks.',
    },
    {
      name: 'Autonomous Ledger & Blockchain',
      category: 'Infrastructure',
      status: 'Active',
      description: 'In-memory SHA-256 block mining and chain validation.',
    },
    {
      name: 'Loan Processing Dashboard',
      category: 'DeFi',
      status: 'Planned',
      description: 'Smart contract loan application and repayment module (not yet migrated).',
    },
    {
      name: 'AI Financial Advisor',
      category: 'Analytics',
      status: 'Planned',
      description: 'NLP goal tracking and portfolio advice routes (not yet migrated).',
    },
    {
      name: 'AegisPi Scalability Gateway',
      category: 'Security',
      status: 'Planned',
      description: 'Cluster scaling and caching endpoints (not yet migrated).',
    },
  ]);
});

// ---------------------------------------------------------------------------
// Advanced Transfer, Cryptography Lab & Export Endpoints
// ---------------------------------------------------------------------------
app.post('/api/transfer', (req, res) => {
  const fromAddress = String(req.body?.from_address || '').trim();
  const toAddress = String(req.body?.to_address || '').trim();
  const amount = Number(req.body?.amount);
  const memo = String(req.body?.memo || '').trim().slice(0, 64);

  if (!isValidStellarAddress(fromAddress) || !isValidStellarAddress(toAddress)) {
    return res.status(400).json({ error: 'Alamat pengirim dan penerima harus berformat Stellar SCP (G..., 56 karakter).' });
  }
  if (fromAddress === toAddress) {
    return res.status(400).json({ error: 'Alamat pengirim dan penerima tidak boleh sama.' });
  }
  if (!Number.isFinite(amount) || amount <= 0) {
    return res.status(400).json({ error: 'Nominal transfer harus lebih dari 0.' });
  }

  const sender = accountsByAddress.get(fromAddress);
  const receiver = accountsByAddress.get(toAddress);
  if (!sender || !receiver) {
    return res.status(404).json({ error: 'Akun pengirim atau penerima tidak ditemukan.' });
  }
  if (sender.balance < amount) {
    return res.status(400).json({ error: 'Saldo pengirim tidak mencukupi.' });
  }

  sender.balance -= amount;
  receiver.balance += amount;
  const timestamp = new Date().toISOString();
  const tx = {
    id: nextTxId++,
    sender_id: sender.id,
    sender_address: sender.address,
    receiver_id: receiver.id,
    receiver_address: receiver.address,
    amount,
    currency_id: 1,
    currency: 'PI',
    memo: memo || undefined,
    status: 'pending',
    timestamp,
    tx_hash: sha256(`${nextTxId}:${sender.address}:${receiver.address}:${amount}:${memo}:${timestamp}`),
  };
  transactions.push(tx);

  return res.status(201).json({
    message: 'Transfer berhasil dikirim ke antrean konsensus.',
    transaction: tx,
    sender_balance: Number(sender.balance.toFixed(4)),
    receiver_balance: Number(receiver.balance.toFixed(4)),
  });
});

app.get('/api/crypto/inspect-address', (req, res) => {
  const address = String(req.query?.address || '').trim();
  const result = {
    address,
    length: address.length,
    format: 'stellar-scp-ed25519',
    valid: false,
    version_byte_hex: null,
    public_key_hex: null,
    actual_crc16_hex: null,
    expected_crc16_hex: null,
    reason: '',
  };

  if (address.length !== 56) {
    result.reason = `Panjang harus 56 karakter (saat ini ${address.length}).`;
    return res.json(result);
  }
  if (!address.startsWith('G')) {
    result.reason = 'Alamat publik Stellar harus diawali huruf G.';
    return res.json(result);
  }
  const decoded = base32Decode(address);
  if (!decoded || decoded.length !== 35) {
    result.reason = 'Karakter bukan Base32 RFC 4648 yang valid.';
    return res.json(result);
  }
  const versionByte = decoded[0];
  const payload = decoded.subarray(0, 33);
  const pubKey = decoded.subarray(1, 33);
  const actualCrc = decoded.readUInt16LE(33);
  const expectedCrc = crc16Xmodem(payload);

  result.version_byte_hex = '0x' + versionByte.toString(16).padStart(2, '0').toUpperCase();
  result.public_key_hex = pubKey.toString('hex').toUpperCase();
  result.actual_crc16_hex = '0x' + actualCrc.toString(16).padStart(4, '0').toUpperCase();
  result.expected_crc16_hex = '0x' + expectedCrc.toString(16).padStart(4, '0').toUpperCase();

  if (versionByte !== STELLAR_ACCOUNT_VERSION) {
    result.reason = `Version byte harus 0x30 (ditemukan ${result.version_byte_hex}).`;
    return res.json(result);
  }
  if (actualCrc !== expectedCrc) {
    result.reason = 'Checksum CRC16-XModem tidak cocok. Alamat kemungkinan terubah.';
    return res.json(result);
  }
  result.valid = true;
  result.reason = 'StrKey Ed25519 dan checksum CRC16-XModem terverifikasi.';
  return res.json(result);
});

app.post('/api/crypto/sign-demo', (req, res) => {
  const message = String(req.body?.message || '');
  if (!message) {
    return res.status(400).json({ error: 'Pesan wajib diisi untuk penandatanganan Ed25519.' });
  }
  const { publicKey, privateKey } = crypto.generateKeyPairSync('ed25519');
  const spkiDer = publicKey.export({ type: 'spki', format: 'der' });
  const rawKey = spkiDer.subarray(spkiDer.length - 32);
  const stellarAddress = encodeStellarPublicKey(rawKey);
  const signature = crypto.sign(null, Buffer.from(message, 'utf8'), privateKey);

  return res.json({
    algorithm: 'Ed25519',
    stellar_address: stellarAddress,
    public_key_spki_pem: publicKey.export({ type: 'spki', format: 'pem' }).toString(),
    message,
    signature_hex: signature.toString('hex'),
  });
});

app.post('/api/crypto/verify-signature', (req, res) => {
  const publicKeyPem = String(req.body?.public_key_spki_pem || '');
  const message = String(req.body?.message || '');
  const signatureHex = String(req.body?.signature_hex || '').trim();

  if (!publicKeyPem || !message || !/^[0-9a-fA-F]+$/.test(signatureHex)) {
    return res.status(400).json({ valid: false, error: 'Public key PEM, pesan, dan signature hex diperlukan.' });
  }

  try {
    const publicKey = crypto.createPublicKey(publicKeyPem);
    const valid = crypto.verify(
      null,
      Buffer.from(message, 'utf8'),
      publicKey,
      Buffer.from(signatureHex, 'hex')
    );
    return res.json({ valid, algorithm: 'Ed25519' });
  } catch {
    return res.status(400).json({ valid: false, error: 'Public key atau format tanda tangan tidak valid.' });
  }
});

app.get('/api/export/transactions.csv', (_req, res) => {
  const header = ['id', 'sender_address', 'receiver_address', 'amount', 'currency', 'status', 'timestamp', 'memo', 'tx_hash'];
  const escapeCsv = (val) => {
    const s = String(val ?? '');
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  const rows = transactions.map((t) =>
    [t.id, t.sender_address, t.receiver_address, t.amount, t.currency, t.status, t.timestamp, t.memo || '', t.tx_hash || '']
      .map(escapeCsv)
      .join(',')
  );
  res.setHeader('Content-Type', 'text/csv; charset=utf-8');
  res.setHeader('Content-Disposition', 'attachment; filename="pinexus-ledger.csv"');
  return res.send([header.join(','), ...rows].join('\n'));
});

// ---------------------------------------------------------------------------
// Modules ported from the imported repository
// (LoanProcessing, Escrow, Risk/Fraud, FinancialAdvisor, PSD2/GDPR, AegisPi)
// ---------------------------------------------------------------------------
let nextLoanId = 1;
let nextEscrowId = 1;
let nextGoalId = 1;
const loans = [];
const escrows = [];
const financialGoals = [];
const complianceAuditLog = [];
const gdprConsents = new Map();
const gdprUserData = new Map();
const psd2Tokens = new Map();
const psd2Payments = [];
const aegisCache = new Map();
const aegisState = {
  replicas: 2,
  minReplicas: 1,
  maxReplicas: 16,
  lastScaledAt: new Date().toISOString(),
};

function logCompliance(standard, action, subjectId) {
  complianceAuditLog.unshift({
    id: complianceAuditLog.length + 1,
    standard,
    action,
    subject_id: subjectId,
    timestamp: new Date().toISOString(),
  });
  if (complianceAuditLog.length > 50) complianceAuditLog.pop();
}

function evaluateRisk({ amount, memo = '', senderAddress = '' }) {
  const factors = [];
  let score = 0;

  if (amount > 5000) {
    score += 45;
    factors.push('Nominal melebihi batas pengawasan tinggi (5.000 PI)');
  } else if (amount > 1000) {
    score += 25;
    factors.push('Nominal besar melebihi ambang 1.000 PI (aturan api/transactions.js)');
  }

  const lowerMemo = String(memo || '').toLowerCase();
  if (/urgent|rahasia|reset|secret|bypass/.test(lowerMemo)) {
    score += 20;
    factors.push('Kata kunci sensitif terdeteksi pada memo transaksi');
  }

  if (senderAddress) {
    const senderAcc = accountsByAddress.get(senderAddress);
    if (!senderAcc) {
      score += 30;
      factors.push('Alamat pengirim belum terdaftar pada direktori akun');
    } else if (amount > 0 && senderAcc.balance > 0 && amount / senderAcc.balance >= 0.85) {
      score += 20;
      factors.push('Rasio pengurasan saldo >= 85% dalam satu transaksi');
    }

    const recentCount = transactions.filter(
      (t) =>
        t.sender_address === senderAddress &&
        Date.now() - new Date(t.timestamp).getTime() < 5 * 60 * 1000
    ).length;
    if (recentCount >= 3) {
      score += 15;
      factors.push(`Frekuensi tinggi: ${recentCount} transaksi dalam 5 menit terakhir`);
    }
  }

  const clamped = Math.min(100, score);
  const level = clamped >= 60 ? 'Tinggi' : clamped >= 25 ? 'Sedang' : 'Rendah';
  return {
    score: clamped,
    level,
    flagged: clamped >= 25,
    factors: factors.length > 0 ? factors : ['Tidak ada indikator anomali yang terdeteksi'],
  };
}

// Seed realistic initial records for Loans, Escrow, Goals, Compliance, and Cache
{
  const seedList = Array.from(accountsById.values());
  const treasury = seedList[0];
  const member = seedList[1];
  const meridian = seedList[2];

  if (member && meridian) {
    loans.push({
      id: nextLoanId++,
      borrower_address: member.address,
      principal: 500,
      interest_rate_bps: 450,
      duration_days: 90,
      total_repayable: 505.55,
      status: 'active',
      created_at: new Date().toISOString(),
    });
    escrows.push({
      id: nextEscrowId++,
      sender_address: meridian.address,
      recipient_address: member.address,
      amount: 120,
      memo: 'Penyelesaian kontrak lintas-orbit',
      status: 'locked',
      created_at: new Date().toISOString(),
    });
    financialGoals.push({
      id: nextGoalId++,
      title: 'Cadangan Likuiditas Q1',
      target_amount: 5000,
      current_amount: member.balance,
      horizon_months: 6,
      account_address: member.address,
      monthly_saving: Number(((5000 - member.balance) / 6).toFixed(2)),
      created_at: new Date().toISOString(),
    });
    gdprConsents.set('quantum-member', { granted: true, updated_at: new Date().toISOString() });
    gdprUserData.set('quantum-member', {
      name: 'Quantum Member',
      email: 'member@pinexus.local',
      address: member.address,
    });
    logCompliance('GDPR', 'Persetujuan awal direkam', 'quantum-member');
    logCompliance('PSD2', 'Inisialisasi katalog rekening SCA', treasury.address.slice(0, 10) + '...');
  }

  aegisCache.set('scp:quorum_config', {
    value: { protocol: 'SCP', version: 'v1', key_format: 'StrKey-Ed25519' },
    updated_at: new Date().toISOString(),
  });
  aegisCache.set('fx:base_rates', {
    value: { PI: 1, USD: 31.41, ETH: 0.01 },
    updated_at: new Date().toISOString(),
  });
}

// 1. Loan Processing (LoanProcessing.sol)
app.get('/api/loans', (_req, res) => {
  return res.json([...loans].reverse());
});

app.post('/api/loans', (req, res) => {
  const borrowerAddress = String(req.body?.borrower_address || '').trim();
  const principal = Number(req.body?.principal);
  const interestRateBps = Number(req.body?.interest_rate_bps);
  const durationDays = Number(req.body?.duration_days);

  if (!isValidStellarAddress(borrowerAddress)) {
    return res.status(400).json({ error: 'Alamat peminjam harus berformat Stellar SCP (G..., 56 karakter).' });
  }
  if (!Number.isFinite(principal) || principal <= 0) {
    return res.status(400).json({ error: 'Pokok pinjaman harus lebih dari 0.' });
  }
  if (!Number.isFinite(interestRateBps) || interestRateBps < 0 || interestRateBps > 5000) {
    return res.status(400).json({ error: 'Suku bunga (bps) harus berada antara 0 dan 5000.' });
  }
  if (!Number.isFinite(durationDays) || durationDays < 1 || durationDays > 3650) {
    return res.status(400).json({ error: 'Durasi pinjaman harus antara 1 dan 3650 hari.' });
  }

  const interest = principal * (interestRateBps / 10000) * (durationDays / 365);
  const totalRepayable = Number((principal + interest).toFixed(4));
  const loan = {
    id: nextLoanId++,
    borrower_address: borrowerAddress,
    principal,
    interest_rate_bps: interestRateBps,
    duration_days: durationDays,
    total_repayable: totalRepayable,
    status: 'pending',
    created_at: new Date().toISOString(),
  };
  loans.push(loan);
  return res.status(201).json(loan);
});

app.post('/api/loans/:id/approve', (req, res) => {
  const id = Number(req.params.id);
  const loan = loans.find((l) => l.id === id);
  if (!loan) return res.status(404).json({ error: 'Pinjaman tidak ditemukan.' });
  if (loan.status !== 'pending') {
    return res.status(400).json({ error: `Pinjaman sudah berstatus ${loan.status}.` });
  }
  loan.status = 'active';
  const acc = accountsByAddress.get(loan.borrower_address);
  if (acc) {
    acc.balance += loan.principal;
    const timestamp = new Date().toISOString();
    transactions.push({
      id: nextTxId++,
      sender_id: null,
      sender_address: 'PINEXUS_LOAN_POOL',
      receiver_id: acc.id,
      receiver_address: acc.address,
      amount: loan.principal,
      currency_id: 1,
      currency: 'PI',
      memo: `Pencairan pinjaman #${loan.id}`,
      status: 'pending',
      timestamp,
      tx_hash: sha256(`loan:${loan.id}:${acc.address}:${loan.principal}:${timestamp}`),
    });
  }
  return res.json({ message: `Pinjaman #${loan.id} disetujui dan dicairkan.`, loan });
});

app.post('/api/loans/:id/repay', (req, res) => {
  const id = Number(req.params.id);
  const loan = loans.find((l) => l.id === id);
  if (!loan) return res.status(404).json({ error: 'Pinjaman tidak ditemukan.' });
  if (loan.status !== 'active') {
    return res.status(400).json({ error: 'Hanya pinjaman aktif yang dapat dilunasi.' });
  }
  const acc = accountsByAddress.get(loan.borrower_address);
  if (!acc || acc.balance < loan.total_repayable) {
    return res.status(400).json({ error: 'Saldo peminjam tidak mencukupi untuk pelunasan penuh.' });
  }
  acc.balance -= loan.total_repayable;
  loan.status = 'repaid';
  loan.repaid_at = new Date().toISOString();
  transactions.push({
    id: nextTxId++,
    sender_id: acc.id,
    sender_address: acc.address,
    receiver_id: null,
    receiver_address: 'PINEXUS_LOAN_POOL',
    amount: loan.total_repayable,
    currency_id: 1,
    currency: 'PI',
    memo: `Pelunasan pinjaman #${loan.id}`,
    status: 'pending',
    timestamp: loan.repaid_at,
    tx_hash: sha256(`repay:${loan.id}:${acc.address}:${loan.total_repayable}:${loan.repaid_at}`),
  });
  return res.json({ message: `Pinjaman #${loan.id} berhasil dilunasi.`, loan });
});

// 2. Escrow Contracts (api/app.js & Escrow.sol)
app.get('/api/escrows', (_req, res) => {
  return res.json([...escrows].reverse());
});

app.post('/api/create-escrow', (req, res) => {
  const senderAddress = String(req.body?.sender_address || '').trim();
  const recipientAddress = String(req.body?.recipient_address || '').trim();
  const amount = Number(req.body?.amount);
  const memo = String(req.body?.memo || '').trim().slice(0, 64);

  if (!isValidStellarAddress(senderAddress) || !isValidStellarAddress(recipientAddress)) {
    return res.status(400).json({ error: 'Alamat pengirim dan penerima harus berformat Stellar SCP (G...).' });
  }
  if (senderAddress === recipientAddress) {
    return res.status(400).json({ error: 'Alamat pengirim dan penerima escrow tidak boleh sama.' });
  }
  if (!Number.isFinite(amount) || amount <= 0) {
    return res.status(400).json({ error: 'Nominal escrow harus lebih dari 0.' });
  }
  const sender = accountsByAddress.get(senderAddress);
  const recipient = accountsByAddress.get(recipientAddress);
  if (!sender || !recipient) {
    return res.status(404).json({ error: 'Akun pengirim atau penerima tidak ditemukan.' });
  }
  if (sender.balance < amount) {
    return res.status(400).json({ error: 'Saldo pengirim tidak mencukupi untuk mengunci escrow.' });
  }

  sender.balance -= amount;
  const escrow = {
    id: nextEscrowId++,
    sender_address: senderAddress,
    recipient_address: recipientAddress,
    amount,
    memo: memo || 'Kontrak escrow Stellar',
    status: 'locked',
    created_at: new Date().toISOString(),
  };
  escrows.push(escrow);
  return res.status(201).json({ message: 'Dana berhasil dikunci dalam kontrak escrow.', escrow });
});

app.post('/api/resolve-escrow', (req, res) => {
  const escrowId = Number(req.body?.escrow_id);
  const action = String(req.body?.action || '').trim().toLowerCase();
  const escrow = escrows.find((e) => e.id === escrowId);
  if (!escrow) return res.status(404).json({ error: 'Escrow tidak ditemukan.' });
  if (escrow.status !== 'locked') {
    return res.status(400).json({ error: `Escrow sudah diselesaikan (${escrow.status}).` });
  }
  if (action !== 'release' && action !== 'refund') {
    return res.status(400).json({ error: 'Tindakan harus release atau refund.' });
  }

  const targetAddr = action === 'release' ? escrow.recipient_address : escrow.sender_address;
  const targetAcc = accountsByAddress.get(targetAddr);
  if (targetAcc) {
    targetAcc.balance += escrow.amount;
  }
  escrow.status = action === 'release' ? 'released' : 'refunded';
  escrow.resolved_at = new Date().toISOString();
  return res.json({
    message: action === 'release' ? 'Escrow dilepas ke penerima.' : 'Escrow dikembalikan ke pengirim.',
    escrow,
  });
});

// 3. Risk Assessment & Fraud Alerts (api/transactions.js, fraud_detector.py)
app.get('/api/risk/alerts', (_req, res) => {
  const evaluated = transactions.map((tx) => ({
    ...tx,
    risk: evaluateRisk({
      amount: tx.amount,
      memo: tx.memo,
      senderAddress: tx.sender_address,
    }),
  }));
  const alerts = evaluated.filter((item) => item.risk.flagged).reverse();
  const averageScore =
    evaluated.length > 0
      ? Number((evaluated.reduce((sum, x) => sum + x.risk.score, 0) / evaluated.length).toFixed(1))
      : 0;
  return res.json({
    total_scanned: evaluated.length,
    flagged_count: alerts.length,
    average_score: averageScore,
    alerts,
  });
});

app.post('/api/risk/analyze', (req, res) => {
  const amount = Number(req.body?.amount);
  if (!Number.isFinite(amount) || amount <= 0) {
    return res.status(400).json({ error: 'Nominal harus lebih dari 0.' });
  }
  const result = evaluateRisk({
    amount,
    memo: req.body?.memo || '',
    senderAddress: String(req.body?.sender_address || '').trim(),
  });
  return res.json(result);
});

// 4. Financial Goals & Rule-based NLP Advisor (ai-financial-advisor/)
app.get('/api/goals', (_req, res) => {
  const enriched = financialGoals.map((g) => {
    const acc = g.account_address ? accountsByAddress.get(g.account_address) : null;
    const current = acc ? Number(acc.balance.toFixed(2)) : g.current_amount;
    const progress = g.target_amount > 0 ? Math.min(100, Number(((current / g.target_amount) * 100).toFixed(1))) : 0;
    return { ...g, current_amount: current, progress_pct: progress };
  });
  return res.json([...enriched].reverse());
});

app.post('/api/financial-advisor/setGoal', (req, res) => {
  const title = String(req.body?.title || '').trim();
  const targetAmount = Number(req.body?.target_amount);
  const horizonMonths = Number(req.body?.horizon_months) || 6;
  const accountAddress = String(req.body?.account_address || '').trim();

  if (!title || !Number.isFinite(targetAmount) || targetAmount <= 0) {
    return res.status(400).json({ error: 'Judul tujuan dan target nominal (>0) wajib diisi.' });
  }
  if (accountAddress && !isValidStellarAddress(accountAddress)) {
    return res.status(400).json({ error: 'Alamat akun tujuan tidak valid.' });
  }

  const acc = accountAddress ? accountsByAddress.get(accountAddress) : null;
  const current = acc ? acc.balance : 0;
  const remaining = Math.max(0, targetAmount - current);
  const goal = {
    id: nextGoalId++,
    title,
    target_amount: targetAmount,
    current_amount: Number(current.toFixed(2)),
    horizon_months: Math.max(1, Math.min(120, Math.round(horizonMonths))),
    account_address: accountAddress || null,
    monthly_saving: Number((remaining / Math.max(1, Math.round(horizonMonths))).toFixed(2)),
    created_at: new Date().toISOString(),
  };
  financialGoals.push(goal);
  return res.status(201).json(goal);
});

app.post('/api/financial-advisor/getAdvice', (req, res) => {
  const text = String(req.body?.text || '').trim();
  if (!text) return res.status(400).json({ error: 'Teks rencana keuangan wajib diisi.' });

  const amountMatch = text.match(/(\d+(?:[.,]\d+)?)\s*(pi|usd|eth)?/i);
  const monthMatch = text.match(/(\d+)\s*(bulan|bln|month|tahun|thn)/i);
  const lower = text.toLowerCase();

  let intent = 'perencanaan_umum';
  if (/tabung|simpan|hemat|target|goal/.test(lower)) intent = 'target_tabungan';
  else if (/pinjam|kredit|loan|cicil/.test(lower)) intent = 'analisis_pinjaman';
  else if (/risiko|aman|lindung|escrow/.test(lower)) intent = 'mitigasi_risiko';
  else if (/transfer|kirim|bayar/.test(lower)) intent = 'optimasi_transfer';

  const extractedAmount = amountMatch ? Number(amountMatch[1].replace(',', '.')) : null;
  let horizonMonths = null;
  if (monthMatch) {
    const n = Number(monthMatch[1]);
    horizonMonths = /tahun|thn/i.test(monthMatch[2]) ? n * 12 : n;
  }

  let suggestion = 'Gunakan pemisahan rekening antara dana operasional dan cadangan untuk meminimalkan risiko.';
  if (extractedAmount && horizonMonths) {
    const perMonth = (extractedAmount / horizonMonths).toFixed(2);
    suggestion = `Untuk mencapai ${extractedAmount} PI dalam ${horizonMonths} bulan, alokasikan sekitar ${perMonth} PI per bulan ke dompet tujuan.`;
  } else if (intent === 'analisis_pinjaman') {
    suggestion = 'Periksa suku bunga (bps) dan pastikan total pelunasan tidak melebihi 30% arus masuk bulanan Anda.';
  } else if (intent === 'mitigasi_risiko') {
    suggestion = 'Gunakan kontrak escrow untuk transaksi bernilai besar agar dana baru dilepas setelah kewajiban terpenuhi.';
  }

  return res.json({
    intent,
    entities: {
      amount: extractedAmount,
      unit: amountMatch?.[2]?.toUpperCase() || (extractedAmount ? 'PI' : null),
      horizon_months: horizonMonths,
    },
    advice: suggestion,
  });
});

// 5. Compliance: GDPR & PSD2 (Compliance-with-PSD2-and-GDPR/)
app.get('/api/compliance/gdpr/audit', (_req, res) => {
  return res.json({
    consents: Array.from(gdprConsents.entries()).map(([user_id, rec]) => ({ user_id, ...rec })),
    stored_profiles: Array.from(gdprUserData.keys()),
    audit_log: complianceAuditLog,
  });
});

app.post('/api/compliance/gdpr/consent', (req, res) => {
  const userId = String(req.body?.user_id || '').trim();
  const granted = Boolean(req.body?.granted);
  if (!userId) return res.status(400).json({ error: 'ID pengguna wajib diisi.' });
  gdprConsents.set(userId, { granted, updated_at: new Date().toISOString() });
  logCompliance('GDPR', granted ? 'Persetujuan diberikan' : 'Persetujuan dicabut', userId);
  return res.json({ user_id: userId, granted });
});

app.post('/api/compliance/gdpr/data', (req, res) => {
  const userId = String(req.body?.user_id || '').trim();
  const payload = req.body?.data;
  if (!userId || !payload) return res.status(400).json({ error: 'user_id dan data wajib diisi.' });
  const consent = gdprConsents.get(userId);
  if (!consent || !consent.granted) {
    return res.status(403).json({ error: 'Persetujuan GDPR pengguna belum diberikan.' });
  }
  gdprUserData.set(userId, payload);
  logCompliance('GDPR', 'Data pribadi disimpan', userId);
  return res.json({ message: `Data GDPR disimpan untuk ${userId}.`, user_id: userId });
});

app.get('/api/compliance/gdpr/access', (req, res) => {
  const userId = String(req.query?.user_id || '').trim();
  if (!gdprUserData.has(userId)) {
    return res.status(404).json({ error: 'Data tidak ditemukan untuk pengguna tersebut.' });
  }
  logCompliance('GDPR', 'Permintaan akses data (DSAR)', userId);
  return res.json({ user_id: userId, data: gdprUserData.get(userId) });
});

app.delete('/api/compliance/gdpr/delete', (req, res) => {
  const userId = String(req.query?.user_id || req.body?.user_id || '').trim();
  if (!gdprUserData.has(userId) && !gdprConsents.has(userId)) {
    return res.status(404).json({ error: 'Data pengguna tidak ditemukan.' });
  }
  gdprUserData.delete(userId);
  gdprConsents.delete(userId);
  logCompliance('GDPR', 'Penghapusan data (Right to Erasure)', userId);
  return res.json({ message: `Seluruh data dan persetujuan untuk ${userId} telah dihapus.` });
});

app.get('/api/compliance/psd2/tokens', (_req, res) => {
  return res.json({
    active_sessions: Array.from(psd2Tokens.entries()).map(([customer_id, rec]) => ({
      customer_id,
      token_preview: rec.token.slice(0, 12) + '...',
      created_at: rec.created_at,
    })),
    payments: [...psd2Payments].reverse(),
  });
});

app.post('/api/compliance/psd2/auth-token', (req, res) => {
  const customerId = String(req.body?.customer_id || '').trim();
  if (!customerId) return res.status(400).json({ error: 'ID pelanggan wajib diisi.' });
  const token = crypto.randomBytes(32).toString('hex');
  psd2Tokens.set(customerId, { token, created_at: new Date().toISOString() });
  logCompliance('PSD2', 'Token SCA diterbitkan', customerId);
  return res.status(201).json({ customer_id: customerId, token });
});

app.post('/api/compliance/psd2/initiate-payment', (req, res) => {
  const customerId = String(req.body?.customer_id || '').trim();
  const token = String(req.body?.token || '').trim();
  const recipientAddress = String(req.body?.recipient_address || '').trim();
  const amount = Number(req.body?.amount);

  const stored = psd2Tokens.get(customerId);
  if (!stored || stored.token !== token) {
    return res.status(401).json({ error: 'Token otentikasi kuat (SCA) PSD2 tidak valid.' });
  }
  if (!isValidStellarAddress(recipientAddress) || !Number.isFinite(amount) || amount <= 0) {
    return res.status(400).json({ error: 'Alamat penerima Stellar SCP dan nominal positif wajib valid.' });
  }

  const payment = {
    payment_id: crypto.randomBytes(8).toString('hex'),
    customer_id: customerId,
    recipient_address: recipientAddress,
    amount,
    status: 'authorized',
    created_at: new Date().toISOString(),
  };
  psd2Payments.push(payment);
  logCompliance('PSD2', `Inisiasi pembayaran ${amount} PI`, customerId);
  return res.status(201).json({ message: 'Pembayaran PSD2 terotorisasi.', payment });
});

// 6. AegisPi Scalability & Cache Gateway (blockchain_integration/pi_network/AegisPi/)
app.get('/performance-metrics', (_req, res) => {
  const mem = process.memoryUsage();
  return res.json({
    replicas: aegisState.replicas,
    min_replicas: aegisState.minReplicas,
    max_replicas: aegisState.maxReplicas,
    last_scaled_at: aegisState.lastScaledAt,
    uptime_seconds: Math.floor(process.uptime()),
    memory_rss_mb: Number((mem.rss / (1024 * 1024)).toFixed(2)),
    memory_heap_used_mb: Number((mem.heapUsed / (1024 * 1024)).toFixed(2)),
    cache_entries: aegisCache.size,
    node_version: process.version,
  });
});

app.post('/scale-up', (_req, res) => {
  if (aegisState.replicas < aegisState.maxReplicas) {
    aegisState.replicas += 1;
    aegisState.lastScaledAt = new Date().toISOString();
  }
  return res.json({ message: 'Skala cluster ditingkatkan.', replicas: aegisState.replicas });
});

app.post('/scale-down', (_req, res) => {
  if (aegisState.replicas > aegisState.minReplicas) {
    aegisState.replicas -= 1;
    aegisState.lastScaledAt = new Date().toISOString();
  }
  return res.json({ message: 'Skala cluster diturunkan.', replicas: aegisState.replicas });
});

app.get('/api/cache', (_req, res) => {
  return res.json(
    Array.from(aegisCache.entries()).map(([key, entry]) => ({
      key,
      value: entry.value,
      updated_at: entry.updated_at,
    }))
  );
});

app.post('/cache-data', (req, res) => {
  const key = String(req.body?.key || '').trim();
  if (!key) return res.status(400).json({ error: 'Kunci cache wajib diisi.' });
  aegisCache.set(key, {
    value: req.body?.value ?? null,
    updated_at: new Date().toISOString(),
  });
  return res.status(201).json({ message: `Data disimpan pada cache kunci "${key}".`, key });
});

app.post('/invalidate-cache', (req, res) => {
  const key = String(req.body?.key || '').trim();
  if (key) {
    const removed = aegisCache.delete(key);
    return res.json({ message: removed ? `Cache "${key}" dihapus.` : `Kunci "${key}" tidak ditemukan.` });
  }
  aegisCache.clear();
  return res.json({ message: 'Seluruh entri cache dibersihkan.' });
});

app.post('/api/blockchain/sync', (_req, res) => {
  return res.json({
    message: 'Sinkronisasi blok selesai di seluruh validator kuorum.',
    block_height: blocks.length,
    synced_nodes: nodes.size,
  });
});

// ---------------------------------------------------------------------------
// Upgrade Suite: Governance DAO, Impact Investing, Multi-Asset Swap,
// Cross-Chain Bridge, DID Registry (Ed25519), RBAC & Atomic JSON Persistence
// ---------------------------------------------------------------------------
let nextProposalId = 1;
let nextStakeId = 1;
let nextSwapId = 1;
let nextBridgeId = 1;
let nextDidId = 1;
let nextRuleId = 1;
let nextVaultId = 1;
let nextMsigPropId = 1;
let nextPolicyId = 1;
let nextAuditId = 1;
let nextRoyaltyId = 1;
let nextDistId = 1;
let nextEventId = 1;
let nextWebhookId = 1;
let nextDecreeId = 1;
let nextVestingId = 1;
let nextBatchId = 1;
let nextInvoiceId = 1;
let nextContactId = 1;

const FOUNDER_NAME = 'KOSASIH';
const FOUNDER_EMAIL = 'kosasihg88@gmail.com';
const FOUNDER_NETWORK = 'Pi Mainnet';
const FOUNDER_SEED_LABEL = 'pinexus-founder-kosasih-kosasihg88@gmail.com-ed25519-v1';
const founderProfile = {
  name: FOUNDER_NAME,
  email: FOUNDER_EMAIL,
  role: 'Founder & Lead Architect',
  network: FOUNDER_NETWORK,
  wallet_address: generateStellarAddress(FOUNDER_SEED_LABEL),
  account_id: null,
  did_id: null,
  genesis_tx_hash: null,
  genesis_allocation_pi: 250000,
  verified: true,
  linked_user_id: null,
  established_at: null,
};

const proposals = [];
const automationRules = [];
const multisigVaults = [];
const multisigProposals = [];
const oracleFeeds = [];
const insurancePolicies = [];
const auditHistory = [];
const royaltyContracts = [];
const royaltyDistributions = [];
const ammPools = [];
const networkEvents = [];
const webhookSubscriptions = [];
const webhookDeliveries = [];
const founderDecrees = [];
const vestingSchedules = [];
const batchPayouts = [];
const invoices = [];
const contacts = [];
const impactPools = [
  {
    id: 'pool-green-node',
    name: 'Energi Hijau Validator',
    category: 'Energi Terbarukan',
    apy_bps: 720,
    total_staked: 1850,
    description: 'Pendanaan panel surya dan pendinginan efisien untuk node validator regional.',
  },
  {
    id: 'pool-quantum-crypto',
    name: 'Riset Kriptografi Kuantum',
    category: 'Keamanan Jaringan',
    apy_bps: 940,
    total_staked: 3200,
    description: 'Hibah pengujian algoritma tanda tangan pasca-kuantum dan audit StrKey.',
  },
  {
    id: 'pool-orbit-liquidity',
    name: 'Likuiditas Lintas-Orbit',
    category: 'Interoperabilitas',
    apy_bps: 580,
    total_staked: 4120,
    description: 'Cadangan penyelesaian bridge antar jaringan Stellar, Pi, dan Ethereum L2.',
  },
];
const impactStakes = [];
const swapHistory = [];
const bridgeTransfers = [];
const didIdentities = [];

const RBAC_PERMISSIONS = {
  founder: [
    'transfer',
    'approve_loan',
    'mine_block',
    'manage_compliance',
    'scale_cluster',
    'governance_execute',
    'manage_rbac',
    'issue_decree',
    'manage_vesting',
  ],
  admin: [
    'transfer',
    'approve_loan',
    'mine_block',
    'manage_compliance',
    'scale_cluster',
    'governance_execute',
    'manage_rbac',
  ],
  validator: ['transfer', 'mine_block', 'governance_execute'],
  auditor: ['manage_compliance'],
  member: ['transfer'],
};
const rbacAssignments = new Map(); // address -> role

function issueDidRecord(label, role = 'member') {
  const { publicKey, privateKey } = crypto.generateKeyPairSync('ed25519');
  const spkiDer = publicKey.export({ type: 'spki', format: 'der' });
  const spkiPem = publicKey.export({ type: 'spki', format: 'pem' }).toString();
  const rawKey = spkiDer.subarray(spkiDer.length - 32);
  const stellarAddress = encodeStellarPublicKey(rawKey);
  const did = `did:stellar:${stellarAddress}`;
  const issuedAt = new Date().toISOString();
  const claim = JSON.stringify({ did, label, role, issued_at: issuedAt });
  const signatureHex = crypto.sign(null, Buffer.from(claim, 'utf8'), privateKey).toString('hex');

  const record = {
    id: nextDidId++,
    did,
    label,
    role: RBAC_PERMISSIONS[role] ? role : 'member',
    stellar_address: stellarAddress,
    public_key_spki_pem: spkiPem,
    claim_payload: claim,
    signature_hex: signatureHex,
    status: 'active',
    issued_at: issuedAt,
  };
  didIdentities.push(record);
  rbacAssignments.set(stellarAddress, record.role);
  return record;
}

function ensureFounderWalletSeeded() {
  const seedList = Array.from(accountsById.values());
  const treasury = seedList[0];
  const founderAddr = founderProfile.wallet_address || generateStellarAddress(FOUNDER_SEED_LABEL);
  founderProfile.wallet_address = founderAddr;

  let founderAcc = accountsByAddress.get(founderAddr);
  if (!founderAcc) {
    const ts = new Date().toISOString();
    founderAcc = {
      id: nextAccountId++,
      user_id: founderProfile.linked_user_id || null,
      user_identity: 'founder-kosasih',
      username: 'kosasih_founder',
      owner_name: FOUNDER_NAME,
      owner_email: FOUNDER_EMAIL,
      account_type: 'founder',
      is_founder: true,
      address: founderAddr,
      wallet_address: founderAddr,
      address_format: 'stellar-scp-ed25519',
      network: FOUNDER_NETWORK,
      balance: founderProfile.genesis_allocation_pi,
      balances: { PI: founderProfile.genesis_allocation_pi, USD: 0, ETH: 0 },
      currency_id: 1,
      created_at: ts,
    };
    accountsByAddress.set(founderAddr, founderAcc);
    accountsById.set(founderAcc.id, founderAcc);
    founderProfile.account_id = founderAcc.id;
    founderProfile.established_at = ts;

    if (treasury) {
      const fTx = {
        id: nextTxId++,
        sender_id: treasury.id,
        sender_address: treasury.address,
        receiver_id: founderAcc.id,
        receiver_address: founderAcc.address,
        amount: founderProfile.genesis_allocation_pi,
        currency_id: 1,
        currency: 'PI',
        memo: `Alokasi Genesis 100% Pi Mainnet — ${FOUNDER_NAME} (${FOUNDER_EMAIL})`,
        status: 'confirmed',
        timestamp: ts,
        tx_hash: sha256(`founder-genesis:${founderAddr}:${FOUNDER_EMAIL}:${ts}`),
      };
      transactions.push(fTx);
      createBlock([fTx]);
      founderProfile.genesis_tx_hash = fTx.tx_hash;
    }
  } else {
    founderAcc.owner_name = FOUNDER_NAME;
    founderAcc.owner_email = FOUNDER_EMAIL;
    founderAcc.account_type = 'founder';
    founderAcc.is_founder = true;
    founderAcc.network = FOUNDER_NETWORK;
    ensureAssetBalances(founderAcc);
    if (founderAcc.balances.USD === 15000 && founderAcc.balances.ETH === 25) {
      founderAcc.balances.USD = 0;
      founderAcc.balances.ETH = 0;
    }
    founderProfile.network = FOUNDER_NETWORK;
    founderProfile.account_id = founderAcc.id;
    if (!founderProfile.established_at) founderProfile.established_at = founderAcc.created_at;
  }

  rbacAssignments.set(founderAddr, 'founder');

  const existingDid = didIdentities.find((d) => d.label.includes('KOSASIH') || d.stellar_address === founderAddr);
  if (!existingDid) {
    const issuedAt = new Date().toISOString();
    const did = `did:stellar:${founderAddr}`;
    const claim = JSON.stringify({
      did,
      label: `${FOUNDER_NAME} — Founder & Lead Architect`,
      email: FOUNDER_EMAIL,
      role: 'founder',
      issued_at: issuedAt,
    });
    const record = {
      id: nextDidId++,
      did,
      label: `${FOUNDER_NAME} — Founder & Lead Architect`,
      email: FOUNDER_EMAIL,
      role: 'founder',
      stellar_address: founderAddr,
      public_key_spki_pem: null,
      claim_payload: claim,
      signature_hex: sha256(`did-genesis-seal:${claim}`),
      status: 'active',
      issued_at: issuedAt,
    };
    didIdentities.unshift(record);
    founderProfile.did_id = record.did;
  } else {
    founderProfile.did_id = existingDid.did;
  }

  return founderAcc;
}

function seedUpgradeData() {
  const seedList = Array.from(accountsById.values());
  const treasury = seedList[0];
  const member = seedList[1];
  const meridian = seedList[2];
  const founderAcc = ensureFounderWalletSeeded();

  if (proposals.length === 0 && member && meridian) {
    proposals.push({
      id: nextProposalId++,
      title: 'Penyesuaian Ambang Kuorum Node Asia-Pasifik',
      category: 'Konsensus',
      description: 'Menambah slot validator cadangan di wilayah ap-southeast-1 untuk latensi lebih rendah.',
      proposer_address: meridian.address,
      quorum_required: 2000,
      votes_for: 4820.25,
      votes_against: 0,
      voters: { [meridian.address]: { support: true, weight: 4820.25 } },
      status: 'active',
      created_at: new Date().toISOString(),
    });
    proposals.push({
      id: nextProposalId++,
      title: 'Alokasi Hibah Audit Keamanan StrKey v2',
      category: 'Keamanan',
      description: 'Mengalokasikan 500 PI dari kas untuk tinjauan formal implementasi CRC16-XModem dan Ed25519.',
      proposer_address: member.address,
      quorum_required: 1000,
      votes_for: 1250.5,
      votes_against: 0,
      voters: { [member.address]: { support: true, weight: 1250.5 } },
      status: 'active',
      created_at: new Date().toISOString(),
    });
  }

  if (impactStakes.length === 0 && member) {
    impactStakes.push({
      id: nextStakeId++,
      pool_id: 'pool-green-node',
      pool_name: 'Energi Hijau Validator',
      staker_address: member.address,
      amount: 250,
      apy_bps: 720,
      status: 'active',
      staked_at: new Date(Date.now() - 10 * 24 * 60 * 60 * 1000).toISOString(),
    });
  }

  if (bridgeTransfers.length === 0 && meridian) {
    const ts = new Date().toISOString();
    bridgeTransfers.push({
      id: nextBridgeId++,
      sender_address: meridian.address,
      destination_chain: 'Stellar Mainnet',
      destination_address: generateStellarAddress('stellar-mainnet-target-seed'),
      amount: 320,
      fee: 0.96,
      net_amount: 319.04,
      proof_hash: sha256(`bridge:seed:${meridian.address}:320:${ts}`),
      merkle_root: sha256(`merkle:bridge:seed:${ts}`),
      status: 'relayed',
      created_at: ts,
    });
  }

  if (didIdentities.length === 0) {
    issueDidRecord('Pi Nexus Core Admin', 'admin');
    issueDidRecord('Quantum Compliance Officer', 'auditor');
  }

  if (treasury && !rbacAssignments.has(treasury.address)) rbacAssignments.set(treasury.address, 'admin');
  if (meridian && !rbacAssignments.has(meridian.address)) rbacAssignments.set(meridian.address, 'validator');
  if (member && !rbacAssignments.has(member.address)) rbacAssignments.set(member.address, 'member');

  if (automationRules.length === 0 && meridian && member) {
    automationRules.push({
      id: nextRuleId++,
      name: 'Auto-Sweep Likuiditas Meridian',
      type: 'auto_sweep',
      source_address: meridian.address,
      target_address: member.address,
      amount: 25,
      threshold: 2500,
      interval_label: 'Saat saldo > 2.500 PI',
      active: true,
      executions: 0,
      last_run_at: null,
      created_at: new Date().toISOString(),
    });
    automationRules.push({
      id: nextRuleId++,
      name: 'Langganan Riset Kuantum Mingguan',
      type: 'subscription',
      source_address: treasury.address,
      target_address: member.address,
      amount: 15,
      threshold: 0,
      interval_label: 'Setiap 7 hari',
      active: true,
      executions: 0,
      last_run_at: null,
      created_at: new Date().toISOString(),
    });
  }

  if (multisigVaults.length === 0 && treasury && meridian && member) {
    const vaultAddr = generateStellarAddress('pinexus-multisig-treasury-vault-1');
    multisigVaults.push({
      id: nextVaultId++,
      name: 'Kas Federasi Inti (2-of-3)',
      address: vaultAddr,
      threshold: 2,
      signers: [treasury.address, meridian.address, member.address],
      balance: 1200,
      created_at: new Date().toISOString(),
    });
    multisigProposals.push({
      id: nextMsigPropId++,
      vault_id: 1,
      vault_name: 'Kas Federasi Inti (2-of-3)',
      destination_address: member.address,
      amount: 150,
      memo: 'Hibah pengujian node kuorum ap-southeast',
      proposer_address: treasury.address,
      approvals: [treasury.address],
      status: 'pending',
      created_at: new Date().toISOString(),
    });
  }

  if (oracleFeeds.length === 0) {
    const now = Date.now();
    const mkFeed = (pair, base, unit) => ({
      pair,
      unit,
      reporters: [
        { node: 'Node Meridian', price: Number((base * 0.999).toFixed(4)), updated_at: new Date(now).toISOString() },
        { node: 'Node Aegis', price: Number(base.toFixed(4)), updated_at: new Date(now).toISOString() },
        { node: 'Node Vanguard', price: Number((base * 1.002).toFixed(4)), updated_at: new Date(now).toISOString() },
      ],
      median_price: Number(base.toFixed(4)),
      change_pct: 0,
      history: [
        Number((base * 0.985).toFixed(4)),
        Number((base * 0.992).toFixed(4)),
        Number((base * 0.996).toFixed(4)),
        Number((base * 1.004).toFixed(4)),
        Number((base * 0.998).toFixed(4)),
        Number(base.toFixed(4)),
      ],
      updated_at: new Date(now).toISOString(),
    });
    oracleFeeds.push(
      mkFeed('PI/USD', 31.41, 'USD'),
      mkFeed('ETH/USD', 3141.5, 'USD'),
      mkFeed('BTC/USD', 92450, 'USD'),
      mkFeed('SOL/USD', 184.2, 'USD')
    );
  }

  if (insurancePolicies.length === 0 && member) {
    insurancePolicies.push({
      id: nextPolicyId++,
      name: 'Perlindungan Depeg PI/USD',
      holder_address: member.address,
      pair: 'PI/USD',
      condition: 'below',
      trigger_price: 28.0,
      premium: 15,
      payout: 300,
      status: 'active',
      created_at: new Date().toISOString(),
    });
  }

  if (royaltyContracts.length === 0 && treasury && meridian && member) {
    royaltyContracts.push({
      id: nextRoyaltyId++,
      name: 'Distribusi Biaya Protokol Pi Nexus',
      recipients: [
        { address: treasury.address, label: 'pinexus-treasury', share_pct: 40 },
        { address: founderAcc.address, label: 'KOSASIH (Founder)', share_pct: 30 },
        { address: meridian.address, label: 'meridian-desk', share_pct: 20 },
        { address: member.address, label: 'quantum-member', share_pct: 10 },
      ],
      total_distributed: 0,
      created_at: new Date().toISOString(),
    });
  }

  if (ammPools.length === 0) {
    ammPools.push(
      {
        id: 'amm-pi-usd',
        pair: 'PI/USD',
        base_asset: 'PI',
        quote_asset: 'USD',
        reserve_base: 10000,
        reserve_quote: 314100,
        fee_bps: 30,
        total_lp_shares: 56044.62,
        volume_base: 0,
        swaps_count: 0,
        created_at: new Date().toISOString(),
      },
      {
        id: 'amm-pi-eth',
        pair: 'PI/ETH',
        base_asset: 'PI',
        quote_asset: 'ETH',
        reserve_base: 12000,
        reserve_quote: 120,
        fee_bps: 30,
        total_lp_shares: 1200,
        volume_base: 0,
        swaps_count: 0,
        created_at: new Date().toISOString(),
      }
    );
  }

  if (networkEvents.length === 0) {
    const now = Date.now();
    networkEvents.push(
      {
        id: nextEventId++,
        severity: 'info',
        category: 'Konsensus',
        title: 'Jaringan Federasi SCP Siap',
        detail: `${nodes.size} node validator aktif memantau kuorum StrKey Ed25519.`,
        read: false,
        timestamp: new Date(now - 240000).toISOString(),
      },
      {
        id: nextEventId++,
        severity: 'info',
        category: 'Likuiditas',
        title: 'Pool AMM Constant-Product Diinisialisasi',
        detail: 'Likuiditas awal PI/USD (10.000 PI) dan PI/ETH (12.000 PI) tersedia untuk swap.',
        read: false,
        timestamp: new Date(now - 120000).toISOString(),
      },
      {
        id: nextEventId++,
        severity: 'warning',
        category: 'Keamanan',
        title: 'SMTP Pemulihan Sandi Mode Pratinjau',
        detail: 'Tambahkan SMTP_HOST dan SMTP_USER di environment server untuk pengiriman email produksi.',
        read: false,
        timestamp: new Date(now - 30000).toISOString(),
      }
    );
  }

  if (founderDecrees.length === 0) {
    const ts = new Date().toISOString();
    const content = `Dompet Founder resmi Pi Nexus Autonomous Banking Network ditetapkan atas nama ${FOUNDER_NAME} (${FOUNDER_EMAIL}) pada alamat SCP ${founderAcc.address}.`;
    founderDecrees.push({
      id: nextDecreeId++,
      code: 'GEN-001',
      title: 'Penetapan Dompet Genesis Founder',
      content,
      issued_by: FOUNDER_NAME,
      issuer_email: FOUNDER_EMAIL,
      issuer_address: founderAcc.address,
      seal_hash: sha256(`GEN-001:${founderAcc.address}:${content}:${ts}`),
      created_at: ts,
    });
  }

  if (vestingSchedules.length === 0 && founderAcc && meridian) {
    const dayMs = 86400000;
    const now = Date.now();
    vestingSchedules.push(
      {
        id: nextVestingId++,
        label: 'Vesting Genesis Founder KOSASIH',
        beneficiary_name: FOUNDER_NAME,
        beneficiary_address: founderAcc.address,
        source_address: treasury ? treasury.address : founderAcc.address,
        total_amount: 40000,
        claimed_amount: 0,
        cliff_days: 90,
        duration_days: 360,
        simulated_extra_days: 120,
        start_time: new Date(now - 30 * dayMs).toISOString(),
        created_at: new Date(now).toISOString(),
      },
      {
        id: nextVestingId++,
        label: 'Hibah Validator Meridian Lintas-Orbit',
        beneficiary_name: 'meridian_desk',
        beneficiary_address: meridian.address,
        source_address: treasury ? treasury.address : meridian.address,
        total_amount: 6000,
        claimed_amount: 0,
        cliff_days: 30,
        duration_days: 180,
        simulated_extra_days: 60,
        start_time: new Date(now - 15 * dayMs).toISOString(),
        created_at: new Date(now).toISOString(),
      }
    );
  }

  if (invoices.length === 0 && founderAcc && member) {
    const now = new Date().toISOString();
    invoices.push(
      {
        id: nextInvoiceId++,
        code: 'INV-001',
        recipient_name: `${FOUNDER_NAME} (Founder)`,
        recipient_address: founderAcc.address,
        payer_address: member.address,
        amount: 25,
        asset: 'PI',
        network: FOUNDER_NETWORK,
        memo: 'Lisensi Validator Regional Pi Mainnet',
        payment_uri: `pi://pay?to=${founderAcc.address}&amount=25&memo=INV-001`,
        status: 'open',
        tx_hash: null,
        paid_at: null,
        created_at: now,
      },
      {
        id: nextInvoiceId++,
        code: 'INV-002',
        recipient_name: `${FOUNDER_NAME} (Founder)`,
        recipient_address: founderAcc.address,
        payer_address: meridian ? meridian.address : member.address,
        amount: 120,
        asset: 'PI',
        network: FOUNDER_NETWORK,
        memo: 'Audit Infrastruktur Kuorum SCP',
        payment_uri: `pi://pay?to=${founderAcc.address}&amount=120&memo=INV-002`,
        status: 'paid',
        tx_hash: sha256(`inv-seed:${founderAcc.address}:120:${now}`),
        paid_at: now,
        created_at: now,
      }
    );
  }

  if (contacts.length === 0 && founderAcc && meridian && member) {
    const now = new Date().toISOString();
    contacts.push(
      {
        id: nextContactId++,
        label: 'KOSASIH (Founder)',
        address: founderAcc.address,
        category: 'Founder',
        note: 'Dompet resmi 100% Pi Mainnet — kosasihg88@gmail.com',
        created_at: now,
      },
      {
        id: nextContactId++,
        label: 'Meridian Desk',
        address: meridian.address,
        category: 'Validator',
        note: 'Node validator & meja likuiditas lintas-orbit',
        created_at: now,
      },
      {
        id: nextContactId++,
        label: 'Quantum Member',
        address: member.address,
        category: 'Mitra',
        note: 'Rekening observatorium riset & staking hijau',
        created_at: now,
      }
    );
  }
}

// Atomic JSON Snapshot Persistence
const SNAPSHOT_DIR = path.join(__dirname, 'data');
const SNAPSHOT_PATH = path.join(SNAPSHOT_DIR, 'pinexus-state.json');
const persistenceMeta = {
  path: 'data/pinexus-state.json',
  enabled: true,
  last_saved_at: null,
  size_bytes: 0,
  save_count: 0,
  restored_from_disk: false,
};
let saveTimer = null;

function serializeState() {
  return {
    version: 2,
    saved_at: new Date().toISOString(),
    counters: {
      nextUserId,
      nextAccountId,
      nextTxId,
      nextLoanId,
      nextEscrowId,
      nextGoalId,
      nextProposalId,
      nextStakeId,
      nextSwapId,
      nextBridgeId,
      nextDidId,
      nextRuleId,
      nextVaultId,
      nextMsigPropId,
      nextPolicyId,
      nextAuditId,
      nextRoyaltyId,
      nextDistId,
      nextEventId,
      nextWebhookId,
      nextDecreeId,
      nextVestingId,
      nextBatchId,
      nextInvoiceId,
      nextContactId,
    },
    founderProfile,
    users: Array.from(users.entries()),
    accounts: Array.from(accountsById.entries()),
    transactions,
    nodes: Array.from(nodes.entries()),
    blocks,
    loans,
    escrows,
    financialGoals,
    complianceAuditLog,
    gdprConsents: Array.from(gdprConsents.entries()),
    gdprUserData: Array.from(gdprUserData.entries()),
    psd2Tokens: Array.from(psd2Tokens.entries()),
    psd2Payments,
    aegisCache: Array.from(aegisCache.entries()),
    aegisState,
    proposals,
    impactPools,
    impactStakes,
    swapHistory,
    bridgeTransfers,
    didIdentities,
    rbacAssignments: Array.from(rbacAssignments.entries()),
    automationRules,
    multisigVaults,
    multisigProposals,
    oracleFeeds,
    insurancePolicies,
    auditHistory,
    royaltyContracts,
    royaltyDistributions,
    ammPools,
    networkEvents,
    webhookSubscriptions,
    webhookDeliveries,
    founderDecrees,
    vestingSchedules,
    batchPayouts,
    invoices,
    contacts,
  };
}

function saveSnapshotNow() {
  try {
    fs.mkdirSync(SNAPSHOT_DIR, { recursive: true });
    const raw = JSON.stringify(serializeState());
    const tmp = `${SNAPSHOT_PATH}.tmp`;
    fs.writeFileSync(tmp, raw, 'utf8');
    fs.renameSync(tmp, SNAPSHOT_PATH);
    persistenceMeta.last_saved_at = new Date().toISOString();
    persistenceMeta.size_bytes = Buffer.byteLength(raw, 'utf8');
    persistenceMeta.save_count += 1;
    return true;
  } catch (err) {
    console.error('[snapshot save error]', err.message);
    return false;
  }
}

function scheduleSnapshotSave() {
  if (saveTimer) clearTimeout(saveTimer);
  saveTimer = setTimeout(() => {
    saveTimer = null;
    saveSnapshotNow();
  }, 120);
}

function loadSnapshotIfExists() {
  try {
    if (!fs.existsSync(SNAPSHOT_PATH)) return false;
    const raw = fs.readFileSync(SNAPSHOT_PATH, 'utf8');
    const data = JSON.parse(raw);
    if (!data || !Array.isArray(data.accounts) || data.accounts.length === 0) return false;

    const c = data.counters || {};
    if (c.nextUserId) nextUserId = c.nextUserId;
    if (c.nextAccountId) nextAccountId = c.nextAccountId;
    if (c.nextTxId) nextTxId = c.nextTxId;
    if (c.nextLoanId) nextLoanId = c.nextLoanId;
    if (c.nextEscrowId) nextEscrowId = c.nextEscrowId;
    if (c.nextGoalId) nextGoalId = c.nextGoalId;
    if (c.nextProposalId) nextProposalId = c.nextProposalId;
    if (c.nextStakeId) nextStakeId = c.nextStakeId;
    if (c.nextSwapId) nextSwapId = c.nextSwapId;
    if (c.nextBridgeId) nextBridgeId = c.nextBridgeId;
    if (c.nextDidId) nextDidId = c.nextDidId;
    if (c.nextRuleId) nextRuleId = c.nextRuleId;
    if (c.nextVaultId) nextVaultId = c.nextVaultId;
    if (c.nextMsigPropId) nextMsigPropId = c.nextMsigPropId;
    if (c.nextPolicyId) nextPolicyId = c.nextPolicyId;
    if (c.nextAuditId) nextAuditId = c.nextAuditId;
    if (c.nextRoyaltyId) nextRoyaltyId = c.nextRoyaltyId;
    if (c.nextDistId) nextDistId = c.nextDistId;
    if (c.nextEventId) nextEventId = c.nextEventId;
    if (c.nextWebhookId) nextWebhookId = c.nextWebhookId;
    if (c.nextDecreeId) nextDecreeId = c.nextDecreeId;
    if (c.nextVestingId) nextVestingId = c.nextVestingId;
    if (c.nextBatchId) nextBatchId = c.nextBatchId;
    if (c.nextInvoiceId) nextInvoiceId = c.nextInvoiceId;
    if (c.nextContactId) nextContactId = c.nextContactId;
    if (data.founderProfile && typeof data.founderProfile === 'object') {
      Object.assign(founderProfile, data.founderProfile, {
        name: FOUNDER_NAME,
        email: FOUNDER_EMAIL,
        network: FOUNDER_NETWORK,
      });
    }

    users.clear();
    usersByEmail.clear();
    usersByUsername.clear();
    for (const [id, user] of data.users || []) {
      users.set(id, user);
      if (user.email) usersByEmail.set(user.email, id);
      if (user.username) usersByUsername.set(user.username.toLowerCase(), id);
    }

    accountsById.clear();
    accountsByAddress.clear();
    for (const [id, acc] of data.accounts || []) {
      ensureAssetBalances(acc);
      accountsById.set(id, acc);
      accountsByAddress.set(acc.address, acc);
    }

    const replaceArr = (target, src) => {
      if (Array.isArray(src)) {
        target.length = 0;
        target.push(...src);
      }
    };
    const replaceMap = (target, src) => {
      if (Array.isArray(src)) {
        target.clear();
        for (const [k, v] of src) target.set(k, v);
      }
    };

    replaceArr(transactions, data.transactions);
    replaceMap(nodes, data.nodes);
    replaceArr(blocks, data.blocks);
    replaceArr(loans, data.loans);
    replaceArr(escrows, data.escrows);
    replaceArr(financialGoals, data.financialGoals);
    replaceArr(complianceAuditLog, data.complianceAuditLog);
    replaceMap(gdprConsents, data.gdprConsents);
    replaceMap(gdprUserData, data.gdprUserData);
    replaceMap(psd2Tokens, data.psd2Tokens);
    replaceArr(psd2Payments, data.psd2Payments);
    replaceMap(aegisCache, data.aegisCache);
    if (data.aegisState) Object.assign(aegisState, data.aegisState);
    replaceArr(proposals, data.proposals);
    if (Array.isArray(data.impactPools) && data.impactPools.length > 0) {
      replaceArr(impactPools, data.impactPools);
    }
    replaceArr(impactStakes, data.impactStakes);
    replaceArr(swapHistory, data.swapHistory);
    replaceArr(bridgeTransfers, data.bridgeTransfers);
    replaceArr(didIdentities, data.didIdentities);
    replaceMap(rbacAssignments, data.rbacAssignments);
    replaceArr(automationRules, data.automationRules);
    replaceArr(multisigVaults, data.multisigVaults);
    replaceArr(multisigProposals, data.multisigProposals);
    replaceArr(oracleFeeds, data.oracleFeeds);
    replaceArr(insurancePolicies, data.insurancePolicies);
    replaceArr(auditHistory, data.auditHistory);
    replaceArr(royaltyContracts, data.royaltyContracts);
    replaceArr(royaltyDistributions, data.royaltyDistributions);
    replaceArr(ammPools, data.ammPools);
    replaceArr(networkEvents, data.networkEvents);
    replaceArr(webhookSubscriptions, data.webhookSubscriptions);
    replaceArr(webhookDeliveries, data.webhookDeliveries);
    replaceArr(founderDecrees, data.founderDecrees);
    replaceArr(vestingSchedules, data.vestingSchedules);
    replaceArr(batchPayouts, data.batchPayouts);
    replaceArr(invoices, data.invoices);
    replaceArr(contacts, data.contacts);

    persistenceMeta.restored_from_disk = true;
    persistenceMeta.last_saved_at = data.saved_at || new Date().toISOString();
    persistenceMeta.size_bytes = Buffer.byteLength(raw, 'utf8');
    return true;
  } catch (err) {
    console.error('[snapshot load error]', err.message);
    return false;
  }
}

const didRestore = loadSnapshotIfExists();
if (!didRestore) {
  seedUpgradeData();
  saveSnapshotNow();
} else if (
  proposals.length === 0 ||
  didIdentities.length === 0 ||
  automationRules.length === 0 ||
  multisigVaults.length === 0 ||
  oracleFeeds.length === 0 ||
  royaltyContracts.length === 0 ||
  ammPools.length === 0 ||
  networkEvents.length === 0 ||
  !accountsByAddress.has(founderProfile.wallet_address) ||
  founderDecrees.length === 0 ||
  vestingSchedules.length === 0 ||
  invoices.length === 0 ||
  contacts.length === 0
) {
  seedUpgradeData();
  saveSnapshotNow();
}

// 7. Governance DAO (governance.py & voting_contract.sol)
app.get('/api/governance/proposals', (_req, res) => {
  return res.json([...proposals].reverse());
});

app.post('/api/governance/proposals', (req, res) => {
  const title = String(req.body?.title || '').trim();
  const category = String(req.body?.category || 'Protokol').trim();
  const description = String(req.body?.description || '').trim();
  const proposerAddress = String(req.body?.proposer_address || '').trim();
  const quorumRequired = Number(req.body?.quorum_required) || 1000;

  if (!title || !description) {
    return res.status(400).json({ error: 'Judul dan deskripsi proposal wajib diisi.' });
  }
  if (!isValidStellarAddress(proposerAddress) || !accountsByAddress.has(proposerAddress)) {
    return res.status(400).json({ error: 'Alamat pengusul harus akun Stellar SCP terdaftar.' });
  }
  if (!Number.isFinite(quorumRequired) || quorumRequired <= 0) {
    return res.status(400).json({ error: 'Ambang kuorum harus lebih dari 0 PI.' });
  }

  const proposal = {
    id: nextProposalId++,
    title,
    category,
    description,
    proposer_address: proposerAddress,
    quorum_required: quorumRequired,
    votes_for: 0,
    votes_against: 0,
    voters: {},
    status: 'active',
    created_at: new Date().toISOString(),
  };
  proposals.push(proposal);
  return res.status(201).json(proposal);
});

app.post('/api/governance/proposals/:id/vote', (req, res) => {
  const id = Number(req.params.id);
  const proposal = proposals.find((p) => p.id === id);
  if (!proposal) return res.status(404).json({ error: 'Proposal tidak ditemukan.' });
  if (proposal.status !== 'active') {
    return res.status(400).json({ error: `Proposal sudah berstatus ${proposal.status}.` });
  }

  const voterAddress = String(req.body?.voter_address || '').trim();
  const support = Boolean(req.body?.support);
  const acc = accountsByAddress.get(voterAddress);
  if (!acc) return res.status(404).json({ error: 'Akun pemilih tidak ditemukan.' });
  if (proposal.voters[voterAddress]) {
    return res.status(409).json({ error: 'Akun ini sudah memberikan suara pada proposal tersebut.' });
  }

  const weight = Math.max(1, Number(acc.balance.toFixed(2)));
  proposal.voters[voterAddress] = { support, weight };
  if (support) proposal.votes_for = Number((proposal.votes_for + weight).toFixed(2));
  else proposal.votes_against = Number((proposal.votes_against + weight).toFixed(2));

  return res.json({
    message: `Suara ${support ? 'Setuju' : 'Tolak'} tercatat dengan bobot ${weight} PI.`,
    proposal,
  });
});

app.post('/api/governance/proposals/:id/execute', (req, res) => {
  const id = Number(req.params.id);
  const proposal = proposals.find((p) => p.id === id);
  if (!proposal) return res.status(404).json({ error: 'Proposal tidak ditemukan.' });
  if (proposal.status !== 'active') {
    return res.status(400).json({ error: 'Proposal sudah diselesaikan sebelumnya.' });
  }

  const totalVotes = proposal.votes_for + proposal.votes_against;
  if (totalVotes < proposal.quorum_required) {
    return res.status(400).json({
      error: `Kuorum belum tercapai (${totalVotes.toFixed(2)} / ${proposal.quorum_required} PI).`,
    });
  }

  proposal.status = proposal.votes_for > proposal.votes_against ? 'executed' : 'rejected';
  proposal.resolved_at = new Date().toISOString();
  logCompliance('DAO', `Proposal #${proposal.id} ${proposal.status}`, proposal.title);
  return res.json({
    message:
      proposal.status === 'executed'
        ? `Proposal #${proposal.id} lolos kuorum dan dieksekusi.`
        : `Proposal #${proposal.id} ditolak mayoritas suara.`,
    proposal,
  });
});

// 8. Impact Investing Vaults (ImpactInvestingContract.sol)
app.get('/api/impact/pools', (_req, res) => {
  return res.json({
    pools: impactPools,
    stakes: [...impactStakes].reverse(),
  });
});

app.post('/api/impact/stake', (req, res) => {
  const poolId = String(req.body?.pool_id || '').trim();
  const stakerAddress = String(req.body?.staker_address || '').trim();
  const amount = Number(req.body?.amount);

  const pool = impactPools.find((p) => p.id === poolId);
  if (!pool) return res.status(404).json({ error: 'Pool dampak tidak ditemukan.' });
  const acc = accountsByAddress.get(stakerAddress);
  if (!acc) return res.status(404).json({ error: 'Akun Stellar SCP tidak ditemukan.' });
  if (!Number.isFinite(amount) || amount <= 0) {
    return res.status(400).json({ error: 'Nominal staking harus lebih dari 0.' });
  }
  if (acc.balance < amount) {
    return res.status(400).json({ error: 'Saldo PI tidak mencukupi.' });
  }

  acc.balance -= amount;
  ensureAssetBalances(acc);
  pool.total_staked = Number((pool.total_staked + amount).toFixed(4));

  const stake = {
    id: nextStakeId++,
    pool_id: pool.id,
    pool_name: pool.name,
    staker_address: acc.address,
    amount,
    apy_bps: pool.apy_bps,
    status: 'active',
    staked_at: new Date().toISOString(),
  };
  impactStakes.push(stake);

  const ts = stake.staked_at;
  transactions.push({
    id: nextTxId++,
    sender_id: acc.id,
    sender_address: acc.address,
    receiver_id: null,
    receiver_address: `IMPACT_${pool.id.toUpperCase()}`,
    amount,
    currency_id: 1,
    currency: 'PI',
    memo: `Staking Impact Vault: ${pool.name}`,
    status: 'pending',
    timestamp: ts,
    tx_hash: sha256(`stake:${stake.id}:${acc.address}:${pool.id}:${amount}:${ts}`),
  });

  return res.status(201).json({ message: `Staking ${amount} PI ke ${pool.name} berhasil.`, stake });
});

app.post('/api/impact/redeem', (req, res) => {
  const stakeId = Number(req.body?.stake_id);
  const stake = impactStakes.find((s) => s.id === stakeId);
  if (!stake) return res.status(404).json({ error: 'Posisi staking tidak ditemukan.' });
  if (stake.status !== 'active') {
    return res.status(400).json({ error: 'Posisi staking sudah dicairkan.' });
  }
  const acc = accountsByAddress.get(stake.staker_address);
  if (!acc) return res.status(404).json({ error: 'Akun pemilik tidak ditemukan.' });

  const days = Math.max(1, (Date.now() - new Date(stake.staked_at).getTime()) / (1000 * 60 * 60 * 24));
  const yieldAmount = Number((stake.amount * (stake.apy_bps / 10000) * (days / 365)).toFixed(4));
  const totalReturn = Number((stake.amount + yieldAmount).toFixed(4));

  acc.balance += totalReturn;
  ensureAssetBalances(acc);
  const pool = impactPools.find((p) => p.id === stake.pool_id);
  if (pool) pool.total_staked = Math.max(0, Number((pool.total_staked - stake.amount).toFixed(4)));

  stake.status = 'redeemed';
  stake.yield_earned = yieldAmount;
  stake.redeemed_at = new Date().toISOString();

  return res.json({
    message: `Dicairkan ${totalReturn} PI (pokok ${stake.amount} + imbal hasil ${yieldAmount} PI).`,
    stake,
  });
});

// 9. Multi-Asset Atomic Swap & Cross-Chain Bridge (token_swap.py & cross_chain_bridge.py)
app.get('/api/accounts/:address/assets', (req, res) => {
  const acc = accountsByAddress.get(String(req.params.address || '').trim());
  if (!acc) return res.status(404).json({ error: 'Akun tidak ditemukan.' });
  return res.json({
    address: acc.address,
    user_identity: acc.user_identity,
    balances: ensureAssetBalances(acc),
  });
});

app.get('/api/swap/history', (_req, res) => {
  return res.json([...swapHistory].reverse());
});

app.post('/api/swap', (req, res) => {
  const address = String(req.body?.address || '').trim();
  const fromAsset = String(req.body?.from_asset || '').toUpperCase();
  const toAsset = String(req.body?.to_asset || '').toUpperCase();
  const amount = Number(req.body?.amount);

  const acc = accountsByAddress.get(address);
  if (!acc) return res.status(404).json({ error: 'Akun Stellar SCP tidak ditemukan.' });
  const fromCur = currencies.find((c) => c.symbol === fromAsset);
  const toCur = currencies.find((c) => c.symbol === toAsset);
  if (!fromCur || !toCur || fromAsset === toAsset) {
    return res.status(400).json({ error: 'Pasangan aset swap tidak valid.' });
  }
  if (!Number.isFinite(amount) || amount <= 0) {
    return res.status(400).json({ error: 'Nominal swap harus lebih dari 0.' });
  }

  ensureAssetBalances(acc);
  const avail = Number(acc.balances[fromAsset] || 0);
  if (avail < amount) {
    return res.status(400).json({ error: `Saldo ${fromAsset} tidak mencukupi (tersedia ${avail}).` });
  }

  const feeRate = 0.0015; // 0.15%
  const fee = amount * feeRate;
  const netInput = amount - fee;
  const piValue = netInput / fromCur.exchange_rate;
  const outputAmount = piValue * toCur.exchange_rate;

  const roundedOut = toAsset === 'ETH' ? Number(outputAmount.toFixed(6)) : Number(outputAmount.toFixed(4));
  acc.balances[fromAsset] = Number((avail - amount).toFixed(fromAsset === 'ETH' ? 6 : 4));
  acc.balances[toAsset] = Number(((acc.balances[toAsset] || 0) + roundedOut).toFixed(toAsset === 'ETH' ? 6 : 4));
  acc.balance = acc.balances.PI;

  const ts = new Date().toISOString();
  const receipt = {
    id: nextSwapId++,
    address: acc.address,
    from_asset: fromAsset,
    to_asset: toAsset,
    amount_in: amount,
    fee: Number(fee.toFixed(6)),
    amount_out: roundedOut,
    receipt_hash: sha256(`swap:${nextSwapId}:${acc.address}:${fromAsset}:${toAsset}:${amount}:${roundedOut}:${ts}`),
    timestamp: ts,
  };
  swapHistory.push(receipt);

  return res.status(201).json({
    message: `Swap ${amount} ${fromAsset} → ${roundedOut} ${toAsset} berhasil (biaya 0,15%).`,
    receipt,
    balances: ensureAssetBalances(acc),
  });
});

app.get('/api/bridge/transfers', (_req, res) => {
  return res.json([...bridgeTransfers].reverse());
});

app.post('/api/bridge/initiate', (req, res) => {
  const senderAddress = String(req.body?.sender_address || '').trim();
  const destinationChain = String(req.body?.destination_chain || '').trim();
  const destinationAddress = String(req.body?.destination_address || '').trim();
  const amount = Number(req.body?.amount);

  const acc = accountsByAddress.get(senderAddress);
  if (!acc) return res.status(404).json({ error: 'Akun pengirim tidak ditemukan.' });
  const allowedChains = ['Stellar Mainnet', 'Pi Network', 'Ethereum L2', 'Cosmos IBC'];
  if (!allowedChains.includes(destinationChain)) {
    return res.status(400).json({ error: 'Jaringan tujuan bridge tidak didukung.' });
  }
  if (!destinationAddress || destinationAddress.length < 8) {
    return res.status(400).json({ error: 'Alamat tujuan lintas-rantai tidak valid.' });
  }
  if (!Number.isFinite(amount) || amount <= 0) {
    return res.status(400).json({ error: 'Nominal bridge harus lebih dari 0.' });
  }
  if (acc.balance < amount) {
    return res.status(400).json({ error: 'Saldo PI tidak mencukupi untuk transfer bridge.' });
  }

  const fee = Number((amount * 0.003).toFixed(4)); // 0.30% relayer fee
  const netAmount = Number((amount - fee).toFixed(4));
  acc.balance -= amount;
  ensureAssetBalances(acc);

  const ts = new Date().toISOString();
  const transfer = {
    id: nextBridgeId++,
    sender_address: acc.address,
    destination_chain: destinationChain,
    destination_address: destinationAddress,
    amount,
    fee,
    net_amount: netAmount,
    proof_hash: sha256(`bridge:${nextBridgeId}:${acc.address}:${destinationChain}:${destinationAddress}:${amount}:${ts}`),
    merkle_root: sha256(`merkle:${nextBridgeId}:${ts}`),
    status: 'pending',
    created_at: ts,
  };
  bridgeTransfers.push(transfer);

  transactions.push({
    id: nextTxId++,
    sender_id: acc.id,
    sender_address: acc.address,
    receiver_id: null,
    receiver_address: `BRIDGE_${destinationChain.replace(/\s+/g, '_').toUpperCase()}`,
    amount,
    currency_id: 1,
    currency: 'PI',
    memo: `Bridge ke ${destinationChain}`,
    status: 'pending',
    timestamp: ts,
    tx_hash: transfer.proof_hash,
  });

  return res.status(201).json({
    message: `Transfer bridge #${transfer.id} menuju ${destinationChain} diinisiasi.`,
    transfer,
  });
});

app.post('/api/bridge/relay/:id', (req, res) => {
  const id = Number(req.params.id);
  const transfer = bridgeTransfers.find((t) => t.id === id);
  if (!transfer) return res.status(404).json({ error: 'Transfer bridge tidak ditemukan.' });
  if (transfer.status === 'pending') {
    transfer.status = 'relayed';
    transfer.relayed_at = new Date().toISOString();
  } else if (transfer.status === 'relayed') {
    transfer.status = 'finalized';
    transfer.finalized_at = new Date().toISOString();
  } else {
    return res.status(400).json({ error: 'Transfer bridge sudah terfinalisasi.' });
  }
  return res.json({
    message: `Status bridge #${transfer.id} diperbarui ke ${transfer.status}.`,
    transfer,
  });
});

// 10. Decentralized Identity (DID Stellar) & RBAC (access_control.py)
app.get('/api/identities', (_req, res) => {
  return res.json(
    [...didIdentities].reverse().map((d) => ({
      id: d.id,
      did: d.did,
      label: d.label,
      role: d.role,
      stellar_address: d.stellar_address,
      status: d.status,
      signature_preview: `${d.signature_hex.slice(0, 20)}...`,
      issued_at: d.issued_at,
    }))
  );
});

app.post('/api/create-identity', (req, res) => {
  const label = String(req.body?.label || 'identity').trim();
  const role = String(req.body?.role || 'member').trim().toLowerCase();
  if (!label) return res.status(400).json({ error: 'Label identitas wajib diisi.' });
  const record = issueDidRecord(label, role);
  logCompliance('DID', `Identitas DID diterbitkan (${record.role})`, label);
  return res.status(201).json({
    id: record.id,
    did: record.did,
    label: record.label,
    role: record.role,
    stellar_address: record.stellar_address,
    status: record.status,
    signature_hex: record.signature_hex,
    created_at: record.issued_at,
  });
});

app.post('/api/identities/:id/verify', (req, res) => {
  const id = Number(req.params.id);
  const record = didIdentities.find((d) => d.id === id);
  if (!record) return res.status(404).json({ error: 'DID tidak ditemukan.' });
  let signatureValid = false;
  try {
    signatureValid = crypto.verify(
      null,
      Buffer.from(record.claim_payload, 'utf8'),
      record.public_key_spki_pem,
      Buffer.from(record.signature_hex, 'hex')
    );
  } catch {
    signatureValid = false;
  }
  const active = record.status === 'active';
  return res.json({
    did: record.did,
    valid: signatureValid && active,
    signature_valid: signatureValid,
    active,
    strkey_valid: isValidStellarAddress(record.stellar_address),
    message:
      signatureValid && active
        ? 'Bukti Ed25519 dan status DID terverifikasi aktif.'
        : !active
        ? 'DID telah dicabut (revoked).'
        : 'Tanda tangan DID tidak valid.',
  });
});

app.post('/api/identities/:id/revoke', (req, res) => {
  const id = Number(req.params.id);
  const record = didIdentities.find((d) => d.id === id);
  if (!record) return res.status(404).json({ error: 'DID tidak ditemukan.' });
  record.status = 'revoked';
  record.revoked_at = new Date().toISOString();
  logCompliance('DID', 'Identitas DID dicabut', record.label);
  return res.json({ message: `DID "${record.label}" berhasil dicabut.`, status: record.status });
});

app.get('/api/rbac/matrix', (_req, res) => {
  const assignments = [];
  for (const [address, role] of rbacAssignments.entries()) {
    const acc = accountsByAddress.get(address);
    const did = didIdentities.find((d) => d.stellar_address === address);
    assignments.push({
      address,
      label: acc?.user_identity || did?.label || 'External DID',
      role,
      permissions: RBAC_PERMISSIONS[role] || [],
    });
  }
  return res.json({
    roles: RBAC_PERMISSIONS,
    assignments,
  });
});

app.post('/api/rbac/assign', (req, res) => {
  const address = String(req.body?.address || '').trim();
  const role = String(req.body?.role || '').trim().toLowerCase();
  if (!isValidStellarAddress(address)) {
    return res.status(400).json({ error: 'Alamat harus berformat Stellar SCP (G...).' });
  }
  if (!RBAC_PERMISSIONS[role]) {
    return res.status(400).json({ error: 'Peran harus admin, validator, auditor, atau member.' });
  }
  rbacAssignments.set(address, role);
  const did = didIdentities.find((d) => d.stellar_address === address);
  if (did) did.role = role;
  logCompliance('RBAC', `Peran diubah ke ${role}`, `${address.slice(0, 10)}...`);
  return res.json({ message: `Peran ${role} diberikan ke ${address.slice(0, 10)}...`, address, role });
});

app.post('/api/rbac/check', (req, res) => {
  const address = String(req.body?.address || '').trim();
  const permission = String(req.body?.permission || '').trim();
  const role = rbacAssignments.get(address) || 'member';
  const perms = RBAC_PERMISSIONS[role] || [];
  const allowed = perms.includes(permission);
  return res.json({
    address,
    role,
    permission,
    allowed,
    message: allowed
      ? `Diizinkan: peran "${role}" memiliki hak "${permission}".`
      : `Ditolak: peran "${role}" tidak memiliki hak "${permission}".`,
  });
});

// 11. Persistence Status & Manual Flush
app.get('/api/system/persistence', (_req, res) => {
  return res.json({
    ...persistenceMeta,
    size_kb: Number((persistenceMeta.size_bytes / 1024).toFixed(2)),
  });
});

app.post('/api/system/save-snapshot', (_req, res) => {
  const ok = saveSnapshotNow();
  if (!ok) return res.status(500).json({ error: 'Gagal menyimpan snapshot ke disk.' });
  return res.json({
    message: `Snapshot berhasil disimpan (${(persistenceMeta.size_bytes / 1024).toFixed(2)} KB).`,
    ...persistenceMeta,
    size_kb: Number((persistenceMeta.size_bytes / 1024).toFixed(2)),
  });
});

// ---------------------------------------------------------------------------
// 12. Quantum & Zero-Knowledge Lab
//     (Schnorr NIZK ZKP, Merkle Tree Proof, Post-Quantum Lamport OTS, CSPRNG)
// ---------------------------------------------------------------------------
// RFC 3526 2048-bit MODP Group 14 safe prime would be great, or compact 256-bit
// safe prime for fast deterministic browser display; using genuine RFC 2409
// Oakley 768-bit MODP prime where g = 2 and q = (p - 1) / 2.
const ZKP_P = BigInt(
  '0xFFFFFFFFFFFFFFFFC90FDAA22168C234C4C6628B80DC1CD129024E088A67CC74' +
    '020BBEA63B139B22514A08798E3404DDEF9519B3CD3A431B302B0A6DF25F1437' +
    '4FE1356D6D51C245E485B576625E7EC6F44C42E9A63A3620FFFFFFFFFFFFFFFF'
);
const ZKP_Q = (ZKP_P - 1n) / 2n;
const ZKP_G = 2n;

function modPow(base, exp, mod) {
  let result = 1n;
  let b = ((base % mod) + mod) % mod;
  let e = exp;
  while (e > 0n) {
    if (e & 1n) result = (result * b) % mod;
    e >>= 1n;
    b = (b * b) % mod;
  }
  return result;
}

function randomBigIntBelow(max) {
  const byteLen = Math.ceil(max.toString(16).length / 2);
  let val = 0n;
  do {
    val = BigInt('0x' + crypto.randomBytes(byteLen).toString('hex')) % max;
  } while (val <= 1n);
  return val;
}

function fiatShamirChallenge(yHex, tHex, message) {
  const digest = sha256(`schnorr:${ZKP_G.toString(16)}:${yHex}:${tHex}:${message}`);
  return (BigInt('0x' + digest) % (ZKP_Q - 1n)) + 1n;
}

app.post('/api/quantum/zkp/generate', (req, res) => {
  const statement = String(req.body?.statement || 'Kepemilikan saldo Stellar SCP').trim();
  const x = randomBigIntBelow(ZKP_Q);
  const r = randomBigIntBelow(ZKP_Q);
  const y = modPow(ZKP_G, x, ZKP_P);
  const t = modPow(ZKP_G, r, ZKP_P);
  const yHex = y.toString(16);
  const tHex = t.toString(16);
  const c = fiatShamirChallenge(yHex, tHex, statement);
  const s = (r + c * x) % ZKP_Q;

  return res.json({
    protocol: 'Schnorr NIZK (Fiat-Shamir SHA-256)',
    group_bits: 768,
    statement,
    public_key_y: yHex,
    commitment_t: tHex,
    challenge_c: c.toString(16),
    response_s: s.toString(16),
    secret_disclosed: false,
    note: 'Rahasia x tidak pernah dikirim ke verifier.',
  });
});

app.post('/api/quantum/zkp/verify', (req, res) => {
  try {
    const statement = String(req.body?.statement || '').trim();
    const yHex = String(req.body?.public_key_y || '').trim().replace(/^0x/, '');
    const tHex = String(req.body?.commitment_t || '').trim().replace(/^0x/, '');
    const cHex = String(req.body?.challenge_c || '').trim().replace(/^0x/, '');
    const sHex = String(req.body?.response_s || '').trim().replace(/^0x/, '');
    if (!yHex || !tHex || !cHex || !sHex) {
      return res.status(400).json({ error: 'Seluruh parameter bukti ZKP wajib diisi.' });
    }
    const y = BigInt('0x' + yHex);
    const t = BigInt('0x' + tHex);
    const cInput = BigInt('0x' + cHex);
    const s = BigInt('0x' + sHex);

    const expectedC = fiatShamirChallenge(yHex, tHex, statement);
    const lhs = modPow(ZKP_G, s, ZKP_P);
    const rhs = (t * modPow(y, cInput, ZKP_P)) % ZKP_P;
    const eqValid = lhs === rhs;
    const challengeValid = cInput === expectedC;
    const valid = eqValid && challengeValid;

    return res.json({
      valid,
      equation_valid: eqValid,
      challenge_valid: challengeValid,
      message: valid
        ? 'Bukti Zero-Knowledge valid: verifier yakin tanpa mengetahui rahasia x.'
        : !challengeValid
        ? 'Gagal: challenge Fiat-Shamir tidak cocok dengan pernyataan atau komitmen.'
        : 'Gagal: persamaan grup g^s ≡ t · y^c (mod p) tidak terpenuhi.',
    });
  } catch {
    return res.status(400).json({ error: 'Format heksadesimal parameter ZKP tidak valid.' });
  }
});

// Merkle Tree Inclusion Proof over live ledger transactions
function buildMerkleTree(leaves) {
  if (leaves.length === 0) return [[sha256('EMPTY_LEDGER')]];
  const levels = [leaves.map((h) => String(h))];
  while (levels[levels.length - 1].length > 1) {
    const cur = levels[levels.length - 1];
    const next = [];
    for (let i = 0; i < cur.length; i += 2) {
      const left = cur[i];
      const right = cur[i + 1] ?? cur[i];
      next.push(sha256(left + right));
    }
    levels.push(next);
  }
  return levels;
}

app.get('/api/quantum/merkle/proof/:txId', (req, res) => {
  const txId = Number(req.params.txId);
  const idx = transactions.findIndex((t) => t.id === txId);
  if (idx === -1) return res.status(404).json({ error: 'Transaksi tidak ditemukan pada buku besar.' });

  const leaves = transactions.map((t) => t.tx_hash || sha256(`tx:${t.id}:${t.amount}`));
  const levels = buildMerkleTree(leaves);
  const root = levels[levels.length - 1][0];
  const pathSteps = [];
  let cursor = idx;
  for (let lvl = 0; lvl < levels.length - 1; lvl++) {
    const row = levels[lvl];
    const isRight = cursor % 2 === 1;
    const siblingIdx = isRight ? cursor - 1 : cursor + 1;
    const sibling = row[siblingIdx] ?? row[cursor];
    pathSteps.push({
      level: lvl,
      position: isRight ? 'left' : 'right',
      sibling_hash: sibling,
    });
    cursor = Math.floor(cursor / 2);
  }

  // Recompute root from leaf + audit path
  let computed = leaves[idx];
  for (const step of pathSteps) {
    computed = step.position === 'left' ? sha256(step.sibling_hash + computed) : sha256(computed + step.sibling_hash);
  }

  return res.json({
    tx_id: txId,
    leaf_hash: leaves[idx],
    leaf_index: idx,
    total_leaves: leaves.length,
    tree_depth: levels.length - 1,
    merkle_root: root,
    verified: computed === root,
    audit_path: pathSteps,
  });
});

// Post-Quantum Lamport One-Time Signature (SHA-256 hash-based)
function digestToBits(hexDigest) {
  const bits = [];
  for (let i = 0; i < hexDigest.length; i++) {
    const nibble = parseInt(hexDigest[i], 16);
    for (let b = 3; b >= 0; b--) bits.push((nibble >> b) & 1);
  }
  return bits;
}

app.post('/api/quantum/lamport/sign', (req, res) => {
  const message = String(req.body?.message || '').trim();
  if (!message) return res.status(400).json({ error: 'Pesan untuk ditandatangani wajib diisi.' });
  const digest = sha256(message);
  const bits = digestToBits(digest);

  const pubKeyPairs = [];
  const signature = [];
  for (let i = 0; i < 256; i++) {
    const sk0 = crypto.randomBytes(32).toString('hex');
    const sk1 = crypto.randomBytes(32).toString('hex');
    const pk0 = sha256(sk0);
    const pk1 = sha256(sk1);
    pubKeyPairs.push([pk0, pk1]);
    signature.push(bits[i] === 0 ? sk0 : sk1);
  }

  return res.json({
    scheme: 'Lamport One-Time Signature (SHA-256, 256-bit)',
    message,
    digest_sha256: digest,
    public_key_root: sha256(JSON.stringify(pubKeyPairs)),
    public_key_pairs: pubKeyPairs,
    signature,
    signature_bytes: 256 * 32,
  });
});

app.post('/api/quantum/lamport/verify', (req, res) => {
  const message = String(req.body?.message || '').trim();
  const pubKeyPairs = req.body?.public_key_pairs;
  const signature = req.body?.signature;
  if (!message || !Array.isArray(pubKeyPairs) || !Array.isArray(signature) || pubKeyPairs.length !== 256 || signature.length !== 256) {
    return res.status(400).json({ error: 'Data kunci publik atau tanda tangan Lamport tidak lengkap.' });
  }
  const digest = sha256(message);
  const bits = digestToBits(digest);
  let matched = 0;
  for (let i = 0; i < 256; i++) {
    const expectedHash = pubKeyPairs[i]?.[bits[i]];
    if (sha256(signature[i]) === expectedHash) matched += 1;
  }
  return res.json({
    valid: matched === 256,
    bits_verified: matched,
    total_bits: 256,
    digest_sha256: digest,
    message:
      matched === 256
        ? 'Valid (256/256 bit hash cocok): tanda tangan pasca-kuantum autentik.'
        : `Tidak valid (${matched}/256 bit cocok): pesan atau tanda tangan telah dimodifikasi.`,
  });
});

// CSPRNG Entropy & Shannon Score
app.get('/api/quantum/entropy', (_req, res) => {
  const buf = crypto.randomBytes(32);
  const freq = new Array(256).fill(0);
  for (const byte of buf) freq[byte] += 1;
  let shannon = 0;
  for (const count of freq) {
    if (count > 0) {
      const p = count / buf.length;
      shannon -= p * Math.log2(p);
    }
  }
  return res.json({
    hex: buf.toString('hex'),
    base64: buf.toString('base64'),
    bits: buf.length * 8,
    shannon_entropy_per_byte: Number(shannon.toFixed(4)),
    theoretical_max_for_32_bytes: 5.0,
    source: 'Node.js CSPRNG (crypto.randomBytes)',
    generated_at: new Date().toISOString(),
  });
});

// ---------------------------------------------------------------------------
// 13. Autonomous Banking Automation Engine (subscription.sol & autonomous_agent.py)
// ---------------------------------------------------------------------------
app.get('/api/automation/rules', (_req, res) => {
  return res.json([...automationRules].reverse());
});

app.post('/api/automation/rules', (req, res) => {
  const name = String(req.body?.name || '').trim();
  const type = String(req.body?.type || 'subscription').trim();
  const sourceAddress = String(req.body?.source_address || '').trim();
  const targetAddress = String(req.body?.target_address || '').trim();
  const amount = Number(req.body?.amount);
  const threshold = Number(req.body?.threshold) || 0;
  const intervalLabel = String(req.body?.interval_label || '').trim();

  if (!name) return res.status(400).json({ error: 'Nama aturan otomasi wajib diisi.' });
  if (!['subscription', 'auto_sweep'].includes(type)) {
    return res.status(400).json({ error: 'Jenis aturan harus subscription atau auto_sweep.' });
  }
  if (!accountsByAddress.has(sourceAddress) || !accountsByAddress.has(targetAddress)) {
    return res.status(404).json({ error: 'Akun sumber atau tujuan tidak terdaftar.' });
  }
  if (sourceAddress === targetAddress) {
    return res.status(400).json({ error: 'Akun sumber dan tujuan tidak boleh sama.' });
  }
  if (!Number.isFinite(amount) || amount <= 0) {
    return res.status(400).json({ error: 'Nominal harus lebih dari 0.' });
  }

  const rule = {
    id: nextRuleId++,
    name,
    type,
    source_address: sourceAddress,
    target_address: targetAddress,
    amount,
    threshold: type === 'auto_sweep' ? Math.max(0, threshold) : 0,
    interval_label: intervalLabel || (type === 'auto_sweep' ? `Saat saldo > ${threshold} PI` : 'Setiap 7 hari'),
    active: true,
    executions: 0,
    last_run_at: null,
    created_at: new Date().toISOString(),
  };
  automationRules.push(rule);
  return res.status(201).json(rule);
});

app.post('/api/automation/rules/:id/toggle', (req, res) => {
  const id = Number(req.params.id);
  const rule = automationRules.find((r) => r.id === id);
  if (!rule) return res.status(404).json({ error: 'Aturan otomasi tidak ditemukan.' });
  rule.active = !rule.active;
  return res.json({
    message: `Aturan "${rule.name}" ${rule.active ? 'diaktifkan' : 'dijeda'}.`,
    rule,
  });
});

app.post('/api/automation/rules/:id/run', (req, res) => {
  const id = Number(req.params.id);
  const rule = automationRules.find((r) => r.id === id);
  if (!rule) return res.status(404).json({ error: 'Aturan otomasi tidak ditemukan.' });
  if (!rule.active) return res.status(400).json({ error: 'Aktifkan aturan terlebih dahulu sebelum menjalankan.' });

  const src = accountsByAddress.get(rule.source_address);
  const dst = accountsByAddress.get(rule.target_address);
  if (!src || !dst) return res.status(404).json({ error: 'Akun sumber atau tujuan tidak ditemukan.' });
  if (rule.type === 'auto_sweep' && src.balance <= rule.threshold) {
    return res.status(400).json({
      error: `Kondisi auto-sweep belum terpenuhi (saldo ${src.balance.toFixed(2)} <= ambang ${rule.threshold} PI).`,
    });
  }
  if (src.balance < rule.amount) {
    return res.status(400).json({ error: 'Saldo akun sumber tidak mencukupi.' });
  }

  src.balance -= rule.amount;
  dst.balance += rule.amount;
  ensureAssetBalances(src);
  ensureAssetBalances(dst);

  const ts = new Date().toISOString();
  const tx = {
    id: nextTxId++,
    sender_id: src.id,
    sender_address: src.address,
    receiver_id: dst.id,
    receiver_address: dst.address,
    amount: rule.amount,
    currency_id: 1,
    currency: 'PI',
    memo: `Otomasi [${rule.type}]: ${rule.name}`,
    status: 'pending',
    timestamp: ts,
    tx_hash: sha256(`auto:${rule.id}:${src.address}:${dst.address}:${rule.amount}:${ts}`),
  };
  transactions.push(tx);
  rule.executions += 1;
  rule.last_run_at = ts;

  return res.json({
    message: `Aturan "${rule.name}" berhasil dijalankan (${rule.amount} PI ditransfer).`,
    rule,
    transaction: tx,
  });
});

app.delete('/api/automation/rules/:id', (req, res) => {
  const id = Number(req.params.id);
  const idx = automationRules.findIndex((r) => r.id === id);
  if (idx === -1) return res.status(404).json({ error: 'Aturan otomasi tidak ditemukan.' });
  const [removed] = automationRules.splice(idx, 1);
  return res.json({ message: `Aturan "${removed.name}" dihapus.` });
});

// ---------------------------------------------------------------------------
// 14. Predictive Analytics Engine (predictive_analytics.py)
//     Ordinary Least Squares Linear Regression, Volatility, Gini, and HHI
// ---------------------------------------------------------------------------
app.get('/api/analytics/predictive', (_req, res) => {
  const amounts = transactions.map((t) => Number(t.amount) || 0);
  const n = amounts.length;
  let slope = 0;
  let intercept = 0;
  let r2 = 0;
  let mean = 0;
  let stdDev = 0;

  if (n > 0) {
    mean = amounts.reduce((a, b) => a + b, 0) / n;
    const variance = amounts.reduce((s, v) => s + (v - mean) ** 2, 0) / n;
    stdDev = Math.sqrt(variance);
  }

  if (n >= 2) {
    const xMean = (n - 1) / 2;
    let num = 0;
    let den = 0;
    for (let i = 0; i < n; i++) {
      num += (i - xMean) * (amounts[i] - mean);
      den += (i - xMean) ** 2;
    }
    slope = den === 0 ? 0 : num / den;
    intercept = mean - slope * xMean;

    let ssRes = 0;
    let ssTot = 0;
    for (let i = 0; i < n; i++) {
      const pred = intercept + slope * i;
      ssRes += (amounts[i] - pred) ** 2;
      ssTot += (amounts[i] - mean) ** 2;
    }
    r2 = ssTot === 0 ? 1 : Math.max(0, 1 - ssRes / ssTot);
  } else if (n === 1) {
    intercept = amounts[0];
    r2 = 1;
  }

  const forecast = [];
  for (let k = 0; k < 5; k++) {
    const x = n + k;
    const predicted = Math.max(0, Number((intercept + slope * x).toFixed(2)));
    forecast.push({ period: `T+${k + 1}`, predicted_amount: predicted });
  }

  // Balance concentration metrics: Gini coefficient & HHI
  const bals = Array.from(accountsById.values())
    .map((a) => Math.max(0, Number(a.balance) || 0))
    .sort((a, b) => a - b);
  const totalBal = bals.reduce((s, b) => s + b, 0);
  let gini = 0;
  let hhi = 0;
  if (bals.length > 0 && totalBal > 0) {
    let weightedSum = 0;
    for (let i = 0; i < bals.length; i++) {
      weightedSum += (2 * (i + 1) - bals.length - 1) * bals[i];
      const sharePct = (bals[i] / totalBal) * 100;
      hhi += sharePct * sharePct;
    }
    gini = Math.max(0, Math.min(1, weightedSum / (bals.length * totalBal)));
  }

  const trend = slope > 0.5 ? 'Naik' : slope < -0.5 ? 'Turun' : 'Stabil';
  return res.json({
    sample_size: n,
    mean_amount: Number(mean.toFixed(2)),
    volatility_std: Number(stdDev.toFixed(2)),
    slope: Number(slope.toFixed(4)),
    intercept: Number(intercept.toFixed(2)),
    r_squared: Number(r2.toFixed(4)),
    trend,
    gini_coefficient: Number(gini.toFixed(4)),
    hhi_index: Number(hhi.toFixed(1)),
    series: amounts.slice(-16).map((v, i, arr) => {
      const globalIdx = Math.max(0, n - arr.length) + i;
      return {
        label: `#${transactions[globalIdx]?.id ?? globalIdx + 1}`,
        actual: Number(v.toFixed(2)),
        trend_value: Math.max(0, Number((intercept + slope * globalIdx).toFixed(2))),
      };
    }),
    forecast,
  });
});

// ---------------------------------------------------------------------------
// 15. Multi-Signature Treasury Vaults (multi_signature.py)
// ---------------------------------------------------------------------------
app.get('/api/multisig/vaults', (_req, res) => {
  return res.json({
    vaults: [...multisigVaults].reverse(),
    proposals: [...multisigProposals].reverse(),
  });
});

app.post('/api/multisig/vaults', (req, res) => {
  const name = String(req.body?.name || '').trim();
  const threshold = Number(req.body?.threshold);
  const rawSigners = Array.isArray(req.body?.signers)
    ? req.body.signers
    : String(req.body?.signers || '')
        .split(/[\n,;]+/)
        .map((s) => s.trim())
        .filter(Boolean);
  const signers = [...new Set(rawSigners)];
  const initialDeposit = Number(req.body?.initial_deposit) || 0;
  const funderAddress = String(req.body?.funder_address || '').trim();

  if (!name) return res.status(400).json({ error: 'Nama vault multi-sig wajib diisi.' });
  if (signers.length < 2) {
    return res.status(400).json({ error: 'Vault multi-sig memerlukan minimal 2 penandatangan unik.' });
  }
  for (const addr of signers) {
    if (!isValidStellarAddress(addr)) {
      return res.status(400).json({ error: `Alamat penandatangan tidak valid (bukan Stellar G...): ${addr.slice(0, 14)}...` });
    }
  }
  if (!Number.isInteger(threshold) || threshold < 1 || threshold > signers.length) {
    return res.status(400).json({ error: `Ambang tanda tangan (M) harus antara 1 dan ${signers.length}.` });
  }

  let balance = 0;
  if (initialDeposit > 0) {
    const funder = accountsByAddress.get(funderAddress);
    if (!funder) return res.status(404).json({ error: 'Akun penyetor dana awal tidak ditemukan.' });
    if (funder.balance < initialDeposit) {
      return res.status(400).json({ error: 'Saldo penyetor tidak mencukupi untuk setoran awal vault.' });
    }
    funder.balance -= initialDeposit;
    ensureAssetBalances(funder);
    balance = initialDeposit;
  }

  const vault = {
    id: nextVaultId++,
    name,
    address: generateStellarAddress(`multisig:${name}:${Date.now()}:${nextVaultId}`),
    threshold,
    signers,
    balance,
    created_at: new Date().toISOString(),
  };
  multisigVaults.push(vault);
  logCompliance('MULTISIG', `Vault ${threshold}-of-${signers.length} dibuat`, vault.name);
  return res.status(201).json(vault);
});

app.post('/api/multisig/proposals', (req, res) => {
  const vaultId = Number(req.body?.vault_id);
  const destinationAddress = String(req.body?.destination_address || '').trim();
  const amount = Number(req.body?.amount);
  const memo = String(req.body?.memo || '').trim().slice(0, 80);
  const proposerAddress = String(req.body?.proposer_address || '').trim();

  const vault = multisigVaults.find((v) => v.id === vaultId);
  if (!vault) return res.status(404).json({ error: 'Vault multi-sig tidak ditemukan.' });
  if (!isValidStellarAddress(destinationAddress)) {
    return res.status(400).json({ error: 'Alamat tujuan harus berformat Stellar SCP (G...).' });
  }
  if (!Number.isFinite(amount) || amount <= 0) {
    return res.status(400).json({ error: 'Nominal proposal harus lebih dari 0.' });
  }
  if (amount > vault.balance) {
    return res.status(400).json({ error: `Saldo vault tidak mencukupi (tersedia ${vault.balance.toFixed(2)} PI).` });
  }
  if (!vault.signers.includes(proposerAddress)) {
    return res.status(403).json({ error: 'Hanya penandatangan terdaftar pada vault yang boleh mengajukan proposal.' });
  }

  const proposal = {
    id: nextMsigPropId++,
    vault_id: vault.id,
    vault_name: vault.name,
    destination_address: destinationAddress,
    amount,
    memo: memo || 'Pencairan kas multi-sig',
    proposer_address: proposerAddress,
    approvals: [proposerAddress],
    status: vault.threshold <= 1 ? 'executed' : 'pending',
    created_at: new Date().toISOString(),
  };

  if (proposal.status === 'executed') {
    executeMultisigProposal(vault, proposal);
  }

  multisigProposals.push(proposal);
  return res.status(201).json({
    message:
      proposal.status === 'executed'
        ? `Proposal #${proposal.id} langsung dieksekusi (ambang 1-of-${vault.signers.length} terpenuhi).`
        : `Proposal #${proposal.id} dibuat (1/${vault.threshold} tanda tangan).`,
    proposal,
  });
});

function executeMultisigProposal(vault, proposal) {
  vault.balance = Math.max(0, Number((vault.balance - proposal.amount).toFixed(4)));
  const dst = accountsByAddress.get(proposal.destination_address);
  if (dst) {
    dst.balance = Number((dst.balance + proposal.amount).toFixed(4));
    ensureAssetBalances(dst);
  }
  const ts = new Date().toISOString();
  const tx = {
    id: nextTxId++,
    sender_id: null,
    sender_address: vault.address,
    receiver_id: dst?.id ?? null,
    receiver_address: proposal.destination_address,
    amount: proposal.amount,
    currency_id: 1,
    currency: 'PI',
    memo: `MultiSig [${vault.threshold}/${vault.signers.length}]: ${proposal.memo}`,
    status: 'pending',
    timestamp: ts,
    tx_hash: sha256(`msig:${vault.id}:${proposal.id}:${proposal.amount}:${ts}`),
  };
  transactions.push(tx);
  proposal.status = 'executed';
  proposal.executed_at = ts;
  proposal.tx_hash = tx.tx_hash;
  logCompliance('MULTISIG', `Eksekusi ${proposal.amount} PI ke ${proposal.destination_address.slice(0, 8)}...`, vault.name);
}

app.post('/api/multisig/proposals/:id/sign', (req, res) => {
  const id = Number(req.params.id);
  const signerAddress = String(req.body?.signer_address || '').trim();
  const proposal = multisigProposals.find((p) => p.id === id);
  if (!proposal) return res.status(404).json({ error: 'Proposal multi-sig tidak ditemukan.' });
  if (proposal.status !== 'pending') {
    return res.status(400).json({ error: `Proposal sudah berstatus ${proposal.status}.` });
  }
  const vault = multisigVaults.find((v) => v.id === proposal.vault_id);
  if (!vault) return res.status(404).json({ error: 'Vault terkait tidak ditemukan.' });
  if (!vault.signers.includes(signerAddress)) {
    return res.status(403).json({ error: 'Alamat tersebut bukan anggota penandatangan vault ini.' });
  }
  if (proposal.approvals.includes(signerAddress)) {
    return res.status(409).json({ error: 'Penandatangan ini sudah menyetujui proposal tersebut.' });
  }

  proposal.approvals.push(signerAddress);
  let executed = false;
  if (proposal.approvals.length >= vault.threshold) {
    if (vault.balance < proposal.amount) {
      proposal.approvals.pop();
      return res.status(400).json({ error: 'Saldo vault tidak lagi mencukupi untuk mengeksekusi proposal.' });
    }
    executeMultisigProposal(vault, proposal);
    executed = true;
  }

  return res.json({
    message: executed
      ? `Kuorum ${vault.threshold}/${vault.signers.length} tercapai! Proposal #${proposal.id} dieksekusi (${proposal.amount} PI).`
      : `Tanda tangan dicatat (${proposal.approvals.length}/${vault.threshold} persetujuan).`,
    executed,
    proposal,
  });
});

// ---------------------------------------------------------------------------
// 16. Consensus Oracle Feeds & Parametric Insurance
//     (oracle_integration.py, data_feed_integration.py, insurance_contract.sol)
// ---------------------------------------------------------------------------
function recomputeFeedMedian(feed) {
  const prices = feed.reporters.map((r) => Number(r.price)).sort((a, b) => a - b);
  const mid = Math.floor(prices.length / 2);
  const prev = feed.median_price || prices[mid] || 0;
  const median =
    prices.length === 0
      ? 0
      : prices.length % 2 === 1
      ? prices[mid]
      : (prices[mid - 1] + prices[mid]) / 2;
  feed.median_price = Number(median.toFixed(4));
  feed.change_pct = prev > 0 ? Number((((feed.median_price - prev) / prev) * 100).toFixed(2)) : 0;
  feed.history.push(feed.median_price);
  if (feed.history.length > 20) feed.history.shift();
  feed.updated_at = new Date().toISOString();
}

app.get('/api/oracle/feeds', (_req, res) => {
  return res.json(oracleFeeds);
});

app.post('/api/oracle/report', (req, res) => {
  const pair = String(req.body?.pair || '').trim().toUpperCase();
  const node = String(req.body?.node || 'Node Aegis').trim();
  const price = Number(req.body?.price);

  const feed = oracleFeeds.find((f) => f.pair === pair);
  if (!feed) return res.status(404).json({ error: `Pasangan oracle "${pair}" tidak ditemukan.` });
  if (!Number.isFinite(price) || price <= 0) {
    return res.status(400).json({ error: 'Harga oracle harus berupa angka lebih dari 0.' });
  }

  const ts = new Date().toISOString();
  const existing = feed.reporters.find((r) => r.node.toLowerCase() === node.toLowerCase());
  if (existing) {
    existing.price = Number(price.toFixed(4));
    existing.updated_at = ts;
  } else {
    feed.reporters.push({ node, price: Number(price.toFixed(4)), updated_at: ts });
  }
  recomputeFeedMedian(feed);
  return res.json({
    message: `Laporan ${node} untuk ${pair} diterima. Konsensus median baru: ${feed.median_price}.`,
    feed,
  });
});

app.post('/api/oracle/tick', (req, res) => {
  const targetPair = String(req.body?.pair || '').trim().toUpperCase();
  const shockPct = Number(req.body?.shock_pct);
  const hasShock = Number.isFinite(shockPct) && shockPct !== 0;

  for (const feed of oracleFeeds) {
    if (targetPair && feed.pair !== targetPair) continue;
    const baseDrift = hasShock ? shockPct / 100 : (Math.random() - 0.48) * 0.04;
    for (const rep of feed.reporters) {
      const jitter = (Math.random() - 0.5) * 0.008;
      rep.price = Math.max(0.01, Number((rep.price * (1 + baseDrift + jitter)).toFixed(4)));
      rep.updated_at = new Date().toISOString();
    }
    recomputeFeedMedian(feed);
  }
  return res.json({
    message: hasShock
      ? `Simulasi guncangan harga ${shockPct > 0 ? '+' : ''}${shockPct}% diterapkan pada ${targetPair || 'seluruh feed'}.`
      : 'Seluruh node oracle memperbarui feed harga konsensus.',
    feeds: oracleFeeds,
  });
});

app.get('/api/insurance/policies', (_req, res) => {
  return res.json([...insurancePolicies].reverse());
});

app.post('/api/insurance/policies', (req, res) => {
  const name = String(req.body?.name || '').trim();
  const holderAddress = String(req.body?.holder_address || '').trim();
  const pair = String(req.body?.pair || 'PI/USD').trim().toUpperCase();
  const condition = String(req.body?.condition || 'below').trim().toLowerCase();
  const triggerPrice = Number(req.body?.trigger_price);
  const premium = Number(req.body?.premium);
  const payout = Number(req.body?.payout);

  if (!name) return res.status(400).json({ error: 'Nama polis asuransi wajib diisi.' });
  if (!['below', 'above'].includes(condition)) {
    return res.status(400).json({ error: 'Kondisi pemicu harus below atau above.' });
  }
  const feed = oracleFeeds.find((f) => f.pair === pair);
  if (!feed) return res.status(404).json({ error: `Feed oracle ${pair} tidak tersedia.` });
  const holder = accountsByAddress.get(holderAddress);
  if (!holder) return res.status(404).json({ error: 'Akun pemegang polis tidak ditemukan.' });
  if (!Number.isFinite(triggerPrice) || triggerPrice <= 0) {
    return res.status(400).json({ error: 'Harga pemicu harus lebih dari 0.' });
  }
  if (!Number.isFinite(premium) || premium <= 0 || !Number.isFinite(payout) || payout <= 0) {
    return res.status(400).json({ error: 'Premi dan nilai klaim harus lebih dari 0.' });
  }
  if (holder.balance < premium) {
    return res.status(400).json({ error: 'Saldo akun tidak mencukupi untuk membayar premi polis.' });
  }

  holder.balance = Number((holder.balance - premium).toFixed(4));
  ensureAssetBalances(holder);

  const policy = {
    id: nextPolicyId++,
    name,
    holder_address: holderAddress,
    pair,
    condition,
    trigger_price: triggerPrice,
    premium,
    payout,
    status: 'active',
    created_at: new Date().toISOString(),
  };
  insurancePolicies.push(policy);
  return res.status(201).json({
    message: `Polis "${policy.name}" aktif. Premi ${premium} PI telah dikunci.`,
    policy,
  });
});

app.post('/api/insurance/evaluate', (_req, res) => {
  const triggered = [];
  for (const policy of insurancePolicies) {
    if (policy.status !== 'active') continue;
    const feed = oracleFeeds.find((f) => f.pair === policy.pair);
    if (!feed) continue;
    const hit =
      (policy.condition === 'below' && feed.median_price < policy.trigger_price) ||
      (policy.condition === 'above' && feed.median_price > policy.trigger_price);
    if (hit) {
      policy.status = 'paid_out';
      policy.triggered_price = feed.median_price;
      policy.paid_at = new Date().toISOString();
      const holder = accountsByAddress.get(policy.holder_address);
      if (holder) {
        holder.balance = Number((holder.balance + policy.payout).toFixed(4));
        ensureAssetBalances(holder);
      }
      transactions.push({
        id: nextTxId++,
        sender_id: null,
        sender_address: 'PINEXUS_INSURANCE_POOL',
        receiver_id: holder?.id ?? null,
        receiver_address: policy.holder_address,
        amount: policy.payout,
        currency_id: 1,
        currency: 'PI',
        memo: `Klaim Asuransi [${policy.pair} @ ${feed.median_price}]: ${policy.name}`,
        status: 'pending',
        timestamp: policy.paid_at,
        tx_hash: sha256(`claim:${policy.id}:${feed.median_price}:${policy.payout}:${policy.paid_at}`),
      });
      triggered.push(policy);
    }
  }
  return res.json({
    evaluated_at: new Date().toISOString(),
    triggered_count: triggered.length,
    triggered_policies: triggered,
    message:
      triggered.length > 0
        ? `${triggered.length} polis terpicu oleh harga oracle dan klaim otomatis telah dibayarkan.`
        : 'Tidak ada polis aktif yang melewati ambang pemicu oracle saat ini.',
  });
});

// ---------------------------------------------------------------------------
// 17. Cryptographic Chain Security Auditor (security_audit.py & event_log.py)
// ---------------------------------------------------------------------------
function runFullChainAudit() {
  const checks = [];
  let passed = 0;

  // Check 1: Block chain hash linkage (ordered oldest -> newest)
  const orderedBlocks = [...blocks].sort((a, b) => a.index - b.index);
  let chainBroken = false;
  let brokenDetail = '';
  for (let i = 1; i < orderedBlocks.length; i++) {
    if (orderedBlocks[i].previous_hash !== orderedBlocks[i - 1].hash) {
      chainBroken = true;
      brokenDetail = `Blok #${orderedBlocks[i].index} previous_hash tidak cocok dengan Blok #${orderedBlocks[i - 1].index}`;
      break;
    }
  }
  const chainOk = !chainBroken && orderedBlocks.length > 0;
  if (chainOk) passed += 1;
  checks.push({
    id: 'block_linkage',
    name: 'Tautan Hash Rantai Blok (SHA-256)',
    passed: chainOk,
    detail: chainOk
      ? `Seluruh ${orderedBlocks.length} blok terhubung tanpa putus dari Genesis.`
      : brokenDetail || 'Tidak ada blok ditemukan.',
  });

  // Check 2: Stellar StrKey CRC16-XModem validation across all accounts
  const accList = Array.from(accountsById.values());
  const badAddrs = accList.filter((a) => !isValidStellarAddress(a.address));
  const strkeyOk = badAddrs.length === 0;
  if (strkeyOk) passed += 1;
  checks.push({
    id: 'strkey_checksum',
    name: 'Checksum StrKey Ed25519 (CRC16-XModem)',
    passed: strkeyOk,
    detail: strkeyOk
      ? `${accList.length}/${accList.length} alamat akun valid berformat G... 56 karakter.`
      : `${badAddrs.length} alamat akun gagal validasi checksum.`,
  });

  // Check 3: Ledger balance non-negativity
  const negAccounts = accList.filter((a) => Number(a.balance) < 0);
  const balOk = negAccounts.length === 0;
  if (balOk) passed += 1;
  checks.push({
    id: 'balance_solvency',
    name: 'Integritas Saldo Non-Negatif',
    passed: balOk,
    detail: balOk
      ? `Total likuiditas akun aktif: ${accList.reduce((s, a) => s + Number(a.balance || 0), 0).toFixed(2)} PI.`
      : `${negAccounts.length} akun memiliki saldo negatif.`,
  });

  // Check 4: Multi-Sig Vault integrity
  const badVaults = multisigVaults.filter(
    (v) => v.threshold < 1 || v.threshold > v.signers.length || v.balance < 0
  );
  const msigOk = badVaults.length === 0;
  if (msigOk) passed += 1;
  checks.push({
    id: 'multisig_integrity',
    name: 'Konsistensi Vault Multi-Signature',
    passed: msigOk,
    detail: msigOk
      ? `${multisigVaults.length} vault memiliki ambang kuorum M-of-N dan saldo valid.`
      : `${badVaults.length} vault tidak memenuhi syarat konsistensi.`,
  });

  // Check 5: Merkle Root snapshot over all transactions
  const leaves = transactions.map((t) => t.tx_hash || sha256(`tx:${t.id}:${t.amount}`));
  const tree = buildMerkleTree(leaves);
  const merkleRoot = tree[tree.length - 1][0];
  const merkleOk = /^[0-9a-f]{64}$/.test(merkleRoot);
  if (merkleOk) passed += 1;
  checks.push({
    id: 'merkle_snapshot',
    name: 'Snapshot Merkle Root Buku Besar',
    passed: merkleOk,
    detail: `Root SHA-256 terhitung atas ${transactions.length} transaksi: ${merkleRoot.slice(0, 20)}...`,
  });

  // Check 6: Oracle Feed health
  const healthyFeeds = oracleFeeds.filter((f) => f.reporters.length >= 2 && f.median_price > 0);
  const oracleOk = healthyFeeds.length === oracleFeeds.length && oracleFeeds.length > 0;
  if (oracleOk) passed += 1;
  checks.push({
    id: 'oracle_quorum',
    name: 'Kuorum Node Oracle Multi-Sumber',
    passed: oracleOk,
    detail: `${healthyFeeds.length}/${oracleFeeds.length} feed memiliki minimal 2 reporter aktif.`,
  });

  const score = Math.round((passed / checks.length) * 100);
  return {
    id: nextAuditId++,
    timestamp: new Date().toISOString(),
    score,
    passed_checks: passed,
    total_checks: checks.length,
    status: score === 100 ? 'Aman' : score >= 70 ? 'Peringatan' : 'Kritis',
    merkle_root: merkleRoot,
    blocks_audited: orderedBlocks.length,
    accounts_audited: accList.length,
    transactions_audited: transactions.length,
    checks,
  };
}

app.post('/api/audit/run', (_req, res) => {
  const report = runFullChainAudit();
  auditHistory.unshift({
    id: report.id,
    timestamp: report.timestamp,
    score: report.score,
    status: report.status,
    passed_checks: report.passed_checks,
    total_checks: report.total_checks,
    merkle_root: report.merkle_root,
  });
  if (auditHistory.length > 20) auditHistory.pop();
  return res.json(report);
});

app.get('/api/audit/history', (_req, res) => {
  return res.json(auditHistory);
});

app.post('/api/audit/tamper-demo', (_req, res) => {
  const orderedBlocks = [...blocks].sort((a, b) => a.index - b.index);
  if (orderedBlocks.length < 2) {
    return res.json({
      detected: true,
      message: 'Minimal 2 blok diperlukan; simulasi manipulasi payload Genesis terdeteksi.',
      original_hash: orderedBlocks[0]?.hash || sha256('genesis'),
      tampered_hash: sha256('tampered-genesis'),
    });
  }
  const clone = orderedBlocks.map((b) => ({ ...b }));
  const targetIdx = clone.length - 1;
  const origPrev = clone[targetIdx].previous_hash;
  clone[targetIdx].previous_hash = origPrev.slice(0, -1) + (origPrev.endsWith('0') ? 'f' : '0');
  const detected = clone[targetIdx].previous_hash !== clone[targetIdx - 1].hash;
  return res.json({
    detected,
    block_index: clone[targetIdx].index,
    original_previous_hash: origPrev,
    tampered_previous_hash: clone[targetIdx].previous_hash,
    message: detected
      ? `Manipulasi 1 byte pada salinan Blok #${clone[targetIdx].index} langsung terdeteksi. Rantai asli tetap utuh.`
      : 'Tidak ada anomali terdeteksi.',
  });
});

app.get('/api/audit/report', (_req, res) => {
  const report = runFullChainAudit();
  res.setHeader('Content-Type', 'application/json; charset=utf-8');
  res.setHeader('Content-Disposition', 'attachment; filename="pinexus-security-audit.json"');
  return res.send(JSON.stringify(report, null, 2));
});

// ---------------------------------------------------------------------------
// 18. Programmable Royalty & Revenue Split Contracts (royalty_contract.sol)
// ---------------------------------------------------------------------------
app.get('/api/royalties', (_req, res) => {
  return res.json({
    contracts: [...royaltyContracts].reverse(),
    distributions: [...royaltyDistributions].reverse(),
  });
});

app.post('/api/royalties', (req, res) => {
  const name = String(req.body?.name || '').trim();
  const rawRecipients = Array.isArray(req.body?.recipients) ? req.body.recipients : [];
  if (!name) return res.status(400).json({ error: 'Nama kontrak royalti wajib diisi.' });
  if (rawRecipients.length < 2) {
    return res.status(400).json({ error: 'Kontrak bagi hasil memerlukan minimal 2 penerima.' });
  }

  const normalized = [];
  let sum = 0;
  for (const r of rawRecipients) {
    const addr = String(r?.address || '').trim();
    const pct = Number(r?.share_pct);
    if (!isValidStellarAddress(addr)) {
      return res.status(400).json({ error: `Alamat penerima tidak valid: ${addr.slice(0, 14)}...` });
    }
    if (!Number.isFinite(pct) || pct <= 0 || pct > 100) {
      return res.status(400).json({ error: 'Persentase setiap penerima harus antara 0.01% dan 100%.' });
    }
    const acc = accountsByAddress.get(addr);
    normalized.push({
      address: addr,
      label: acc?.user_identity || String(r?.label || 'External').trim(),
      share_pct: Number(pct.toFixed(2)),
    });
    sum += pct;
  }

  if (Math.abs(sum - 100) > 0.01) {
    return res.status(400).json({ error: `Total persentase harus tepat 100% (saat ini ${sum.toFixed(2)}%).` });
  }

  const contract = {
    id: nextRoyaltyId++,
    name,
    recipients: normalized,
    total_distributed: 0,
    created_at: new Date().toISOString(),
  };
  royaltyContracts.push(contract);
  return res.status(201).json(contract);
});

app.post('/api/royalties/:id/distribute', (req, res) => {
  const id = Number(req.params.id);
  const contract = royaltyContracts.find((c) => c.id === id);
  if (!contract) return res.status(404).json({ error: 'Kontrak royalti tidak ditemukan.' });

  const payerAddress = String(req.body?.payer_address || '').trim();
  const amount = Number(req.body?.amount);
  const memo = String(req.body?.memo || '').trim().slice(0, 64);

  const payer = accountsByAddress.get(payerAddress);
  if (!payer) return res.status(404).json({ error: 'Akun pembayar tidak ditemukan.' });
  if (!Number.isFinite(amount) || amount <= 0) {
    return res.status(400).json({ error: 'Nominal distribusi harus lebih dari 0.' });
  }
  if (payer.balance < amount) {
    return res.status(400).json({ error: 'Saldo akun pembayar tidak mencukupi.' });
  }

  payer.balance = Number((payer.balance - amount).toFixed(4));
  ensureAssetBalances(payer);

  const ts = new Date().toISOString();
  const payouts = [];
  let allocated = 0;

  contract.recipients.forEach((rec, idx) => {
    const shareAmount =
      idx === contract.recipients.length - 1
        ? Number((amount - allocated).toFixed(4))
        : Number(((amount * rec.share_pct) / 100).toFixed(4));
    allocated += shareAmount;

    const dst = accountsByAddress.get(rec.address);
    if (dst) {
      dst.balance = Number((dst.balance + shareAmount).toFixed(4));
      ensureAssetBalances(dst);
    }

    const tx = {
      id: nextTxId++,
      sender_id: payer.id,
      sender_address: payer.address,
      receiver_id: dst?.id ?? null,
      receiver_address: rec.address,
      amount: shareAmount,
      currency_id: 1,
      currency: 'PI',
      memo: `Royalti [${rec.share_pct}%]: ${memo || contract.name}`,
      status: 'pending',
      timestamp: ts,
      tx_hash: sha256(`royalty:${contract.id}:${rec.address}:${shareAmount}:${ts}:${idx}`),
    };
    transactions.push(tx);
    payouts.push({
      address: rec.address,
      label: rec.label,
      share_pct: rec.share_pct,
      amount: shareAmount,
    });
  });

  contract.total_distributed = Number((contract.total_distributed + amount).toFixed(4));
  const dist = {
    id: nextDistId++,
    contract_id: contract.id,
    contract_name: contract.name,
    payer_address: payer.address,
    total_amount: amount,
    payouts,
    timestamp: ts,
  };
  royaltyDistributions.push(dist);

  return res.json({
    message: `Distribusi ${amount} PI melalui "${contract.name}" berhasil dikirim ke ${payouts.length} penerima.`,
    distribution: dist,
  });
});

// ---------------------------------------------------------------------------
// 19. Performance Stress Benchmark Simulator (performance_optimizer.py)
// ---------------------------------------------------------------------------
app.post('/api/benchmark/run', (req, res) => {
  const op = String(req.body?.operation || 'sha256').trim();
  const iterations = Math.max(20, Math.min(2000, Math.floor(Number(req.body?.iterations) || 250)));
  const validOps = ['sha256', 'strkey_validate', 'ed25519_keygen', 'scp_quorum'];
  if (!validOps.includes(op)) {
    return res.status(400).json({ error: 'Operasi benchmark tidak valid.' });
  }
  const effectiveIterations = op === 'ed25519_keygen' ? Math.min(iterations, 120) : iterations;
  const sampleAddr = Array.from(accountsByAddress.keys())[0] || '';
  const latencies = [];
  const startTotal = process.hrtime.bigint();

  for (let i = 0; i < effectiveIterations; i++) {
    const t0 = process.hrtime.bigint();
    if (op === 'sha256') {
      sha256(`pinexus-bench-${i}-${startTotal}`);
    } else if (op === 'strkey_validate') {
      isValidStellarAddress(sampleAddr);
    } else if (op === 'ed25519_keygen') {
      crypto.generateKeyPairSync('ed25519');
    } else if (op === 'scp_quorum') {
      const n = Math.max(4, nodes.size);
      const f = Math.floor((n - 1) / 3);
      const _q = n - f;
      void _q;
      crypto.createHash('sha256').update(`${n}:${f}:${i}`).digest('hex');
    }
    const elapsedMs = Number(process.hrtime.bigint() - t0) / 1e6;
    latencies.push(elapsedMs);
  }

  const totalMs = Number(process.hrtime.bigint() - startTotal) / 1e6;
  const sorted = [...latencies].sort((a, b) => a - b);
  const pct = (p) => sorted[Math.min(sorted.length - 1, Math.floor(p * sorted.length))] || 0;
  const mem = process.memoryUsage();

  // Build 8-bucket histogram
  const maxLat = Math.max(0.001, sorted[sorted.length - 1] || 0.001);
  const buckets = Array.from({ length: 8 }, (_, idx) => ({
    label: `${((idx / 8) * maxLat).toFixed(3)}ms`,
    count: 0,
  }));
  for (const val of latencies) {
    const bIdx = Math.min(7, Math.floor((val / maxLat) * 8));
    buckets[bIdx].count += 1;
  }

  return res.json({
    operation: op,
    iterations: effectiveIterations,
    total_ms: Number(totalMs.toFixed(2)),
    ops_per_sec: Number(((effectiveIterations / Math.max(0.001, totalMs)) * 1000).toFixed(0)),
    p50_ms: Number(pct(0.5).toFixed(4)),
    p95_ms: Number(pct(0.95).toFixed(4)),
    p99_ms: Number(pct(0.99).toFixed(4)),
    heap_mb: Number((mem.heapUsed / 1048576).toFixed(2)),
    rss_mb: Number((mem.rss / 1048576).toFixed(2)),
    histogram: buckets,
    measured_at: new Date().toISOString(),
  });
});

// ---------------------------------------------------------------------------
// 20. Constant-Product AMM Liquidity Pools (x * y = k, 0.30% LP Fee)
// ---------------------------------------------------------------------------
function pushNetworkEvent(severity, category, title, detail) {
  networkEvents.unshift({
    id: nextEventId++,
    severity,
    category,
    title,
    detail,
    read: false,
    timestamp: new Date().toISOString(),
  });
  if (networkEvents.length > 60) networkEvents.pop();
}

function enrichAmmPool(pool) {
  const k = pool.reserve_base * pool.reserve_quote;
  const spotPrice = pool.reserve_base > 0 ? pool.reserve_quote / pool.reserve_base : 0;
  return {
    ...pool,
    invariant_k: Number(k.toFixed(2)),
    spot_price: Number(spotPrice.toFixed(4)),
    tvl_in_base: Number((pool.reserve_base * 2).toFixed(2)),
  };
}

function computeAmmSwapQuote(pool, direction, amountIn) {
  const feeMult = 1 - pool.fee_bps / 10000;
  const rIn = direction === 'base_to_quote' ? pool.reserve_base : pool.reserve_quote;
  const rOut = direction === 'base_to_quote' ? pool.reserve_quote : pool.reserve_base;
  const spotBefore = rOut / rIn;
  const amountInAfterFee = amountIn * feeMult;
  const amountOut = (rOut * amountInAfterFee) / (rIn + amountInAfterFee);
  const execPrice = amountOut / amountIn;
  const priceImpactPct = spotBefore > 0 ? Math.max(0, ((spotBefore - execPrice) / spotBefore) * 100) : 0;
  return {
    direction,
    amount_in: Number(amountIn.toFixed(4)),
    fee_amount: Number((amountIn * (pool.fee_bps / 10000)).toFixed(4)),
    amount_out: Number(amountOut.toFixed(4)),
    spot_price_before: Number(spotBefore.toFixed(4)),
    execution_price: Number(execPrice.toFixed(4)),
    price_impact_pct: Number(priceImpactPct.toFixed(3)),
    in_asset: direction === 'base_to_quote' ? pool.base_asset : pool.quote_asset,
    out_asset: direction === 'base_to_quote' ? pool.quote_asset : pool.base_asset,
  };
}

app.get('/api/amm/pools', (_req, res) => {
  return res.json(ammPools.map(enrichAmmPool));
});

app.post('/api/amm/quote', (req, res) => {
  const pool = ammPools.find((p) => p.id === String(req.body?.pool_id || ''));
  if (!pool) return res.status(404).json({ error: 'Pool AMM tidak ditemukan.' });
  const direction = req.body?.direction === 'quote_to_base' ? 'quote_to_base' : 'base_to_quote';
  const amountIn = Number(req.body?.amount_in);
  if (!Number.isFinite(amountIn) || amountIn <= 0) {
    return res.status(400).json({ error: 'Nominal swap harus lebih dari 0.' });
  }
  return res.json(computeAmmSwapQuote(pool, direction, amountIn));
});

app.post('/api/amm/swap', (req, res) => {
  const pool = ammPools.find((p) => p.id === String(req.body?.pool_id || ''));
  if (!pool) return res.status(404).json({ error: 'Pool AMM tidak ditemukan.' });
  const direction = req.body?.direction === 'quote_to_base' ? 'quote_to_base' : 'base_to_quote';
  const amountIn = Number(req.body?.amount_in);
  const address = String(req.body?.address || '').trim();
  if (!Number.isFinite(amountIn) || amountIn <= 0) {
    return res.status(400).json({ error: 'Nominal swap harus lebih dari 0.' });
  }

  const acc = address ? accountsByAddress.get(address) : null;
  const quote = computeAmmSwapQuote(pool, direction, amountIn);

  if (acc) {
    ensureAssetBalances(acc);
    if ((acc.balances[quote.in_asset] || 0) < amountIn) {
      return res.status(400).json({ error: `Saldo ${quote.in_asset} tidak mencukupi untuk swap AMM.` });
    }
    acc.balances[quote.in_asset] = Number(((acc.balances[quote.in_asset] || 0) - amountIn).toFixed(4));
    acc.balances[quote.out_asset] = Number(((acc.balances[quote.out_asset] || 0) + quote.amount_out).toFixed(4));
    acc.balance = acc.balances.PI;
  }

  if (direction === 'base_to_quote') {
    pool.reserve_base = Number((pool.reserve_base + amountIn).toFixed(4));
    pool.reserve_quote = Number(Math.max(0.0001, pool.reserve_quote - quote.amount_out).toFixed(4));
    pool.volume_base = Number((pool.volume_base + amountIn).toFixed(4));
  } else {
    pool.reserve_quote = Number((pool.reserve_quote + amountIn).toFixed(4));
    pool.reserve_base = Number(Math.max(0.0001, pool.reserve_base - quote.amount_out).toFixed(4));
    pool.volume_base = Number((pool.volume_base + quote.amount_out).toFixed(4));
  }
  pool.swaps_count += 1;

  pushNetworkEvent(
    'info',
    'Likuiditas',
    `Swap AMM ${pool.pair}`,
    `${quote.amount_in} ${quote.in_asset} → ${quote.amount_out} ${quote.out_asset} (dampak harga ${quote.price_impact_pct}%).`
  );

  return res.json({
    message: `Swap ${quote.amount_in} ${quote.in_asset} → ${quote.amount_out} ${quote.out_asset} berhasil dieksekusi.`,
    quote,
    pool: enrichAmmPool(pool),
  });
});

app.post('/api/amm/add-liquidity', (req, res) => {
  const pool = ammPools.find((p) => p.id === String(req.body?.pool_id || ''));
  if (!pool) return res.status(404).json({ error: 'Pool AMM tidak ditemukan.' });
  const baseAmt = Number(req.body?.amount_base);
  if (!Number.isFinite(baseAmt) || baseAmt <= 0) {
    return res.status(400).json({ error: 'Nominal likuiditas harus lebih dari 0.' });
  }
  const ratio = pool.reserve_quote / pool.reserve_base;
  const quoteAmt = Number((baseAmt * ratio).toFixed(4));
  const mintedLp = Number(((baseAmt / pool.reserve_base) * pool.total_lp_shares).toFixed(4));

  pool.reserve_base = Number((pool.reserve_base + baseAmt).toFixed(4));
  pool.reserve_quote = Number((pool.reserve_quote + quoteAmt).toFixed(4));
  pool.total_lp_shares = Number((pool.total_lp_shares + mintedLp).toFixed(4));

  pushNetworkEvent(
    'info',
    'Likuiditas',
    `Tambah Likuiditas ${pool.pair}`,
    `+${baseAmt} ${pool.base_asset} & +${quoteAmt} ${pool.quote_asset} (+${mintedLp} LP).`
  );

  return res.json({
    message: `Berhasil menambahkan ${baseAmt} ${pool.base_asset} + ${quoteAmt} ${pool.quote_asset} (+${mintedLp} token LP).`,
    minted_lp: mintedLp,
    quote_added: quoteAmt,
    pool: enrichAmmPool(pool),
  });
});

// ---------------------------------------------------------------------------
// 21. Event Log Center & Signed Webhook Simulator (event_log.py)
// ---------------------------------------------------------------------------
function isSafeWebhookUrl(rawUrl) {
  try {
    const u = new URL(String(rawUrl || '').trim());
    if (u.protocol !== 'https:' && u.protocol !== 'http:') return false;
    const host = u.hostname.toLowerCase();
    if (
      host === 'localhost' ||
      host === '127.0.0.1' ||
      host === '0.0.0.0' ||
      host === '::1' ||
      host.endsWith('.local') ||
      /^10\./.test(host) ||
      /^192\.168\./.test(host) ||
      /^172\.(1[6-9]|2\d|3[01])\./.test(host) ||
      host === '169.254.169.254'
    ) {
      return false;
    }
    return true;
  } catch {
    return false;
  }
}

app.get('/api/events', (req, res) => {
  const severity = String(req.query?.severity || '').trim().toLowerCase();
  const list = severity && severity !== 'all'
    ? networkEvents.filter((e) => e.severity === severity)
    : networkEvents;
  return res.json({
    unread_count: networkEvents.filter((e) => !e.read).length,
    events: list,
  });
});

app.post('/api/events/read-all', (_req, res) => {
  for (const ev of networkEvents) ev.read = true;
  return res.json({ message: 'Seluruh notifikasi ditandai sudah dibaca.', unread_count: 0 });
});

app.get('/api/webhooks', (_req, res) => {
  return res.json({
    subscriptions: webhookSubscriptions.map((w) => ({
      id: w.id,
      name: w.name,
      url: w.url,
      event_type: w.event_type,
      secret_preview: `${w.secret.slice(0, 6)}••••••`,
      created_at: w.created_at,
    })),
    deliveries: webhookDeliveries.slice(0, 20),
  });
});

app.post('/api/webhooks', (req, res) => {
  const name = String(req.body?.name || '').trim();
  const url = String(req.body?.url || '').trim();
  const eventType = String(req.body?.event_type || 'transfer.created').trim();

  if (!name) return res.status(400).json({ error: 'Nama webhook wajib diisi.' });
  if (!isSafeWebhookUrl(url)) {
    return res.status(400).json({
      error: 'URL webhook harus menggunakan HTTP/HTTPS publik (alamat privat/loopback ditolak).',
    });
  }
  const secret = crypto.randomBytes(18).toString('hex');
  const sub = {
    id: nextWebhookId++,
    name,
    url,
    event_type: eventType,
    secret,
    created_at: new Date().toISOString(),
  };
  webhookSubscriptions.push(sub);
  pushNetworkEvent('info', 'Webhook', `Langganan Webhook "${name}"`, `Terdaftar untuk event ${eventType}.`);
  return res.status(201).json({
    message: `Webhook "${name}" dibuat dengan kunci penandatangan HMAC-SHA256.`,
    subscription: {
      id: sub.id,
      name: sub.name,
      url: sub.url,
      event_type: sub.event_type,
      secret_preview: `${sub.secret.slice(0, 6)}••••••`,
      created_at: sub.created_at,
    },
  });
});

app.post('/api/webhooks/:id/test', (req, res) => {
  const id = Number(req.params.id);
  const sub = webhookSubscriptions.find((w) => w.id === id);
  if (!sub) return res.status(404).json({ error: 'Webhook tidak ditemukan.' });

  const ts = new Date().toISOString();
  const payload = JSON.stringify({
    event: sub.event_type,
    service: 'pi-nexus-autonomous-banking-network',
    timestamp: ts,
    data: { block_height: blocks.length, total_accounts: accountsById.size },
  });
  const signature = crypto.createHmac('sha256', sub.secret).update(payload).digest('hex');

  const delivery = {
    id: webhookDeliveries.length + 1,
    webhook_name: sub.name,
    event_type: sub.event_type,
    signature_header: `sha256=${signature.slice(0, 20)}...`,
    status: 'simulated_ok',
    timestamp: ts,
  };
  webhookDeliveries.unshift(delivery);
  if (webhookDeliveries.length > 30) webhookDeliveries.pop();

  pushNetworkEvent('info', 'Webhook', `Uji Pengiriman "${sub.name}"`, `Payload bertanda tangan HMAC-SHA256 dibuat.`);
  return res.json({
    message: `Uji payload webhook bertanda tangan HMAC-SHA256 untuk "${sub.name}" berhasil dibuat.`,
    delivery,
    payload_preview: payload,
  });
});

app.delete('/api/webhooks/:id', (req, res) => {
  const id = Number(req.params.id);
  const idx = webhookSubscriptions.findIndex((w) => w.id === id);
  if (idx === -1) return res.status(404).json({ error: 'Webhook tidak ditemukan.' });
  const [removed] = webhookSubscriptions.splice(idx, 1);
  return res.json({ message: `Webhook "${removed.name}" dihapus.` });
});

// ---------------------------------------------------------------------------
// 22. Portable Sanitized Backup Export & System Health Overview
// ---------------------------------------------------------------------------
app.get('/api/system/export-backup', (_req, res) => {
  const snap = serializeState();
  // Never export user password hashes or raw webhook secrets in portable backups
  snap.users = snap.users.map(([id, u]) => [id, sanitizeUser(u)]);
  snap.webhookSubscriptions = (snap.webhookSubscriptions || []).map((w) => ({
    id: w.id,
    name: w.name,
    url: w.url,
    event_type: w.event_type,
    secret_preview: w.secret ? `${String(w.secret).slice(0, 6)}••••••` : '',
    created_at: w.created_at,
  }));
  res.setHeader('Content-Type', 'application/json; charset=utf-8');
  res.setHeader('Content-Disposition', 'attachment; filename="pinexus-backup.json"');
  return res.send(JSON.stringify(snap, null, 2));
});

// ---------------------------------------------------------------------------
// 23. Founder Wallet & Genesis Authority Registry (KOSASIH)
// ---------------------------------------------------------------------------
function getPiMainnetStatus() {
  const apiKeySet = Boolean(String(process.env.PI_NETWORK_API_KEY || '').trim());
  const horizonUrl = String(process.env.PI_HORIZON_URL || '').trim();
  return {
    network: FOUNDER_NETWORK,
    asset: 'PI',
    composition: '100% PI Mainnet',
    connection_mode: apiKeySet ? 'configured' : 'local_ledger',
    api_key_configured: apiKeySet,
    horizon_configured: Boolean(horizonUrl),
    strkey_spec: 'SEP-23 Ed25519 (G..., 56 karakter, CRC16-XModem)',
    note: apiKeySet
      ? 'Konfigurasi PI_NETWORK_API_KEY terdeteksi di server.'
      : 'Berjalan pada mode buku besar Pi Mainnet lokal penuh; tambahkan PI_NETWORK_API_KEY & PI_HORIZON_URL untuk koneksi jaringan eksternal.',
  };
}

function checkFounderClaimGuard(req, res) {
  if (!founderProfile.linked_user_id) return true;
  const authHeader = req.headers.authorization || '';
  const parts = authHeader.split(' ');
  if (parts.length !== 2 || parts[0] !== 'Bearer') {
    res.status(401).json({ error: 'Dompet Founder sudah ditautkan. Masuk dengan akun Founder untuk bertransaksi.' });
    return false;
  }
  try {
    const payload = jwt.verify(parts[1], JWT_SECRET);
    const user = users.get(payload.sub);
    if (!user || (payload.tv || 0) !== (user.token_version || 0)) {
      res.status(401).json({ error: 'Sesi Founder tidak valid atau telah kedaluwarsa.' });
      return false;
    }
    if (user.id !== founderProfile.linked_user_id) {
      res.status(403).json({ error: 'Hanya pemilik akun Founder yang tertaut yang dapat menggerakkan dana ini.' });
      return false;
    }
    req.user = user;
    return true;
  } catch {
    res.status(401).json({ error: 'Token otorisasi tidak valid.' });
    return false;
  }
}

function csvSafeCell(value) {
  const s = String(value ?? '');
  const trimmed = s.length > 0 && /^[=+\-@\t\r]/.test(s) ? `'${s}` : s;
  return `"${trimmed.replaceAll('"', '""')}"`;
}

app.get('/api/pi-mainnet/status', (_req, res) => {
  return res.json({
    ...getPiMainnetStatus(),
    founder_wallet: founderProfile.wallet_address,
    payment_uri: `pi://pay?to=${founderProfile.wallet_address}`,
  });
});

app.get('/api/founder', (_req, res) => {
  const acc = accountsByAddress.get(founderProfile.wallet_address);
  const balances = acc ? ensureAssetBalances(acc) : { PI: 0, USD: 0, ETH: 0 };
  const piValueUsd = Number((balances.PI * 31.41).toFixed(2));
  const otherValueUsd = Number((balances.USD + balances.ETH * 3141.5).toFixed(2));
  const totalValueUsd = piValueUsd + otherValueUsd;
  const piSharePct = totalValueUsd > 0 ? Number(((piValueUsd / totalValueUsd) * 100).toFixed(2)) : 100;

  const recentTx = transactions
    .filter(
      (t) =>
        t.sender_address === founderProfile.wallet_address ||
        t.receiver_address === founderProfile.wallet_address
    )
    .slice(-12)
    .reverse();

  return res.json({
    mainnet: getPiMainnetStatus(),
    founder: {
      name: founderProfile.name,
      email: founderProfile.email,
      role: founderProfile.role,
      network: FOUNDER_NETWORK,
      wallet_address: founderProfile.wallet_address,
      payment_uri: `pi://pay?to=${founderProfile.wallet_address}`,
      strkey_valid: isValidStellarAddress(founderProfile.wallet_address),
      address_format: 'Stellar Consensus Protocol (SCP) StrKey Ed25519',
      account_id: founderProfile.account_id,
      did_id: founderProfile.did_id,
      genesis_tx_hash: founderProfile.genesis_tx_hash,
      genesis_allocation_pi: founderProfile.genesis_allocation_pi,
      verified: founderProfile.verified,
      linked_user_id: founderProfile.linked_user_id,
      established_at: founderProfile.established_at,
      balances,
      pi_share_pct: piSharePct,
      is_pure_pi_mainnet: balances.USD === 0 && balances.ETH === 0 && balances.PI >= 0,
    },
    stats: {
      royalty_contracts: royaltyContracts.filter((c) =>
        c.recipients.some((r) => r.address === founderProfile.wallet_address)
      ).length,
      vesting_schedules: vestingSchedules.filter(
        (v) => v.beneficiary_address === founderProfile.wallet_address
      ).length,
      decrees_count: founderDecrees.length,
      open_invoices: invoices.filter(
        (i) => i.recipient_address === founderProfile.wallet_address && i.status === 'open'
      ).length,
      total_tx_count: transactions.filter(
        (t) =>
          t.sender_address === founderProfile.wallet_address ||
          t.receiver_address === founderProfile.wallet_address
      ).length,
    },
    recent_transactions: recentTx,
    decrees: [...founderDecrees].reverse(),
  });
});

app.post('/api/founder/transfer', (req, res) => {
  if (!checkFounderClaimGuard(req, res)) return;
  const founderAcc = accountsByAddress.get(founderProfile.wallet_address);
  if (!founderAcc) return res.status(404).json({ error: 'Dompet Founder belum diinisialisasi.' });

  const toAddress = String(req.body?.to_address || '').trim();
  const amount = Number(req.body?.amount);
  const memo = String(req.body?.memo || '').trim().slice(0, 80);

  if (!isValidStellarAddress(toAddress)) {
    return res.status(400).json({ error: 'Alamat tujuan harus berformat Stellar SCP StrKey (G..., 56 karakter valid).' });
  }
  if (toAddress === founderAcc.address) {
    return res.status(400).json({ error: 'Alamat tujuan tidak boleh sama dengan Dompet Founder.' });
  }
  if (!Number.isFinite(amount) || amount <= 0) {
    return res.status(400).json({ error: 'Nominal transfer PI Mainnet harus lebih dari 0.' });
  }

  const receiver = accountsByAddress.get(toAddress);
  if (!receiver) {
    return res.status(404).json({ error: 'Akun penerima tidak ditemukan di buku besar jaringan.' });
  }

  ensureAssetBalances(founderAcc);
  ensureAssetBalances(receiver);
  if (founderAcc.balances.PI < amount) {
    return res.status(400).json({ error: 'Saldo PI Mainnet pada Dompet Founder tidak mencukupi.' });
  }

  founderAcc.balances.PI = Number((founderAcc.balances.PI - amount).toFixed(4));
  founderAcc.balance = founderAcc.balances.PI;
  receiver.balances.PI = Number((receiver.balances.PI + amount).toFixed(4));
  receiver.balance = receiver.balances.PI;

  const ts = new Date().toISOString();
  const tx = {
    id: nextTxId++,
    sender_id: founderAcc.id,
    sender_address: founderAcc.address,
    receiver_id: receiver.id,
    receiver_address: receiver.address,
    amount: Number(amount.toFixed(4)),
    currency_id: 1,
    currency: 'PI',
    network: FOUNDER_NETWORK,
    memo: memo || `Transfer Pi Mainnet dari ${FOUNDER_NAME}`,
    status: 'confirmed',
    timestamp: ts,
    tx_hash: sha256(`founder-tx:${founderAcc.address}:${receiver.address}:${amount}:${ts}`),
  };
  transactions.push(tx);
  createBlock([tx]);

  pushNetworkEvent(
    'info',
    'Pi Mainnet',
    `Transfer Founder ${tx.amount} PI`,
    `${FOUNDER_NAME} → ${receiver.owner_name || receiver.username} (${tx.memo}).`
  );

  return res.status(201).json({
    message: `Transfer ${tx.amount} PI Mainnet dari Dompet Founder berhasil difinalisasi.`,
    transaction: tx,
    founder_balance_pi: founderAcc.balances.PI,
    receiver_balance_pi: receiver.balances.PI,
  });
});

app.post('/api/founder/deposit', (req, res) => {
  if (!checkFounderClaimGuard(req, res)) return;
  const founderAcc = accountsByAddress.get(founderProfile.wallet_address);
  if (!founderAcc) return res.status(404).json({ error: 'Dompet Founder belum diinisialisasi.' });

  const amount = Number(req.body?.amount);
  const memo = String(req.body?.memo || '').trim().slice(0, 80);
  if (!Number.isFinite(amount) || amount <= 0) {
    return res.status(400).json({ error: 'Nominal setor PI Mainnet harus lebih dari 0.' });
  }

  ensureAssetBalances(founderAcc);
  founderAcc.balances.PI = Number((founderAcc.balances.PI + amount).toFixed(4));
  founderAcc.balance = founderAcc.balances.PI;

  const ts = new Date().toISOString();
  const tx = {
    id: nextTxId++,
    sender_id: null,
    sender_address: 'PI_MAINNET_INFLOW',
    receiver_id: founderAcc.id,
    receiver_address: founderAcc.address,
    amount: Number(amount.toFixed(4)),
    currency_id: 1,
    currency: 'PI',
    network: FOUNDER_NETWORK,
    memo: memo || 'Setoran Likuiditas Pi Mainnet Founder',
    status: 'confirmed',
    timestamp: ts,
    tx_hash: sha256(`founder-deposit:${founderAcc.address}:${amount}:${ts}`),
  };
  transactions.push(tx);
  createBlock([tx]);

  pushNetworkEvent(
    'info',
    'Pi Mainnet',
    `Setoran Founder +${tx.amount} PI`,
    `Saldo aktif Dompet Founder kini ${founderAcc.balances.PI} PI.`
  );

  return res.status(201).json({
    message: `Setoran ${tx.amount} PI Mainnet berhasil ditambahkan ke Dompet Founder.`,
    transaction: tx,
    founder_balance_pi: founderAcc.balances.PI,
  });
});

app.get('/api/founder/statement', (req, res) => {
  const format = String(req.query?.format || 'csv').toLowerCase();
  const rows = transactions
    .filter(
      (t) =>
        t.sender_address === founderProfile.wallet_address ||
        t.receiver_address === founderProfile.wallet_address
    )
    .slice()
    .reverse();

  if (format === 'json') {
    res.setHeader('Content-Type', 'application/json; charset=utf-8');
    res.setHeader('Content-Disposition', 'attachment; filename="kosasih-founder-pi-mainnet-statement.json"');
    return res.send(
      JSON.stringify(
        {
          founder: FOUNDER_NAME,
          email: FOUNDER_EMAIL,
          network: FOUNDER_NETWORK,
          wallet_address: founderProfile.wallet_address,
          exported_at: new Date().toISOString(),
          transactions: rows,
        },
        null,
        2
      )
    );
  }

  const header = ['ID', 'Timestamp', 'Direction', 'Counterparty', 'Amount', 'Asset', 'Status', 'Memo', 'TxHash'];
  const csvLines = [header.map(csvSafeCell).join(',')];
  for (const t of rows) {
    const isOut = t.sender_address === founderProfile.wallet_address;
    csvLines.push(
      [
        t.id,
        t.timestamp,
        isOut ? 'OUT' : 'IN',
        isOut ? t.receiver_address : t.sender_address,
        t.amount,
        t.currency || 'PI',
        t.status || 'confirmed',
        t.memo || '',
        t.tx_hash || '',
      ]
        .map(csvSafeCell)
        .join(',')
    );
  }
  res.setHeader('Content-Type', 'text/csv; charset=utf-8');
  res.setHeader('Content-Disposition', 'attachment; filename="kosasih-founder-pi-mainnet-statement.csv"');
  return res.send(csvLines.join('\n'));
});

app.post('/api/founder/claim', requireAuth, (req, res) => {
  if (String(req.user.email || '').toLowerCase() !== FOUNDER_EMAIL.toLowerCase()) {
    return res.status(403).json({
      error: `Hanya akun terautentikasi dengan email Founder resmi (${FOUNDER_EMAIL}) yang dapat menautkan Dompet Founder.`,
    });
  }
  const acc = accountsByAddress.get(founderProfile.wallet_address);
  if (!acc) return res.status(404).json({ error: 'Dompet Founder belum diinisialisasi.' });

  founderProfile.linked_user_id = req.user.id;
  acc.user_id = req.user.id;
  req.user.is_founder = true;

  logCompliance('FOUNDER', `Dompet Founder ditautkan ke pengguna ${req.user.username}`, req.user.email);
  pushNetworkEvent(
    'info',
    'Founder',
    'Akun Founder Terverifikasi & Ditautkan',
    `${FOUNDER_NAME} (${FOUNDER_EMAIL}) menautkan akun ke Dompet Genesis ${founderProfile.wallet_address.slice(0, 10)}...`
  );

  return res.json({
    message: `Dompet Founder ${FOUNDER_NAME} berhasil ditautkan ke akun ${req.user.email}.`,
    founder_wallet_address: founderProfile.wallet_address,
    user: sanitizeUser(req.user),
  });
});

app.post('/api/founder/decrees', requireAuth, (req, res) => {
  if (String(req.user.email || '').toLowerCase() !== FOUNDER_EMAIL.toLowerCase()) {
    return res.status(403).json({
      error: `Hanya Founder resmi (${FOUNDER_EMAIL}) yang dapat menerbitkan dekrit jaringan.`,
    });
  }
  const title = String(req.body?.title || '').trim();
  const content = String(req.body?.content || '').trim();
  if (!title || !content) {
    return res.status(400).json({ error: 'Judul dan isi dekrit wajib diisi.' });
  }
  const ts = new Date().toISOString();
  const code = `GEN-${String(nextDecreeId).padStart(3, '0')}`;
  const decree = {
    id: nextDecreeId++,
    code,
    title: title.slice(0, 120),
    content: content.slice(0, 1000),
    issued_by: FOUNDER_NAME,
    issuer_email: FOUNDER_EMAIL,
    issuer_address: founderProfile.wallet_address,
    seal_hash: sha256(`${code}:${founderProfile.wallet_address}:${content}:${ts}`),
    created_at: ts,
  };
  founderDecrees.push(decree);
  pushNetworkEvent('info', 'Founder', `Dekrit ${code}: ${decree.title}`, `Diterbitkan oleh ${FOUNDER_NAME}.`);
  return res.status(201).json({
    message: `Dekrit ${code} berhasil diterbitkan dengan segel SHA-256.`,
    decree,
  });
});

// ---------------------------------------------------------------------------
// 24. Programmable Token Vesting & Time-Lock Vaults
// ---------------------------------------------------------------------------
function enrichVestingSchedule(v) {
  const dayMs = 86400000;
  const startMs = new Date(v.start_time).getTime();
  const realElapsedDays = Math.max(0, (Date.now() - startMs) / dayMs);
  const effectiveElapsedDays = realElapsedDays + (Number(v.simulated_extra_days) || 0);
  const cliff = Math.max(0, Number(v.cliff_days) || 0);
  const duration = Math.max(1, Number(v.duration_days) || 1);
  const total = Number(v.total_amount) || 0;
  const claimed = Number(v.claimed_amount) || 0;

  let unlocked = 0;
  if (effectiveElapsedDays >= duration) {
    unlocked = total;
  } else if (effectiveElapsedDays >= cliff) {
    unlocked = total * (effectiveElapsedDays / duration);
  }
  unlocked = Number(Math.min(total, Math.max(claimed, unlocked)).toFixed(4));
  const claimable = Number(Math.max(0, unlocked - claimed).toFixed(4));
  const locked = Number(Math.max(0, total - unlocked).toFixed(4));
  const progressPct = total > 0 ? Number(Math.min(100, (unlocked / total) * 100).toFixed(1)) : 0;

  let status = 'vesting';
  if (claimed >= total - 0.0001) status = 'completed';
  else if (effectiveElapsedDays < cliff) status = 'cliff_locked';

  return {
    ...v,
    elapsed_days: Number(effectiveElapsedDays.toFixed(1)),
    unlocked_amount: unlocked,
    claimable_amount: claimable,
    locked_amount: locked,
    progress_pct: progressPct,
    status,
  };
}

app.get('/api/vesting', (_req, res) => {
  const items = vestingSchedules.map(enrichVestingSchedule).reverse();
  const summary = {
    total_locked: Number(items.reduce((s, x) => s + x.locked_amount, 0).toFixed(2)),
    total_claimable: Number(items.reduce((s, x) => s + x.claimable_amount, 0).toFixed(2)),
    total_claimed: Number(items.reduce((s, x) => s + Number(x.claimed_amount || 0), 0).toFixed(2)),
    count: items.length,
  };
  return res.json({ summary, schedules: items });
});

app.post('/api/vesting', (req, res) => {
  const label = String(req.body?.label || '').trim();
  const beneficiaryAddress = String(req.body?.beneficiary_address || '').trim();
  const sourceAddress = String(req.body?.source_address || '').trim();
  const totalAmount = Number(req.body?.total_amount);
  const cliffDays = Number(req.body?.cliff_days ?? 30);
  const durationDays = Number(req.body?.duration_days ?? 180);

  if (!label) return res.status(400).json({ error: 'Nama jadwal vesting wajib diisi.' });
  if (!isValidStellarAddress(beneficiaryAddress) || !accountsByAddress.has(beneficiaryAddress)) {
    return res.status(400).json({ error: 'Alamat penerima vesting SCP tidak valid atau belum terdaftar.' });
  }
  if (!Number.isFinite(totalAmount) || totalAmount <= 0) {
    return res.status(400).json({ error: 'Total alokasi vesting harus lebih dari 0.' });
  }
  if (!Number.isFinite(cliffDays) || cliffDays < 0) {
    return res.status(400).json({ error: 'Masa cliff tidak boleh negatif.' });
  }
  if (!Number.isFinite(durationDays) || durationDays <= 0 || durationDays < cliffDays) {
    return res.status(400).json({ error: 'Durasi total vesting harus >= masa cliff dan > 0 hari.' });
  }

  const beneficiary = accountsByAddress.get(beneficiaryAddress);
  const src = sourceAddress ? accountsByAddress.get(sourceAddress) : null;
  if (src) {
    ensureAssetBalances(src);
    if (src.balances.PI < totalAmount) {
      return res.status(400).json({ error: 'Saldo PI dompet pendana tidak mencukupi untuk mengunci vesting.' });
    }
    src.balances.PI = Number((src.balances.PI - totalAmount).toFixed(4));
    src.balance = src.balances.PI;
  }

  const now = new Date().toISOString();
  const schedule = {
    id: nextVestingId++,
    label: label.slice(0, 100),
    beneficiary_name: beneficiary.owner_name || beneficiary.username || beneficiary.user_identity,
    beneficiary_address: beneficiary.address,
    source_address: src ? src.address : founderProfile.wallet_address,
    total_amount: Number(totalAmount.toFixed(4)),
    claimed_amount: 0,
    cliff_days: Math.round(cliffDays),
    duration_days: Math.round(durationDays),
    simulated_extra_days: 0,
    start_time: now,
    created_at: now,
  };
  vestingSchedules.push(schedule);

  pushNetworkEvent(
    'info',
    'Vesting',
    `Jadwal Vesting "${schedule.label}"`,
    `${schedule.total_amount} PI dikunci (cliff ${schedule.cliff_days}h / durasi ${schedule.duration_days}h).`
  );

  return res.status(201).json({
    message: `Jadwal vesting "${schedule.label}" berhasil dibuat.`,
    schedule: enrichVestingSchedule(schedule),
  });
});

app.post('/api/vesting/:id/advance', (req, res) => {
  const id = Number(req.params.id);
  const v = vestingSchedules.find((x) => x.id === id);
  if (!v) return res.status(404).json({ error: 'Jadwal vesting tidak ditemukan.' });
  const days = Math.min(365, Math.max(1, Number(req.body?.days) || 30));
  v.simulated_extra_days = (Number(v.simulated_extra_days) || 0) + days;
  const enriched = enrichVestingSchedule(v);
  return res.json({
    message: `Simulasi waktu vesting maju +${days} hari (terbuka: ${enriched.progress_pct}%).`,
    schedule: enriched,
  });
});

app.post('/api/vesting/:id/claim', (req, res) => {
  const id = Number(req.params.id);
  const v = vestingSchedules.find((x) => x.id === id);
  if (!v) return res.status(404).json({ error: 'Jadwal vesting tidak ditemukan.' });
  const enriched = enrichVestingSchedule(v);
  if (enriched.claimable_amount <= 0) {
    return res.status(400).json({ error: 'Belum ada token PI yang dapat diklaim pada jadwal ini.' });
  }
  const beneficiary = accountsByAddress.get(v.beneficiary_address);
  if (!beneficiary) return res.status(404).json({ error: 'Dompet penerima tidak ditemukan.' });

  const claimAmt = enriched.claimable_amount;
  ensureAssetBalances(beneficiary);
  beneficiary.balances.PI = Number((beneficiary.balances.PI + claimAmt).toFixed(4));
  beneficiary.balance = beneficiary.balances.PI;
  v.claimed_amount = Number((Number(v.claimed_amount || 0) + claimAmt).toFixed(4));

  const ts = new Date().toISOString();
  const tx = {
    id: nextTxId++,
    sender_id: null,
    sender_address: v.source_address,
    receiver_id: beneficiary.id,
    receiver_address: beneficiary.address,
    amount: claimAmt,
    currency_id: 1,
    currency: 'PI',
    memo: `Klaim Vesting: ${v.label}`,
    status: 'confirmed',
    timestamp: ts,
    tx_hash: sha256(`vesting-claim:${v.id}:${claimAmt}:${ts}`),
  };
  transactions.push(tx);
  createBlock([tx]);

  pushNetworkEvent(
    'info',
    'Vesting',
    `Klaim Vesting ${claimAmt} PI`,
    `Dicairkan ke ${v.beneficiary_name} dari jadwal "${v.label}".`
  );

  return res.json({
    message: `Berhasil mengklaim ${claimAmt} PI ke ${v.beneficiary_name}.`,
    claimed: claimAmt,
    schedule: enrichVestingSchedule(v),
    tx_hash: tx.tx_hash,
  });
});

// ---------------------------------------------------------------------------
// 25. Atomic Batch Payout & Airdrop Engine (Pi Mainnet Bundled Settlement)
// ---------------------------------------------------------------------------
app.get('/api/batch', (_req, res) => {
  return res.json([...batchPayouts].reverse());
});

app.post('/api/batch/execute', (req, res) => {
  const senderAddress = String(req.body?.sender_address || founderProfile.wallet_address).trim();
  const title = String(req.body?.title || 'Batch Payout Pi Mainnet').trim().slice(0, 100);
  const rawItems = Array.isArray(req.body?.recipients) ? req.body.recipients : [];

  if (senderAddress === founderProfile.wallet_address && !checkFounderClaimGuard(req, res)) {
    return;
  }

  const sender = accountsByAddress.get(senderAddress);
  if (!sender) return res.status(404).json({ error: 'Dompet pengirim tidak ditemukan.' });
  if (rawItems.length === 0) return res.status(400).json({ error: 'Daftar penerima batch tidak boleh kosong.' });
  if (rawItems.length > 50) return res.status(400).json({ error: 'Maksimal 50 penerima per batch atomik.' });

  const validated = [];
  let totalAmount = 0;
  for (let i = 0; i < rawItems.length; i++) {
    const item = rawItems[i] || {};
    const addr = String(item.address || '').trim();
    const amt = Number(item.amount);
    const memo = String(item.memo || title).trim().slice(0, 64);

    if (!isValidStellarAddress(addr) || !accountsByAddress.has(addr)) {
      return res.status(400).json({ error: `Baris ${i + 1}: alamat SCP tidak valid atau belum terdaftar (${addr}).` });
    }
    if (addr === sender.address) {
      return res.status(400).json({ error: `Baris ${i + 1}: penerima tidak boleh sama dengan pengirim.` });
    }
    if (!Number.isFinite(amt) || amt <= 0) {
      return res.status(400).json({ error: `Baris ${i + 1}: nominal harus lebih dari 0.` });
    }
    totalAmount += amt;
    validated.push({ address: addr, amount: Number(amt.toFixed(4)), memo });
  }

  totalAmount = Number(totalAmount.toFixed(4));
  ensureAssetBalances(sender);
  if (sender.balances.PI < totalAmount) {
    return res.status(400).json({
      error: `Saldo PI tidak mencukupi untuk batch atomik (dibutuhkan ${totalAmount} PI, tersedia ${sender.balances.PI} PI).`,
    });
  }

  const ts = new Date().toISOString();
  const txList = [];
  sender.balances.PI = Number((sender.balances.PI - totalAmount).toFixed(4));
  sender.balance = sender.balances.PI;

  for (const r of validated) {
    const dst = accountsByAddress.get(r.address);
    ensureAssetBalances(dst);
    dst.balances.PI = Number((dst.balances.PI + r.amount).toFixed(4));
    dst.balance = dst.balances.PI;
    const tx = {
      id: nextTxId++,
      sender_id: sender.id,
      sender_address: sender.address,
      receiver_id: dst.id,
      receiver_address: dst.address,
      amount: r.amount,
      currency_id: 1,
      currency: 'PI',
      network: FOUNDER_NETWORK,
      memo: r.memo,
      status: 'confirmed',
      timestamp: ts,
      tx_hash: sha256(`batch:${nextBatchId}:${sender.address}:${dst.address}:${r.amount}:${ts}`),
    };
    transactions.push(tx);
    txList.push(tx);
  }

  const block = createBlock(txList);
  const receipt = {
    id: nextBatchId++,
    title,
    sender_address: sender.address,
    sender_name: sender.owner_name || sender.username || sender.user_identity,
    recipients_count: validated.length,
    total_amount: totalAmount,
    asset: 'PI',
    block_index: block.index,
    bundle_hash: sha256(`batch-bundle:${block.hash}:${totalAmount}:${validated.length}`),
    created_at: ts,
  };
  batchPayouts.push(receipt);

  pushNetworkEvent(
    'info',
    'Batch Payout',
    `${title} (${validated.length} penerima)`,
    `Total ${totalAmount} PI diselesaikan atomik dalam blok #${block.index}.`
  );

  return res.status(201).json({
    message: `Batch atomik ${validated.length} penerima (${totalAmount} PI) berhasil diselesaikan dalam blok #${block.index}.`,
    receipt,
    sender_balance_pi: sender.balances.PI,
  });
});

// ---------------------------------------------------------------------------
// 26. On-Chain Payment Requests & Pi Mainnet Invoices
// ---------------------------------------------------------------------------
app.get('/api/invoices', (_req, res) => {
  const list = [...invoices].reverse();
  const openItems = list.filter((i) => i.status === 'open');
  return res.json({
    summary: {
      total_count: list.length,
      open_count: openItems.length,
      paid_count: list.filter((i) => i.status === 'paid').length,
      open_volume_pi: Number(openItems.reduce((s, x) => s + Number(x.amount || 0), 0).toFixed(4)),
    },
    invoices: list,
  });
});

app.post('/api/invoices', (req, res) => {
  const recipientAddress = String(req.body?.recipient_address || founderProfile.wallet_address).trim();
  const amount = Number(req.body?.amount);
  const memo = String(req.body?.memo || '').trim().slice(0, 120);

  if (!isValidStellarAddress(recipientAddress) || !accountsByAddress.has(recipientAddress)) {
    return res.status(400).json({ error: 'Alamat penerima tagihan SCP tidak valid atau belum terdaftar.' });
  }
  if (!Number.isFinite(amount) || amount <= 0) {
    return res.status(400).json({ error: 'Nominal tagihan PI harus lebih dari 0.' });
  }
  if (!memo) {
    return res.status(400).json({ error: 'Keterangan tagihan wajib diisi.' });
  }

  const recipient = accountsByAddress.get(recipientAddress);
  const code = `INV-${String(nextInvoiceId).padStart(3, '0')}`;
  const inv = {
    id: nextInvoiceId++,
    code,
    recipient_name: recipient.is_founder ? `${FOUNDER_NAME} (Founder)` : recipient.owner_name || recipient.username,
    recipient_address: recipient.address,
    payer_address: null,
    amount: Number(amount.toFixed(4)),
    asset: 'PI',
    network: FOUNDER_NETWORK,
    memo,
    payment_uri: `pi://pay?to=${recipient.address}&amount=${Number(amount.toFixed(4))}&memo=${encodeURIComponent(code)}`,
    status: 'open',
    tx_hash: null,
    paid_at: null,
    created_at: new Date().toISOString(),
  };
  invoices.push(inv);

  pushNetworkEvent('info', 'Tagihan Pi', `Tagihan Baru ${code} (${inv.amount} PI)`, `${inv.memo} → ${inv.recipient_name}.`);
  return res.status(201).json({
    message: `Tagihan ${code} sebesar ${inv.amount} PI berhasil diterbitkan.`,
    invoice: inv,
  });
});

app.post('/api/invoices/:id/pay', (req, res) => {
  const id = Number(req.params.id);
  const inv = invoices.find((x) => x.id === id);
  if (!inv) return res.status(404).json({ error: 'Tagihan tidak ditemukan.' });
  if (inv.status !== 'open') return res.status(400).json({ error: `Tagihan sudah berstatus ${inv.status}.` });

  const payerAddress = String(req.body?.payer_address || '').trim();
  if (!isValidStellarAddress(payerAddress) || !accountsByAddress.has(payerAddress)) {
    return res.status(400).json({ error: 'Alamat pembayar SCP tidak valid atau belum terdaftar.' });
  }
  if (payerAddress === inv.recipient_address) {
    return res.status(400).json({ error: 'Dompet pembayar tidak boleh sama dengan penerima tagihan.' });
  }
  if (payerAddress === founderProfile.wallet_address && !checkFounderClaimGuard(req, res)) {
    return;
  }

  const payer = accountsByAddress.get(payerAddress);
  const recipient = accountsByAddress.get(inv.recipient_address);
  if (!recipient) return res.status(404).json({ error: 'Dompet penerima tagihan tidak ditemukan.' });

  ensureAssetBalances(payer);
  ensureAssetBalances(recipient);
  if (payer.balances.PI < inv.amount) {
    return res.status(400).json({ error: 'Saldo PI dompet pembayar tidak mencukupi.' });
  }

  payer.balances.PI = Number((payer.balances.PI - inv.amount).toFixed(4));
  payer.balance = payer.balances.PI;
  recipient.balances.PI = Number((recipient.balances.PI + inv.amount).toFixed(4));
  recipient.balance = recipient.balances.PI;

  const ts = new Date().toISOString();
  const tx = {
    id: nextTxId++,
    sender_id: payer.id,
    sender_address: payer.address,
    receiver_id: recipient.id,
    receiver_address: recipient.address,
    amount: inv.amount,
    currency_id: 1,
    currency: 'PI',
    network: FOUNDER_NETWORK,
    memo: `Pembayaran ${inv.code}: ${inv.memo}`.slice(0, 80),
    status: 'confirmed',
    timestamp: ts,
    tx_hash: sha256(`invoice-pay:${inv.code}:${payer.address}:${recipient.address}:${inv.amount}:${ts}`),
  };
  transactions.push(tx);
  createBlock([tx]);

  inv.status = 'paid';
  inv.payer_address = payer.address;
  inv.tx_hash = tx.tx_hash;
  inv.paid_at = ts;

  pushNetworkEvent('info', 'Tagihan Pi', `Tagihan ${inv.code} Lunas`, `${inv.amount} PI dibayar ke ${inv.recipient_name}.`);
  return res.json({
    message: `Tagihan ${inv.code} sebesar ${inv.amount} PI berhasil dilunasi.`,
    invoice: inv,
    tx_hash: tx.tx_hash,
  });
});

app.post('/api/invoices/:id/cancel', (req, res) => {
  const id = Number(req.params.id);
  const inv = invoices.find((x) => x.id === id);
  if (!inv) return res.status(404).json({ error: 'Tagihan tidak ditemukan.' });
  if (inv.status !== 'open') return res.status(400).json({ error: 'Hanya tagihan terbuka yang dapat dibatalkan.' });
  inv.status = 'cancelled';
  return res.json({ message: `Tagihan ${inv.code} dibatalkan.`, invoice: inv });
});

// ---------------------------------------------------------------------------
// 27. Verified SCP Address Book (Contacts)
// ---------------------------------------------------------------------------
app.get('/api/contacts', (_req, res) => {
  return res.json(
    [...contacts].reverse().map((c) => ({
      ...c,
      strkey_valid: isValidStellarAddress(c.address),
      is_known_account: accountsByAddress.has(c.address),
    }))
  );
});

app.post('/api/contacts', (req, res) => {
  const label = String(req.body?.label || '').trim().slice(0, 64);
  const address = String(req.body?.address || '').trim();
  const category = String(req.body?.category || 'Mitra').trim().slice(0, 24);
  const note = String(req.body?.note || '').trim().slice(0, 120);

  if (!label) return res.status(400).json({ error: 'Nama kontak wajib diisi.' });
  if (!isValidStellarAddress(address)) {
    return res.status(400).json({ error: 'Alamat kontak harus berformat Stellar SCP StrKey (G..., 56 karakter valid).' });
  }
  if (contacts.some((c) => c.address === address)) {
    return res.status(409).json({ error: 'Alamat SCP ini sudah tersimpan di Buku Alamat.' });
  }

  const record = {
    id: nextContactId++,
    label,
    address,
    category,
    note,
    created_at: new Date().toISOString(),
  };
  contacts.push(record);
  pushNetworkEvent('info', 'Buku Alamat', `Kontak Baru: ${label}`, `Alamat SCP ${address.slice(0, 10)}... terverifikasi CRC16-XModem.`);
  return res.status(201).json({
    message: `Kontak "${label}" berhasil disimpan dan diverifikasi.`,
    contact: {
      ...record,
      strkey_valid: true,
      is_known_account: accountsByAddress.has(address),
    },
  });
});

app.delete('/api/contacts/:id', (req, res) => {
  const id = Number(req.params.id);
  const idx = contacts.findIndex((c) => c.id === id);
  if (idx === -1) return res.status(404).json({ error: 'Kontak tidak ditemukan.' });
  const [removed] = contacts.splice(idx, 1);
  return res.json({ message: `Kontak "${removed.label}" dihapus dari Buku Alamat.` });
});

// ---------------------------------------------------------------------------
// 28. Cryptographic SHA-256 Merkle Tree & Proof Verifier (blockchain.py)
// ---------------------------------------------------------------------------
function buildBlockMerkleTree(leaves) {
  const cleanLeaves = leaves.length > 0 ? leaves.map((h) => String(h)) : [sha256('EMPTY_BLOCK_LEAF')];
  const levels = [cleanLeaves];
  let current = cleanLeaves;
  while (current.length > 1) {
    const next = [];
    for (let i = 0; i < current.length; i += 2) {
      const left = current[i];
      const right = i + 1 < current.length ? current[i + 1] : left;
      next.push(sha256(`${left}:${right}`));
    }
    levels.push(next);
    current = next;
  }
  return { root: levels[levels.length - 1][0], levels };
}

function getMerkleProof(levels, leafIndex) {
  const proof = [];
  let idx = leafIndex;
  for (let l = 0; l < levels.length - 1; l++) {
    const level = levels[l];
    const isRight = idx % 2 === 1;
    const siblingIdx = isRight ? idx - 1 : Math.min(idx + 1, level.length - 1);
    proof.push({
      level: l,
      position: isRight ? 'left' : 'right',
      hash: level[siblingIdx],
    });
    idx = Math.floor(idx / 2);
  }
  return proof;
}

function verifyMerkleProof(leafHash, proof, expectedRoot) {
  let acc = String(leafHash || '');
  const steps = [{ step: 0, label: 'Leaf', hash: acc }];
  for (let i = 0; i < proof.length; i++) {
    const node = proof[i];
    if (node.position === 'left') {
      acc = sha256(`${node.hash}:${acc}`);
    } else {
      acc = sha256(`${acc}:${node.hash}`);
    }
    steps.push({ step: i + 1, label: `Level ${i + 1} (${node.position})`, hash: acc });
  }
  return { valid: acc === expectedRoot, computed_root: acc, steps };
}

function getBlockTransactions(block) {
  const ids = new Set(Array.isArray(block.transactions) ? block.transactions : []);
  return transactions.filter((t) => ids.has(t.id));
}

app.get('/api/merkle/blocks', (_req, res) => {
  const list = blocks
    .slice()
    .reverse()
    .map((b) => {
      const txs = getBlockTransactions(b);
      const leaves = txs.map((t) => t.tx_hash || sha256(`tx:${t.id}:${t.amount}`));
      const tree = buildBlockMerkleTree(leaves);
      return {
        index: b.index,
        hash: b.hash,
        previous_hash: b.previous_hash,
        transaction_count: txs.length,
        merkle_root: tree.root,
        timestamp: b.timestamp,
      };
    });
  return res.json(list);
});

app.get('/api/merkle/blocks/:index', (req, res) => {
  const index = Number(req.params.index);
  const block = blocks.find((b) => b.index === index);
  if (!block) return res.status(404).json({ error: 'Blok tidak ditemukan.' });

  const txs = getBlockTransactions(block);
  const leafItems =
    txs.length > 0
      ? txs.map((t) => ({
          tx_id: t.id,
          memo: t.memo || '-',
          amount: t.amount,
          currency: t.currency || 'PI',
          hash: t.tx_hash || sha256(`tx:${t.id}:${t.amount}`),
        }))
      : [{ tx_id: null, memo: 'Blok kosong (Genesis/Empty)', amount: 0, currency: 'PI', hash: sha256('EMPTY_BLOCK_LEAF') }];

  const tree = buildBlockMerkleTree(leafItems.map((x) => x.hash));
  const selectedIdx = Math.min(leafItems.length - 1, Math.max(0, Number(req.query?.leaf) || 0));
  const proof = getMerkleProof(tree.levels, selectedIdx);

  return res.json({
    block_index: block.index,
    block_hash: block.hash,
    previous_hash: block.previous_hash,
    merkle_root: tree.root,
    levels_count: tree.levels.length,
    leaves: leafItems,
    selected_leaf_index: selectedIdx,
    selected_leaf_hash: leafItems[selectedIdx].hash,
    proof,
    tree_levels: tree.levels,
  });
});

app.post('/api/merkle/verify', (req, res) => {
  const blockIndex = Number(req.body?.block_index);
  const leafHash = String(req.body?.leaf_hash || '').trim();
  const block = blocks.find((b) => b.index === blockIndex);
  if (!block) return res.status(404).json({ error: 'Blok tidak ditemukan.' });
  if (!leafHash) return res.status(400).json({ error: 'Hash daun (tx_hash) wajib diisi.' });

  const txs = getBlockTransactions(block);
  const leaves =
    txs.length > 0
      ? txs.map((t) => t.tx_hash || sha256(`tx:${t.id}:${t.amount}`))
      : [sha256('EMPTY_BLOCK_LEAF')];
  const tree = buildBlockMerkleTree(leaves);

  const proof = Array.isArray(req.body?.proof)
    ? req.body.proof
    : (() => {
        const idx = leaves.indexOf(leafHash);
        return idx >= 0 ? getMerkleProof(tree.levels, idx) : [];
      })();

  const expectedRoot = String(req.body?.merkle_root || tree.root).trim();
  const result = verifyMerkleProof(leafHash, proof, expectedRoot);
  return res.json({
    block_index: blockIndex,
    leaf_hash: leafHash,
    expected_root: expectedRoot,
    ...result,
    proof,
  });
});

// ---------------------------------------------------------------------------
// Static frontend (Galaxy Observatory SPA)
// ---------------------------------------------------------------------------
app.use(express.static(path.join(__dirname, 'public')));

app.get('/setting.html', (_req, res) => res.redirect('/#dompet'));
app.get('/settings.html', (_req, res) => res.redirect('/#dompet'));
app.get('/dashboard.html', (_req, res) => res.redirect('/#konsensus'));
app.get('/wallet.html', (_req, res) => res.redirect('/#dompet'));
app.get('/transaction_history.html', (_req, res) => res.redirect('/#buku-besar'));
app.get('/decentralized_applications.html', (_req, res) => res.redirect('/#kriptografi'));
app.get('/gaming_interface.html', (_req, res) => res.redirect('/#observatorium'));

app.get('/', (_req, res) => {
  res.sendFile(path.join(__dirname, 'public', 'index.html'));
});

app.use((err, _req, res, _next) => {
  console.error('[server error]', err.message);
  res.status(500).json({ error: 'Internal server error' });
});

app.listen(PORT, HOST, () => {
  console.log(`Pi Nexus Autonomous Banking Network listening on http://${HOST}:${PORT}`);
});
