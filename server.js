import crypto from 'node:crypto';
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
    created_at: user.created_at,
  };
}

function sanitizeAccount(account) {
  const currency = currencies.find((c) => c.id === account.currency_id) || currencies[0];
  return {
    id: account.id,
    user_id: account.user_id ?? null,
    user_identity: account.user_identity,
    username: account.username,
    address: account.address,
    wallet_address: account.wallet_address,
    balance: Number(account.balance.toFixed(4)),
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

  const accessToken = jwt.sign({ sub: user.id, username: user.username }, JWT_SECRET, {
    expiresIn: '12h',
  });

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

  const accessToken = jwt.sign({ sub: user.id, username: user.username }, JWT_SECRET, {
    expiresIn: '12h',
  });

  return res.json({
    access_token: accessToken,
    user: sanitizeUser(user),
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
// Secondary routes from imported repo stubbed per migration policy
// ---------------------------------------------------------------------------
const notMigrated = (_req, res) => res.status(501).json({ error: 'Not yet migrated' });

app.post('/api/blockchain/sync', notMigrated);
app.post('/api/create-identity', notMigrated);
app.post('/api/create-escrow', notMigrated);
app.post('/api/resolve-escrow', notMigrated);
app.post('/api/financial-advisor/getAdvice', notMigrated);
app.post('/api/financial-advisor/setGoal', notMigrated);
app.post('/scale-up', notMigrated);
app.post('/scale-down', notMigrated);
app.get('/performance-metrics', notMigrated);
app.post('/cache-data', notMigrated);
app.post('/invalidate-cache', notMigrated);

// ---------------------------------------------------------------------------
// Static frontend (Galaxy Observatory SPA)
// ---------------------------------------------------------------------------
app.use(express.static(path.join(__dirname, 'public')));

app.get('/setting.html', (_req, res) => res.redirect('/#wallet'));
app.get('/settings.html', (_req, res) => res.redirect('/#wallet'));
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
