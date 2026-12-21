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

function sha256(input) {
  return crypto.createHash('sha256').update(String(input)).digest('hex');
}

function generateWalletAddress(prefix = '0x') {
  return prefix + crypto.randomBytes(20).toString('hex');
}

function generatePiAddress() {
  return 'PI' + crypto.randomBytes(16).toString('hex').toUpperCase();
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
  genesisBlock.note = 'Genesis Block - Pi Nexus Autonomous Banking Network';

  nodes.set('node-1', {
    id: 'node-1',
    name: 'PiNexus Primary Validator',
    url: 'https://node-1.pinexus.local',
    region: 'ap-southeast-1',
    status: 'active',
    registered_at: new Date().toISOString(),
  });
  nodes.set('node-2', {
    id: 'node-2',
    name: 'QuantumNexus Relay Node',
    url: 'https://node-2.pinexus.local',
    region: 'eu-central-1',
    status: 'active',
    registered_at: new Date().toISOString(),
  });

  const treasury = {
    id: nextAccountId++,
    user_id: null,
    user_identity: 'pinexus-treasury',
    username: 'treasury',
    address: 'PI00000000000000000000000000000001',
    wallet_address: '0x0000000000000000000000000000000000000001',
    balance: 100000,
    currency_id: 1,
    created_at: new Date().toISOString(),
  };
  accountsByAddress.set(treasury.address, treasury);
  accountsByAddress.set(treasury.wallet_address, treasury);
  accountsById.set(treasury.id, treasury);

  const demoAddr = 'PI00000000000000000000000000000002';
  const demoWallet = '0x0000000000000000000000000000000000000002';
  const demoAccount = {
    id: nextAccountId++,
    user_id: null,
    user_identity: 'quantum-member',
    username: 'quantum_member',
    address: demoAddr,
    wallet_address: demoWallet,
    balance: 1250.5,
    currency_id: 1,
    created_at: new Date().toISOString(),
  };
  accountsByAddress.set(demoAddr, demoAccount);
  accountsByAddress.set(demoWallet, demoAccount);
  accountsById.set(demoAccount.id, demoAccount);

  const seedTx = {
    id: nextTxId++,
    sender_id: treasury.id,
    sender_address: treasury.address,
    receiver_id: demoAccount.id,
    receiver_address: demoAccount.address,
    amount: 1250.5,
    currency_id: 1,
    currency: 'PI',
    status: 'confirmed',
    timestamp: new Date().toISOString(),
  };
  transactions.push(seedTx);
  createBlock([seedTx]);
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

  const walletAddress = generateWalletAddress();
  const address = generatePiAddress();
  const account = {
    id: nextAccountId++,
    user_id: null,
    user_identity: userIdentity,
    username: userIdentity,
    address,
    wallet_address: walletAddress,
    balance: 0,
    currency_id: 1,
    created_at: new Date().toISOString(),
  };

  accountsByAddress.set(address, account);
  accountsByAddress.set(walletAddress, account);
  accountsById.set(account.id, account);

  return res.status(201).json({
    account: sanitizeAccount(account),
    walletAddress,
  });
});

app.post('/deposit-funds', (req, res) => {
  const accountAddress = String(req.body?.account_address || '').trim();
  const amount = Number(req.body?.amount);

  if (!accountAddress || !Number.isFinite(amount) || amount <= 0) {
    return res.status(400).json({ error: 'Valid account_address and positive amount are required' });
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
  const account = accountsByAddress.get(accountAddress);
  if (!account) {
    return res.status(404).json({ error: 'Account not found' });
  }
  return res.json({
    account_address: account.address,
    wallet_address: account.wallet_address,
    balance: Number(account.balance.toFixed(4)),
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
  const walletAddress = generateWalletAddress();
  const piAddress = generatePiAddress();
  const user = {
    id: nextUserId++,
    username,
    email,
    password_hash: passwordHash,
    wallet_address: walletAddress,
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
    wallet_address: walletAddress,
    balance: 100, // initial sandbox balance for newly registered users
    currency_id: 1,
    created_at: new Date().toISOString(),
  };
  accountsByAddress.set(piAddress, account);
  accountsByAddress.set(walletAddress, account);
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
// Static frontend (migrated from /QuantumNexusProtocol/src/frontend)
// ---------------------------------------------------------------------------
app.use(express.static(path.join(__dirname, 'public')));

app.get('/setting.html', (_req, res) => {
  res.redirect('/settings.html');
});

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
