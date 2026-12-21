const TOKEN_KEY = 'pinexus_token';
const USER_KEY = 'pinexus_user';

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
        // ignore storage errors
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

function showMessage(elementId, text, isError = false) {
    const el = document.getElementById(elementId);
    if (!el) return;
    el.textContent = text;
    el.hidden = false;
    el.className = 'status-message ' + (isError ? 'error' : 'success');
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
        throw new Error(data.error || `Request failed (${res.status})`);
    }
    return data;
}

function appendCell(row, text, className = '') {
    const td = document.createElement('td');
    td.textContent = String(text ?? '');
    if (className) td.className = className;
    row.appendChild(td);
}

async function loadAnalytics() {
    const accountsEl = document.getElementById('stat-accounts');
    const txEl = document.getElementById('stat-transactions');
    const volumeEl = document.getElementById('stat-volume');
    const blocksEl = document.getElementById('stat-blocks');
    const nodesEl = document.getElementById('stat-nodes');
    if (!accountsEl && !txEl && !volumeEl && !blocksEl && !nodesEl) return;

    try {
        const stats = await apiFetch('/api/analytics');
        if (accountsEl) accountsEl.textContent = stats.account_count;
        if (txEl) txEl.textContent = stats.transaction_count;
        if (volumeEl) volumeEl.textContent = stats.transaction_volume;
        if (blocksEl) blocksEl.textContent = stats.block_count;
        if (nodesEl) nodesEl.textContent = stats.node_count;
    } catch {
        // leave placeholders if request fails
    }
}

async function loadDashboardTables() {
    const blocksBody = document.getElementById('blocks-table-body');
    const nodesBody = document.getElementById('nodes-table-body');
    const accountsBody = document.getElementById('accounts-table-body');

    if (blocksBody) {
        const blocks = await apiFetch('/api/blocks');
        blocksBody.replaceChildren();
        for (const block of blocks) {
            const tr = document.createElement('tr');
            appendCell(tr, block.index);
            appendCell(tr, block.hash.slice(0, 16) + '...', 'mono');
            appendCell(tr, block.previous_hash.slice(0, 16) + '...', 'mono');
            appendCell(tr, block.transaction_count);
            appendCell(tr, new Date(block.timestamp).toLocaleString());
            blocksBody.appendChild(tr);
        }
    }

    if (nodesBody) {
        const nodes = await apiFetch('/api/nodes');
        nodesBody.replaceChildren();
        for (const node of nodes) {
            const tr = document.createElement('tr');
            appendCell(tr, node.id, 'mono');
            appendCell(tr, node.name);
            appendCell(tr, node.region);
            appendCell(tr, node.status);
            nodesBody.appendChild(tr);
        }
    }

    if (accountsBody) {
        const accounts = await apiFetch('/api/accounts');
        accountsBody.replaceChildren();
        for (const account of accounts) {
            const tr = document.createElement('tr');
            appendCell(tr, account.user_identity);
            appendCell(tr, account.address, 'mono');
            appendCell(tr, account.wallet_address, 'mono');
            appendCell(tr, `${account.balance} ${account.currency}`);
            accountsBody.appendChild(tr);
        }
    }
}

async function loadTransactions(filter = 'all') {
    const body = document.getElementById('transactions-table-body');
    if (!body) return;
    const url =
        filter === 'pending'
            ? '/api/transactions/pending'
            : filter === 'confirmed'
              ? '/api/transactions/confirmed'
              : '/api/transactions';

    const list = await apiFetch(url);
    body.replaceChildren();
    if (list.length === 0) {
        const tr = document.createElement('tr');
        const td = document.createElement('td');
        td.colSpan = 6;
        td.textContent = 'No transactions found.';
        tr.appendChild(td);
        body.appendChild(tr);
        return;
    }

    for (const tx of list) {
        const tr = document.createElement('tr');
        appendCell(tr, tx.id);
        appendCell(tr, tx.sender_address, 'mono');
        appendCell(tr, tx.receiver_address, 'mono');
        appendCell(tr, `${tx.amount} ${tx.currency}`);
        appendCell(tr, tx.status);
        appendCell(tr, new Date(tx.timestamp).toLocaleString());
        body.appendChild(tr);
    }
}

async function loadDapps() {
    const listEl = document.getElementById('dapp-list');
    if (!listEl) return;
    const dapps = await apiFetch('/api/dapps');
    listEl.replaceChildren();
    for (const dapp of dapps) {
        const li = document.createElement('li');
        li.className = 'card';
        const title = document.createElement('strong');
        title.textContent = `${dapp.name} (${dapp.category} - ${dapp.status})`;
        const desc = document.createElement('p');
        desc.textContent = dapp.description;
        li.appendChild(title);
        li.appendChild(desc);
        listEl.appendChild(li);
    }
}

function updateAuthUI() {
    const statusText = document.getElementById('auth-status-text');
    const logoutBtn = document.getElementById('logout-btn');
    const usernameInput = document.getElementById('username');
    if (!statusText) return;

    const user = getStoredUser();
    if (user && getToken()) {
        statusText.textContent = `Signed in as ${user.username} (${user.email})`;
        if (logoutBtn) logoutBtn.hidden = false;
        if (usernameInput) usernameInput.value = user.username;
    } else {
        statusText.textContent = 'Not signed in.';
        if (logoutBtn) logoutBtn.hidden = true;
    }
}

document.addEventListener('DOMContentLoaded', () => {
    loadAnalytics();
    loadDashboardTables().catch(() => {});
    loadTransactions('all').catch(() => {});
    loadDapps().catch(() => {});
    updateAuthUI();

    const mineBtn = document.getElementById('mine-block-btn');
    if (mineBtn) {
        mineBtn.addEventListener('click', async () => {
            try {
                const res = await apiFetch('/api/blockchain/mine', { method: 'POST' });
                showMessage('chain-message', `Mined block #${res.block.index} (${res.block.transaction_count} transactions confirmed).`);
                await loadAnalytics();
                await loadDashboardTables();
            } catch (err) {
                showMessage('chain-message', err.message, true);
            }
        });
    }

    const validateBtn = document.getElementById('validate-chain-btn');
    if (validateBtn) {
        validateBtn.addEventListener('click', async () => {
            try {
                const res = await apiFetch('/api/blockchain/validate', { method: 'POST' });
                showMessage('chain-message', `Chain valid: ${res.valid} (${res.length} blocks).`, !res.valid);
            } catch (err) {
                showMessage('chain-message', err.message, true);
            }
        });
    }

    document.querySelectorAll('[data-tx-filter]').forEach((btn) => {
        btn.addEventListener('click', () => {
            loadTransactions(btn.getAttribute('data-tx-filter')).catch(() => {});
        });
    });

    const createAccountForm = document.getElementById('create-account-form');
    if (createAccountForm) {
        createAccountForm.addEventListener('submit', async (e) => {
            e.preventDefault();
            const identity = document.getElementById('user-identity').value.trim();
            try {
                const data = await apiFetch('/create-account', {
                    method: 'POST',
                    body: JSON.stringify({ user_identity: identity }),
                });
                const addr = data.account.address;
                showMessage('create-account-message', `Created account: ${addr} (Wallet: ${data.walletAddress})`);
                const balanceAddr = document.getElementById('balance-address');
                const depositAddr = document.getElementById('deposit-address');
                const withdrawAddr = document.getElementById('withdraw-address');
                if (balanceAddr) balanceAddr.value = addr;
                if (depositAddr) depositAddr.value = addr;
                if (withdrawAddr) withdrawAddr.value = addr;
            } catch (err) {
                showMessage('create-account-message', err.message, true);
            }
        });
    }

    const balanceForm = document.getElementById('balance-form');
    if (balanceForm) {
        balanceForm.addEventListener('submit', async (e) => {
            e.preventDefault();
            const addr = document.getElementById('balance-address').value.trim();
            try {
                const data = await apiFetch(`/get-balance?account_address=${encodeURIComponent(addr)}`);
                showMessage('user-balance', `Balance: ${data.balance} PI`);
            } catch (err) {
                showMessage('user-balance', err.message, true);
            }
        });
    }

    const depositForm = document.getElementById('deposit-form');
    if (depositForm) {
        depositForm.addEventListener('submit', async (e) => {
            e.preventDefault();
            const addr = document.getElementById('deposit-address').value.trim();
            const amount = Number(document.getElementById('deposit-amount').value);
            try {
                const data = await apiFetch('/deposit-funds', {
                    method: 'POST',
                    body: JSON.stringify({ account_address: addr, amount }),
                });
                showMessage('deposit-message', `${data.message}. New balance: ${data.balance} PI`);
            } catch (err) {
                showMessage('deposit-message', err.message, true);
            }
        });
    }

    const withdrawForm = document.getElementById('withdraw-form');
    if (withdrawForm) {
        withdrawForm.addEventListener('submit', async (e) => {
            e.preventDefault();
            const addr = document.getElementById('withdraw-address').value.trim();
            const amount = Number(document.getElementById('withdraw-amount').value);
            try {
                const data = await apiFetch('/withdraw-funds', {
                    method: 'POST',
                    body: JSON.stringify({ account_address: addr, amount }),
                });
                showMessage('withdraw-message', `${data.message}. New balance: ${data.balance} PI`);
            } catch (err) {
                showMessage('withdraw-message', err.message, true);
            }
        });
    }

    const registerForm = document.getElementById('register-form');
    if (registerForm) {
        registerForm.addEventListener('submit', async (e) => {
            e.preventDefault();
            const username = document.getElementById('reg-username').value.trim();
            const email = document.getElementById('reg-email').value.trim();
            const password = document.getElementById('reg-password').value;
            try {
                const data = await apiFetch('/api/register', {
                    method: 'POST',
                    body: JSON.stringify({ username, email, password }),
                });
                setSession(data.access_token, data.user);
                updateAuthUI();
                showMessage('register-message', `Registered ${data.user.username}. Pi address: ${data.account.address}`);
            } catch (err) {
                showMessage('register-message', err.message, true);
            }
        });
    }

    const loginForm = document.getElementById('login-form');
    if (loginForm) {
        loginForm.addEventListener('submit', async (e) => {
            e.preventDefault();
            const identifier = document.getElementById('login-identifier').value.trim();
            const password = document.getElementById('login-password').value;
            try {
                const data = await apiFetch('/api/login', {
                    method: 'POST',
                    body: JSON.stringify({ username: identifier, password }),
                });
                setSession(data.access_token, data.user);
                updateAuthUI();
                showMessage('login-message', `Signed in as ${data.user.username}.`);
            } catch (err) {
                showMessage('login-message', err.message, true);
            }
        });
    }

    const logoutBtn = document.getElementById('logout-btn');
    if (logoutBtn) {
        logoutBtn.addEventListener('click', () => {
            clearSession();
            updateAuthUI();
        });
    }

    const settingsForm = document.getElementById('settings-form');
    if (settingsForm) {
        settingsForm.addEventListener('submit', async (e) => {
            e.preventDefault();
            const username = document.getElementById('username').value.trim();
            try {
                const data = await apiFetch('/api/settings', {
                    method: 'PUT',
                    body: JSON.stringify({ username }),
                });
                setSession(getToken(), data.user);
                updateAuthUI();
                showMessage('settings-message', 'Username updated successfully.');
            } catch (err) {
                showMessage('settings-message', err.message, true);
            }
        });
    }

    document.querySelectorAll('[data-game-id]').forEach((btn) => {
        btn.addEventListener('click', () => {
            const gameId = btn.getAttribute('data-game-id');
            showMessage('game-status', `${gameId} is not yet migrated to the Node.js runtime.`);
        });
    });
});
