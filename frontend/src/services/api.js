const API_BASE_URL = import.meta.env.VITE_API_URL || '/api';
const TOKEN_KEY = 'plantcare_token';

export function getAuthToken() {
  return localStorage.getItem(TOKEN_KEY);
}

export function setAuthToken(token) {
  if (token) {
    localStorage.setItem(TOKEN_KEY, token);
  } else {
    localStorage.removeItem(TOKEN_KEY);
  }
}

function authHeaders(extra = {}) {
  const token = getAuthToken();
  return token
    ? { ...extra, Authorization: `Bearer ${token}` }
    : { ...extra };
}

async function parseErrorDetail(response, fallbackMsg) {
  let msg = fallbackMsg;
  try {
    const data = await response.json();
    if (data?.detail) msg = data.detail;
  } catch (_) {
    // ignore JSON parse failure
  }
  const err = new Error(msg);
  err.status = response.status;
  return err;
}

export async function detectPlantDisease(file, lang = 'en') {
  const formData = new FormData();
  formData.append('file', file);

  const response = await fetch(`${API_BASE_URL}/predict?lang=${encodeURIComponent(lang)}`, {
    method: 'POST',
    headers: authHeaders(),
    body: formData,
  });

  if (!response.ok) {
    if (response.status === 401) {
      setAuthToken(null);
    }
    throw await parseErrorDetail(response, 'Failed to analyze plant image.');
  }

  return response.json();
}

export async function checkBackendHealth() {
  try {
    const res = await fetch(`${API_BASE_URL}/health`);
    return res.ok;
  } catch (_) {
    return false;
  }
}

export async function registerUser({ name, email, password }) {
  const response = await fetch(`${API_BASE_URL}/auth/register`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name, email, password }),
  });
  if (!response.ok) {
    throw await parseErrorDetail(response, 'Registration failed.');
  }
  const data = await response.json();
  setAuthToken(data.access_token);
  return data;
}

export async function loginUser({ email, password }) {
  const response = await fetch(`${API_BASE_URL}/auth/login`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ email, password }),
  });
  if (!response.ok) {
    throw await parseErrorDetail(response, 'Login failed.');
  }
  const data = await response.json();
  setAuthToken(data.access_token);
  return data;
}

export async function fetchCurrentUser() {
  const token = getAuthToken();
  if (!token) return null;

  const response = await fetch(`${API_BASE_URL}/auth/me`, {
    headers: authHeaders(),
  });
  if (!response.ok) {
    setAuthToken(null);
    return null;
  }
  return response.json();
}

export async function fetchHistory(limit = 50, offset = 0) {
  const response = await fetch(`${API_BASE_URL}/history?limit=${limit}&offset=${offset}`, {
    headers: authHeaders(),
  });
  if (!response.ok) {
    if (response.status === 401) setAuthToken(null);
    throw await parseErrorDetail(response, 'Failed to load scan history.');
  }
  return response.json();
}

export async function deleteHistoryItem(recordId) {
  const response = await fetch(`${API_BASE_URL}/history/${recordId}`, {
    method: 'DELETE',
    headers: authHeaders(),
  });
  if (!response.ok) {
    throw await parseErrorDetail(response, 'Failed to delete scan record.');
  }
  return response.json();
}

export async function clearHistory() {
  const response = await fetch(`${API_BASE_URL}/history`, {
    method: 'DELETE',
    headers: authHeaders(),
  });
  if (!response.ok) {
    throw await parseErrorDetail(response, 'Failed to clear scan history.');
  }
  return response.json();
}
