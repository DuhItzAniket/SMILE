import axios from 'axios';
import { clearOfflineStore } from '../offline/outbox';

export const TOKEN_KEYS = {
  access: 'smile_access_token',
  refresh: 'smile_refresh_token',
  user: 'smile_user',
};

const api = axios.create({
  baseURL: '/',
  timeout: 20000,
});

export function clearSessionStorage() {
  localStorage.removeItem(TOKEN_KEYS.access);
  localStorage.removeItem(TOKEN_KEYS.refresh);
  localStorage.removeItem(TOKEN_KEYS.user);
}

export function setSessionStorage({ access_token, refresh_token, user }) {
  if (access_token) localStorage.setItem(TOKEN_KEYS.access, access_token);
  if (refresh_token) localStorage.setItem(TOKEN_KEYS.refresh, refresh_token);
  if (user) localStorage.setItem(TOKEN_KEYS.user, JSON.stringify(user));
}

export async function logoutSession() {
  const refreshToken = localStorage.getItem(TOKEN_KEYS.refresh);
  const accessToken = localStorage.getItem(TOKEN_KEYS.access);
  try {
    if (accessToken || refreshToken) {
      await axios.post(
        '/api/auth/logout',
        { refresh_token: refreshToken || null },
        {
          headers: accessToken ? { Authorization: `Bearer ${accessToken}` } : {},
          timeout: 5000,
        }
      );
    }
  } catch {
    // Proceed to clear local state even if offline
  } finally {
    clearSessionStorage();
    await clearOfflineStore();
  }
}

let refreshPromise = null;

api.interceptors.request.use((config) => {
  const token = localStorage.getItem(TOKEN_KEYS.access);
  if (token) {
    config.headers.Authorization = `Bearer ${token}`;
  }
  return config;
});

api.interceptors.response.use(
  (res) => res,
  async (err) => {
    const original = err?.config;
    const status = err?.response?.status;
    const url = original?.url || '';
    const isAuthRoute =
      url.includes('/api/auth/login') ||
      url.includes('/api/auth/refresh') ||
      url.includes('/api/auth/register') ||
      url.includes('/api/auth/change-password');

    if (status === 401 && original && !original._retry && !isAuthRoute) {
      // Avoid redundant rotation when another parallel request already refreshed localStorage
      const sentToken = String(original.headers?.Authorization || '').replace(/^Bearer\s+/i, '');
      const currentStored = localStorage.getItem(TOKEN_KEYS.access);
      if (currentStored && sentToken && currentStored !== sentToken) {
        original._retry = true;
        original.headers.Authorization = `Bearer ${currentStored}`;
        return api(original);
      }

      const refreshToken = localStorage.getItem(TOKEN_KEYS.refresh);
      if (refreshToken) {
        original._retry = true;
        try {
          if (!refreshPromise) {
            refreshPromise = axios
              .post('/api/auth/refresh', { refresh_token: refreshToken }, { timeout: 10000 })
              .then((r) => {
                setSessionStorage(r.data);
                return r.data.access_token;
              })
              .finally(() => {
                refreshPromise = null;
              });
          }
          const newAccess = await refreshPromise;
          original.headers.Authorization = `Bearer ${newAccess}`;
          return api(original);
        } catch {
          clearSessionStorage();
          if (!window.location.pathname.includes('/login')) {
            window.location.href = '/login';
          }
          return Promise.reject(err);
        }
      }
      if (!window.location.pathname.includes('/login')) {
        clearSessionStorage();
        window.location.href = '/login';
      }
    }
    return Promise.reject(err);
  }
);

export default api;
