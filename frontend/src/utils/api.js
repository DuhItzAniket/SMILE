import axios from 'axios';

const api = axios.create({
  baseURL: '/',
  timeout: 20000,
});

api.interceptors.request.use((config) => {
  const token = localStorage.getItem('smile2_token');
  if (token) {
    config.headers.Authorization = `Bearer ${token}`;
  }
  return config;
});

api.interceptors.response.use(
  (res) => res,
  (err) => {
    if (err?.response?.status === 401 && !window.location.pathname.includes('/login')) {
      localStorage.removeItem('smile2_token');
      localStorage.removeItem('smile2_user');
      window.location.href = '/login';
    }
    return Promise.reject(err);
  }
);

export default api;
