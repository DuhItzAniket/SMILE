import React, { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { ShieldCheck, Globe, Stethoscope, HeartHandshake, ClipboardList, BarChart3, ArrowRight } from 'lucide-react';
import api, { setSessionStorage } from '../utils/api';
import { useI18n } from '../i18n/I18nContext';

const PERSONA_STYLE = {
  chw_demo: { icon: ClipboardList, color: 'bg-teal-50 border-teal-200 hover:border-teal-400 text-teal-900' },
  parent_demo: { icon: HeartHandshake, color: 'bg-sky-50 border-sky-200 hover:border-sky-400 text-sky-900' },
  clinician_demo: { icon: Stethoscope, color: 'bg-indigo-50 border-indigo-200 hover:border-indigo-400 text-indigo-900' },
  supervisor_demo: { icon: BarChart3, color: 'bg-amber-50 border-amber-200 hover:border-amber-400 text-amber-900' },
};

export default function Login() {
  const navigate = useNavigate();
  const { t, lang, setLang, languages } = useI18n();
  const [username, setUsername] = useState('chw_demo');
  const [password, setPassword] = useState('Smile2Demo!2026');
  const [demoEnabled, setDemoEnabled] = useState(false);
  const [personas, setPersonas] = useState([]);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    api
      .get('/api/v2/auth/demo-personas')
      .then(({ data }) => {
        setDemoEnabled(Boolean(data.demo_enabled));
        setPersonas(data.personas || []);
      })
      .catch(() => {
        setDemoEnabled(false);
        setPersonas([]);
      });
  }, []);

  const doLogin = async (u, p) => {
    setError('');
    setLoading(true);
    try {
      const { data } = await api.post('/api/v2/auth/login', { username: u, password: p });
      setSessionStorage(data);
      navigate('/');
    } catch (err) {
      setError(err?.response?.data?.detail || 'Login failed. Check backend server status.');
    } finally {
      setLoading(false);
    }
  };

  const handleSubmit = (e) => {
    e.preventDefault();
    doLogin(username, password);
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-teal-950 via-slate-900 to-slate-950 flex items-center justify-center p-4">
      <div className="max-w-5xl w-full grid lg:grid-cols-5 bg-white rounded-3xl shadow-2xl overflow-hidden border border-slate-200">
        {/* Brand Panel */}
        <div className="lg:col-span-2 bg-gradient-to-br from-teal-700 to-teal-900 text-white p-8 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between mb-8">
              <span className="inline-flex items-center gap-2 text-xs font-semibold uppercase tracking-wider bg-white/15 px-3 py-1 rounded-full">
                <Globe className="w-3.5 h-3.5" /> Worldwide · v2.0.0
              </span>
              <select
                value={lang}
                onChange={(e) => setLang(e.target.value)}
                className="bg-white/15 text-white text-xs rounded-lg px-2 py-1 border border-white/25 focus:outline-none"
              >
                {languages.map((l) => (
                  <option key={l.code} value={l.code} className="text-slate-900">{l.label}</option>
                ))}
              </select>
            </div>
            <h1 className="text-3xl font-bold tracking-tight">{t('appName')}</h1>
            <p className="text-teal-100 mt-2 text-sm leading-relaxed">
              Smart Monitoring &amp; Intelligent Learning Environment — an open, FHIR R4-native,
              offline-first child development passport helping every caregiver and frontline worker
              notice early and act early.
            </p>
            <div className="mt-8 space-y-3 text-xs text-teal-50/90">
              <div className="flex items-center gap-2"><ShieldCheck className="w-4 h-4 text-teal-300" /> WHO GSED D-score / DAZ + WHO Growth Standards</div>
              <div className="flex items-center gap-2"><ShieldCheck className="w-4 h-4 text-teal-300" /> Multi-Head Stacked Monotone ONNX + Conformal Abstention</div>
              <div className="flex items-center gap-2"><ShieldCheck className="w-4 h-4 text-teal-300" /> Argon2id · JWT Rotation · Lockout · Tiered Consent</div>
              <div className="flex items-center gap-2"><ShieldCheck className="w-4 h-4 text-teal-300" /> SHA-256 Hash-Chained Audit Ledger · DHIS2 k≥5</div>
            </div>
          </div>
          <p className="text-[11px] text-teal-200/80 mt-8 border-t border-white/15 pt-4">
            Screening is decision support, not a diagnosis. Legacy hackathon metrics are excluded due to verified label leakage.
          </p>
        </div>

        {/* Auth Panel */}
        <div className="lg:col-span-3 p-8 lg:p-10">
          <h2 className="text-2xl font-bold text-slate-900">{t('loginTitle')}</h2>
          <p className="text-sm text-slate-500 mt-1">{t('loginSubtitle')}</p>

          {demoEnabled && personas.length > 0 && (
            <>
              <div className="mt-6">
                <div className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-3">
                  One-click Demo Personas
                </div>
                <div className="grid sm:grid-cols-2 gap-3">
                  {personas.map((p) => {
                    const style = PERSONA_STYLE[p.username] || PERSONA_STYLE.chw_demo;
                    const Icon = style.icon;
                    return (
                      <button
                        key={p.username}
                        type="button"
                        disabled={loading}
                        onClick={() => doLogin(p.username, 'Smile2Demo!2026')}
                        className={`flex items-start gap-3 p-3.5 rounded-2xl border text-start transition ${style.color}`}
                      >
                        <Icon className="w-5 h-5 mt-0.5 shrink-0" />
                        <div className="min-w-0">
                          <div className="font-semibold text-sm">{p.title}</div>
                          <div className="text-xs opacity-75">{p.subtitle}</div>
                        </div>
                      </button>
                    );
                  })}
                </div>
              </div>

              <div className="my-6 flex items-center gap-3 text-xs text-slate-400">
                <div className="flex-1 h-px bg-slate-200" /> or sign in manually <div className="flex-1 h-px bg-slate-200" />
              </div>
            </>
          )}

          <form onSubmit={handleSubmit} className={`space-y-4 ${demoEnabled ? '' : 'mt-6'}`}>
            <div>
              <label className="block text-xs font-semibold text-slate-600 mb-1">Username</label>
              <input
                type="text"
                value={username}
                onChange={(e) => setUsername(e.target.value)}
                className="w-full rounded-xl border border-slate-300 px-3.5 py-2.5 text-sm focus:border-teal-600 focus:ring-2 focus:ring-teal-100 outline-none"
                required
              />
            </div>
            <div>
              <label className="block text-xs font-semibold text-slate-600 mb-1">Password</label>
              <input
                type="password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                className="w-full rounded-xl border border-slate-300 px-3.5 py-2.5 text-sm focus:border-teal-600 focus:ring-2 focus:ring-teal-100 outline-none"
                required
              />
            </div>
            {error && (
              <div className="rounded-xl bg-rose-50 border border-rose-200 px-3.5 py-2.5 text-xs font-medium text-rose-700">
                {error}
              </div>
            )}
            <button type="submit" disabled={loading} className="btn-primary w-full">
              {loading ? 'Signing in…' : 'Sign in'} <ArrowRight className="w-4 h-4" />
            </button>
            {demoEnabled && (
              <p className="text-[11px] text-slate-400 text-center">
                Demo password: <code className="bg-slate-100 px-1.5 py-0.5 rounded">Smile2Demo!2026</code>
              </p>
            )}
          </form>
        </div>
      </div>
    </div>
  );
}
