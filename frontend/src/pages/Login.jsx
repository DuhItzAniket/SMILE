import React, { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { ShieldCheck, Stethoscope, HeartHandshake, ClipboardList, BarChart3, ArrowRight, Globe } from 'lucide-react';
import api, { setSessionStorage } from '../utils/api';
import { useI18n } from '../i18n/I18nContext';

const PERSONA_STYLE = {
  chw_demo: { icon: ClipboardList, color: 'bg-sage-50 border-sage-200 hover:border-sage-600 text-sage-800' },
  parent_demo: { icon: HeartHandshake, color: 'bg-ivory-200 border-walnut-300 hover:border-walnut-600 text-espresso-800' },
  clinician_demo: { icon: Stethoscope, color: 'bg-cocoa-50 border-cocoa-200 hover:border-cocoa-600 text-cocoa-800' },
  supervisor_demo: { icon: BarChart3, color: 'bg-ochre-50 border-ochre-200 hover:border-ochre-600 text-ochre-800' },
};

const DEMO_PASSWORD = 'SmileDemo!2026';

export default function Login() {
  const navigate = useNavigate();
  const { t, lang, setLang, languages } = useI18n();
  const [username, setUsername] = useState('chw_demo');
  const [password, setPassword] = useState(DEMO_PASSWORD);
  const [demoEnabled, setDemoEnabled] = useState(false);
  const [personas, setPersonas] = useState([]);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    api
      .get('/api/auth/demo-personas')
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
    setUsername(u);
    setPassword(p);
    setError('');
    setLoading(true);
    try {
      const { data } = await api.post('/api/auth/login', { username: u, password: p });
      setSessionStorage(data);
      navigate('/');
    } catch (err) {
      const status = err?.response?.status;
      setError(
        err?.response?.data?.detail ||
          (status ? `Sign in failed (HTTP ${status}).` : 'Sign in failed. Verify that the backend service is reachable.')
      );
    } finally {
      setLoading(false);
    }
  };

  const handleSubmit = (e) => {
    e.preventDefault();
    doLogin(username, password);
  };

  return (
    <div className="min-h-screen bg-ivory-100 flex items-center justify-center p-4 sm:p-6">
      <div className="max-w-5xl w-full grid lg:grid-cols-5 bg-ivory-50 rounded-3xl shadow-ivory-lg overflow-hidden border border-walnut-200">
        {/* Editorial Espresso Brand Panel */}
        <div className="lg:col-span-2 bg-espresso-800 text-ivory-50 p-8 sm:p-9 flex flex-col justify-between relative">
          <div>
            <div className="flex items-center justify-between gap-2 mb-10">
              <span className="inline-flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-[0.14em] text-ochre-200">
                <Globe className="w-3.5 h-3.5" /> Global Passport
              </span>
              <select
                value={lang}
                onChange={(e) => setLang(e.target.value)}
                aria-label="Language"
                className="bg-espresso-900/60 text-ivory-50 text-xs rounded-lg px-2.5 py-1 border border-ivory-50/20 focus:outline-none cursor-pointer"
              >
                {languages.map((l) => (
                  <option key={l.code} value={l.code} className="text-espresso-900 bg-ivory-50">
                    {l.label}
                  </option>
                ))}
              </select>
            </div>

            <div className="flex items-center gap-3 mb-4">
              <div className="w-11 h-11 rounded-2xl bg-ivory-50 text-espresso-900 font-display font-semibold text-2xl flex items-center justify-center shadow-sm">
                S
              </div>
              <h1 className="font-display text-4xl font-semibold tracking-tight text-ivory-50">{t('appName')}</h1>
            </div>

            <p className="text-ivory-200/90 mt-3 text-sm leading-relaxed">
              Smart Monitoring &amp; Intelligent Learning Environment — an open-source, FHIR R4-native,
              offline-first child development &amp; nutrition passport for caregivers and frontline health workers worldwide.
            </p>

            <div className="mt-8 space-y-3 text-xs text-ivory-200/90">
              <div className="flex items-start gap-2.5">
                <ShieldCheck className="w-4 h-4 text-ochre-200 shrink-0 mt-0.5" />
                <span>WHO GSED D-score / DAZ &amp; WHO Child Growth Standards</span>
              </div>
              <div className="flex items-start gap-2.5">
                <ShieldCheck className="w-4 h-4 text-ochre-200 shrink-0 mt-0.5" />
                <span>65.0M Foundation Teacher + 627 KB Monotone ONNX Edge Ensemble</span>
              </div>
              <div className="flex items-start gap-2.5">
                <ShieldCheck className="w-4 h-4 text-ochre-200 shrink-0 mt-0.5" />
                <span>Argon2id · Rotating JWT · Lockout · Tiered Verifiable Consent</span>
              </div>
              <div className="flex items-start gap-2.5">
                <ShieldCheck className="w-4 h-4 text-ochre-200 shrink-0 mt-0.5" />
                <span>SHA-256 Hash-Chained Audit Ledger · DHIS2 k≥5 Suppression</span>
              </div>
            </div>
          </div>

          <p className="text-[11px] text-ivory-300/80 mt-8 border-t border-ivory-50/15 pt-4 leading-relaxed">
            {t('clinicalSafetyNotice')} Legacy synthetic hackathon metrics are excluded following forensic leakage audit.
          </p>
        </div>

        {/* Sign-in Panel */}
        <div className="lg:col-span-3 p-8 sm:p-10 bg-ivory-50">
          <div className="label-caps mb-1">Clinical Workspace</div>
          <h2 className="font-display text-2xl sm:text-3xl font-semibold text-espresso-900">{t('loginTitle')}</h2>
          <p className="text-sm text-espresso-600 mt-1">{t('loginSubtitle')}</p>

          {demoEnabled && personas.length > 0 && (
            <>
              <div className="mt-7">
                <div className="label-caps mb-3">Quick-Access Demo Personas</div>
                <div className="grid sm:grid-cols-2 gap-3">
                  {personas.map((p) => {
                    const style = PERSONA_STYLE[p.username] || PERSONA_STYLE.chw_demo;
                    const Icon = style.icon;
                    return (
                      <button
                        key={p.username}
                        type="button"
                        disabled={loading}
                        onClick={() => doLogin(p.username, DEMO_PASSWORD)}
                        className={`flex items-start gap-3 p-3.5 rounded-2xl border text-start transition shadow-ivory ${style.color}`}
                      >
                        <Icon className="w-5 h-5 mt-0.5 shrink-0" />
                        <div className="min-w-0">
                          <div className="font-semibold text-sm">{p.title}</div>
                          <div className="text-xs opacity-80 mt-0.5">{p.subtitle}</div>
                        </div>
                      </button>
                    );
                  })}
                </div>
              </div>

              <div className="my-6 flex items-center gap-3 text-[11px] text-espresso-500">
                <div className="flex-1 h-px bg-walnut-200" />
                <span>or sign in with credentials</span>
                <div className="flex-1 h-px bg-walnut-200" />
              </div>
            </>
          )}

          <form onSubmit={handleSubmit} className={`space-y-4 ${demoEnabled ? '' : 'mt-6'}`}>
            <div>
              <label htmlFor="login-username" className="block text-xs font-semibold text-espresso-700 mb-1">
                Username
              </label>
              <input
                id="login-username"
                type="text"
                value={username}
                onChange={(e) => setUsername(e.target.value)}
                className="input-ivory"
                autoComplete="username"
                required
              />
            </div>
            <div>
              <label htmlFor="login-password" className="block text-xs font-semibold text-espresso-700 mb-1">
                Password
              </label>
              <input
                id="login-password"
                type="password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                className="input-ivory"
                autoComplete="current-password"
                required
              />
            </div>
            {error && (
              <div className="rounded-xl bg-terracotta-50 border border-terracotta-200 px-3.5 py-2.5 text-xs font-medium text-terracotta-800">
                {error}
              </div>
            )}
            <button type="submit" disabled={loading} className="btn-espresso w-full py-2.5">
              {loading ? 'Signing in…' : 'Sign in'} <ArrowRight className="w-4 h-4" />
            </button>
            {demoEnabled && (
              <p className="text-[11px] text-espresso-600 text-center">
                Demo password:{' '}
                <code className="font-mono bg-ivory-200 border border-walnut-200 px-1.5 py-0.5 rounded text-espresso-900">
                  {DEMO_PASSWORD}
                </code>
              </p>
            )}
          </form>
        </div>
      </div>
    </div>
  );
}
