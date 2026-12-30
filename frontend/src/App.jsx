import React, { useEffect, useState } from 'react';
import { BrowserRouter, Navigate, Route, Routes, Link, useLocation, useNavigate } from 'react-router-dom';
import {
  BarChart3,
  Baby,
  ClipboardPlus,
  GitBranch,
  MessageSquareHeart,
  Wifi,
  WifiOff,
  RefreshCw,
  LogOut,
  Globe,
  ShieldCheck,
} from 'lucide-react';
import Login from './pages/Login';
import AnalyticsDashboard from './pages/AnalyticsDashboard';
import ChildRegistry from './pages/ChildRegistry';
import ChildPassport from './pages/ChildPassport';
import VisitWizard from './pages/VisitWizard';
import ReferralLoop from './pages/ReferralLoop';
import CopilotPage from './pages/CopilotPage';
import SecurityModal from './components/SecurityModal';
import { I18nProvider, useI18n } from './i18n/I18nContext';
import { clearOutboxKeys, listOutbox } from './offline/outbox';
import api, { TOKEN_KEYS, logoutSession } from './utils/api';

function Shell({ offlineMode, setOfflineMode, outboxCount, onSync, syncing, children }) {
  const { t, lang, setLang, languages } = useI18n();
  const location = useLocation();
  const navigate = useNavigate();
  const [showSecurity, setShowSecurity] = useState(false);
  const user = JSON.parse(localStorage.getItem(TOKEN_KEYS.user) || 'null');

  const navItems = [
    { to: '/', label: t('navDashboard'), icon: BarChart3 },
    { to: '/children', label: t('navChildren'), icon: Baby },
    { to: '/visit', label: t('navVisit'), icon: ClipboardPlus },
    { to: '/referrals', label: t('navReferrals'), icon: GitBranch },
    { to: '/copilot', label: t('navCopilot'), icon: MessageSquareHeart },
  ];

  const handleLogout = async () => {
    await logoutSession();
    navigate('/login');
  };

  return (
    <div className="min-h-screen flex flex-col bg-slate-50">
      <header className="sticky top-0 z-30 bg-white/95 backdrop-blur border-b border-slate-200">
        <div className="max-w-7xl mx-auto px-4 h-16 flex items-center justify-between gap-3">
          <div className="flex items-center gap-6 min-w-0">
            <Link to="/" className="flex items-center gap-2 shrink-0">
              <div className="w-8 h-8 rounded-xl bg-teal-700 text-white font-bold flex items-center justify-center text-sm shadow-sm">
                S
              </div>
              <div className="hidden sm:block leading-tight">
                <div className="font-bold text-slate-900 text-sm">{t('appName')}</div>
                <div className="text-[10px] text-slate-500">{t('tagline')}</div>
              </div>
            </Link>
            <nav className="flex items-center gap-1 overflow-x-auto">
              {navItems.map((item) => {
                const Icon = item.icon;
                const active = item.to === '/' ? location.pathname === '/' : location.pathname.startsWith(item.to);
                return (
                  <Link
                    key={item.to}
                    to={item.to}
                    className={`inline-flex items-center gap-1.5 rounded-xl px-3 py-1.5 text-xs font-semibold whitespace-nowrap transition ${
                      active ? 'bg-teal-50 text-teal-800 border border-teal-200' : 'text-slate-600 hover:bg-slate-100'
                    }`}
                  >
                    <Icon className="w-3.5 h-3.5" />
                    <span className="hidden md:inline">{item.label}</span>
                  </Link>
                );
              })}
            </nav>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <button
              onClick={() => setOfflineMode((v) => !v)}
              className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-semibold transition ${
                offlineMode ? 'bg-amber-50 text-amber-800 border-amber-300' : 'bg-emerald-50 text-emerald-700 border-emerald-200'
              }`}
              title="Simulate field connectivity loss"
            >
              {offlineMode ? <WifiOff className="w-3.5 h-3.5" /> : <Wifi className="w-3.5 h-3.5" />}
              <span className="hidden lg:inline">{offlineMode ? t('offlineMode') : t('online')}</span>
            </button>

            {outboxCount > 0 && (
              <button
                onClick={onSync}
                disabled={offlineMode || syncing}
                className="inline-flex items-center gap-1 rounded-full bg-indigo-600 text-white px-2.5 py-1 text-[11px] font-semibold hover:bg-indigo-700 disabled:opacity-50"
              >
                <RefreshCw className={`w-3 h-3 ${syncing ? 'animate-spin' : ''}`} />
                {t('syncOutbox')} ({outboxCount})
              </button>
            )}

            <div className="hidden sm:flex items-center gap-1 border border-slate-200 rounded-lg px-2 py-1">
              <Globe className="w-3.5 h-3.5 text-slate-400" />
              <select
                value={lang}
                onChange={(e) => setLang(e.target.value)}
                className="bg-transparent text-xs font-medium text-slate-700 focus:outline-none"
              >
                {languages.map((l) => (
                  <option key={l.code} value={l.code}>{l.label}</option>
                ))}
              </select>
            </div>

            {user && (
              <div className="hidden xl:block text-end leading-tight ms-1">
                <div className="text-[11px] font-semibold text-slate-800">{user.full_name}</div>
                <div className="text-[10px] text-slate-400 uppercase">{user.role} · {user.jurisdiction}</div>
              </div>
            )}

            <button
              onClick={() => setShowSecurity(true)}
              className="p-1.5 rounded-lg text-slate-500 hover:text-teal-700 hover:bg-teal-50"
              title="Session & Security"
              aria-label="Session and Security"
            >
              <ShieldCheck className="w-4 h-4" />
            </button>

            <button onClick={handleLogout} className="p-1.5 rounded-lg text-slate-400 hover:text-rose-600 hover:bg-rose-50" title={t('logout')}>
              <LogOut className="w-4 h-4" />
            </button>
          </div>
        </div>
      </header>

      <main className="flex-1 max-w-7xl w-full mx-auto px-4 py-6">{children}</main>

      <footer className="border-t border-slate-200 bg-white py-3 text-center text-[11px] text-slate-400">
        SMILE · v2.0.0 · Screening is decision support, not diagnosis · Built on WHO GSED, WHO Child Growth Standards &amp; HL7 FHIR R4
      </footer>

      {showSecurity && <SecurityModal user={user} onClose={() => setShowSecurity(false)} />}
    </div>
  );
}

function ProtectedRoutes({ offlineMode, setOfflineMode, outboxCount, refreshOutbox, onSync, syncing }) {
  const token = localStorage.getItem(TOKEN_KEYS.access);
  const user = JSON.parse(localStorage.getItem(TOKEN_KEYS.user) || 'null');
  if (!token) return <Navigate to="/login" replace />;

  return (
    <Shell offlineMode={offlineMode} setOfflineMode={setOfflineMode} outboxCount={outboxCount} onSync={onSync} syncing={syncing}>
      <Routes>
        <Route path="/" element={<AnalyticsDashboard offlineMode={offlineMode} />} />
        <Route path="/children" element={<ChildRegistry offlineMode={offlineMode} />} />
        <Route path="/children/:childId" element={<ChildPassport />} />
        <Route path="/visit" element={<VisitWizard offlineMode={offlineMode} onOutboxChange={refreshOutbox} />} />
        <Route path="/referrals" element={<ReferralLoop user={user} />} />
        <Route path="/copilot" element={<CopilotPage />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </Shell>
  );
}

export default function App() {
  const [offlineMode, setOfflineMode] = useState(false);
  const [outboxCount, setOutboxCount] = useState(0);
  const [syncing, setSyncing] = useState(false);

  const refreshOutbox = async () => {
    try {
      const items = await listOutbox();
      setOutboxCount(items.length);
    } catch {
      setOutboxCount(0);
    }
  };

  useEffect(() => {
    refreshOutbox();
  }, []);

  const handleSync = async () => {
    setSyncing(true);
    try {
      const items = await listOutbox();
      if (items.length === 0) return;
      const { data } = await api.post('/api/v2/sync/batch', { assessments: items });
      const doneKeys = (data.items || []).map((i) => i.client_uuid);
      if (doneKeys.length > 0) await clearOutboxKeys(doneKeys);
      await refreshOutbox();
    } finally {
      setSyncing(false);
    }
  };

  return (
    <I18nProvider>
      <BrowserRouter>
        <Routes>
          <Route path="/login" element={<Login />} />
          <Route
            path="/*"
            element={
              <ProtectedRoutes
                offlineMode={offlineMode}
                setOfflineMode={setOfflineMode}
                outboxCount={outboxCount}
                refreshOutbox={refreshOutbox}
                onSync={handleSync}
                syncing={syncing}
              />
            }
          />
        </Routes>
      </BrowserRouter>
    </I18nProvider>
  );
}
