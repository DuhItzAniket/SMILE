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
  AlertTriangle,
  CheckCircle2,
  X,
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

function readStoredUser() {
  try {
    return JSON.parse(localStorage.getItem(TOKEN_KEYS.user) || 'null');
  } catch {
    return null;
  }
}

function Shell({ offlineMode, setOfflineMode, outboxCount, onSync, syncing, syncNotice, onDismissNotice, children }) {
  const { t, lang, setLang, languages } = useI18n();
  const location = useLocation();
  const navigate = useNavigate();
  const [showSecurity, setShowSecurity] = useState(false);
  const user = readStoredUser();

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
    <div className="min-h-screen flex flex-col bg-ivory-100 text-espresso-900">
      <header className="sticky top-0 z-30 bg-ivory-50/95 backdrop-blur-sm border-b border-walnut-200 no-print">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-3">
          <div className="flex items-center gap-5 min-w-0">
            <Link to="/" className="flex items-center gap-2.5 shrink-0 group">
              <div className="w-9 h-9 rounded-xl bg-espresso-800 text-ivory-50 font-display font-semibold flex items-center justify-center text-lg shadow-sm tracking-tight group-hover:bg-espresso-900 transition">
                S
              </div>
              <div className="hidden sm:block leading-tight">
                <div className="font-display font-semibold text-espresso-900 text-base tracking-tight">{t('appName')}</div>
                <div className="text-[10px] text-espresso-600 tracking-wide">{t('tagline')}</div>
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
                    className={`inline-flex items-center gap-1.5 rounded-xl px-3 py-1.5 text-xs font-semibold whitespace-nowrap transition border ${
                      active
                        ? 'bg-espresso-800 text-ivory-50 border-espresso-800 shadow-sm'
                        : 'text-espresso-700 border-transparent hover:bg-ivory-200 hover:text-espresso-900'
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
              type="button"
              onClick={() => setOfflineMode((v) => !v)}
              className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-semibold transition ${
                offlineMode
                  ? 'bg-ochre-50 text-ochre-800 border-ochre-200'
                  : 'bg-sage-50 text-sage-800 border-sage-200'
              }`}
              title="Simulate field connectivity loss"
            >
              {offlineMode ? <WifiOff className="w-3.5 h-3.5" /> : <Wifi className="w-3.5 h-3.5" />}
              <span className="hidden lg:inline">{offlineMode ? t('offlineMode') : t('online')}</span>
            </button>

            {outboxCount > 0 && (
              <button
                type="button"
                onClick={onSync}
                disabled={offlineMode || syncing}
                className="inline-flex items-center gap-1 rounded-full bg-espresso-800 text-ivory-50 px-3 py-1 text-[11px] font-semibold hover:bg-espresso-900 disabled:opacity-50 transition"
              >
                <RefreshCw className={`w-3 h-3 ${syncing ? 'animate-spin' : ''}`} />
                {t('syncOutbox')} ({outboxCount})
              </button>
            )}

            <div className="hidden sm:flex items-center gap-1 border border-walnut-300 bg-ivory-50 rounded-lg px-2 py-1">
              <Globe className="w-3.5 h-3.5 text-walnut-500" />
              <select
                value={lang}
                onChange={(e) => setLang(e.target.value)}
                aria-label="Language"
                className="bg-transparent text-xs font-medium text-espresso-800 focus:outline-none cursor-pointer"
              >
                {languages.map((l) => (
                  <option key={l.code} value={l.code}>{l.label}</option>
                ))}
              </select>
            </div>

            {user && (
              <div className="hidden xl:block text-end leading-tight ms-1">
                <div className="text-[11px] font-semibold text-espresso-900">{user.full_name}</div>
                <div className="text-[10px] text-espresso-500 uppercase tracking-wide">{user.role} · {user.jurisdiction}</div>
              </div>
            )}

            <button
              type="button"
              onClick={() => setShowSecurity(true)}
              className="p-1.5 rounded-lg text-espresso-600 hover:text-espresso-900 hover:bg-ivory-200 transition"
              title={t('security')}
              aria-label="Session and Security"
            >
              <ShieldCheck className="w-4 h-4" />
            </button>

            <button
              type="button"
              onClick={handleLogout}
              className="p-1.5 rounded-lg text-espresso-600 hover:text-terracotta-800 hover:bg-terracotta-50 transition"
              title={t('logout')}
              aria-label={t('logout')}
            >
              <LogOut className="w-4 h-4" />
            </button>
          </div>
        </div>
      </header>

      {syncNotice && (
        <div className="max-w-7xl w-full mx-auto px-4 sm:px-6 pt-4 no-print">
          <div
            className={`rounded-xl border px-4 py-2.5 text-xs flex items-center justify-between gap-3 ${
              syncNotice.kind === 'error'
                ? 'bg-terracotta-50 border-terracotta-200 text-terracotta-800'
                : syncNotice.kind === 'warn'
                  ? 'bg-ochre-50 border-ochre-200 text-ochre-800'
                  : 'bg-sage-50 border-sage-200 text-sage-800'
            }`}
          >
            <div className="flex items-center gap-2 font-medium">
              {syncNotice.kind === 'ok' ? (
                <CheckCircle2 className="w-4 h-4 shrink-0" />
              ) : (
                <AlertTriangle className="w-4 h-4 shrink-0" />
              )}
              <span>{syncNotice.message}</span>
            </div>
            <button type="button" onClick={onDismissNotice} aria-label="Dismiss notice" className="opacity-70 hover:opacity-100">
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      )}

      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 py-7">{children}</main>

      <footer className="border-t border-walnut-200 bg-ivory-50 py-3.5 px-4 text-center text-[11px] text-espresso-600 no-print">
        <span className="font-display font-semibold text-espresso-800">SMILE</span>
        <span className="mx-2 text-walnut-400">·</span>
        {t('clinicalSafetyNotice')}
        <span className="mx-2 text-walnut-400">·</span>
        Built on WHO GSED, WHO Child Growth Standards &amp; HL7 FHIR R4
      </footer>

      {showSecurity && <SecurityModal user={user} onClose={() => setShowSecurity(false)} />}
    </div>
  );
}

function ProtectedRoutes({ offlineMode, setOfflineMode, outboxCount, refreshOutbox, onSync, syncing, syncNotice, onDismissNotice }) {
  const token = localStorage.getItem(TOKEN_KEYS.access);
  const user = readStoredUser();
  if (!token) return <Navigate to="/login" replace />;

  return (
    <Shell
      offlineMode={offlineMode}
      setOfflineMode={setOfflineMode}
      outboxCount={outboxCount}
      onSync={onSync}
      syncing={syncing}
      syncNotice={syncNotice}
      onDismissNotice={onDismissNotice}
    >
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
  const [syncNotice, setSyncNotice] = useState(null);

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
    setSyncNotice(null);
    try {
      const items = await listOutbox();
      if (items.length === 0) return;
      const { data } = await api.post('/api/sync/batch', { assessments: items });
      const doneKeys = (data.items || []).map((i) => i.client_uuid).filter(Boolean);
      const errors = data.errors || [];
      if (doneKeys.length > 0) await clearOutboxKeys(doneKeys);
      await refreshOutbox();

      if (errors.length > 0) {
        setSyncNotice({
          kind: 'warn',
          message: `Synced ${doneKeys.length} visit(s); ${errors.length} queued record(s) need attention (${errors[0]?.detail || errors[0]?.error || 'validation error'}).`,
        });
      } else {
        setSyncNotice({
          kind: 'ok',
          message: `Synced ${doneKeys.length} queued field visit(s) cleanly with idempotency protection.`,
        });
      }
    } catch (err) {
      setSyncNotice({
        kind: 'error',
        message: err?.response?.data?.detail || 'Offline sync failed. Queued visits remain safely stored on this device.',
      });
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
                syncNotice={syncNotice}
                onDismissNotice={() => setSyncNotice(null)}
              />
            }
          />
        </Routes>
      </BrowserRouter>
    </I18nProvider>
  );
}
