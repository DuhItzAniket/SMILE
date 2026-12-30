import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { Baby, Plus, Search, ShieldCheck, Globe, ClipboardPlus, X, AlertCircle } from 'lucide-react';
import api from '../utils/api';
import TriageBadge from '../components/TriageBadge';
import { cacheGet, cacheSet } from '../offline/outbox';
import { useI18n } from '../i18n/I18nContext';

function formatIsoDate(d) {
  return d.toISOString().slice(0, 10);
}

export default function ChildRegistry({ offlineMode }) {
  const { t } = useI18n();
  const [children, setChildren] = useState([]);
  const [query, setQuery] = useState('');
  const [loading, setLoading] = useState(true);
  const [loadErr, setLoadErr] = useState('');
  const [showModal, setShowModal] = useState(false);

  const today = new Date();
  const maxBirth = formatIsoDate(today);
  const minBirthDate = new Date(today);
  minBirthDate.setMonth(minBirthDate.getMonth() - 72);
  const minBirth = formatIsoDate(minBirthDate);

  const [form, setForm] = useState({
    display_name: '',
    caregiver_name: '',
    birth_date: '2025-06-15',
    sex: 'female',
    gestational_age_weeks: 40,
    country_code: 'IND',
    region_label: '',
    preferred_language: 'en',
    consent_service: true,
    consent_ai_triage: true,
    consent_video_keypoints: false,
  });
  const [msg, setMsg] = useState('');

  const load = async () => {
    setLoading(true);
    setLoadErr('');
    try {
      if (offlineMode) {
        const cached = (await cacheGet('children')) || [];
        setChildren(cached);
      } else {
        const { data } = await api.get('/api/children');
        setChildren(data.items || []);
        await cacheSet('children', data.items || []);
      }
    } catch (err) {
      const cached = (await cacheGet('children')) || [];
      setChildren(cached);
      setLoadErr(err?.response?.data?.detail || 'Could not reach server; showing cached passports if available.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, [offlineMode]);

  const handleCreate = async (e) => {
    e.preventDefault();
    setMsg('');
    try {
      await api.post('/api/children', {
        ...form,
        gestational_age_weeks: Number(form.gestational_age_weeks),
      });
      setShowModal(false);
      setForm({ ...form, display_name: '', caregiver_name: '' });
      await load();
    } catch (err) {
      setMsg(err?.response?.data?.detail || 'Failed to register child (registration requires online sync).');
    }
  };

  const filtered = children.filter((c) => {
    const q = query.trim().toLowerCase();
    if (!q) return true;
    return (
      c.display_name.toLowerCase().includes(q) ||
      c.external_code.toLowerCase().includes(q) ||
      c.country_code.toLowerCase().includes(q)
    );
  });

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <div className="label-caps mb-1">Longitudinal Cohort</div>
          <h1 className="font-display text-2xl sm:text-3xl font-semibold text-espresso-900">Child Development Registry</h1>
          <p className="text-sm text-espresso-600 mt-0.5">
            Global child passports with preterm-corrected age &amp; tiered verifiable parental consent.
          </p>
        </div>
        <button type="button" onClick={() => setShowModal(true)} disabled={offlineMode} className="btn-espresso">
          <Plus className="w-4 h-4" /> {t('registerChild')}
        </button>
      </div>

      <div className="relative">
        <Search className="w-4 h-4 text-walnut-500 absolute start-3.5 top-3" />
        <input
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Search by child name, ID code, or country (e.g. IND, KEN, COL, BRA)…"
          className="input-ivory ps-10 py-2.5 shadow-ivory"
        />
      </div>

      {loadErr && (
        <div className="rounded-xl bg-ochre-50 border border-ochre-200 px-4 py-2.5 text-xs text-ochre-800 flex items-center gap-2 font-medium">
          <AlertCircle className="w-4 h-4 shrink-0" /> {loadErr}
        </div>
      )}

      {loading ? (
        <div className="card-ivory p-10 text-center text-sm text-espresso-600">Loading child passports…</div>
      ) : filtered.length === 0 ? (
        <div className="card-ivory p-10 text-center text-sm text-espresso-600">
          No matching child passports found.
        </div>
      ) : (
        <div className="grid md:grid-cols-2 xl:grid-cols-3 gap-4">
          {filtered.map((c) => (
            <div key={c.id} className="card-ivory p-5 flex flex-col justify-between hover:border-walnut-400 transition">
              <div>
                <div className="flex items-start justify-between gap-2">
                  <div className="flex items-center gap-3 min-w-0">
                    <div className="w-10 h-10 rounded-xl bg-ivory-200 border border-walnut-200 text-espresso-800 flex items-center justify-center shrink-0">
                      <Baby className="w-5 h-5" />
                    </div>
                    <div className="min-w-0">
                      <div className="font-semibold text-espresso-900 truncate">{c.display_name}</div>
                      <div className="text-xs text-espresso-500 font-mono">{c.external_code}</div>
                    </div>
                  </div>
                  <TriageBadge status={c.latest_triage || 'not_screened'} />
                </div>

                <div className="mt-4 grid grid-cols-2 gap-2.5 text-xs">
                  <div className="rounded-xl bg-ivory-100 border border-walnut-200/70 p-2.5">
                    <div className="text-[10px] uppercase tracking-wider text-espresso-500 font-semibold">Age</div>
                    <div className="font-semibold text-espresso-900 mt-0.5">
                      {c.age?.used_corrected_age
                        ? `${c.age.corrected_months}m corr (${c.age.chronological_months}m)`
                        : `${c.age?.chronological_months ?? '—'} mo`}
                    </div>
                  </div>
                  <div className="rounded-xl bg-ivory-100 border border-walnut-200/70 p-2.5">
                    <div className="text-[10px] uppercase tracking-wider text-espresso-500 font-semibold">Latest D-score</div>
                    <div className="font-semibold text-espresso-900 mt-0.5">
                      {c.latest_d_score != null ? `${c.latest_d_score} (Z=${c.latest_daz})` : t('noVisitYet')}
                    </div>
                  </div>
                </div>

                <div className="mt-3 flex flex-wrap gap-1.5 text-[11px]">
                  <span className="inline-flex items-center gap-1 rounded-full bg-ivory-200 border border-walnut-200 px-2.5 py-0.5 font-medium text-espresso-700">
                    <Globe className="w-3 h-3 text-walnut-500" /> {c.country_code}{c.region_label ? ` · ${c.region_label}` : ''}
                  </span>
                  {c.age?.is_preterm && (
                    <span className="rounded-full bg-ochre-50 border border-ochre-200 text-ochre-800 px-2.5 py-0.5 font-semibold">
                      Preterm {c.gestational_age_weeks}w
                    </span>
                  )}
                  <span
                    className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 font-medium ${
                      c.consent?.scope_video_keypoints
                        ? 'bg-sage-50 border-sage-200 text-sage-800'
                        : 'bg-ivory-100 border-walnut-200 text-espresso-600'
                    }`}
                  >
                    <ShieldCheck className="w-3 h-3" /> {c.consent?.scope_video_keypoints ? 'Pose Consent' : 'Core Consent'}
                  </span>
                </div>
              </div>

              <div className="mt-4 pt-3 border-t border-walnut-200/80 flex items-center gap-2">
                <Link to={`/children/${c.id}`} className="btn-linen flex-1 py-2 text-xs">
                  Open Passport
                </Link>
                <Link to={`/visit?childId=${c.id}`} className="btn-espresso flex-1 py-2 text-xs">
                  <ClipboardPlus className="w-3.5 h-3.5" /> Visit
                </Link>
              </div>
            </div>
          ))}
        </div>
      )}

      {showModal && (
        <div className="fixed inset-0 z-50 bg-espresso-900/45 backdrop-blur-[2px] flex items-center justify-center p-4">
          <div className="card-ivory max-w-lg w-full overflow-hidden shadow-ivory-lg max-h-[90vh] overflow-y-auto">
            <div className="flex items-center justify-between px-6 py-4 bg-espresso-800 text-ivory-50">
              <h2 className="font-display text-lg font-semibold">Register Child &amp; Capture Consent</h2>
              <button type="button" onClick={() => setShowModal(false)} className="text-ivory-200 hover:text-ivory-50" aria-label="Close modal">
                <X className="w-5 h-5" />
              </button>
            </div>
            <form onSubmit={handleCreate} className="p-6 space-y-4 text-sm">
              <div className="grid sm:grid-cols-2 gap-3">
                <div>
                  <label className="text-xs font-semibold text-espresso-700">Child Name *</label>
                  <input required value={form.display_name} onChange={(e) => setForm({ ...form, display_name: e.target.value })} className="input-ivory mt-1" />
                </div>
                <div>
                  <label className="text-xs font-semibold text-espresso-700">Caregiver / Guardian *</label>
                  <input required value={form.caregiver_name} onChange={(e) => setForm({ ...form, caregiver_name: e.target.value })} className="input-ivory mt-1" />
                </div>
                <div>
                  <label className="text-xs font-semibold text-espresso-700">Birth Date *</label>
                  <input
                    type="date"
                    required
                    min={minBirth}
                    max={maxBirth}
                    value={form.birth_date}
                    onChange={(e) => setForm({ ...form, birth_date: e.target.value })}
                    className="input-ivory mt-1"
                  />
                </div>
                <div>
                  <label className="text-xs font-semibold text-espresso-700">Sex</label>
                  <select value={form.sex} onChange={(e) => setForm({ ...form, sex: e.target.value })} className="input-ivory mt-1">
                    <option value="female">Female</option>
                    <option value="male">Male</option>
                  </select>
                </div>
                <div>
                  <label className="text-xs font-semibold text-espresso-700">Gestational Age (weeks)</label>
                  <input
                    type="number"
                    step="0.5"
                    min="22"
                    max="44"
                    value={form.gestational_age_weeks}
                    onChange={(e) => setForm({ ...form, gestational_age_weeks: e.target.value })}
                    className="input-ivory mt-1"
                  />
                </div>
                <div>
                  <label className="text-xs font-semibold text-espresso-700">Country Code (ISO-3)</label>
                  <input
                    maxLength={3}
                    value={form.country_code}
                    onChange={(e) => setForm({ ...form, country_code: e.target.value.toUpperCase() })}
                    className="input-ivory mt-1 font-mono"
                  />
                </div>
              </div>
              <div className="rounded-xl bg-ivory-200 border border-walnut-300 p-3.5 space-y-2 text-xs text-espresso-800">
                <div className="font-semibold text-espresso-900">Tiered Verifiable Parental Consent (DPDP §9 / GDPR / COPPA)</div>
                <label className="flex items-center gap-2 cursor-pointer">
                  <input type="checkbox" className="accent-espresso-800" checked={form.consent_service} onChange={(e) => setForm({ ...form, consent_service: e.target.checked })} />
                  Developmental screening &amp; referral care
                </label>
                <label className="flex items-center gap-2 cursor-pointer">
                  <input type="checkbox" className="accent-espresso-800" checked={form.consent_ai_triage} onChange={(e) => setForm({ ...form, consent_ai_triage: e.target.checked })} />
                  Calibrated AI prognostic risk support
                </label>
                <label className="flex items-center gap-2 cursor-pointer">
                  <input type="checkbox" className="accent-espresso-800" checked={form.consent_video_keypoints} onChange={(e) => setForm({ ...form, consent_video_keypoints: e.target.checked })} />
                  Optional on-device pose keypoint check (zero raw video stored)
                </label>
              </div>
              {msg && <div className="text-xs text-terracotta-800 bg-terracotta-50 border border-terracotta-200 rounded-xl px-3 py-2 font-medium">{msg}</div>}
              <div className="flex justify-end gap-2 pt-1">
                <button type="button" onClick={() => setShowModal(false)} className="btn-linen">Cancel</button>
                <button type="submit" className="btn-espresso">Register &amp; Log Audit</button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
}
