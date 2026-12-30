import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { Baby, Plus, Search, ShieldCheck, Globe, ClipboardPlus, X } from 'lucide-react';
import api from '../utils/api';
import TriageBadge from '../components/TriageBadge';
import { cacheGet, cacheSet } from '../offline/outbox';
import { useI18n } from '../i18n/I18nContext';

export default function ChildRegistry({ offlineMode }) {
  const { t } = useI18n();
  const [children, setChildren] = useState([]);
  const [query, setQuery] = useState('');
  const [loading, setLoading] = useState(true);
  const [showModal, setShowModal] = useState(false);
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
    try {
      if (offlineMode) {
        const cached = (await cacheGet('children')) || [];
        setChildren(cached);
      } else {
        const { data } = await api.get('/api/v2/children');
        setChildren(data.items || []);
        await cacheSet('children', data.items || []);
      }
    } catch {
      const cached = (await cacheGet('children')) || [];
      setChildren(cached);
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
      await api.post('/api/v2/children', {
        ...form,
        gestational_age_weeks: Number(form.gestational_age_weeks),
      });
      setShowModal(false);
      setForm({ ...form, display_name: '', caregiver_name: '' });
      await load();
    } catch (err) {
      setMsg(err?.response?.data?.detail || 'Failed to register child (note: registration requires online sync).');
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
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">Child Development Registry</h1>
          <p className="text-sm text-slate-500">Global child passports with preterm-corrected age &amp; tiered parental consent.</p>
        </div>
        <button onClick={() => setShowModal(true)} disabled={offlineMode} className="btn-primary">
          <Plus className="w-4 h-4" /> {t('registerChild')}
        </button>
      </div>

      <div className="relative">
        <Search className="w-4 h-4 text-slate-400 absolute start-3.5 top-3.5" />
        <input
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Search by child name, ID code, or country (e.g. IND, KEN, COL, BRA)…"
          className="w-full rounded-xl border border-slate-200 bg-white ps-10 pe-4 py-2.5 text-sm shadow-sm focus:border-teal-600 outline-none"
        />
      </div>

      {loading ? (
        <div className="card p-10 text-center text-sm text-slate-500">Loading child passports…</div>
      ) : (
        <div className="grid md:grid-cols-2 xl:grid-cols-3 gap-4">
          {filtered.map((c) => (
            <div key={c.id} className="card p-5 flex flex-col justify-between hover:border-teal-300 transition">
              <div>
                <div className="flex items-start justify-between gap-2">
                  <div className="flex items-center gap-3">
                    <div className="w-10 h-10 rounded-xl bg-teal-50 text-teal-700 flex items-center justify-center shrink-0">
                      <Baby className="w-5 h-5" />
                    </div>
                    <div>
                      <div className="font-bold text-slate-900">{c.display_name}</div>
                      <div className="text-xs text-slate-500 font-mono">{c.external_code}</div>
                    </div>
                  </div>
                  <TriageBadge status={c.latest_triage || 'monitor'} />
                </div>

                <div className="mt-4 grid grid-cols-2 gap-2 text-xs">
                  <div className="rounded-lg bg-slate-50 p-2.5">
                    <div className="text-slate-400">Age</div>
                    <div className="font-semibold text-slate-800">
                      {c.age?.used_corrected_age
                        ? `${c.age.corrected_months}m corr (${c.age.chronological_months}m)`
                        : `${c.age?.chronological_months ?? '—'} mo`}
                    </div>
                  </div>
                  <div className="rounded-lg bg-slate-50 p-2.5">
                    <div className="text-slate-400">Latest D-score / DAZ</div>
                    <div className="font-semibold text-slate-800">
                      {c.latest_d_score != null ? `${c.latest_d_score} (Z=${c.latest_daz})` : 'No visit yet'}
                    </div>
                  </div>
                </div>

                <div className="mt-3 flex flex-wrap gap-1.5 text-[11px]">
                  <span className="inline-flex items-center gap-1 rounded-full bg-slate-100 px-2 py-0.5 font-medium text-slate-600">
                    <Globe className="w-3 h-3" /> {c.country_code}{c.region_label ? ` · ${c.region_label}` : ''}
                  </span>
                  {c.age?.is_preterm && (
                    <span className="rounded-full bg-amber-100 text-amber-800 px-2 py-0.5 font-semibold">
                      Preterm {c.gestational_age_weeks}w
                    </span>
                  )}
                  <span className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 font-medium ${c.consent?.scope_video_keypoints ? 'bg-teal-100 text-teal-800' : 'bg-slate-100 text-slate-500'}`}>
                    <ShieldCheck className="w-3 h-3" /> {c.consent?.scope_video_keypoints ? 'Pose Consent' : 'Core Consent'}
                  </span>
                </div>
              </div>

              <div className="mt-4 pt-3 border-t border-slate-100 flex items-center gap-2">
                <Link to={`/children/${c.id}`} className="btn-secondary flex-1 py-2 text-xs">
                  Open Passport
                </Link>
                <Link to={`/visit?childId=${c.id}`} className="btn-primary flex-1 py-2 text-xs">
                  <ClipboardPlus className="w-3.5 h-3.5" /> Visit
                </Link>
              </div>
            </div>
          ))}
        </div>
      )}

      {/* Register Child Modal */}
      {showModal && (
        <div className="fixed inset-0 z-50 bg-slate-900/50 flex items-center justify-center p-4">
          <div className="bg-white rounded-2xl max-w-lg w-full p-6 shadow-2xl max-h-[90vh] overflow-y-auto">
            <div className="flex items-center justify-between mb-4">
              <h2 className="text-lg font-bold text-slate-900">Register Child &amp; Capture Consent</h2>
              <button onClick={() => setShowModal(false)} className="text-slate-400 hover:text-slate-700">
                <X className="w-5 h-5" />
              </button>
            </div>
            <form onSubmit={handleCreate} className="space-y-3 text-sm">
              <div className="grid sm:grid-cols-2 gap-3">
                <div>
                  <label className="text-xs font-semibold text-slate-600">Child Name *</label>
                  <input required value={form.display_name} onChange={(e) => setForm({ ...form, display_name: e.target.value })} className="mt-1 w-full rounded-xl border border-slate-300 px-3 py-2" />
                </div>
                <div>
                  <label className="text-xs font-semibold text-slate-600">Caregiver / Guardian *</label>
                  <input required value={form.caregiver_name} onChange={(e) => setForm({ ...form, caregiver_name: e.target.value })} className="mt-1 w-full rounded-xl border border-slate-300 px-3 py-2" />
                </div>
                <div>
                  <label className="text-xs font-semibold text-slate-600">Birth Date *</label>
                  <input type="date" required value={form.birth_date} onChange={(e) => setForm({ ...form, birth_date: e.target.value })} className="mt-1 w-full rounded-xl border border-slate-300 px-3 py-2" />
                </div>
                <div>
                  <label className="text-xs font-semibold text-slate-600">Sex</label>
                  <select value={form.sex} onChange={(e) => setForm({ ...form, sex: e.target.value })} className="mt-1 w-full rounded-xl border border-slate-300 px-3 py-2">
                    <option value="female">Female</option>
                    <option value="male">Male</option>
                  </select>
                </div>
                <div>
                  <label className="text-xs font-semibold text-slate-600">Gestational Age (weeks)</label>
                  <input type="number" step="0.5" min="22" max="44" value={form.gestational_age_weeks} onChange={(e) => setForm({ ...form, gestational_age_weeks: e.target.value })} className="mt-1 w-full rounded-xl border border-slate-300 px-3 py-2" />
                </div>
                <div>
                  <label className="text-xs font-semibold text-slate-600">Country Code (ISO-3)</label>
                  <input value={form.country_code} onChange={(e) => setForm({ ...form, country_code: e.target.value.toUpperCase() })} className="mt-1 w-full rounded-xl border border-slate-300 px-3 py-2" />
                </div>
              </div>
              <div className="rounded-xl bg-teal-50 border border-teal-200 p-3 space-y-2 text-xs">
                <div className="font-semibold text-teal-900">Tiered Verifiable Parental Consent (DPDP §9 / GDPR / COPPA)</div>
                <label className="flex items-center gap-2"><input type="checkbox" checked={form.consent_service} onChange={(e) => setForm({ ...form, consent_service: e.target.checked })} /> Developmental screening &amp; referral care</label>
                <label className="flex items-center gap-2"><input type="checkbox" checked={form.consent_ai_triage} onChange={(e) => setForm({ ...form, consent_ai_triage: e.target.checked })} /> Calibrated AI prognostic risk support</label>
                <label className="flex items-center gap-2"><input type="checkbox" checked={form.consent_video_keypoints} onChange={(e) => setForm({ ...form, consent_video_keypoints: e.target.checked })} /> Optional on-device pose keypoint check (zero raw video stored)</label>
              </div>
              {msg && <div className="text-xs text-rose-600 font-medium">{msg}</div>}
              <div className="flex justify-end gap-2 pt-2">
                <button type="button" onClick={() => setShowModal(false)} className="btn-secondary">Cancel</button>
                <button type="submit" className="btn-primary">Register &amp; Log Audit</button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
}
