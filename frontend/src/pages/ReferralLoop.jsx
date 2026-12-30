import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { Clock, CheckCircle2, AlertCircle, Stethoscope, X } from 'lucide-react';
import api from '../utils/api';

const SLA_STYLE = {
  met: 'bg-sage-50 text-sage-800 border-sage-200',
  on_track: 'bg-ivory-200 text-espresso-800 border-walnut-300',
  at_risk: 'bg-ochre-50 text-ochre-800 border-ochre-200',
  overdue: 'bg-terracotta-50 text-terracotta-800 border-terracotta-200',
  breached: 'bg-terracotta-50 text-terracotta-800 border-terracotta-200',
};

const NEXT_STAGE = {
  created: 'scheduled',
  scheduled: 'attended',
  attended: 'evaluated',
  evaluated: 'support_started',
  support_started: 'closed',
};

const DEFAULT_OUTCOME = 'typical_no_delay_confirmed';

export default function ReferralLoop({ user }) {
  const [referrals, setReferrals] = useState([]);
  const [loading, setLoading] = useState(true);
  const [outcomeTarget, setOutcomeTarget] = useState(null);
  const [outcomeText, setOutcomeText] = useState(DEFAULT_OUTCOME);
  const [notesText, setNotesText] = useState('');
  const [err, setErr] = useState('');

  const canConfirmOutcome = ['clinician', 'supervisor', 'admin'].includes(user?.role);
  const canAdvance = Boolean(user?.role && user.role !== 'parent');

  const load = async () => {
    setLoading(true);
    setErr('');
    try {
      const { data } = await api.get('/api/referrals');
      setReferrals(data.items || []);
    } catch (e) {
      setErr(e?.response?.data?.detail || 'Failed to load referrals.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, []);

  const openOutcomeModal = (r) => {
    setOutcomeText(DEFAULT_OUTCOME);
    setNotesText('');
    setOutcomeTarget(r);
  };

  const advance = async (r, nextStatus) => {
    setErr('');
    try {
      await api.patch(`/api/referrals/${r.id}/status`, { status: nextStatus });
      await load();
    } catch (e) {
      setErr(e?.response?.data?.detail || 'Failed to update referral status.');
    }
  };

  const saveOutcome = async (e) => {
    e.preventDefault();
    setErr('');
    try {
      await api.patch(`/api/referrals/${outcomeTarget.id}/status`, {
        status: 'support_started',
        clinician_reference_outcome: outcomeText,
        clinician_notes: notesText,
      });
      setOutcomeTarget(null);
      setOutcomeText(DEFAULT_OUTCOME);
      setNotesText('');
      await load();
    } catch (e2) {
      setErr(e2?.response?.data?.detail || 'Failed to record clinician outcome.');
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <div className="label-caps mb-1">Care Continuity &amp; SLA</div>
        <h1 className="font-display text-2xl sm:text-3xl font-semibold text-espresso-900">Closed-Loop Referral Tracker</h1>
        <p className="text-sm text-espresso-600 mt-0.5">
          North-star SLA: specialist evaluation within <strong>45 days</strong> and early-intervention support within <strong>90 days</strong>.
          Confirmed outcomes become future gold-standard validation labels.
        </p>
      </div>

      {err && (
        <div className="rounded-xl bg-terracotta-50 border border-terracotta-200 px-4 py-2.5 text-xs text-terracotta-800 font-medium flex items-center gap-2">
          <AlertCircle className="w-4 h-4 shrink-0" /> {err}
        </div>
      )}

      {loading ? (
        <div className="card-ivory p-10 text-center text-sm text-espresso-600">Loading referrals…</div>
      ) : referrals.length === 0 ? (
        <div className="card-ivory p-10 text-center text-sm text-espresso-600">No referrals recorded yet.</div>
      ) : (
        <div className="space-y-3">
          {referrals.map((r) => (
            <div key={r.id} className="card-ivory p-5 flex flex-col lg:flex-row lg:items-center justify-between gap-4">
              <div className="space-y-1.5 min-w-0">
                <div className="flex flex-wrap items-center gap-2">
                  <Link to={`/children/${r.child_id}`} className="font-semibold text-espresso-900 hover:text-espresso-700 hover:underline">
                    {r.child_name || r.child_id}
                  </Link>
                  <span className="text-xs font-mono text-espresso-500">{r.child_code} · {r.country_code}</span>
                  <span
                    className={`text-[11px] font-semibold px-2.5 py-0.5 rounded-full border ${
                      r.urgency === 'urgent_48h'
                        ? 'bg-terracotta-50 text-terracotta-800 border-terracotta-200'
                        : 'bg-ochre-50 text-ochre-800 border-ochre-200'
                    }`}
                  >
                    {r.urgency}
                  </span>
                  <span className="text-[11px] font-semibold uppercase tracking-wide px-2.5 py-0.5 rounded-full bg-ivory-200 border border-walnut-200 text-espresso-800">
                    {r.status.replace(/_/g, ' ')}
                  </span>
                </div>
                <p className="text-sm text-espresso-800">{r.reason}</p>
                <div className="text-xs text-espresso-600">Target service: {r.target_service}</div>
                <div className="flex flex-wrap gap-2 pt-1 text-[11px]">
                  <span className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 font-medium ${SLA_STYLE[r.sla_45d_evaluation] || SLA_STYLE.on_track}`}>
                    <Clock className="w-3 h-3" /> 45d Eval: {r.days_to_evaluation != null ? `${r.days_to_evaluation}d (${r.sla_45d_evaluation})` : `${r.days_open}d open (${r.sla_45d_evaluation})`}
                  </span>
                  <span className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 font-medium ${SLA_STYLE[r.sla_90d_support] || SLA_STYLE.on_track}`}>
                    <CheckCircle2 className="w-3 h-3" /> 90d Support: {r.days_to_support != null ? `${r.days_to_support}d (${r.sla_90d_support})` : `${r.sla_90d_support}`}
                  </span>
                  {r.clinician_reference_outcome && (
                    <span className="inline-flex items-center gap-1 rounded-full bg-cocoa-50 border border-cocoa-200 text-cocoa-800 px-2.5 py-0.5 font-semibold">
                      <Stethoscope className="w-3 h-3" /> Outcome: {r.clinician_reference_outcome}
                    </span>
                  )}
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-2 shrink-0">
                {canAdvance && NEXT_STAGE[r.status] && (
                  <button type="button" onClick={() => advance(r, NEXT_STAGE[r.status])} className="btn-linen text-xs py-2">
                    Advance → {NEXT_STAGE[r.status].replace(/_/g, ' ')}
                  </button>
                )}
                {canConfirmOutcome ? (
                  <button type="button" onClick={() => openOutcomeModal(r)} className="btn-espresso text-xs py-2">
                    <Stethoscope className="w-3.5 h-3.5" /> Record Outcome
                  </button>
                ) : (
                  <span className="inline-flex items-center gap-1 text-[11px] text-espresso-500">
                    <AlertCircle className="w-3.5 h-3.5" /> Clinician role confirms outcome
                  </span>
                )}
              </div>
            </div>
          ))}
        </div>
      )}

      {outcomeTarget && (
        <div className="fixed inset-0 z-50 bg-espresso-900/45 backdrop-blur-[2px] flex items-center justify-center p-4">
          <div className="card-ivory max-w-md w-full overflow-hidden shadow-ivory-lg">
            <div className="flex items-center justify-between px-6 py-4 bg-espresso-800 text-ivory-50">
              <h2 className="font-display text-lg font-semibold">Record Clinician Outcome</h2>
              <button type="button" onClick={() => setOutcomeTarget(null)} aria-label="Close modal">
                <X className="w-5 h-5 text-ivory-200 hover:text-ivory-50" />
              </button>
            </div>
            <form onSubmit={saveOutcome} className="p-6 space-y-4 text-sm">
              <p className="text-xs text-espresso-600">
                For <strong className="text-espresso-900">{outcomeTarget.child_name}</strong> — this verified diagnostic outcome feeds future TRIPOD+AI external recalibration (with consent).
              </p>
              <div>
                <label className="text-xs font-semibold text-espresso-700">Confirmed Outcome</label>
                <select value={outcomeText} onChange={(e) => setOutcomeText(e.target.value)} className="input-ivory mt-1">
                  <option value="typical_no_delay_confirmed">Typical / No Delay Confirmed</option>
                  <option value="mild_expressive_language_delay">Mild Expressive Language Delay</option>
                  <option value="global_developmental_delay">Global Developmental Delay (GDD)</option>
                  <option value="autism_spectrum_confirmed">Autism Spectrum Condition Confirmed</option>
                  <option value="confirmed_speech_delay_with_mam">Speech Delay with Undernutrition</option>
                  <option value="hearing_vision_impairment">Hearing / Vision Impairment Identified</option>
                </select>
              </div>
              <div>
                <label className="text-xs font-semibold text-espresso-700">Clinical Notes &amp; Plan</label>
                <textarea
                  rows={3}
                  value={notesText}
                  onChange={(e) => setNotesText(e.target.value)}
                  className="input-ivory mt-1"
                  placeholder="Reference test (e.g. Bayley-4 / GSED-LF / ADOS-2) and support started…"
                />
              </div>
              <div className="flex justify-end gap-2 pt-1">
                <button type="button" onClick={() => setOutcomeTarget(null)} className="btn-linen">Cancel</button>
                <button type="submit" className="btn-espresso">Confirm &amp; Close SLA</button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
}
