import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { Clock, CheckCircle2, AlertCircle, Stethoscope, X } from 'lucide-react';
import api from '../utils/api';

const SLA_STYLE = {
  met: 'bg-emerald-50 text-emerald-700 border-emerald-200',
  on_track: 'bg-sky-50 text-sky-700 border-sky-200',
  at_risk: 'bg-amber-50 text-amber-800 border-amber-200',
  overdue: 'bg-rose-50 text-rose-700 border-rose-200',
  breached: 'bg-rose-50 text-rose-700 border-rose-200',
};

const NEXT_STAGE = {
  created: 'scheduled',
  scheduled: 'attended',
  attended: 'evaluated',
  evaluated: 'support_started',
  support_started: 'closed',
};

export default function ReferralLoop({ user }) {
  const [referrals, setReferrals] = useState([]);
  const [loading, setLoading] = useState(true);
  const [outcomeTarget, setOutcomeTarget] = useState(null);
  const [outcomeText, setOutcomeText] = useState('confirmed_delay_receiving_support');
  const [notesText, setNotesText] = useState('');
  const [err, setErr] = useState('');

  const canConfirmOutcome = ['clinician', 'supervisor', 'admin'].includes(user?.role);

  const load = async () => {
    setLoading(true);
    try {
      const { data } = await api.get('/api/v2/referrals');
      setReferrals(data.items || []);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, []);

  const advance = async (r, nextStatus) => {
    setErr('');
    try {
      await api.patch(`/api/v2/referrals/${r.id}/status`, { status: nextStatus });
      await load();
    } catch (e) {
      setErr(e?.response?.data?.detail || 'Failed to update referral status.');
    }
  };

  const saveOutcome = async (e) => {
    e.preventDefault();
    setErr('');
    try {
      await api.patch(`/api/v2/referrals/${outcomeTarget.id}/status`, {
        status: 'support_started',
        clinician_reference_outcome: outcomeText,
        clinician_notes: notesText,
      });
      setOutcomeTarget(null);
      setNotesText('');
      await load();
    } catch (e2) {
      setErr(e2?.response?.data?.detail || 'Failed to record clinician outcome.');
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">Closed-Loop Referral Tracker</h1>
        <p className="text-sm text-slate-500">
          North-star SLA: evaluation within <strong>45 days</strong> and early-intervention support within <strong>90 days</strong>.
          Clinician outcomes become future gold-standard validation labels.
        </p>
      </div>

      {err && <div className="rounded-xl bg-rose-50 border border-rose-200 px-4 py-2.5 text-xs text-rose-700 font-medium">{err}</div>}

      {loading ? (
        <div className="card p-10 text-center text-sm text-slate-500">Loading referrals…</div>
      ) : referrals.length === 0 ? (
        <div className="card p-10 text-center text-sm text-slate-500">No referrals recorded yet.</div>
      ) : (
        <div className="space-y-3">
          {referrals.map((r) => (
            <div key={r.id} className="card p-5 flex flex-col lg:flex-row lg:items-center justify-between gap-4">
              <div className="space-y-1.5 min-w-0">
                <div className="flex flex-wrap items-center gap-2">
                  <Link to={`/children/${r.child_id}`} className="font-bold text-slate-900 hover:text-teal-700">
                    {r.child_name || r.child_id}
                  </Link>
                  <span className="text-xs font-mono text-slate-400">{r.child_code} · {r.country_code}</span>
                  <span className={`text-[11px] font-semibold px-2 py-0.5 rounded-full border ${r.urgency === 'urgent_48h' ? 'bg-rose-100 text-rose-800 border-rose-300' : 'bg-amber-50 text-amber-800 border-amber-200'}`}>
                    {r.urgency}
                  </span>
                  <span className="text-[11px] font-semibold uppercase tracking-wide px-2 py-0.5 rounded-full bg-slate-100 text-slate-700">
                    {r.status.replace(/_/g, ' ')}
                  </span>
                </div>
                <p className="text-sm text-slate-700">{r.reason}</p>
                <div className="text-xs text-slate-500">Target service: {r.target_service}</div>
                <div className="flex flex-wrap gap-2 pt-1 text-[11px]">
                  <span className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 font-medium ${SLA_STYLE[r.sla_45d_evaluation]}`}>
                    <Clock className="w-3 h-3" /> 45d Eval: {r.days_to_evaluation != null ? `${r.days_to_evaluation}d (${r.sla_45d_evaluation})` : `${r.days_open}d open (${r.sla_45d_evaluation})`}
                  </span>
                  <span className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 font-medium ${SLA_STYLE[r.sla_90d_support]}`}>
                    <CheckCircle2 className="w-3 h-3" /> 90d Support: {r.days_to_support != null ? `${r.days_to_support}d (${r.sla_90d_support})` : `${r.sla_90d_support}`}
                  </span>
                  {r.clinician_reference_outcome && (
                    <span className="inline-flex items-center gap-1 rounded-full bg-indigo-50 border border-indigo-200 text-indigo-800 px-2.5 py-0.5 font-semibold">
                      <Stethoscope className="w-3 h-3" /> Outcome: {r.clinician_reference_outcome}
                    </span>
                  )}
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-2 shrink-0">
                {NEXT_STAGE[r.status] && (
                  <button onClick={() => advance(r, NEXT_STAGE[r.status])} className="btn-secondary text-xs py-2">
                    Advance → {NEXT_STAGE[r.status].replace(/_/g, ' ')}
                  </button>
                )}
                {canConfirmOutcome ? (
                  <button onClick={() => setOutcomeTarget(r)} className="btn-primary text-xs py-2">
                    <Stethoscope className="w-3.5 h-3.5" /> Record Outcome
                  </button>
                ) : (
                  <span className="inline-flex items-center gap-1 text-[11px] text-slate-400">
                    <AlertCircle className="w-3.5 h-3.5" /> Clinician role confirms outcome
                  </span>
                )}
              </div>
            </div>
          ))}
        </div>
      )}

      {outcomeTarget && (
        <div className="fixed inset-0 z-50 bg-slate-900/50 flex items-center justify-center p-4">
          <div className="bg-white rounded-2xl max-w-md w-full p-6 shadow-2xl">
            <div className="flex items-center justify-between mb-3">
              <h2 className="text-lg font-bold text-slate-900">Record Clinician Reference Outcome</h2>
              <button onClick={() => setOutcomeTarget(null)}><X className="w-5 h-5 text-slate-400" /></button>
            </div>
            <p className="text-xs text-slate-500 mb-4">
              For <strong>{outcomeTarget.child_name}</strong> — this verified diagnostic outcome feeds future TRIPOD+AI external recalibration (with consent).
            </p>
            <form onSubmit={saveOutcome} className="space-y-3 text-sm">
              <div>
                <label className="text-xs font-semibold text-slate-600">Confirmed Outcome</label>
                <select value={outcomeText} onChange={(e) => setOutcomeText(e.target.value)} className="mt-1 w-full rounded-xl border border-slate-300 px-3 py-2">
                  <option value="typical_no_delay_confirmed">Typical / No Delay Confirmed</option>
                  <option value="mild_expressive_language_delay">Mild Expressive Language Delay</option>
                  <option value="global_developmental_delay">Global Developmental Delay (GDD)</option>
                  <option value="autism_spectrum_confirmed">Autism Spectrum Condition Confirmed</option>
                  <option value="confirmed_speech_delay_with_mam">Speech Delay with Undernutrition</option>
                  <option value="hearing_vision_impairment">Hearing / Vision Impairment Identified</option>
                </select>
              </div>
              <div>
                <label className="text-xs font-semibold text-slate-600">Clinical Notes &amp; Plan</label>
                <textarea rows={3} value={notesText} onChange={(e) => setNotesText(e.target.value)} className="mt-1 w-full rounded-xl border border-slate-300 px-3 py-2" placeholder="Reference test (e.g. Bayley-4 / GSED-LF / ADOS-2) and support started…" />
              </div>
              <div className="flex justify-end gap-2 pt-2">
                <button type="button" onClick={() => setOutcomeTarget(null)} className="btn-secondary">Cancel</button>
                <button type="submit" className="btn-primary">Confirm &amp; Close SLA</button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
}
