import React, { useEffect, useState } from 'react';
import { useNavigate, useSearchParams } from 'react-router-dom';
import {
  Volume2,
  ArrowLeft,
  ArrowRight,
  CheckCircle2,
  AlertOctagon,
  Camera,
  Sparkles,
  WifiOff,
  Save,
} from 'lucide-react';
import api from '../utils/api';
import TriageBadge from '../components/TriageBadge';
import { useI18n } from '../i18n/I18nContext';
import { speakText } from '../i18n/translations';
import { cacheGet, cacheSet, enqueueAssessment } from '../offline/outbox';
import { generateSamplePoseKeypoints, localPreviewAssessment } from '../offline/localClinical';

const STEPS = ['Child & Consent', 'Growth', 'GSED CAT', 'Screens & Pose', 'Result'];

export default function VisitWizard({ offlineMode, onOutboxChange }) {
  const [params] = useSearchParams();
  const navigate = useNavigate();
  const { lang, t } = useI18n();

  const [step, setStep] = useState(0);
  const [children, setChildren] = useState([]);
  const [catalog, setCatalog] = useState(null);
  const [selectedChildId, setSelectedChildId] = useState(params.get('childId') || '');

  // Growth
  const [weightKg, setWeightKg] = useState('');
  const [heightCm, setHeightCm] = useState('');
  const [position, setPosition] = useState('L');
  const [hcCm, setHcCm] = useState('');
  const [muacCm, setMuacCm] = useState('');
  const [hb, setHb] = useState('');

  // GSED Adaptive CAT
  const [responses, setResponses] = useState({});
  const [catState, setCatState] = useState(null);
  const [catLoading, setCatLoading] = useState(false);

  // Screening extras
  const [parentConcern, setParentConcern] = useState('none');
  const [lostSkills, setLostSkills] = useState(false);
  const [phq1, setPhq1] = useState(0);
  const [phq2, setPhq2] = useState(0);
  const [whoMotor, setWhoMotor] = useState({});
  const [mchat, setMchat] = useState({});
  const [poseResult, setPoseResult] = useState(null);
  const [poseError, setPoseError] = useState('');
  const [notes, setNotes] = useState('');

  // Result
  const [submitResult, setSubmitResult] = useState(null);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    const load = async () => {
      try {
        if (offlineMode) {
          const cc = (await cacheGet('children')) || [];
          const cat = await cacheGet('catalog');
          setChildren(cc);
          setCatalog(cat);
          if (!selectedChildId && cc[0]) setSelectedChildId(cc[0].id);
        } else {
          const [cRes, catRes] = await Promise.all([
            api.get('/api/v2/children'),
            api.get('/api/v2/assessments/catalog'),
          ]);
          const list = cRes.data.items || [];
          setChildren(list);
          setCatalog(catRes.data);
          await cacheSet('children', list);
          await cacheSet('catalog', catRes.data);
          if (!selectedChildId && list[0]) setSelectedChildId(list[0].id);
        }
      } catch {
        const cc = (await cacheGet('children')) || [];
        const cat = await cacheGet('catalog');
        setChildren(cc);
        setCatalog(cat);
      }
    };
    load();
  }, [offlineMode]);

  const child = children.find((c) => c.id === selectedChildId);
  const ageMonths = child?.age?.corrected_months ?? child?.age?.chronological_months ?? 18;

  const fetchNextCat = async (respObj) => {
    if (offlineMode) return;
    setCatLoading(true);
    try {
      const { data } = await api.post('/api/v2/assessments/cat/next', {
        age_months: ageMonths,
        responses_so_far: respObj,
        min_items: 5,
        max_items: 12,
        target_sem: 1.6,
      });
      setCatState(data);
    } finally {
      setCatLoading(false);
    }
  };

  useEffect(() => {
    if (step === 2 && !offlineMode && !catState) {
      fetchNextCat(responses);
    }
  }, [step, offlineMode]);

  const answerCat = async (itemCode, val) => {
    const next = { ...responses, [itemCode]: val };
    setResponses(next);
    if (!offlineMode) await fetchNextCat(next);
  };

  const runPoseDemo = async (task, quality) => {
    setPoseError('');
    setPoseResult(null);
    if (offlineMode) {
      setPoseError('Pose check API requires online consent verification in this demo.');
      return;
    }
    try {
      const frames = generateSamplePoseKeypoints(quality);
      const { data } = await api.post('/api/v2/assessments/video-keypoints/evaluate', {
        child_id: selectedChildId,
        task,
        frames,
      });
      setPoseResult(data);
    } catch (err) {
      setPoseError(err?.response?.data?.detail || 'Pose check blocked.');
    }
  };

  const buildPayload = () => ({
    child_id: selectedChildId,
    weight_kg: weightKg ? Number(weightKg) : null,
    length_height_cm: heightCm ? Number(heightCm) : null,
    position,
    head_circ_cm: hcCm ? Number(hcCm) : null,
    muac_cm: muacCm ? Number(muacCm) : null,
    hemoglobin_g_dl: hb ? Number(hb) : null,
    item_responses: responses,
    mchat_responses: Object.keys(mchat).length ? mchat : null,
    who_motor_milestones: Object.keys(whoMotor).length ? whoMotor : null,
    parent_concern: parentConcern,
    lost_previously_acquired_skills: lostSkills,
    phq2_q1: Number(phq1),
    phq2_q2: Number(phq2),
    notes: notes || null,
    auto_create_referral: true,
  });

  const submitVisit = async () => {
    setError('');
    setSubmitting(true);
    const payload = buildPayload();
    try {
      if (offlineMode) {
        const queued = await enqueueAssessment(payload);
        if (onOutboxChange) await onOutboxChange();
        setSubmitResult({ offline: true, queued, preview: localPreviewAssessment(payload) });
        setStep(4);
      } else {
        const { data } = await api.post('/api/v2/assessments', payload);
        setSubmitResult({ offline: false, ...data });
        setStep(4);
      }
    } catch (err) {
      setError(err?.response?.data?.detail || 'Failed to save assessment.');
    } finally {
      setSubmitting(false);
    }
  };

  const offlineChecklist = (catalog?.gsed_sf_items || []).slice(0, 10);

  return (
    <div className="max-w-4xl mx-auto space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">Guided Developmental Visit</h1>
        <p className="text-sm text-slate-500">
          WHO growth standards · Adaptive GSED CAT · Red-flag safety rules · Calibrated ONNX risk + conformal abstention.
        </p>
      </div>

      {/* Stepper */}
      <div className="flex items-center gap-2 overflow-x-auto pb-1">
        {STEPS.map((label, idx) => (
          <button
            key={label}
            onClick={() => idx < 4 && setStep(idx)}
            className={`px-3 py-1.5 rounded-full text-xs font-semibold whitespace-nowrap border transition ${
              step === idx
                ? 'bg-teal-700 text-white border-teal-700'
                : idx < step
                  ? 'bg-teal-50 text-teal-800 border-teal-200'
                  : 'bg-white text-slate-400 border-slate-200'
            }`}
          >
            {idx + 1}. {label}
          </button>
        ))}
      </div>

      {error && <div className="rounded-xl bg-rose-50 border border-rose-200 px-4 py-2.5 text-xs text-rose-700 font-medium">{error}</div>}

      {/* Step 0: Child & Consent */}
      {step === 0 && (
        <div className="card p-6 space-y-4">
          <h2 className="font-bold text-slate-900">Select Child &amp; Confirm Consent</h2>
          <select
            value={selectedChildId}
            onChange={(e) => {
              setSelectedChildId(e.target.value);
              setCatState(null);
              setResponses({});
            }}
            className="w-full rounded-xl border border-slate-300 px-3.5 py-2.5 text-sm"
          >
            {children.map((c) => (
              <option key={c.id} value={c.id}>
                {c.display_name} ({c.external_code}) — {c.country_code} — {c.age?.corrected_months} mo corr
              </option>
            ))}
          </select>

          {child && (
            <div className="grid sm:grid-cols-3 gap-3 text-xs">
              <div className="rounded-xl bg-slate-50 p-3">
                <div className="text-slate-400">Age Used for Scoring</div>
                <div className="font-bold text-slate-900 mt-0.5">
                  {child.age?.used_corrected_age ? `${child.age.corrected_months} mo (preterm-corrected)` : `${child.age?.chronological_months} mo (chronological)`}
                </div>
              </div>
              <div className="rounded-xl bg-slate-50 p-3">
                <div className="text-slate-400">Core &amp; AI Consent</div>
                <div className="font-bold text-emerald-700 mt-0.5">
                  {child.consent?.scope_service ? 'Service ✓' : 'Revoked'} · {child.consent?.scope_ai_triage ? 'AI ✓' : 'AI Off'}
                </div>
              </div>
              <div className="rounded-xl bg-slate-50 p-3">
                <div className="text-slate-400">Pose Keypoint Consent</div>
                <div className="font-bold text-slate-900 mt-0.5">
                  {child.consent?.scope_video_keypoints ? 'Granted ✓' : 'Not granted (403 gated)'}
                </div>
              </div>
            </div>
          )}

          {offlineMode && (
            <div className="rounded-xl bg-amber-50 border border-amber-200 p-3 text-xs text-amber-900 flex items-center gap-2">
              <WifiOff className="w-4 h-4 shrink-0" /> Offline Field Mode active: visit will be queued locally in IndexedDB and synced idempotently later.
            </div>
          )}
        </div>
      )}

      {/* Step 1: Growth */}
      {step === 1 && (
        <div className="card p-6 space-y-4">
          <h2 className="font-bold text-slate-900">Anthropometry &amp; Nutrition (WHO 2006 Standards)</h2>
          <p className="text-xs text-slate-500">Server automatically applies the ±0.7 cm recumbent/standing conversion at 24 months, adjusted tails, and BIV flags.</p>
          <div className="grid sm:grid-cols-3 gap-4 text-sm">
            <div>
              <label className="text-xs font-semibold text-slate-600">Weight (kg)</label>
              <input type="number" step="0.1" value={weightKg} onChange={(e) => setWeightKg(e.target.value)} placeholder="e.g. 10.4" className="mt-1 w-full rounded-xl border border-slate-300 px-3 py-2" />
            </div>
            <div>
              <label className="text-xs font-semibold text-slate-600">Length / Height (cm)</label>
              <input type="number" step="0.1" value={heightCm} onChange={(e) => setHeightCm(e.target.value)} placeholder="e.g. 81.2" className="mt-1 w-full rounded-xl border border-slate-300 px-3 py-2" />
            </div>
            <div>
              <label className="text-xs font-semibold text-slate-600">Measurement Position</label>
              <select value={position} onChange={(e) => setPosition(e.target.value)} className="mt-1 w-full rounded-xl border border-slate-300 px-3 py-2">
                <option value="L">Recumbent Length (L)</option>
                <option value="H">Standing Height (H)</option>
              </select>
            </div>
            <div>
              <label className="text-xs font-semibold text-slate-600">Head Circumference (cm)</label>
              <input type="number" step="0.1" value={hcCm} onChange={(e) => setHcCm(e.target.value)} placeholder="e.g. 46.8" className="mt-1 w-full rounded-xl border border-slate-300 px-3 py-2" />
            </div>
            <div>
              <label className="text-xs font-semibold text-slate-600">MUAC (cm)</label>
              <input type="number" step="0.1" value={muacCm} onChange={(e) => setMuacCm(e.target.value)} placeholder="e.g. 14.2" className="mt-1 w-full rounded-xl border border-slate-300 px-3 py-2" />
            </div>
            <div>
              <label className="text-xs font-semibold text-slate-600">Hemoglobin (g/dL)</label>
              <input type="number" step="0.1" value={hb} onChange={(e) => setHb(e.target.value)} placeholder="e.g. 11.4" className="mt-1 w-full rounded-xl border border-slate-300 px-3 py-2" />
            </div>
          </div>
        </div>
      )}

      {/* Step 2: Adaptive GSED CAT */}
      {step === 2 && (
        <div className="card p-6 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="font-bold text-slate-900">WHO GSED Short Form — Adaptive Testing (CAT)</h2>
              <p className="text-xs text-slate-500">Domain-balanced Rasch Fisher-information selection cuts visit length dramatically.</p>
            </div>
            <div className="text-xs bg-teal-50 border border-teal-200 rounded-xl px-3 py-1.5 font-semibold text-teal-900">
              Answered: {Object.keys(responses).length}
              {catState?.d_score_estimate != null && ` · D=${catState.d_score_estimate} ± ${catState.sem} (DAZ ${catState.daz_estimate})`}
            </div>
          </div>

          {!offlineMode ? (
            catLoading ? (
              <div className="py-8 text-center text-sm text-slate-400">Selecting most informative item…</div>
            ) : catState?.done ? (
              <div className="rounded-2xl bg-emerald-50 border border-emerald-200 p-5 text-center space-y-1">
                <CheckCircle2 className="w-7 h-7 text-emerald-600 mx-auto" />
                <div className="font-bold text-emerald-900">Adaptive testing complete ({catState.stop_reason?.replace(/_/g, ' ')})</div>
                <div className="text-xs text-emerald-800">
                  Final estimate: D-score = <strong>{catState.d_score_estimate}</strong> (SEM ±{catState.sem}) · DAZ = <strong>{catState.daz_estimate}</strong> across {catState.n_answered} items.
                </div>
              </div>
            ) : catState?.next_item ? (
              <div className="rounded-2xl border border-slate-200 bg-slate-50 p-5 space-y-4">
                <div className="flex items-start justify-between gap-3">
                  <div>
                    <span className="text-[11px] font-semibold uppercase tracking-wider text-teal-700 bg-teal-100 px-2 py-0.5 rounded-full">
                      {catState.next_item.domain.replace(/_/g, ' ')} · τ={catState.next_item.tau}
                    </span>
                    <div className="text-base font-bold text-slate-900 mt-2">{catState.next_item.label}</div>
                    <div className="text-[11px] text-slate-400 font-mono mt-0.5">{catState.next_item.item}</div>
                  </div>
                  <button
                    onClick={() => speakText(catState.next_item.label, lang)}
                    className="btn-secondary text-xs py-1.5 px-2.5 shrink-0"
                  >
                    <Volume2 className="w-4 h-4" /> {t('readAloud')}
                  </button>
                </div>
                <div className="grid grid-cols-2 gap-3">
                  <button onClick={() => answerCat(catState.next_item.item, 1)} className="rounded-xl bg-emerald-600 hover:bg-emerald-700 text-white py-3 font-semibold text-sm transition">
                    Yes — Child does this
                  </button>
                  <button onClick={() => answerCat(catState.next_item.item, 0)} className="rounded-xl bg-slate-700 hover:bg-slate-800 text-white py-3 font-semibold text-sm transition">
                    Not yet
                  </button>
                </div>
              </div>
            ) : null
          ) : (
            <div className="space-y-2 max-h-80 overflow-y-auto">
              {offlineChecklist.map((it) => (
                <div key={it.item} className="flex items-center justify-between gap-3 p-3 rounded-xl bg-slate-50 border border-slate-200 text-xs">
                  <span className="font-medium text-slate-800">{it.label}</span>
                  <div className="flex gap-1.5 shrink-0">
                    <button onClick={() => setResponses({ ...responses, [it.item]: 1 })} className={`px-2.5 py-1 rounded-lg font-semibold ${responses[it.item] === 1 ? 'bg-emerald-600 text-white' : 'bg-white border border-slate-300'}`}>Yes</button>
                    <button onClick={() => setResponses({ ...responses, [it.item]: 0 })} className={`px-2.5 py-1 rounded-lg font-semibold ${responses[it.item] === 0 ? 'bg-slate-700 text-white' : 'bg-white border border-slate-300'}`}>No</button>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Step 3: Red flags, M-CHAT-R, WHO Motor, PHQ-2, Optional Pose */}
      {step === 3 && (
        <div className="space-y-4">
          <div className="card p-5 space-y-4">
            <h2 className="font-bold text-slate-900">Parental Concern &amp; Non-Overridable Red Flags</h2>
            <label className="flex items-center gap-3 p-3 rounded-xl bg-rose-50 border border-rose-200 cursor-pointer">
              <input type="checkbox" checked={lostSkills} onChange={(e) => setLostSkills(e.target.checked)} className="h-4 w-4 accent-rose-600" />
              <div className="text-xs">
                <div className="font-bold text-rose-900">Loss of previously acquired skills (regression)?</div>
                <div className="text-rose-700">Non-overridable red flag: forces urgent referral regardless of ML probability.</div>
              </div>
            </label>
            <div className="grid sm:grid-cols-3 gap-3 text-xs">
              <div>
                <label className="font-semibold text-slate-600">Parental Concern (PEDS-style)</label>
                <select value={parentConcern} onChange={(e) => setParentConcern(e.target.value)} className="mt-1 w-full rounded-xl border border-slate-300 px-3 py-2">
                  <option value="none">No concerns</option>
                  <option value="some_concern">Some concern</option>
                  <option value="high">High concern</option>
                </select>
              </div>
              <div>
                <label className="font-semibold text-slate-600">Caregiver PHQ-2 Q1 (0–3)</label>
                <input type="number" min="0" max="3" value={phq1} onChange={(e) => setPhq1(e.target.value)} className="mt-1 w-full rounded-xl border border-slate-300 px-3 py-2" />
              </div>
              <div>
                <label className="font-semibold text-slate-600">Caregiver PHQ-2 Q2 (0–3)</label>
                <input type="number" min="0" max="3" value={phq2} onChange={(e) => setPhq2(e.target.value)} className="mt-1 w-full rounded-xl border border-slate-300 px-3 py-2" />
              </div>
            </div>
          </div>

          <div className="card p-5 space-y-3">
            <h3 className="font-bold text-slate-900 text-sm">WHO 6 Gross Motor Milestone Windows</h3>
            <div className="grid sm:grid-cols-2 gap-2 text-xs">
              {(catalog?.who_motor_milestones || []).map((ms) => (
                <label key={ms.id} className="flex items-center justify-between gap-2 p-2.5 rounded-lg bg-slate-50 border border-slate-200">
                  <span>{ms.label} <span className="text-slate-400">(p99: {ms.p99_months}m)</span></span>
                  <select
                    value={whoMotor[ms.id] === undefined ? '' : whoMotor[ms.id] ? 'yes' : 'no'}
                    onChange={(e) => {
                      const v = e.target.value;
                      setWhoMotor((prev) => {
                        const copy = { ...prev };
                        if (v === '') delete copy[ms.id];
                        else copy[ms.id] = v === 'yes';
                        return copy;
                      });
                    }}
                    className="rounded border border-slate-300 px-1.5 py-0.5 text-[11px]"
                  >
                    <option value="">Skip</option>
                    <option value="yes">Achieved</option>
                    <option value="no">Not yet</option>
                  </select>
                </label>
              ))}
            </div>
          </div>

          {ageMonths >= 16 && ageMonths <= 30.5 && (
            <div className="card p-5 space-y-2">
              <h3 className="font-bold text-slate-900 text-sm">M-CHAT-R Quick Screen (16–30 mo)</h3>
              <p className="text-xs text-slate-500">Optional during visit — items 2, 5, 12 are reverse-scored automatically.</p>
              <div className="max-h-48 overflow-y-auto space-y-1.5 text-xs">
                {(catalog?.mchat_r_items || []).map((it) => (
                  <div key={it.num} className="flex items-center justify-between gap-2 p-2 rounded-lg bg-slate-50">
                    <span>{it.num}. {it.text}</span>
                    <div className="flex gap-1 shrink-0">
                      <button type="button" onClick={() => setMchat({ ...mchat, [it.num]: true })} className={`px-2 py-0.5 rounded font-semibold ${mchat[it.num] === true ? 'bg-teal-700 text-white' : 'bg-white border border-slate-300'}`}>Yes</button>
                      <button type="button" onClick={() => setMchat({ ...mchat, [it.num]: false })} className={`px-2 py-0.5 rounded font-semibold ${mchat[it.num] === false ? 'bg-slate-700 text-white' : 'bg-white border border-slate-300'}`}>No</button>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Experimental Pose Keypoint Check */}
          <div className="card p-5 space-y-3 border-indigo-200/80">
            <div className="flex items-center justify-between gap-2">
              <h3 className="font-bold text-slate-900 text-sm flex items-center gap-1.5">
                <Camera className="w-4 h-4 text-indigo-600" /> Experimental Pose Keypoint QC (No Raw Video Uploaded)
              </h3>
              <span className="text-[10px] font-semibold uppercase px-2 py-0.5 rounded-full bg-indigo-50 text-indigo-700 border border-indigo-200">Consent-Gated</span>
            </div>
            <div className="flex flex-wrap gap-2">
              <button type="button" onClick={() => runPoseDemo('independent_sitting', 'good_sitting')} className="btn-secondary text-xs py-1.5">Test Sitting Keypoints</button>
              <button type="button" onClick={() => runPoseDemo('independent_walking', 'walking')} className="btn-secondary text-xs py-1.5">Test Walking Keypoints</button>
              <button type="button" onClick={() => runPoseDemo('independent_sitting', 'low_visibility')} className="btn-secondary text-xs py-1.5">Test Poor Lighting (Retake)</button>
            </div>
            {poseError && <div className="text-xs text-rose-700 bg-rose-50 border border-rose-200 rounded-xl p-2.5">{poseError}</div>}
            {poseResult && (
              <div className="text-xs bg-indigo-50 border border-indigo-200 rounded-xl p-3 text-indigo-900">
                <strong>{poseResult.label || '[EXPERIMENTAL]'}</strong> · Status: <strong>{poseResult.status}</strong> · QC passed: {String(poseResult.qc_passed)} · Vis: {poseResult.visibility_mean}
                <div className="mt-1 opacity-80">{poseResult.explanation || (poseResult.reasons || []).join(' ')}</div>
              </div>
            )}
          </div>

          <div className="card p-4">
            <label className="text-xs font-semibold text-slate-600">Visit Notes</label>
            <textarea rows={2} value={notes} onChange={(e) => setNotes(e.target.value)} className="mt-1 w-full rounded-xl border border-slate-300 px-3 py-2 text-sm" placeholder="Observations, caregiver questions, follow-up plan…" />
          </div>
        </div>
      )}

      {/* Step 4: Result Card */}
      {step === 4 && submitResult && (
        <div className="card p-6 space-y-5">
          {submitResult.offline ? (
            <div className="space-y-3">
              <div className="flex items-center gap-3">
                <TriageBadge status={submitResult.preview.final_triage} size="lg" />
                <span className="text-xs font-semibold text-amber-800 bg-amber-50 border border-amber-200 rounded-full px-3 py-1">Queued in IndexedDB Outbox</span>
              </div>
              <p className="text-sm text-slate-700">{submitResult.preview.fusion_reason}</p>
              <div className="flex gap-2">
                <button onClick={() => navigate('/children')} className="btn-primary text-xs">Return to Registry</button>
              </div>
            </div>
          ) : (
            (() => {
              const a = submitResult.assessment;
              const p = submitResult.pipeline;
              return (
                <>
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <div>
                      <div className="text-xs text-slate-400 uppercase font-semibold">Assessment Complete</div>
                      <h2 className="text-xl font-bold text-slate-900 mt-0.5 flex items-center gap-3">
                        Result: <TriageBadge status={a.final_triage} size="lg" />
                      </h2>
                    </div>
                    {a.ml_probability != null && (
                      <div className="text-end bg-slate-50 border border-slate-200 rounded-xl px-4 py-2">
                        <div className="text-[10px] uppercase text-slate-400 font-semibold">Calibrated Prognostic Risk</div>
                        <div className="text-2xl font-bold text-slate-900">{(a.ml_probability * 100).toFixed(1)}%</div>
                        <div className="text-[11px] text-slate-500">Conformal: [{(a.conformal_set || []).join(', ')}] {a.conformal_abstained ? '(abstained)' : ''}</div>
                      </div>
                    )}
                  </div>

                  {a.red_flags?.length > 0 && (
                    <div className="rounded-xl bg-rose-50 border border-rose-300 p-4 space-y-1">
                      <div className="flex items-center gap-2 font-bold text-rose-800 text-sm">
                        <AlertOctagon className="w-4 h-4" /> Non-Overridable Red Flag(s) Triggered
                      </div>
                      {a.red_flags.map((rf, idx) => (
                        <div key={idx} className="text-xs text-rose-900">• <strong>{rf.title}</strong> ({rf.severity}): {rf.detail}</div>
                      ))}
                    </div>
                  )}

                  <div className="grid sm:grid-cols-4 gap-3 text-xs">
                    <div className="rounded-xl bg-slate-50 p-3"><div className="text-slate-400">D-score ± SEM</div><div className="font-bold text-slate-900">{a.d_score ?? '—'} ± {a.d_sem ?? '—'}</div></div>
                    <div className="rounded-xl bg-slate-50 p-3"><div className="text-slate-400">Corrected DAZ</div><div className="font-bold text-slate-900">{a.daz_corrected ?? '—'}</div></div>
                    <div className="rounded-xl bg-slate-50 p-3"><div className="text-slate-400">WHO HAZ / WAZ / WHZ</div><div className="font-bold text-slate-900">{a.haz ?? '—'} / {a.waz ?? '—'} / {a.whz ?? '—'}</div></div>
                    <div className="rounded-xl bg-slate-50 p-3"><div className="text-slate-400">M-CHAT-R</div><div className="font-bold text-slate-900">{a.mchat_band || 'N/A'}</div></div>
                  </div>

                  {(a.ml_severe_probability != null || a.predicted_next_daz != null) && (
                    <div className="grid sm:grid-cols-2 gap-3 text-xs">
                      <div className="rounded-xl bg-rose-50/60 border border-rose-200 p-3">
                        <div className="text-rose-700 font-semibold">Head 2 · Severe Delay Risk (next DAZ &lt; −2)</div>
                        <div className="text-lg font-bold text-rose-900 mt-0.5">
                          {a.ml_severe_probability != null ? `${(a.ml_severe_probability * 100).toFixed(1)}%` : '—'}
                        </div>
                      </div>
                      <div className="rounded-xl bg-indigo-50/60 border border-indigo-200 p-3">
                        <div className="text-indigo-700 font-semibold">Head 3 · Next-Visit Forecasted DAZ (90% Conformal PI)</div>
                        <div className="text-lg font-bold text-indigo-900 mt-0.5">
                          {a.predicted_next_daz != null ? `${a.predicted_next_daz} SD` : '—'}
                          {a.predicted_next_daz_ci90?.length === 2 && (
                            <span className="text-xs font-medium text-indigo-700 ms-2">
                              [{a.predicted_next_daz_ci90[0]}, {a.predicted_next_daz_ci90[1]}]
                            </span>
                          )}
                        </div>
                      </div>
                    </div>
                  )}

                  <div className="rounded-xl bg-teal-50 border border-teal-200 p-3 text-xs text-teal-900 flex items-start gap-2">
                    <Sparkles className="w-4 h-4 shrink-0 mt-0.5" />
                    <div><strong>Decision rationale:</strong> {p?.fusion_reason}</div>
                  </div>

                  {submitResult.referral_created && (
                    <div className="rounded-xl bg-amber-50 border border-amber-200 p-3 text-xs text-amber-900">
                      Closed-loop referral automatically created (urgency: <strong>{submitResult.referral_created.urgency}</strong>). Track it under Referrals.
                    </div>
                  )}

                  <div className="flex flex-wrap gap-2">
                    <button onClick={() => navigate(`/children/${selectedChildId}`)} className="btn-primary text-xs">Open Child Passport</button>
                    <button onClick={() => navigate('/referrals')} className="btn-secondary text-xs">Go to Referrals</button>
                  </div>
                </>
              );
            })()
          )}
        </div>
      )}

      {/* Navigation Footer */}
      {step < 4 && (
        <div className="flex items-center justify-between pt-2">
          <button onClick={() => setStep((s) => Math.max(0, s - 1))} disabled={step === 0} className="btn-secondary">
            <ArrowLeft className="w-4 h-4" /> Back
          </button>
          {step < 3 ? (
            <button onClick={() => setStep((s) => Math.min(3, s + 1))} disabled={step === 0 && !selectedChildId} className="btn-primary">
              Continue <ArrowRight className="w-4 h-4" />
            </button>
          ) : (
            <button onClick={submitVisit} disabled={submitting} className="btn-primary">
              <Save className="w-4 h-4" /> {submitting ? 'Scoring…' : offlineMode ? 'Queue Visit Offline' : 'Score & Save Visit'}
            </button>
          )}
        </div>
      )}
    </div>
  );
}
