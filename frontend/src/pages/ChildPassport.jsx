import React, { useEffect, useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import {
  ResponsiveContainer,
  ComposedChart,
  Area,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  BarChart,
  Bar,
  Cell,
  ReferenceLine,
} from 'recharts';
import { Download, FileText, ShieldCheck, ClipboardPlus, ArrowLeft, Sparkles, Volume2, AlertCircle } from 'lucide-react';
import jsPDF from 'jspdf';
import api from '../utils/api';
import TriageBadge from '../components/TriageBadge';
import { useI18n } from '../i18n/I18nContext';
import { speakText } from '../i18n/translations';

function cleanModelLabel(raw) {
  if (!raw) return 'rules-only';
  return String(raw).replace(/[-_]?v\d+(\.\d+)*[a-z0-9-]*/gi, '');
}

export default function ChildPassport() {
  const { childId } = useParams();
  const { t, lang } = useI18n();
  const [child, setChild] = useState(null);
  const [traj, setTraj] = useState(null);
  const [assessments, setAssessments] = useState([]);
  const [savingConsent, setSavingConsent] = useState(false);
  const [err, setErr] = useState('');

  const load = async () => {
    setErr('');
    try {
      const [cRes, tRes, aRes] = await Promise.all([
        api.get(`/api/children/${childId}`),
        api.get(`/api/children/${childId}/trajectory`),
        api.get(`/api/assessments/child/${childId}`),
      ]);
      setChild(cRes.data);
      setTraj(tRes.data);
      setAssessments(aRes.data.items || []);
    } catch (e) {
      setErr(e?.response?.data?.detail || 'Failed to load child passport.');
    }
  };

  useEffect(() => {
    load();
  }, [childId]);

  const toggleConsent = async (field, nextVal) => {
    setSavingConsent(true);
    setErr('');
    try {
      await api.put(`/api/children/${childId}/consent`, { [field]: nextVal });
      await load();
    } catch (e) {
      setErr(e?.response?.data?.detail || 'Could not update consent settings.');
    } finally {
      setSavingConsent(false);
    }
  };

  const downloadFhir = async () => {
    setErr('');
    try {
      const { data } = await api.get(`/fhir/R4/Patient/${childId}/$everything`);
      const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/fhir+json' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `smile-fhir-${child.external_code}.json`;
      a.click();
      URL.revokeObjectURL(url);
    } catch (e) {
      setErr(e?.response?.data?.detail || 'FHIR R4 export failed (verify active service consent).');
    }
  };

  const downloadPdf = () => {
    const latest = assessments[0];
    const doc = new jsPDF();
    doc.setFillColor(74, 51, 34);
    doc.rect(0, 0, 210, 28, 'F');
    doc.setTextColor(255, 253, 249);
    doc.setFontSize(18);
    doc.text('SMILE — Child Development Passport', 14, 18);

    doc.setTextColor(36, 25, 17);
    doc.setFontSize(11);
    doc.text(`Child: ${child.display_name} (${child.external_code})`, 14, 40);
    doc.text(`Country: ${child.country_code} | Sex: ${child.sex} | GA: ${child.gestational_age_weeks} wk`, 14, 47);
    doc.text(`Age: ${child.age.chronological_months} mo (corrected: ${child.age.corrected_months} mo)`, 14, 54);
    if (latest) {
      doc.setFontSize(13);
      doc.setTextColor(74, 51, 34);
      doc.text('Latest Assessment Summary', 14, 68);
      doc.setTextColor(36, 25, 17);
      doc.setFontSize(10);
      doc.text(`Date: ${latest.assessed_at?.slice(0, 10)} | Triage: ${latest.final_triage.toUpperCase()}`, 14, 76);
      doc.text(`D-score: ${latest.d_score ?? 'N/A'} (SEM ${latest.d_sem ?? 'N/A'}) | DAZ (corr): ${latest.daz_corrected ?? 'N/A'}`, 14, 83);
      doc.text(`WHO Growth: HAZ=${latest.haz ?? 'N/A'} | WAZ=${latest.waz ?? 'N/A'} | WHZ=${latest.whz ?? 'N/A'} | HCZ=${latest.hcz ?? 'N/A'}`, 14, 90);
      doc.text(`Model: ${cleanModelLabel(latest.model_version)} | Risk (DAZ<-1): ${latest.ml_probability != null ? (latest.ml_probability * 100).toFixed(1) + '%' : 'N/A'} | Severe (DAZ<-2): ${latest.ml_severe_probability != null ? (latest.ml_severe_probability * 100).toFixed(1) + '%' : 'N/A'}`, 14, 97);
      const ciText = latest.predicted_next_daz_ci90?.length === 2 ? ` [${latest.predicted_next_daz_ci90[0]}, ${latest.predicted_next_daz_ci90[1]}]` : '';
      doc.text(`Conformal Set: [${(latest.conformal_set || []).join(', ')}] | Next-Visit Forecast DAZ: ${latest.predicted_next_daz ?? 'N/A'}${ciText}`, 14, 104);
      doc.setFontSize(12);
      doc.setTextColor(74, 51, 34);
      doc.text('Nurturing Care Plan', 14, 118);
      doc.setTextColor(36, 25, 17);
      doc.setFontSize(9);
      let y = 126;
      (latest.recommended_activities || []).forEach((act) => {
        const lines = doc.splitTextToSize(`• ${act.title} (${act.domain}): ${act.instruction}`, 180);
        doc.text(lines, 14, y);
        y += lines.length * 5 + 3;
      });
    }
    doc.setFontSize(8);
    doc.setTextColor(107, 86, 70);
    doc.text('Decision support only — screening is not a medical diagnosis.', 14, 282);
    doc.save(`smile-passport-${child.external_code}.pdf`);
  };

  if (err && (!child || !traj)) {
    return (
      <div className="card-ivory p-8 text-center space-y-3">
        <div className="inline-flex items-center gap-2 text-terracotta-800 font-semibold text-sm">
          <AlertCircle className="w-4 h-4" /> {err}
        </div>
        <div>
          <Link to="/children" className="btn-linen text-xs">
            <ArrowLeft className="w-3.5 h-3.5" /> Back to Registry
          </Link>
        </div>
      </div>
    );
  }

  if (!child || !traj) {
    return <div className="card-ivory p-10 text-center text-sm text-espresso-600">Loading passport…</div>;
  }

  const centileMap = new Map();
  (traj.centiles || []).forEach((pt) => {
    if (pt.age_months <= 42) {
      centileMap.set(Math.round(pt.age_months), {
        age_months: Math.round(pt.age_months),
        p10: pt.p10,
        p50: pt.p50,
        p90: pt.p90,
        child_d: null,
      });
    }
  });
  (traj.visits || []).forEach((v) => {
    if (v.d_score == null) return;
    const m = Math.round(v.corrected_months);
    const existing = centileMap.get(m) || { age_months: m, p10: null, p50: null, p90: null, child_d: null };
    centileMap.set(m, { ...existing, child_d: v.d_score });
  });
  const chartData = Array.from(centileMap.values()).sort((a, b) => a.age_months - b.age_months);

  const latest = assessments[0];
  const growthSeries = (traj.visits || []).map((v) => ({
    age: `${v.corrected_months}m`,
    HAZ: v.haz,
    WAZ: v.waz,
    WHZ: v.whz,
  }));

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <Link to="/children" className="inline-flex items-center gap-1 text-xs font-semibold text-espresso-700 hover:text-espresso-900 hover:underline mb-2">
            <ArrowLeft className="w-3.5 h-3.5" /> Back to registry
          </Link>
          <div className="flex flex-wrap items-center gap-3">
            <h1 className="font-display text-2xl sm:text-3xl font-semibold text-espresso-900">{child.display_name}</h1>
            <TriageBadge status={child.latest_triage || 'not_screened'} size="lg" />
          </div>
          <p className="text-sm text-espresso-600 mt-1">
            <span className="font-mono">{child.external_code}</span> · {child.country_code} · {child.sex} · GA {child.gestational_age_weeks} wk
            {child.age?.used_corrected_age && (
              <span className="ms-2 rounded-full bg-ochre-50 border border-ochre-200 text-ochre-800 px-2.5 py-0.5 text-xs font-semibold">
                Corrected age: {child.age.corrected_months} mo (chronological {child.age.chronological_months} mo)
              </span>
            )}
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <button type="button" onClick={downloadFhir} className="btn-linen text-xs"><Download className="w-3.5 h-3.5" /> {t('exportFhir')}</button>
          <button type="button" onClick={downloadPdf} className="btn-linen text-xs"><FileText className="w-3.5 h-3.5" /> {t('exportPdf')}</button>
          <Link to={`/visit?childId=${child.id}`} className="btn-espresso text-xs"><ClipboardPlus className="w-3.5 h-3.5" /> {t('startVisit')}</Link>
        </div>
      </div>

      {err && (
        <div className="rounded-xl bg-terracotta-50 border border-terracotta-200 px-4 py-2.5 text-xs text-terracotta-800 flex items-center gap-2 font-medium">
          <AlertCircle className="w-4 h-4 shrink-0" /> {err}
        </div>
      )}

      <div className="grid lg:grid-cols-2 gap-5">
        <div className="card-ivory p-5">
          <h2 className="font-semibold text-espresso-900 text-sm">WHO GSED D-score Developmental Growth Chart</h2>
          <p className="text-xs text-espresso-600 mb-3">Child trajectory overlaid on P10 / P50 / P90 global reference centiles</p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={chartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#DFD3C2" />
                <XAxis dataKey="age_months" unit="m" tick={{ fontSize: 11, fill: '#6B5646' }} />
                <YAxis tick={{ fontSize: 11, fill: '#6B5646' }} domain={['auto', 'auto']} />
                <Tooltip contentStyle={{ backgroundColor: '#FFFDF9', borderColor: '#CBB9A3', borderRadius: 12, fontSize: 12 }} />
                <Area type="monotone" dataKey="p90" stroke="#AE967D" strokeDasharray="4 4" fill="#EFE7DA" name="P90" connectNulls />
                <Line type="monotone" dataKey="p50" stroke="#85705F" dot={false} strokeWidth={1.5} name="P50 (Median)" connectNulls />
                <Line type="monotone" dataKey="p10" stroke="#A86B19" dot={false} strokeDasharray="4 4" strokeWidth={1.5} name="P10" connectNulls />
                <Line type="monotone" dataKey="child_d" stroke="#2B5E49" strokeWidth={3} dot={{ r: 5, fill: '#2B5E49', stroke: '#FFFDF9', strokeWidth: 1.5 }} name={child.display_name} connectNulls />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="card-ivory p-5">
          <h2 className="font-semibold text-espresso-900 text-sm">WHO Anthropometry Z-Scores History</h2>
          <p className="text-xs text-espresso-600 mb-3">HAZ (stunting), WAZ (underweight), WHZ (wasting) — threshold line at −2 SD</p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={growthSeries}>
                <CartesianGrid strokeDasharray="3 3" stroke="#DFD3C2" />
                <XAxis dataKey="age" tick={{ fontSize: 11, fill: '#6B5646' }} />
                <YAxis tick={{ fontSize: 11, fill: '#6B5646' }} domain={[-4, 3]} />
                <Tooltip contentStyle={{ backgroundColor: '#FFFDF9', borderColor: '#CBB9A3', borderRadius: 12, fontSize: 12 }} />
                <ReferenceLine y={-2} stroke="#B2432F" strokeDasharray="4 4" />
                <Bar dataKey="HAZ" fill="#2B5E49" radius={[4, 4, 0, 0]} />
                <Bar dataKey="WAZ" fill="#4A3322" radius={[4, 4, 0, 0]} />
                <Bar dataKey="WHZ" fill="#A86B19" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      <div className="grid lg:grid-cols-3 gap-5">
        <div className="lg:col-span-2 card-ivory p-5 space-y-3">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <h2 className="font-semibold text-espresso-900 text-sm flex items-center gap-1.5">
                <Sparkles className="w-4 h-4 text-ochre-600" /> Latest Visit Explainability &amp; Uncertainty
              </h2>
              <p className="text-xs text-espresso-600">
                {latest ? `${latest.assessed_at?.slice(0, 10)} · Model ${cleanModelLabel(latest.model_version)}` : 'No assessments yet'}
              </p>
            </div>
            {latest?.ml_probability != null && (
              <div className="flex flex-wrap gap-4 text-end">
                <div>
                  <div className="text-[10px] uppercase text-espresso-500 font-semibold">Risk (DAZ&lt;−1)</div>
                  <div className="text-lg font-bold text-espresso-900">{(latest.ml_probability * 100).toFixed(1)}%</div>
                  <div className="text-[11px] text-espresso-600">
                    Conformal: [{(latest.conformal_set || []).join(', ')}]
                  </div>
                </div>
                {latest.ml_severe_probability != null && (
                  <div>
                    <div className="text-[10px] uppercase text-terracotta-600 font-semibold">Severe (DAZ&lt;−2)</div>
                    <div className="text-lg font-bold text-terracotta-800">{(latest.ml_severe_probability * 100).toFixed(1)}%</div>
                  </div>
                )}
                {latest.predicted_next_daz != null && (
                  <div>
                    <div className="text-[10px] uppercase text-cocoa-600 font-semibold">Next DAZ (90% PI)</div>
                    <div className="text-lg font-bold text-cocoa-800">{latest.predicted_next_daz} SD</div>
                    {latest.predicted_next_daz_ci90?.length === 2 && (
                      <div className="text-[11px] text-cocoa-600">
                        [{latest.predicted_next_daz_ci90[0]}, {latest.predicted_next_daz_ci90[1]}]
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}
          </div>

          {latest?.explanations?.length > 0 ? (
            <div className="h-44">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart layout="vertical" data={latest.explanations} margin={{ left: 110 }}>
                  <XAxis type="number" tick={{ fontSize: 10, fill: '#6B5646' }} />
                  <YAxis type="category" dataKey="label" tick={{ fontSize: 10, fill: '#241911' }} width={150} />
                  <Tooltip contentStyle={{ backgroundColor: '#FFFDF9', borderColor: '#CBB9A3', borderRadius: 12, fontSize: 12 }} />
                  <ReferenceLine x={0} stroke="#85705F" />
                  <Bar dataKey="delta_probability" name="Δ Risk Probability">
                    {latest.explanations.map((e, i) => (
                      <Cell key={i} fill={e.delta_probability > 0 ? '#B2432F' : '#2B5E49'} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="text-xs text-espresso-600 py-6">No ML factor breakdown recorded for this visit.</div>
          )}
        </div>

        <div className="card-ivory p-5 space-y-3">
          <h2 className="font-semibold text-espresso-900 text-sm flex items-center gap-1.5">
            <ShieldCheck className="w-4 h-4 text-sage-600" /> Tiered Parental Consent
          </h2>
          <p className="text-[11px] text-espresso-600">Revocable anytime; changes are appended to the SHA-256 audit chain.</p>
          <div className="space-y-2 text-xs">
            {[
              ['scope_service', 'Core Screening & Care'],
              ['scope_ai_triage', 'AI Prognostic Support (ONNX)'],
              ['scope_video_keypoints', 'Pose Keypoint Check (No Video)'],
              ['scope_research_export', 'De-identified Research Export'],
              ['scope_data_sharing', 'Inter-Facility FHIR Sharing'],
            ].map(([field, label]) => (
              <label key={field} className="flex items-center justify-between gap-2 p-2.5 rounded-xl bg-ivory-100 border border-walnut-200/70 cursor-pointer hover:bg-ivory-200 transition">
                <span className="font-medium text-espresso-800">{label}</span>
                <input
                  type="checkbox"
                  disabled={savingConsent}
                  checked={Boolean(child.consent?.[field])}
                  onChange={(e) => toggleConsent(field, e.target.checked)}
                  className="h-4 w-4 accent-espresso-800"
                />
              </label>
            ))}
          </div>
        </div>
      </div>

      {latest?.recommended_activities?.length > 0 && (
        <div className="card-ivory p-5">
          <h2 className="font-semibold text-espresso-900 text-sm mb-3">
            {latest.recommended_activities[0].plan_context}
          </h2>
          <div className="grid md:grid-cols-2 gap-3">
            {latest.recommended_activities.map((act) => (
              <div key={act.id} className="rounded-xl border border-walnut-200 bg-ivory-100 p-4 space-y-1.5">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-semibold text-sm text-espresso-900">{act.title}</span>
                  <button type="button" onClick={() => speakText(`${act.title}. ${act.instruction}`, lang)} className="text-espresso-700 hover:text-espresso-900" aria-label="Read aloud">
                    <Volume2 className="w-4 h-4" />
                  </button>
                </div>
                <div className="text-[11px] text-sage-800 font-semibold capitalize">{act.domain.replace(/_/g, ' ')} · {act.duration_min} min · {act.routine}</div>
                <p className="text-xs text-espresso-700 leading-relaxed">{act.instruction}</p>
                <div className="text-[10px] text-espresso-500">{act.source}</div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
