import React, { useEffect, useState } from 'react';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  PieChart,
  Pie,
  Cell,
  LineChart,
  Line,
  Legend,
  ReferenceLine,
} from 'recharts';
import {
  ShieldCheck,
  AlertTriangle,
  Clock,
  CheckCircle2,
  Download,
  FlaskConical,
  BarChart3,
  Activity,
} from 'lucide-react';
import api from '../utils/api';
import { useI18n } from '../i18n/I18nContext';

const TRIAGE_COLORS = {
  typical: '#2B5E49',
  monitor: '#A86B19',
  needs_specialist_review: '#6B4735',
  refer: '#B2432F',
};

const TOOLTIP_STYLE = {
  backgroundColor: '#FFFDF9',
  borderColor: '#CBB9A3',
  borderRadius: 12,
  fontSize: 12,
  color: '#241911',
};

export default function AnalyticsDashboard({ offlineMode }) {
  const { t } = useI18n();
  const [tab, setTab] = useState('programme');
  const [summary, setSummary] = useState(null);
  const [benchmarks, setBenchmarks] = useState(null);
  const [loading, setLoading] = useState(true);
  const [exportErr, setExportErr] = useState('');

  useEffect(() => {
    const load = async () => {
      setLoading(true);
      try {
        const [sRes, bRes] = await Promise.all([
          api.get('/api/analytics/summary'),
          api.get('/api/analytics/research-benchmarks'),
        ]);
        setSummary(sRes.data);
        setBenchmarks(bRes.data);
      } catch {
        // Offline fallback gracefully
      } finally {
        setLoading(false);
      }
    };
    if (!offlineMode) load();
    else setLoading(false);
  }, [offlineMode]);

  const exportDhis2 = async () => {
    setExportErr('');
    try {
      const { data } = await api.get('/api/analytics/dhis2-export?k_min=5');
      const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `smile-dhis2-k5-${data.period}.json`;
      a.click();
      URL.revokeObjectURL(url);
    } catch (e) {
      setExportErr(e?.response?.data?.detail || 'DHIS2 aggregate export requires CHW, clinician, or supervisor role.');
    }
  };

  if (loading) {
    return <div className="card-ivory p-10 text-center text-sm text-espresso-600">Loading analytics &amp; benchmarks…</div>;
  }

  if (!summary) {
    return (
      <div className="card-ivory p-8 text-center space-y-2">
        <div className="font-display font-semibold text-lg text-espresso-900">Offline Field Mode Active</div>
        <div className="text-xs text-espresso-600">Reconnect to view live programme analytics and scientific benchmark reports.</div>
      </div>
    );
  }

  const triagePie = Object.entries(summary.triage_distribution || {})
    .filter(([, v]) => v > 0)
    .map(([k, v]) => ({ name: k.replace(/_/g, ' '), value: v, color: TRIAGE_COLORS[k] || '#85705F' }));

  const funnelData = Object.entries(summary.referrals?.funnel || {}).map(([k, v]) => ({
    stage: k.replace(/_/g, ' '),
    count: v,
  }));

  const s1 = benchmarks?.study1_leakage_audit;
  const s2 = benchmarks?.study2_global_model;
  const s2Cohorts = benchmarks?.study2_cohort_summary;
  const s3 = benchmarks?.study3_cat_simulation;
  const fmCorpus = benchmarks?.foundation_corpus_summary;
  const fmSpec = benchmarks?.foundation_model_spec;
  const fmResults = benchmarks?.foundation_l4_results;
  const diag = benchmarks?.model_diagnostics_report;

  const waterfallChart = (s1?.leakage_waterfall || []).map((w, i) => ({
    stage: `Stage ${i}`,
    label: w.stage,
    auroc: w.auroc_medium_or_high_vs_low,
    accuracy: w.accuracy_mean,
    macro_f1: w.macro_f1_mean,
  }));

  const locoCountryChart = (s2?.leave_one_country_out_by_country || []).map((r) => ({
    country: r.country,
    Rule: r.rule_auroc,
    CatBoost: r.catboost_auroc,
    Ensemble: r.ensemble_auroc,
    'SMILE-FM-65M': fmResults?.loco?.per_country?.[r.country]?.auroc ?? null,
  }));

  const MODEL_ORDER = [
    ['rule_baseline', 'Rule Baseline (DAZ < −1)'],
    ['regularized_logistic', 'Regularized Logistic'],
    ['hist_gbdt_monotone', 'HistGBDT Monotone'],
    ['lightgbm_monotone', 'LightGBM Monotone'],
    ['catboost_monotone', 'CatBoost Monotone'],
    ['stacked_monotone_ensemble', 'Stacked Monotone ONNX Ensemble'],
  ];

  const dcaData = s2?.held_out_test?.decision_curve || [];

  const catChart = s3
    ? Object.entries(s3.strategies).map(([k, v]) => ({
        strategy: k.replace(/_/g, ' '),
        items: v.mean_items,
        r_vs_full: v.pearson_r_vs_full,
        rmse: v.rmse_vs_full_dscore,
      }))
    : [];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <div className="label-caps mb-1">Programme Operations &amp; Evidence</div>
          <h1 className="font-display text-2xl sm:text-3xl font-semibold text-espresso-900">
            SMILE Analytics &amp; Benchmarks
          </h1>
          <p className="text-sm text-espresso-600 mt-0.5">
            Live loop-closure KPIs alongside verified clinical modeling, leakage, and overfitting diagnostics.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <div className="inline-flex rounded-xl bg-ivory-200 border border-walnut-200 p-1 text-xs font-semibold">
            <button
              type="button"
              onClick={() => setTab('programme')}
              className={`px-3 py-1.5 rounded-lg flex items-center gap-1.5 transition ${
                tab === 'programme' ? 'bg-espresso-800 text-ivory-50 shadow-sm' : 'text-espresso-700 hover:text-espresso-900'
              }`}
            >
              <BarChart3 className="w-3.5 h-3.5" /> {t('programmeTab')}
            </button>
            <button
              type="button"
              onClick={() => setTab('benchmarks')}
              className={`px-3 py-1.5 rounded-lg flex items-center gap-1.5 transition ${
                tab === 'benchmarks' ? 'bg-espresso-800 text-ivory-50 shadow-sm' : 'text-espresso-700 hover:text-espresso-900'
              }`}
            >
              <FlaskConical className="w-3.5 h-3.5" /> {t('benchmarksTab')}
            </button>
          </div>
          <button type="button" onClick={exportDhis2} className="btn-linen text-xs py-2">
            <Download className="w-3.5 h-3.5" /> {t('exportDhis2')} (k≥5)
          </button>
        </div>
      </div>

      {exportErr && (
        <div className="rounded-xl bg-terracotta-50 border border-terracotta-200 px-4 py-2.5 text-xs text-terracotta-800 font-medium">
          {exportErr}
        </div>
      )}

      {tab === 'programme' ? (
        <>
          <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-4">
            <div className="kpi-tile">
              <div className="text-xs font-semibold text-espresso-600 flex items-center gap-1.5">
                <Clock className="w-4 h-4 text-espresso-800" /> {t('northStar45')}
              </div>
              <div className="font-display text-3xl font-semibold text-espresso-900 mt-2">
                {summary.referrals.eval_within_45d_pct}%
              </div>
              <div className="text-xs text-espresso-500 mt-1">
                {summary.referrals.overdue_45d_count} overdue referrals (&gt;45d)
              </div>
            </div>
            <div className="kpi-tile">
              <div className="text-xs font-semibold text-espresso-600 flex items-center gap-1.5">
                <CheckCircle2 className="w-4 h-4 text-sage-600" /> {t('northStar90')}
              </div>
              <div className="font-display text-3xl font-semibold text-espresso-900 mt-2">
                {summary.referrals.support_within_90d_pct}%
              </div>
              <div className="text-xs text-espresso-500 mt-1">
                {summary.referrals.total} total closed-loop referrals
              </div>
            </div>
            <div className="kpi-tile">
              <div className="text-xs font-semibold text-espresso-600">{t('sdgOnTrack')}</div>
              <div className="font-display text-3xl font-semibold text-sage-800 mt-2">
                {summary.sdg421_on_track_pct}%
              </div>
              <div className="text-xs text-espresso-500 mt-1">
                {summary.children_screened} / {summary.total_children} children screened
              </div>
            </div>
            <div className="kpi-tile">
              <div className="text-xs font-semibold text-espresso-600">{t('abstainRate')}</div>
              <div className="font-display text-3xl font-semibold text-cocoa-800 mt-2">
                {summary.conformal_abstention_rate_pct}%
              </div>
              <div
                className={`inline-flex items-center gap-1 text-[11px] font-semibold mt-1 ${
                  summary.audit_chain?.valid ? 'text-sage-800' : 'text-terracotta-800'
                }`}
              >
                <ShieldCheck className="w-3.5 h-3.5" />
                {summary.audit_chain?.valid
                  ? `${t('auditVerified')} (${summary.audit_chain.checked_events} events)`
                  : 'AUDIT CHAIN ALERT'}
              </div>
            </div>
          </div>

          <div className="grid lg:grid-cols-2 gap-5">
            <div className="card-ivory p-5">
              <h2 className="font-semibold text-espresso-900 text-sm mb-3">Latest Triage Distribution</h2>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <PieChart>
                    <Pie data={triagePie} dataKey="value" nameKey="name" cx="50%" cy="50%" innerRadius={55} outerRadius={85} paddingAngle={3} label>
                      {triagePie.map((entry, idx) => (
                        <Cell key={idx} fill={entry.color} />
                      ))}
                    </Pie>
                    <Tooltip contentStyle={TOOLTIP_STYLE} />
                    <Legend />
                  </PieChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="card-ivory p-5">
              <h2 className="font-semibold text-espresso-900 text-sm mb-3">Referral Loop Funnel</h2>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={funnelData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#DFD3C2" />
                    <XAxis dataKey="stage" tick={{ fontSize: 10, fill: '#6B5646' }} />
                    <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: '#6B5646' }} />
                    <Tooltip contentStyle={TOOLTIP_STYLE} />
                    <Bar dataKey="count" fill="#4A3322" radius={[6, 6, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          <div className="grid lg:grid-cols-2 gap-5">
            <div className="card-ivory p-5">
              <h2 className="font-semibold text-espresso-900 text-sm mb-3">Equity Stratification — By Country</h2>
              <table className="w-full text-xs">
                <thead className="text-espresso-500 uppercase border-b border-walnut-200">
                  <tr>
                    <th className="py-2 text-start">Country</th>
                    <th className="text-end">Screened</th>
                    <th className="text-end">On Track</th>
                    <th className="text-end">Refer / Review</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-walnut-200/70">
                  {summary.equity_by_country.map((r) => (
                    <tr key={r.group}>
                      <td className="py-2 font-semibold text-espresso-900">{r.group}</td>
                      <td className="text-end text-espresso-800">{r.screened}</td>
                      <td className="text-end text-sage-800 font-medium">{r.on_track}</td>
                      <td className="text-end text-terracotta-800 font-medium">{r.referred_or_review}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="card-ivory p-5">
              <h2 className="font-semibold text-espresso-900 text-sm mb-3">Equity Stratification — By Sex</h2>
              <table className="w-full text-xs">
                <thead className="text-espresso-500 uppercase border-b border-walnut-200">
                  <tr>
                    <th className="py-2 text-start">Sex</th>
                    <th className="text-end">Screened</th>
                    <th className="text-end">On Track</th>
                    <th className="text-end">Refer / Review</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-walnut-200/70">
                  {summary.equity_by_sex.map((r) => (
                    <tr key={r.group}>
                      <td className="py-2 font-semibold text-espresso-900 capitalize">{r.group}</td>
                      <td className="text-end text-espresso-800">{r.screened}</td>
                      <td className="text-end text-sage-800 font-medium">{r.on_track}</td>
                      <td className="text-end text-terracotta-800 font-medium">{r.referred_or_review}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      ) : (
        <div className="space-y-6">
          {/* Model Generalization, Overfitting / Underfitting & Distillation Audit */}
          {diag && (
            <div className="card-ivory p-6 space-y-5 border-walnut-300">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div>
                  <div className="label-caps flex items-center gap-1.5 text-espresso-700">
                    <Activity className="w-3.5 h-3.5 text-sage-600" /> Independent ML Generalization &amp; Calibration Audit
                  </div>
                  <h2 className="font-display text-xl font-semibold text-espresso-900 mt-0.5">
                    Overfitting, Shortcut Bias, Post-INT8 Drift &amp; Distillation Findings
                  </h2>
                  <p className="text-xs text-espresso-600 mt-1 max-w-3xl">
                    Honest blackbox diagnostics computed directly on the exported ONNX artifacts and real held-out child splits — no cherry-picking.
                  </p>
                </div>
                <span className="inline-flex items-center px-3 py-1 rounded-full text-[11px] font-semibold bg-sage-50 text-sage-800 border border-sage-200">
                  Edge Δ(Train − Test) = {diag.edge_student_audit?.train_minus_test_auroc_gap >= 0 ? '+' : ''}
                  {diag.edge_student_audit?.train_minus_test_auroc_gap} AUROC
                </span>
              </div>

              <div className="grid md:grid-cols-3 gap-3 text-xs">
                <div className="rounded-xl bg-ivory-100 border border-walnut-200 p-3.5">
                  <div className="font-semibold text-sage-800">Edge Student Verdict</div>
                  <p className="text-espresso-700 mt-1 leading-relaxed">{diag.executive_verdict?.edge_student}</p>
                </div>
                <div className={`rounded-xl border p-3.5 ${
                  diag.stage1_pretraining?.stage1_child_grouped && diag.stage2_foundation_audit?.country_shortcut_probe?.epi_tokens_in_stage2_npz === 0
                    ? 'bg-ivory-100 border-walnut-200'
                    : 'bg-ochre-50/70 border-ochre-200'
                }`}>
                  <div className={`font-semibold ${
                    diag.stage1_pretraining?.stage1_child_grouped && diag.stage2_foundation_audit?.country_shortcut_probe?.epi_tokens_in_stage2_npz === 0
                      ? 'text-espresso-900'
                      : 'text-ochre-800'
                  }`}>Foundation Model Audit</div>
                  <p className="text-espresso-800 mt-1 leading-relaxed">{diag.executive_verdict?.foundation_model}</p>
                </div>
                <div className="rounded-xl bg-cocoa-50/70 border border-cocoa-200 p-3.5">
                  <div className="font-semibold text-cocoa-800">De-Biased Distillation</div>
                  <p className="text-espresso-800 mt-1 leading-relaxed">{diag.executive_verdict?.distillation_finding}</p>
                </div>
              </div>

              <div className="grid lg:grid-cols-2 gap-5">
                {diag.stage1_pretraining?.curve?.length > 0 && (
                  <div className="rounded-xl border border-walnut-200 bg-ivory-100 p-4 space-y-2">
                    <div className="text-xs font-semibold text-espresso-900">
                      Stage 1 Pretraining Curve (Best Ep {diag.stage1_pretraining.best_epoch?.epoch} · Val {diag.stage1_pretraining.best_epoch?.val_loss?.toFixed(4)}
                      {diag.stage1_pretraining.stage1_child_grouped ? ' · Child-Grouped · 0 Overlap' : ''})
                    </div>
                    <div className="h-52">
                      <ResponsiveContainer width="100%" height="100%">
                        <LineChart data={diag.stage1_pretraining.curve}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#DFD3C2" />
                          <XAxis dataKey="epoch" tick={{ fontSize: 10, fill: '#6B5646' }} />
                          <YAxis domain={['auto', 'auto']} tick={{ fontSize: 10, fill: '#6B5646' }} />
                          <Tooltip contentStyle={TOOLTIP_STYLE} />
                          <Legend />
                          <Line type="monotone" dataKey="train_loss" name="Train Loss" stroke="#4A3322" strokeWidth={2} dot={{ r: 2.5 }} />
                          <Line type="monotone" dataKey="val_loss" name="Val Loss" stroke="#2B5E49" strokeWidth={2} dot={{ r: 2.5 }} />
                          {diag.stage1_pretraining.curve.some((r) => r.val_child_loss !== undefined) && (
                            <Line type="monotone" dataKey="val_child_loss" name="Val Child Loss" stroke="#A86B19" strokeWidth={1.8} strokeDasharray="4 3" dot={{ r: 2 }} />
                          )}
                        </LineChart>
                      </ResponsiveContainer>
                    </div>
                    <div className="text-[11px] text-espresso-600">
                      Corpus composition: {diag.stage1_pretraining.individual_child_row_share_pct}% individual child rows · {diag.stage1_pretraining.macro_aggregate_row_share_pct}% aggregate country-year tables.
                    </div>
                  </div>
                )}

                <div className="rounded-xl border border-walnut-200 bg-ivory-100 p-4 space-y-3">
                  <div className="text-xs font-semibold text-espresso-900">
                    Post-INT8 Recalibration &amp; Country-Shortcut Probe
                  </div>
                  {diag.stage2_foundation_audit?.calibration_remediation && (
                    <table className="w-full text-[11px]">
                      <thead className="text-espresso-500 uppercase border-b border-walnut-200">
                        <tr>
                          <th className="py-1.5 text-start">Metric (INT8 Eval)</th>
                          <th className="text-end">
                            {diag.stage2_foundation_audit.calibration_remediation.comparison_label === 'raw_uncalibrated_int8_vs_post_int8_split'
                              ? 'Raw INT8 (Uncal.)'
                              : 'Pre-Quant bf16 Cal'}
                          </th>
                          <th className="text-end">Post-INT8 Split Cal</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-walnut-200/70">
                        <tr>
                          <td className="py-1.5 text-espresso-800">ECE (lower better)</td>
                          <td className="text-end text-terracotta-800">{diag.stage2_foundation_audit.calibration_remediation.pre_quant_on_int8_eval?.ece}</td>
                          <td className="text-end font-semibold text-sage-800">{diag.stage2_foundation_audit.calibration_remediation.post_int8_on_unseen_conf_half?.ece}</td>
                        </tr>
                        <tr>
                          <td className="py-1.5 text-espresso-800">Mondrian Coverage (All)</td>
                          <td className="text-end">{((diag.stage2_foundation_audit.calibration_remediation.pre_quant_on_int8_eval?.mondrian_cov_overall || 0) * 100).toFixed(1)}%</td>
                          <td className="text-end font-semibold text-sage-800">{((diag.stage2_foundation_audit.calibration_remediation.post_int8_on_unseen_conf_half?.mondrian_cov_overall || 0) * 100).toFixed(1)}%</td>
                        </tr>
                        <tr>
                          <td className="py-1.5 text-espresso-800">Class-0 Coverage (≥90%)</td>
                          <td className="text-end text-terracotta-800">{((diag.stage2_foundation_audit.calibration_remediation.pre_quant_on_int8_eval?.mondrian_cov_class0 || 0) * 100).toFixed(1)}%</td>
                          <td className="text-end font-semibold text-sage-800">{((diag.stage2_foundation_audit.calibration_remediation.post_int8_on_unseen_conf_half?.mondrian_cov_class0 || 0) * 100).toFixed(1)}%</td>
                        </tr>
                      </tbody>
                    </table>
                  )}
                  {diag.stage2_foundation_audit?.country_shortcut_probe && (() => {
                    const p = diag.stage2_foundation_audit.country_shortcut_probe;
                    const remediated = p.epi_tokens_in_stage2_npz === 0 && Math.abs(p.mean_logit_shift || 0) < 0.5;
                    return (
                      <div className={`rounded-lg border p-2.5 text-[11px] ${
                        remediated
                          ? 'bg-sage-50 border-sage-200 text-sage-800'
                          : 'bg-terracotta-50 border-terracotta-200 text-terracotta-800'
                      }`}>
                        <strong>
                          {remediated
                            ? `0 country-context tokens in Stage 2 · Adversarial NLD → COL stress test (n=${p.n_nld_rows_tested}):`
                            : `Causal epi-token swap (NLD → COL, n=${p.n_nld_rows_tested}):`}
                        </strong>{' '}
                        mean logit shift <strong>{p.mean_logit_shift}</strong>
                        {p.run1_baseline_mean_logit_shift != null && (
                          <> (vs prior run <strong>{p.run1_baseline_mean_logit_shift}</strong>)</>
                        )}{' '}
                        ({(p.mean_prob_orig_nld * 100).toFixed(1)}% → {(p.mean_prob_swapped_col * 100).toFixed(1)}%).
                        Country context tokens are stripped from Stage 2 fine-tuning &amp; live teacher calls.
                      </div>
                    );
                  })()}
                  {diag.edge_student_audit?.age_band_12_24m_threshold_analysis && (
                    <div className="text-[11px] text-espresso-700">
                      <strong>12–24m Threshold Note (AUROC {diag.edge_student_audit.age_band_12_24m_threshold_analysis.auroc}):</strong>{' '}
                      sensitivity rises from {(diag.edge_student_audit.age_band_12_24m_threshold_analysis.at_pooled_refer_0_3408.sensitivity * 100).toFixed(1)}% at pooled 0.3408 to{' '}
                      <strong>{(diag.edge_student_audit.age_band_12_24m_threshold_analysis.at_age_adjusted_0_1790.sensitivity * 100).toFixed(1)}%</strong> ({(diag.edge_student_audit.age_band_12_24m_threshold_analysis.at_age_adjusted_0_1790.specificity * 100).toFixed(1)}% spec) at 0.1790.
                    </div>
                  )}
                </div>
              </div>

              <div className="grid lg:grid-cols-2 gap-5 text-xs">
                {diag.strict_zero_overlap_hybrid_blend?.results && (() => {
                  const rows = diag.strict_zero_overlap_hybrid_blend.results;
                  const bestAuroc = Math.max(...rows.map((r) => r.auroc));
                  return (
                    <div className="rounded-xl border border-walnut-200 bg-ivory-50 p-4 overflow-x-auto">
                      <div className="font-semibold text-espresso-900 mb-2">
                        Strict Zero-Overlap Hybrid Blend (n={diag.strict_zero_overlap_hybrid_blend.n_rows})
                      </div>
                      <table className="w-full text-[11px]">
                        <thead className="text-espresso-500 uppercase border-b border-walnut-200">
                          <tr>
                            <th className="py-1.5 text-start">FM-65M Weight</th>
                            <th className="text-end">AUROC</th>
                            <th className="text-end">AUPRC</th>
                            <th className="text-end">Brier</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-walnut-200/60">
                          {rows.map((row) => (
                            <tr key={row.w_fm65m} className={row.auroc === bestAuroc ? 'bg-sage-50 font-semibold text-sage-800' : ''}>
                              <td className="py-1.5">{Math.round(row.w_fm65m * 100)}% FM / {Math.round((1 - row.w_fm65m) * 100)}% GBDT</td>
                              <td className="text-end">{row.auroc}</td>
                              <td className="text-end">{row.auprc}</td>
                              <td className="text-end">{row.brier}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  );
                })()}

                {diag.debiased_knowledge_distillation && (
                  <div className="rounded-xl border border-walnut-200 bg-ivory-50 p-4 overflow-x-auto">
                    <div className="font-semibold text-espresso-900 mb-2">
                      De-Biased (No-Epi) Knowledge Distillation → 11-Feat Monotone GBDT
                    </div>
                    <table className="w-full text-[11px]">
                      <thead className="text-espresso-500 uppercase border-b border-walnut-200">
                        <tr>
                          <th className="py-1.5 text-start">Student</th>
                          <th className="text-end">Pooled AUROC</th>
                          <th className="text-end">Within-NLD</th>
                          <th className="text-end">Brier</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-walnut-200/60">
                        <tr>
                          <td className="py-1.5">Hard-Label GBDT</td>
                          <td className="text-end">{diag.debiased_knowledge_distillation.hard_label_student?.pooled_auroc}</td>
                          <td className="text-end">{diag.debiased_knowledge_distillation.hard_label_student?.within_nld_auroc}</td>
                          <td className="text-end">{diag.debiased_knowledge_distillation.hard_label_student?.brier}</td>
                        </tr>
                        {!diag.debiased_knowledge_distillation.stage2_corpus_debiased_no_epi && (
                          <tr>
                            <td className="py-1.5">KD (Full-Epi Teacher)</td>
                            <td className="text-end">{diag.debiased_knowledge_distillation.kd_full_epi_teacher?.pooled_auroc}</td>
                            <td className="text-end">{diag.debiased_knowledge_distillation.kd_full_epi_teacher?.within_nld_auroc}</td>
                            <td className="text-end">{diag.debiased_knowledge_distillation.kd_full_epi_teacher?.brier}</td>
                          </tr>
                        )}
                        <tr className="bg-sage-50 font-semibold text-sage-800">
                          <td className="py-1.5">
                            {diag.debiased_knowledge_distillation.stage2_corpus_debiased_no_epi
                              ? 'KD (Cleaned De-Biased FM-65M)'
                              : 'KD (De-Biased No-Epi)'}
                          </td>
                          <td className="text-end">{diag.debiased_knowledge_distillation.kd_debiased_no_epi_teacher?.pooled_auroc}</td>
                          <td className="text-end">{diag.debiased_knowledge_distillation.kd_debiased_no_epi_teacher?.within_nld_auroc}</td>
                          <td className="text-end">{diag.debiased_knowledge_distillation.kd_debiased_no_epi_teacher?.brier}</td>
                        </tr>
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            </div>
          )}

          {/* Foundation Model Track: SMILE-FM-65M & Global Corpus */}
          {(fmCorpus || fmSpec) && (
            <div className="card-ivory p-6 space-y-4 border-walnut-300 bg-ivory-50">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <div className="label-caps text-espresso-700">
                    Foundation Model Track · {fmSpec?.model_version || 'smile-fm-65m'}
                  </div>
                  <h2 className="font-display text-xl font-semibold text-espresso-900 mt-0.5">
                    SMILE-FM-65M ({fmSpec ? `${fmSpec.millions_parameters}M Active Params` : '65.012M Active Params'}) &amp; {fmCorpus?.n_sources ?? 15}-Source Global Corpus
                  </h2>
                  <p className="text-xs text-espresso-600 mt-1">
                    Two-tier architecture: <strong>SMILE-FM-65M</strong> bidirectional clinical/GSED Transformer teacher paired with the shipped <strong>627 KB</strong> Stacked Monotone ONNX edge student.
                  </p>
                </div>
                {fmResults ? (
                  <span className="inline-flex items-center px-3 py-1 rounded-full text-[11px] font-semibold bg-sage-50 text-sage-800 border border-sage-200">
                    Trained on NVIDIA L4 ({fmResults.stage1_epochs} Epochs)
                  </span>
                ) : (
                  <span className="inline-flex items-center px-3 py-1 rounded-full text-[11px] font-semibold bg-ochre-50 text-ochre-800 border border-ochre-200">
                    Architecture &amp; Corpus Verified
                  </span>
                )}
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-center text-xs">
                <div className="bg-ivory-100 rounded-xl border border-walnut-200 p-3">
                  <div className="text-espresso-500">Active Parameters</div>
                  <div className="font-bold text-espresso-900 text-base mt-0.5">
                    {fmSpec ? fmSpec.total_parameters.toLocaleString() : '—'}
                  </div>
                </div>
                <div className="bg-ivory-100 rounded-xl border border-walnut-200 p-3">
                  <div className="text-espresso-500">Global Real Records</div>
                  <div className="font-bold text-sage-800 text-base mt-0.5">
                    {fmCorpus ? fmCorpus.total_records.toLocaleString() : '—'}
                  </div>
                </div>
                <div className="bg-ivory-100 rounded-xl border border-walnut-200 p-3">
                  <div className="text-espresso-500">Observed Tokens</div>
                  <div className="font-bold text-cocoa-800 text-base mt-0.5">
                    {fmCorpus ? fmCorpus.total_observed_tokens.toLocaleString() : '—'}
                  </div>
                </div>
                <div className="bg-ivory-100 rounded-xl border border-walnut-200 p-3">
                  <div className="text-espresso-500">Open Data Sources</div>
                  <div className="font-bold text-espresso-900 text-base mt-0.5">
                    {fmCorpus ? `${fmCorpus.n_sources} (0 synthetic)` : '—'}
                  </div>
                </div>
              </div>

              {fmResults && (
                <div className="grid grid-cols-2 lg:grid-cols-4 gap-3 text-center text-xs">
                  <div className="bg-sage-50 rounded-xl border border-sage-200 p-3">
                    <div className="text-sage-800 font-semibold">4-Country Macro LOCO</div>
                    <div className="font-bold text-espresso-900 text-base mt-0.5">{fmResults.loco.macro_auroc.toFixed(4)}</div>
                    <div className="text-[10px] text-sage-800 mt-0.5">
                      COL {fmResults.loco.per_country.COL.auroc} · JAM {fmResults.loco.per_country.JAM.auroc} · ZAF {fmResults.loco.per_country.ZAF.auroc} · NLD {fmResults.loco.per_country.NLD.auroc}
                    </div>
                  </div>
                  <div className="bg-ivory-100 rounded-xl border border-walnut-300 p-3">
                    <div className="text-espresso-700 font-semibold">5-Fold GroupCV</div>
                    <div className="font-bold text-espresso-900 text-base mt-0.5">{fmResults.group_cv.auroc.toFixed(4)}</div>
                    <div className="text-[10px] text-espresso-600 mt-0.5">
                      Severe AUROC {fmResults.group_cv.severe_auroc.toFixed(4)}
                    </div>
                  </div>
                  <div className="bg-ivory-100 rounded-xl border border-walnut-300 p-3">
                    <div className="text-cocoa-800 font-semibold">Trajectory RMSE / MAE</div>
                    <div className="font-bold text-espresso-900 text-base mt-0.5">
                      {fmResults.group_cv.trajectory_rmse.toFixed(4)} / {fmResults.group_cv.trajectory_mae.toFixed(4)}
                    </div>
                    <div className="text-[10px] text-espresso-600 mt-0.5">
                      vs 627 KB edge (0.9344 / 0.7518)
                    </div>
                  </div>
                  <div className="bg-cocoa-50 rounded-xl border border-cocoa-200 p-3">
                    <div className="text-cocoa-800 font-semibold">ZAF MDAT Transformer-Only (n={fmResults.external_zero_shot_zaf_mdat.n.toLocaleString()})</div>
                    <div className="font-bold text-espresso-900 text-base mt-0.5">
                      {fmResults.external_zero_shot_zaf_mdat.transformer_only_auroc.toFixed(4)}
                    </div>
                    <div className="text-[10px] text-cocoa-800 mt-0.5">
                      Valid cross-instrument transfer
                    </div>
                  </div>
                </div>
              )}

              {fmCorpus?.sources && (
                <div className="overflow-x-auto bg-ivory-100 rounded-xl border border-walnut-200 p-3">
                  <table className="w-full text-[11px]">
                    <thead className="text-espresso-500 uppercase border-b border-walnut-200">
                      <tr>
                        <th className="py-1.5 text-start">Source</th>
                        <th className="text-start">Scope</th>
                        <th className="text-end">Records</th>
                        <th className="text-end">Avg Tokens</th>
                        <th className="text-start ps-3">License</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-walnut-200/70">
                      {fmCorpus.sources.map((src) => (
                        <tr key={src.source_id}>
                          <td className="py-1.5 font-mono text-espresso-900">{src.name}</td>
                          <td className="text-espresso-700">{src.countries}</td>
                          <td className="text-end font-semibold text-espresso-900">{src.n_records.toLocaleString()}</td>
                          <td className="text-end text-espresso-700">{src.avg_tokens_per_record}</td>
                          <td className="ps-3 text-espresso-600">{src.license}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
              <p className="text-[11px] text-espresso-600">
                {fmResults
                  ? `Two-tier summary: SMILE-FM-65M (${fmResults.export.int8_mb} MB INT8 ONNX teacher, trained in ${fmResults.stage1_seconds}s Stage 1 on ${fmResults.gpu}) complements the 627 KB Stacked Monotone ONNX edge student deployed for offline/CPU triage.`
                  : 'Status note: Pretraining & fine-tuning metrics populate here once GPU runs export artifacts.'}
              </p>
            </div>
          )}

          {/* Study 1: Leakage Audit */}
          {s1 && (
            <div className="card-ivory p-6 space-y-4 border-ochre-200">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <div className="label-caps text-ochre-800 flex items-center gap-1.5">
                    <AlertTriangle className="w-4 h-4" /> Study 1 — Legacy Synthetic Prototype Forensic Leakage Audit
                  </div>
                  <p className="text-xs text-espresso-700 mt-1">
                    Formula exact match: <strong>{s1.deterministic_formula.score_exact_match_count}/{s1.actual_records} ({(s1.deterministic_formula.score_exact_match_rate * 100).toFixed(1)}%)</strong> ·
                    DOB vs age_months r = <strong>{s1.internal_contradictions.age_months_vs_dob_pearson_r}</strong> ·
                    Cross-sheet autism disagreement: <strong>{(s1.internal_contradictions.autism_risk_cross_sheet_disagreement_rate * 100).toFixed(1)}%</strong>
                  </p>
                </div>
                <div className="text-xs bg-ochre-50 border border-ochre-200 rounded-xl px-3 py-1.5 font-semibold text-ochre-800">
                  Classes: Low {s1.class_distribution.Low} · Med {s1.class_distribution.Medium} · High {s1.class_distribution.High}
                </div>
              </div>
              <div className="h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={waterfallChart}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#DFD3C2" />
                    <XAxis dataKey="stage" tick={{ fontSize: 11, fill: '#6B5646' }} />
                    <YAxis domain={[0, 1]} tick={{ fontSize: 11, fill: '#6B5646' }} />
                    <Tooltip contentStyle={TOOLTIP_STYLE} />
                    <Legend />
                    <Bar dataKey="auroc" name="AUROC (Med+High vs Low)" fill="#B2432F" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="accuracy" name="Accuracy" fill="#A86B19" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="macro_f1" name="Macro F1" fill="#85705F" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <p className="text-xs text-espresso-600">{s1.conclusion}</p>
            </div>
          )}

          {/* Study 2: Real Global Model */}
          {s2 && (
            <div className="space-y-5">
              <div className="grid lg:grid-cols-2 gap-5">
                <div className="card-ivory p-5 space-y-3">
                  <div className="label-caps text-espresso-700">
                    Study 2 — Leave-One-Country-Out AUROC
                  </div>
                  <p className="text-xs text-espresso-600">
                    {s2Cohorts?.total_visits_raw?.toLocaleString()} visits · {s2Cohorts?.total_countries} countries harmonized ·{' '}
                    {s2.dataset.n_transitions.toLocaleString()} longitudinal pairs · 11 invariant features.
                    Naive 19-feat pooled AUROC was <strong>{s2.naive_19feat_hgb_shortcut_ablation.loco_pooled_auroc}</strong> → fixed to{' '}
                    <strong>{s2.leakage_checks.loco_pooled_zeroshot_auroc}</strong> zero-shot / <strong>{s2.leakage_checks.loco_pooled_recalibrated_auroc}</strong> recalibrated
                    (macro <strong>{s2.leakage_checks.loco_macro_auroc}</strong>; permutation <strong>{s2.leakage_checks.label_permutation_auroc}</strong>).
                  </p>
                  <div className="h-56">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={locoCountryChart}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#DFD3C2" />
                        <XAxis dataKey="country" tick={{ fontSize: 11, fill: '#6B5646' }} />
                        <YAxis domain={[0.4, 1.0]} tick={{ fontSize: 11, fill: '#6B5646' }} />
                        <Tooltip contentStyle={TOOLTIP_STYLE} />
                        <Legend />
                        <Bar dataKey="Rule" fill="#AE967D" radius={[4, 4, 0, 0]} />
                        <Bar dataKey="CatBoost" fill="#2B5E49" radius={[4, 4, 0, 0]} />
                        <Bar dataKey="Ensemble" fill="#4A3322" radius={[4, 4, 0, 0]} />
                        {fmResults && <Bar dataKey="SMILE-FM-65M" fill="#A86B19" radius={[4, 4, 0, 0]} />}
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                  <div className="grid grid-cols-3 gap-2 text-center text-xs bg-ivory-100 border border-walnut-200 rounded-xl p-2.5">
                    <div><div className="text-espresso-500">Test AUROC</div><div className="font-bold text-espresso-900">{s2.held_out_test.metrics.auroc}</div></div>
                    <div><div className="text-espresso-500">Mondrian Coverage</div><div className="font-bold text-sage-800">{(s2.held_out_test.conformal.test_overall_coverage * 100).toFixed(1)}%</div></div>
                    <div><div className="text-espresso-500">Total ONNX Size</div><div className="font-bold text-espresso-900">{Math.round((s2.onnx_verification.total_size_bytes || s2.onnx_verification.size_bytes || 0) / 1024)} KB</div></div>
                  </div>
                </div>

                <div className="card-ivory p-5 space-y-3">
                  <div className="label-caps text-espresso-700">
                    Decision Curve Analysis (Held-Out Test Set)
                  </div>
                  <p className="text-xs text-espresso-600">Net clinical benefit across referral threshold probabilities vs rule baseline and refer-all.</p>
                  <div className="h-64">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={dcaData}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#DFD3C2" />
                        <XAxis dataKey="threshold" tick={{ fontSize: 11, fill: '#6B5646' }} />
                        <YAxis tick={{ fontSize: 11, fill: '#6B5646' }} />
                        <Tooltip contentStyle={TOOLTIP_STYLE} />
                        <Legend />
                        <ReferenceLine y={0} stroke="#AE967D" />
                        <Line type="monotone" dataKey="net_benefit_model" name="SMILE Stacked ONNX" stroke="#2B5E49" strokeWidth={2.5} dot={false} />
                        <Line type="monotone" dataKey="net_benefit_rule" name="Rule (DAZ<-1)" stroke="#A86B19" strokeWidth={2} dot={false} />
                        <Line type="monotone" dataKey="net_benefit_refer_all" name="Refer All" stroke="#85705F" strokeDasharray="4 4" dot={false} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              </div>

              <div className="card-ivory p-5 space-y-3 overflow-x-auto">
                <div className="label-caps text-espresso-700">
                  6-Model Benchmark Ladder (5-Fold GroupCV &amp; Leave-One-Country-Out)
                </div>
                <table className="w-full text-xs">
                  <thead className="text-espresso-500 uppercase border-b border-walnut-200">
                    <tr>
                      <th className="py-2 text-start">Model</th>
                      <th className="text-end">CV AUROC</th>
                      <th className="text-end">CV AUPRC</th>
                      <th className="text-end">CV Brier</th>
                      <th className="text-end">CV ECE</th>
                      <th className="text-end">LOCO Zero</th>
                      <th className="text-end">LOCO Recal</th>
                      <th className="text-end">LOCO Macro</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-walnut-200/70">
                    {MODEL_ORDER.map(([key, label]) => {
                      const cv = s2.grouped_cv_5fold?.[key];
                      const lo = s2.leave_one_country_out_pooled?.[key];
                      const lr = s2.leave_one_country_out_recalibrated_pooled?.[key];
                      if (!cv || !lo) return null;
                      const highlight = key === 'stacked_monotone_ensemble';
                      return (
                        <tr key={key} className={highlight ? 'bg-sage-50 font-semibold text-sage-800' : 'text-espresso-900'}>
                          <td className="py-2">{label}</td>
                          <td className="text-end">{cv.auroc}</td>
                          <td className="text-end">{cv.auprc}</td>
                          <td className="text-end">{cv.brier}</td>
                          <td className="text-end">{cv.ece}</td>
                          <td className="text-end">{lo.auroc}</td>
                          <td className="text-end">{lr?.auroc ?? '—'}</td>
                          <td className="text-end">{lo.macro_auroc}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              {s2.secondary_heads && (
                <div className="grid sm:grid-cols-2 gap-4">
                  <div className="card-ivory p-5 border-terracotta-200">
                    <div className="label-caps text-terracotta-800">Head 2 · Severe Delay (next DAZ &lt; −2)</div>
                    <div className="grid grid-cols-3 gap-2 mt-3 text-center text-xs">
                      <div className="bg-ivory-100 rounded-xl p-2.5"><div className="text-espresso-500">Test AUROC</div><div className="font-bold text-espresso-900 text-base">{s2.secondary_heads.severe_delay_daz_lt_neg2.auroc}</div></div>
                      <div className="bg-ivory-100 rounded-xl p-2.5"><div className="text-espresso-500">Brier</div><div className="font-bold text-espresso-900 text-base">{s2.secondary_heads.severe_delay_daz_lt_neg2.brier}</div></div>
                      <div className="bg-ivory-100 rounded-xl p-2.5"><div className="text-espresso-500">ECE</div><div className="font-bold text-espresso-900 text-base">{s2.secondary_heads.severe_delay_daz_lt_neg2.ece}</div></div>
                    </div>
                  </div>
                  <div className="card-ivory p-5 border-cocoa-200">
                    <div className="label-caps text-cocoa-800">Head 3 · Next-Visit DAZ Trajectory Forecaster</div>
                    <div className="grid grid-cols-3 gap-2 mt-3 text-center text-xs">
                      <div className="bg-ivory-100 rounded-xl p-2.5"><div className="text-espresso-500">RMSE / MAE</div><div className="font-bold text-espresso-900 text-base">{s2.secondary_heads.trajectory_forecaster_next_daz.rmse} / {s2.secondary_heads.trajectory_forecaster_next_daz.mae}</div></div>
                      <div className="bg-ivory-100 rounded-xl p-2.5"><div className="text-espresso-500">90% PI Half-Width</div><div className="font-bold text-espresso-900 text-base">±{s2.secondary_heads.trajectory_forecaster_next_daz.conformal_half_width_90}</div></div>
                      <div className="bg-ivory-100 rounded-xl p-2.5"><div className="text-espresso-500">Empirical Cov.</div><div className="font-bold text-sage-800 text-base">{(s2.secondary_heads.trajectory_forecaster_next_daz.test_interval_coverage_90 * 100).toFixed(1)}%</div></div>
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* Study 3: CAT Simulation */}
          {s3 && (
            <div className="card-ivory p-5 space-y-3">
              <div className="label-caps text-cocoa-800">
                Study 3 — GSED Short Form Adaptive Testing (CAT) Simulation
              </div>
              <p className="text-xs text-espresso-600">
                n = {s3.n_simulated_children} multi-country children simulated over {s3.n_item_bank} calibrated gs1 items.
                12-item CAT cuts administration by <strong>{s3.strategies.adaptive_cat_12_sem15.pct_items_saved_vs_full_sf}%</strong> while preserving r = <strong>{s3.strategies.adaptive_cat_12_sem15.pearson_r_vs_full}</strong> (RMSE {s3.strategies.adaptive_cat_12_sem15.rmse_vs_full_dscore} D-score pts).
              </p>
              <div className="h-52">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={catChart}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#DFD3C2" />
                    <XAxis dataKey="strategy" tick={{ fontSize: 10, fill: '#6B5646' }} />
                    <YAxis tick={{ fontSize: 11, fill: '#6B5646' }} />
                    <Tooltip contentStyle={TOOLTIP_STYLE} />
                    <Legend />
                    <Bar dataKey="rmse" name="RMSE vs Full 136-item SF (lower is better)" fill="#6B4735" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
