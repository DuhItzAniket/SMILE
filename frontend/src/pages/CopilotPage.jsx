import React, { useState } from 'react';
import { Send, Volume2, AlertTriangle, BookOpen, ShieldCheck } from 'lucide-react';
import api from '../utils/api';
import { useI18n } from '../i18n/I18nContext';
import { speakText } from '../i18n/translations';

const QUICK_PROMPTS = [
  'Play activities to build talking for an 18 month old',
  'How do I correct age for a 32-week preterm infant?',
  'When should a child walk alone according to WHO windows?',
  'My baby had a seizure and is lethargic and cannot drink',
  'How to interpret M-CHAT-R scores 3 to 7?',
];

export default function CopilotPage() {
  const { lang, t } = useI18n();
  const [question, setQuestion] = useState('');
  const [ageMonths, setAgeMonths] = useState('18');
  const [messages, setMessages] = useState([
    {
      role: 'assistant',
      danger_triggered: false,
      answer:
        'Welcome to the SMILE 2.0 grounded Co-Pilot. I retrieve answers strictly from approved WHO, UNICEF, CDC, and M-CHAT-R guidance, and run a deterministic danger-sign safety check before answering.',
      citations: [{ id: 'who_ncf', title: 'WHO Nurturing Care Framework (2018)', source: 'Approved Guidance Corpus' }],
    },
  ]);
  const [loading, setLoading] = useState(false);

  const ask = async (q) => {
    const text = (q || question).trim();
    if (!text) return;
    setMessages((m) => [...m, { role: 'user', answer: text }]);
    setQuestion('');
    setLoading(true);
    try {
      const { data } = await api.post('/api/v2/copilot/ask', {
        question: text,
        child_age_months: ageMonths ? Number(ageMonths) : null,
        language: lang,
      });
      setMessages((m) => [...m, { role: 'assistant', ...data }]);
    } catch {
      setMessages((m) => [
        ...m,
        {
          role: 'assistant',
          danger_triggered: false,
          answer: 'Co-Pilot is currently offline. For emergencies (convulsions, lethargy, unable to drink), seek immediate medical care.',
          citations: [],
        },
      ]);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="max-w-4xl mx-auto space-y-5">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">Grounded Nurturing Care &amp; CHW Co-Pilot</h1>
        <p className="text-sm text-slate-500">
          WHO 2024 LMM safety pattern: deterministic danger-sign interception before retrieval. Never generates diagnoses.
        </p>
      </div>

      <div className="flex flex-wrap gap-2">
        {QUICK_PROMPTS.map((p) => (
          <button
            key={p}
            onClick={() => ask(p)}
            className="text-xs rounded-full border border-slate-200 bg-white px-3 py-1.5 text-slate-700 hover:border-teal-400 hover:text-teal-800 transition"
          >
            {p}
          </button>
        ))}
      </div>

      <div className="card p-4 space-y-4 min-h-[380px] max-h-[540px] overflow-y-auto">
        {messages.map((m, idx) => (
          <div key={idx} className={`flex ${m.role === 'user' ? 'justify-end' : 'justify-start'}`}>
            <div
              className={`max-w-[85%] rounded-2xl p-4 text-sm whitespace-pre-line ${
                m.role === 'user'
                  ? 'bg-teal-700 text-white'
                  : m.danger_triggered
                    ? 'bg-rose-50 border-2 border-rose-500 text-rose-950'
                    : 'bg-slate-50 border border-slate-200 text-slate-800'
              }`}
            >
              {m.danger_triggered && (
                <div className="flex items-center gap-2 font-bold text-rose-700 mb-2">
                  <AlertTriangle className="w-5 h-5" /> IMMEDIATE SAFETY INTERCEPTOR
                </div>
              )}
              <div>{m.answer}</div>
              {m.role === 'assistant' && (
                <div className="mt-3 pt-2 border-t border-slate-200/70 flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap gap-1.5">
                    {(m.citations || []).map((c, i) => (
                      <span key={i} className="inline-flex items-center gap-1 text-[11px] bg-white border border-slate-200 rounded-full px-2 py-0.5 text-slate-600">
                        <BookOpen className="w-3 h-3" /> {c.title}
                      </span>
                    ))}
                  </div>
                  <button
                    onClick={() => speakText(m.answer, lang)}
                    className="inline-flex items-center gap-1 text-[11px] font-semibold text-teal-700 hover:underline"
                  >
                    <Volume2 className="w-3.5 h-3.5" /> {t('readAloud')}
                  </button>
                </div>
              )}
            </div>
          </div>
        ))}
        {loading && <div className="text-xs text-slate-400">Checking safety rules &amp; retrieving approved guidance…</div>}
      </div>

      <form
        onSubmit={(e) => {
          e.preventDefault();
          ask();
        }}
        className="card p-3 flex flex-wrap sm:flex-nowrap gap-2 items-center"
      >
        <input
          type="number"
          min="0"
          max="72"
          value={ageMonths}
          onChange={(e) => setAgeMonths(e.target.value)}
          className="w-24 rounded-xl border border-slate-200 px-3 py-2 text-xs"
          title="Child age in months"
          placeholder="Age (m)"
        />
        <input
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Ask about play, feeding, preterm age, milestones, danger signs…"
          className="flex-1 rounded-xl border border-slate-200 px-3.5 py-2 text-sm focus:border-teal-600 outline-none"
        />
        <button type="submit" disabled={loading} className="btn-primary">
          <Send className="w-4 h-4" /> Ask
        </button>
      </form>

      <div className="flex items-center gap-2 text-[11px] text-slate-500">
        <ShieldCheck className="w-4 h-4 text-teal-600 shrink-0" />
        Every answer is retrieved verbatim from curated WHO, UNICEF, CDC, or M-CHAT-R passages. Screening is not a medical diagnosis.
      </div>
    </div>
  );
}
