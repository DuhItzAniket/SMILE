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
        'Welcome to the SMILE grounded Co-Pilot. I retrieve answers strictly from approved WHO, UNICEF, CDC, and M-CHAT-R guidance, and run a deterministic danger-sign safety check before answering.',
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
      const { data } = await api.post('/api/copilot/ask', {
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
        <div className="label-caps mb-1">Grounded Clinical Guidance</div>
        <h1 className="font-display text-2xl sm:text-3xl font-semibold text-espresso-900">
          Nurturing Care &amp; CHW Co-Pilot
        </h1>
        <p className="text-sm text-espresso-600 mt-0.5">
          WHO LMM safety pattern: deterministic multilingual danger-sign interception before retrieval. Never generates diagnoses.
        </p>
      </div>

      <div className="flex flex-wrap gap-2">
        {QUICK_PROMPTS.map((p) => (
          <button
            key={p}
            type="button"
            onClick={() => ask(p)}
            className="text-xs rounded-full border border-walnut-300 bg-ivory-50 px-3 py-1.5 text-espresso-800 hover:bg-ivory-200 hover:border-espresso-700 transition"
          >
            {p}
          </button>
        ))}
      </div>

      <div className="card-ivory p-5 space-y-4 min-h-[380px] max-h-[540px] overflow-y-auto">
        {messages.map((m, idx) => (
          <div key={idx} className={`flex ${m.role === 'user' ? 'justify-end' : 'justify-start'}`}>
            <div
              className={`max-w-[85%] rounded-2xl p-4 text-sm whitespace-pre-line leading-relaxed ${
                m.role === 'user'
                  ? 'bg-espresso-800 text-ivory-50 shadow-sm'
                  : m.danger_triggered
                    ? 'bg-terracotta-50 border-2 border-terracotta-600 text-terracotta-800'
                    : 'bg-ivory-200 border border-walnut-200 text-espresso-900'
              }`}
            >
              {m.danger_triggered && (
                <div className="flex items-center gap-2 font-bold text-terracotta-800 mb-2">
                  <AlertTriangle className="w-5 h-5" /> IMMEDIATE SAFETY INTERCEPTOR
                </div>
              )}
              <div>{m.answer}</div>
              {m.role === 'assistant' && (
                <div className="mt-3 pt-2.5 border-t border-walnut-300/70 flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap gap-1.5">
                    {(m.citations || []).map((c, i) => (
                      <span key={i} className="inline-flex items-center gap-1 text-[11px] bg-ivory-50 border border-walnut-300 rounded-full px-2.5 py-0.5 text-espresso-700">
                        <BookOpen className="w-3 h-3 text-walnut-500" /> {c.title}
                      </span>
                    ))}
                  </div>
                  <button
                    type="button"
                    onClick={() => speakText(m.answer, lang)}
                    className="inline-flex items-center gap-1 text-[11px] font-semibold text-espresso-800 hover:text-espresso-900 hover:underline"
                  >
                    <Volume2 className="w-3.5 h-3.5" /> {t('readAloud')}
                  </button>
                </div>
              )}
            </div>
          </div>
        ))}
        {loading && <div className="text-xs text-espresso-500 italic">Checking safety rules &amp; retrieving approved guidance…</div>}
      </div>

      <form
        onSubmit={(e) => {
          e.preventDefault();
          ask();
        }}
        className="card-ivory p-3 flex flex-wrap sm:flex-nowrap gap-2 items-center"
      >
        <input
          type="number"
          min="0"
          max="72"
          value={ageMonths}
          onChange={(e) => setAgeMonths(e.target.value)}
          className="input-ivory w-24 text-xs"
          title="Child age in months"
          placeholder="Age (m)"
          aria-label="Child age in months"
        />
        <input
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Ask about play, feeding, preterm age, milestones, danger signs…"
          className="input-ivory flex-1"
        />
        <button type="submit" disabled={loading} className="btn-espresso shrink-0">
          <Send className="w-4 h-4" /> Ask
        </button>
      </form>

      <div className="flex items-center gap-2 text-[11px] text-espresso-600">
        <ShieldCheck className="w-4 h-4 text-sage-600 shrink-0" />
        Every answer is retrieved verbatim from curated WHO, UNICEF, CDC, or M-CHAT-R passages. {t('clinicalSafetyNotice')}
      </div>
    </div>
  );
}
