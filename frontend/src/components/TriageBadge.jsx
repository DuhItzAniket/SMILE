import React from 'react';
import { AlertOctagon, CheckCircle2, Eye, HelpCircle } from 'lucide-react';
import { useI18n } from '../i18n/I18nContext';

const STYLES = {
  typical: {
    cls: 'bg-emerald-50 text-emerald-800 border-emerald-200',
    icon: CheckCircle2,
    key: 'typical',
  },
  monitor: {
    cls: 'bg-amber-50 text-amber-800 border-amber-200',
    icon: Eye,
    key: 'monitor',
  },
  needs_specialist_review: {
    cls: 'bg-indigo-50 text-indigo-800 border-indigo-200',
    icon: HelpCircle,
    key: 'needsReview',
  },
  refer: {
    cls: 'bg-rose-50 text-rose-800 border-rose-200',
    icon: AlertOctagon,
    key: 'refer',
  },
};

export default function TriageBadge({ status, size = 'sm' }) {
  const { t } = useI18n();
  const cfg = STYLES[status] || { cls: 'bg-slate-100 text-slate-700 border-slate-200', icon: Eye, key: status || '—' };
  const Icon = cfg.icon;
  const pad = size === 'lg' ? 'px-3.5 py-1.5 text-sm' : 'px-2.5 py-0.5 text-xs';
  return (
    <span className={`inline-flex items-center gap-1.5 rounded-full border font-semibold ${pad} ${cfg.cls}`}>
      <Icon className={size === 'lg' ? 'w-4 h-4' : 'w-3.5 h-3.5'} />
      {t(cfg.key)}
    </span>
  );
}
