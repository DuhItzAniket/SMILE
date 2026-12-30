import { AlertCircle, CheckCircle2, HelpCircle, MinusCircle, ShieldAlert } from 'lucide-react';
import { useI18n } from '../i18n/I18nContext';

const STYLE_MAP = {
  typical: {
    cls: 'bg-sage-50 text-sage-800 border-sage-200',
    icon: CheckCircle2,
    key: 'typical',
  },
  monitor: {
    cls: 'bg-ochre-50 text-ochre-800 border-ochre-200',
    icon: AlertCircle,
    key: 'monitor',
  },
  needs_specialist_review: {
    cls: 'bg-cocoa-50 text-cocoa-800 border-cocoa-200',
    icon: HelpCircle,
    key: 'needsReview',
  },
  refer: {
    cls: 'bg-terracotta-50 text-terracotta-800 border-terracotta-200',
    icon: ShieldAlert,
    key: 'refer',
  },
  not_screened: {
    cls: 'bg-ivory-200 text-espresso-700 border-walnut-300',
    icon: MinusCircle,
    key: 'notScreened',
  },
};

export default function TriageBadge({ status, size = 'sm' }) {
  const { t } = useI18n();
  const normalized = status || 'not_screened';
  const cfg = STYLE_MAP[normalized] || STYLE_MAP.not_screened;
  const Icon = cfg.icon;
  const pad = size === 'lg' ? 'px-3.5 py-1.5 text-sm' : 'px-2.5 py-1 text-xs';
  return (
    <span className={`inline-flex items-center gap-1.5 rounded-full border font-semibold whitespace-nowrap ${pad} ${cfg.cls}`}>
      <Icon className={size === 'lg' ? 'w-4 h-4' : 'w-3.5 h-3.5'} />
      {t(cfg.key)}
    </span>
  );
}
