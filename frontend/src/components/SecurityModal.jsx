import { useState } from 'react';
import { CheckCircle2, KeyRound, Lock, ShieldCheck, X } from 'lucide-react';
import api, { setSessionStorage } from '../utils/api';

const RULES = [
  { label: 'At least 10 characters', test: (p) => p.length >= 10 },
  { label: 'Uppercase & lowercase letter', test: (p) => /[A-Z]/.test(p) && /[a-z]/.test(p) },
  { label: 'At least one digit', test: (p) => /\d/.test(p) },
  { label: 'At least one special character', test: (p) => /[^A-Za-z0-9]/.test(p) },
];

export default function SecurityModal({ user, onClose }) {
  const [currentPassword, setCurrentPassword] = useState('');
  const [newPassword, setNewPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState('');
  const [ok, setOk] = useState('');

  const allRulesPass = RULES.every((r) => r.test(newPassword));
  const matches = newPassword.length > 0 && newPassword === confirmPassword;

  async function submit(e) {
    e.preventDefault();
    setErr('');
    setOk('');
    if (!allRulesPass) return setErr('New password does not satisfy all security requirements.');
    if (!matches) return setErr('Password confirmation does not match.');
    setBusy(true);
    try {
      const { data } = await api.post('/api/auth/change-password', {
        current_password: currentPassword,
        new_password: newPassword,
      });
      if (data?.tokens) {
        setSessionStorage({ ...data.tokens, user });
      }
      setOk('Password updated with Argon2id. Previous sessions on other devices have been invalidated.');
      setCurrentPassword('');
      setNewPassword('');
      setConfirmPassword('');
    } catch (e2) {
      setErr(e2?.response?.data?.detail || 'Could not update password.');
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-espresso-900/45 backdrop-blur-[2px] p-4">
      <div className="card-ivory w-full max-w-lg overflow-hidden shadow-ivory-lg">
        <div className="flex items-center justify-between px-6 py-4 bg-espresso-800 text-ivory-50">
          <div className="flex items-center gap-3">
            <div className="h-9 w-9 rounded-xl bg-ivory-50/15 border border-ivory-50/20 flex items-center justify-center">
              <ShieldCheck className="w-4 h-4 text-ochre-200" />
            </div>
            <div>
              <h2 className="text-sm font-bold">Account Security &amp; Password</h2>
              <p className="text-[11px] text-ivory-200/85">Argon2id · Rotating JWT · Lockout Protection</p>
            </div>
          </div>
          <button
            id="btn-security-close"
            onClick={onClose}
            className="rounded-lg p-1.5 hover:bg-ivory-50/15 transition"
            aria-label="Close security modal"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-6 space-y-4">
          <div className="card-linen px-4 py-3 text-xs text-espresso-700 flex flex-wrap items-center justify-between gap-2">
            <div>
              <span className="font-semibold text-espresso-900">{user?.full_name}</span>
              <span className="mx-1.5 text-walnut-400">·</span>
              <span className="font-mono">{user?.username}</span>
            </div>
            <span className="px-2.5 py-0.5 rounded-full bg-sage-50 border border-sage-200 text-sage-800 font-semibold capitalize">
              {user?.role}
            </span>
          </div>

          <div className="grid grid-cols-3 gap-2.5 text-center text-[11px]">
            <div className="rounded-xl border border-walnut-200 bg-ivory-100 p-2.5">
              <div className="font-bold text-espresso-900">Argon2id</div>
              <div className="text-espresso-600 mt-0.5">64 MiB · t=3</div>
            </div>
            <div className="rounded-xl border border-walnut-200 bg-ivory-100 p-2.5">
              <div className="font-bold text-espresso-900">JWT Rotation</div>
              <div className="text-espresso-600 mt-0.5">30m / 7d revoke</div>
            </div>
            <div className="rounded-xl border border-walnut-200 bg-ivory-100 p-2.5">
              <div className="font-bold text-espresso-900">Brute-Force</div>
              <div className="text-espresso-600 mt-0.5">5 fails → 429</div>
            </div>
          </div>

          <form onSubmit={submit} className="space-y-3 pt-1">
            <div>
              <label htmlFor="sec-current-pw" className="block text-xs font-semibold text-espresso-700 mb-1">
                Current Password
              </label>
              <input
                id="sec-current-pw"
                type="password"
                required
                value={currentPassword}
                onChange={(e) => setCurrentPassword(e.target.value)}
                className="input-ivory"
                placeholder="Enter current password"
              />
            </div>

            <div className="grid sm:grid-cols-2 gap-3">
              <div>
                <label htmlFor="sec-new-pw" className="block text-xs font-semibold text-espresso-700 mb-1">
                  New Password
                </label>
                <input
                  id="sec-new-pw"
                  type="password"
                  required
                  value={newPassword}
                  onChange={(e) => setNewPassword(e.target.value)}
                  className="input-ivory"
                  placeholder="Min 10 characters"
                />
              </div>
              <div>
                <label htmlFor="sec-confirm-pw" className="block text-xs font-semibold text-espresso-700 mb-1">
                  Confirm New Password
                </label>
                <input
                  id="sec-confirm-pw"
                  type="password"
                  required
                  value={confirmPassword}
                  onChange={(e) => setConfirmPassword(e.target.value)}
                  className="input-ivory"
                  placeholder="Re-enter password"
                />
              </div>
            </div>

            <ul className="grid sm:grid-cols-2 gap-1.5 text-[11px] pt-1">
              {RULES.map((r) => {
                const pass = r.test(newPassword);
                return (
                  <li key={r.label} className={`flex items-center gap-1.5 ${pass ? 'text-sage-800 font-semibold' : 'text-espresso-500'}`}>
                    <CheckCircle2 className={`w-3.5 h-3.5 ${pass ? 'text-sage-600' : 'text-walnut-300'}`} />
                    {r.label}
                  </li>
                );
              })}
            </ul>

            {err && (
              <div className="rounded-xl bg-terracotta-50 border border-terracotta-200 px-3.5 py-2 text-xs text-terracotta-800 flex items-center gap-2">
                <Lock className="w-3.5 h-3.5 shrink-0" /> {err}
              </div>
            )}
            {ok && (
              <div className="rounded-xl bg-sage-50 border border-sage-200 px-3.5 py-2 text-xs text-sage-800 flex items-center gap-2">
                <CheckCircle2 className="w-3.5 h-3.5 shrink-0" /> {ok}
              </div>
            )}

            <div className="flex justify-end gap-2 pt-2">
              <button type="button" onClick={onClose} className="btn-linen">
                Cancel
              </button>
              <button
                id="btn-security-submit"
                type="submit"
                disabled={busy || !currentPassword || !allRulesPass || !matches}
                className="btn-espresso"
              >
                <KeyRound className="w-3.5 h-3.5" /> {busy ? 'Updating…' : 'Update Password'}
              </button>
            </div>
          </form>
        </div>
      </div>
    </div>
  );
}
