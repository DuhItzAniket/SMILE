import React, { useState } from 'react';
import { ShieldCheck, Lock, X, CheckCircle2, Circle, KeyRound } from 'lucide-react';
import api from '../utils/api';

function checkRules(pw) {
  return [
    { label: 'At least 10 characters', ok: pw.length >= 10 },
    { label: 'Uppercase & lowercase letters', ok: /[A-Z]/.test(pw) && /[a-z]/.test(pw) },
    { label: 'At least one number', ok: /\d/.test(pw) },
    { label: 'At least one symbol (!@#$…)', ok: /[^A-Za-z0-9]/.test(pw) },
  ];
}

export default function SecurityModal({ user, onClose }) {
  const [currentPassword, setCurrentPassword] = useState('');
  const [newPassword, setNewPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const [status, setStatus] = useState({ type: '', text: '' });
  const [saving, setSaving] = useState(false);

  const rules = checkRules(newPassword);
  const allValid = rules.every((r) => r.ok) && newPassword === confirmPassword && currentPassword.length > 0;

  const submit = async (e) => {
    e.preventDefault();
    setStatus({ type: '', text: '' });
    if (newPassword !== confirmPassword) {
      setStatus({ type: 'error', text: 'New passwords do not match.' });
      return;
    }
    setSaving(true);
    try {
      await api.post('/api/v2/auth/change-password', {
        current_password: currentPassword,
        new_password: newPassword,
      });
      setStatus({ type: 'ok', text: 'Password updated with Argon2id and logged to the SHA-256 audit chain.' });
      setCurrentPassword('');
      setNewPassword('');
      setConfirmPassword('');
    } catch (err) {
      setStatus({ type: 'error', text: err?.response?.data?.detail || 'Failed to update password.' });
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/60 backdrop-blur-sm p-4">
      <div className="w-full max-w-lg rounded-3xl bg-white border border-slate-200 shadow-2xl overflow-hidden">
        <div className="flex items-center justify-between px-6 py-4 bg-gradient-to-r from-teal-800 to-slate-900 text-white">
          <div className="flex items-center gap-2.5">
            <ShieldCheck className="w-5 h-5 text-teal-300" />
            <div>
              <h2 className="font-bold text-sm">Session &amp; Security Controls</h2>
              <p className="text-[11px] text-teal-100/80">SMILE · Hardened Clinical Auth</p>
            </div>
          </div>
          <button onClick={onClose} className="p-1 rounded-lg hover:bg-white/15" aria-label="Close security modal">
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-6 space-y-5">
          <div className="grid grid-cols-3 gap-2.5 text-[11px]">
            <div className="rounded-xl bg-emerald-50 border border-emerald-200 p-2.5">
              <div className="font-bold text-emerald-800">Argon2id</div>
              <div className="text-emerald-700/80">64 MiB · t=3 · p=4</div>
            </div>
            <div className="rounded-xl bg-teal-50 border border-teal-200 p-2.5">
              <div className="font-bold text-teal-800">JWT Rotation</div>
              <div className="text-teal-700/80">30m access · JTI revoke</div>
            </div>
            <div className="rounded-xl bg-indigo-50 border border-indigo-200 p-2.5">
              <div className="font-bold text-indigo-800">Audit Chain</div>
              <div className="text-indigo-700/80">SHA-256 append-only</div>
            </div>
          </div>

          {user && (
            <div className="rounded-xl bg-slate-50 border border-slate-200 px-4 py-3 text-xs flex items-center justify-between">
              <div>
                <div className="font-bold text-slate-900">{user.full_name}</div>
                <div className="text-slate-500">@{user.username} · {user.role.toUpperCase()} · {user.jurisdiction}</div>
              </div>
              <span className="inline-flex items-center gap-1 rounded-full bg-emerald-100 text-emerald-800 px-2.5 py-0.5 font-semibold text-[10px]">
                <Lock className="w-3 h-3" /> Active Session
              </span>
            </div>
          )}

          <form onSubmit={submit} className="space-y-3">
            <div className="flex items-center gap-1.5 text-xs font-bold text-slate-700">
              <KeyRound className="w-3.5 h-3.5 text-teal-700" /> Change Password
            </div>
            <input
              type="password"
              value={currentPassword}
              onChange={(e) => setCurrentPassword(e.target.value)}
              placeholder="Current password"
              className="w-full rounded-xl border border-slate-300 px-3.5 py-2 text-sm focus:border-teal-600 outline-none"
              required
            />
            <input
              type="password"
              value={newPassword}
              onChange={(e) => setNewPassword(e.target.value)}
              placeholder="New password"
              className="w-full rounded-xl border border-slate-300 px-3.5 py-2 text-sm focus:border-teal-600 outline-none"
              required
            />
            <input
              type="password"
              value={confirmPassword}
              onChange={(e) => setConfirmPassword(e.target.value)}
              placeholder="Confirm new password"
              className="w-full rounded-xl border border-slate-300 px-3.5 py-2 text-sm focus:border-teal-600 outline-none"
              required
            />

            <div className="grid grid-cols-2 gap-1.5 text-[11px] pt-1">
              {rules.map((r) => (
                <div key={r.label} className={`flex items-center gap-1.5 ${r.ok ? 'text-emerald-700 font-medium' : 'text-slate-400'}`}>
                  {r.ok ? <CheckCircle2 className="w-3.5 h-3.5 shrink-0" /> : <Circle className="w-3.5 h-3.5 shrink-0" />}
                  {r.label}
                </div>
              ))}
            </div>

            {status.text && (
              <div
                className={`rounded-xl px-3 py-2 text-xs font-medium border ${
                  status.type === 'ok'
                    ? 'bg-emerald-50 border-emerald-200 text-emerald-800'
                    : 'bg-rose-50 border-rose-200 text-rose-700'
                }`}
              >
                {status.text}
              </div>
            )}

            <div className="flex justify-end gap-2 pt-2">
              <button type="button" onClick={onClose} className="btn-secondary text-xs">Close</button>
              <button type="submit" disabled={!allValid || saving} className="btn-primary text-xs disabled:opacity-50">
                {saving ? 'Updating…' : 'Update Password'}
              </button>
            </div>
          </form>
        </div>
      </div>
    </div>
  );
}
