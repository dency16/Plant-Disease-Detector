import React, { useState } from 'react';
import { X, LogIn, UserPlus } from 'lucide-react';
import { loginUser, registerUser } from '../services/api';
import { useLanguage } from '../i18n/LanguageContext';

export default function AuthModal({ isOpen, onClose, onAuthSuccess }) {
  const { t } = useLanguage();
  const [mode, setMode] = useState('login'); // 'login' | 'register'
  const [name, setName] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState(null);

  if (!isOpen) return null;

  const handleSubmit = async (e) => {
    e.preventDefault();
    setSubmitting(true);
    setError(null);
    try {
      const response =
        mode === 'register'
          ? await registerUser({ name, email, password })
          : await loginUser({ email, password });
      onAuthSuccess(response.user);
      setName('');
      setPassword('');
    } catch (err) {
      setError(err.message || 'Authentication failed.');
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="modal-backdrop" role="dialog" aria-modal="true" aria-labelledby="auth-modal-title">
      <div className="modal-card">
        <div className="modal-header">
          <div>
            <h2 id="auth-modal-title">{mode === 'login' ? t('authSignIn') : t('authRegister')}</h2>
            <p className="modal-subtitle">{t('authWelcomeSubtitle')}</p>
          </div>
          <button
            type="button"
            className="modal-close-btn"
            onClick={onClose}
            aria-label={t('authClose')}
          >
            <X size={20} />
          </button>
        </div>

        <div className="auth-tabs">
          <button
            type="button"
            className={`auth-tab ${mode === 'login' ? 'active' : ''}`}
            onClick={() => {
              setMode('login');
              setError(null);
            }}
          >
            <LogIn size={15} />
            <span>{t('authSignIn')}</span>
          </button>
          <button
            type="button"
            className={`auth-tab ${mode === 'register' ? 'active' : ''}`}
            onClick={() => {
              setMode('register');
              setError(null);
            }}
          >
            <UserPlus size={15} />
            <span>{t('authRegister')}</span>
          </button>
        </div>

        {error && (
          <div className="error-banner" role="alert">
            <p>{error}</p>
          </div>
        )}

        <form onSubmit={handleSubmit} className="auth-form">
          {mode === 'register' && (
            <div className="form-field">
              <label htmlFor="auth-name">{t('authNameLabel')}</label>
              <input
                id="auth-name"
                type="text"
                required
                minLength={2}
                placeholder={t('authNamePlaceholder')}
                value={name}
                onChange={(e) => setName(e.target.value)}
              />
            </div>
          )}

          <div className="form-field">
            <label htmlFor="auth-email">{t('authEmailLabel')}</label>
            <input
              id="auth-email"
              type="email"
              required
              placeholder={t('authEmailPlaceholder')}
              value={email}
              onChange={(e) => setEmail(e.target.value)}
            />
          </div>

          <div className="form-field">
            <label htmlFor="auth-password">{t('authPasswordLabel')}</label>
            <input
              id="auth-password"
              type="password"
              required
              minLength={6}
              placeholder={t('authPasswordPlaceholder')}
              value={password}
              onChange={(e) => setPassword(e.target.value)}
            />
          </div>

          <button type="submit" className="analyze-button" disabled={submitting}>
            {submitting
              ? t('authSubmitting')
              : mode === 'login'
              ? t('authSignIn')
              : t('authRegister')}
          </button>
        </form>
      </div>
    </div>
  );
}
