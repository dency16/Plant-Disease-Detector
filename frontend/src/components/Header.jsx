import React from 'react';
import { Leaf, Activity, History, LogIn, LogOut, User, Globe } from 'lucide-react';
import { useLanguage } from '../i18n/LanguageContext';

export default function Header({
  isConnected,
  user,
  activeTab,
  onSelectTab,
  historyCount,
  onOpenAuth,
  onLogout,
}) {
  const { lang, setLang, t } = useLanguage();

  return (
    <header className="app-header">
      <div className="header-container">
        <div className="logo-group">
          <div className="logo-icon">
            <Leaf size={26} color="#ffffff" />
          </div>
          <div>
            <h1>{t('appName')}</h1>
            <p className="subtitle">{t('appSubtitle')}</p>
          </div>
        </div>

        <div className="header-actions">
          {user && (
            <nav className="header-nav" aria-label="Primary navigation">
              <button
                type="button"
                className={`nav-tab ${activeTab === 'diagnose' ? 'active' : ''}`}
                onClick={() => onSelectTab('diagnose')}
              >
                <Leaf size={15} />
                <span>{t('navDiagnose')}</span>
              </button>
              <button
                type="button"
                className={`nav-tab ${activeTab === 'history' ? 'active' : ''}`}
                onClick={() => onSelectTab('history')}
              >
                <History size={15} />
                <span>{t('navHistory')}</span>
                <span className="nav-count">{historyCount}</span>
              </button>
            </nav>
          )}

          <div className="lang-switcher" role="group" aria-label="Language selector">
            <Globe size={14} className="lang-icon" />
            {[
              { code: 'en', label: 'EN' },
              { code: 'gu', label: 'ગુજરાતી' },
              { code: 'hi', label: 'हिन्दी' },
            ].map((item) => (
              <button
                key={item.code}
                type="button"
                className={`lang-btn ${lang === item.code ? 'active' : ''}`}
                onClick={() => setLang(item.code)}
              >
                {item.label}
              </button>
            ))}
          </div>

          {user ? (
            <div className="user-controls">
              <span className="user-pill" title={`${t('signedInAs')} ${user.email}`}>
                <User size={14} />
                <span>{user.name}</span>
              </span>
              <button type="button" className="btn-outline" onClick={onLogout}>
                <LogOut size={15} />
                <span>{t('logout')}</span>
              </button>
            </div>
          ) : (
            <button type="button" className="btn-primary-sm" onClick={onOpenAuth}>
              <LogIn size={15} />
              <span>{t('loginRegister')}</span>
            </button>
          )}

          <div
            className="status-badge"
            title={isConnected ? t('apiReady') : t('apiOffline')}
          >
            <Activity size={16} color={isConnected ? '#16a34a' : '#dc2626'} />
            <span className={isConnected ? 'status-online' : 'status-offline'}>
              {isConnected ? t('apiReady') : t('apiOffline')}
            </span>
          </div>
        </div>
      </div>
    </header>
  );
}
