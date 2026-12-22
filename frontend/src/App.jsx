import React, { useState, useEffect, useCallback } from 'react';
import Header from './components/Header';
import ImageUpload from './components/ImageUpload';
import PredictionResult from './components/PredictionResult';
import AuthModal from './components/AuthModal';
import PredictionHistory from './components/PredictionHistory';
import {
  detectPlantDisease,
  checkBackendHealth,
  fetchCurrentUser,
  fetchHistory,
  deleteHistoryItem,
  clearHistory,
  setAuthToken,
} from './services/api';
import { useLanguage } from './i18n/LanguageContext';
import './App.css';

export default function App() {
  const { lang, t } = useLanguage();
  const [isApiConnected, setIsApiConnected] = useState(false);
  const [user, setUser] = useState(null);
  const [activeTab, setActiveTab] = useState('diagnose'); // 'diagnose' | 'history'
  const [showAuthModal, setShowAuthModal] = useState(false);

  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  const [historyItems, setHistoryItems] = useState([]);
  const [historyLoading, setHistoryLoading] = useState(false);

  const loadHistory = useCallback(async () => {
    setHistoryLoading(true);
    try {
      const data = await fetchHistory();
      setHistoryItems(data.items || []);
    } catch (_) {
      setHistoryItems([]);
    } finally {
      setHistoryLoading(false);
    }
  }, []);

  useEffect(() => {
    checkBackendHealth().then((status) => setIsApiConnected(status));
    const interval = setInterval(async () => {
      const healthy = await checkBackendHealth();
      setIsApiConnected(healthy);
    }, 15000);

    fetchCurrentUser().then((currentUser) => {
      if (currentUser) {
        setUser(currentUser);
        loadHistory();
      }
    });

    return () => clearInterval(interval);
  }, [loadHistory]);

  const handleAuthSuccess = (loggedInUser) => {
    setUser(loggedInUser);
    setShowAuthModal(false);
    loadHistory();
    setActiveTab('history');
  };

  const handleLogout = () => {
    setAuthToken(null);
    setUser(null);
    setHistoryItems([]);
    setActiveTab('diagnose');
  };

  const handleAnalyze = async (file) => {
    setLoading(true);
    setError(null);
    try {
      const data = await detectPlantDisease(file, lang);
      setResult(data);
      if (user) {
        loadHistory();
      }
    } catch (err) {
      setError(err.message || 'An unexpected error occurred while analyzing the leaf image.');
      setResult(null);
    } finally {
      setLoading(false);
    }
  };

  const handleSelectHistoryRecord = (item) => {
    setResult({ ...item.result, history_id: item.id });
    setActiveTab('diagnose');
  };

  const handleDeleteHistoryRecord = async (recordId) => {
    try {
      await deleteHistoryItem(recordId);
      setHistoryItems((prev) => prev.filter((item) => item.id !== recordId));
    } catch (err) {
      setError(err.message || 'Failed to delete history entry.');
    }
  };

  const handleClearAllHistory = async () => {
    try {
      await clearHistory();
      setHistoryItems([]);
    } catch (err) {
      setError(err.message || 'Failed to clear history.');
    }
  };

  return (
    <div className="app-container">
      <Header
        isConnected={isApiConnected}
        user={user}
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        historyCount={historyItems.length}
        onOpenAuth={() => setShowAuthModal(true)}
        onLogout={handleLogout}
      />

      <main className="main-content">
        {error && (
          <div className="error-banner" role="alert">
            <p>{error}</p>
          </div>
        )}

        {user && activeTab === 'history' ? (
          <PredictionHistory
            items={historyItems}
            loading={historyLoading}
            onSelectRecord={handleSelectHistoryRecord}
            onDeleteRecord={handleDeleteHistoryRecord}
            onClearAll={handleClearAllHistory}
            onNewDiagnosis={() => setActiveTab('diagnose')}
          />
        ) : (
          <>
            <section className="intro-section">
              <h2>{t('heroTitle')}</h2>
              <p>{t('heroDescription')}</p>
              {!user && (
                <button
                  type="button"
                  className="guest-cta-link"
                  onClick={() => setShowAuthModal(true)}
                >
                  {t('guestHint')}
                </button>
              )}
            </section>

            <div className="content-grid">
              <div className="grid-column">
                <ImageUpload onAnalyze={handleAnalyze} isLoading={loading} />
              </div>

              <div className="grid-column">
                {result ? (
                  <PredictionResult result={result} />
                ) : (
                  <div className="empty-placeholder">
                    <div className="placeholder-circle">🌱</div>
                    <h3>{t('awaitingTitle')}</h3>
                    <p>{t('awaitingSubtitle')}</p>
                  </div>
                )}
              </div>
            </div>
          </>
        )}
      </main>

      <AuthModal
        isOpen={showAuthModal}
        onClose={() => setShowAuthModal(false)}
        onAuthSuccess={handleAuthSuccess}
      />

      <footer className="app-footer">
        <p>{t('footerText')}</p>
      </footer>
    </div>
  );
}
