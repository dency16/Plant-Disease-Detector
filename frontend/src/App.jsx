import React, { useState, useEffect } from 'react';
import Header from './components/Header';
import ImageUpload from './components/ImageUpload';
import PredictionResult from './components/PredictionResult';
import { detectPlantDisease, checkBackendHealth } from './services/api';
import './App.css';

export default function App() {
  const [isApiConnected, setIsApiConnected] = useState(false);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    // Initial health check
    checkBackendHealth().then((status) => setIsApiConnected(status));

    // Periodic ping
    const interval = setInterval(async () => {
      const healthy = await checkBackendHealth();
      setIsApiConnected(healthy);
    }, 15000);

    return () => clearInterval(interval);
  }, []);

  const handleAnalyze = async (file) => {
    setLoading(true);
    setError(null);
    try {
      const data = await detectPlantDisease(file);
      setResult(data);
    } catch (err) {
      setError(err.message || 'An unexpected error occurred while analyzing the leaf image.');
      setResult(null);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="app-container">
      <Header isConnected={isApiConnected} />

      <main className="main-content">
        <section className="intro-section">
          <h2>Early Detection Saves Crops</h2>
          <p>
            Upload a clear close-up photo of any affected plant leaf. Our system will analyze the symptoms,
            classify the disease, and offer tailored organic and chemical treatment advice.
          </p>
        </section>

        {error && (
          <div className="error-banner">
            <p>{error}</p>
          </div>
        )}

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
                <h3>Awaiting Leaf Image</h3>
                <p>Upload a photo on the left and start the diagnostic scan to see detailed findings here.</p>
              </div>
            )}
          </div>
        </div>
      </main>

      <footer className="app-footer">
        <p>© 2026 Plant Disease Detector • Built with FastAPI & React</p>
      </footer>
    </div>
  );
}

