import React from 'react';
import { CheckCircle2, AlertTriangle, ShieldAlert, Sparkles, Check } from 'lucide-react';

export default function PredictionResult({ result }) {
  if (!result) return null;

  const isHealthy = result.status?.toLowerCase() === 'healthy';
  const confidencePercent = Math.round((result.confidence || 0) * 100);

  return (
    <div className="result-card">
      <div className="result-header">
        <div className={`status-pill ${isHealthy ? 'healthy' : 'diseased'}`}>
          {isHealthy ? <CheckCircle2 size={18} /> : <AlertTriangle size={18} />}
          <span>{result.status}</span>
        </div>
        <div className="confidence-badge">
          <span>Confidence:</span>
          <strong>{confidencePercent}%</strong>
        </div>
      </div>

      <div className="result-main">
        <div className="detail-item">
          <span className="detail-label">Plant Species</span>
          <h2 className="plant-name">{result.plant}</h2>
        </div>

        <div className="detail-item">
          <span className="detail-label">Diagnosis</span>
          <h3 className="disease-name">{result.disease}</h3>
        </div>

        {result.severity && (
          <div className="detail-item">
            <span className="detail-label">Severity Level</span>
            <span className={`severity-tag ${result.severity.toLowerCase()}`}>
              {result.severity}
            </span>
          </div>
        )}

        {result.description && (
          <div className="description-box">
            <p>{result.description}</p>
          </div>
        )}
      </div>

      {result.recommendations && result.recommendations.length > 0 && (
        <div className="treatment-section">
          <h4>
            <Sparkles size={18} color="#15803d" /> Recommended Treatment & Actions
          </h4>
          <ul className="recommendations-list">
            {result.recommendations.map((rec, index) => (
              <li key={index} className="recommendation-item">
                <span className="check-bullet"><Check size={14} /></span>
                <span>{rec}</span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}

