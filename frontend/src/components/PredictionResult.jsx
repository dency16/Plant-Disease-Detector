import React from 'react';
import {
  CheckCircle2,
  AlertTriangle,
  HelpCircle,
  ShieldAlert,
  Sparkles,
  Check,
  Eye,
} from 'lucide-react';

export default function PredictionResult({ result }) {
  if (!result) return null;

  const statusLower = result.status?.toLowerCase() || '';
  const isHealthy = statusLower === 'healthy';
  const isUncertain = Boolean(result.is_low_confidence) || statusLower === 'uncertain';
  const confidencePercent = Math.max(0, Math.min(100, Math.round((result.confidence || 0) * 100)));

  const pillClass = isUncertain ? 'uncertain' : isHealthy ? 'healthy' : 'diseased';
  const disclaimerText =
    result.disclaimer ||
    'AI screening result only — not a confirmed laboratory diagnosis. Consult a local agricultural extension specialist before applying treatments.';

  return (
    <div className="result-card">
      <div className="result-header">
        <div className={`status-pill ${pillClass}`}>
          {isUncertain ? (
            <HelpCircle size={18} />
          ) : isHealthy ? (
            <CheckCircle2 size={18} />
          ) : (
            <AlertTriangle size={18} />
          )}
          <span>{result.status}</span>
        </div>
        <div className="confidence-badge">
          <span>Confidence:</span>
          <strong>{confidencePercent}%</strong>
        </div>
      </div>

      <div className="confidence-section" aria-label="Confidence score">
        <div className="progress-track">
          <div
            className={`progress-fill ${isUncertain ? 'low-confidence' : isHealthy ? 'healthy' : 'high-confidence'}`}
            style={{ width: `${confidencePercent}%` }}
          />
        </div>
      </div>

      {isUncertain && (
        <div className="uncertainty-banner" role="status">
          <AlertTriangle size={18} />
          <div>
            <strong>Low Confidence Screening (&lt; 70%)</strong>
            <p>
              {result.uncertainty_warning ||
                'Prediction confidence is below 70%. Please upload a sharper, well-lit close-up photo of a single leaf or seek expert verification.'}
            </p>
          </div>
        </div>
      )}

      <div className="result-main">
        <div className="detail-item">
          <span className="detail-label">Plant Species</span>
          <h2 className="plant-name">{result.plant}</h2>
        </div>

        <div className="detail-item">
          <span className="detail-label">Diagnosis</span>
          <h3 className={`disease-name ${isHealthy ? 'healthy-text' : isUncertain ? 'uncertain-text' : ''}`}>
            {result.disease}
          </h3>
          {result.scientific_name && (
            <p className="scientific-name">
              <em>{result.scientific_name}</em>
            </p>
          )}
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

      {result.visual_symptoms && result.visual_symptoms.length > 0 && (
        <div className="treatment-section">
          <h4>
            <Eye size={18} color="#15803d" /> Observed Visual Symptoms
          </h4>
          <ul className="recommendations-list">
            {result.visual_symptoms.map((sym, index) => (
              <li key={index} className="recommendation-item">
                <span className="check-bullet"><Eye size={13} /></span>
                <span>{sym}</span>
              </li>
            ))}
          </ul>
        </div>
      )}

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

      <div className="disclaimer-box" role="note">
        <ShieldAlert size={18} />
        <p>{disclaimerText}</p>
      </div>
    </div>
  );
}
