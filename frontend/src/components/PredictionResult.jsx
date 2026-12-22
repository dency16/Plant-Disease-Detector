import React from 'react';
import {
  CheckCircle2,
  AlertTriangle,
  HelpCircle,
  ShieldAlert,
  Sparkles,
  Check,
  Eye,
  ShoppingBag,
  ExternalLink,
  BookmarkCheck,
} from 'lucide-react';
import { useLanguage } from '../i18n/LanguageContext';

export default function PredictionResult({ result }) {
  const { t, translateStatus, translateSeverity } = useLanguage();
  if (!result) return null;

  const statusLower = result.status?.toLowerCase() || '';
  const isHealthy = statusLower === 'healthy';
  const isUncertain = Boolean(result.is_low_confidence) || statusLower === 'uncertain';
  const confidencePercent = Math.max(0, Math.min(100, Math.round((result.confidence || 0) * 100)));
  const plantConfPercent =
    result.plant_confidence != null
      ? Math.max(0, Math.min(100, Math.round(result.plant_confidence * 100)))
      : null;

  const pillClass = isUncertain ? 'uncertain' : isHealthy ? 'healthy' : 'diseased';
  const medicines = Array.isArray(result.medicines) ? result.medicines : [];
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
          <span>{translateStatus(result.status)}</span>
        </div>
        <div className="confidence-badge">
          <span>{t('confidence')}:</span>
          <strong>{confidencePercent}%</strong>
        </div>
      </div>

      <div className="confidence-section" aria-label={t('confidence')}>
        <div className="progress-track">
          <div
            className={`progress-fill ${isUncertain ? 'low-confidence' : isHealthy ? 'healthy' : 'high-confidence'}`}
            style={{ width: `${confidencePercent}%` }}
          />
        </div>
      </div>

      {result.history_id && (
        <div className="saved-history-pill">
          <BookmarkCheck size={15} />
          <span>{t('savedToHistory')}</span>
        </div>
      )}

      {isUncertain && (
        <div className="uncertainty-banner" role="status">
          <AlertTriangle size={18} />
          <div>
            <strong>{t('lowConfidenceTitle')}</strong>
            <p>{result.uncertainty_warning || t('lowConfidenceFallback')}</p>
          </div>
        </div>
      )}

      <div className="result-main">
        <div className="detail-item plant-row">
          <div>
            <span className="detail-label">{t('plantSpecies')}</span>
            <h2 className="plant-name">{result.plant}</h2>
          </div>
          {plantConfPercent !== null && (
            <div className="plant-conf-chip">
              <span>{t('plantConfidence')}:</span>
              <strong>{plantConfPercent}%</strong>
            </div>
          )}
        </div>

        <div className="detail-item">
          <span className="detail-label">{t('diagnosis')}</span>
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
            <span className="detail-label">{t('severityLevel')}</span>
            <span className={`severity-tag ${result.severity.toLowerCase()}`}>
              {translateSeverity(result.severity)}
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
            <Eye size={18} color="#15803d" /> {t('observedSymptoms')}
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

      {medicines.length > 0 ? (
        <div className="treatment-section">
          <h4>
            <ShoppingBag size={18} color="#15803d" /> {t('recommendedMedicines')}
          </h4>
          <div className="medicines-list">
            {medicines.map((med, idx) => (
              <div key={idx} className="medicine-card">
                <div className="medicine-card-header">
                  <strong>{med.name}</strong>
                  <span className="medicine-category">{med.category}</span>
                </div>
                <p className="medicine-ingredient">
                  <span>{t('activeIngredient')}:</span> {med.active_ingredient}
                </p>
                <p className="medicine-usage">{med.usage_note}</p>
                {med.purchase_links && med.purchase_links.length > 0 && (
                  <div className="purchase-links">
                    {med.purchase_links.map((link, lIdx) => (
                      <a
                        key={lIdx}
                        href={link.url}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="buy-link-btn"
                      >
                        <span>
                          {t('buyOn')} {link.store}
                        </span>
                        <ExternalLink size={13} />
                      </a>
                    ))}
                  </div>
                )}
              </div>
            ))}
          </div>
        </div>
      ) : isHealthy ? (
        <div className="info-note healthy-note">{t('healthyNoMedicine')}</div>
      ) : isUncertain ? (
        <div className="info-note uncertain-note">{t('lowConfNoMedicine')}</div>
      ) : null}

      {result.recommendations && result.recommendations.length > 0 && (
        <div className="treatment-section">
          <h4>
            <Sparkles size={18} color="#15803d" /> {t('recommendedTreatments')}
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
