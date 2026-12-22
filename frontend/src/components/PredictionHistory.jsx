import React from 'react';
import { Trash2, Eye, Clock, Leaf, ShoppingBag, PlusCircle } from 'lucide-react';
import { useLanguage } from '../i18n/LanguageContext';

export default function PredictionHistory({
  items,
  loading,
  onSelectRecord,
  onDeleteRecord,
  onClearAll,
  onNewDiagnosis,
}) {
  const { t, translateStatus } = useLanguage();

  const handleClear = () => {
    if (window.confirm(t('historyClearConfirm'))) {
      onClearAll();
    }
  };

  return (
    <section className="history-section">
      <div className="history-header">
        <div>
          <h2>{t('historyTitle')}</h2>
          <p>{t('historySubtitle')}</p>
        </div>
        <div className="history-header-actions">
          <button type="button" className="btn-primary-sm" onClick={onNewDiagnosis}>
            <PlusCircle size={15} />
            <span>{t('historyBackToDiagnose')}</span>
          </button>
          {items.length > 0 && (
            <button type="button" className="btn-danger-outline" onClick={handleClear}>
              <Trash2 size={15} />
              <span>{t('historyClearAll')}</span>
            </button>
          )}
        </div>
      </div>

      {loading ? (
        <div className="empty-placeholder">
          <p>{t('authSubmitting')}</p>
        </div>
      ) : items.length === 0 ? (
        <div className="empty-placeholder">
          <div className="placeholder-circle">📋</div>
          <h3>{t('historyEmptyTitle')}</h3>
          <p>{t('historyEmptyDesc')}</p>
        </div>
      ) : (
        <div className="history-grid">
          {items.map((item) => {
            const confPercent = Math.round((item.confidence || 0) * 100);
            const statusLower = item.status?.toLowerCase() || '';
            const pillClass = item.is_low_confidence
              ? 'uncertain'
              : statusLower === 'healthy'
              ? 'healthy'
              : 'diseased';
            const medCount = item.result?.medicines?.length || 0;
            const formattedDate = new Date(item.created_at).toLocaleString();

            return (
              <article key={item.id} className="history-card">
                <div className="history-card-top">
                  {item.image_thumbnail_b64 ? (
                    <img
                      src={item.image_thumbnail_b64}
                      alt={item.filename}
                      className="history-thumb"
                    />
                  ) : (
                    <div className="history-thumb-placeholder">
                      <Leaf size={24} color="#15803d" />
                    </div>
                  )}

                  <div className="history-meta">
                    <div className="history-badges">
                      <span className={`status-pill ${pillClass}`}>
                        {translateStatus(item.status)}
                      </span>
                      <span className="history-conf">{confPercent}%</span>
                    </div>
                    <h3 className="history-plant">{item.plant}</h3>
                    <p className="history-disease">{item.disease}</p>
                    <div className="history-submeta">
                      <span>
                        <Clock size={12} /> {formattedDate}
                      </span>
                      {medCount > 0 && (
                        <span>
                          <ShoppingBag size={12} /> {medCount} {t('historyMedicinesCount')}
                        </span>
                      )}
                    </div>
                  </div>
                </div>

                <div className="history-card-actions">
                  <button
                    type="button"
                    className="btn-outline"
                    onClick={() => onSelectRecord(item)}
                  >
                    <Eye size={14} />
                    <span>{t('historyViewDetails')}</span>
                  </button>
                  <button
                    type="button"
                    className="btn-danger-outline"
                    onClick={() => onDeleteRecord(item.id)}
                  >
                    <Trash2 size={14} />
                    <span>{t('historyDelete')}</span>
                  </button>
                </div>
              </article>
            );
          })}
        </div>
      )}
    </section>
  );
}
