import React, { useState, useRef } from 'react';
import { UploadCloud, Image as ImageIcon, X, RefreshCw } from 'lucide-react';
import { useLanguage } from '../i18n/LanguageContext';

export default function ImageUpload({ onAnalyze, isLoading }) {
  const { t } = useLanguage();
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [dragActive, setDragActive] = useState(false);
  const [fileError, setFileError] = useState(null);
  const inputRef = useRef(null);

  const handleFile = (file) => {
    if (!file) return;
    if (!file.type.startsWith('image/')) {
      setFileError(t('uploadInvalidFile'));
      return;
    }
    setFileError(null);
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
  };

  const handleDrag = (e) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === 'dragenter' || e.type === 'dragover') {
      setDragActive(true);
    } else if (e.type === 'dragleave') {
      setDragActive(false);
    }
  };

  const handleDrop = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFile(e.dataTransfer.files[0]);
    }
  };

  const handleClear = () => {
    setSelectedFile(null);
    setFileError(null);
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setPreviewUrl(null);
    if (inputRef.current) inputRef.current.value = '';
  };

  const handleSubmit = (e) => {
    e.preventDefault();
    if (selectedFile) {
      onAnalyze(selectedFile);
    }
  };

  return (
    <div className="upload-card">
      <form onSubmit={handleSubmit}>
        {fileError && (
          <div className="error-banner" role="alert">
            <p>{fileError}</p>
          </div>
        )}

        {!previewUrl ? (
          <div
            className={`dropzone ${dragActive ? 'active' : ''}`}
            onDragEnter={handleDrag}
            onDragLeave={handleDrag}
            onDragOver={handleDrag}
            onDrop={handleDrop}
            onClick={() => inputRef.current?.click()}
          >
            <input
              ref={inputRef}
              type="file"
              accept="image/jpeg,image/png,image/webp"
              className="hidden-input"
              onChange={(e) => handleFile(e.target.files?.[0])}
            />
            <div className="dropzone-icon">
              <UploadCloud size={48} color="#15803d" />
            </div>
            <h3>{t('uploadTitle')}</h3>
            <p className="dropzone-hint">
              {t('uploadHintPrefix')} <span>{t('uploadBrowse')}</span>
            </p>
            <span className="file-formats">{t('uploadFormats')}</span>
          </div>
        ) : (
          <div className="preview-container">
            <img src={previewUrl} alt="Selected leaf" className="leaf-preview" />
            <button
              type="button"
              className="remove-image-btn"
              onClick={handleClear}
              title={t('removePhoto')}
              disabled={isLoading}
            >
              <X size={18} />
            </button>
            <div className="preview-footer">
              <span className="preview-filename">{selectedFile?.name}</span>
              <span className="preview-filesize">
                {(selectedFile.size / 1024).toFixed(1)} KB
              </span>
            </div>
          </div>
        )}

        {previewUrl && (
          <button
            type="submit"
            className="analyze-button"
            disabled={isLoading || !selectedFile}
          >
            {isLoading ? (
              <>
                <RefreshCw className="spin" size={20} />
                <span>{t('diagnosing')}</span>
              </>
            ) : (
              <>
                <ImageIcon size={20} />
                <span>{t('runDiagnosis')}</span>
              </>
            )}
          </button>
        )}
      </form>
    </div>
  );
}
