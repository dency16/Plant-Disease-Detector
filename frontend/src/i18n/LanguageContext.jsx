import React, { createContext, useContext, useState, useEffect, useCallback } from 'react';
import en from './en.json';
import gu from './gu.json';
import hi from './hi.json';

const TRANSLATIONS = { en, gu, hi };
const STORAGE_KEY = 'plantcare_lang';

const LanguageContext = createContext({
  lang: 'en',
  setLang: () => {},
  t: (key) => key,
  translateStatus: (s) => s,
  translateSeverity: (s) => s,
});

export function LanguageProvider({ children }) {
  const [lang, setLangState] = useState(() => {
    const saved = localStorage.getItem(STORAGE_KEY);
    return saved && TRANSLATIONS[saved] ? saved : 'en';
  });

  useEffect(() => {
    localStorage.setItem(STORAGE_KEY, lang);
    document.documentElement.lang = lang;
  }, [lang]);

  const setLang = useCallback((nextLang) => {
    if (TRANSLATIONS[nextLang]) {
      setLangState(nextLang);
    }
  }, []);

  const t = useCallback(
    (key) => {
      const dict = TRANSLATIONS[lang] || TRANSLATIONS.en;
      return dict[key] ?? TRANSLATIONS.en[key] ?? key;
    },
    [lang]
  );

  const translateStatus = useCallback(
    (status) => {
      if (!status) return '';
      const dict = TRANSLATIONS[lang]?.statusLabels || {};
      return dict[status] || status;
    },
    [lang]
  );

  const translateSeverity = useCallback(
    (severity) => {
      if (!severity) return '';
      const dict = TRANSLATIONS[lang]?.severityLabels || {};
      return dict[severity] || severity;
    },
    [lang]
  );

  return (
    <LanguageContext.Provider value={{ lang, setLang, t, translateStatus, translateSeverity }}>
      {children}
    </LanguageContext.Provider>
  );
}

export function useLanguage() {
  return useContext(LanguageContext);
}
