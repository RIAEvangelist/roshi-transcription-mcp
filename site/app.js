/* Auto-locale, WAI-ARIA navigation, lightbox, YouTube fallback, tool filter & install tabs for Roshi's Transcription MCP */
(function (rootScope) {
  "use strict";

  const STORAGE_KEY = "roshi-transcription-site-lang";
  const SUPPORTED_LOCALES = [
    { code: "en", name: "English", rtl: false },
    { code: "es", name: "Español", rtl: false },
    { code: "fr", name: "Français", rtl: false },
    { code: "de", name: "Deutsch", rtl: false },
    { code: "pt", name: "Português", rtl: false },
    { code: "ar", name: "العربية", rtl: true },
    { code: "zh", name: "中文", rtl: false },
    { code: "ja", name: "日本語", rtl: false },
    { code: "hi", name: "हिन्दी", rtl: false },
    { code: "vi", name: "Tiếng Việt", rtl: false },
  ];

  const LOCALE_MAP = Object.create(null);
  SUPPORTED_LOCALES.forEach((entry) => {
    LOCALE_MAP[entry.code] = entry;
  });

  const TRANSLATIONS = {
    en: {
      skip_to_content: "Skip to content",
      nav_overview: "Overview",
      nav_benchmarks: "Courtroom Benchmark",
      nav_workflows: "Courtroom Workflows",
      nav_tools: "17 MCP Tools & Tech",
      lang_label: "Language",
    },
    es: {
      skip_to_content: "Saltar al contenido",
      nav_overview: "Resumen",
      nav_benchmarks: "Benchmark judicial",
      nav_workflows: "Flujos judiciales",
      nav_tools: "17 herramientas MCP",
      lang_label: "Idioma",
    },
    fr: {
      skip_to_content: "Aller au contenu",
      nav_overview: "Aperçu",
      nav_benchmarks: "Banc d'essai",
      nav_workflows: "Flux d'audience",
      nav_tools: "17 outils MCP",
      lang_label: "Langue",
    },
    de: {
      skip_to_content: "Direkt zum Inhalt",
      nav_overview: "Übersicht",
      nav_benchmarks: "Gerichtsbenchmark",
      nav_workflows: "Workflows",
      nav_tools: "17 MCP-Tools",
      lang_label: "Sprache",
    },
    pt: {
      skip_to_content: "Pular para o conteúdo",
      nav_overview: "Visão geral",
      nav_benchmarks: "Benchmark judicial",
      nav_workflows: "Fluxos judiciais",
      nav_tools: "17 ferramentas MCP",
      lang_label: "Idioma",
    },
    ar: {
      skip_to_content: "انتقل إلى المحتوى",
      nav_overview: "نظرة عامة",
      nav_benchmarks: "اختبار المحكمة",
      nav_workflows: "سير العمل",
      nav_tools: "17 أداة MCP",
      lang_label: "اللغة",
    },
    zh: {
      skip_to_content: "跳至主要内容",
      nav_overview: "概览",
      nav_benchmarks: "法庭基准测试",
      nav_workflows: "法庭工作流",
      nav_tools: "17 项 MCP 工具",
      lang_label: "语言",
    },
    ja: {
      skip_to_content: "コンテンツへ移動",
      nav_overview: "概要",
      nav_benchmarks: "法廷ベンチマーク",
      nav_workflows: "法廷ワークフロー",
      nav_tools: "17 MCP ツール",
      lang_label: "言語",
    },
    hi: {
      skip_to_content: "सामग्री पर जाएं",
      nav_overview: "अवलोकन",
      nav_benchmarks: "न्यायालय बेंचमार्क",
      nav_workflows: "कार्यप्रवाह",
      nav_tools: "17 MCP टूल्स",
      lang_label: "भाषा",
    },
    vi: {
      skip_to_content: "Chuyển tới nội dung",
      nav_overview: "Tổng quan",
      nav_benchmarks: "Đánh giá tòa án",
      nav_workflows: "Quy trình tòa án",
      nav_tools: "17 công cụ MCP",
      lang_label: "Ngôn ngữ",
    },
  };

  function normalizeLocaleTag(tag) {
    if (!tag || typeof tag !== "string") return "";
    const trimmed = tag.trim();
    if (!trimmed) return "";
    if (typeof Intl !== "undefined" && typeof Intl.Locale === "function") {
      try {
        const parsed = new Intl.Locale(trimmed);
        if (parsed.language && LOCALE_MAP[parsed.language]) {
          return parsed.language;
        }
      } catch (_) {
        // Fallback to hyphen/underscore prefix split below.
      }
    }
    const base = trimmed.toLowerCase().split(/[-_]/)[0];
    return LOCALE_MAP[base] ? base : "";
  }

  function resolveInitialLocale(opts) {
    const options = opts || {};
    const search = typeof options.search === "string"
      ? options.search
      : (typeof window !== "undefined" && window.location ? window.location.search : "");
    if (search) {
      try {
        const params = new URLSearchParams(search);
        const queryLang = normalizeLocaleTag(params.get("lang") || "");
        if (queryLang) return queryLang;
      } catch (_) {
        // Ignore malformed query strings.
      }
    }

    let storageLang = typeof options.storageLang === "string" ? options.storageLang : "";
    if (!storageLang && typeof options.storageLang !== "string" && typeof window !== "undefined") {
      try {
        storageLang = window.localStorage ? (window.localStorage.getItem(STORAGE_KEY) || "") : "";
      } catch (_) {
        storageLang = "";
      }
    }
    const saved = normalizeLocaleTag(storageLang);
    if (saved) return saved;

    let navLanguages = Array.isArray(options.navigatorLanguages) ? options.navigatorLanguages : null;
    if (!navLanguages && typeof navigator !== "undefined") {
      navLanguages = Array.isArray(navigator.languages) && navigator.languages.length
        ? navigator.languages
        : (navigator.language ? [navigator.language] : []);
    }
    if (Array.isArray(navLanguages)) {
      for (const candidate of navLanguages) {
        const matched = normalizeLocaleTag(candidate);
        if (matched) return matched;
      }
    }
    return "en";
  }

  rootScope.RoshiTranscriptionSiteI18n = {
    STORAGE_KEY,
    SUPPORTED_LOCALES,
    normalizeLocaleTag,
    resolveInitialLocale,
  };

  if (typeof document === "undefined") return;

  function applyLocale(localeCode, announceEl) {
    const code = normalizeLocaleTag(localeCode) || "en";
    const meta = LOCALE_MAP[code] || LOCALE_MAP.en;
    const dict = TRANSLATIONS[code] || TRANSLATIONS.en;

    document.documentElement.setAttribute("lang", meta.code);
    document.documentElement.setAttribute("dir", meta.rtl ? "rtl" : "ltr");

    document.querySelectorAll("[data-i18n]").forEach((el) => {
      const key = el.getAttribute("data-i18n");
      if (key && dict[key]) {
        el.textContent = dict[key];
      }
    });

    const selectEl = document.getElementById("roshi-tx-locale-select");
    if (selectEl && selectEl.value !== meta.code) {
      selectEl.value = meta.code;
    }
    const labelEl = document.getElementById("roshi-tx-locale-label");
    if (labelEl && dict.lang_label) {
      labelEl.textContent = dict.lang_label;
    }
    if (announceEl) {
      announceEl.textContent = (dict.lang_label || "Language") + ": " + meta.name;
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    const statusRegion = document.createElement("div");
    statusRegion.id = "roshi-tx-a11y-status";
    statusRegion.className = "sr-only";
    statusRegion.setAttribute("role", "status");
    statusRegion.setAttribute("aria-live", "polite");
    document.body.appendChild(statusRegion);

    const navList = document.querySelector(".site-nav ul");
    if (navList && !document.getElementById("roshi-tx-locale-select")) {
      const li = document.createElement("li");
      li.className = "site-lang-item";

      const lbl = document.createElement("label");
      lbl.id = "roshi-tx-locale-label";
      lbl.className = "sr-only";
      lbl.setAttribute("for", "roshi-tx-locale-select");
      lbl.textContent = "Language";

      const sel = document.createElement("select");
      sel.id = "roshi-tx-locale-select";
      sel.className = "site-lang-select";
      sel.setAttribute("aria-label", "Language");

      SUPPORTED_LOCALES.forEach((entry) => {
        const opt = document.createElement("option");
        opt.value = entry.code;
        opt.textContent = entry.name;
        sel.appendChild(opt);
      });

      sel.addEventListener("change", () => {
        const next = normalizeLocaleTag(sel.value) || "en";
        try {
          if (window.localStorage) window.localStorage.setItem(STORAGE_KEY, next);
        } catch (_) {}
        applyLocale(next, statusRegion);
      });

      li.appendChild(lbl);
      li.appendChild(sel);
      navList.appendChild(li);
    }

    applyLocale(resolveInitialLocale(), null);

    // YouTube blocks embedded iframes opened from local file:// URLs (Error 153).
    if (window.location.protocol === "file:") {
      document.querySelectorAll("[data-yt-embed]").forEach((frame) => {
        const iframe = frame.querySelector("iframe");
        const fallback = frame.querySelector("[data-yt-local-fallback]");
        if (iframe) iframe.remove();
        if (fallback) fallback.hidden = false;
      });
    }

    const dlg = document.getElementById("page-lightbox");
    if (dlg) {
      const imgEl = dlg.querySelector("[data-lb-img]");
      const titleEl = dlg.querySelector("[data-lb-title]");
      const openLink = dlg.querySelector("[data-lb-open]");
      const pdfLink = dlg.querySelector("[data-lb-pdf]");
      const closeBtn = dlg.querySelector("[data-lb-close]");

      document.querySelectorAll("[data-full-src]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const src = btn.getAttribute("data-full-src");
          const caption = btn.getAttribute("data-caption") || "Transcript Page Preview";
          const pdf = btn.getAttribute("data-pdf-href");
          if (imgEl && src) {
            imgEl.src = src;
            imgEl.alt = caption;
          }
          if (titleEl) titleEl.textContent = caption;
          if (openLink && src) openLink.href = src;
          if (pdfLink) {
            if (pdf) {
              pdfLink.href = pdf;
              pdfLink.hidden = false;
            } else {
              pdfLink.hidden = true;
            }
          }
          dlg.showModal();
        });
      });

      if (closeBtn) {
        closeBtn.addEventListener("click", () => dlg.close());
      }
      dlg.addEventListener("click", (ev) => {
        if (ev.target === dlg) dlg.close();
      });
    }

    // Optional tool filter on tools.html with polite result count
    const filterInput = document.getElementById("tool-filter");
    if (filterInput) {
      const rows = Array.from(document.querySelectorAll("[data-tool-row]"));
      filterInput.addEventListener("input", () => {
        const q = filterInput.value.trim().toLowerCase();
        let visible = 0;
        rows.forEach((row) => {
          const hay = row.textContent.toLowerCase();
          const hide = q.length > 0 && !hay.includes(q);
          row.hidden = hide;
          if (!hide) visible += 1;
        });
        statusRegion.textContent = visible + " matching MCP tools";
      });
    }

    // Install client tabs on index.html (ARIA + roving tabindex + Arrow/Home/End keyboard nav)
    const tabButtons = Array.from(document.querySelectorAll("[data-install-tab]"));
    const tabPanels = Array.from(document.querySelectorAll("[data-install-panel]"));
    if (tabButtons.length && tabPanels.length) {
      const activateTab = (btn, shouldFocus) => {
        const target = btn.getAttribute("data-install-tab");
        tabButtons.forEach((b) => {
          const selected = b === btn;
          b.setAttribute("aria-selected", selected ? "true" : "false");
          b.setAttribute("tabindex", selected ? "0" : "-1");
        });
        tabPanels.forEach((panel) => {
          const active = panel.getAttribute("data-install-panel") === target;
          panel.hidden = !active;
          panel.setAttribute("tabindex", active ? "0" : "-1");
        });
        if (shouldFocus) btn.focus();
      };

      tabButtons.forEach((btn, index) => {
        btn.addEventListener("click", () => activateTab(btn, false));
        btn.addEventListener("keydown", (ev) => {
          let nextIdx = -1;
          if (ev.key === "ArrowRight") nextIdx = (index + 1) % tabButtons.length;
          else if (ev.key === "ArrowLeft") nextIdx = (index - 1 + tabButtons.length) % tabButtons.length;
          else if (ev.key === "Home") nextIdx = 0;
          else if (ev.key === "End") nextIdx = tabButtons.length - 1;
          if (nextIdx >= 0) {
            ev.preventDefault();
            activateTab(tabButtons[nextIdx], true);
          }
        });
      });
    }

    // One-click Copy buttons (works on https://, localhost, and file://)
    document.querySelectorAll("[data-copy-target], [data-copy-text]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        let text = btn.getAttribute("data-copy-text") || "";
        if (!text) {
          const sel = btn.getAttribute("data-copy-target");
          const targetEl = sel ? document.querySelector(sel) : null;
          if (targetEl) text = targetEl.textContent.trim();
        }
        if (!text) return;

        let copied = false;
        try {
          if (navigator.clipboard && window.isSecureContext) {
            await navigator.clipboard.writeText(text);
            copied = true;
          }
        } catch (_) {
          copied = false;
        }
        if (!copied) {
          const ta = document.createElement("textarea");
          ta.value = text;
          ta.setAttribute("readonly", "");
          ta.style.position = "fixed";
          ta.style.opacity = "0";
          document.body.appendChild(ta);
          ta.select();
          try {
            copied = document.execCommand("copy");
          } catch (_) {
            copied = false;
          }
          ta.remove();
        }

        const original = btn.getAttribute("data-orig-label") || btn.textContent;
        btn.setAttribute("data-orig-label", original);
        btn.textContent = copied ? "Copied ✓" : "Select & Copy";
        btn.setAttribute("data-copied", copied ? "true" : "false");
        statusRegion.textContent = copied ? "Copied snippet to clipboard." : "Select and copy snippet manually.";
        window.setTimeout(() => {
          btn.textContent = original;
          btn.removeAttribute("data-copied");
        }, 1800);
      });
    });
  });
})(typeof globalThis !== "undefined" ? globalThis : window);
