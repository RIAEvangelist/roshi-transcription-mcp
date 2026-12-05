/* Lightbox, local-file YouTube fallback & tool filter for Roshi's Transcription MCP */
document.addEventListener("DOMContentLoaded", () => {
  // YouTube blocks embedded iframes opened from local file:// URLs (Error 153).
  // Automatically swap to a clean Watch-on-YouTube card on file:// while keeping live embed on https:// / http://.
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

  // Optional tool filter on tools.html
  const filterInput = document.getElementById("tool-filter");
  if (filterInput) {
    const rows = Array.from(document.querySelectorAll("[data-tool-row]"));
    filterInput.addEventListener("input", () => {
      const q = filterInput.value.trim().toLowerCase();
      rows.forEach((row) => {
        const hay = row.textContent.toLowerCase();
        row.hidden = q.length > 0 && !hay.includes(q);
      });
    });
  }

  // Install client tabs on index.html
  const tabButtons = Array.from(document.querySelectorAll("[data-install-tab]"));
  const tabPanels = Array.from(document.querySelectorAll("[data-install-panel]"));
  if (tabButtons.length && tabPanels.length) {
    tabButtons.forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.getAttribute("data-install-tab");
        tabButtons.forEach((b) => {
          b.setAttribute("aria-selected", b === btn ? "true" : "false");
        });
        tabPanels.forEach((panel) => {
          panel.hidden = panel.getAttribute("data-install-panel") !== target;
        });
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
      window.setTimeout(() => {
        btn.textContent = original;
        btn.removeAttribute("data-copied");
      }, 1800);
    });
  });
});
