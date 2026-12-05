"""Apple Human Interface Guidelines (HIG) CSS and minimal interactive JS helpers."""

APPLE_CSS = """
:root {
  --bg-canvas: #f5f5f7;
  --bg-surface: #ffffff;
  --bg-surface-secondary: #fbfbfd;
  --bg-glass: rgba(255, 255, 255, 0.78);
  --bg-pill: rgba(118, 118, 128, 0.12);
  --bg-pill-hover: rgba(118, 118, 128, 0.18);
  --bg-chip: #f2f2f7;
  --bg-input: #ffffff;
  --text-primary: #1d1d1f;
  --text-secondary: #6e6e73;
  --text-tertiary: #86868b;
  --border-hairline: rgba(0, 0, 0, 0.08);
  --border-strong: rgba(0, 0, 0, 0.14);
  --accent: #0071e3;
  --accent-hover: #0077ed;
  --accent-soft: rgba(0, 113, 227, 0.10);
  --green: #28cd41;
  --green-text: #1c7d2e;
  --green-soft: rgba(40, 205, 65, 0.12);
  --amber: #ff9f0a;
  --amber-text: #9a5b00;
  --amber-soft: rgba(255, 159, 10, 0.14);
  --red: #ff3b30;
  --red-soft: rgba(255, 59, 48, 0.12);
  --shadow-card: 0 1px 2px rgba(0, 0, 0, 0.04), 0 8px 24px rgba(0, 0, 0, 0.04);
  --shadow-sheet: 0 24px 60px rgba(0, 0, 0, 0.18);
  --radius-sm: 8px;
  --radius-md: 12px;
  --radius-lg: 18px;
  --radius-pill: 999px;
  --font-sans: -apple-system, BlinkMacSystemFont, "SF Pro Text", "SF Pro Display", "Helvetica Neue", Helvetica, Arial, sans-serif;
  --font-mono: "SF Mono", ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
}

@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg-canvas: #000000;
    --bg-surface: #1c1c1e;
    --bg-surface-secondary: #242426;
    --bg-glass: rgba(28, 28, 30, 0.78);
    --bg-pill: rgba(118, 118, 128, 0.24);
    --bg-pill-hover: rgba(118, 118, 128, 0.34);
    --bg-chip: #2c2c2e;
    --bg-input: #141416;
    --text-primary: #f5f5f7;
    --text-secondary: #a1a1a6;
    --text-tertiary: #8e8e93;
    --border-hairline: rgba(255, 255, 255, 0.10);
    --border-strong: rgba(255, 255, 255, 0.18);
    --accent: #0a84ff;
    --accent-hover: #409cff;
    --accent-soft: rgba(10, 132, 255, 0.16);
    --green: #30d158;
    --green-text: #30d158;
    --green-soft: rgba(48, 209, 88, 0.16);
    --amber: #ffd60a;
    --amber-text: #ffd60a;
    --amber-soft: rgba(255, 214, 10, 0.16);
    --red: #ff453a;
    --red-soft: rgba(255, 69, 58, 0.18);
    --shadow-card: 0 2px 10px rgba(0, 0, 0, 0.35);
    --shadow-sheet: 0 28px 70px rgba(0, 0, 0, 0.6);
  }
}

:root[data-theme="dark"] {
  --bg-canvas: #000000;
  --bg-surface: #1c1c1e;
  --bg-surface-secondary: #242426;
  --bg-glass: rgba(28, 28, 30, 0.78);
  --bg-pill: rgba(118, 118, 128, 0.24);
  --bg-pill-hover: rgba(118, 118, 128, 0.34);
  --bg-chip: #2c2c2e;
  --bg-input: #141416;
  --text-primary: #f5f5f7;
  --text-secondary: #a1a1a6;
  --text-tertiary: #8e8e93;
  --border-hairline: rgba(255, 255, 255, 0.10);
  --border-strong: rgba(255, 255, 255, 0.18);
  --accent: #0a84ff;
  --accent-hover: #409cff;
  --accent-soft: rgba(10, 132, 255, 0.16);
  --green: #30d158;
  --green-text: #30d158;
  --green-soft: rgba(48, 209, 88, 0.16);
  --amber: #ffd60a;
  --amber-text: #ffd60a;
  --amber-soft: rgba(255, 214, 10, 0.16);
  --red: #ff453a;
  --red-soft: rgba(255, 69, 58, 0.18);
  --shadow-card: 0 2px 10px rgba(0, 0, 0, 0.35);
  --shadow-sheet: 0 28px 70px rgba(0, 0, 0, 0.6);
}

* {
  box-sizing: border-box;
}

html, body {
  margin: 0;
  padding: 0;
  background: var(--bg-canvas);
  color: var(--text-primary);
  font-family: var(--font-sans);
  font-size: 15px;
  line-height: 1.5;
  -webkit-font-smoothing: antialiased;
  -moz-osx-font-smoothing: grayscale;
}

a {
  color: var(--accent);
  text-decoration: none;
}

/* Frosted glass navigation bar */
.topbar {
  position: sticky;
  top: 0;
  z-index: 40;
  backdrop-filter: saturate(180%) blur(20px);
  -webkit-backdrop-filter: saturate(180%) blur(20px);
  background: var(--bg-glass);
  border-bottom: 1px solid var(--border-hairline);
}

.topbar-inner {
  max-width: 1220px;
  margin: 0 auto;
  padding: 12px 24px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  flex-wrap: wrap;
}

.brand {
  display: flex;
  align-items: center;
  gap: 10px;
  font-weight: 600;
  font-size: 16px;
  letter-spacing: -0.02em;
  color: var(--text-primary);
}

.brand-icon {
  width: 28px;
  height: 28px;
  border-radius: 8px;
  background: linear-gradient(145deg, #0071e3, #5e5ce6);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  color: #fff;
  font-size: 14px;
  font-weight: 700;
}

/* Segmented control */
.segmented {
  display: inline-flex;
  background: var(--bg-pill);
  padding: 3px;
  border-radius: 10px;
  gap: 2px;
}

.segmented button,
.segmented .seg-btn {
  appearance: none;
  border: none;
  background: transparent;
  color: var(--text-secondary);
  font-family: inherit;
  font-size: 13px;
  font-weight: 500;
  padding: 6px 14px;
  border-radius: 8px;
  cursor: pointer;
  transition: all 0.18s ease;
  display: inline-flex;
  align-items: center;
  gap: 6px;
}

.segmented button:hover,
.segmented .seg-btn:hover {
  color: var(--text-primary);
}

.segmented button.active,
.segmented .seg-btn.active {
  background: var(--bg-surface);
  color: var(--text-primary);
  box-shadow: 0 1px 3px rgba(0, 0, 0, 0.10), 0 0 0 0.5px var(--border-hairline);
}

.topbar-actions {
  display: flex;
  align-items: center;
  gap: 8px;
}

.status-pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 5px 11px;
  border-radius: var(--radius-pill);
  font-size: 12px;
  font-weight: 500;
  border: 1px solid var(--border-hairline);
  background: var(--bg-surface);
  color: var(--text-primary);
  cursor: pointer;
  transition: background 0.15s ease, border-color 0.15s ease;
}

.status-pill:hover {
  border-color: var(--border-strong);
}

.dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  display: inline-block;
}

.dot-ok { background: var(--green); }
.dot-warn { background: var(--amber); }

.icon-btn {
  appearance: none;
  border: 1px solid var(--border-hairline);
  background: var(--bg-surface);
  color: var(--text-secondary);
  border-radius: var(--radius-pill);
  padding: 5px 11px;
  font-size: 12px;
  font-weight: 500;
  cursor: pointer;
  transition: all 0.15s ease;
}

.icon-btn:hover {
  color: var(--text-primary);
  border-color: var(--border-strong);
}

/* Layout */
.container {
  max-width: 1220px;
  margin: 0 auto;
  padding: 28px 24px 64px;
}

.hero-header {
  margin-bottom: 22px;
}

.hero-header h1 {
  margin: 0 0 6px;
  font-size: 28px;
  font-weight: 600;
  letter-spacing: -0.025em;
}

.hero-header p {
  margin: 0;
  color: var(--text-secondary);
  font-size: 15px;
}

.studio-grid {
  display: grid;
  grid-template-columns: minmax(0, 1.45fr) minmax(320px, 0.95fr);
  gap: 20px;
  align-items: start;
}

@media (max-width: 920px) {
  .studio-grid {
    grid-template-columns: 1fr;
  }
}

/* Cards */
.card {
  background: var(--bg-surface);
  border: 1px solid var(--border-hairline);
  border-radius: var(--radius-lg);
  padding: 20px;
  box-shadow: var(--shadow-card);
}

.card + .card {
  margin-top: 16px;
}

.card-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  margin-bottom: 12px;
}

.card-title {
  margin: 0;
  font-size: 14px;
  font-weight: 600;
  letter-spacing: -0.01em;
  color: var(--text-primary);
}

.card-subtitle {
  margin: 2px 0 0;
  font-size: 12.5px;
  color: var(--text-secondary);
}

/* Presets bar */
.presets-bar {
  display: flex;
  gap: 8px;
  overflow-x: auto;
  padding-bottom: 6px;
  margin-bottom: 18px;
  scrollbar-width: none;
}

.presets-bar::-webkit-scrollbar { display: none; }

.preset-pill {
  flex: 0 0 auto;
  appearance: none;
  border: 1px solid var(--border-hairline);
  background: var(--bg-surface);
  color: var(--text-primary);
  border-radius: var(--radius-pill);
  padding: 7px 14px;
  font-family: inherit;
  font-size: 13px;
  font-weight: 500;
  cursor: pointer;
  transition: all 0.16s ease;
  display: inline-flex;
  align-items: center;
  gap: 6px;
}

.preset-pill:hover {
  border-color: var(--accent);
  color: var(--accent);
}

.preset-pill .preset-cat {
  font-size: 11px;
  color: var(--text-tertiary);
  font-weight: 400;
}

/* Form controls */
label.field-label {
  display: block;
  font-size: 12.5px;
  font-weight: 500;
  color: var(--text-secondary);
  margin-bottom: 6px;
}

textarea, input[type="text"], input[type="password"], select {
  width: 100%;
  font-family: inherit;
  font-size: 14.5px;
  color: var(--text-primary);
  background: var(--bg-input);
  border: 1px solid var(--border-strong);
  border-radius: var(--radius-md);
  padding: 10px 12px;
  transition: border-color 0.15s ease, box-shadow 0.15s ease;
}

textarea:focus, input:focus, select:focus {
  outline: none;
  border-color: var(--accent);
  box-shadow: 0 0 0 3px var(--accent-soft);
}

textarea.script-box {
  min-height: 150px;
  resize: vertical;
  line-height: 1.55;
  font-size: 15.5px;
}

textarea.mono-box {
  font-family: var(--font-mono);
  font-size: 12.5px;
  min-height: 82px;
  resize: vertical;
}

.field-group {
  margin-bottom: 14px;
}

.field-row {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 10px;
}

/* Chips */
.chip-row {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-top: 8px;
}

.chip {
  appearance: none;
  border: 1px solid var(--border-hairline);
  background: var(--bg-chip);
  color: var(--text-primary);
  font-family: var(--font-mono);
  font-size: 11.5px;
  padding: 4px 9px;
  border-radius: 7px;
  cursor: pointer;
  transition: all 0.14s ease;
}

.chip:hover {
  border-color: var(--accent);
  color: var(--accent);
  background: var(--accent-soft);
}

.chip-sans {
  font-family: var(--font-sans);
  font-weight: 500;
}

/* Buttons */
.btn-primary {
  width: 100%;
  appearance: none;
  border: none;
  background: var(--accent);
  color: #ffffff;
  font-family: inherit;
  font-size: 15px;
  font-weight: 600;
  padding: 12px 18px;
  border-radius: var(--radius-md);
  cursor: pointer;
  transition: background 0.15s ease, transform 0.08s ease;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 8px;
}

.btn-primary:hover { background: var(--accent-hover); }
.btn-primary:active { transform: scale(0.99); }

.btn-secondary {
  appearance: none;
  border: 1px solid var(--border-strong);
  background: var(--bg-surface);
  color: var(--text-primary);
  font-family: inherit;
  font-size: 13px;
  font-weight: 500;
  padding: 7px 13px;
  border-radius: var(--radius-sm);
  cursor: pointer;
  transition: all 0.15s ease;
  display: inline-flex;
  align-items: center;
  gap: 6px;
}

.btn-secondary:hover {
  border-color: var(--accent);
  color: var(--accent);
}

.btn-danger {
  color: var(--red);
  border-color: var(--red-soft);
}

.btn-danger:hover {
  border-color: var(--red);
  background: var(--red-soft);
  color: var(--red);
}

/* HTMX loading indicator */
.htmx-indicator {
  display: none;
}
.htmx-request .htmx-indicator,
.htmx-request.htmx-indicator {
  display: inline-flex;
  align-items: center;
  gap: 6px;
}

.spinner {
  width: 15px;
  height: 15px;
  border: 2px solid rgba(255, 255, 255, 0.35);
  border-top-color: #ffffff;
  border-radius: 50%;
  animation: spin 0.7s linear infinite;
}

.spinner-dark {
  border-color: var(--border-strong);
  border-top-color: var(--accent);
}

@keyframes spin {
  to { transform: rotate(360deg); }
}

/* Info / Tip banners */
.tip-banner {
  background: var(--accent-soft);
  border-radius: var(--radius-md);
  padding: 10px 13px;
  font-size: 13px;
  color: var(--text-primary);
  margin-bottom: 14px;
  display: flex;
  align-items: flex-start;
  gap: 8px;
}

.error-banner {
  background: var(--red-soft);
  border: 1px solid rgba(255, 59, 48, 0.28);
  color: var(--red);
  border-radius: var(--radius-md);
  padding: 12px 14px;
  font-size: 13.5px;
  margin-top: 12px;
}

.meta-row {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin: 8px 0 12px;
}

.badge {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  font-size: 11.5px;
  font-weight: 500;
  padding: 3px 9px;
  border-radius: var(--radius-pill);
  background: var(--bg-chip);
  color: var(--text-secondary);
}

.badge-blue { background: var(--accent-soft); color: var(--accent); }
.badge-green { background: var(--green-soft); color: var(--green-text); }
.badge-amber { background: var(--amber-soft); color: var(--amber-text); }

audio {
  width: 100%;
  height: 40px;
  margin: 6px 0;
}

.model-desc {
  font-size: 12.5px;
  color: var(--text-secondary);
  background: var(--bg-surface-secondary);
  border: 1px solid var(--border-hairline);
  border-radius: var(--radius-sm);
  padding: 9px 11px;
  margin-top: 8px;
}

/* Modal Sheet */
.modal-backdrop {
  position: fixed;
  inset: 0;
  z-index: 100;
  background: rgba(0, 0, 0, 0.36);
  backdrop-filter: blur(8px);
  -webkit-backdrop-filter: blur(8px);
  display: none;
  align-items: center;
  justify-content: center;
  padding: 20px;
}

.modal-backdrop.open {
  display: flex;
}

.modal-sheet {
  width: 100%;
  max-width: 520px;
  background: var(--bg-surface);
  border: 1px solid var(--border-hairline);
  border-radius: 20px;
  padding: 24px;
  box-shadow: var(--shadow-sheet);
}

/* Guide Typography */
.guide-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
  gap: 18px;
}

.guide-card h3 {
  margin: 0 0 8px;
  font-size: 17px;
  font-weight: 600;
  letter-spacing: -0.015em;
}

.guide-card p {
  margin: 0 0 10px;
  color: var(--text-secondary);
  font-size: 14px;
}

.guide-card ul {
  margin: 0;
  padding-left: 18px;
  color: var(--text-primary);
  font-size: 13.5px;
}

.guide-card li {
  margin-bottom: 6px;
}

.code-block {
  font-family: var(--font-mono);
  font-size: 12px;
  background: var(--bg-surface-secondary);
  border: 1px solid var(--border-hairline);
  border-radius: var(--radius-sm);
  padding: 10px 12px;
  white-space: pre-wrap;
  color: var(--text-primary);
  margin: 8px 0;
}

.compare-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 13.5px;
  margin-top: 8px;
}

.compare-table th, .compare-table td {
  text-align: left;
  padding: 10px 12px;
  border-bottom: 1px solid var(--border-hairline);
}

.compare-table th {
  color: var(--text-secondary);
  font-weight: 600;
  font-size: 12px;
  text-transform: uppercase;
  letter-spacing: 0.03em;
}

.takes-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(360px, 1fr));
  gap: 16px;
}

.empty-state {
  text-align: center;
  padding: 48px 24px;
  color: var(--text-secondary);
}

.hidden-tab {
  display: none !important;
}

.toggle-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding: 8px 0;
  font-size: 13.5px;
}

.range-wrap {
  display: flex;
  align-items: center;
  gap: 10px;
}

.range-wrap input[type="range"] {
  flex: 1;
  accent-color: var(--accent);
}

/* Focused two-step studio layout */
.studio-stack {
  max-width: 860px;
  margin: 0 auto;
  display: flex;
  flex-direction: column;
  gap: 18px;
}

.action-row {
  display: flex;
  align-items: center;
  gap: 10px;
  margin-top: 14px;
}

.action-row .btn-primary {
  flex: 1;
}

.drop-zone {
  position: relative;
  border-radius: var(--radius-md);
  transition: box-shadow 0.15s ease, border-color 0.15s ease;
}

.drop-zone.drag-over textarea {
  border-color: var(--accent);
  box-shadow: 0 0 0 3px var(--accent-soft);
}

.file-upload-btn {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 12.5px;
  font-weight: 500;
  color: var(--text-primary);
  background: var(--bg-surface);
  border: 1px solid var(--border-strong);
  border-radius: var(--radius-sm);
  padding: 5px 11px;
  cursor: pointer;
  transition: all 0.15s ease;
}

.file-upload-btn:hover {
  border-color: var(--accent);
  color: var(--accent);
}

.plan-section {
  padding: 12px 14px;
  border-radius: var(--radius-md);
  background: var(--bg-surface-secondary);
  border: 1px solid var(--border-hairline);
  margin-top: 12px;
}

.plan-section-label {
  font-size: 11.5px;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--text-secondary);
  margin: 0 0 6px;
}

.step-list {
  margin: 0;
  padding-left: 18px;
  font-size: 13.5px;
  color: var(--text-primary);
}

.step-list li {
  margin-bottom: 4px;
}

.override-drawer {
  margin-top: 14px;
  padding: 12px 14px;
  border-radius: var(--radius-md);
  border: 1px solid var(--border-hairline);
  background: var(--bg-surface-secondary);
}

.override-drawer summary {
  cursor: pointer;
  font-size: 13.5px;
  font-weight: 600;
  color: var(--text-primary);
  user-select: none;
}

.override-body {
  margin-top: 14px;
  padding-top: 14px;
  border-top: 1px solid var(--border-hairline);
}

.script-preview {
  max-height: 220px;
  overflow-y: auto;
  white-space: pre-wrap;
  font-size: 13.5px;
  line-height: 1.55;
  color: var(--text-primary);
  margin: 0;
}
"""

APPLE_JS = """
function switchTab(tabId) {
  document.querySelectorAll('[data-tab-panel]').forEach(el => {
    el.classList.toggle('hidden-tab', el.dataset.tabPanel !== tabId);
  });
  document.querySelectorAll('[data-tab-btn]').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.tabBtn === tabId);
  });
}

function openKeysModal() {
  const m = document.getElementById('keys-modal');
  if (m) m.classList.add('open');
}

function closeKeysModal() {
  const m = document.getElementById('keys-modal');
  if (m) m.classList.remove('open');
}

function toggleTheme() {
  const root = document.documentElement;
  const current = root.getAttribute('data-theme');
  const isDark = current === 'dark' || (!current && window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches);
  const next = isDark ? 'light' : 'dark';
  root.setAttribute('data-theme', next);
  localStorage.setItem('tts-theme', next);
}

(function initTheme() {
  const saved = localStorage.getItem('tts-theme');
  if (saved === 'light' || saved === 'dark') {
    document.documentElement.setAttribute('data-theme', saved);
  }
})();

function selectProvider(provider) {
  const input = document.getElementById('provider-input');
  if (input) input.value = provider;
  document.querySelectorAll('[data-provider-btn]').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.providerBtn === provider);
  });
  const refreshWrap = document.getElementById('refresh-openrouter-wrap');
  if (refreshWrap) {
    refreshWrap.style.display = provider === 'openrouter' ? 'inline-flex' : 'none';
  }
}

function setNarrationPrompt(text) {
  const el = document.getElementById('narration-prompt');
  if (!el) return;
  el.value = text;
  el.focus();
}

function updateSourceStats() {
  const el = document.getElementById('source-text');
  const badge = document.getElementById('source-stats');
  if (!el || !badge) return;
  const text = el.value.trim();
  const words = text ? text.split(/\\s+/).length : 0;
  badge.textContent = words + ' words · ' + el.value.length + ' chars';
}

function loadMarkdownFile(file) {
  if (!file) return;
  const reader = new FileReader();
  reader.onload = function(evt) {
    const el = document.getElementById('source-text');
    if (el && typeof evt.target.result === 'string') {
      el.value = evt.target.result;
      updateSourceStats();
      const badge = document.getElementById('loaded-file-badge');
      if (badge) {
        badge.textContent = 'Loaded ' + file.name;
        badge.style.display = 'inline-flex';
      }
    }
  };
  reader.readAsText(file);
}

function handleFileInput(input) {
  if (input && input.files && input.files[0]) {
    loadMarkdownFile(input.files[0]);
    input.value = '';
  }
}

function handleDropZoneDragOver(evt) {
  evt.preventDefault();
  const zone = document.getElementById('source-drop-zone');
  if (zone) zone.classList.add('drag-over');
}

function handleDropZoneDragLeave() {
  const zone = document.getElementById('source-drop-zone');
  if (zone) zone.classList.remove('drag-over');
}

function handleDropZoneDrop(evt) {
  evt.preventDefault();
  handleDropZoneDragLeave();
  const files = evt.dataTransfer && evt.dataTransfer.files;
  if (files && files[0]) {
    loadMarkdownFile(files[0]);
  }
}

function toggleMultiSpeakerFields(checked) {
  const single = document.getElementById('single-voice-wrap');
  const multi = document.getElementById('multi-speaker-wrap');
  if (single) single.style.display = checked ? 'none' : 'block';
  if (multi) multi.style.display = checked ? 'block' : 'none';
}

function updateSpeedLabel(val) {
  const lbl = document.getElementById('speed-val');
  if (lbl) lbl.textContent = parseFloat(val).toFixed(2) + '×';
}

document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') closeKeysModal();
});
"""
