/**
 * canvas_utils.js
 * Shared 60 FPS HTML5 Canvas infrastructure, HiDPI scaling, ResizeObserver,
 * exponential lerp interpolation, acoustic studio palette, and clean vector primitives.
 * Pure ES Module — zero external dependencies.
 */

export const PERSIAN_DIGITS = ['۰', '۱', '۲', '۳', '۴', '۵', '۶', '۷', '۸', '۹'];
export const PERSIAN_DIGIT_NAMES = [
  'صفر', 'یک', 'دو', 'سه', 'چهار', 'پنج', 'شش', 'هفت', 'هشت', 'نه'
];
export const ENGLISH_DIGITS = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9'];
export const ENGLISH_DIGIT_NAMES = [
  'Sefr', 'Yek', 'Do', 'Se', 'Chahar', 'Panj', 'Shesh', 'Haft', 'Hasht', 'Noh'
];

export function normalizeLang(lang) {
  return String(lang || '').toLowerCase() === 'en' ? 'en' : 'fa';
}

export function getDigitChar(digit, lang = 'fa') {
  const idx = Math.max(0, Math.min(9, Math.round(Number(digit) || 0)));
  return normalizeLang(lang) === 'en' ? ENGLISH_DIGITS[idx] : PERSIAN_DIGITS[idx];
}

export function getDigitName(digit, lang = 'fa') {
  const idx = Math.max(0, Math.min(9, Math.round(Number(digit) || 0)));
  return normalizeLang(lang) === 'en' ? ENGLISH_DIGIT_NAMES[idx] : PERSIAN_DIGIT_NAMES[idx];
}

export const DEFAULT_THEME = Object.freeze({
  bg: '#0B101B',
  bgGradTop: '#101829',
  bgGradBottom: '#0B101B',
  surface: '#121A2B',
  surfaceSoft: '#192338',
  border: '#26334D',
  grid: 'rgba(148, 163, 184, 0.09)',
  gridStrong: 'rgba(148, 163, 184, 0.20)',
  axis: 'rgba(148, 163, 184, 0.45)',
  text: '#F1F5F9',
  textMuted: '#94A3B8',
  textDim: '#64748B',
  cyan: '#38BDF8',
  cyanSoft: 'rgba(56, 189, 248, 0.18)',
  cyanGlow: 'rgba(56, 189, 248, 0.45)',
  emerald: '#34D399',
  emeraldSoft: 'rgba(52, 211, 153, 0.16)',
  emeraldGlow: 'rgba(52, 211, 153, 0.45)',
  amber: '#F59E0B',
  amberSoft: 'rgba(245, 158, 11, 0.16)',
  amberGlow: 'rgba(245, 158, 11, 0.42)',
  rose: '#F87171',
  roseSoft: 'rgba(248, 113, 113, 0.16)',
  roseGlow: 'rgba(248, 113, 113, 0.42)',
  violet: '#A78BFA',
  violetSoft: 'rgba(167, 139, 250, 0.16)',
  violetGlow: 'rgba(167, 139, 250, 0.42)',
  indigo: '#818CF8',
  tooltipBg: 'rgba(11, 16, 27, 0.95)',
  tooltipBorder: 'rgba(148, 163, 184, 0.28)',
  fontUi: "'Vazirmatn', 'Segoe UI', Tahoma, sans-serif",
  fontMono: "'JetBrains Mono', 'Cascadia Code', Consolas, ui-monospace, monospace"
});

/**
 * Reads optional CSS custom property overrides from :root while guaranteeing
 * complete dark-studio defaults.
 */
export function getTheme() {
  if (typeof window === 'undefined' || !document.documentElement) {
    return DEFAULT_THEME;
  }
  const styles = getComputedStyle(document.documentElement);
  const read = (varName, fallback) => {
    const val = styles.getPropertyValue(varName)?.trim();
    return val || fallback;
  };
  return {
    ...DEFAULT_THEME,
    bg: read('--bg-canvas', DEFAULT_THEME.bg),
    surface: read('--bg-surface', DEFAULT_THEME.surface),
    surfaceSoft: read('--bg-elevated', DEFAULT_THEME.surfaceSoft),
    text: read('--text-primary', DEFAULT_THEME.text),
    textMuted: read('--text-muted', DEFAULT_THEME.textMuted),
    cyan: read('--accent-cyan', DEFAULT_THEME.cyan),
    emerald: read('--accent-emerald', DEFAULT_THEME.emerald),
    amber: read('--accent-amber', DEFAULT_THEME.amber),
    rose: read('--accent-rose', DEFAULT_THEME.rose),
    violet: read('--accent-violet', DEFAULT_THEME.violet)
  };
}

export function toPersianDigits(input) {
  return String(input).replace(/[0-9]/g, (d) => PERSIAN_DIGITS[Number(d)]);
}

/**
 * Returns true if the string contains Arabic/Persian script characters.
 */
export function hasPersian(text) {
  return /[\u0600-\u06FF]/.test(String(text || ''));
}

/**
 * Wraps an LTR numeric/unit/symbol token with Unicode LRI..PDI isolates
 * so minus signs, units, and parentheses never flip inside Persian RTL strings.
 */
export function ltr(text) {
  return `\u2066${text}\u2069`;
}

export function clamp(v, min, max) {
  return v < min ? min : (v > max ? max : v);
}

export function lerp(a, b, t) {
  return a + (b - a) * t;
}

/**
 * Frame-rate independent exponential smoothing toward target.
 * speed ~ 8..18 gives crisp yet silky 60 FPS glides.
 */
export function expLerp(current, target, speed, dt) {
  if (!Number.isFinite(current)) return target;
  if (!Number.isFinite(target)) return current;
  const alpha = 1 - Math.exp(-speed * Math.min(Math.max(dt, 0.001), 0.05));
  const next = current + (target - current) * alpha;
  return Math.abs(target - next) < 1e-6 ? target : next;
}

/**
 * Smoothly interpolates a numeric Float32Array toward targetArr.
 * Returns the updated currentArr (reallocated only if length changed).
 */
export function lerpArray(currentArr, targetArr, speed, dt) {
  if (!targetArr || targetArr.length === 0) return currentArr;
  const n = targetArr.length;
  if (!currentArr || currentArr.length !== n) {
    const copy = new Float32Array(n);
    for (let i = 0; i < n; i++) copy[i] = Number.isFinite(targetArr[i]) ? targetArr[i] : 0;
    return copy;
  }
  const alpha = 1 - Math.exp(-speed * Math.min(Math.max(dt, 0.001), 0.05));
  for (let i = 0; i < n; i++) {
    const tgt = Number.isFinite(targetArr[i]) ? targetArr[i] : 0;
    currentArr[i] += (tgt - currentArr[i]) * alpha;
  }
  return currentArr;
}

export function formatNum(val, decimals = 2) {
  if (val === null || val === undefined || !Number.isFinite(val)) return '—';
  return Number(val).toFixed(decimals);
}

/**
 * Fast peak & RMS bucket downsampler for waveform rendering.
 */
export function downsampleMinMax(samples, numBuckets) {
  const n = samples ? samples.length : 0;
  const buckets = Math.max(1, Math.floor(numBuckets));
  const mins = new Float32Array(buckets);
  const maxs = new Float32Array(buckets);
  const rms = new Float32Array(buckets);
  if (n === 0) return { mins, maxs, rms };

  const step = n / buckets;
  for (let b = 0; b < buckets; b++) {
    const start = Math.floor(b * step);
    const end = Math.max(start + 1, Math.min(n, Math.floor((b + 1) * step)));
    let lo = Infinity;
    let hi = -Infinity;
    let sumSq = 0;
    for (let i = start; i < end; i++) {
      const v = samples[i];
      if (v < lo) lo = v;
      if (v > hi) hi = v;
      sumSq += v * v;
    }
    mins[b] = lo === Infinity ? 0 : lo;
    maxs[b] = hi === -Infinity ? 0 : hi;
    rms[b] = Math.sqrt(sumSq / Math.max(1, end - start));
  }
  return { mins, maxs, rms };
}

/**
 * Perceptual dark-studio diverging/acoustic colormap LUT (256 RGBA entries)
 * tailored for CMVN MFCC values mapped in [-2.8, +2.8].
 */
const HEATMAP_STOPS = [
  [0.00, 15, 23, 52],    // deep midnight navy (-3 std)
  [0.22, 30, 64, 138],   // studio indigo
  [0.42, 14, 116, 144],  // deep teal
  [0.50, 22, 32, 51],    // neutral slate zero-band
  [0.64, 16, 185, 129],  // emerald
  [0.82, 250, 204, 21],  // warm amber
  [1.00, 251, 113, 133]  // luminous coral (+3 std)
];

export const HEATMAP_LUT = (() => {
  const lut = new Uint8ClampedArray(256 * 4);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let s0 = HEATMAP_STOPS[0];
    let s1 = HEATMAP_STOPS[HEATMAP_STOPS.length - 1];
    for (let k = 0; k < HEATMAP_STOPS.length - 1; k++) {
      if (t >= HEATMAP_STOPS[k][0] && t <= HEATMAP_STOPS[k + 1][0]) {
        s0 = HEATMAP_STOPS[k];
        s1 = HEATMAP_STOPS[k + 1];
        break;
      }
    }
    const localT = s1[0] > s0[0] ? (t - s0[0]) / (s1[0] - s0[0]) : 0;
    lut[i * 4 + 0] = Math.round(lerp(s0[1], s1[1], localT));
    lut[i * 4 + 1] = Math.round(lerp(s0[2], s1[2], localT));
    lut[i * 4 + 2] = Math.round(lerp(s0[3], s1[3], localT));
    lut[i * 4 + 3] = 255;
  }
  return lut;
})();

/**
 * Generates an HSL-interpolated pleasant palette for the 26 triangular Mel filters.
 */
export function melFilterColor(idx, total = 26, alpha = 1) {
  const frac = total > 1 ? idx / (total - 1) : 0;
  // Sweep smoothly from cool cyan (195) -> emerald (160) -> amber (42) -> rose (348)
  const hue = (198 - frac * 175 + 360) % 360;
  return `hsla(${hue.toFixed(1)}, 82%, 62%, ${alpha})`;
}

/**
 * Resolves a canvas element from either a direct HTMLCanvasElement, a wrapper element,
 * or a CSS selector string.
 */
export function resolveCanvas(target) {
  if (!target) return null;
  if (typeof target === 'string') {
    const el = document.querySelector(target);
    return resolveCanvas(el);
  }
  if (target instanceof HTMLCanvasElement) return target;
  if (target instanceof HTMLElement) {
    let canvas = target.querySelector('canvas');
    if (!canvas) {
      canvas = document.createElement('canvas');
      canvas.style.width = '100%';
      canvas.style.height = '100%';
      canvas.style.display = 'block';
      target.appendChild(canvas);
    }
    return canvas;
  }
  return null;
}

/**
 * HiDPI Canvas host with ResizeObserver and normalized pointer tracking.
 */
export class CanvasHost {
  constructor(target, options = {}) {
    this.canvas = resolveCanvas(target);
    this.ctx = this.canvas ? this.canvas.getContext('2d', { alpha: false }) : null;
    this.width = 0;
    this.height = 0;
    this.dpr = 1;
    this.minHeight = options.minHeight || 120;
    this.onResize = options.onResize || null;
    this.onPointerDown = options.onPointerDown || null;
    this.onPointerMove = options.onPointerMove || null;
    this.onPointerUp = options.onPointerUp || null;
    this.onClick = options.onClick || null;

    this.pointer = {
      x: 0,
      y: 0,
      inside: false,
      down: false,
      dragging: false
    };

    this._ro = null;
    this._boundHandlers = {};

    if (this.canvas) {
      // Prevent <html dir="rtl"> from flipping LTR numbers/units inside Canvas2D
      this.canvas.setAttribute('dir', 'ltr');
      this._setupEvents();
      this._setupResize();
      this.resize();
    }
  }

  _setupResize() {
    if (typeof ResizeObserver !== 'undefined') {
      this._ro = new ResizeObserver(() => {
        this.resize();
      });
      this._ro.observe(this.canvas.parentElement || this.canvas);
    }
    this._boundHandlers.windowResize = () => this.resize();
    window.addEventListener('resize', this._boundHandlers.windowResize, { passive: true });
  }

  resize() {
    if (!this.canvas || !this.ctx) return false;
    const rect = this.canvas.getBoundingClientRect();
    const w = Math.floor(rect.width);
    const h = Math.floor(rect.height);
    if (w <= 0 || h <= 0) return false;

    const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
    if (w === this.width && h === this.height && dpr === this.dpr) {
      return false;
    }

    this.width = w;
    this.height = h;
    this.dpr = dpr;
    this.canvas.width = Math.round(w * dpr);
    this.canvas.height = Math.round(h * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.ctx.direction = 'ltr';
    if (this.onResize) this.onResize(w, h, dpr);
    return true;
  }

  _getCoords(evt) {
    const rect = this.canvas.getBoundingClientRect();
    return {
      x: evt.clientX - rect.left,
      y: evt.clientY - rect.top
    };
  }

  _setupEvents() {
    const c = this.canvas;
    this._boundHandlers.pointerMove = (e) => {
      const { x, y } = this._getCoords(e);
      this.pointer.x = x;
      this.pointer.y = y;
      this.pointer.inside = true;
      if (this.pointer.down) this.pointer.dragging = true;
      if (this.onPointerMove) this.onPointerMove(this.pointer, e);
    };
    this._boundHandlers.pointerEnter = (e) => {
      const { x, y } = this._getCoords(e);
      this.pointer.x = x;
      this.pointer.y = y;
      this.pointer.inside = true;
    };
    this._boundHandlers.pointerLeave = () => {
      this.pointer.inside = false;
      this.pointer.down = false;
      this.pointer.dragging = false;
    };
    this._boundHandlers.pointerDown = (e) => {
      const { x, y } = this._getCoords(e);
      this.pointer.x = x;
      this.pointer.y = y;
      this.pointer.inside = true;
      this.pointer.down = true;
      this.pointer.dragging = false;
      if (c.setPointerCapture) {
        try { c.setPointerCapture(e.pointerId); } catch (_) { /* ignore */ }
      }
      if (this.onPointerDown) this.onPointerDown(this.pointer, e);
    };
    this._boundHandlers.pointerUp = (e) => {
      const wasDragging = this.pointer.dragging;
      this.pointer.down = false;
      this.pointer.dragging = false;
      if (this.onPointerUp) this.onPointerUp(this.pointer, e);
      if (!wasDragging && this.onClick) this.onClick(this.pointer, e);
    };

    c.addEventListener('pointermove', this._boundHandlers.pointerMove);
    c.addEventListener('pointerenter', this._boundHandlers.pointerEnter);
    c.addEventListener('pointerleave', this._boundHandlers.pointerLeave);
    c.addEventListener('pointerdown', this._boundHandlers.pointerDown);
    c.addEventListener('pointerup', this._boundHandlers.pointerUp);
  }

  prepareFrame() {
    if (!this.canvas || !this.ctx) return false;
    if (this.width <= 0 || this.height <= 0) {
      this.resize();
    }
    if (this.width <= 0 || this.height <= 0) return false;
    this.ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    this.ctx.direction = 'ltr';
    return true;
  }

  destroy() {
    if (this._ro) {
      this._ro.disconnect();
      this._ro = null;
    }
    if (this._boundHandlers.windowResize) {
      window.removeEventListener('resize', this._boundHandlers.windowResize);
    }
    if (this.canvas) {
      this.canvas.removeEventListener('pointermove', this._boundHandlers.pointerMove);
      this.canvas.removeEventListener('pointerenter', this._boundHandlers.pointerEnter);
      this.canvas.removeEventListener('pointerleave', this._boundHandlers.pointerLeave);
      this.canvas.removeEventListener('pointerdown', this._boundHandlers.pointerDown);
      this.canvas.removeEventListener('pointerup', this._boundHandlers.pointerUp);
    }
  }
}

/**
 * Clean 60 FPS AnimationLoop manager with visibility pausing & safe dt clamping.
 */
export class AnimationLoop {
  constructor(renderFn) {
    this._renderFn = renderFn;
    this._rafId = null;
    this._lastTs = 0;
    this._active = true;
    this._destroyed = false;
    this._tick = this._tick.bind(this);
  }

  start() {
    if (this._destroyed || this._rafId !== null) return;
    this._lastTs = performance.now();
    this._rafId = requestAnimationFrame(this._tick);
  }

  stop() {
    if (this._rafId !== null) {
      cancelAnimationFrame(this._rafId);
      this._rafId = null;
    }
  }

  setActive(active) {
    this._active = Boolean(active);
    if (this._active && !this._destroyed) {
      this.start();
    } else {
      this.stop();
    }
  }

  _tick(now) {
    this._rafId = null;
    if (this._destroyed || !this._active) return;
    const dt = Math.min(Math.max((now - this._lastTs) / 1000, 0.001), 0.05);
    this._lastTs = now;
    try {
      this._renderFn(dt, now / 1000);
    } catch (err) {
      // Keep loop resilient while surfacing errors in dev console
      console.error('[VizLoop]', err);
    }
    if (this._active && !this._destroyed) {
      this._rafId = requestAnimationFrame(this._tick);
    }
  }

  destroy() {
    this._destroyed = true;
    this._active = false;
    this.stop();
  }
}

/* ============================================================================
 * Clean Studio Drawing Primitives
 * ========================================================================== */

export function fillStudioBackground(ctx, w, h, theme = DEFAULT_THEME) {
  const grad = ctx.createLinearGradient(0, 0, 0, h);
  grad.addColorStop(0, theme.bgGradTop || '#0F172A');
  grad.addColorStop(1, theme.bgGradBottom || '#090E1A');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, w, h);
}

export function drawRoundedRect(ctx, x, y, w, h, r = 8) {
  const radius = Math.min(r, Math.abs(w) / 2, Math.abs(h) / 2);
  ctx.beginPath();
  ctx.moveTo(x + radius, y);
  ctx.arcTo(x + w, y, x + w, y + h, radius);
  ctx.arcTo(x + w, y + h, x, y + h, radius);
  ctx.arcTo(x, y + h, x, y, radius);
  ctx.arcTo(x, y, x + w, y, radius);
  ctx.closePath();
}

export function drawGrid(ctx, rect, xCount, yCount, theme = DEFAULT_THEME) {
  const { x, y, w, h } = rect;
  ctx.save();
  ctx.lineWidth = 1;
  ctx.strokeStyle = theme.grid;

  if (yCount > 0) {
    for (let i = 0; i <= yCount; i++) {
      const py = Math.round(y + (h * i) / yCount) + 0.5;
      ctx.beginPath();
      ctx.moveTo(x, py);
      ctx.lineTo(x + w, py);
      ctx.stroke();
    }
  }
  if (xCount > 0) {
    for (let i = 0; i <= xCount; i++) {
      const px = Math.round(x + (w * i) / xCount) + 0.5;
      ctx.beginPath();
      ctx.moveTo(px, y);
      ctx.lineTo(px, y + h);
      ctx.stroke();
    }
  }

  // Subtle frame border
  ctx.strokeStyle = theme.border;
  ctx.strokeRect(Math.round(x) + 0.5, Math.round(y) + 0.5, Math.round(w), Math.round(h));
  ctx.restore();
}

/**
 * Draws crisp LTR numeric axis labels without clutter.
 * xTicks: [{ pos: 0..1, label: '0.5s' }]
 * yTicks: [{ pos: 0..1, label: '-20 dB' }] (pos=0 bottom, pos=1 top)
 */
export function drawAxes(ctx, rect, xTicks = [], yTicks = [], theme = DEFAULT_THEME) {
  const { x, y, w, h } = rect;
  ctx.save();
  ctx.direction = 'ltr';
  ctx.font = `11px ${theme.fontMono}`;
  ctx.fillStyle = theme.textMuted;

  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  for (const t of xTicks) {
    const px = x + clamp(t.pos, 0, 1) * w;
    if (t.pos <= 0.02) ctx.textAlign = 'left';
    else if (t.pos >= 0.98) ctx.textAlign = 'right';
    else ctx.textAlign = 'center';
    ctx.fillText(t.label, px, y + h + 7);
  }

  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (const t of yTicks) {
    const py = y + (1 - clamp(t.pos, 0, 1)) * h;
    ctx.fillText(t.label, x - 8, py);
  }
  ctx.restore();
}

/**
 * Draws a sleek pill badge inside the canvas.
 */
export function drawPill(ctx, x, y, text, opts = {}) {
  const theme = opts.theme || DEFAULT_THEME;
  const font = opts.font || `600 11px ${theme.fontUi}`;
  const padX = opts.padX ?? 9;
  const height = opts.height ?? 22;
  const align = opts.align || 'left';

  ctx.save();
  ctx.direction = opts.direction || (hasPersian(text) ? 'rtl' : 'ltr');
  ctx.font = font;
  const tw = ctx.measureText(text).width;
  const bw = tw + padX * 2;
  let bx = x;
  if (align === 'right') bx = x - bw;
  else if (align === 'center') bx = x - bw / 2;

  drawRoundedRect(ctx, bx, y, bw, height, height / 2);
  ctx.fillStyle = opts.bg || 'rgba(15, 23, 42, 0.85)';
  ctx.fill();
  ctx.lineWidth = 1;
  ctx.strokeStyle = opts.border || theme.border;
  ctx.stroke();

  ctx.fillStyle = opts.color || theme.text;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(text, bx + bw / 2, y + height / 2 + 0.5);
  ctx.restore();
  return { x: bx, y, w: bw, h: height };
}

/**
 * Draws a refined glassmorphic hover tooltip that stays strictly within canvas bounds.
 * rows: [{ label, value, color }]
 */
export function drawTooltip(ctx, canvasW, canvasH, anchorX, anchorY, title, rows = [], theme = DEFAULT_THEME) {
  ctx.save();
  const padX = 11;
  const padY = 9;
  const rowH = 18;
  const titleH = title ? 20 : 0;

  ctx.direction = hasPersian(title) ? 'rtl' : 'ltr';
  ctx.font = `600 11.5px ${theme.fontUi}`;
  let maxW = title ? ctx.measureText(title).width : 0;

  for (const row of rows) {
    ctx.direction = hasPersian(row.label) ? 'rtl' : 'ltr';
    ctx.font = `11px ${theme.fontUi}`;
    const lw = ctx.measureText(row.label || '').width;
    ctx.direction = hasPersian(row.value) ? 'rtl' : 'ltr';
    ctx.font = `600 11px ${theme.fontMono}`;
    const vw = ctx.measureText(row.value || '').width;
    const dotW = row.color ? 14 : 0;
    maxW = Math.max(maxW, dotW + lw + 18 + vw);
  }

  const boxW = Math.max(130, Math.ceil(maxW + padX * 2));
  const boxH = padY * 2 + titleH + rows.length * rowH;

  let bx = anchorX + 14;
  let by = anchorY - boxH - 12;
  if (bx + boxW > canvasW - 10) bx = anchorX - boxW - 14;
  if (bx < 10) bx = 10;
  if (by < 10) by = anchorY + 16;
  if (by + boxH > canvasH - 10) by = Math.max(10, canvasH - boxH - 10);

  ctx.shadowColor = 'rgba(0, 0, 0, 0.45)';
  ctx.shadowBlur = 14;
  ctx.shadowOffsetY = 4;
  drawRoundedRect(ctx, bx, by, boxW, boxH, 9);
  ctx.fillStyle = theme.tooltipBg;
  ctx.fill();
  ctx.shadowBlur = 0;
  ctx.shadowOffsetY = 0;
  ctx.lineWidth = 1;
  ctx.strokeStyle = theme.tooltipBorder;
  ctx.stroke();

  let curY = by + padY;
  if (title) {
    const titleIsRtl = hasPersian(title);
    ctx.direction = titleIsRtl ? 'rtl' : 'ltr';
    ctx.font = `600 11.5px ${theme.fontUi}`;
    ctx.fillStyle = theme.text;
    ctx.textAlign = titleIsRtl ? 'right' : 'left';
    ctx.textBaseline = 'top';
    ctx.fillText(title, titleIsRtl ? (bx + boxW - padX) : (bx + padX), curY);
    curY += titleH;
  }

  for (const row of rows) {
    const midY = curY + rowH / 2 - 1;
    let labelX = bx + padX;
    if (row.color) {
      ctx.beginPath();
      ctx.arc(labelX + 4, midY, 3.5, 0, Math.PI * 2);
      ctx.fillStyle = row.color;
      ctx.fill();
      labelX += 13;
    }
    ctx.direction = hasPersian(row.label) ? 'rtl' : 'ltr';
    ctx.font = `11px ${theme.fontUi}`;
    ctx.fillStyle = theme.textMuted;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText(row.label || '', labelX, midY);

    ctx.direction = hasPersian(row.value) ? 'rtl' : 'ltr';
    ctx.font = `600 11px ${theme.fontMono}`;
    ctx.fillStyle = theme.text;
    ctx.textAlign = 'right';
    ctx.fillText(row.value || '', bx + boxW - padX, midY);
    curY += rowH;
  }

  ctx.restore();
}

/**
 * Draws an empty/loading placeholder gently centered on the canvas.
 */
export function drawEmptyState(ctx, w, h, message, theme = DEFAULT_THEME) {
  fillStudioBackground(ctx, w, h, theme);
  ctx.save();
  ctx.direction = hasPersian(message) ? 'rtl' : 'ltr';
  ctx.font = `500 13px ${theme.fontUi}`;
  ctx.fillStyle = theme.textMuted;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(message, w / 2, h / 2);
  ctx.restore();
}
