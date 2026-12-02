/**
 * ASR.AI Interactive Web Simulator — Main UI Controller & Stage Orchestrator
 * Pure Vanilla ES Module | Zero External Dependencies | Offline-First | FA / EN
 */

import {
  AsrPipelineController,
  DEFAULT_PIPELINE_PARAMS,
} from './pipeline_controller.js';
import { Stage1WaveformViz } from './viz/stage1_waveform.js';
import { Stage2FiltersViz } from './viz/stage2_filters.js';
import { Stage3VadViz } from './viz/stage3_vad.js';
import { Stage4MfccViz } from './viz/stage4_mfcc.js';
import { Stage5HmmDecisionViz } from './viz/stage5_hmm_decision.js';

const LANG_STORAGE_KEY = 'asr_sim_lang';
const PERSIAN_DIGITS = ['۰', '۱', '۲', '۳', '۴', '۵', '۶', '۷', '۸', '۹'];
const PERSIAN_WORDS = ['صفر', 'یک', 'دو', 'سه', 'چهار', 'پنج', 'شش', 'هفت', 'هشت', 'نه'];
const ENGLISH_WORDS = ['Sefr', 'Yek', 'Do', 'Se', 'Chahar', 'Panj', 'Shesh', 'Haft', 'Hasht', 'Noh'];

const I18N = {
  fa: {
    docTitle: 'شبیه‌ساز تعاملی تشخیص ارقام گفتاری فارسی | GMM-HMM',
    dropTitle: 'فایل صوتی را اینجا رها کنید',
    dropSub: 'پشتیبانی از فرمت‌های WAV و MP3 — پردازش لحظه‌ای روی مرورگر',
    brandTitle: 'شبیه‌ساز تشخیص گفتار فارسی',
    brandSub: 'مسیر گام‌به‌گام تبدیل صوت به عدد با مدل GMM-HMM',
    sampleSelectLabel: 'انتخاب نمونه صوتی',
    loadingSamples: 'در حال بارگذاری نمونه‌ها...',
    btnUpload: 'بارگذاری صوت',
    btnRecord: 'ضبط میکروفون',
    btnRecordStop: 'توقف ضبط',
    btnPlay: 'پخش',
    btnPause: 'توقف',
    badgeLabel: 'تشخیص مدل',
    badgeTitle: 'مشاهده جزئیات امتیازدهی در مرحله ۵',
    badgeLoading: 'در حال آماده‌سازی...',
    step1: 'ورودی صوت',
    step2: 'فیلتر و حذف نویز',
    step3: 'تشخیص گفتار (VAD)',
    step4: 'بانک فیلتر مل و MFCC',
    step5: 'مدل GMM-HMM و تشخیص',
    s1Kicker: 'گام ۱ از ۵ — دریافت و یکسان‌سازی سیگنال',
    s1Title: 'ورودی صوت و استانداردسازی دامنه',
    s1Desc: 'سیگنال گفتار ابتدا به تک‌کاناله با نرخ نمونه‌برداری ۱۶ کیلوهرتز تبدیل می‌شود، آفست DC حذف می‌گردد و دامنه به بازه یکسان نرمال‌سازی می‌شود.',
    s1FsLabel: 'نرخ نمونه‌برداری',
    s1DurLabel: 'مدت صوت',
    s1SamplesLabel: 'تعداد نمونه‌ها',
    s1SourceLabel: 'منبع فعال',
    s1CardTitle: 'شکل‌موج استانداردشده در حوزه زمان',
    s1CardCaption: 'روی نمودار حرکت کنید تا زمان و دامنه دقیق را ببینید، یا برای جابه‌جایی خط پخش کلیک کنید.',
    s1FormulaNote: 'حذف آفست مستقیم (DC) و نرمال‌سازی قله دامنه به بازه <span class="ltr">[-1, +1]</span>:',
    s1DropText: 'می‌توانید یک فایل <strong>WAV</strong> یا <strong>MP3</strong> را به اینجا بکشید، از بالا نمونه آماده انتخاب کنید، یا با میکروفون یک رقم فارسی بگویید.',
    s1ChooseFile: 'انتخاب فایل صوتی',
    s2Kicker: 'گام ۲ از ۵ — تقویت فرکانس‌های بالا و کاهش نویز محیطی',
    s2Title: 'فیلتر پیش‌تاکید و حذف نویز طیفی',
    s2Desc: 'فیلتر پیش‌تاکید انرژی حروف بی‌واک و فرکانس‌های بالا را تقویت می‌کند؛ سپس تفریق طیفی (STFT) طیف نویز پس‌زمینه را تخمین زده و از سیگنال کم می‌کند.',
    resetDefaults: 'بازگردانی مقادیر پیش‌فرض',
    resetShort: 'پیش‌فرض',
    s2PreTitle: 'پاسخ فرکانسی فیلتر پیش‌تاکید',
    s2PreCap: 'تقویت شیب فرکانس‌های بالا بین ۰ تا ۸ کیلوهرتز',
    s2PreFormulaNote: 'معادله تفاضلی و بهره دامنه:',
    s2AlphaLabel: 'ضریب پیش‌تاکید (<span class="ltr">α</span>)',
    s2SpecTitle: 'طیف قبل و بعد از تفریق نویز',
    s2SpecCap: 'مقایسه طیف خام، کف نویز تخمینی و طیف تمیزشده',
    s2SpecFormulaNote: 'تفریق توان طیفی با کف محافظ:',
    s2OversubLabel: 'ضریب حذف نویز (<span class="ltr">β</span>)',
    s2FloorLabel: 'کف طیفی (<span class="ltr">γ</span>)',
    s3Kicker: 'گام ۳ از ۵ — جداسازی خودکار بخش گفتار از سکوت',
    s3Title: 'تشخیص فعالیت گفتار (VAD) و انتخاب جزیره غالب',
    s3Desc: 'با ترکیب انرژی کوتاه‌مدت، آستانه تطبیقی نسبت به نویز پس‌زمینه و نرخ عبور از صفر (ZCR) برای حفظ هم‌خوان‌های بی‌واک (مثل «س»، «ش»، «ف»)، دقیقاً بازه گفتار بریده می‌شود.',
    s3OrigLabel: 'مدت اولیه',
    s3TrimLabel: 'بازه گفتار بریده‌شده',
    s3RatioLabel: 'سهم گفتار',
    s3CardTitle: 'پوش انرژی (dB)، آستانه تطبیقی و کادر گفتار',
    s3CardCap: 'با تغییر اسلایدرهای زیر، جابه‌جایی زنده بازه گفتار و اثر آن بر تشخیص نهایی را ببینید.',
    s3FormulaNote: 'انرژی فریم و آستانه تطبیقی نسبت به نویز:',
    s3VadDbLabel: 'سقف آستانه تطبیقی (<span class="ltr">T<sub>max</sub></span>)',
    s3HangoverLabel: 'حاشیه امن ابتدا و انتها (Hangover)',
    s4Kicker: 'گام ۴ از ۵ — تبدیل سیگنال به بردار ویژگی ۳۹ بُعدی',
    s4Title: 'پنجره‌بندی ۲۵ میلی‌ثانیه، بانک فیلتر مل و نقشه MFCC',
    s4Desc: 'گفتار به فریم‌های هم‌پوشان ۲۵ میلی‌ثانیه با گام ۱۰ میلی‌ثانیه تقسیم می‌شود؛ ۲۶ فیلتر مثلثی مل (۱۲۰ تا ۷۲۰۰ هرتز) طیف را مطابق شنوایی انسان فشرده کرده و ۳۹ ویژگی نرمال‌شده استخراج می‌کنند.',
    s4FrameLabel: 'فریم فعال',
    s4TimeLabel: 'زمان پنجره',
    s4DimsLabel: 'ابعاد ویژگی',
    s4WinTitle: 'پنجره لغزان همینگ (۲۵ میلی‌ثانیه) روی گفتار',
    s4WinCap: 'ماوس را روی شکل‌موج یا اسلایدر بکشید تا طیف و بانک فیلتر ملِ همان لحظه به‌روزرسانی شود.',
    s4ScrubLabel: 'انتخاب لحظه (فریم):',
    s4MelTitle: 'بانک فیلتر مل (۲۶ کانال) و طیف فریم',
    s4MelCap: 'انرژی هر فیلتر مثلثی با تغییر فریم به‌صورت زنده روشن می‌شود.',
    s4MelFormulaNote: 'نگاشت فرکانس به مقیاس شنوایی مل:',
    s4MfccTitle: 'نقشه ویژگی‌های CMVN (MFCC + Δ + ΔΔ)',
    s4MfccCap: '۱۳ ضریب ایستا، ۱۳ مشتق اول (سرعت) و ۱۳ مشتق دوم (شتاب).',
    s4MfccFormulaNote: 'تبدیل کسینوسی گسسته و نرمال‌سازی CMVN:',
    s5Kicker: 'گام ۵ از ۵ — تطبیق زمانی با ۱۰ مدل مارکوف پنهان',
    s5Title: 'مدل ۷ حالته Bakis GMM-HMM و رقابت امتیاز ارقام',
    s5Desc: 'دنباله ویژگی‌ها هم‌زمان به ۱۰ مدل مجزا (ارقام ۰ تا ۹) داده می‌شود. هر مدل دارای ۷ حالت چپ‌به‌راست و مخلوط ۸ گاوسی (K=8) در هر حالت است؛ مدلی که بیشترین لگاریتم درست‌نمایی را کسب کند برنده است.',
    s5ReplayBtn: 'پخش دوباره انیمیشن رقابت',
    s5PredSub: 'روی هر حالت از گراف زیر کلیک کنید تا توزیع مخلوط ۸ گاوسی آن را ببینید، یا روی هر عدد کلیک کنید تا مدل همان عدد نمایش داده شود.',
    s5BestScoreLabel: 'بهترین امتیاز',
    s5MarginLabel: 'حاشیه اطمینان',
    s5InspectLabel: 'مدل در حال نمایش',
    s5HmmTitle: 'گراف ۷ حالته Bakis HMM و توزیع مخلوط گاوسی (<span class="ltr">K=8</span>)',
    s5HmmFormulaNote: 'احتمال انتشار مخلوط گاوسی در هر حالت:',
    s5ScoresTitle: 'رقابت امتیاز ۱۰ رقم (۰ تا ۹)',
    s5ScoresCap: 'تجمع فریم‌به‌فریم لگاریتم درست‌نمایی',
    s5ScoresFormulaNote: 'قانون تصمیم‌گیری بیشینه درست‌نمایی:',
    btnPrev: 'مرحله قبل',
    btnNext: 'مرحله بعد',
    framesUnit: 'فریم',
    statusInit: 'در حال بارگذاری مدل GMM-HMM و نمونه‌های صوتی...',
    statusInitErr: 'خطا در بارگذاری مدل یا نمونه‌ها. مطمئن شوید برنامه روی سرور محلی یا وب اجرا شده است.',
    statusSampleErr: 'خطا در بارگذاری نمونه صوتی انتخاب‌شده.',
    statusUploadLoading: (name) => `در حال پردازش فایل «${name}»...`,
    statusUploadErr: 'قالب فایل صوتی پشتیبانی نشد یا فایل نامعتبر است. لطفاً WAV یا MP3 انتخاب کنید.',
    statusMicUnsupported: 'مرورگر شما از دسترسی میکروفون پشتیبانی نمی‌کند.',
    statusMicEmpty: 'صدایی ضبط نشد. لطفاً دوباره تلاش کنید.',
    statusMicAnalyzing: 'در حال تحلیل صدای ضبط‌شده...',
    statusMicDecodeErr: 'رمزگشایی صدای ضبط‌شده با خطا مواجه شد.',
    statusMicRecording: 'در حال ضبط صدا... یک رقم فارسی (۰ تا ۹) بگویید و سپس توقف را بزنید.',
    statusMicDenied: 'دسترسی به میکروفون رد شد یا میکروفون یافت نشد.',
    micLabel: 'ضبط میکروفون',
    sampleCleanTag: 'نمونه تمیز',
    sampleNoisyTag: 'نمونه پرنویز',
    sourceClean: (d) => `نمونه آماده (${PERSIAN_DIGITS[d]})`,
    sourceNoisy: (d) => `نمونه پرنویز (${PERSIAN_DIGITS[d]})`,
    footerProgress: (step, label) => `مرحله ${PERSIAN_DIGITS[step]} از ۵ — ${label}`,
    predTitle: (d) => `عدد تشخیص‌داده‌شده: ${PERSIAN_WORDS[d]} (${PERSIAN_DIGITS[d]})`,
    inspectModel: (d) => `مدل ${PERSIAN_DIGITS[d]} (${PERSIAN_WORDS[d]})`,
  },
  en: {
    docTitle: 'Interactive Persian Spoken Digit Recognition Simulator | GMM-HMM',
    dropTitle: 'Drop your audio file here',
    dropSub: 'Supports WAV & MP3 — real-time processing directly in your browser',
    brandTitle: 'Persian Speech Recognition Studio',
    brandSub: 'Step-by-step GMM-HMM acoustic pipeline from sound to digit',
    sampleSelectLabel: 'Select built-in audio sample',
    loadingSamples: 'Loading samples...',
    btnUpload: 'Upload Audio',
    btnRecord: 'Record Mic',
    btnRecordStop: 'Stop Rec',
    btnPlay: 'Play',
    btnPause: 'Pause',
    badgeLabel: 'Prediction',
    badgeTitle: 'View full likelihood scores in Stage 5',
    badgeLoading: 'Initializing...',
    step1: 'Audio Input',
    step2: 'Filter & Denoise',
    step3: 'Speech VAD',
    step4: 'Mel & MFCC',
    step5: 'GMM-HMM & Decision',
    s1Kicker: 'Step 1 of 5 — Signal Conditioning & Standardization',
    s1Title: 'Audio Input & Amplitude Normalization',
    s1Desc: 'Incoming speech is converted to mono at 16 kHz, centered by removing DC offset, and peak-normalized to a consistent amplitude range.',
    s1FsLabel: 'Sample Rate',
    s1DurLabel: 'Duration',
    s1SamplesLabel: 'Samples',
    s1SourceLabel: 'Active Source',
    s1CardTitle: 'Standardized Time-Domain Waveform',
    s1CardCaption: 'Hover over the waveform to inspect time & amplitude, or click anywhere to move the playhead.',
    s1FormulaNote: 'DC offset removal and peak amplitude normalization to <span class="ltr">[-1, +1]</span>:',
    s1DropText: 'Drag & drop a <strong>WAV</strong> or <strong>MP3</strong> file here, pick a built-in sample above, or speak a Persian digit (0–9) into your mic.',
    s1ChooseFile: 'Choose Audio File',
    s2Kicker: 'Step 2 of 5 — High-Frequency Boost & Noise Attenuation',
    s2Title: 'Pre-Emphasis Filter & Spectral Subtraction',
    s2Desc: 'A first-order high-pass pre-emphasis filter boosts unvoiced consonants and upper formants; STFT spectral subtraction then estimates and attenuates background noise.',
    resetDefaults: 'Reset Defaults',
    resetShort: 'Reset',
    s2PreTitle: 'Pre-Emphasis Frequency Response',
    s2PreCap: 'High-frequency spectral tilt gain across 0 to 8 kHz',
    s2PreFormulaNote: 'Difference equation & magnitude gain:',
    s2AlphaLabel: 'Pre-Emphasis Coeff (<span class="ltr">α</span>)',
    s2SpecTitle: 'Before vs. After Spectral Subtraction',
    s2SpecCap: 'Raw spectrum, estimated noise floor, and denoised output',
    s2SpecFormulaNote: 'Power spectral subtraction with protective floor:',
    s2OversubLabel: 'Oversubtraction (<span class="ltr">β</span>)',
    s2FloorLabel: 'Spectral Floor (<span class="ltr">γ</span>)',
    s3Kicker: 'Step 3 of 5 — Automatic Speech Endpoint Detection',
    s3Title: 'Voice Activity Detection (VAD) & Dominant Island',
    s3Desc: 'Combines short-time energy, an adaptive noise threshold, and Zero-Crossing Rate (ZCR) to preserve soft unvoiced consonants while trimming leading/trailing silence.',
    s3OrigLabel: 'Original Length',
    s3TrimLabel: 'Trimmed Speech',
    s3RatioLabel: 'Speech Share',
    s3CardTitle: 'Energy Envelope (dB), Adaptive Threshold & Speech Span',
    s3CardCap: 'Drag the sliders below to watch the active speech bracket and final prediction update live.',
    s3FormulaNote: 'Frame energy and noise-adaptive threshold:',
    s3VadDbLabel: 'Adaptive Threshold Cap (<span class="ltr">T<sub>max</sub></span>)',
    s3HangoverLabel: 'Onset / Offset Margin (Hangover)',
    s4Kicker: 'Step 4 of 5 — 39-Dimensional Acoustic Feature Extraction',
    s4Title: '25 ms Hamming Window, Mel Filterbank & MFCC Map',
    s4Desc: 'Speech is framed into overlapping 25 ms windows (10 ms hop). 26 triangular Mel filters (120–7200 Hz) compress the spectrum perceptually into 39 CMVN features.',
    s4FrameLabel: 'Active Frame',
    s4TimeLabel: 'Window Time',
    s4DimsLabel: 'Feature Shape',
    s4WinTitle: 'Sliding 25 ms Hamming Window over Speech',
    s4WinCap: 'Scrub the waveform or slider to update the instantaneous spectrum and Mel filterbank at 60 FPS.',
    s4ScrubLabel: 'Select Frame:',
    s4MelTitle: '26-Channel Mel Filterbank & Frame Spectrum',
    s4MelCap: 'Each triangular filter activates in real time as you scrub across frames.',
    s4MelFormulaNote: 'Perceptual Hz-to-Mel frequency mapping:',
    s4MfccTitle: 'CMVN Feature Heatmap (MFCC + Δ + ΔΔ)',
    s4MfccCap: '13 static cepstra, 13 velocity (Δ), and 13 acceleration (ΔΔ) features.',
    s4MfccFormulaNote: 'Discrete Cosine Transform & per-utterance CMVN:',
    s5Kicker: 'Step 5 of 5 — Temporal Scoring Across 10 Hidden Markov Models',
    s5Title: '7-State Bakis GMM-HMM & 10-Digit Likelihood Race',
    s5Desc: 'The feature sequence is scored by 10 dedicated digit models (0–9). Each uses 7 left-to-right Bakis states with 8-component Gaussian Mixtures (K=8); highest log-likelihood wins.',
    s5ReplayBtn: 'Replay Score Race',
    s5PredSub: 'Click any HMM state node to inspect its K=8 Gaussian Mixture, or click any digit bar on the right to inspect that digit’s model.',
    s5BestScoreLabel: 'Top Score',
    s5MarginLabel: 'Confidence Margin',
    s5InspectLabel: 'Inspected Model',
    s5HmmTitle: '7-State Bakis HMM Graph & Gaussian Mixture (<span class="ltr">K=8</span>)',
    s5HmmFormulaNote: 'State emission probability via 8-component diagonal GMM:',
    s5ScoresTitle: '10-Digit Likelihood Race (0 – 9)',
    s5ScoresCap: 'Frame-by-frame cumulative log-likelihood',
    s5ScoresFormulaNote: 'Maximum-likelihood classification rule:',
    btnPrev: 'Previous',
    btnNext: 'Next',
    framesUnit: 'frames',
    statusInit: 'Loading GMM-HMM model and built-in audio samples...',
    statusInitErr: 'Failed to load model or samples. Make sure the app is served over HTTP.',
    statusSampleErr: 'Failed to load the selected audio sample.',
    statusUploadLoading: (name) => `Processing "${name}"...`,
    statusUploadErr: 'Unsupported or invalid audio file. Please choose a WAV or MP3 file.',
    statusMicUnsupported: 'Microphone access is not supported in this browser.',
    statusMicEmpty: 'No audio captured. Please try recording again.',
    statusMicAnalyzing: 'Analyzing recorded speech...',
    statusMicDecodeErr: 'Could not decode recorded audio.',
    statusMicRecording: 'Recording... Speak a Persian digit (0–9), then click Stop.',
    statusMicDenied: 'Microphone permission was denied or no microphone was found.',
    micLabel: 'Mic Recording',
    sampleCleanTag: 'Clean',
    sampleNoisyTag: 'Noisy',
    sourceClean: (d) => `Built-in (${d})`,
    sourceNoisy: (d) => `Noisy Sample (${d})`,
    footerProgress: (step, label) => `Stage ${step} of 5 — ${label}`,
    predTitle: (d) => `Recognized Digit: ${ENGLISH_WORDS[d]} (${d})`,
    inspectModel: (d) => `Model ${d} (${ENGLISH_WORDS[d]})`,
  },
};

function readSavedLang() {
  try {
    const saved = window.localStorage.getItem(LANG_STORAGE_KEY);
    if (saved === 'fa' || saved === 'en') return saved;
  } catch (_) {
    // Ignore storage restriction
  }
  return 'fa';
}

function saveLang(lang) {
  try {
    window.localStorage.setItem(LANG_STORAGE_KEY, lang);
  } catch (_) {
    // Ignore storage restriction
  }
}

function fmtSec(sec) {
  if (!Number.isFinite(sec)) return '—';
  return `${sec.toFixed(2)} s`;
}

function fmtMs(sec) {
  if (!Number.isFinite(sec)) return '0 ms';
  return `${Math.round(sec * 1000)} ms`;
}

class AsrSimulatorApp {
  constructor() {
    this.controller = new AsrPipelineController({
      modelUrl: 'assets/models/baseline_gmm_hmm.json',
    });

    this.lang = readSavedLang();
    this.manifest = null;
    this.activeStage = 1;
    this.maxVisitedStage = 1;
    this.currentSourceMeta = null;
    this.currentFrame = 0;
    this.selectedHmmState = null;
    this.resetFrameOnNextUpdate = true;

    // Audio playback state
    this.audioCtx = null;
    this.activeSourceNode = null;
    this.isPlaying = false;
    this.playStartCtxTime = 0;
    this.playOffsetSec = 0;
    this.playDurationSec = 0;
    this.playMode = 'raw';
    this.playRafId = null;

    // Microphone recording state
    this.isRecording = false;
    this.mediaRecorder = null;
    this.mediaStream = null;
    this.recordedChunks = [];
    this.recordStopTimer = null;

    // Throttled slider patch queue
    this.pendingParamPatch = null;
    this.paramRafId = null;

    this.viz = {};
    this.dom = this._queryDom();
  }

  _t() {
    return I18N[this.lang] || I18N.fa;
  }

  _stageLabels() {
    const t = this._t();
    return [t.step1, t.step2, t.step3, t.step4, t.step5];
  }

  _formatDigit(d) {
    return this.lang === 'fa' ? PERSIAN_DIGITS[d] : String(d);
  }

  _formatBadgeWord(d) {
    if (this.lang === 'fa') {
      return `${PERSIAN_WORDS[d]} (${PERSIAN_DIGITS[d]})`;
    }
    return `${ENGLISH_WORDS[d]} (${d})`;
  }

  _formatSampleOption(sample) {
    const d = sample.trueDigit;
    const t = this._t();
    if (this.lang === 'fa') {
      return sample.displayTitle || `${PERSIAN_DIGITS[d]} — ${PERSIAN_WORDS[d]}`;
    }
    const tag = sample.speakerType === 'noisy' ? t.sampleNoisyTag : t.sampleCleanTag;
    return `${d} — ${ENGLISH_WORDS[d]} (${tag})`;
  }

  _formatSourceLabel() {
    const t = this._t();
    const meta = this.currentSourceMeta;
    if (!meta) return '—';
    if (meta.kind === 'sample') {
      return meta.speakerType === 'noisy'
        ? t.sourceNoisy(meta.trueDigit)
        : t.sourceClean(meta.trueDigit);
    }
    if (meta.kind === 'mic') return t.micLabel;
    if (meta.kind === 'upload') return meta.shortName;
    return '—';
  }

  _queryDom() {
    return {
      // Topbar controls
      sampleSelect: document.getElementById('sample-select'),
      fileInput: document.getElementById('audio-file-input'),
      btnUpload: document.getElementById('btn-upload'),
      btnStage1Upload: document.getElementById('btn-stage1-upload'),
      btnRecord: document.getElementById('btn-record'),
      btnRecordLabel: document.getElementById('btn-record-label'),
      btnPlay: document.getElementById('btn-play'),
      btnPlayLabel: document.getElementById('btn-play-label'),
      iconPlay: document.getElementById('icon-play'),
      iconPause: document.getElementById('icon-pause'),
      langButtons: Array.from(document.querySelectorAll('#lang-switch .lang-btn')),
      resultBadge: document.getElementById('result-badge'),
      badgeDigit: document.getElementById('badge-digit'),
      badgeWord: document.getElementById('badge-word'),

      // Status banner
      statusBanner: document.getElementById('status-banner'),
      statusBannerText: document.getElementById('status-banner-text'),
      statusBannerClose: document.getElementById('status-banner-close'),

      // Stepper & footer
      stepButtons: Array.from(document.querySelectorAll('.step-btn')),
      stepNums: Array.from(document.querySelectorAll('.step-num[data-step-num]')),
      stageViews: Array.from(document.querySelectorAll('.stage-view')),
      btnPrevStep: document.getElementById('btn-prev-step'),
      btnNextStep: document.getElementById('btn-next-step'),
      footerProgress: document.getElementById('footer-progress'),

      // Stage 1
      s1Fs: document.getElementById('s1-fs'),
      s1Duration: document.getElementById('s1-duration'),
      s1Samples: document.getElementById('s1-samples'),
      s1Source: document.getElementById('s1-source'),
      stage1Dropzone: document.getElementById('stage1-dropzone'),

      // Stage 2 sliders
      sliderAlpha: document.getElementById('slider-alpha'),
      valAlpha: document.getElementById('val-alpha'),
      sliderOversub: document.getElementById('slider-oversub'),
      valOversub: document.getElementById('val-oversub'),
      sliderFloor: document.getElementById('slider-floor'),
      valFloor: document.getElementById('val-floor'),
      btnResetStage2: document.getElementById('btn-reset-stage2'),

      // Stage 3 telemetry & sliders
      s3OrigDur: document.getElementById('s3-orig-dur'),
      s3TrimDur: document.getElementById('s3-trim-dur'),
      s3Ratio: document.getElementById('s3-ratio'),
      sliderVadDb: document.getElementById('slider-vad-db'),
      valVadDb: document.getElementById('val-vad-db'),
      sliderHangover: document.getElementById('slider-hangover'),
      valHangover: document.getElementById('val-hangover'),
      btnResetStage3: document.getElementById('btn-reset-stage3'),

      // Stage 4 telemetry & scrubber
      s4FrameBadge: document.getElementById('s4-frame-badge'),
      s4TimeBadge: document.getElementById('s4-time-badge'),
      s4DimsBadge: document.getElementById('s4-dims-badge'),
      sliderFrame: document.getElementById('slider-frame'),
      valFrame: document.getElementById('val-frame'),

      // Stage 5 hero & controls
      s5PredDigit: document.getElementById('s5-pred-digit'),
      s5PredTitle: document.getElementById('s5-pred-title'),
      s5BestLl: document.getElementById('s5-best-ll'),
      s5Margin: document.getElementById('s5-margin'),
      s5InspectModel: document.getElementById('s5-inspect-model'),
      btnReplayHmm: document.getElementById('btn-replay-hmm'),
      stateChips: Array.from(document.querySelectorAll('#stage5-state-chips .state-chip')),
    };
  }

  async start() {
    this._mountVisualizers();
    this._bindEvents();
    this.setLang(this.lang, { persist: false });
    this.setActiveStage(1);

    this.controller.subscribe((result) => this._onPipelineUpdate(result));

    try {
      this._showStatus(this._t().statusInit);

      const [, manifestRes] = await Promise.all([
        this.controller.init(),
        fetch('assets/samples/samples_manifest.json'),
      ]);

      if (!manifestRes.ok) {
        throw new Error(`HTTP ${manifestRes.status} loading samples manifest`);
      }

      this.manifest = await manifestRes.json();
      this._populateSamples(this.manifest.samples || []);

      const initialSample = (this.manifest.samples || [])[0];
      if (initialSample) {
        await this.loadSampleById(initialSample.id);
      }

      this._hideStatus();
    } catch (err) {
      console.error('[ASR Simulator] Initialization error:', err);
      this._showStatus(this._t().statusInitErr, true);
    }

    // Expose clean programmatic hook for automated verification / debugging
    window.__ASR_SIM__ = {
      controller: this.controller,
      manifest: this.manifest,
      setActiveStage: (n) => this.setActiveStage(n),
      loadSampleById: (id) => this.loadSampleById(id),
      getResult: () => this.controller.getResult(),
      getActiveStage: () => this.activeStage,
      setLang: (lang) => this.setLang(lang),
      getLang: () => this.lang,
    };
  }

  setLang(nextLang, { persist = true } = {}) {
    const lang = nextLang === 'en' ? 'en' : 'fa';
    this.lang = lang;
    if (persist) saveLang(lang);

    const t = this._t();
    const d = this.dom;

    // 1. Document root direction & language
    document.documentElement.lang = lang;
    document.documentElement.dir = lang === 'fa' ? 'rtl' : 'ltr';
    document.title = t.docTitle;

    // 2. Toggle pill active state
    d.langButtons.forEach((btn) => {
      const active = btn.dataset.lang === lang;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', active ? 'true' : 'false');
    });

    // 3. Static text & HTML nodes
    document.querySelectorAll('[data-i18n]').forEach((el) => {
      const key = el.dataset.i18n;
      if (key && typeof t[key] === 'string') {
        el.textContent = t[key];
      }
    });
    document.querySelectorAll('[data-i18n-html]').forEach((el) => {
      const key = el.dataset.i18nHtml;
      if (key && typeof t[key] === 'string') {
        el.innerHTML = t[key];
      }
    });

    // 4. Stepper numbers
    d.stepNums.forEach((el) => {
      const n = Number(el.dataset.stepNum);
      el.textContent = lang === 'fa' ? PERSIAN_DIGITS[n] : String(n);
    });

    // 5. Dynamic buttons, badge tooltip, slider units, footer
    d.resultBadge.title = t.badgeTitle;
    d.btnRecordLabel.textContent = this.isRecording ? t.btnRecordStop : t.btnRecord;
    d.btnPlayLabel.textContent = this.isPlaying ? t.btnPause : t.btnPlay;
    d.valHangover.textContent = `${parseInt(d.sliderHangover.value, 10)} ${t.framesUnit}`;
    d.footerProgress.textContent = t.footerProgress(
      this.activeStage,
      this._stageLabels()[this.activeStage - 1]
    );

    // 6. Re-render sample dropdown options preserving current selection
    if (this.manifest && Array.isArray(this.manifest.samples)) {
      const currentVal = d.sampleSelect.value;
      this._populateSamples(this.manifest.samples);
      if (currentVal) d.sampleSelect.value = currentVal;
    }

    // 7. Re-render dynamic telemetry & prediction texts from current pipeline result
    d.s1Source.textContent = this._formatSourceLabel();
    const res = this.controller.getResult();
    if (res && res.stage5) {
      this._updatePredictionDom(res.stage5);
    } else {
      d.badgeWord.textContent = t.badgeLoading;
    }

    // 8. Notify all 5 Canvas visualizers (60 FPS live switch without resetting playhead/audio)
    for (let s = 1; s <= 5; s += 1) {
      const v = this.viz[s];
      if (v && typeof v.setLang === 'function') {
        v.setLang(lang);
      }
    }
  }

  _mountVisualizers() {
    this.viz = {
      1: new Stage1WaveformViz({
        canvas: '#canvas-stage1-waveform',
        lang: this.lang,
        onSeek: (progress01) => this._handleSeek(progress01, 'raw'),
      }),
      2: new Stage2FiltersViz({
        preEmphasisCanvas: '#canvas-stage2-preemph',
        spectralCanvas: '#canvas-stage2-spectral',
        lang: this.lang,
      }),
      3: new Stage3VadViz({
        canvas: '#canvas-stage3-vad',
        lang: this.lang,
        onSeek: (progress01) => this._handleSeek(progress01, 'raw'),
      }),
      4: new Stage4MfccViz({
        scrubberCanvas: '#canvas-stage4-window',
        melCanvas: '#canvas-stage4-mel',
        heatmapCanvas: '#canvas-stage4-mfcc',
        lang: this.lang,
        onFrameSelect: (frameIdx, totalFrames) => {
          this._syncStage4Frame(frameIdx, totalFrames, false);
        },
      }),
      5: new Stage5HmmDecisionViz({
        hmmCanvas: '#canvas-stage5-hmm',
        raceCanvas: '#canvas-stage5-scores',
        lang: this.lang,
        onStateSelect: (stateIdx) => {
          this._syncStage5StateChip(stateIdx);
        },
        onDigitSelect: (digitIdx) => {
          if (Number.isInteger(digitIdx) && digitIdx >= 0 && digitIdx <= 9) {
            this.controller.setInspectDigit(digitIdx);
          }
        },
      }),
    };
  }

  _bindEvents() {
    const d = this.dom;

    // Language toggle pill
    d.langButtons.forEach((btn) => {
      btn.addEventListener('click', () => {
        const lang = btn.dataset.lang;
        if (lang === 'fa' || lang === 'en') {
          this.setLang(lang);
        }
      });
    });

    // Stepper clicks
    d.stepButtons.forEach((btn) => {
      btn.addEventListener('click', () => {
        const step = Number(btn.dataset.step);
        if (step >= 1 && step <= 5) this.setActiveStage(step);
      });
    });

    d.btnPrevStep.addEventListener('click', () => {
      if (this.activeStage > 1) this.setActiveStage(this.activeStage - 1);
    });

    d.btnNextStep.addEventListener('click', () => {
      if (this.activeStage < 5) this.setActiveStage(this.activeStage + 1);
    });

    d.resultBadge.addEventListener('click', () => this.setActiveStage(5));
    d.statusBannerClose.addEventListener('click', () => this._hideStatus());

    // Sample selector
    d.sampleSelect.addEventListener('change', async () => {
      const id = d.sampleSelect.value;
      if (id) await this.loadSampleById(id);
    });

    // File upload buttons
    const openPicker = () => d.fileInput.click();
    d.btnUpload.addEventListener('click', openPicker);
    d.btnStage1Upload.addEventListener('click', openPicker);

    d.fileInput.addEventListener('change', async () => {
      const file = d.fileInput.files && d.fileInput.files[0];
      if (file) {
        await this._loadUploadedFile(file);
        d.fileInput.value = '';
      }
    });

    // Global drag & drop
    let dragDepth = 0;
    window.addEventListener('dragenter', (e) => {
      e.preventDefault();
      dragDepth += 1;
      document.body.classList.add('is-dragover');
    });
    window.addEventListener('dragover', (e) => {
      e.preventDefault();
    });
    window.addEventListener('dragleave', (e) => {
      e.preventDefault();
      dragDepth = Math.max(0, dragDepth - 1);
      if (dragDepth === 0) document.body.classList.remove('is-dragover');
    });
    window.addEventListener('drop', async (e) => {
      e.preventDefault();
      dragDepth = 0;
      document.body.classList.remove('is-dragover');
      const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (file) await this._loadUploadedFile(file);
    });

    // Microphone record
    d.btnRecord.addEventListener('click', () => this._toggleRecording());

    // Play / Pause
    d.btnPlay.addEventListener('click', () => this._togglePlayback());

    // Stage 2 sliders
    d.sliderAlpha.addEventListener('input', () => {
      const alpha = parseFloat(d.sliderAlpha.value);
      d.valAlpha.textContent = alpha.toFixed(2);
      this._queueParamUpdate({ alpha });
    });

    d.sliderOversub.addEventListener('input', () => {
      const oversub = parseFloat(d.sliderOversub.value);
      d.valOversub.textContent = oversub.toFixed(2);
      this._queueParamUpdate({ oversub, specsubEnabled: oversub > 0 });
    });

    d.sliderFloor.addEventListener('input', () => {
      const spectralFloor = parseFloat(d.sliderFloor.value);
      d.valFloor.textContent = spectralFloor.toFixed(2);
      this._queueParamUpdate({ spectralFloor });
    });

    d.btnResetStage2.addEventListener('click', () => {
      const alpha = DEFAULT_PIPELINE_PARAMS.alpha;
      const oversub = DEFAULT_PIPELINE_PARAMS.oversub;
      const spectralFloor = DEFAULT_PIPELINE_PARAMS.spectralFloor;
      d.sliderAlpha.value = String(alpha);
      d.valAlpha.textContent = alpha.toFixed(2);
      d.sliderOversub.value = String(oversub);
      d.valOversub.textContent = oversub.toFixed(2);
      d.sliderFloor.value = String(spectralFloor);
      d.valFloor.textContent = spectralFloor.toFixed(2);
      this.controller.updateParams({
        alpha,
        oversub,
        spectralFloor,
        specsubEnabled: true,
      });
    });

    // Stage 3 sliders
    d.sliderVadDb.addEventListener('input', () => {
      const maxVadDb = parseFloat(d.sliderVadDb.value);
      d.valVadDb.textContent = `${maxVadDb} dB`;
      this._queueParamUpdate({ maxVadDb });
    });

    d.sliderHangover.addEventListener('input', () => {
      const hangoverFrames = parseInt(d.sliderHangover.value, 10);
      d.valHangover.textContent = `${hangoverFrames} ${this._t().framesUnit}`;
      this._queueParamUpdate({ hangoverFrames });
    });

    d.btnResetStage3.addEventListener('click', () => {
      const maxVadDb = DEFAULT_PIPELINE_PARAMS.maxVadDb;
      const hangoverFrames = DEFAULT_PIPELINE_PARAMS.hangoverFrames;
      d.sliderVadDb.value = String(maxVadDb);
      d.valVadDb.textContent = `${maxVadDb} dB`;
      d.sliderHangover.value = String(hangoverFrames);
      d.valHangover.textContent = `${hangoverFrames} ${this._t().framesUnit}`;
      this.controller.updateParams({ maxVadDb, hangoverFrames });
    });

    // Stage 4 frame scrubber
    d.sliderFrame.addEventListener('input', () => {
      const frameIdx = parseInt(d.sliderFrame.value, 10);
      const res = this.controller.getResult();
      const total = res && res.stage4 ? res.stage4.numFrames : 0;
      this._syncStage4Frame(frameIdx, total, true);
    });

    // Stage 5 state chips (toggle pin/unpin) & replay
    d.stateChips.forEach((chip) => {
      chip.addEventListener('click', () => {
        const s = parseInt(chip.dataset.state, 10);
        const next = this.selectedHmmState === s ? null : s;
        this._syncStage5StateChip(next);
        if (this.viz[5] && typeof this.viz[5].setSelectedState === 'function') {
          this.viz[5].setSelectedState(next);
        }
      });
    });

    d.btnReplayHmm.addEventListener('click', () => {
      if (this.viz[5] && typeof this.viz[5].replay === 'function') {
        this.viz[5].replay();
      }
    });

    // Keyboard shortcuts (RTL/LTR-aware stage nav + Space to play)
    window.addEventListener('keydown', (e) => {
      const tag = e.target && e.target.tagName;
      if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;

      const isRtl = this.lang === 'fa';
      if (e.code === 'Space') {
        e.preventDefault();
        if (!d.btnPlay.disabled) this._togglePlayback();
      } else if (e.key === 'ArrowLeft') {
        const next = isRtl ? this.activeStage + 1 : this.activeStage - 1;
        if (next >= 1 && next <= 5) this.setActiveStage(next);
      } else if (e.key === 'ArrowRight') {
        const next = isRtl ? this.activeStage - 1 : this.activeStage + 1;
        if (next >= 1 && next <= 5) this.setActiveStage(next);
      }
    });
  }

  _populateSamples(samples) {
    const sel = this.dom.sampleSelect;
    sel.innerHTML = '';

    for (const sample of samples) {
      const opt = document.createElement('option');
      opt.value = sample.id;
      opt.textContent = this._formatSampleOption(sample);
      sel.appendChild(opt);
    }
  }

  async loadSampleById(sampleId) {
    if (!this.manifest || !this.manifest.samples) return null;
    const sample = this.manifest.samples.find((s) => s.id === sampleId);
    if (!sample) return null;

    this._stopPlayback();
    this.resetFrameOnNextUpdate = true;
    this.selectedHmmState = null;
    this._syncStage5StateChip(null);
    this.dom.sampleSelect.value = sample.id;
    this.currentSourceMeta = {
      kind: 'sample',
      trueDigit: sample.trueDigit,
      speakerType: sample.speakerType,
    };

    try {
      const res = await this.controller.loadAudioUrl(sample.path, {
        id: sample.id,
        label: sample.displayTitle,
      });
      this.controller.setInspectDigit(null);
      this._hideStatus();
      return res;
    } catch (err) {
      console.error('[ASR Simulator] Failed to load sample:', err);
      this._showStatus(this._t().statusSampleErr, true);
      return null;
    }
  }

  async _loadUploadedFile(file) {
    this._stopPlayback();
    this.resetFrameOnNextUpdate = true;
    this.selectedHmmState = null;
    this._syncStage5StateChip(null);
    const shortName = file.name.length > 22 ? `${file.name.slice(0, 19)}...` : file.name;
    this.currentSourceMeta = { kind: 'upload', shortName };

    try {
      this._showStatus(this._t().statusUploadLoading(file.name));
      await this.controller.loadAudioBlob(file, { label: file.name });
      this.controller.setInspectDigit(null);
      this._hideStatus();
    } catch (err) {
      console.error('[ASR Simulator] Upload decode failed:', err);
      this._showStatus(this._t().statusUploadErr, true);
    }
  }

  async _toggleRecording() {
    if (this.isRecording) {
      this._stopRecording();
      return;
    }

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      this._showStatus(this._t().statusMicUnsupported, true);
      return;
    }

    this._stopPlayback();

    try {
      this.mediaStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: false,
        },
      });

      this.recordedChunks = [];
      this.mediaRecorder = new MediaRecorder(this.mediaStream);

      this.mediaRecorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) this.recordedChunks.push(ev.data);
      };

      this.mediaRecorder.onstop = async () => {
        const mime = (this.mediaRecorder && this.mediaRecorder.mimeType) || 'audio/webm';
        const blob = new Blob(this.recordedChunks, { type: mime });
        this._cleanupRecorderStream();

        if (blob.size < 256) {
          this._showStatus(this._t().statusMicEmpty, true);
          return;
        }

        this.resetFrameOnNextUpdate = true;
        this.selectedHmmState = null;
        this._syncStage5StateChip(null);
        this.currentSourceMeta = { kind: 'mic' };
        try {
          this._showStatus(this._t().statusMicAnalyzing);
          await this.controller.loadAudioBlob(blob, { label: this._t().micLabel });
          this.controller.setInspectDigit(null);
          this._hideStatus();
        } catch (err) {
          console.error('[ASR Simulator] Recording decode error:', err);
          this._showStatus(this._t().statusMicDecodeErr, true);
        }
      };

      this.mediaRecorder.start();
      this.isRecording = true;
      this.dom.btnRecord.classList.add('is-recording');
      this.dom.btnRecord.setAttribute('aria-pressed', 'true');
      this.dom.btnRecordLabel.textContent = this._t().btnRecordStop;
      this._showStatus(this._t().statusMicRecording);

      // Auto-stop after 4.5 seconds for crisp single-digit utterances
      this.recordStopTimer = window.setTimeout(() => {
        if (this.isRecording) this._stopRecording();
      }, 4500);
    } catch (err) {
      console.error('[ASR Simulator] Mic access error:', err);
      this._cleanupRecorderStream();
      this._showStatus(this._t().statusMicDenied, true);
    }
  }

  _stopRecording() {
    if (this.recordStopTimer) {
      clearTimeout(this.recordStopTimer);
      this.recordStopTimer = null;
    }
    this.isRecording = false;
    this.dom.btnRecord.classList.remove('is-recording');
    this.dom.btnRecord.setAttribute('aria-pressed', 'false');
    this.dom.btnRecordLabel.textContent = this._t().btnRecord;

    if (this.mediaRecorder && this.mediaRecorder.state !== 'inactive') {
      this.mediaRecorder.stop();
    } else {
      this._cleanupRecorderStream();
    }
  }

  _cleanupRecorderStream() {
    if (this.mediaStream) {
      this.mediaStream.getTracks().forEach((t) => t.stop());
      this.mediaStream = null;
    }
  }

  _queueParamUpdate(patch) {
    this.pendingParamPatch = { ...(this.pendingParamPatch || {}), ...patch };
    if (this.paramRafId !== null) return;

    this.paramRafId = requestAnimationFrame(() => {
      this.paramRafId = null;
      const nextPatch = this.pendingParamPatch;
      this.pendingParamPatch = null;
      if (nextPatch) {
        this.controller.updateParams(nextPatch);
      }
    });
  }

  setActiveStage(stepNum) {
    const clamped = Math.max(1, Math.min(5, stepNum));
    if (this.isPlaying) {
      const nextMode = this._playbackModeForStage(clamped);
      if (nextMode !== this.playMode) this._stopPlayback();
    }

    this.activeStage = clamped;
    this.maxVisitedStage = Math.max(this.maxVisitedStage, clamped);

    this.dom.stepButtons.forEach((btn) => {
      const s = Number(btn.dataset.step);
      const active = s === clamped;
      btn.classList.toggle('is-active', active);
      btn.classList.toggle('is-completed', s < clamped);
      btn.setAttribute('aria-selected', active ? 'true' : 'false');
    });

    this.dom.stageViews.forEach((view) => {
      const active = view.id === `stage-${clamped}`;
      view.classList.toggle('is-active', active);
    });

    this.dom.btnPrevStep.disabled = clamped <= 1;
    this.dom.btnNextStep.disabled = clamped >= 5;
    this.dom.footerProgress.textContent = this._t().footerProgress(
      clamped,
      this._stageLabels()[clamped - 1]
    );

    // Pause hidden stage RAF loops and wake active stage
    for (let s = 1; s <= 5; s += 1) {
      const v = this.viz[s];
      if (v && typeof v.setActive === 'function') {
        v.setActive(s === clamped);
      }
    }
  }

  _updatePredictionDom(stage5) {
    const d = this.dom;
    const t = this._t();
    const predDigit = Number.isInteger(stage5.predDigit) ? stage5.predDigit : 0;
    const inspectDigit = Number.isInteger(stage5.selectedModelIndex)
      ? stage5.selectedModelIndex
      : predDigit;

    // Persistent Top Prediction Badge
    d.badgeDigit.textContent = this._formatDigit(predDigit);
    d.badgeWord.textContent = this._formatBadgeWord(predDigit);

    // Stage 5 Hero Card
    const bestScore = stage5.scores && Number.isFinite(stage5.scores[stage5.predIndex])
      ? stage5.scores[stage5.predIndex]
      : NaN;

    d.s5PredDigit.textContent = this._formatDigit(predDigit);
    d.s5PredTitle.textContent = t.predTitle(predDigit);
    d.s5BestLl.textContent = Number.isFinite(bestScore) ? bestScore.toFixed(1) : '—';
    d.s5Margin.textContent = Number.isFinite(stage5.confidence)
      ? `+${stage5.confidence.toFixed(1)}`
      : '—';
    d.s5InspectModel.textContent = t.inspectModel(inspectDigit);
  }

  _onPipelineUpdate(result) {
    if (!result) return;
    const d = this.dom;
    const { stage1, stage3, stage4, stage5 } = result;

    // Enable playback
    d.btnPlay.disabled = false;

    // Stage 1 telemetry
    if (stage1) {
      d.s1Fs.textContent = `${(stage1.sampleRate || 16000).toLocaleString('en-US')} Hz`;
      d.s1Duration.textContent = fmtSec(stage1.durationSec);
      d.s1Samples.textContent = (stage1.numSamples || 0).toLocaleString('en-US');
      d.s1Source.textContent = this._formatSourceLabel();
    }

    // Stage 3 telemetry
    if (stage3 && stage3.info) {
      const origSec = stage3.info.origDurationSec || 0;
      const trimSec = stage3.info.trimmedDurationSec || 0;
      const pct = origSec > 0 ? Math.round((trimSec / origSec) * 100) : 0;
      d.s3OrigDur.textContent = fmtSec(origSec);
      d.s3TrimDur.textContent = fmtSec(trimSec);
      d.s3Ratio.textContent = `${pct}%`;
    }

    // Stage 4 telemetry & scrubber
    if (stage4) {
      const T = stage4.numFrames || 0;
      d.sliderFrame.max = String(Math.max(0, T - 1));
      let nextFrame;
      if (this.resetFrameOnNextUpdate && T > 0) {
        nextFrame = Math.min(T - 1, Math.floor(T * 0.35));
        this.resetFrameOnNextUpdate = false;
      } else {
        nextFrame = Math.min(this.currentFrame, Math.max(0, T - 1));
      }
      this.currentFrame = nextFrame;
      d.sliderFrame.value = String(nextFrame);
      d.s4DimsBadge.textContent = `${stage4.featDim || 39} × ${T}`;
      this._updateStage4FrameReadout(nextFrame, T, stage4.frameTimesSec);
    }

    // Top Badge & Stage 5 Hero
    if (stage5) {
      this._updatePredictionDom(stage5);
    }

    // Broadcast to all 5 visualizers
    for (let s = 1; s <= 5; s += 1) {
      const v = this.viz[s];
      if (v && typeof v.update === 'function') {
        v.update(result);
      }
    }

    // Keep Stage 4 active frame & Stage 5 selected state consistent
    if (stage4 && stage4.numFrames > 0 && this.viz[4]) {
      this.viz[4].setFrame(this.currentFrame);
    }
    if (this.viz[5] && typeof this.viz[5].setSelectedState === 'function') {
      this.viz[5].setSelectedState(this.selectedHmmState);
    }
  }

  _syncStage4Frame(frameIdx, totalFrames, pushToViz) {
    const T = totalFrames || 0;
    const clamped = Math.max(0, Math.min(Math.max(0, T - 1), frameIdx));
    this.currentFrame = clamped;
    this.dom.sliderFrame.value = String(clamped);

    const res = this.controller.getResult();
    const times = res && res.stage4 ? res.stage4.frameTimesSec : null;
    this._updateStage4FrameReadout(clamped, T, times);

    if (pushToViz && this.viz[4] && typeof this.viz[4].setFrame === 'function') {
      this.viz[4].setFrame(clamped);
    }
  }

  _updateStage4FrameReadout(frameIdx, totalFrames, frameTimesSec) {
    const displayIdx = totalFrames > 0 ? frameIdx + 1 : 0;
    this.dom.valFrame.textContent = `t = ${displayIdx}`;
    this.dom.s4FrameBadge.textContent = `${displayIdx} / ${totalFrames}`;
    const sec = frameTimesSec && frameTimesSec[frameIdx] !== undefined
      ? frameTimesSec[frameIdx]
      : frameIdx * 0.01;
    this.dom.s4TimeBadge.textContent = fmtMs(sec);
  }

  _syncStage5StateChip(stateIdx) {
    const valid = Number.isInteger(stateIdx) && stateIdx >= 0 && stateIdx <= 6 ? stateIdx : null;
    this.selectedHmmState = valid;
    this.dom.stateChips.forEach((chip) => {
      const s = parseInt(chip.dataset.state, 10);
      chip.classList.toggle('is-active', valid !== null && s === valid);
    });
  }

  // =========================================================================
  // Audio Playback & 60 FPS Playhead Sync
  // =========================================================================
  _playbackModeForStage(stageNum) {
    if (stageNum === 2) return 'denoised';
    return 'raw';
  }

  _ensureAudioContext() {
    if (!this.audioCtx) {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      this.audioCtx = new Ctx();
    }
    if (this.audioCtx.state === 'suspended') {
      this.audioCtx.resume();
    }
    return this.audioCtx;
  }

  _togglePlayback() {
    if (this.isPlaying) {
      this._stopPlayback();
    } else {
      this._startPlayback(0, this._playbackModeForStage(this.activeStage));
    }
  }

  _handleSeek(progress01, mode) {
    const p = Math.max(0, Math.min(1, progress01));
    if (this.isPlaying) {
      this._startPlayback(p, mode);
    } else {
      const activeViz = this.viz[this.activeStage];
      if (activeViz && typeof activeViz.setPlayhead === 'function') {
        activeViz.setPlayhead(p, false);
      }
    }
  }

  _startPlayback(startProgress01 = 0, mode = 'raw') {
    this._stopPlayback(false);

    const ctx = this._ensureAudioContext();
    const audioBuffer = this.controller.createPlaybackBuffer(ctx, mode);
    if (!audioBuffer || audioBuffer.duration <= 0) return;

    const offsetSec = Math.max(0, Math.min(audioBuffer.duration * 0.99, startProgress01 * audioBuffer.duration));
    const source = ctx.createBufferSource();
    source.buffer = audioBuffer;
    source.connect(ctx.destination);

    this.activeSourceNode = source;
    this.playMode = mode;
    this.playDurationSec = audioBuffer.duration;
    this.playOffsetSec = offsetSec;
    this.playStartCtxTime = ctx.currentTime;
    this.isPlaying = true;
    this._updatePlayButtonUi(true);

    source.onended = () => {
      if (this.activeSourceNode === source) {
        this._stopPlayback(true);
      }
    };

    source.start(0, offsetSec);
    this._tickPlayhead();
  }

  _tickPlayhead() {
    if (!this.isPlaying || !this.audioCtx) return;

    const elapsed = (this.audioCtx.currentTime - this.playStartCtxTime) + this.playOffsetSec;
    const progress = this.playDurationSec > 0
      ? Math.max(0, Math.min(1, elapsed / this.playDurationSec))
      : 0;

    const activeViz = this.viz[this.activeStage];
    if (activeViz && typeof activeViz.setPlayhead === 'function') {
      activeViz.setPlayhead(progress, true);
    }

    // Keep Stage 4 slider & time badge in lockstep during playback
    if (this.activeStage === 4) {
      const res = this.controller.getResult();
      const T = res && res.stage4 ? res.stage4.numFrames : 0;
      if (T > 0) {
        const fullLen = (res.stage1 && res.stage1.numSamples) || 1;
        const s3 = res.stage3 || {};
        const startFrac = s3.startSample !== undefined ? s3.startSample / fullLen : 0;
        const endFrac = s3.endSample !== undefined ? s3.endSample / fullLen : 1;
        const span = Math.max(0.01, endFrac - startFrac);
        const localFrac = Math.max(0, Math.min(1, (progress - startFrac) / span));
        const frameIdx = Math.min(T - 1, Math.round(localFrac * (T - 1)));
        if (frameIdx !== this.currentFrame) {
          this._syncStage4Frame(frameIdx, T, false);
        }
      }
    }

    if (progress < 1) {
      this.playRafId = requestAnimationFrame(() => this._tickPlayhead());
    }
  }

  _stopPlayback(resetPlayhead = false) {
    if (this.playRafId !== null) {
      cancelAnimationFrame(this.playRafId);
      this.playRafId = null;
    }

    if (this.activeSourceNode) {
      try {
        this.activeSourceNode.onended = null;
        this.activeSourceNode.stop();
        this.activeSourceNode.disconnect();
      } catch (_) {
        // Already stopped
      }
      this.activeSourceNode = null;
    }

    this.isPlaying = false;
    this._updatePlayButtonUi(false);

    const activeViz = this.viz[this.activeStage];
    if (activeViz && typeof activeViz.setPlayhead === 'function') {
      activeViz.setPlayhead(resetPlayhead ? 0 : 0, false);
    }
  }

  _updatePlayButtonUi(playing) {
    const d = this.dom;
    const t = this._t();
    d.btnPlay.classList.toggle('is-playing', playing);
    d.iconPlay.classList.toggle('hidden', playing);
    d.iconPause.classList.toggle('hidden', !playing);
    d.btnPlayLabel.textContent = playing ? t.btnPause : t.btnPlay;
  }

  _showStatus(msg, isError = false) {
    this.dom.statusBannerText.textContent = msg;
    this.dom.statusBanner.classList.toggle('is-error', isError);
    this.dom.statusBanner.classList.remove('hidden');
  }

  _hideStatus() {
    this.dom.statusBanner.classList.add('hidden');
  }
}

document.addEventListener('DOMContentLoaded', () => {
  const app = new AsrSimulatorApp();
  app.start();
});
