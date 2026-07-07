#!/usr/bin/env python3
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#   H A N D S P E A K  —  Cyberpunk UI  v2.1  (FIXED)
#   Fixes applied:
#     1. Grammar correction — normalise to lowercase before matching,
#        output pretty-cased words so the transcript looks correct.
#     2. Auto-threshold — thr is now computed *before* it is used in the
#        vote gate; the computed value is also surfaced to the UI.
#     3. Analytics HGR — removed the dead placeholder _analytics_lbl;
#        _refresh_stats() now feeds live values to a proper live-stats
#        row in the dashboard, and the popup works for all metrics.
#     4. display_top3 / top3 race — top3 is no longer assigned from a
#        yet-to-be-computed new_top3 inside the lock block.
#     5. SettingsPage.update_analytics() removed (was dead code that
#        referenced a non-existent widget).
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import sys, time, math, json, datetime, threading
from collections import defaultdict, deque, Counter
from dataclasses import dataclass, field
from queue import Queue, Empty

import cv2
import numpy as np

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton,
    QFrame, QVBoxLayout, QHBoxLayout, QGridLayout, QStackedWidget,
    QCheckBox, QSlider, QComboBox, QGroupBox, QProgressBar,
    QSizePolicy, QShortcut, QScrollArea, QSplashScreen, QTextEdit,
    QListWidget, QDialog
)
from PyQt5.QtCore  import Qt, QThread, QTimer, QObject, pyqtSignal, pyqtSlot, QRectF, QUrl
from PyQt5.QtGui   import (
    QFont, QImage, QPixmap, QPainter, QPen, QColor,
    QBrush, QPainterPath, QKeySequence
)

from gtts import gTTS
from playsound import playsound
import tempfile

# ── Optional deps ─────────────────────────────────────────────────────────────
try:
    import mediapipe as mp
    mp_holistic = mp.solutions.holistic
    mp_draw     = mp.solutions.drawing_utils
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False

try:
    import tensorflow as tf
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

try:
    import pyttsx3
    TTS_AVAILABLE = True
except Exception:
    TTS_AVAILABLE = False

try:
    import pyperclip
    CLIPBOARD_AVAILABLE = True
except ImportError:
    CLIPBOARD_AVAILABLE = False

try:
    from googletrans import Translator
    _translator = Translator()
    TRANSLATE_AVAILABLE = True
except ImportError:
    TRANSLATE_AVAILABLE = False

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CONSTANTS / CONFIG
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

MODELS_DIR     = os.path.join(BASE, "models")
REPORTS_DIR    = os.path.join(BASE, "reports")
RECORDINGS_DIR = os.path.join(BASE, "recordings")
ANALYTICS_DIR  = os.path.join(BASE, "analytics")
SETTINGS_DIR   = os.path.join(BASE, "settings")

for _d in (MODELS_DIR, REPORTS_DIR, RECORDINGS_DIR, ANALYTICS_DIR, SETTINGS_DIR):
    os.makedirs(_d, exist_ok=True)

MODEL_PATH    = os.path.join(MODELS_DIR, "asl_personal_model_export.keras")
LABELS_PATH   = os.path.join(MODELS_DIR, "asl_personal_labels.npy")
NORM_PATH     = os.path.join(MODELS_DIR, "asl_personal_norm.npz")
SETTINGS_PATH = os.path.join(SETTINGS_DIR, "handspeak_settings.json")

LOG_DIR   = REPORTS_DIR
CLIPS_DIR = RECORDINGS_DIR

VIDEOS_DIR = os.path.join(BASE, "Assets", "sign_videos")

LANGUAGES = [
    ("en",    "English"),
    ("ms",    "Bahasa Melayu"),
    ("ta",    "தமிழ்"),
    ("ja",    "日本語"),
    ("ko",    "한국어"),
    ("hi",    "हिन्दी"),
    ("fr",    "Français"),
    ("zh-cn", "中文"),
]

PRESETS = [
    {"label": "PRECISE",  "vote_window": 10, "vote_min": 7, "lock": 30},
    {"label": "BALANCED", "vote_window":  6, "vote_min": 4, "lock": 20},
    {"label": "QUICK",    "vote_window":  4, "vote_min": 2, "lock": 12},
]

# ── Grammar rules — ALL KEYS must be lowercase tuples ────────────────────────
# FIX: keys were mixed-case in the original which never matched because
#      words in self._sentence were stored as model output (often uppercase).
#      _grammar() now normalises to lowercase before lookup, and the output
#      values here are stored in lowercase so _pretty_label() can capitalise
#      them consistently for display.
GRAMMAR_RULES = {
    # SOV → SVO
    ("i", "water", "want"):      ["i", "want", "water"],
    ("i", "food",  "want"):      ["i", "want", "food"],
    ("i", "home",  "go"):        ["i", "go",   "home"],
    ("i", "school","go"):        ["i", "go",   "to",  "school"],
    ("you","store","go"):        ["you","go",  "to",  "store"],
    # subject + adjective → subject + be + adjective
    ("me", "happy"):             ["i",  "am",  "happy"],
    ("me", "sad"):               ["i",  "am",  "sad"],
    ("me", "tired"):             ["i",  "am",  "tired"],
    ("i",  "hungry"):            ["i",  "am",  "hungry"],
    # question forms
    ("you","where"):             ["where","are","you"],
    ("what","your","name"):      ["what","is",  "your","name"],
    # common phrases
    ("today","weather","hot"):   ["the","weather","is","hot","today"],
    ("i","help","need"):         ["i",  "need",  "help"],
    ("please","help"):           ["please","help","me"],
    ("thank","you"):             ["thank","you"],
    ("i","love","you"):          ["i",   "love", "you"],
    ("good","morning"):          ["good","morning"],
    ("good","night"):            ["good","night"],
}

DEFAULTS = {
    "language_idx":       0,
    "tts_enabled":        True,
    "landmarks":          True,
    "sensitivity":        1,
    "threshold":          0.78,
    "auto_threshold":     False,
    "grammar_correct":    True,
    "show_analytics":     True,
    "stride":             1,
    "theme":              "cyberpunk",
    "detection_cooldown": 2.0,
    "tts_cooldown":       2.5,
}

TTS_AUTO_COOLDOWN_SEC         = 2.5
DETECTION_REPEAT_COOLDOWN_SEC = 2.0
SEQ_LEN                       = 30
KEYPOINT_DIM                  = 225
MIN_SEQUENCE_STD              = 0.002


def load_cfg():
    if os.path.exists(SETTINGS_PATH):
        try:
            content = open(SETTINGS_PATH, "r").read().strip()
            if not content:
                return DEFAULTS.copy()
            s = json.loads(content)
            for k, v in DEFAULTS.items():
                s.setdefault(k, v)
            return s
        except Exception as e:
            print("Settings load error:", e)
            return DEFAULTS.copy()
    return DEFAULTS.copy()


def save_cfg(cfg):
    json.dump(cfg, open(SETTINGS_PATH, "w"), indent=2)


def validate_model_bundle(model, labels, mu, sigma):
    errors = []
    if model is None:
        errors.append("model not loaded")
    if labels is None or len(labels) == 0:
        errors.append("labels missing")
    if mu is None or sigma is None:
        errors.append("normalization missing")
    else:
        if tuple(np.shape(mu)) != (KEYPOINT_DIM,):
            errors.append(f"mean shape {np.shape(mu)} != ({KEYPOINT_DIM},)")
        if tuple(np.shape(sigma)) != (KEYPOINT_DIM,):
            errors.append(f"std shape {np.shape(sigma)} != ({KEYPOINT_DIM},)")
    if model is not None:
        in_shape  = getattr(model, "input_shape",  None)
        out_shape = getattr(model, "output_shape", None)
        if in_shape is not None and tuple(in_shape[-2:]) != (SEQ_LEN, KEYPOINT_DIM):
            errors.append(f"model input {in_shape} != (None, {SEQ_LEN}, {KEYPOINT_DIM})")
        if labels is not None and out_shape is not None and out_shape[-1] != len(labels):
            errors.append(f"model classes {out_shape[-1]} != labels {len(labels)}")
    return errors


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# QSS STYLESHEET
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

QSS = """
* {
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 13px;
    color: #ddeeff;
    outline: none;
}
QMainWindow, QWidget#root { background: #05080f; }
QWidget { background: transparent; }

QScrollBar:vertical {
    background: #0d1525; width: 5px; border-radius: 2px;
}
QScrollBar::handle:vertical {
    background: #00aaff; border-radius: 2px; min-height: 20px;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }

QFrame#header {
    background: #080d18;
    border-bottom: 1px solid #00aaff;
}
QFrame#card {
    background: #0a1422;
    border: 1px solid #1a3a5c;
    border-radius: 10px;
}
QFrame#card_cyan {
    background: #0a1422;
    border: 1px solid #00aaff;
    border-radius: 10px;
}
QFrame#bottom_bar {
    background: #04080f;
    border-top: 1px solid #0e2035;
}

QLabel#app_title {
    font-size: 22px; font-weight: 700;
    letter-spacing: 5px; color: #00c8ff;
}
QLabel#app_sub {
    font-size: 10px; letter-spacing: 2px; color: #3a6080;
}
QLabel#section_lbl {
    font-size: 9px; letter-spacing: 2px; color: #2a5070; font-weight: 600;
}
QLabel#detected_word {
    font-size: 26px; font-weight: 700;
    letter-spacing: 2px; color: #00c8ff;
    font-family: "Consolas", monospace;
}
QLabel#badge_cyan {
    font-size: 9px; letter-spacing: 2px; color: #00c8ff;
    background: rgba(0,170,255,0.10);
    border: 1px solid #00aaff; border-radius: 4px; padding: 2px 8px;
}
QLabel#badge_mag {
    font-size: 9px; letter-spacing: 2px; color: #ff44cc;
    background: rgba(255,68,204,0.10);
    border: 1px solid #cc00cc; border-radius: 4px; padding: 2px 8px;
}
QLabel#stat_val {
    font-size: 24px; font-weight: 700; color: #00c8ff;
    font-family: "Consolas", monospace;
}
QLabel#stat_lbl  { font-size: 10px; letter-spacing: 1px; color: #2a5070; }
QLabel#fps_lbl   { font-size: 10px; color: #00ff88; font-family: "Consolas", monospace; }
QLabel#notif_lbl {
    font-size: 11px; letter-spacing: 1px; color: #00c8ff;
    background: rgba(0,170,255,0.08);
    border: 1px solid #00aaff; border-radius: 6px; padding: 3px 14px;
}
QLabel#shortcut_bar { font-size: 10px; color: #1e3a50; font-family: "Consolas", monospace; }
QLabel#rec_lbl      { font-size: 11px; color: #ff3355; font-family: "Consolas", monospace; }

/* ── live stats bar ── */
QLabel#live_stat_key   { font-size: 9px;  letter-spacing: 2px; color: #2a5070; font-weight:600; }
QLabel#live_stat_val   { font-size: 13px; font-weight: 700;    color: #00c8ff;
                         font-family: "Consolas", monospace; }
QLabel#live_stat_green { font-size: 13px; font-weight: 700;    color: #00ff88;
                         font-family: "Consolas", monospace; }
QLabel#live_stat_amber { font-size: 13px; font-weight: 700;    color: #ffaa00;
                         font-family: "Consolas", monospace; }
QLabel#auto_thr_badge  {
    font-size: 9px; letter-spacing: 2px;
    color: #ffaa00;
    background: rgba(255,170,0,0.12);
    border: 1px solid #ffaa00; border-radius: 4px; padding: 2px 8px;
}

QPushButton {
    background: rgba(0,170,255,0.07);
    border: 1px solid #1a4060;
    border-radius: 6px; color: #5abadd;
    font-size: 11px; font-weight: 600; letter-spacing: 1px;
    padding: 5px 16px;
}
QPushButton:hover   { background: rgba(0,170,255,0.18); border-color: #00c8ff; color: #00c8ff; }
QPushButton:pressed { background: rgba(0,170,255,0.30); }
QPushButton#btn_start {
    background: rgba(0,170,255,0.15);
    border: 1px solid #00c8ff; border-radius: 8px;
    color: #40dfff; font-size: 13px; font-weight: 700;
    letter-spacing: 3px; padding: 9px 30px;
}
QPushButton#btn_start:hover { background: rgba(0,200,255,0.28); color: #ffffff; }
QPushButton#preset_btn {
    border-radius: 6px; font-size: 10px;
    letter-spacing: 1.5px; padding: 5px 0px;
}
QPushButton#preset_on {
    background: rgba(0,170,255,0.22);
    border: 1px solid #00c8ff; color: #00c8ff;
    border-radius: 6px; font-size: 10px;
    letter-spacing: 1.5px; padding: 5px 0px;
}
QPushButton#theme_btn { border-radius: 5px; font-size: 9px; letter-spacing: 1px; padding: 4px 6px; }
QPushButton#theme_on  {
    background: rgba(0,170,255,0.20); border: 1px solid #00c8ff;
    color: #40dfff; border-radius: 5px; font-size: 9px;
    letter-spacing: 1px; padding: 4px 6px;
}

QCheckBox { spacing: 10px; color: #7aa0c8; font-size: 12px; }
QCheckBox::indicator {
    width: 40px; height: 21px; border-radius: 10px;
    background: #0d1525; border: 1px solid #1a3a5c;
}
QCheckBox::indicator:checked { background: #006688; border-color: #00c8ff; }
QCheckBox:hover { color: #ddeeff; }

QSlider::groove:horizontal {
    height: 4px; background: #0d1525;
    border-radius: 2px; border: 1px solid #1a3a5c;
}
QSlider::handle:horizontal {
    width: 15px; height: 15px; background: #00c8ff;
    border-radius: 7px; margin: -5px 0; border: 2px solid #05080f;
}
QSlider::sub-page:horizontal { background: #006688; border-radius: 2px; }

QComboBox {
    background: qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 #101c30,stop:1 #09111d);
    border: 1px solid #00aaff; border-radius: 10px;
    padding: 8px 14px; color: #ddeeff; font-size: 12px; font-weight: 600; min-height: 20px;
}
QComboBox:hover  { border: 1px solid #00d5ff; background: #102038; }
QComboBox:focus  { border: 1px solid #00ffff; }
QComboBox::drop-down { border: none; width: 30px; }
QComboBox::down-arrow {
    image: none; border-left: 2px solid #00c8ff; border-bottom: 2px solid #00c8ff;
    width: 8px; height: 8px; margin-right: 12px;
}
QComboBox QAbstractItemView {
    background: #0b1422; border: 1px solid #00aaff;
    selection-background-color: rgba(0,200,255,0.25);
    color: #ddeeff; border-radius: 8px; padding: 6px; outline: 0;
}

QGroupBox {
    border: 1px solid #1a3a5c; border-radius: 8px;
    margin-top: 10px; font-size: 9px;
    font-weight: 600; letter-spacing: 2px; color: #2a5070;
}
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; }

QProgressBar {
    background: #0a1422; border: 1px solid #1a3a5c;
    border-radius: 4px; height: 22px;
    text-align: left; padding-left: 6px;
    font-size: 11px; letter-spacing: 0px; color: #7aa0c8;
}
QProgressBar::chunk { background: rgba(0,150,210,0.45); border-radius: 3px; }
QProgressBar#pred_top { border-color: #00aaff; color: #40dfff; font-weight: 700; font-size: 11px; }
QProgressBar#pred_top::chunk { background: rgba(0,170,255,0.50); border-radius: 3px; }

QToolTip {
    background: #0d1a2e; border: 1px solid #00aaff;
    color: #ddeeff; border-radius: 4px; padding: 4px 8px;
}
"""

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# BACKEND — model + mediapipe pipeline
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@dataclass
class FrameResult:
    detected_word:   str   = ""
    confidence:      float = 0.0
    top3:            list  = field(default_factory=list)
    hand_present:    bool  = False
    hand_ids:        list  = field(default_factory=list)
    sequence_fill:   float = 0.0
    lock_active:     bool  = False
    lock_frac:       float = 0.0
    cooldown_active: bool  = False
    cooldown_frac:   float = 0.0
    annotated_frame: object = field(default=None, repr=False)
    fps:             float = 0.0
    word_fired:      bool  = False
    # FIX: surface the live auto-threshold so the UI can display it
    live_threshold:  float = 0.0


class Smoother:
    def __init__(self): self._lh = self._rh = self._pose = None
    def reset(self):    self._lh = self._rh = self._pose = None

    def _ema(self, prev, curr):
        if prev is None:
            return curr.copy()
        return 0.3 * curr + 0.7 * prev

    def process(self, results):
        if results.left_hand_landmarks:
            r  = np.array([[p.x,p.y,p.z] for p in results.left_hand_landmarks.landmark], np.float32).flatten()
            lh = self._ema(self._lh, r); self._lh = lh.copy()
        else:
            lh = np.zeros(63, np.float32); self._lh = None
        if results.right_hand_landmarks:
            r  = np.array([[p.x,p.y,p.z] for p in results.right_hand_landmarks.landmark], np.float32).flatten()
            rh = self._ema(self._rh, r); self._rh = rh.copy()
        else:
            rh = np.zeros(63, np.float32); self._rh = None
        if results.pose_landmarks:
            r    = np.array([[p.x,p.y,p.z] for p in results.pose_landmarks.landmark], np.float32).flatten()
            pose = self._ema(self._pose, r); self._pose = pose.copy()
        else:
            pose = np.zeros(99, np.float32); self._pose = None
        return np.concatenate([lh, rh, pose])


class PredictionWorker(QObject):
    frame_ready = pyqtSignal(object)    # FrameResult
    word_fired  = pyqtSignal(str, float)

    def __init__(self, cfg, labels, mu, sigma, model):
        super().__init__()
        self.cfg    = cfg
        self.labels = labels
        self.mu     = mu
        self.sigma  = sigma
        self.model  = model
        self._run   = False

    def run(self):
        if not MEDIAPIPE_AVAILABLE or self.model is None or self.mu is None or self.sigma is None:
            self._run_stub()
            return

        holistic = mp_holistic.Holistic(
            min_detection_confidence=0.5, min_tracking_confidence=0.5,
            model_complexity=1, smooth_landmarks=True, smooth_segmentation=False
        )
        smoother  = Smoother()
        sequence  = deque(maxlen=SEQ_LEN)
        vote_pool = deque(maxlen=self.cfg.get("vote_window", 10))
        lock_fr   = 0
        last_word = ""
        dup_cd    = 0
        DUP_DELAY = 30
        display_word  = ""
        display_top3  = [("—", 0.0), ("—", 0.0), ("—", 0.0)]

        last_fire_times = {}
        cooldown_word   = ""
        cooldown_until  = 0.0
        hand_was        = False
        conf_smooth     = 0.0
        conf_hist       = deque(maxlen=25)
        frame_idx       = 0
        t_prev          = time.time()
        fps_q           = deque(maxlen=30)

        q_in  = Queue(maxsize=2)
        q_out = Queue(maxsize=2)

        def _predictor():
            while self._run:
                try:
                    seq = q_in.get(timeout=0.05)
                except Empty:
                    continue
                n = (seq - self.mu) / self.sigma
                p = self.model.predict(np.expand_dims(n, 0), verbose=0)[0]
                while not q_out.empty():
                    try: q_out.get_nowait()
                    except Empty: break
                q_out.put(p)

        self._run = True
        pred_t = threading.Thread(target=_predictor, daemon=True)
        pred_t.start()

        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_BUFFERSIZE,    1)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  720)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
        cap.set(cv2.CAP_PROP_FPS,           30)

        while self._run and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.01)
                continue
            frame_idx += 1

            t_now = time.time()
            fps_q.append(t_now - t_prev); t_prev = t_now
            fps = len(fps_q) / max(sum(fps_q), 1e-6)

            frame   = cv2.flip(frame, 1)
            rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = holistic.process(rgb)
            rgb.flags.writeable = True

            hand_now = bool(results.left_hand_landmarks or results.right_hand_landmarks)
            hand_ids = (["L"] if results.left_hand_landmarks else []) + \
                       (["R"] if results.right_hand_landmarks else [])

            annotated = self._draw_landmarks(frame.copy(), results)

            if hand_was and not hand_now:
                sequence.clear(); vote_pool.clear(); smoother.reset()
                while not q_out.empty():
                    try: q_out.get_nowait()
                    except Empty: break
            hand_was = hand_now

            # ── FIX 1: compute threshold FIRST, before it is used ────────────
            thr    = self.cfg.get("threshold", 0.62)
            if self.cfg.get("auto_threshold") and len(conf_hist) > 6:
                thr = max(0.45, min(0.85,
                    float(np.median(list(conf_hist))) * 0.88))

            preset   = PRESETS[self.cfg.get("sensitivity", 1)]
            VOTE_WIN = preset["vote_window"]
            VOTE_MIN = preset["vote_min"]
            LOCK_FR  = preset["lock"]

            res        = None
            word_fired = False

            if hand_now:
                kp = smoother.process(results)
                sequence.append(kp)

                stride = max(1, self.cfg.get("stride", 1))
                if len(sequence) == SEQ_LEN and frame_idx % stride == 0:
                    arr = np.array(sequence, np.float32)
                    if np.std(arr) >= MIN_SEQUENCE_STD and not q_in.full():
                        q_in.put_nowait(arr)

                try:
                    res = q_out.get_nowait()
                except Empty:
                    pass

                if res is not None:
                    pi = int(np.argmax(res))
                    cf = float(res[pi])
                    conf_hist.append(cf)
                    conf_smooth += (cf - conf_smooth) * 0.30

                    if cf > thr:
                        vote_pool.append((pi, cf))
                        if len(vote_pool) >= VOTE_MIN:
                            wv = {}
                            for v, cv in vote_pool:
                                wv[v] = wv.get(v, 0) + cv
                            best = max(wv, key=wv.get)
                            if wv[best] >= VOTE_MIN * thr:
                                word     = str(self.labels[best])
                                now      = time.time()
                                cooldown_sec = float(self.cfg.get(
                                    "detection_cooldown",
                                    DETECTION_REPEAT_COOLDOWN_SEC))
                                repeat_ready = (
                                    now - last_fire_times.get(word, 0.0)
                                    >= cooldown_sec)

                                if lock_fr == 0 and (word != last_word or repeat_ready):
                                    # ── FIX 2: build new_top3 HERE before
                                    #    assigning it to display_top3 ─────────
                                    new_top3 = [
                                        (str(self.labels[idx]).upper(), float(res[idx]))
                                        for idx in np.argsort(res)[-3:][::-1]
                                    ]
                                    lock_fr      = LOCK_FR
                                    last_word    = word
                                    display_word = word
                                    display_top3 = new_top3   # safe: new_top3 exists
                                    dup_cd       = DUP_DELAY
                                    last_fire_times[word] = now
                                    cooldown_word  = ""
                                    cooldown_until = 0.0
                                    word_fired     = True
                                    vote_pool.clear()
                                    self.word_fired.emit(word, cf)
                                elif lock_fr == 0 and word == last_word:
                                    cooldown_word  = word
                                    cooldown_until = (
                                        last_fire_times.get(word, now) + cooldown_sec)
                    else:
                        vote_pool.clear()

            else:
                conf_smooth *= 0.88
                res = None

            if lock_fr > 0: lock_fr -= 1
            if dup_cd  > 0: dup_cd  -= 1

            # ── FIX 3: update display_top3 when a fresh prediction arrives ──
            if res is not None:
                display_top3 = [
                    (str(self.labels[idx]).upper(), float(res[idx]))
                    for idx in np.argsort(res)[-3:][::-1]
                ]

            fr = FrameResult(
                detected_word   = display_word,
                confidence      = conf_smooth,
                top3            = list(display_top3),
                hand_present    = hand_now,
                hand_ids        = hand_ids,
                sequence_fill   = len(sequence) / SEQ_LEN,
                lock_active     = lock_fr > 0,
                lock_frac       = lock_fr / LOCK_FR if lock_fr > 0 else 0.0,
                cooldown_active = bool(cooldown_word and time.time() < cooldown_until),
                cooldown_frac   = max(0.0, min(1.0,
                    (cooldown_until - time.time()) /
                    max(0.1, float(self.cfg.get("detection_cooldown",
                                               DETECTION_REPEAT_COOLDOWN_SEC))))),
                annotated_frame = annotated,
                fps             = fps,
                word_fired      = word_fired,
                live_threshold  = thr,          # surface live threshold
            )
            self.frame_ready.emit(fr)

        self._run = False
        cap.release()
        holistic.close()

    def _run_stub(self):
        """Fallback demo when mediapipe / model not available."""
        self._run = True
        cap = cv2.VideoCapture(int(self.cfg.get("camera_index", 0)))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        t_prev = time.time()
        fps_q  = deque(maxlen=30)
        while self._run and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.02)
                continue
            frame = cv2.flip(frame, 1)
            t_now = time.time()
            fps_q.append(t_now - t_prev); t_prev = t_now
            fps   = len(fps_q) / max(sum(fps_q), 1e-6)
            h, w  = frame.shape[:2]
            scan_y = int((t_now * 80) % h)
            ov     = frame.copy()
            cv2.line(ov, (0, scan_y), (w, scan_y), (0, 180, 255), 1)
            cv2.addWeighted(ov, 0.10, frame, 0.90, 0, frame)
            c = (0, 200, 255)
            for bx, by in [(4,4),(w-4,4),(4,h-4),(w-4,h-4)]:
                dx = 1 if bx < w//2 else -1
                dy = 1 if by < h//2 else -1
                cv2.line(frame, (bx, by), (bx+dx*18, by), c, 2)
                cv2.line(frame, (bx, by), (bx, by+dy*18), c, 2)
            fr = FrameResult(
                annotated_frame = frame,
                fps             = fps,
                top3            = [("—",0.0),("—",0.0),("—",0.0)],
                sequence_fill   = abs(math.sin(t_now * 0.5)),
            )
            self.frame_ready.emit(fr)
        cap.release()

    def _draw_landmarks(self, frame, results):
        if not self.cfg.get("landmarks", True):
            return frame
        ov  = frame.copy()
        cy  = (255, 190,  70)
        mg  = (255,  70, 180)
        lm_s = mp_draw.DrawingSpec(color=cy, thickness=2, circle_radius=2)
        cn_s = mp_draw.DrawingSpec(color=mg, thickness=1)
        pm_s = mp_draw.DrawingSpec(color=(40, 60, 80), thickness=1, circle_radius=1)
        pc_s = mp_draw.DrawingSpec(color=(40, 60, 80), thickness=1)
        if results.left_hand_landmarks:
            mp_draw.draw_landmarks(ov, results.left_hand_landmarks,
                                   mp_holistic.HAND_CONNECTIONS, lm_s, cn_s)
        if results.right_hand_landmarks:
            mp_draw.draw_landmarks(ov, results.right_hand_landmarks,
                                   mp_holistic.HAND_CONNECTIONS, lm_s, cn_s)
        if results.pose_landmarks:
            mp_draw.draw_landmarks(ov, results.pose_landmarks,
                                   mp_holistic.POSE_CONNECTIONS, pm_s, pc_s)
        cv2.addWeighted(ov, 0.65, frame, 0.35, 0, frame)
        return frame

    def stop(self):             self._run = False
    def update_cfg(self, cfg):  self.cfg  = cfg


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# WIDGETS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class CameraWidget(QWidget):
    def __init__(self):
        super().__init__()
        self._hand   = False
        self._seq    = 0.0
        self._lock   = 0.0
        self._paused = False
        self._rec    = False
        self._fps    = 0.0
        self._preset = "BALANCED"
        self._thr    = 0.62
        self._ids    = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self._lbl = QLabel()
        self._lbl.setAlignment(Qt.AlignCenter)
        self._lbl.setStyleSheet(
            "background:#05080f; border:1px solid #1a3a5c; border-radius:8px;")
        self._lbl.setMinimumSize(560, 420)
        layout.addWidget(self._lbl, 1)
        self._seq_bar = _SeqBar()
        self._seq_bar.setFixedHeight(4)
        layout.addWidget(self._seq_bar)

    def push_frame(self, bgr):
        if bgr is None:
            return
        h, w, ch = bgr.shape
        overlay = bgr.copy()
        cyan    = (255, 200,   0)
        mag     = (255,  70, 180)
        sy      = int((time.time() * 140) % h)
        cv2.line(overlay, (0, sy), (w, sy), mag, 1)
        c = 24
        for bx, by in [(10,10),(w-10,10),(10,h-10),(w-10,h-10)]:
            dx = 1 if bx < w//2 else -1
            dy = 1 if by < h//2 else -1
            cv2.line(overlay, (bx,by), (bx+dx*c,by), cyan, 2)
            cv2.line(overlay, (bx,by), (bx,by+dy*c), cyan, 2)
        cv2.addWeighted(overlay, 0.18, bgr, 0.82, 0, bgr)
        qi  = QImage(bgr.data, w, h, ch*w, QImage.Format_BGR888)
        pix = QPixmap.fromImage(qi).scaled(
            self._lbl.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self._lbl.setPixmap(pix)
        self._lbl.update()

    def set_state(self, hand, ids, seq, lock, fps, preset, thr, rec, paused):
        self._hand   = hand;   self._ids    = ids
        self._seq    = seq;    self._lock   = lock
        self._fps    = fps;    self._preset = preset
        self._thr    = thr;    self._rec    = rec
        self._paused = paused
        self._seq_bar.set_fill(seq)
        self._lbl.update()


class _SeqBar(QWidget):
    def __init__(self):
        super().__init__()
        self._f = 0.0
    def set_fill(self, f):
        self._f = max(0.0, min(1.0, f)); self.update()
    def paintEvent(self, e):
        p  = QPainter(self)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor("#060d18"))
        fw = int(self._f * w)
        if fw > 0:
            col = QColor("#00c8ff") if self._f < 0.85 else QColor("#00ff88")
            p.fillRect(0, 0, fw, h, col)


class ConfidenceRing(QWidget):
    def __init__(self):
        super().__init__()
        self._word   = ""; self._target = 0.0; self._smooth = 0.0
        t = QTimer(self); t.timeout.connect(self._step); t.start(16)
        self.setMinimumHeight(190)
        self._pulse  = 0.0

    def set_target(self, word, conf):
        if word != self._word and word:
            self._pulse = 1.0
        self._word   = word
        self._target = conf

    def _step(self):
        self._smooth += (self._target - self._smooth) * 0.12
        self._pulse  *= 0.92
        self.update()

    def paintEvent(self, e):
        p = QPainter(self); p.setRenderHint(QPainter.Antialiasing)
        w, h  = self.width(), self.height()
        cx, cy = w//2, h//2
        r = max(34, min(w,h)//2 - 18 + int(self._pulse * 6))
        g = QColor("#00c8ff"); g.setAlpha(14)
        p.setPen(QPen(g, 10))
        p.drawEllipse(QRectF(cx-r-4, cy-r-4, (r+4)*2, (r+4)*2))
        p.setPen(QPen(QColor("#0a1422"), 7))
        p.drawEllipse(QRectF(cx-r, cy-r, r*2, r*2))
        c = self._smooth
        if c > 0.01:
            span = int(c * 360 * 16)
            rc   = int((1-c)*255); gc = int(c*200); bc = 200
            pen  = QPen(QColor(rc, gc, bc), 7); pen.setCapStyle(Qt.RoundCap)
            p.setPen(pen)
            p.drawArc(QRectF(cx-r, cy-r, r*2, r*2), 90*16, -span)
        disp = self._word.upper() if self._word else "—"
        if len(disp) > 12:
            disp = disp[:11] + "..."
        scale = 18 if len(disp) <= 6 else 13
        p.setFont(QFont("Consolas", scale, QFont.Bold))
        p.setPen(QPen(QColor("#00c8ff") if self._word else QColor("#2a4a60")))
        fm = p.fontMetrics(); tw = fm.horizontalAdvance(disp)
        p.drawText(cx-tw//2, cy+5, disp)
        p.setFont(QFont("Consolas", 9))
        p.setPen(QPen(QColor("#5a8ab0")))
        pt = f"{c:.0%}"; fm2 = p.fontMetrics(); tw2 = fm2.horizontalAdvance(pt)
        p.drawText(cx-tw2//2, cy+20, pt)


class Sparkline(QWidget):
    def __init__(self):
        super().__init__()
        self._data = []; self._thr = 0.62
        self.setFixedHeight(54)

    def push(self, v, thr=0.62):
        self._data.append(v); self._thr = thr
        if len(self._data) > 90: self._data.pop(0)
        self.update()

    def paintEvent(self, e):
        p = QPainter(self); p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor("#060d1a"))
        if len(self._data) < 2: return
        pad  = 4; step = (w-pad*2) / max(len(self._data)-1, 1)
        def fy(v): return int(h - pad - v*(h - pad*2))
        ty = fy(self._thr)
        p.setPen(QPen(QColor(255, 0, 180, 50), 1, Qt.DashLine))
        p.drawLine(pad, ty, w-pad, ty)
        pts  = [(int(pad+i*step), fy(v)) for i, v in enumerate(self._data)]
        path = QPainterPath(); path.moveTo(pts[0][0], h)
        for px, py in pts: path.lineTo(px, py)
        path.lineTo(pts[-1][0], h); path.closeSubpath()
        p.fillPath(path, QBrush(QColor(0, 200, 255, 18)))
        pen = QPen(QColor("#00c8ff"), 1.5); pen.setCapStyle(Qt.RoundCap); p.setPen(pen)
        for i in range(1, len(pts)):
            p.drawLine(pts[i-1][0], pts[i-1][1], pts[i][0], pts[i][1])


class FreqChart(QWidget):
    def __init__(self):
        super().__init__()
        self._data = []; self.setFixedHeight(74)

    def update_freq(self, freq):
        self._data = sorted(freq.items(), key=lambda x: -x[1])[:9]
        self.update()

    def paintEvent(self, e):
        p = QPainter(self); p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        if not self._data:
            p.setPen(QPen(QColor("#1e3a50"))); p.setFont(QFont("Consolas", 9))
            p.drawText(QRectF(0,0,w,h), Qt.AlignCenter, "— sign to build frequency —")
            return
        mx  = max(c for _, c in self._data)
        n   = len(self._data)
        pad = 5; lh = 13; ba = h-lh-4; bw = (w-pad*2)/n; gap = max(2, bw*0.2)
        for i, (word, count) in enumerate(self._data):
            frac = count/mx; bh = max(2, int(frac*ba))
            bx   = pad + i*bw;  by = ba - bh + 2
            g    = int(120+frac*80); b = int(170+frac*60)
            p.fillRect(QRectF(bx+gap/2, by, bw-gap, bh), QColor(0, g, b, 200))
            short = (word[:4]).upper()
            p.setFont(QFont("Consolas", 7)); p.setPen(QPen(QColor("#2a5070")))
            p.drawText(QRectF(bx, h-lh, bw, lh), Qt.AlignCenter, short)


class TranscriptDisplay(QWidget):
    def __init__(self):
        super().__init__()
        self._words = []; self._flash = False
        self.setMinimumHeight(80)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_words(self, w): self._words = w; self.update()

    def flash(self):
        self._flash = True; QTimer.singleShot(320, self._end_flash); self.update()
    def _end_flash(self): self._flash = False; self.update()

    def paintEvent(self, e):
        p = QPainter(self); p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor(5, 10, 20, 190))
        if not self._words:
            p.setFont(QFont("Segoe UI", 11)); p.setPen(QPen(QColor("#1a3a50")))
            p.drawText(QRectF(0,0,w,h), Qt.AlignCenter,
                       "— begin signing to build your sentence —")
            return
        per    = 7; recent = self._words[-21:]; rows = []
        for i in range(0, len(recent), per):
            rows.append(" ".join(recent[i:i+per]))
        rows = rows[-3:]; lh = 28; sy = (h - len(rows)*lh)//2 + 16
        p.setFont(QFont("Segoe UI", 15, QFont.Medium))
        for ri, line in enumerate(rows):
            last = (ri == len(rows)-1)
            col  = QColor("#ffffff") if (last and self._flash) else \
                   QColor("#ddeeff") if last else QColor("#2a5070")
            p.setPen(QPen(col)); p.drawText(14, sy+ri*lh, line)


def _card_frame(accent=False):
    f = QFrame(); f.setObjectName("card_cyan" if accent else "card"); return f

def _sec_label(txt):
    l = QLabel(txt.upper()); l.setObjectName("section_lbl"); return l

def _stat_cell(key, default="0"):
    cell = QWidget()
    cell.setMinimumHeight(58)
    cell.setStyleSheet(
        "background:rgba(5,10,20,0.8);border:1px solid #1a3a5c;"
        "border-radius:6px;border-left:2px solid #006688;")
    lay = QVBoxLayout(cell); lay.setContentsMargins(10,7,10,7); lay.setSpacing(1)
    vl  = QLabel(default); vl.setObjectName("stat_val")
    kl  = QLabel(key);     kl.setObjectName("stat_lbl")
    lay.addWidget(vl); lay.addWidget(kl)
    return cell, vl


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# SETTINGS PAGE
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class SettingsPage(QWidget):
    start_requested     = pyqtSignal()
    settings_changed    = pyqtSignal(dict)
    sign_demo_requested = pyqtSignal(str)

    def __init__(self, cfg, labels):
        super().__init__()
        self._cfg    = cfg.copy()
        self._labels = labels
        self._build()
        self._load()

    def _build(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 16, 24, 16)
        root.setSpacing(14)

        top = QHBoxLayout(); top.addStretch(1)
        self.start_btn = QPushButton("START ▶")
        self.start_btn.setObjectName("btn_start")
        self.start_btn.clicked.connect(self.start_requested.emit)
        top.addWidget(self.start_btn)
        root.addLayout(top)

        body = QHBoxLayout(); body.setSpacing(20)
        body.addLayout(self._left(), 3)
        body.addLayout(self._right(), 2)
        root.addLayout(body, 1)

    def _left(self):
        col = QVBoxLayout(); col.setSpacing(12)

        # Language
        g = self._grp("OUTPUT LANGUAGE")
        self._lang = QComboBox()
        for _, n in LANGUAGES: self._lang.addItem(n)
        self._lang.currentIndexChanged.connect(self._emit)
        g.layout().addWidget(self._lang); col.addWidget(g)

        # Toggles
        g2 = self._grp("RECOGNITION OPTIONS")
        self._toggs = {}
        for label, key, sub in [
            ("Text-to-Speech",     "tts_enabled",    "Speak each detected sign aloud"),
            ("Hand Landmarks",     "landmarks",       "Draw skeleton overlay on feed"),
            ("Auto Threshold",     "auto_threshold",  "Adaptive confidence from history"),
            ("Grammar Correction", "grammar_correct", "ASL SOV → English SVO reorder"),
            ("Analytics Panel",    "show_analytics",  "Show frequency bars in live view"),
        ]:
            row = QHBoxLayout(); row.setSpacing(10)
            cb  = QCheckBox(label); cb.setProperty("key", key)
            cb.stateChanged.connect(self._emit)
            desc = QLabel(sub); desc.setObjectName("section_lbl")
            row.addWidget(cb); row.addStretch(1); row.addWidget(desc)
            g2.layout().addLayout(row)
            self._toggs[key] = cb
        col.addWidget(g2)

        # Threshold
        g3 = self._grp("CONFIDENCE THRESHOLD")
        thr_row = QHBoxLayout()
        self._thr_sl = QSlider(Qt.Horizontal)
        self._thr_sl.setRange(30, 92); self._thr_sl.setSingleStep(2)
        self._thr_sl.valueChanged.connect(self._on_thr)
        self._thr_lbl = QLabel("62%"); self._thr_lbl.setObjectName("badge_cyan")
        self._thr_lbl.setFixedWidth(44)
        thr_row.addWidget(self._thr_sl); thr_row.addWidget(self._thr_lbl)
        g3.layout().addLayout(thr_row); col.addWidget(g3)

        # Cooldowns
        gc = self._grp("COOLDOWNS")
        self._det_cd_sl  = QSlider(Qt.Horizontal)
        self._det_cd_sl.setRange(0, 50); self._det_cd_sl.setSingleStep(5)
        self._det_cd_sl.valueChanged.connect(self._on_detection_cooldown)
        self._det_cd_lbl = QLabel("2.0s"); self._det_cd_lbl.setObjectName("badge_cyan")
        self._det_cd_lbl.setFixedWidth(54)
        dr = QHBoxLayout()
        dr.addWidget(QLabel("Detection"))
        dr.addWidget(self._det_cd_sl)
        dr.addWidget(self._det_cd_lbl)
        gc.layout().addLayout(dr)
        self._tts_cd_sl  = QSlider(Qt.Horizontal)
        self._tts_cd_sl.setRange(0, 50); self._tts_cd_sl.setSingleStep(5)
        self._tts_cd_sl.valueChanged.connect(self._on_tts_cooldown)
        self._tts_cd_lbl = QLabel("2.5s"); self._tts_cd_lbl.setObjectName("badge_cyan")
        self._tts_cd_lbl.setFixedWidth(54)
        tr2 = QHBoxLayout()
        tr2.addWidget(QLabel("Speech"))
        tr2.addWidget(self._tts_cd_sl)
        tr2.addWidget(self._tts_cd_lbl)
        gc.layout().addLayout(tr2); col.addWidget(gc)

        # Speed presets
        g4 = self._grp("DETECTION SPEED")
        sr  = QHBoxLayout(); sr.setSpacing(8); self._pbts = []
        for i, pr in enumerate(PRESETS):
            b = QPushButton(pr["label"]); b.setObjectName("preset_btn")
            b.clicked.connect(lambda _, idx=i: self._on_preset(idx))
            sr.addWidget(b); self._pbts.append(b)
        g4.layout().addLayout(sr); col.addWidget(g4)

        # Theme (placeholder for future expansion)
        g5 = self._grp("COLOUR THEME")
        tr  = QHBoxLayout(); tr.setSpacing(6); self._tbts = []
        for t in ["cyberpunk"]:
            b = QPushButton(t.upper()); b.setObjectName("theme_btn")
            b.clicked.connect(lambda _, n=t: self._on_theme(n))
            tr.addWidget(b); self._tbts.append((t, b))
        g5.layout().addLayout(tr); col.addWidget(g5)

        col.addStretch(1)
        return col

    def _right(self):
        col = QVBoxLayout(); col.setSpacing(6)

        health = self._grp("APP HEALTH")
        self._health_lbl = QLabel(self._health_text())
        self._health_lbl.setObjectName("section_lbl")
        self._health_lbl.setWordWrap(True)
        health.layout().addWidget(self._health_lbl)
        col.addWidget(health)

        hdr = QLabel(f"ALL {len(self._labels)} SIGNS"); hdr.setObjectName("section_lbl")
        col.addWidget(hdr)

        scroll = QScrollArea(); scroll.setWidgetResizable(True)
        scroll.setStyleSheet(
            "background:rgba(8,16,30,0.85);border:1px solid #1a3a5c;border-radius:8px;")
        inner = QWidget(); grid = QGridLayout(inner)
        grid.setContentsMargins(10, 10, 10, 10)
        grid.setHorizontalSpacing(6); grid.setVerticalSpacing(4)
        for i, sign in enumerate(self._labels):
            btn = QPushButton(sign.upper())
            btn.setCursor(Qt.PointingHandCursor)
            btn.setStyleSheet("""
                QPushButton {
                    background:#081421; border:1px solid #114466;
                    border-radius:10px; color:#4ea6d8;
                    padding:6px; font-size:10px; letter-spacing:1px;
                }
                QPushButton:hover  { background:#0d2238; border:1px solid #00c8ff; color:#00c8ff; }
                QPushButton:pressed { background:#113355; }
            """)
            btn.clicked.connect(lambda _, s=sign: self.sign_demo_requested.emit(s))
            grid.addWidget(btn, i//3, i%3)
        scroll.setWidget(inner)
        col.addWidget(scroll, 1)
        return col

    def _grp(self, title):
        g = QGroupBox(title); QVBoxLayout(g).setSpacing(6); return g

    def _health_text(self):
        checks = [
            ("Model",      "loaded"    if TF_AVAILABLE         else "demo mode"),
            ("MediaPipe",  "ok"        if MEDIAPIPE_AVAILABLE  else "missing"),
            ("TTS",        "ok"        if TTS_AVAILABLE        else "missing"),
            ("Translator", "ok"        if TRANSLATE_AVAILABLE  else "missing"),
            ("Videos",     "ok"        if os.path.isdir(VIDEOS_DIR) else "missing"),
        ]
        return "  |  ".join(f"{k}: {v}" for k, v in checks)

    def _load(self):
        c = self._cfg
        self._lang.setCurrentIndex(c.get("language_idx", 0))
        self._thr_sl.setValue(int(c.get("threshold", 0.62) * 100))
        self._det_cd_sl.setValue(int(float(c.get("detection_cooldown", 2.0)) * 10))
        self._tts_cd_sl.setValue(int(float(c.get("tts_cooldown",       2.5)) * 10))
        self._det_cd_lbl.setText(f"{float(c.get('detection_cooldown', 2.0)):.1f}s")
        self._tts_cd_lbl.setText(f"{float(c.get('tts_cooldown',       2.5)):.1f}s")
        for key, cb in self._toggs.items():
            cb.setChecked(bool(c.get(key, False)))
        si = c.get("sensitivity", 1)
        for i, b in enumerate(self._pbts):
            b.setObjectName("preset_on" if i == si else "preset_btn")
            b.style().unpolish(b); b.style().polish(b)
        for name, b in self._tbts:
            b.setObjectName("theme_on")
            b.style().unpolish(b); b.style().polish(b)

    def _emit(self, *_):
        c = self._cfg
        c["language_idx"] = self._lang.currentIndex()
        for key, cb in self._toggs.items():
            c[key] = cb.isChecked()
        self.settings_changed.emit(c)
        save_cfg(c)

    def _on_thr(self, v):
        self._cfg["threshold"] = v / 100
        self._thr_lbl.setText(f"{v}%")
        self.settings_changed.emit(self._cfg); save_cfg(self._cfg)

    def _on_detection_cooldown(self, v):
        val = round(v / 10, 1)
        self._cfg["detection_cooldown"] = val
        self._det_cd_lbl.setText(f"{val:.1f}s")
        self.settings_changed.emit(self._cfg); save_cfg(self._cfg)

    def _on_tts_cooldown(self, v):
        val = round(v / 10, 1)
        self._cfg["tts_cooldown"] = val
        self._tts_cd_lbl.setText(f"{val:.1f}s")
        self.settings_changed.emit(self._cfg); save_cfg(self._cfg)

    def _on_preset(self, idx):
        self._cfg["sensitivity"] = idx
        for i, b in enumerate(self._pbts):
            b.setObjectName("preset_on" if i == idx else "preset_btn")
            b.style().unpolish(b); b.style().polish(b)
        self.settings_changed.emit(self._cfg); save_cfg(self._cfg)

    def _on_theme(self, name):
        self._cfg["theme"] = name
        for n, b in self._tbts:
            b.setObjectName("theme_on" if n == name else "theme_btn")
            b.style().unpolish(b); b.style().polish(b)
        self.settings_changed.emit(self._cfg); save_cfg(self._cfg)

    def get_cfg(self):
        self._emit(); return self._cfg


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# DIALOGS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class SplashScreen(QSplashScreen):
    def __init__(self):
        pix = QPixmap(900, 500)
        pix.fill(QColor("#05080f"))
        super().__init__(pix)
        self.setWindowFlag(Qt.FramelessWindowHint)

    def drawContents(self, painter):
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor("#05080f"))
        painter.setPen(QPen(QColor("#00c8ff")))
        painter.setFont(QFont("Segoe UI", 30, QFont.Bold))
        painter.drawText(0, 190, self.width(), 50, Qt.AlignCenter, "HANDSPEAK AI")
        painter.setPen(QPen(QColor("#335577")))
        painter.setFont(QFont("Consolas", 12))
        painter.drawText(0, 250, self.width(), 30, Qt.AlignCenter, "INITIALIZING SYSTEM")
        painter.setPen(QPen(QColor("#00c8ff"), 2))
        painter.drawRect(220, 320, 460, 10)
        t = int(time.time() * 180) % 440
        painter.fillRect(230, 323, t, 4, QColor("#00c8ff"))


class SignVideoPopup(QDialog):
    def __init__(self, sign_name, parent=None):
        super().__init__(parent)
        self.setWindowTitle(sign_name)
        self.setFixedSize(760, 520)
        self.setStyleSheet("""
            QDialog { background:#05080f; border:2px solid #00c8ff; border-radius:18px; }
            QLabel  { color:white; font-size:18px; font-weight:600; }
            QPushButton {
                background:#081421; border:1px solid #00c8ff;
                border-radius:10px; color:#00c8ff; padding:10px;
            }
            QPushButton:hover { background:#0d2238; }
        """)
        lay   = QVBoxLayout(self)
        title = QLabel(f"Demo: {sign_name.upper()}"); title.setAlignment(Qt.AlignCenter)
        lay.addWidget(title)
        self.video = QLabel("Loading video...")
        self.video.setAlignment(Qt.AlignCenter)
        self.video.setMinimumSize(720, 420)
        self.video.setStyleSheet("""
            QLabel {
                background:#02060c; border:1px solid #1a3a5c;
                border-radius:10px; color:#7aa0c8;
            }
        """)
        lay.addWidget(self.video, 1)
        self._cap   = None
        self._timer = QTimer(self); self._timer.timeout.connect(self._next_frame)
        close_btn   = QPushButton("Close"); close_btn.clicked.connect(self.close)
        lay.addWidget(close_btn)
        filename = sign_name.lower().replace(" ", "_") + ".mp4"
        path     = os.path.join(VIDEOS_DIR, filename)
        print("VIDEO PATH:", path)
        if os.path.exists(path):
            self._cap = cv2.VideoCapture(path)
            if self._cap.isOpened():
                fps   = self._cap.get(cv2.CAP_PROP_FPS)
                delay = int(1000 / fps) if fps and fps > 1 else 33
                self._timer.start(max(15, delay))
            else:
                title.setText(f"Cannot open video: {filename}")
        else:
            print("VIDEO NOT FOUND")
            self.video.setText(f"Missing demo video:\n{filename}\n\nExpected path:\n{path}")
            title.setText(f"Video not found: {filename}")

    def _next_frame(self):
        if not self._cap: return
        ok, frame = self._cap.read()
        if not ok:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self._cap.read()
            if not ok: return
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = frame.shape
        img = QImage(frame.data, w, h, ch*w, QImage.Format_RGB888).copy()
        pix = QPixmap.fromImage(img).scaled(
            self.video.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.video.setPixmap(pix)

    def closeEvent(self, e):
        self._timer.stop()
        if self._cap: self._cap.release(); self._cap = None
        e.accept()


class AnalyticsPopup(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Session Analytics")
        self.resize(540, 520)
        self.setStyleSheet("""
            QDialog {
                background:#05080f; border:2px solid #00c8ff; border-radius:18px;
            }
            QLabel { color:#00c8ff; font-family:Consolas; }
        """)
        lay   = QVBoxLayout(self)
        title = QLabel("SESSION ANALYTICS")
        title.setStyleSheet("font-size:20px; font-weight:700; letter-spacing:3px;")
        title.setAlignment(Qt.AlignCenter)
        lay.addWidget(title)

        self.stats = QLabel()
        self.stats.setStyleSheet("""
            background:#081421; border:1px solid #114466;
            border-radius:14px; padding:20px; font-size:14px;
        """)
        self.stats.setWordWrap(True)
        lay.addWidget(self.stats)

        close_btn = QPushButton("CLOSE"); close_btn.clicked.connect(self.close)
        lay.addWidget(close_btn)

    def update_data(self, total_signs, top_sign, avg_conf,
                    high_conf_rate, hardest_sign, hardest_conf,
                    spm, vocab_size, session_time,
                    grammar_applied, auto_thr_active, live_thr):
        mins = int(session_time // 60)
        secs = int(session_time  % 60)
        # FIX: grammar_applied, auto_thr_active, and live_thr are now shown
        self.stats.setText(f"""
  TOTAL SIGNS DETECTED
  ━━━━━━━━━━━━━━━━━━━━━━━━━
  {total_signs}

  TOP SIGN  /  VOCAB SIZE
  ━━━━━━━━━━━━━━━━━━━━━━━━━
  {top_sign}  /  {vocab_size} signs

  AVG CONFIDENCE  /  HIGH CONF RATE
  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  {avg_conf:.0%}  /  {high_conf_rate:.0%}

  HARDEST SIGN  (lowest avg conf)
  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  {hardest_sign}  @  {hardest_conf:.0%}

  SIGNS PER MINUTE
  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  {spm:.1f}

  GRAMMAR CORRECTIONS APPLIED
  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  {grammar_applied}

  AUTO-THRESHOLD
  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  {"ACTIVE" if auto_thr_active else "MANUAL"}  —  live value: {live_thr:.0%}

  SESSION TIME
  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  {mins}m {secs}s
""")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# LIVE-STATS BAR  (sits between freq chart and session card in the right column)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _live_stat_pill(key_text, val_text, obj_name="live_stat_val"):
    """Return a (widget, val_label) pair for a single live-stat pill."""
    w   = QWidget()
    w.setStyleSheet(
        "background:rgba(5,10,20,0.85);"
        "border:1px solid #1a3a5c;"
        "border-radius:6px;"
        "border-left:2px solid #006688;")
    lay = QVBoxLayout(w)
    lay.setContentsMargins(8, 5, 8, 5); lay.setSpacing(1)
    vl  = QLabel(val_text); vl.setObjectName(obj_name)
    kl  = QLabel(key_text); kl.setObjectName("live_stat_key")
    lay.addWidget(vl); lay.addWidget(kl)
    return w, vl


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# MAIN WINDOW
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class MainWindow(QMainWindow):

    def __init__(self, labels, model, mu, sigma):
        super().__init__()
        self._labels    = labels
        self._model     = model
        self._mu        = mu
        self._sigma     = sigma
        self._cfg       = load_cfg()
        self._sentence  = []
        self._word_ts   = []
        self._freq      = Counter()
        self._all_conf  = []
        self._sign_conf = defaultdict(list)
        self._words_n   = 0
        self._conf_total = 0.0
        self._conf_count = 0
        # FIX: track grammar corrections and live threshold for analytics
        self._grammar_applied = 0
        self._live_threshold  = self._cfg.get("threshold", 0.62)
        self._session_t = time.time()
        self._paused    = False
        self._rec       = False
        self._rec_writer = None
        self._rec_path   = None
        self._worker    = None
        self._thread    = None
        self._tts_lock  = threading.Lock()
        self._tts_last_auto = {}
        self._tts_pending_text = None
        self._analytics_popup  = AnalyticsPopup(self)
        self._speech_cancel_requested = False

        self.setWindowTitle("HANDSPEAK  ·  ASL Recognition  ·  v2.1")
        self.resize(1400, 820); self.setMinimumSize(1180, 740)
        self.setStyleSheet(QSS)
        self._build()
        self._apply_theme()
        self._shortcuts()

        self._stats_tmr = QTimer(self)
        self._stats_tmr.timeout.connect(self._refresh_stats)
        self._stats_tmr.start(500)

    # ── helpers ───────────────────────────────────────────────────────────────

    def _open_sign_demo(self, sign):
        dlg = SignVideoPopup(sign, self); dlg.exec_()

    def _apply_theme(self):
        self.setStyleSheet(QSS)

    # ── Build UI ──────────────────────────────────────────────────────────────

    def _build(self):
        root = QWidget(); root.setObjectName("root"); self.setCentralWidget(root)
        outer = QVBoxLayout(root); outer.setContentsMargins(0,0,0,0); outer.setSpacing(0)
        outer.addWidget(self._build_header())
        self._stack = QStackedWidget()
        outer.addWidget(self._stack, 1)
        self._stack.addWidget(self._build_dashboard())  # 0 — live
        self._stack.addWidget(self._build_settings())   # 1 — settings
        self._stack.setCurrentIndex(1)
        outer.addWidget(self._build_bottom())

    def _build_header(self):
        f = QFrame(); f.setObjectName("header"); f.setFixedHeight(54)
        lay = QHBoxLayout(f); lay.setContentsMargins(20,0,18,0); lay.setSpacing(12)
        logo = QLabel(); logo.setFixedSize(18, 38)
        logo.setStyleSheet("""
            background: qlineargradient(x1:0,y1:0,x2:0,y2:1,
                stop:0 #00c8ff, stop:0.45 #00c8ff,
                stop:0.46 #05080f, stop:0.54 #05080f,
                stop:0.55 #ff44cc, stop:1 #ff44cc);
            border-radius:2px;
        """)
        lay.addWidget(logo)
        tc = QVBoxLayout(); tc.setSpacing(1)
        t  = QLabel("HANDSPEAK"); t.setObjectName("app_title")
        s  = QLabel("SIGN LANGUAGE RECOGNITION  ·  REAL-TIME  ·  v2.1  ·  FYP EDITION")
        s.setObjectName("app_sub")
        tc.addWidget(t); tc.addWidget(s)
        lay.addLayout(tc); lay.addStretch(1)
        self._fps_lbl = QLabel("FPS —"); self._fps_lbl.setObjectName("fps_lbl")
        lay.addWidget(self._fps_lbl)
        self._status_lbl = QLabel("IDLE"); self._status_lbl.setObjectName("badge_mag")
        lay.addWidget(self._status_lbl)
        for txt, obj in [(f"{len(self._labels)} SIGNS","badge_cyan"),
                         ("BiLSTM+Conv1D","badge_cyan"),("30 FRAMES","badge_mag")]:
            l = QLabel(txt); l.setObjectName(obj); lay.addWidget(l)
        self._mode_btn = QPushButton("SETTINGS")
        self._mode_btn.setFixedWidth(110)
        self._mode_btn.clicked.connect(self._go_settings)
        lay.addWidget(self._mode_btn)
        return f

    def _build_dashboard(self):
        page = QWidget()
        lay  = QHBoxLayout(page); lay.setContentsMargins(12,12,12,12); lay.setSpacing(12)

        # LEFT: camera + transcript
        left = QVBoxLayout(); left.setSpacing(8)
        self._cam = CameraWidget()
        self._cam.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        left.addWidget(self._cam, 3)

        tc  = _card_frame()
        tcl = QVBoxLayout(tc); tcl.setContentsMargins(12,8,12,8); tcl.setSpacing(5)
        tcl.addWidget(_sec_label("Transcript"))
        self._transcript_disp = TranscriptDisplay(); self._transcript_disp.setFixedHeight(58)
        tcl.addWidget(self._transcript_disp)
        self._transcript_edit = QTextEdit()
        self._transcript_edit.setFixedHeight(54)
        self._transcript_edit.setPlaceholderText(
            "Edit transcript before copy, export, or speech")
        self._transcript_edit.setStyleSheet("""
            QTextEdit {
                background:#060d18; border:1px solid #1a3a5c;
                border-radius:6px; color:#ddeeff; padding:5px;
            }
        """)
        tcl.addWidget(self._transcript_edit)

        btn_row = QHBoxLayout(); btn_row.setSpacing(6)
        for txt, fn in [("UNDO ⌫",self._undo),("CLEAR",self._clear),
                        ("EXPORT",self._export),("COPY",self._copy)]:
            b = QPushButton(txt); b.setFixedHeight(26)
            b.setFont(QFont("Segoe UI", 9, QFont.Bold))
            b.clicked.connect(fn); btn_row.addWidget(b)
        tcl.addLayout(btn_row)

        ar = QHBoxLayout()
        self._analytics_btn = QPushButton("ANALYTICS")
        self._analytics_btn.setFixedHeight(28)
        self._analytics_btn.setFont(QFont("Segoe UI", 9, QFont.Bold))
        self._analytics_btn.clicked.connect(self._open_analytics)
        ar.addStretch(); ar.addWidget(self._analytics_btn)
        tcl.addLayout(ar)

        speech_row = QHBoxLayout(); speech_row.setSpacing(6)
        for txt, fn in [("SPEAK LAST",  self._speak_last_word),
                        ("SPEAK ALL",   self._speak_transcript),
                        ("STOP SPEECH", self._stop_speech)]:
            b = QPushButton(txt); b.setFixedHeight(26)
            b.setFont(QFont("Segoe UI", 8, QFont.Bold))
            b.clicked.connect(fn); speech_row.addWidget(b)
        tcl.addLayout(speech_row)
        left.addWidget(tc)
        lay.addLayout(left, 6)

        # RIGHT: cards
        right = QGridLayout(); right.setSpacing(8)
        right.setColumnStretch(0, 1); right.setColumnStretch(1, 1)

        # Detected sign + ring
        c1  = _card_frame(True); l1 = QVBoxLayout(c1)
        l1.setContentsMargins(12,8,12,8); l1.setSpacing(4)
        l1.addWidget(_sec_label("Detected Sign"))
        self._ring = ConfidenceRing(); l1.addWidget(self._ring)
        c1.setMinimumHeight(230); right.addWidget(c1, 0, 0, 1, 2)

        # Top predictions
        c2  = _card_frame(); l2 = QVBoxLayout(c2)
        l2.setContentsMargins(12,10,12,10); l2.setSpacing(5)
        l2.addWidget(_sec_label("Top Predictions"))
        self._pred_bars = []
        for i in range(3):
            b = QProgressBar(); b.setRange(0, 100); b.setValue(0)
            b.setObjectName("pred_top" if i == 0 else "QProgressBar")
            b.setFormat("  —   0%"); b.setFixedHeight(26 if i == 0 else 23)
            l2.addWidget(b); self._pred_bars.append(b)
        c2.setMinimumHeight(118); right.addWidget(c2, 1, 0)

        # Confidence trend
        c3  = _card_frame(); l3 = QVBoxLayout(c3)
        l3.setContentsMargins(12,8,12,8); l3.setSpacing(4)
        l3.addWidget(_sec_label("Confidence Trend"))
        self._spark = Sparkline(); l3.addWidget(self._spark)
        c3.setMinimumHeight(94); right.addWidget(c3, 1, 1)

        # Sign frequency
        c4  = _card_frame(); l4 = QVBoxLayout(c4)
        l4.setContentsMargins(12,8,12,8); l4.setSpacing(4)
        l4.addWidget(_sec_label("Sign Frequency"))
        self._freq_chart = FreqChart(); l4.addWidget(self._freq_chart)
        c4.setMinimumHeight(112); right.addWidget(c4, 2, 0)

        # Session history
        c_hist = _card_frame(); lh = QVBoxLayout(c_hist)
        lh.setContentsMargins(12,8,12,8); lh.setSpacing(4)
        lh.addWidget(_sec_label("Session History"))
        self._history_list = QListWidget(); self._history_list.setFixedHeight(78)
        self._history_list.setStyleSheet("""
            QListWidget {
                background:#060d18; border:1px solid #1a3a5c;
                border-radius:6px; color:#7aa0c8;
            }
        """)
        lh.addWidget(self._history_list)
        c_hist.setMinimumHeight(112); right.addWidget(c_hist, 2, 1)

        # Language / TTS indicator
        c5  = _card_frame(); l5 = QHBoxLayout(c5)
        l5.setContentsMargins(12,8,12,8); l5.setSpacing(10)
        lc  = QVBoxLayout(); lc.setSpacing(1)
        self._lang_lbl  = QLabel("ENGLISH"); self._lang_lbl.setObjectName("badge_cyan")
        self._lang_code = QLabel("EN");       self._lang_code.setObjectName("section_lbl")
        lc.addWidget(self._lang_lbl); lc.addWidget(self._lang_code)
        l5.addLayout(lc); l5.addStretch(1)
        rc = QVBoxLayout(); rc.setAlignment(Qt.AlignRight)
        self._tts_dot  = QLabel("●"); self._tts_dot.setObjectName("fps_lbl")
        self._tts_lbl2 = QLabel("TTS ON"); self._tts_lbl2.setObjectName("section_lbl")
        self._tts_lbl2.setAlignment(Qt.AlignRight)
        rc.addWidget(self._tts_dot); rc.addWidget(self._tts_lbl2)
        l5.addLayout(rc)
        c5.setMinimumHeight(70); right.addWidget(c5, 3, 0)

        # Session stats
        c6  = _card_frame(); l6 = QVBoxLayout(c6)
        l6.setContentsMargins(12,8,12,10); l6.setSpacing(6)
        l6.addWidget(_sec_label("Session"))
        sg  = QGridLayout(); sg.setHorizontalSpacing(8); sg.setVerticalSpacing(6)
        self._stat_vals = {}
        for key, default, row, col in [
            ("WORDS","0",    0, 0), ("WPM","0.0", 0, 1),
            ("TIME", "00:00",1, 0), ("SIGNS","0", 1, 1),
        ]:
            cell, vl = _stat_cell(key, default)
            sg.addWidget(cell, row, col); self._stat_vals[key] = vl
        l6.addLayout(sg)
        c6.setMinimumHeight(132); right.addWidget(c6, 3, 1)

        # ── FIX: live analytics HGR row (replaces old placeholder) ───────────
        c7  = _card_frame(); l7 = QHBoxLayout(c7)
        l7.setContentsMargins(12, 8, 12, 8); l7.setSpacing(6)
        self._live_spm_w,  self._live_spm_lbl  = _live_stat_pill("SIGNS/MIN", "0.0", "live_stat_val")
        self._live_conf_w, self._live_conf_lbl  = _live_stat_pill("AVG CONF",  "—",   "live_stat_green")
        self._live_top_w,  self._live_top_lbl   = _live_stat_pill("TOP SIGN",  "—",   "live_stat_val")
        self._live_thr_w,  self._live_thr_lbl   = _live_stat_pill("THRESHOLD", "—",   "live_stat_amber")
        for w in (self._live_spm_w, self._live_conf_w,
                  self._live_top_w, self._live_thr_w):
            l7.addWidget(w, 1)
        c7.setMinimumHeight(64)
        right.addWidget(c7, 4, 0, 1, 2)

        lay.addLayout(right, 4)
        return page

    def _build_settings(self):
        page = QWidget(); lay = QVBoxLayout(page); lay.setContentsMargins(0,0,0,0)
        self._settings_page = SettingsPage(self._cfg, self._labels)
        self._settings_page.start_requested.connect(self._start_live)
        self._settings_page.settings_changed.connect(self._on_cfg_change)
        self._settings_page.sign_demo_requested.connect(self._open_sign_demo)
        lay.addWidget(self._settings_page)
        return page

    def _build_bottom(self):
        bar = QFrame(); bar.setObjectName("bottom_bar"); bar.setFixedHeight(30)
        lay = QHBoxLayout(bar); lay.setContentsMargins(14,0,14,0)
        sc  = QLabel("ESC settings  ·  SPC pause  ·  C clear  ·  ⌫ undo  ·  "
                     "E export  ·  K copy  ·  V record  ·  S speech  ·  L lang  ·  "
                     "+/- threshold  ·  R reset  ·  Q quit")
        sc.setObjectName("shortcut_bar"); lay.addWidget(sc); lay.addStretch(1)
        self._rec_lbl = QLabel(""); self._rec_lbl.setObjectName("rec_lbl")
        lay.addWidget(self._rec_lbl)
        self._notif = QLabel(""); self._notif.setObjectName("notif_lbl")
        self._notif.setVisible(False); lay.addWidget(self._notif)
        return bar

    # ── Shortcuts ─────────────────────────────────────────────────────────────

    def _shortcuts(self):
        def sc(k, f): QShortcut(QKeySequence(k), self).activated.connect(f)
        sc("Escape",    self._go_settings)
        sc("Space",     self._toggle_pause)
        sc("c",         self._clear)
        sc("Backspace", self._undo)
        sc("e",         self._export)
        sc("k",         self._copy)
        sc("v",         self._toggle_rec)
        sc("s",         self._toggle_tts)
        sc("l",         self._next_lang)
        sc("+",         self._thr_up)
        sc("=",         self._thr_up)
        sc("-",         self._thr_down)
        sc("r",         self._reset)
        sc("q",         self.close)

    # ── Backend control ───────────────────────────────────────────────────────

    def _start_live(self):
        self._cfg = self._settings_page.get_cfg()
        save_cfg(self._cfg)
        self._reset_counters()
        self._worker = PredictionWorker(
            self._cfg, self._labels, self._mu, self._sigma, self._model)
        self._thread = QThread()
        self._worker.moveToThread(self._thread)
        self._worker.frame_ready.connect(self._on_frame)
        self._worker.word_fired.connect(self._on_word)
        self._thread.started.connect(self._worker.run)
        self._thread.start()
        self._stack.setCurrentIndex(0)
        self._notify("System online  ·  Show your hand")

    def _stop_live(self):
        if self._worker: self._worker.stop()
        if self._thread:
            self._thread.quit()
            if not self._thread.wait(3000):
                self._thread.terminate(); self._thread.wait()
        self._worker = None; self._thread = None

    def _go_settings(self):
        self._stop_live(); self._stack.setCurrentIndex(1)

    # ── Frame handler ─────────────────────────────────────────────────────────

    @pyqtSlot(object)
    def _on_frame(self, fr: FrameResult):
        # Store the live threshold surfaced from the worker
        self._live_threshold = fr.live_threshold if fr.live_threshold > 0 \
            else self._cfg.get("threshold", 0.62)

        if fr.cooldown_active:
            self._status_lbl.setText(f"COOLDOWN {fr.cooldown_frac:.0%}")
        elif fr.lock_active:
            self._status_lbl.setText("LOCKED")
        elif fr.hand_present:
            self._status_lbl.setText("TRACKING")
        else:
            self._status_lbl.setText("NO HAND")

        if self._paused: return
        self._cam.push_frame(fr.annotated_frame)
        self._cam.set_state(
            fr.hand_present, fr.hand_ids, fr.sequence_fill,
            fr.lock_frac, fr.fps,
            PRESETS[self._cfg.get("sensitivity", 1)]["label"],
            self._cfg.get("threshold", 0.62),
            self._rec, self._paused)

        pretty_word = self._pretty_label(fr.detected_word)
        self._ring.set_target(pretty_word, fr.confidence)

        for i, bar in enumerate(self._pred_bars):
            if i < len(fr.top3):
                w, c  = fr.top3[i]; pct = int(c * 100)
                bar.setValue(pct)
                bar.setFormat(f"  {self._pretty_label(w):<10}  {pct}%")
            else:
                bar.setValue(0); bar.setFormat("  —")

        self._spark.push(fr.confidence, self._cfg.get("threshold", 0.62))

        fps = fr.fps
        col = "#00ff88" if fps >= 24 else "#ffaa00" if fps >= 16 else "#ff3355"
        self._fps_lbl.setStyleSheet(f"color:{col};font-family:Consolas;font-size:10px;")
        self._fps_lbl.setText(f"FPS {fps:.0f}")

        if self._rec and fr.annotated_frame is not None:
            if self._rec_writer is None:
                h, w = fr.annotated_frame.shape[:2]
                ts   = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                self._rec_path   = os.path.join(CLIPS_DIR, f"clip_{ts}.avi")
                fourcc           = cv2.VideoWriter_fourcc(*"mp4v")
                self._rec_writer = cv2.VideoWriter(
                    self._rec_path, fourcc, 20.0, (w, h))
            self._rec_writer.write(fr.annotated_frame)

    @pyqtSlot(str, float)
    def _on_word(self, word, conf):
        self._sentence.append(word)
        self._word_ts.append((word, time.time() - self._session_t))
        self._freq[word] += 1
        self._all_conf.append(conf)
        self._sign_conf[word].append(conf)
        self._words_n    += 1
        self._conf_total += conf
        self._conf_count += 1
        if len(self._sentence) > 60: self._sentence.pop(0)
        if len(self._word_ts)  > 60: self._word_ts.pop(0)

        # FIX: grammar correction — normalise keys to lowercase before lookup,
        #      count each successful rewrite for the analytics popup.
        if self._cfg.get("grammar_correct", True):
            before = list(self._sentence)
            self._sentence = self._grammar(self._sentence)
            if self._sentence != before:
                self._grammar_applied += 1

        self._set_transcript_words(self._sentence)
        self._transcript_disp.flash()
        self._freq_chart.update_freq(dict(self._freq))

        ts     = datetime.datetime.now().strftime("%H:%M:%S")
        pretty = self._pretty_label(word)
        self._history_list.insertItem(0, f"{ts}  {pretty}  {conf:.0%}")
        while self._history_list.count() > 80:
            self._history_list.takeItem(self._history_list.count()-1)

        if self._cfg.get("tts_enabled"):
            self._request_speech(pretty, manual=False)

    def _set_transcript_words(self, words):
        self._transcript_disp.set_words(words)
        self._transcript_edit.blockSignals(True)
        text       = " ".join(self._pretty_label(w) for w in words)
        translated = self._translate_text(text)
        self._transcript_edit.setPlainText(translated)
        self._transcript_edit.blockSignals(False)

    def _edited_transcript_text(self):
        return self._transcript_edit.toPlainText().strip()

    def _sync_sentence_from_editor(self):
        text = self._edited_transcript_text()
        self._sentence = text.split() if text else []
        self._transcript_disp.set_words(self._sentence)
        return text

    def _request_speech(self, text, manual=False):
        text = (text or "").strip()
        if not text:
            if manual: self._notify("Nothing to speak")
            return False
        if not TTS_AVAILABLE:
            if manual: self._notify("TTS unavailable")
            return False
        now = time.time(); key = text.lower()
        if not manual:
            last     = self._tts_last_auto.get(key, 0.0)
            cooldown = float(self._cfg.get("tts_cooldown", TTS_AUTO_COOLDOWN_SEC))
            if now - last < cooldown:
                return False
        if not self._tts_lock.acquire(blocking=False):
            if manual: self._tts_pending_text = text; self._notify("Speech queued")
            return False
        self._speech_cancel_requested = False
        if not manual: self._tts_last_auto[key] = now
        threading.Thread(target=self._speak_worker, args=(text,), daemon=True).start()
        if manual: self._notify("Speaking")
        return True

    def _speak_worker(self, text):
        try:
            self._speak(text)
        finally:
            pending = None if self._speech_cancel_requested else self._tts_pending_text
            self._tts_pending_text = None
            self._tts_lock.release()
            if pending and self._tts_lock.acquire(blocking=False):
                threading.Thread(target=self._speak_worker,
                                 args=(pending,), daemon=True).start()

    def _pretty_label(self, text):
        if not text: return text
        return text.replace("_", " ").replace("-", " ").title()

    def _translate_text(self, text):
        try:
            idx       = self._cfg.get("language_idx", 0)
            lang_code = LANGUAGES[idx][0]
            if lang_code == "en":
                return text
            translated = _translator.translate(text, dest=lang_code)
            return translated.text
        except Exception as ex:
            print(ex)
        return text

    def _speak(self, word):
        temp_path = None
        try:
            text      = self._translate_text(word)
            idx       = self._cfg.get("language_idx", 0)
            lang_code = LANGUAGES[idx][0]
            gtts_lang = {
                "en": "en", "ms": "ms", "ta": "ta", "ja": "ja",
                "ko": "ko", "hi": "hi", "fr": "fr", "zh-cn": "zh-CN",
            }.get(lang_code, "en")
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as fp:
                temp_path = fp.name
            tts = gTTS(text=text, lang=gtts_lang, slow=False)
            tts.save(temp_path)
            playsound(temp_path)
        except Exception as ex:
            print("gTTS error:", ex)
        finally:
            if temp_path and os.path.exists(temp_path):
                try: os.remove(temp_path)
                except Exception: pass

    def _grammar(self, words):
        """
        FIX: normalise words to lowercase before comparing with GRAMMAR_RULES
        (which always stores lowercase keys).  The output words are returned
        in lowercase so _pretty_label() can capitalise them uniformly.
        """
        if len(words) < 2:
            return words
        lower = [w.lower() for w in words]
        for size in range(5, 1, -1):
            if len(lower) >= size:
                chunk = tuple(lower[-size:])
                if chunk in GRAMMAR_RULES:
                    return words[:-size] + GRAMMAR_RULES[chunk]
        return words

    # ── Stats ─────────────────────────────────────────────────────────────────

    def _refresh_stats(self):
        el  = max(1, time.time() - self._session_t)
        wpm = self._words_n / (el / 60)
        mm, ss = int(el // 60), int(el % 60)

        self._stat_vals["WORDS"].setText(str(self._words_n))
        self._stat_vals["WPM"].setText(f"{wpm:.1f}")
        self._stat_vals["TIME"].setText(f"{mm:02d}:{ss:02d}")
        self._stat_vals["SIGNS"].setText(str(len(self._labels)))

        li  = self._cfg.get("language_idx", 0)
        lc, ln = LANGUAGES[li]
        self._lang_lbl.setText(ln.upper()); self._lang_code.setText(lc.upper())

        on = self._cfg.get("tts_enabled", True) and TTS_AVAILABLE
        self._tts_dot.setStyleSheet("color:#00ff88;" if on else "color:#1e3a50;")
        self._tts_lbl2.setText("TTS ON" if on else "TTS OFF")

        # ── FIX: update the live-analytics HGR row ────────────────────────────
        spm      = self._words_n / max(el / 60, 0.01)
        avg_conf = (self._conf_total / self._conf_count
                    if self._conf_count > 0 else 0.0)
        top_sign = "—"
        if self._freq:
            top_sign = self._pretty_label(self._freq.most_common(1)[0][0])

        self._live_spm_lbl.setText(f"{spm:.1f}")
        self._live_conf_lbl.setText(f"{avg_conf:.0%}" if self._conf_count > 0 else "—")
        self._live_top_lbl.setText(top_sign[:10])

        # auto-threshold indicator
        auto_on = self._cfg.get("auto_threshold", False)
        thr_txt = f"AUTO {self._live_threshold:.0%}" if auto_on \
             else f"{self._live_threshold:.0%}"
        self._live_thr_lbl.setText(thr_txt)
        self._live_thr_w.setStyleSheet(
            "background:rgba(255,170,0,0.10);"
            "border:1px solid #ffaa00;"
            "border-radius:6px;"
            "border-left:2px solid #ffaa00;"
            if auto_on else
            "background:rgba(5,10,20,0.85);"
            "border:1px solid #1a3a5c;"
            "border-radius:6px;"
            "border-left:2px solid #006688;")

    def _on_cfg_change(self, cfg):
        old_cam = self._cfg.get("camera_index", 0)
        self._cfg = cfg
        self._apply_theme()
        if self._worker: self._worker.update_cfg(cfg)
        if self._worker and cfg.get("camera_index", 0) != old_cam:
            self._notify("Camera changes after restart")

    # ── Actions ───────────────────────────────────────────────────────────────

    def _toggle_pause(self):
        self._paused = not self._paused
        self._cam.set_state(False, [], 0, 0, 0, "", 0, self._rec, self._paused)
        self._notify("Paused" if self._paused else "Resumed")

    def _clear(self):
        self._sentence.clear(); self._word_ts.clear()
        self._freq.clear(); self._words_n = 0
        self._conf_total = 0.0; self._conf_count = 0
        self._grammar_applied = 0
        self._tts_last_auto.clear()
        self._set_transcript_words([])
        self._history_list.clear()
        self._freq_chart.update_freq({}); self._notify("Cleared")

    def _undo(self):
        if self._sentence:
            w = self._sentence.pop(); self._words_n = max(0, self._words_n-1)
            if self._word_ts: self._word_ts.pop()
            self._freq[w] = max(0, self._freq[w]-1)
            self._set_transcript_words(self._sentence)
            self._notify(f"Removed: {self._pretty_label(w)}")

    def _export(self):
        text = self._sync_sentence_from_editor()
        if not text: return
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        p  = os.path.join(BASE, f"transcript_{ts}.txt")
        open(p, "w", encoding="utf-8").write(text)
        self._notify(f"Saved: transcript_{ts}.txt")

    def _copy(self):
        text = self._sync_sentence_from_editor()
        if CLIPBOARD_AVAILABLE and text:
            pyperclip.copy(text); self._notify("Copied!")
        elif not CLIPBOARD_AVAILABLE:
            self._notify("pip install pyperclip")

    def _speak_last_word(self):
        self._sync_sentence_from_editor()
        word = self._pretty_label(self._sentence[-1]) if self._sentence else ""
        self._request_speech(word, manual=True)

    def _speak_transcript(self):
        text = self._sync_sentence_from_editor()
        self._request_speech(text, manual=True)

    def _stop_speech(self):
        self._tts_pending_text = None
        self._speech_cancel_requested = True
        self._notify("Queued speech cleared")

    def _toggle_rec(self):
        if not self._rec:
            self._rec = True; self._rec_lbl.setText("● REC"); self._notify("Recording…")
        else:
            self._rec = False; self._rec_lbl.setText("")
            if self._rec_writer: self._rec_writer.release(); self._rec_writer = None
            self._notify("Clip saved")

    def _toggle_tts(self):
        self._cfg["tts_enabled"] = not self._cfg.get("tts_enabled", True)
        save_cfg(self._cfg)
        self._notify("Speech ON" if self._cfg["tts_enabled"] else "Speech OFF")

    def _next_lang(self):
        idx = (self._cfg.get("language_idx", 0) + 1) % len(LANGUAGES)
        self._cfg["language_idx"] = idx; save_cfg(self._cfg)
        self._notify(f"Language: {LANGUAGES[idx][1]}")

    def _thr_up(self):
        t = min(0.92, round(self._cfg.get("threshold", 0.62) + 0.02, 2))
        self._cfg["threshold"] = t; save_cfg(self._cfg); self._notify(f"Threshold {t:.0%}")

    def _thr_down(self):
        t = max(0.30, round(self._cfg.get("threshold", 0.62) - 0.02, 2))
        self._cfg["threshold"] = t; save_cfg(self._cfg); self._notify(f"Threshold {t:.0%}")

    def _reset(self):
        self._clear(); self._session_t = time.time(); self._notify("Session reset")

    def _reset_counters(self):
        self._sentence.clear(); self._word_ts.clear()
        self._freq.clear(); self._words_n = 0
        self._conf_total = 0.0; self._conf_count = 0
        self._grammar_applied = 0
        self._session_t = time.time()
        self._tts_last_auto.clear()
        if hasattr(self, "_history_list"):    self._history_list.clear()
        if hasattr(self, "_transcript_disp"): self._set_transcript_words([])

    def _notify(self, msg, ms=2800):
        self._notif.setText(f"  {msg}  "); self._notif.setVisible(True)
        QTimer.singleShot(ms, lambda: self._notif.setVisible(False))

    # ── Analytics popup ───────────────────────────────────────────────────────

    def _open_analytics(self):
        session_time = time.time() - self._session_t
        mins         = max(session_time / 60, 0.01)
        spm          = self._words_n / mins
        avg_conf     = (self._conf_total / self._conf_count
                        if self._conf_count > 0 else 0.0)

        top_sign = "—"
        if self._freq:
            top_sign = self._pretty_label(self._freq.most_common(1)[0][0])

        high_conf_rate = 0.0
        if self._all_conf:
            high_conf_rate = sum(c >= 0.80 for c in self._all_conf) / len(self._all_conf)

        hardest_sign = "—"; hardest_conf = 0.0
        if self._sign_conf:
            avg_by_sign = {
                k: sum(v)/len(v) for k, v in self._sign_conf.items() if v
            }
            if avg_by_sign:
                raw          = min(avg_by_sign, key=avg_by_sign.get)
                hardest_sign = self._pretty_label(raw)
                hardest_conf = avg_by_sign[raw]

        # FIX: pass grammar_applied, auto_thr_active, live_thr to popup
        self._analytics_popup.update_data(
            total_signs      = self._words_n,
            top_sign         = top_sign,
            avg_conf         = avg_conf,
            high_conf_rate   = high_conf_rate,
            hardest_sign     = hardest_sign,
            hardest_conf     = hardest_conf,
            spm              = spm,
            vocab_size       = len(self._labels),
            session_time     = session_time,
            grammar_applied  = self._grammar_applied,
            auto_thr_active  = bool(self._cfg.get("auto_threshold", False)),
            live_thr         = self._live_threshold,
        )
        self._analytics_popup.exec_()

    def closeEvent(self, e):
        try:   self._stop_live()
        except Exception as ex: print("Shutdown error:", ex)
        save_cfg(self._cfg)
        if self._rec_writer: self._rec_writer.release()
        e.accept()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ENTRY POINT
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def main():
    from PyQt5.QtCore import QCoreApplication
    QCoreApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QCoreApplication.setAttribute(Qt.AA_UseHighDpiPixmaps,    True)

    app = QApplication(sys.argv)
    splash = SplashScreen(); splash.show(); app.processEvents()
    app.setApplicationName("HandSpeak")
    app.setFont(QFont("Segoe UI", 10))

    model = mu = sigma = None
    labels = list("abcdefghijklmnopqrstuvwxyz") + [
        "hello","goodbye","please","thank you","sorry",
        "help","yes","no","water","food","i","you",
        "want","go","home","0","1","2","3","4","5",
    ]

    if TF_AVAILABLE and os.path.exists(MODEL_PATH) and os.path.exists(LABELS_PATH):
        try:
            print("HandSpeak — loading model…")
            model  = tf.keras.models.load_model(MODEL_PATH, compile=False)
            labels = list(np.load(LABELS_PATH, allow_pickle=True))
            norm   = np.load(NORM_PATH)
            mu     = norm["mean"]
            sigma  = np.where(norm["std"] == 0, 1e-8, norm["std"])
            errs   = validate_model_bundle(model, labels, mu, sigma)
            if errs:
                raise ValueError("; ".join(errs))
            print(f"  ✓ {len(labels)} signs loaded")
        except Exception as ex:
            print(f"  ✗ model load failed: {ex}")
            model = mu = sigma = None
    else:
        print("  ℹ  Model files not found — running in demo (camera-only) mode")

    window = MainWindow(labels, model, mu, sigma)
    splash.finish(window)
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()