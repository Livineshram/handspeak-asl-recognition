# ── ASL Recorder ULTRA — Premium UI Edition ──────────────────────────────────
#
# UI Design: Dark command-centre aesthetic
#   - Deep navy/charcoal base with electric cyan + warm amber accents
#   - Frosted glass panels (semi-transparent rounded cards)
#   - Animated recording pulse ring
#   - Horizontal confidence bars with gradient fill
#   - Minimal top HUD + full right-side panel
#   - All MediaPipe stability fixes from v2 retained
#
# ─────────────────────────────────────────────────────────────────────────────
import cv2
import numpy as np
import mediapipe as mp
import os, time, sys, json, math, threading
import tensorflow as tf
import keras

# ── CONFIG ────────────────────────────────────────────────────────────────────

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# Project folders
DATA_DIR    = os.path.join(BASE, "my_asl_data")
MODELS_DIR  = os.path.join(BASE, "models")
IMAGES_DIR  = os.path.join(BASE, "images")
REPORTS_DIR = os.path.join(BASE, "reports")

# Create folders automatically
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(IMAGES_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

# Dataset save folder
SAVE_DIR = DATA_DIR

# Recording / training settings
SEQ_LEN           = 30
KEYPOINT_DIM      = 225
TARGET_PER_SIGN   = 60
MAX_PER_SIGN      = 200
COUNTDOWN_SECS    = 3
CONF_THRESHOLD    = 0.55
MIN_STD_THRESHOLD = 0.002

# MediaPipe settings
MODEL_COMPLEXITY  = 1
MIN_DETECT_CONF   = 0.4
MIN_TRACK_CONF    = 0.7
SMOOTH_ALPHA      = 0.3   # 70% new frame — responsive + smooth

# Window size
WIN_W, WIN_H = 1100, 620
CAM_W, CAM_H = 720, 540

# Right panel
PANEL_X = CAM_W
PANEL_W = WIN_W - CAM_W

# Model files
MODEL_PATH  = os.path.join(MODELS_DIR, "asl_personal_model_export.keras")
LABELS_PATH = os.path.join(MODELS_DIR, "asl_personal_labels.npy")
NORM_PATH   = os.path.join(MODELS_DIR, "asl_personal_norm.npz")

# Reports / logs
WEAK_SIGNS_FILE = os.path.join(REPORTS_DIR, "weak_signs.json")

HAND_HINTS = {
    "drink": True, "come": True, "give": True, "take": True,
    "book":  True, "phone": True, "who":  True, "more": True,
}

SIGNS_TO_COLLECT = [
    # Greetings (5)
    "hello", "bye", "thank_you", "please", "sorry",

    # Pronouns (5) — added he, she
    "i", "you",  "we", "they",

    # Core Actions (16) — added give, take, make, see
    "go", "come", "stop", "help",
    "eat_food", "drink", "sleep", "wake",
    "work", "play", "read", "write",
    "give", "take", "make", "see",

    # Intent & Feelings (11) — added think, feel
    "want", "need", "like", "think", 
    "happy", "sad", "tired", "good", "bad",

    # Questions (6)
    "what", "where", "when", "who", "why", "how",

    # Responses (5)
    "yes", "no", "understand", "dont_know", "ok",

    # People (5) — added student
    "mother", "father", "friend", "teacher",

    # Describing (5) — added big, small, hot, cold, all
     "hot", "cold", "all",

    # Daily Life (4)
    "water", "bathroom", "phone",

    # Places (4)
    "home", "school", "room", "car",

    # Time (5)
    "now", "later", "today", "tomorrow", "yesterday",

    # Connectors (5) — added but, with, before, maybe
    "and", "but", "with", "more", "finish",

    # Extra — keep if you have data, drop if not
    "before", "maybe", "walk", "book",
]
# ── COLOUR PALETTE ────────────────────────────────────────────────────────────
# BGR format throughout
C_BG          = ( 12,  14,  20)   # near-black navy
C_PANEL       = ( 22,  26,  38)   # panel background
C_PANEL2      = ( 32,  38,  52)   # slightly lighter card
C_BORDER      = ( 45,  55,  75)   # subtle border
C_CYAN        = (210, 220,   0)   # electric cyan accent   (BGR: 0,220,210)
C_CYAN        = (  0, 220, 210)
C_AMBER       = (  0, 185, 255)   # warm amber
C_GREEN       = (  0, 210,  90)   # success green
C_RED         = ( 50,  50, 220)   # alert red
C_PURPLE      = (200,  80, 160)   # purple for recording
C_WHITE       = (230, 235, 240)
C_DIM         = ( 90, 100, 115)
C_DIM2        = ( 55,  65,  80)

def beep(freq=800, duration=200):
    if sys.platform == "win32":
        try:
            import winsound; winsound.Beep(freq, duration)
        except: pass
    else:
        print('\a', end='', flush=True)

# ── MODEL ─────────────────────────────────────────────────────────────────────
MODEL_READY = False
model = labels = mu = sigma = None

if os.path.exists(MODEL_PATH):
    try:
        model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    except:
        try:
            model = keras.saving.load_model(MODEL_PATH, compile=False)
        except Exception as e:
            print(f"⚠ Model load failed: {e}")
    if model is not None:
        MODEL_READY = True
        print("✓ Model loaded")
        try:
            labels    = np.load(LABELS_PATH, allow_pickle=True)
            norm      = np.load(NORM_PATH)
            mu, sigma = norm["mean"], norm["std"]
            sigma     = np.where(sigma == 0, 1e-8, sigma)
            in_shape  = getattr(model, "input_shape", None)
            out_shape = getattr(model, "output_shape", None)
            if tuple(np.shape(mu)) != (KEYPOINT_DIM,) or tuple(np.shape(sigma)) != (KEYPOINT_DIM,):
                raise ValueError("Normalization shape does not match 225 keypoints")
            if in_shape is not None and tuple(in_shape[-2:]) != (SEQ_LEN, KEYPOINT_DIM):
                raise ValueError(f"Model input shape mismatch: {in_shape}")
            if out_shape is not None and out_shape[-1] != len(labels):
                raise ValueError(f"Model output classes {out_shape[-1]} != labels {len(labels)}")
            print("✓ Labels & norm loaded")
        except Exception as e:
            print(f"⚠ Labels/norm failed: {e}")
            MODEL_READY = False
else:
    print("⚠ No model found — preview disabled")

# ── WEAK SIGNS ────────────────────────────────────────────────────────────────
weak_signs_data = {}
if os.path.exists(WEAK_SIGNS_FILE):
    with open(WEAK_SIGNS_FILE) as f:
        weak_signs_data = json.load(f)

def update_weak_sign(sign, conf, forced=False):
    weak_signs_data.setdefault(sign, {'confidences': [], 'forced_saves': 0})
    if not forced: weak_signs_data[sign]['confidences'].append(float(conf))
    else:          weak_signs_data[sign]['forced_saves'] += 1
    with open(WEAK_SIGNS_FILE, 'w') as f:
        json.dump(weak_signs_data, f, indent=2)

def is_weak(sign):
    c = weak_signs_data.get(sign, {}).get('confidences', [])
    return len(c) >= 3 and sum(c)/len(c) < 0.45

# ── MEDIAPIPE ─────────────────────────────────────────────────────────────────
mp_holistic = mp.solutions.holistic
mp_drawing  = mp.solutions.drawing_utils

holistic = mp_holistic.Holistic(
    min_detection_confidence=MIN_DETECT_CONF,
    min_tracking_confidence=MIN_TRACK_CONF,
    model_complexity=MODEL_COMPLEXITY,
    smooth_landmarks=True,
    smooth_segmentation=False,
)

# ── KEYPOINT SMOOTHER (per-limb EMA, v2 logic) ───────────────────────────────
class KeypointSmoother:
    def __init__(self, alpha=SMOOTH_ALPHA):
        self.alpha = alpha
        self._lh = self._rh = self._pose = None

    def reset(self):
        self._lh = self._rh = self._pose = None

    def _ema(self, prev, curr):
        return curr.copy() if prev is None \
               else self.alpha * curr + (1.0 - self.alpha) * prev

    def smooth(self, results):
        if results.left_hand_landmarks:
            raw = np.array([[p.x,p.y,p.z] for p in
                            results.left_hand_landmarks.landmark],
                           dtype=np.float32).flatten()
            lh = self._ema(self._lh, raw); self._lh = lh.copy()
        else:
            lh = np.zeros(63, np.float32); self._lh = None

        if results.right_hand_landmarks:
            raw = np.array([[p.x,p.y,p.z] for p in
                            results.right_hand_landmarks.landmark],
                           dtype=np.float32).flatten()
            rh = self._ema(self._rh, raw); self._rh = rh.copy()
        else:
            rh = np.zeros(63, np.float32); self._rh = None

        if results.pose_landmarks:
            raw = np.array([[p.x,p.y,p.z] for p in
                            results.pose_landmarks.landmark],
                           dtype=np.float32).flatten()
            pose = self._ema(self._pose, raw); self._pose = pose.copy()
        else:
            pose = np.zeros(99, np.float32); self._pose = None

        return np.concatenate([lh, rh, pose])

smoother = KeypointSmoother()

# ── STABILITY TRACKER ─────────────────────────────────────────────────────────
class StabilityTracker:
    def __init__(self): self.reset()
    def reset(self):
        self.hand_frames = self.total_frames = self.dropout_events = 0
        self._prev = True
    def update(self, detected):
        self.total_frames += 1
        if detected: self.hand_frames += 1
        if self._prev and not detected: self.dropout_events += 1
        self._prev = detected
    @property
    def coverage(self): return self.hand_frames / max(self.total_frames, 1)
    @property
    def is_clean(self): return self.coverage >= 0.80 and self.dropout_events <= 1

stability = StabilityTracker()

# ── ANIMATION STATE ───────────────────────────────────────────────────────────
_pulse_t    = 0.0          # drives the recording pulse ring
_flash_t    = 0.0          # brief flash on save
_conf_disp  = 0.0          # smoothed confidence for display

# ── DRAWING PRIMITIVES ────────────────────────────────────────────────────────
def filled_rect(img, x1, y1, x2, y2, color, r=10):
    """Filled rounded rectangle."""
    if x2 <= x1+2*r or y2 <= y1+2*r: r = 0
    cv2.rectangle(img, (x1+r, y1), (x2-r, y2), color, -1)
    cv2.rectangle(img, (x1, y1+r), (x2, y2-r), color, -1)
    for cx, cy in [(x1+r,y1+r),(x2-r,y1+r),(x1+r,y2-r),(x2-r,y2-r)]:
        cv2.circle(img, (cx,cy), r, color, -1)

def outline_rect(img, x1, y1, x2, y2, color, r=10, t=1):
    """Outlined rounded rectangle."""
    if x2 <= x1+2*r or y2 <= y1+2*r: r = 0
    cv2.rectangle(img, (x1+r,y1),(x2-r,y2), color, t)
    cv2.rectangle(img, (x1,y1+r),(x2,y2-r), color, t)
    for cx,cy in [(x1+r,y1+r),(x2-r,y1+r),(x1+r,y2-r),(x2-r,y2-r)]:
        cv2.ellipse(img,(cx,cy),(r,r),0,0,360,color,t)

def text(img, s, x, y, scale=0.55, color=C_WHITE, bold=False):
    font = cv2.FONT_HERSHEY_DUPLEX if bold else cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, s, (x,y), font, scale, color,
                2 if bold else 1, cv2.LINE_AA)

def text_center(img, s, cx, y, scale=0.55, color=C_WHITE, bold=False):
    tw = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0]
    text(img, s, cx - tw//2, y, scale, color, bold)

def hbar(img, x, y, w, h, frac, fill_col, bg_col=C_DIM2, r=4):
    """Horizontal progress bar with rounded caps."""
    filled_rect(img, x, y, x+w, y+h, bg_col, r)
    fw = max(0, int(frac * w))
    if fw > 0:
        filled_rect(img, x, y, x+fw, y+h, fill_col, r)

def arc_progress(img, cx, cy, radius, frac, col, thickness=6):
    """Arc progress indicator (0→1 clockwise from top)."""
    # background ring
    cv2.ellipse(img,(cx,cy),(radius,radius),-90,0,360,C_DIM2,thickness,cv2.LINE_AA)
    # filled arc
    sweep = int(360 * max(0, min(frac, 1.0)))
    if sweep > 0:
        cv2.ellipse(img,(cx,cy),(radius,radius),-90,0,sweep,col,thickness,cv2.LINE_AA)

def draw_landmarks_premium(frame, results):
    """Neon-teal hands + dim gold pose blended onto frame."""
    ov = frame.copy()
    _lm = mp_drawing.DrawingSpec(color=(0,230,180), thickness=2, circle_radius=3)
    _cn = mp_drawing.DrawingSpec(color=(0,140,110), thickness=1)
    _pm = mp_drawing.DrawingSpec(color=(40,160,200), thickness=1, circle_radius=1)
    _pc = mp_drawing.DrawingSpec(color=(20, 80,100), thickness=1)
    if results.left_hand_landmarks:
        mp_drawing.draw_landmarks(ov, results.left_hand_landmarks,
                                  mp_holistic.HAND_CONNECTIONS, _lm, _cn)
    if results.right_hand_landmarks:
        mp_drawing.draw_landmarks(ov, results.right_hand_landmarks,
                                  mp_holistic.HAND_CONNECTIONS, _lm, _cn)
    if results.pose_landmarks:
        mp_drawing.draw_landmarks(ov, results.pose_landmarks,
                                  mp_holistic.POSE_CONNECTIONS, _pm, _pc)
    cv2.addWeighted(ov, 0.70, frame, 0.30, 0, frame)

# ── CANVAS BUILDER ────────────────────────────────────────────────────────────
def make_canvas():
    c = np.zeros((WIN_H, WIN_W, 3), dtype=np.uint8)
    c[:] = C_BG
    return c

# ── MAIN UI RENDERER ──────────────────────────────────────────────────────────
def render_ui(canvas, cam_frame, sign, sign_idx, count,
              state, sequence, preds, stable_pred,
              countdown_left, countdown_paused,
              hand_status, conf_threshold, pulse_t):

    H, W = WIN_H, WIN_W
    hand_present = hand_status['left'] or hand_status['right']

    # ── Camera area ───────────────────────────────────────────────────────────
    cam_resized = cv2.resize(cam_frame, (CAM_W, CAM_H))
    # Vertical centre in window
    cam_y = (H - CAM_H) // 2
    canvas[cam_y:cam_y+CAM_H, 0:CAM_W] = cam_resized

    # Camera border — changes colour by state
    border_col = {
        "idle":      C_BORDER,
        "countdown": C_AMBER,
        "recording": C_PURPLE,
        "preview":   C_CYAN,
        "done":      C_GREEN,
    }.get(state, C_BORDER)
    outline_rect(canvas, 0, cam_y, CAM_W-1, cam_y+CAM_H-1, border_col, r=0, t=2)

    # ── Recording pulse ring (bottom-right of camera) ─────────────────────────
    if state == "recording":
        pulse = 0.5 + 0.5 * math.sin(pulse_t * 6.0)
        r_outer = int(22 + pulse * 6)
        alpha   = int(160 + pulse * 95)
        ov2 = canvas.copy()
        cv2.circle(ov2, (CAM_W-35, cam_y+CAM_H-35), r_outer,
                   (50,50,220), -1, cv2.LINE_AA)
        cv2.addWeighted(ov2, alpha/255, canvas, 1-alpha/255, 0, canvas)
        cv2.circle(canvas, (CAM_W-35, cam_y+CAM_H-35), 12,
                   (50,50,220), -1, cv2.LINE_AA)
        text_center(canvas, "REC", CAM_W-35, cam_y+CAM_H-31, 0.32, C_WHITE, True)

    # Paused overlay
    if state == "countdown" and countdown_paused:
        ov3 = canvas[cam_y:cam_y+CAM_H, 0:CAM_W].copy()
        ov3[:] = (0,0,0)
        cv2.addWeighted(ov3, 0.45,
                        canvas[cam_y:cam_y+CAM_H, 0:CAM_W], 0.55, 0,
                        canvas[cam_y:cam_y+CAM_H, 0:CAM_W])
        text_center(canvas, "HAND LOST — PAUSED",
                    CAM_W//2, cam_y+CAM_H//2, 0.8, C_AMBER, True)

    # ── Countdown overlay ─────────────────────────────────────────────────────
    if state == "countdown" and not countdown_paused:
        frac = 1.0 - (countdown_left / COUNTDOWN_SECS)
        arc_progress(canvas, CAM_W//2, cam_y+CAM_H//2, 55, frac, C_AMBER, 8)
        lbl = str(countdown_left) if countdown_left > 0 else "GO"
        text_center(canvas, lbl, CAM_W//2, cam_y+CAM_H//2+16,
                    1.8, C_AMBER, True)

    # ── Recording progress bar (bottom of camera) ─────────────────────────────
    if state == "recording":
        frac = len(sequence) / SEQ_LEN
        bar_y = cam_y + CAM_H - 6
        cv2.rectangle(canvas,(0,bar_y),(CAM_W,bar_y+6), C_DIM2, -1)
        cv2.rectangle(canvas,(0,bar_y),(int(CAM_W*frac),bar_y+6), C_PURPLE, -1)

    # ── TOP HUD strip (over camera) ───────────────────────────────────────────
    # Dark semi-transparent bar
    hud = canvas[cam_y:cam_y+46, 0:CAM_W].copy()
    hud[:] = (0,0,0)
    cv2.addWeighted(hud, 0.55, canvas[cam_y:cam_y+46, 0:CAM_W], 0.45, 0,
                    canvas[cam_y:cam_y+46, 0:CAM_W])

    # Sign name
    weak_tag = "  ⚠ WEAK" if is_weak(sign) else ""
    text(canvas, sign.upper() + weak_tag, 14, cam_y+30,
         scale=1.0, color=C_CYAN, bold=True)

    # Sign counter
    idx_str = f"{sign_idx+1} / {len(SIGNS_TO_COLLECT)}"
    text(canvas, idx_str, CAM_W-120, cam_y+30, 0.5, C_DIM)

    # Hand dots
    lh_col = C_GREEN  if hand_status['left']  else C_DIM2
    rh_col = C_GREEN  if hand_status['right'] else C_DIM2
    cv2.circle(canvas, (CAM_W-155, cam_y+22), 7, lh_col, -1, cv2.LINE_AA)
    cv2.circle(canvas, (CAM_W-140, cam_y+22), 7, rh_col, -1, cv2.LINE_AA)
    text(canvas, "L", CAM_W-159, cam_y+27, 0.3, C_BG)
    text(canvas, "R", CAM_W-144, cam_y+27, 0.3, C_BG)

    if HAND_HINTS.get(sign, False) and not (hand_status['left'] and hand_status['right']):
        text(canvas, "↑ both hands", 14, cam_y+CAM_H-14, 0.45, C_AMBER)

    # ── RIGHT PANEL ───────────────────────────────────────────────────────────
    PX   = PANEL_X + 12
    PW   = PANEL_W - 24
    py   = 12

    # Card: Sample Progress ───────────────────────────────────────────────────
    card_h = 92
    filled_rect(canvas, PANEL_X+6, py, PANEL_X+6+PW, py+card_h, C_PANEL, 12)
    outline_rect(canvas, PANEL_X+6, py, PANEL_X+6+PW, py+card_h, C_BORDER, 12, 1)

    text(canvas, "SAMPLE PROGRESS", PX, py+18, 0.38, C_DIM)

    frac_s   = min(count / TARGET_PER_SIGN, 1.0)
    bar_col  = C_GREEN if count >= TARGET_PER_SIGN else C_CYAN
    hbar(canvas, PX, py+26, PW-4, 10, frac_s, bar_col, r=5)

    pct_str = f"{int(frac_s*100)}%"
    text(canvas, pct_str, PX+PW-40, py+22, 0.45, bar_col)

    count_str = f"{count}"
    text(canvas, count_str, PX, py+56, 0.9, C_WHITE, True)
    text(canvas, f"/ {TARGET_PER_SIGN} target", PX+52, py+56, 0.42, C_DIM)

    # Small arc on the right
    arc_progress(canvas, PANEL_X+6+PW-28, py+50, 22, frac_s, bar_col, 5)

    py += card_h + 10

    # Card: AI Prediction ─────────────────────────────────────────────────────
    ai_h = 155
    filled_rect(canvas, PANEL_X+6, py, PANEL_X+6+PW, py+ai_h, C_PANEL, 12)
    outline_rect(canvas, PANEL_X+6, py, PANEL_X+6+PW, py+ai_h, C_BORDER, 12, 1)

    text(canvas, "AI PREDICTION", PX, py+18, 0.38, C_DIM)

    if preds is not None and MODEL_READY and state == "preview":
        top3       = np.argsort(preds)[-3:][::-1]
        main_conf  = float(preds[top3[0]])
        main_label = str(labels[top3[0]])

        # Confidence bar (big)
        c_col = C_GREEN if stable_pred else C_AMBER
        hbar(canvas, PX, py+26, PW-4, 14, main_conf, c_col, r=6)

        # Stability badge
        badge_col  = C_GREEN if stable_pred else C_AMBER
        badge_text = "STABLE" if stable_pred else "UNSTABLE"
        bw = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)[0][0]+12
        filled_rect(canvas, PX+PW-bw-2, py+24, PX+PW, py+40,
                    (int(badge_col[0]*0.2), int(badge_col[1]*0.2), int(badge_col[2]*0.2)), 4)
        text(canvas, badge_text, PX+PW-bw+2, py+36, 0.38, badge_col)

        # Main prediction large label
        match_col = C_GREEN if main_label == sign else C_WHITE
        text(canvas, main_label.upper(), PX, py+70, 0.9, match_col, True)
        text(canvas, f"{main_conf:.0%}", PX+PW-56, py+70, 0.75, c_col, True)

        # Threshold label
        text(canvas, f"thresh {conf_threshold:.2f}", PX, py+88, 0.35, C_DIM)

        # Top-3 list
        for rank, idx in enumerate(top3):
            ry   = py+105 + rank*16
            lbl  = str(labels[idx])
            conf = float(preds[idx])
            is_match = lbl == sign
            row_col  = C_GREEN if is_match else C_DIM
            marker   = "✓" if is_match else " "
            hbar(canvas, PX, ry, PW-60, 8, conf,
                 (int(row_col[0]*0.5), int(row_col[1]*0.5), int(row_col[2]*0.5)), r=3)
            text(canvas, f"{marker} {lbl}", PX+4, ry+7, 0.38, row_col)
            text(canvas, f"{conf:.0%}", PX+PW-44, ry+7, 0.38, row_col)
    elif not MODEL_READY:
        text(canvas, "no model loaded", PX, py+65, 0.45, C_DIM)
    else:
        text(canvas, "record a sign", PX, py+65, 0.45, C_DIM)
        text(canvas, "to see prediction", PX, py+85, 0.4, C_DIM2)

    # Stability warning overlay on prediction card
    if state == "preview" and not stability.is_clean:
        filled_rect(canvas, PANEL_X+6, py+ai_h-22, PANEL_X+6+PW, py+ai_h, C_RED, 4)
        text(canvas, f"⚠ track {int(stability.coverage*100)}%  {stability.dropout_events} drop — consider discard",
             PX, py+ai_h-8, 0.35, C_WHITE)

    py += ai_h + 10

    # Card: Tracking Quality ──────────────────────────────────────────────────
    trk_h = 62
    filled_rect(canvas, PANEL_X+6, py, PANEL_X+6+PW, py+trk_h, C_PANEL, 12)
    outline_rect(canvas, PANEL_X+6, py, PANEL_X+6+PW, py+trk_h, C_BORDER, 12, 1)

    text(canvas, "TRACKING", PX, py+18, 0.38, C_DIM)

    cov      = stability.coverage if state in ("recording","preview") else 1.0
    drops    = stability.dropout_events if state in ("recording","preview") else 0
    trk_col  = C_GREEN if cov >= 0.8 else C_AMBER
    hbar(canvas, PX, py+26, PW-80, 10, cov, trk_col, r=4)
    text(canvas, f"{int(cov*100)}%", PX+PW-76, py+36, 0.5, trk_col)
    drop_col = C_DIM if drops == 0 else C_RED
    text(canvas, f"{drops} drop{'s' if drops!=1 else ''}", PX+PW-40, py+36, 0.35, drop_col)

    # Hand presence icon
    dot_col = C_GREEN if hand_present else C_RED
    cv2.circle(canvas, (PX+PW-76, py+18), 5, dot_col, -1, cv2.LINE_AA)

    py += trk_h + 10

    # Card: Nearby Signs progress ─────────────────────────────────────────────
    nearby_h = 118
    filled_rect(canvas, PANEL_X+6, py, PANEL_X+6+PW, py+nearby_h, C_PANEL, 12)
    outline_rect(canvas, PANEL_X+6, py, PANEL_X+6+PW, py+nearby_h, C_BORDER, 12, 1)

    text(canvas, "QUEUE", PX, py+18, 0.38, C_DIM)

    visible = []
    for offset in range(-1, 5):
        idx = (sign_idx + offset) % len(SIGNS_TO_COLLECT)
        visible.append((idx, SIGNS_TO_COLLECT[idx], offset == 0))
        if len(visible) == 5: break

    for row, (idx, s, is_current) in enumerate(visible):
        ry   = py + 28 + row * 18
        cnt  = count_samples(s)
        frac = min(cnt / TARGET_PER_SIGN, 1.0)
        rc   = C_CYAN if is_current else C_DIM
        # mini bar
        hbar(canvas, PX, ry, 50, 8, frac,
             C_GREEN if frac >= 1 else (C_CYAN if is_current else C_DIM2), r=3)
        marker = "▶" if is_current else " "
        text(canvas, f"{marker} {s[:11]}", PX+58, ry+8,
             0.42 if is_current else 0.38, rc, is_current)
        text(canvas, f"{cnt}", PX+PW-24, ry+8, 0.35, rc)

    py += nearby_h + 10

    # Card: Controls ──────────────────────────────────────────────────────────
    ctrl_h = WIN_H - py - 12
    if ctrl_h > 30:
        filled_rect(canvas, PANEL_X+6, py, PANEL_X+6+PW, py+ctrl_h, C_PANEL, 12)
        outline_rect(canvas, PANEL_X+6, py, PANEL_X+6+PW, py+ctrl_h, C_BORDER, 12, 1)
        text(canvas, "CONTROLS", PX, py+18, 0.38, C_DIM)
        keys = [
            ("SPACE", "record"),
            ("S",     "save"),
            ("D",     "discard"),
            ("N / P", "next / prev"),
            ("R",     "replay"),
            ("F",     "force save"),
            ("+/-",   "threshold"),
            ("Q",     "quit"),
        ]
        col_offset = 0
        for i, (k, v) in enumerate(keys):
            ky = py + 32 + (i % 4) * 16
            kx = PX + (i // 4) * (PW // 2)
            filled_rect(canvas, kx, ky-10, kx+28, ky+3, C_PANEL2, 3)
            text(canvas, k, kx+3, ky, 0.32, C_CYAN)
            text(canvas, v, kx+32, ky, 0.32, C_DIM)

    # ── BOTTOM BUTTON BAR ─────────────────────────────────────────────────────
    _draw_buttons(canvas, state, conf_threshold)

    # ── State message (bottom of camera) ──────────────────────────────────────
    state_msgs = {
        "idle":      ("SPACE  or  RECORD  to  begin", C_DIM),
        "countdown": ("", C_AMBER),          # handled by arc overlay above
        "recording": (f"capturing  {len(sequence)} / {SEQ_LEN}", C_PURPLE),
        "preview":   ("S = save     D = discard     R = replay     F = force", C_CYAN),
        "done":      (f"{sign.upper()} complete !   N = next", C_GREEN),
    }
    msg, mc = state_msgs.get(state, ("", C_WHITE))
    if msg:
        # dark strip at bottom of camera
        strip_y = cam_y + CAM_H - 30
        ov4 = canvas[strip_y:cam_y+CAM_H, 0:CAM_W].copy()
        ov4[:] = (0,0,0)
        cv2.addWeighted(ov4, 0.55,
                        canvas[strip_y:cam_y+CAM_H, 0:CAM_W], 0.45, 0,
                        canvas[strip_y:cam_y+CAM_H, 0:CAM_W])
        text_center(canvas, msg, CAM_W//2, cam_y+CAM_H-10, 0.48, mc)

    # threshold chip (top-right of camera)
    text(canvas, f"⊕ {conf_threshold:.2f}", CAM_W-68, cam_y+CAM_H-48, 0.38, C_DIM)


def _draw_buttons(canvas, state, conf_threshold):
    """Draw the action button row across the bottom of the canvas."""
    BH    = 36
    BY    = WIN_H - BH - 8
    bx    = 8
    gap   = 6
    specs = [
        # (label, w, style, enabled_states)
        ("RECORD",   96, "rec",     {"idle","done"}),
        ("SAVE",     80, "save",    {"preview"}),
        ("DISCARD",  88, "dis",     {"preview"}),
        ("◀ PREV",   80, "nav",     None),   # always
        ("NEXT ▶",   80, "nav",     None),
        ("REPLAY",   80, "rep",     {"preview"}),
    ]
    for label, bw, style, en_states in specs:
        enabled = (en_states is None) or (state in en_states)
        # colours
        if not enabled:
            bc, tc = C_DIM2, C_DIM
        elif style == "rec":
            bc, tc = (50,50,200), C_WHITE
        elif style == "save":
            bc, tc = (20,120,40), C_WHITE
        elif style == "dis":
            bc, tc = (40,40,130), C_WHITE
        elif style == "rep":
            bc, tc = (120,60,160), C_WHITE
        else:
            bc, tc = (50,60,80), C_WHITE

        filled_rect(canvas, bx, BY, bx+bw, BY+BH, bc, 8)
        if enabled:
            outline_rect(canvas, bx, BY, bx+bw, BY+BH,
                         tuple(min(255,c+60) for c in bc), 8, 1)
        tw = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0][0]
        text(canvas, label, bx+(bw-tw)//2, BY+BH-11, 0.45, tc)
        bx += bw + gap


# ── CAMERA INIT ───────────────────────────────────────────────────────────────
def init_camera(attempts=5):
    for i in range(attempts):
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,  720)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
            cap.set(cv2.CAP_PROP_FPS,          30)
            cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)

            # Warm-up: drain stale frames
            for _ in range(10):
                cap.read()

            # Verify we actually get a frame
            ret, test = cap.read()
            if ret and test is not None:
                print(f"✓ Camera opened (attempt {i+1})")
                return cap
            else:
                cap.release()
                print(f"  Camera opened but no frame (attempt {i+1}), retrying...")

        time.sleep(1)
    raise RuntimeError("Camera unavailable")

for s in SIGNS_TO_COLLECT:
    os.makedirs(os.path.join(SAVE_DIR, s), exist_ok=True)

cap = init_camera()

# ── STATE ─────────────────────────────────────────────────────────────────────
state            = "idle"
sequence         = []
preds            = None
stable_pred      = False
sign_index       = 0
start_time       = 0.0
countdown_left   = 0
clicked          = None
countdown_paused = False
conf_threshold   = CONF_THRESHOLD
hand_status      = {'left': False, 'right': False}
_pulse_t         = 0.0

while sign_index < len(SIGNS_TO_COLLECT) and \
      len([f for f in os.listdir(os.path.join(SAVE_DIR, SIGNS_TO_COLLECT[sign_index]))
           if f.endswith('.npy')]) >= MAX_PER_SIGN:
    sign_index += 1

def count_samples(sign):
    p = os.path.join(SAVE_DIR, sign)
    return len([f for f in os.listdir(p) if f.endswith('.npy')]) if os.path.exists(p) else 0

def save_sequence(sign, seq, forced=False):
    p = os.path.join(SAVE_DIR, sign); os.makedirs(p, exist_ok=True)
    n = count_samples(sign)
    suf = "_forced" if forced else ""
    fn = os.path.join(p, f"{sign}_{n+1:03d}{suf}.npy")
    np.save(fn, np.array(seq, dtype=np.float32))
    print(f"  Saved: {fn}")
    return n + 1

def replay_sequence(seq, sname):
    win = f"Replay — {sname}"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 640, 480)
    cv2.setWindowProperty("ASL Recorder — Premium", cv2.WND_PROP_TOPMOST, 0)
    blank = np.zeros((480,640,3), dtype=np.uint8)
    for i, kp in enumerate(seq):
        img = blank.copy()
        lh  = kp[:63].reshape(21,3)
        rh  = kp[63:126].reshape(21,3)
        ps  = kp[126:].reshape(33,3)
        def _d(pts,c,conns):
            for x,y,z in pts:
                cv2.circle(img,(int(x*640),int(y*480)),3,c,-1)
            for s,e in conns:
                cv2.line(img,(int(pts[s][0]*640),int(pts[s][1]*480)),
                             (int(pts[e][0]*640),int(pts[e][1]*480)),c,1)
        if np.any(lh): _d(lh,(0,230,180),mp_holistic.HAND_CONNECTIONS)
        if np.any(rh): _d(rh,(0,180,230),mp_holistic.HAND_CONNECTIONS)
        if np.any(ps): _d(ps,(40,160,200),mp_holistic.POSE_CONNECTIONS)
        cv2.putText(img,f"Frame {i+1}/{SEQ_LEN}",(10,30),
                    cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)
        cv2.imshow(win,img)
        if cv2.waitKey(100)&0xFF==ord('q'): break
    cv2.destroyWindow(win)
    cv2.setWindowProperty("ASL Recorder — Premium", cv2.WND_PROP_TOPMOST, 1)

def on_mouse(event, x, y, flags, param):
    global clicked

    if event == cv2.EVENT_LBUTTONDOWN:
        # convert to canvas coordinates
        x = int(x * WIN_W / max(cv2.getWindowImageRect("ASL Recorder — Premium")[2], 1))
        y = int(y * WIN_H / max(cv2.getWindowImageRect("ASL Recorder — Premium")[3], 1))

        clicked = (x, y)
cv2.namedWindow("ASL Recorder — Premium", cv2.WINDOW_NORMAL)
cv2.resizeWindow("ASL Recorder — Premium", WIN_W, WIN_H)
cv2.setMouseCallback("ASL Recorder — Premium", on_mouse)

# ── ACTIONS ───────────────────────────────────────────────────────────────────
def action_record():
    global state,sequence,preds,stable_pred,start_time,countdown_paused
    sequence=[]; preds=None; stable_pred=False
    state="countdown"; start_time=time.time(); countdown_paused=False
    smoother.reset(); stability.reset(); beep()

def action_save(sign, forced=False):
    global state
    n = save_sequence(sign, sequence, forced)
    if MODEL_READY and preds is not None:
        update_weak_sign(sign, float(np.max(preds)), forced)
    state = "done" if n >= MAX_PER_SIGN else "idle"

def action_discard():
    global state,sequence,preds,stable_pred
    sequence=[]; preds=None; stable_pred=False; state="idle"
    print("  Discarded")

def _skip(idx, direction):
    for _ in range(len(SIGNS_TO_COLLECT)):
        idx = (idx + direction) % len(SIGNS_TO_COLLECT)
        if count_samples(SIGNS_TO_COLLECT[idx]) < MAX_PER_SIGN:
            return idx
    return idx

def action_next():
    global sign_index,state,sequence,preds,stable_pred
    sign_index = _skip(sign_index, +1)
    state="idle"; sequence=[]; preds=None; stable_pred=False

def action_prev():
    global sign_index,state,sequence,preds,stable_pred
    sign_index = _skip(sign_index, -1)
    state="idle"; sequence=[]; preds=None; stable_pred=False

# Button hit regions (must match _draw_buttons layout)
_BTN_BY  = WIN_H - 36 - 8
_BTN_GAP = 6
_BTN_DEFS = [
    ("RECORD",  96, "rec"),
    ("SAVE",    80, "save"),
    ("DISCARD", 88, "dis"),
    ("PREV",    80, "nav"),
    ("NEXT",    80, "nav"),
    ("REPLAY",  80, "rep"),
]
def _btn_rects():
    rects = []; bx = 8
    for lbl, bw, _ in _BTN_DEFS:
        rects.append((bx, _BTN_BY, bx+bw, _BTN_BY+36, lbl))
        bx += bw + _BTN_GAP
    return rects

# ── MAIN LOOP ─────────────────────────────────────────────────────────────────
canvas = make_canvas()
print("ASL Recorder — Premium Edition")
print("SPACE=record  S=save  D=discard  N=next  P=prev  R=replay  F=force  +/-=thresh  Q=quit")

# WITH this
fail_count = 0
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        fail_count += 1
        if fail_count > 5:
            print("Camera lost — quitting")
            break
        time.sleep(0.5)
        continue
    fail_count = 0  # reset on success

    frame = cv2.flip(frame, 1)
    rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb.flags.writeable = False
    results = holistic.process(rgb)
    rgb.flags.writeable = True

    hand_status['left']  = results.left_hand_landmarks  is not None
    hand_status['right'] = results.right_hand_landmarks is not None
    draw_landmarks_premium(frame, results)

    sign  = SIGNS_TO_COLLECT[sign_index]
    count = count_samples(sign)
    key   = cv2.waitKey(10) & 0xFF

    # ── Input handling ────────────────────────────────────────────────────────
    if clicked:
        cx, cy = clicked
        for x1,y1,x2,y2,lbl in _btn_rects():
            if x1<cx<x2 and y1<cy<y2:
                if lbl=="RECORD"  and state in ("idle","done"): action_record()
                if lbl=="SAVE"    and state=="preview":          action_save(sign)
                if lbl=="DISCARD" and state=="preview":          action_discard()
                if lbl=="PREV":                                   action_prev()
                if lbl=="NEXT":                                   action_next()
                if lbl=="REPLAY"  and state=="preview" and sequence:
                    threading.Thread(target=replay_sequence,
                                     args=(sequence,sign),daemon=True).start()
        clicked = None

    if key==ord(' ') and state in("idle","done"):  action_record()
    if key==ord('s') and state=="preview":          action_save(sign)
    if key==ord('d') and state=="preview":          action_discard()
    if key==ord('n'):                               action_next()
    if key==ord('p'):                               action_prev()
    if key==ord('r') and state=="preview" and sequence:
        threading.Thread(target=replay_sequence,args=(sequence,sign),daemon=True).start()
    if key==ord('f') and state=="preview":
        action_save(sign,forced=True); print("  Force saved")
    if key==ord('q'): break
    if key in(ord('+'),ord('=')):  conf_threshold=min(0.95,conf_threshold+0.05)
    if key==ord('-'):               conf_threshold=max(0.30,conf_threshold-0.05)

    hand_present = hand_status['left'] or hand_status['right']

    # ── State machine ─────────────────────────────────────────────────────────
    if state=="countdown":
        if not hand_present and not countdown_paused:
            countdown_paused=True; pause_start=time.time()
        elif hand_present and countdown_paused:
            start_time+=time.time()-pause_start; countdown_paused=False
        if not countdown_paused:
            elapsed=time.time()-start_time
            countdown_left=max(0,COUNTDOWN_SECS-int(elapsed))
            if elapsed>=COUNTDOWN_SECS:
                state="recording"; sequence=[]
                smoother.reset(); stability.reset(); beep()

    elif state=="recording":
        stability.update(hand_present)
        _pulse_t += 0.033
        kp = smoother.smooth(results) if hand_present else np.zeros(KEYPOINT_DIM,np.float32)
        sequence.append(kp)
        if len(sequence) == SEQ_LEN:

            # Reject unstable tracking
            if not stability.is_clean:
                print("  Tracking unstable — try again")
                state = "idle"
                continue

            seq_arr = np.array(sequence, np.float32)

            # Reject empty / weak movement
            if np.std(seq_arr) < MIN_STD_THRESHOLD:
                print("  No movement — try again")
                state = "idle"

            else:
                if MODEL_READY:

                    seq_norm = (seq_arr - mu) / sigma

                    preds = model.predict(
                        np.expand_dims(seq_norm, 0),
                        verbose=0
                    )[0]

                    stable_pred = np.max(preds) > conf_threshold

                state = "preview"
                if not stability.is_clean:
                    print(f"  ⚠ Track {int(stability.coverage*100)}% "
                          f"{stability.dropout_events} drop(s) — consider discard")

    # ── Render ────────────────────────────────────────────────────────────────
    canvas[:] = C_BG
    render_ui(canvas, frame, sign, sign_index, count,
              state, sequence, preds, stable_pred,
              countdown_left, countdown_paused,
              hand_status, conf_threshold, _pulse_t)

    cv2.imshow("ASL Recorder — Premium", canvas)

cap.release()
cv2.destroyAllWindows()
print("\n✓ Session ended. Run the training notebook next.")
