import av
import base64
import cv2
import difflib
import joblib
import mediapipe as mp
import numpy as np
import os
import queue
import streamlit as st
import streamlit.components.v1 as components
from streamlit_webrtc import webrtc_streamer, WebRtcMode
from wordfreq import top_n_list

# ==========================================
# PAGE CONFIG & STATE INITIALIZATION
# ==========================================
st.set_page_config(
    page_title="SigNify - Real-Time Gesture Translation",
    page_icon="logo.png" if os.path.exists("logo.png") else "🤟",
    layout="wide",
    initial_sidebar_state="expanded",
)

defaults = {
    "transcript": "",
    "current_word": "",
    "confidence": 0,
    "last_gesture": "Sign In to Start Translating...",
    "speak_queue": "",
    "beep_freq": 0,
}
for key, val in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = val

# ==========================================
# HELPER: BASE64 IMAGE LOADER FOR HTML/CSS
# ==========================================
def get_base64_img(path):
    if not os.path.exists(path):
        return ""
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()

logo_b64 = get_base64_img("logo.png")

# ==========================================
# CUSTOM GLASSMORPHISM CSS (PORTED FROM style.css)
# ==========================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    :root {
        --bg-color: #0b0e17;
        --card-bg: rgba(20, 26, 43, 0.75);
        --border-color: rgba(0, 230, 118, 0.18);
        --border-hover: rgba(0, 230, 118, 0.45);
        --accent-color: #00e676;
        --accent-blue: #00b0ff;
        --text-main: #ffffff;
        --text-muted: #8b9bb4;
    }

    html, body, [class*="css"], .stApp {
        font-family: 'Inter', sans-serif !important;
        background-color: var(--bg-color) !important;
        color: var(--text-main) !important;
    }

    header[data-testid="stHeader"] {
        background: transparent !important;
    }
    footer {visibility: hidden;}

    .block-container {
        padding-top: 1.5rem !important;
        padding-bottom: 2rem !important;
        max-width: 1120px !important;
    }

    section[data-testid="stSidebar"] {
        background-color: rgba(15, 20, 32, 0.95) !important;
        border-right: 1px solid rgba(255, 255, 255, 0.06) !important;
    }

    .window-dots {
        display: flex;
        gap: 7px;
        margin-bottom: 18px;
    }
    .dot { width: 11px; height: 11px; border-radius: 50%; display: inline-block; }
    .dot.red { background: #ff5f56; }
    .dot.yellow { background: #ffbd2e; }
    .dot.green { background: #27c93f; }

    /* Profile Card in Sidebar */
    .user-profile-box {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 10px 12px;
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(0, 230, 118, 0.25);
        border-radius: 12px;
        margin-bottom: 12px;
    }
    .avatar-ring {
        width: 38px;
        height: 38px;
        border-radius: 50%;
        padding: 2px;
        background: linear-gradient(135deg, #00e676, #2979ff);
        flex-shrink: 0;
    }
    .avatar-ring img {
        width: 100%;
        height: 100%;
        border-radius: 50%;
        object-fit: cover;
    }
    .user-meta {
        overflow: hidden;
    }
    .user-name {
        font-size: 13px;
        font-weight: 600;
        color: #ffffff;
        white-space: nowrap;
        text-overflow: ellipsis;
        overflow: hidden;
    }
    .user-email {
        font-size: 11px;
        color: #8b9bb4;
        white-space: nowrap;
        text-overflow: ellipsis;
        overflow: hidden;
    }

    /* Brand Header */
    .app-header {
        margin-bottom: 20px;
    }
    .header-brand-title {
        display: flex;
        align-items: center;
        gap: 14px;
    }
    .header-logo {
        width: 40px;
        height: 40px;
        object-fit: contain;
        border-radius: 8px;
        filter: drop-shadow(0 0 8px rgba(0, 230, 118, 0.35));
    }
    .app-header h1 {
        font-size: 30px !important;
        font-weight: 700 !important;
        margin: 0 !important;
        padding: 0 !important;
        background: linear-gradient(90deg, #00e676, #00b0ff);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .app-header p {
        color: var(--text-muted);
        font-size: 14px;
        margin-top: 4px;
    }

    /* Glassmorphism Cards */
    .glass-card {
        background: var(--card-bg);
        backdrop-filter: blur(16px);
        border: 1px solid var(--border-color);
        border-radius: 16px;
        padding: 20px;
        margin-bottom: 16px;
        transition: border-color 0.3s ease;
    }
    .glass-card:hover {
        border-color: var(--border-hover);
    }
    .card-label {
        font-size: 12px;
        text-transform: uppercase;
        color: var(--text-muted);
        letter-spacing: 0.8px;
        font-weight: 600;
        margin-bottom: 10px;
    }

    /* Locked Camera Overlay Card */
    .locked-cam-card {
        background: rgba(15, 20, 32, 0.9);
        border: 1px dashed rgba(0, 230, 118, 0.35);
        border-radius: 16px;
        height: 340px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
        text-align: center;
        padding: 24px;
        margin-bottom: 16px;
    }

    /* Transcript Display */
    .transcript-display {
        display: flex;
        align-items: center;
        gap: 12px;
        min-height: 44px;
    }
    .symbol {
        font-size: 28px;
        color: var(--accent-color);
        font-weight: bold;
    }
    .transcript-text {
        font-size: 24px;
        font-weight: 700;
        color: #ffffff;
        letter-spacing: 0.5px;
        word-break: break-word;
    }
    .transcript-subtext {
        font-size: 12px;
        color: var(--text-muted);
        margin-top: 8px;
    }

    /* SVG Circular Confidence Ring */
    .analytics-card {
        display: flex;
        flex-direction: column;
        align-items: center;
        text-align: center;
    }
    .gauge-wrapper {
        position: relative;
        width: 120px;
        height: 120px;
        display: flex;
        justify-content: center;
        align-items: center;
        margin: 10px auto 16px auto;
    }
    .confidence-ring {
        transform: rotate(-90deg);
    }
    .ring-bg {
        fill: none;
        stroke: rgba(255, 255, 255, 0.06);
        stroke-width: 8;
    }
    .ring-fill {
        fill: none;
        stroke: #00e676;
        stroke-width: 8;
        stroke-dasharray: 314.16;
        stroke-linecap: round;
        transition: stroke-dashoffset 0.3s ease;
    }
    .gauge-value {
        position: absolute;
        font-size: 22px;
        font-weight: 700;
        color: #ffffff;
    }
    .status-badge {
        background: rgba(0, 230, 118, 0.1);
        color: var(--accent-color);
        border: 1px solid rgba(0, 230, 118, 0.25);
        padding: 8px 16px;
        border-radius: 20px;
        font-size: 13px;
        font-weight: 500;
        width: 100%;
    }

    div.stButton > button {
        background: rgba(255, 255, 255, 0.05) !important;
        color: #ffffff !important;
        border: 1px solid rgba(255, 255, 255, 0.12) !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        transition: all 0.2s ease !important;
    }
    div.stButton > button:hover {
        border-color: #00e676 !important;
        color: #00e676 !important;
        background: rgba(0, 230, 118, 0.1) !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# SAFE AUTH CHECK (FALLS BACK GRACEFULLY IF SECRETS UNSET)
# ==========================================
def check_auth_state():
    try:
        is_logged_in = bool(getattr(st.user, "is_logged_in", False))
        user_info = {
            "name": getattr(st.user, "name", "User"),
            "email": getattr(st.user, "email", ""),
            "picture": getattr(st.user, "picture", ""),
        }
        return True, is_logged_in, user_info
    except Exception:
        # Secrets [auth] not configured yet; fail safely without crashing
        return False, False, {}

auth_configured, is_logged_in, current_user = check_auth_state()

# ==========================================
# CACHED MODELS & DICTIONARY
# ==========================================
@st.cache_resource
def load_assets():
    pkl_path = "gesture_model.pkl" if os.path.exists("gesture_model.pkl") else "gesture-model.pkl"
    clf = joblib.load(pkl_path)

    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=1,
    )
    landmarker = HandLandmarker.create_from_options(options)
    return clf, landmarker

@st.cache_data
def load_dictionary():
    return [w.upper() for w in top_n_list("en", 25000) if w.isalpha()]

clf, landmarker = load_assets()
DICTIONARY = load_dictionary()

def get_word_suggestions(prefix, top_k=3):
    if not prefix:
        return []
    prefix = prefix.upper()
    exact_matches = [w for w in DICTIONARY if w.startswith(prefix) and w != prefix]
    if len(exact_matches) >= top_k:
        return exact_matches[:top_k]
    close_matches = difflib.get_close_matches(prefix, DICTIONARY, n=top_k, cutoff=0.6)
    return list(dict.fromkeys(exact_matches + close_matches))[:top_k]

# ==========================================
# FEATURE EXTRACTION PIPELINE
# ==========================================
def extract_features(landmarks, img_w, img_h):
    coords = np.array([[lm.x, lm.y, lm.z] for lm in landmarks])
    coords[:, 0] *= (img_w / img_h)

    wrist = coords[0]
    coords = coords - wrist

    max_val = np.max(np.abs(coords))
    if max_val > 0:
        coords = coords / max_val

    raw_features = coords.flatten()
    joints = coords.reshape(1, 21, 3)

    distances = []
    fingertip_indices = [4, 8, 12, 16, 20]

    for tip in fingertip_indices:
        distances.append(np.linalg.norm(joints[:, tip, :] - joints[:, 0, :], axis=1))

    for i in range(len(fingertip_indices) - 1):
        distances.append(
            np.linalg.norm(joints[:, fingertip_indices[i], :] - joints[:, fingertip_indices[i + 1], :], axis=1)
        )

    distances.append(np.linalg.norm(joints[:, 4, :] - joints[:, 8, :], axis=1))
    distances.append(np.linalg.norm(joints[:, 4, :] - joints[:, 12, :], axis=1))

    extra_features = np.column_stack(distances).flatten()
    return np.hstack((raw_features, extra_features)).reshape(1, -1)

# ==========================================
# ASL GESTURE REFERENCE MODAL (2 TABS)
# ==========================================
@st.dialog("🖐️ ASL Gesture Reference", width="large")
def show_gestures_modal():
    tab_letters, tab_digits = st.tabs(["A – Z (Letters)", "0 – 9 (Digits)"])

    with tab_letters:
        if os.path.exists("asl_sign_language_letters.jpg"):
            st.image("asl_sign_language_letters.jpg", use_container_width=True)
        else:
            st.warning("Upload `asl_sign_language_letters.jpg` to your GitHub repo to view the letters chart.")

    with tab_digits:
        if os.path.exists("digits_sign_language.jpg"):
            st.image("digits_sign_language.jpg", use_container_width=True)
        else:
            st.warning("Upload `digits_sign_language.jpg` to your GitHub repo to view the digits chart.")

# ==========================================
# SIDEBAR NAVIGATION (MAC DOTS + GESTURES + CONTROLS + GOOGLE PROFILE)
# ==========================================
with st.sidebar:
    st.markdown(
        """
        <div class="window-dots">
            <span class="dot red"></span>
            <span class="dot yellow"></span>
            <span class="dot green"></span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if logo_b64:
        st.markdown(
            f'<div style="text-align:center; margin-bottom:14px;"><img src="data:image/png;base64,{logo_b64}" width="64" style="border-radius:12px;"></div>',
            unsafe_allow_html=True,
        )

    if st.button("🖐️ Gestures Reference", use_container_width=True):
        show_gestures_modal()

    st.divider()
    mode_choice = st.selectbox(
        "Recognition Mode",
        ["All Gestures (A-Z, 0-9)", "Letters & Symbols (A-Z)", "Numbers & Symbols (0-9)"],
    )
    conf_threshold = st.slider("Confidence Threshold", 0.20, 0.90, 0.45, 0.05)
    confirm_frames = st.slider("Hold Frames to Confirm", 3, 15, 6, 1)

    st.divider()
    # Google Account Profile & Sign-In / Sign-Out Section
    if auth_configured:
        if is_logged_in:
            avatar_url = current_user.get("picture") or "https://www.gravatar.com/avatar/?d=mp"
            st.markdown(
                f"""
                <div class="user-profile-box">
                    <div class="avatar-ring"><img src="{avatar_url}" alt="Avatar"></div>
                    <div class="user-meta">
                        <div class="user-name">{current_user.get("name")}</div>
                        <div class="user-email">{current_user.get("email")}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button("🚪 Sign Out", use_container_width=True):
                st.logout()
        else:
            if st.button("🔐 Sign In with Google", use_container_width=True):
                st.login()
    else:
        st.caption("Add `[auth]` in Streamlit Secrets to enable Google Sign-In.")

letters_set = {chr(i) for i in range(97, 123)}
numbers_set = {str(i) for i in range(11)}
symbols_set = {"space", "del", "."}

if "Letters" in mode_choice:
    allowed_classes = letters_set | symbols_set
elif "Numbers" in mode_choice:
    allowed_classes = numbers_set | symbols_set
else:
    allowed_classes = (letters_set | numbers_set | symbols_set) & set(clf.classes_)

# ==========================================
# APP HEADER (LOGO + GRADIENT TITLE)
# ==========================================
logo_html = f'<img src="data:image/png;base64,{logo_b64}" alt="SigNify Logo" class="header-logo">' if logo_b64 else ""
st.markdown(
    f"""
    <header class="app-header">
        <div class="header-brand-title">
            {logo_html}
            <h1>SigNify</h1>
        </div>
        <p>AI based Real-Time Sign Language to Speech Translation</p>
    </header>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# THREAD-SAFE VIDEO PROCESSOR
# ==========================================
if "result_queue" not in st.session_state:
    st.session_state.result_queue = queue.Queue()

result_queue = st.session_state.result_queue

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

class VideoProcessor:
    def __init__(self):
        self.last_appended = None
        self.candidate = None
        self.counter = 0

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        img = cv2.flip(img, 1)
        h, w, _ = img.shape

        rgb_frame = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = landmarker.detect(mp_image)

        if result.hand_landmarks:
            landmarks = result.hand_landmarks[0]
            pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]

            for start_idx, end_idx in HAND_CONNECTIONS:
                cv2.line(img, pts[start_idx], pts[end_idx], (0, 255, 0), 2)
            for cx, cy in pts:
                cv2.circle(img, (cx, cy), 4, (0, 0, 255), -1)

            features = extract_features(landmarks, w, h)
            probabilities = clf.predict_proba(features)[0]
            valid_indices = [i for i, c in enumerate(clf.classes_) if str(c).lower() in allowed_classes]

            if valid_indices:
                filtered_probs = probabilities[valid_indices]
                filtered_classes = clf.classes_[valid_indices]
                max_prob = float(np.max(filtered_probs))
                detected = str(filtered_classes[np.argmax(filtered_probs)]).lower()

                if max_prob >= conf_threshold:
                    if detected == self.candidate:
                        self.counter += 1
                    else:
                        self.candidate = detected
                        self.counter = 0

                    confirmed_gesture = None
                    if self.counter >= confirm_frames and detected != self.last_appended:
                        self.last_appended = detected
                        confirmed_gesture = detected

                    result_queue.put({
                        "prob": int(max_prob * 100),
                        "status": f"Gesture: {detected.upper()}",
                        "confirmed": confirmed_gesture,
                    })
                else:
                    self.counter = 0
                    result_queue.put({
                        "prob": int(max_prob * 100),
                        "status": "Scanning...",
                        "confirmed": None,
                    })
        else:
            self.last_appended = None
            self.candidate = None
            self.counter = 0
            result_queue.put({"prob": 0, "status": "No Hand Detected", "confirmed": None})

        return av.VideoFrame.from_ndarray(img, format="bgr24")

# ==========================================
# DASHBOARD GRID (GATED BY GOOGLE SIGN-IN)
# ==========================================
left_col, right_col = st.columns([2, 1], gap="large")

with left_col:
    if is_logged_in:
        webrtc_streamer(
            key="signify-stream",
            mode=WebRtcMode.SENDRECV,
            video_processor_factory=VideoProcessor,
            media_stream_constraints={"video": True, "audio": False},
            rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
            async_processing=True,
        )
    else:
        st.markdown(
            """
            <div class="locked-cam-card">
                <div style="font-size: 42px; margin-bottom: 12px;">🔒</div>
                <h3 style="color: #ffffff; margin-bottom: 6px;">Sign In Required</h3>
                <p style="color: #8b9bb4; font-size: 14px; max-width: 340px;">
                    Sign in with your Google account to unlock the live camera and start translating ASL gestures.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if auth_configured:
            if st.button("🔐 Sign In with Google to Start", key="main_login_btn", use_container_width=True):
                st.login()

@st.fragment(run_every=0.4)
def live_dashboard_panel():
    while not result_queue.empty():
        data = result_queue.get_nowait()
        st.session_state.confidence = data["prob"]
        st.session_state.last_gesture = data["status"]

        confirmed = data["confirmed"]
        if confirmed:
            if confirmed == "del":
                st.session_state.beep_freq = 440
                if st.session_state.current_word:
                    st.session_state.current_word = st.session_state.current_word[:-1]
                elif st.session_state.transcript:
                    st.session_state.transcript = st.session_state.transcript[:-1]
            elif confirmed == "space":
                st.session_state.beep_freq = 660
                if st.session_state.current_word:
                    st.session_state.transcript += st.session_state.current_word + " "
                    st.session_state.current_word = ""
            elif confirmed == ".":
                st.session_state.beep_freq = 1200
                if st.session_state.current_word:
                    st.session_state.transcript += st.session_state.current_word + ". "
                    st.session_state.current_word = ""
                st.session_state.speak_queue = st.session_state.transcript
            else:
                st.session_state.beep_freq = 880
                st.session_state.current_word += confirmed.upper()

    with left_col:
        st.markdown('<div class="glass-card"><div class="card-label">💡 Word Suggestions</div>', unsafe_allow_html=True)
        suggestions = get_word_suggestions(st.session_state.current_word, top_k=3)
        if suggestions:
            s_cols = st.columns(len(suggestions))
            for idx, word in enumerate(suggestions):
                if s_cols[idx].button(word, key=f"sug_{idx}", use_container_width=True):
                    st.session_state.transcript += word + " "
                    st.session_state.current_word = ""
                    st.session_state.beep_freq = 1000
                    st.rerun()
        else:
            st.markdown('<span style="font-size:13px; color:#8b9bb4;">Suggestions will appear here as you sign...</span>', unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

        full_display = f"{st.session_state.transcript}{st.session_state.current_word}"
        subtext = (
            f"Translating active input: {st.session_state.current_word}"
            if st.session_state.current_word
            else "Translating active inputs..."
        )
        st.markdown(
            f"""
            <div class="glass-card">
                <div class="card-label">📝 Transcript</div>
                <div class="transcript-display">
                    <span class="symbol">»</span>
                    <div class="transcript-text">{full_display}</div>
                </div>
                <div class="transcript-subtext">{subtext}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right_col:
        conf = st.session_state.confidence
        circumference = 314.16
        offset = circumference - ((conf / 100.0) * circumference)

        if not is_logged_in:
            status_label = "Sign In to Start Translating..."
        elif st.session_state.last_gesture == "Sign In to Start Translating...":
            status_label = f"Welcome, {current_user.get('name', 'User')}!"
        else:
            status_label = st.session_state.last_gesture

        st.markdown(
            f"""
            <div class="glass-card analytics-card">
                <div class="card-label">Gesture Confidence</div>
                <div class="gauge-wrapper">
                    <svg class="confidence-ring" width="120" height="120">
                        <circle class="ring-bg" cx="60" cy="60" r="50"></circle>
                        <circle class="ring-fill" cx="60" cy="60" r="50" style="stroke-dashoffset: {offset:.2f};"></circle>
                    </svg>
                    <div class="gauge-value">{conf}%</div>
                </div>
                <div class="status-badge">🖐️ {status_label}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.button("🔊 Speak Transcript", use_container_width=True):
            st.session_state.speak_queue = full_display

        if st.button("🗑️ Clear Text", use_container_width=True):
            st.session_state.transcript = ""
            st.session_state.current_word = ""
            st.session_state.beep_freq = 400
            st.rerun()

    js_snippets = ""
    if st.session_state.beep_freq > 0:
        freq = st.session_state.beep_freq
        st.session_state.beep_freq = 0
        js_snippets += f"""
        try {{
            const ctx = new (window.AudioContext || window.webkitAudioContext)();
            const osc = ctx.createOscillator();
            const gain = ctx.createGain();
            osc.frequency.value = {freq};
            gain.gain.setValueAtTime(0.12, ctx.currentTime);
            gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.08);
            osc.connect(gain); gain.connect(ctx.destination);
            osc.start(); osc.stop(ctx.currentTime + 0.08);
        }} catch(e) {{}}
        """

    if st.session_state.speak_queue.strip():
        text_to_read = st.session_state.speak_queue.replace('"', '\\"')
        st.session_state.speak_queue = ""
        js_snippets += f"""
        window.speechSynthesis.cancel();
        const msg = new SpeechSynthesisUtterance("{text_to_read}");
        window.speechSynthesis.speak(msg);
        """

    if js_snippets:
        components.html(f"<script>{js_snippets}</script>", height=0)

live_dashboard_panel()
