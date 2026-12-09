import av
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
st.set_page_config(page_title="SigNify - ASL Translator", page_icon="🤟", layout="wide")

if "transcript" not in st.session_state:
    st.session_state.transcript = ""
if "current_word" not in st.session_state:
    st.session_state.current_word = ""
if "confidence" not in st.session_state:
    st.session_state.confidence = 0
if "last_gesture" not in st.session_state:
    st.session_state.last_gesture = "None"
if "speak_queue" not in st.session_state:
    st.session_state.speak_queue = ""

# ==========================================
# CACHED MODELS & DICTIONARY
# ==========================================
@st.cache_resource
def load_assets():
    # Support both underscore and hyphen filenames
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
# EXACT FEATURE EXTRACTION FROM CLI APP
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
# GESTURE REFERENCE MODAL (@st.dialog)
# ==========================================
@st.dialog("ASL Gesture Reference Guide", width="large")
def show_gestures_modal():
    if os.path.exists("asl_reference.png"):
        st.image("asl_reference.png", use_container_width=True)
    else:
        st.info("Upload 'asl_reference.png' to your GitHub repo to display your custom ASL chart here.")

# ==========================================
# SIDEBAR CONTROLS
# ==========================================
with st.sidebar:
    st.title("🤟 SigNify")
    st.caption("AI-based Real-Time Sign Language to Speech Translation")
    st.divider()

    if st.button("🖐️ View ASL Gestures Guide", use_container_width=True):
        show_gestures_modal()

    mode_choice = st.selectbox(
        "Recognition Mode",
        ["All Gestures (A-Z, 0-9)", "Letters & Symbols (A-Z)", "Numbers & Symbols (0-9)"],
    )
    conf_threshold = st.slider("Confidence Threshold", 0.20, 0.90, 0.45, 0.05)
    confirm_frames = st.slider("Hold Frames to Confirm", 3, 15, 6, 1)

# Filter allowed classes based on mode
letters_set = {chr(i) for i in range(97, 123)}
numbers_set = {str(i) for i in range(10)}  # 0-9 only
symbols_set = {"space", "del", "."}

if "Letters" in mode_choice:
    allowed_classes = letters_set | symbols_set
elif "Numbers" in mode_choice:
    allowed_classes = numbers_set | symbols_set
else:
    allowed_classes = (letters_set | numbers_set | symbols_set) & set(clf.classes_)

# ==========================================
# THREAD-SAFE VIDEO PROCESSOR
# ==========================================
if "result_queue" not in st.session_state:
    st.session_state.result_queue = queue.Queue()

result_queue = st.session_state.result_queue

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
            for lm in landmarks:
                cx, cy = int(lm.x * w), int(lm.y * h)
                cv2.circle(img, (cx, cy), 4, (0, 230, 118), -1)

            features = extract_features(landmarks, w, h)
            probabilities = clf.predict_proba(features)[0]
            valid_indices = [i for i, c in enumerate(clf.classes_) if str(c).lower() in allowed_classes]

            if valid_indices:
                filtered_probs = probabilities[valid_indices]
                filtered_classes = clf.classes_[valid_indices]
                max_prob = float(np.max(filtered_probs))
                detected = str(filtered_classes[np.argmax(filtered_probs)]).lower()

                if max_prob > conf_threshold:
                    cv2.putText(
                        img,
                        f"{detected.upper()} ({max_prob * 100:.0f}%)",
                        (20, 45),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.0,
                        (0, 230, 118),
                        2,
                    )
                    if detected == self.candidate:
                        self.counter += 1
                    else:
                        self.candidate = detected
                        self.counter = 0

                    confirmed_gesture = None
                    if self.counter >= confirm_frames and detected != self.last_appended:
                        self.last_appended = detected
                        confirmed_gesture = detected

                    result_queue.put({"prob": int(max_prob * 100), "gesture": detected, "confirmed": confirmed_gesture})
                else:
                    self.counter = 0
                    result_queue.put({"prob": int(max_prob * 100), "gesture": "Uncertain", "confirmed": None})
        else:
            self.last_appended = None
            self.candidate = None
            self.counter = 0
            result_queue.put({"prob": 0, "gesture": "No Hand", "confirmed": None})

        return av.VideoFrame.from_ndarray(img, format="bgr24")

# ==========================================
# MAIN DASHBOARD LAYOUT
# ==========================================
col_cam, col_stats = st.columns([2, 1])

with col_cam:
    webrtc_streamer(
        key="signify-stream",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=VideoProcessor,
        media_stream_constraints={"video": True, "audio": False},
        rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
        async_processing=True,
    )

# Live-updating UI fragment (polls thread queue every 0.4s)
@st.fragment(run_every=0.4)
def live_dashboard_panel():
    while not result_queue.empty():
        data = result_queue.get_nowait()
        st.session_state.confidence = data["prob"]
        st.session_state.last_gesture = data["gesture"]

        confirmed = data["confirmed"]
        if confirmed:
            if confirmed == "del":
                if st.session_state.current_word:
                    st.session_state.current_word = st.session_state.current_word[:-1]
                elif st.session_state.transcript:
                    st.session_state.transcript = st.session_state.transcript[:-1]
            elif confirmed == "space":
                if st.session_state.current_word:
                    st.session_state.transcript += st.session_state.current_word + " "
                    st.session_state.current_word = ""
            elif confirmed == ".":
                if st.session_state.current_word:
                    st.session_state.transcript += st.session_state.current_word + ". "
                    st.session_state.current_word = ""
                st.session_state.speak_queue = st.session_state.transcript
            else:
                st.session_state.current_word += confirmed.upper()

    with col_stats:
        st.subheader("Gesture Confidence")
        st.metric(label=f"Detected: {st.session_state.last_gesture.upper()}", value=f"{st.session_state.confidence}%")
        st.progress(st.session_state.confidence / 100.0)

        if st.button("🗑️ Clear Text", use_container_width=True):
            st.session_state.transcript = ""
            st.session_state.current_word = ""
            st.rerun()

    st.subheader("💡 Word Suggestions")
    suggestions = get_word_suggestions(st.session_state.current_word, top_k=3)
    if suggestions:
        s_cols = st.columns(len(suggestions))
        for idx, word in enumerate(suggestions):
            if s_cols[idx].button(word, key=f"sug_{idx}", use_container_width=True):
                st.session_state.transcript += word + " "
                st.session_state.current_word = ""
                st.rerun()
    else:
        st.caption("Suggestions will appear here as you sign...")

    st.subheader("📝 Transcript")
    full_display = f"{st.session_state.transcript}{st.session_state.current_word}"
    st.text_area("Active Translation", value=full_display, height=100, disabled=True, label_visibility="collapsed")

    if st.button("🔊 Speak Transcript"):
        st.session_state.speak_queue = full_display

    # Browser Text-to-Speech trigger
    if st.session_state.speak_queue.strip():
        text_to_read = st.session_state.speak_queue.replace('"', '\\"')
        st.session_state.speak_queue = ""
        components.html(
            f"""
            <script>
                window.speechSynthesis.cancel();
                const msg = new SpeechSynthesisUtterance("{text_to_read}");
                window.speechSynthesis.speak(msg);
            </script>
            """,
            height=0,
        )

live_dashboard_panel()
