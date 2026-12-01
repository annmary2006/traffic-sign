
import streamlit as st
import numpy as np
import pandas as pd
import cv2
import json
import sys
import time
import io
import random
import html
from pathlib import Path
from datetime import datetime
from PIL import Image, ImageEnhance

# =====================================================
# CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="TrafficAI | Smart Road Assistant",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)

ROOT = Path("/content/drive/MyDrive/Traffic_Sign_Recognition")
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from predict import detect_and_classify

# =====================================================
# NEON AURORA THEME
# =====================================================

st.markdown("""
<style>
.stApp {
    background:
        radial-gradient(circle at top left, #302052 0%, transparent 35%),
        linear-gradient(135deg, #100F22, #19152E, #102B32);
    color: #F7F5FF;
}
section[data-testid="stSidebar"] {
    background: #171329;
    border-right: 1px solid #41365D;
}
h1, h2, h3, h4 {
    color: #FFFFFF !important;
}
p, label, li {
    color: #E4E0F2;
}
.hero {
    padding: 30px;
    border-radius: 22px;
    background: linear-gradient(115deg, #463078, #145A60);
    border: 1px solid #6953A3;
    margin-bottom: 22px;
}
.panel {
    padding: 20px;
    background: #25203D;
    border: 1px solid #40365D;
    border-radius: 16px;
    margin-bottom: 12px;
}
div.stButton > button {
    background: linear-gradient(90deg, #8665FF, #35CFC0);
    color: white;
    border: none;
    border-radius: 12px;
    font-weight: 700;
    min-height: 42px;
}
div.stButton > button:hover {
    border: 1px solid white;
    color: white;
}
[data-testid="stMetric"] {
    background: #25203D;
    border: 1px solid #40365D;
    padding: 16px;
    border-radius: 14px;
}
[data-testid="stFileUploader"] {
    background: #25203D;
    border-radius: 14px;
    padding: 10px;
}
[data-testid="stMetric"] {
    background: linear-gradient(145deg, rgba(54,43,86,.96), rgba(31,57,67,.96));
    border: 1px solid rgba(139,112,210,.45);
    padding: 18px 18px 14px;
    border-radius: 16px;
    box-shadow: 0 8px 24px rgba(0,0,0,.16);
}
[data-testid="stMetricLabel"] {
    color: #CFC7E8 !important;
    font-weight: 600;
}
[data-testid="stMetricValue"] {
    color: #FFFFFF !important;
    font-weight: 750;
}
div[role="radiogroup"] label {
    padding: 7px 10px;
    border-radius: 10px;
}
div[role="radiogroup"] label:has(input:checked) {
    background: linear-gradient(90deg, rgba(134,101,255,.28), rgba(53,207,192,.18));
    border: 1px solid rgba(134,101,255,.55);
}
.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 7px 12px;
    border-radius: 999px;
    background: rgba(35, 190, 145, .13);
    border: 1px solid rgba(53, 207, 192, .48);
    color: #9CF4D9;
    font-size: .88rem;
    font-weight: 650;
}
.status-dot {
    width: 9px;
    height: 9px;
    border-radius: 50%;
    background: #35CFA0;
    box-shadow: 0 0 10px #35CFA0;
}
.hero {
    box-shadow: 0 14px 36px rgba(0,0,0,.18);
}
.panel {
    min-height: 150px;
    box-shadow: 0 8px 22px rgba(0,0,0,.12);
    transition: transform .2s ease, border-color .2s ease;
}
.panel:hover {
    transform: translateY(-3px);
    border-color: #7B68C8;
}
hr {
    border-color: #44395F;
}
.muted {
    color: #B9B3D0;
}

/* TrafficAI premium interface additions */
.block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1450px;}
.hero {position:relative; overflow:hidden; padding:36px 38px; border-radius:24px;
       background:linear-gradient(115deg,rgba(72,49,125,.98),rgba(16,111,116,.94));
       border:1px solid rgba(151,130,255,.55); box-shadow:0 18px 45px rgba(0,0,0,.24);}
.hero h1 {font-size:2.35rem; letter-spacing:-.6px; margin-bottom:.35rem;}
.hero h3 {color:#B8FFF3 !important; font-weight:650;}
.panel {background:linear-gradient(145deg,rgba(44,36,72,.98),rgba(25,54,64,.96));
        border:1px solid rgba(143,119,207,.35); border-radius:18px; padding:22px;
        box-shadow:0 10px 28px rgba(0,0,0,.18);}
div[data-testid="stExpander"] {background:rgba(36,31,59,.75); border:1px solid rgba(126,106,183,.35); border-radius:14px;}
.stButton button, .stDownloadButton button {transition:all .18s ease; box-shadow:0 5px 16px rgba(75,205,190,.12);}
.stButton button:hover, .stDownloadButton button:hover {transform:translateY(-2px); filter:brightness(1.08);}
div[data-testid="stAlert"] {border-radius:14px;}
div[data-testid="stDataFrame"] {border:1px solid rgba(126,106,183,.28); border-radius:12px; overflow:hidden;}
section[data-testid="stSidebar"] [data-testid="stRadio"] label {padding:9px 12px; margin:2px 0; border-radius:11px;}
section[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {background:linear-gradient(90deg,rgba(134,101,255,.34),rgba(53,207,192,.2)); border:1px solid rgba(134,101,255,.55);}
.metric-caption {color:#B9B3D0;font-size:.84rem;margin-top:-8px;}
.result-card {background:linear-gradient(140deg,#292344,#183B43); border:1px solid #65558F; border-radius:16px; padding:18px; margin:8px 0;}

</style>
""", unsafe_allow_html=True)

# =====================================================
# SESSION STATE
# =====================================================

DEFAULTS = {
    "history": [],
    "last_result": None,
    "favorites": [],
    "quiz_score": 0,
    "quiz_attempts": 0,
    "road_records": [],
    "page": "Dashboard"
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value

# =====================================================
# MODEL LOADING
# =====================================================

@st.cache_resource
def load_models():
    from ultralytics import YOLO
    import tensorflow as tf

    detector_path = (
        ROOT / "outputs/yolo_training/traffic_sign_detector/weights/best.pt"
    )
    classifier_path = ROOT / "models/fine_tuned_mobilenetv2.keras"
    names_path = ROOT / "outputs/cleaned_class_names.json"

    if not detector_path.exists():
        raise FileNotFoundError(f"Detector not found: {detector_path}")

    if not classifier_path.exists():
        raise FileNotFoundError(f"Classifier not found: {classifier_path}")

    if not names_path.exists():
        raise FileNotFoundError(f"Class names not found: {names_path}")

    detector = YOLO(str(detector_path))
    classifier = tf.keras.models.load_model(str(classifier_path))

    with open(names_path, "r") as file:
        class_names = json.load(file)

    if classifier.output_shape[-1] != len(class_names):
        raise ValueError(
            "Classifier output count does not match class names."
        )

    return detector, classifier, class_names

# =====================================================
# SIGN INFORMATION
# =====================================================

SIGN_INFO = {
    "STOP": (
        "Stop sign",
        "Stop completely and check the road before proceeding."
    ),
    "SPEED_LIMIT": (
        "Speed limit",
        "Follow the speed limit shown on the sign."
    ),
    "PEDESTRIAN_CROSSING": (
        "Pedestrian crossing",
        "Watch for pedestrians crossing the road."
    ),
    "SCHOOL_AHEAD": (
        "School ahead",
        "Be alert for children and reduce speed when appropriate."
    ),
    "HUMP_OR_ROUGH_ROAD": (
        "Road hump or rough road",
        "Slow down and watch the road surface."
    ),
    "NO_ENTRY": (
        "No entry",
        "Do not enter where entry is prohibited."
    ),
    "NO_PARKING": (
        "No parking",
        "Check parking restrictions before stopping."
    ),
    "COMPULSARY_TURN_LEFT": (
        "Compulsory left turn",
        "Follow the indicated left-turn direction."
    ),
    "COMPULSARY_TURN_RIGHT": (
        "Compulsory right turn",
        "Follow the indicated right-turn direction."
    )
}

def get_sign_information(name):
    key = name.upper()

    for known, info in SIGN_INFO.items():
        if known in key:
            return info

    return (
        name.replace("_", " ").title(),
        "Please check the official meaning of this traffic sign."
    )

def get_alert(name):
    title, meaning = get_sign_information(name)
    return meaning

# =====================================================
# VOICE ALERT
# =====================================================

LANGUAGE_NAMES = {
    "English": "en-IN",
    "Hindi": "hi-IN",
    "Kannada": "kn-IN",
    "Malayalam": "ml-IN",
    "Tamil": "ta-IN"
}

def voice_alert(message, language):
    safe_message = json.dumps(message)
    lang = LANGUAGE_NAMES.get(language, "en-IN")

    st.components.v1.html(
        f"""
        <script>
        const msg = new SpeechSynthesisUtterance({safe_message});
        msg.lang = "{lang}";
        window.speechSynthesis.cancel();
        window.speechSynthesis.speak(msg);
        </script>
        """,
        height=0
    )


def build_detection_pdf(result):
    """Create a simple PDF summary for the most recent detection."""
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=18*mm,
                            leftMargin=18*mm, topMargin=18*mm, bottomMargin=18*mm)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("TrafficTitle", parent=styles["Title"], textColor=colors.HexColor("#49347A"))
    story = [Paragraph("TrafficAI Detection Report", title_style), Spacer(1, 8*mm)]
    story.append(Paragraph(f"<b>Image:</b> {html.escape(str(result.get('source', 'Uploaded image')))}", styles["BodyText"]))
    story.append(Paragraph(f"<b>Processing time:</b> {float(result.get('time_taken', 0)):.2f} seconds", styles["BodyText"]))
    story.append(Spacer(1, 5*mm))
    data = [["Traffic sign", "Classifier confidence", "Detector confidence"]]
    for item in result.get("predictions", []):
        data.append([str(item.get("class", "Unknown")),
                     f"{float(item.get('confidence', 0))*100:.2f}%",
                     f"{float(item.get('yolo_confidence', 0))*100:.2f}%"])
    if len(data) == 1:
        data.append(["No signs detected", "—", "—"])
    table = Table(data, repeatRows=1, colWidths=[75*mm, 48*mm, 48*mm])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#49347A")),
        ("TEXTCOLOR", (0,0), (-1,0), colors.white),
        ("GRID", (0,0), (-1,-1), .4, colors.HexColor("#C9C3D8")),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#F3F0FA")]),
        ("PADDING", (0,0), (-1,-1), 8),
    ]))
    story.extend([table, Spacer(1, 8*mm), Paragraph(
        "Note: TrafficAI is an academic prototype. Confidence scores do not guarantee correct predictions. Always follow official road signs and traffic rules.",
        styles["Italic"]
    )])
    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()

# =====================================================
# SIDEBAR
# =====================================================

PAGES = [
    "Dashboard",
    "AI Sign Detection",
    "Live Camera",
    "Traffic Sign Library",
    "Learn & Quiz",
    "Driver Assistance",
    "Detection History",
    "AI Analytics",
    "Road Sign Records",
    "Image Enhancement",
    "Safety Centre",
    "About Project",
    "Settings"
]

PAGE_ICONS = {
    "Dashboard": "🏠",
    "AI Sign Detection": "🔍",
    "Live Camera": "📷",
    "Traffic Sign Library": "📚",
    "Learn & Quiz": "🎓",
    "Driver Assistance": "🔊",
    "Detection History": "🕒",
    "AI Analytics": "📊",
    "Road Sign Records": "📍",
    "Image Enhancement": "🖼️",
    "Safety Centre": "🛡️",
    "About Project": "ℹ️",
    "Settings": "⚙️"
}

with st.sidebar:
    st.markdown("# 🚦 TrafficAI")
    st.caption("INTELLIGENT ROAD ASSISTANCE")
    st.markdown("---")

    page = st.radio(
        "NAVIGATION",
        PAGES,
        key="page",
        format_func=lambda item: f"{PAGE_ICONS.get(item, '•')}  {item}"
    )

    st.markdown("---")
    st.markdown("### ⚙️ AI Configuration")
    st.caption("YOLOv8 — Object detection")
    st.caption("MobileNetV2 — Sign classification")

    detector_file = ROOT / "outputs/yolo_training/traffic_sign_detector/weights/best.pt"
    classifier_file = ROOT / "models/fine_tuned_mobilenetv2.keras"
    labels_file = ROOT / "outputs/cleaned_class_names.json"
    files_ready = all(path.exists() for path in [detector_file, classifier_file, labels_file])

    if files_ready:
        st.markdown(
            '<div class="status-pill"><span class="status-dot"></span> Model files found</div>',
            unsafe_allow_html=True
        )
        st.caption("Models load when a detection or model-powered page is opened.")
    else:
        st.warning("One or more model files are missing. Check the project folders.")

    st.markdown("---")
    st.caption("Neon Aurora Edition")
    st.caption("Academic prototype")

# =====================================================
# PAGE 1: DASHBOARD
# =====================================================

if page == "Dashboard":

    st.markdown("""
    <div class="hero">
        <h1>🚦 Welcome to TrafficAI</h1>
        <h3>See the Road. Understand the Signs.</h3>
        <p>Intelligent Indian Traffic Sign Detection and Driver Assistance.</p>
        <span class="status-pill"><span class="status-dot"></span> Project files available · Models load when needed</span>
        <p style="margin-top:16px;color:#E6FFF9">Detect · Recognise · Understand</p>
    </div>
    """, unsafe_allow_html=True)

    total_images = len(st.session_state.history)
    total_signs = sum(
        len(x["predictions"])
        for x in st.session_state.history
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Images Processed", total_images, help="Images analysed in this app session")
    c2.metric("Signs Detected", total_signs, help="Predictions recorded in this app session")
    c3.metric("Favourite Signs", len(st.session_state.favorites))
    c4.metric("Quiz Attempts", st.session_state.quiz_attempts)
    st.caption("Session statistics reset when the Streamlit session is restarted.")

    st.markdown("## Explore TrafficAI")

    cards = [
        ("🔍", "AI Sign Detection", "Upload a road image and identify signs."),
        ("📚", "Traffic Sign Library", "Explore the 73 supported sign labels."),
        ("🎓", "Learn & Quiz", "Practise road-sign knowledge."),
        ("📊", "AI Analytics", "Review evaluation metrics and session trends."),
        ("🔊", "Driver Assistance", "Test browser-based voice alerts."),
        ("🛡️", "Safety Centre", "Review confidence and safety limitations.")
    ]

    cols = st.columns(3)

    for i, card in enumerate(cards):
        with cols[i % 3]:
            st.markdown(
                f"""
                <div class="panel">
                    <h2>{card[0]}</h2>
                    <h4>{card[1]}</h4>
                    <p>{card[2]}</p>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.markdown("## Quick Actions")
    quick_cols = st.columns(3)
    quick_actions = [
        ("🔍 Open Sign Detection", "AI Sign Detection"),
        ("📊 View AI Analytics", "AI Analytics"),
        ("📚 Browse Sign Library", "Traffic Sign Library")
    ]
    for col, (label, destination) in zip(quick_cols, quick_actions):
        with col:
            if st.button(label, use_container_width=True, key=f"quick_{destination}"):
                st.session_state.page = destination
                st.rerun()

    st.markdown("## Recent Activity")

    if st.session_state.history:
        recent = st.session_state.history[-5:][::-1]
        for item in recent:
            st.write(
                f"🚦 {item['time']} — "
                f"{len(item['predictions'])} sign(s)"
            )
    else:
        st.info("No detections yet. Visit AI Sign Detection.")

# =====================================================
# PAGE 2: AI SIGN DETECTION
# =====================================================

elif page == "AI Sign Detection":

    st.title("🔍 AI Traffic Sign Detection")
    st.write("Upload a road image and let the AI analyse it.")

    uploaded = st.file_uploader(
        "Choose a road image",
        type=["jpg", "jpeg", "png"],
        key="main_upload"
    )

    if uploaded:
        pil_image = Image.open(uploaded).convert("RGB")
        image_array = np.array(pil_image)

        st.image(
            image_array,
            caption="Original Image",
            use_container_width=True
        )

        if st.button("🚀 Start Detection", use_container_width=True):

            try:
                with st.spinner("Loading models and analysing image..."):
                    detector, classifier, class_names = load_models()

                    start = time.time()

                    annotated, predictions = detect_and_classify(
                        image_array,
                        detector,
                        classifier,
                        class_names
                    )

                    elapsed = time.time() - start

                result = {
                    "image": annotated,
                    "original_image": image_array.copy(),
                    "predictions": predictions,
                    "time_taken": elapsed,
                    "source": uploaded.name
                }

                st.session_state.last_result = result

                st.session_state.history.append({
                    "time": datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
                    "source": uploaded.name,
                    "predictions": predictions,
                    "time_taken": elapsed
                })

                st.success("Analysis completed!")

            except Exception as error:
                st.error(f"Detection error: {error}")

    result = st.session_state.last_result

    if result:
        st.markdown("---")
        st.header("Detection Results")
        st.caption("AI predictions are suggestions for review, not certified driving instructions.")

        original_col, result_col = st.columns(2)

        with original_col:
            original_result_image = result.get("original_image")
            if original_result_image is not None:
                st.image(
                    original_result_image,
                    caption="Original image",
                    use_container_width=True
                )
            else:
                st.info("Original image is unavailable for this older session result.")

        with result_col:
            st.image(
                result["image"],
                caption="Annotated image",
                use_container_width=True
            )

        predictions = result["predictions"]

        a, b = st.columns(2)
        a.metric("Signs Detected", len(predictions))
        b.metric("Processing Time", f"{result['time_taken']:.2f} seconds")

        if not predictions:
            st.warning("No traffic signs were detected.")

        for i, item in enumerate(predictions):
            name = item["class"]
            confidence = float(item["confidence"])
            yolo_conf = float(item.get("yolo_confidence", 0))

            title, meaning = get_sign_information(name)

            with st.expander(f"🚦 {i+1}. {title}", expanded=True):
                x, y = st.columns(2)
                x.metric("Classifier Confidence", f"{confidence*100:.2f}%")
                y.metric("Detector Confidence", f"{yolo_conf*100:.2f}%")

                st.write("**Meaning / guidance:**", meaning)

                if confidence < 0.50 or yolo_conf < 0.25:
                    st.warning("Low-confidence result. Verify manually.")
                else:
                    st.info("This prediction has relatively higher model confidence.")

                if st.button("⭐ Add to Favourites", key=f"fav_{i}_{name}"):
                    if name not in st.session_state.favorites:
                        st.session_state.favorites.append(name)
                    st.success("Added to favourites.")

                st.markdown(
                    f"<div class='result-card'><b>🛣️ Safety information</b><br>{html.escape(get_alert(name))}</div>",
                    unsafe_allow_html=True
                )

        if predictions:
            df = pd.DataFrame([
                {
                    "Sign": x["class"],
                    "Classifier Confidence": round(x["confidence"]*100, 2),
                    "Detector Confidence": round(
                        x.get("yolo_confidence", 0)*100, 2
                    )
                }
                for x in predictions
            ])

            st.dataframe(df, use_container_width=True)

        annotated_bgr = cv2.cvtColor(result["image"], cv2.COLOR_RGB2BGR)
        ok, encoded = cv2.imencode(".jpg", annotated_bgr)

        if ok:
            st.download_button(
                "⬇️ Download Annotated Image",
                data=encoded.tobytes(),
                file_name="trafficai_result.jpg",
                mime="image/jpeg"
            )

        csv = pd.DataFrame([
            {
                "Sign": x["class"],
                "Classifier Confidence": x["confidence"],
                "Detector Confidence": x.get("yolo_confidence", 0)
            }
            for x in predictions
        ]).to_csv(index=False).encode("utf-8")

        st.download_button(
            "⬇️ Download Detection CSV",
            data=csv,
            file_name="trafficai_report.csv",
            mime="text/csv"
        )

        try:
            pdf_data = build_detection_pdf(result)
            st.download_button(
                "📄 Download Detection Report (PDF)",
                data=pdf_data,
                file_name="trafficai_detection_report.pdf",
                mime="application/pdf"
            )
        except ImportError:
            st.info("PDF export needs ReportLab. Install it with: %pip install reportlab")
        except Exception as pdf_error:
            st.warning(f"Could not create PDF report: {pdf_error}")

# =====================================================
# PAGE 3: LIVE CAMERA
# =====================================================

elif page == "Live Camera":

    st.title("📷 Camera Traffic Sign Detection")
    st.info(
        "Capture a still image using your device camera. "
        "This is not continuous live video detection."
    )

    camera_image = st.camera_input("Capture road image")

    if camera_image:
        pil = Image.open(camera_image).convert("RGB")
        arr = np.array(pil)

        st.image(arr, caption="Captured image", use_container_width=True)

        if st.button("Detect Signs in Captured Image"):
            try:
                detector, classifier, class_names = load_models()

                with st.spinner("Analysing captured image..."):
                    start = time.time()
                    annotated, predictions = detect_and_classify(
                        arr, detector, classifier, class_names
                    )
                    duration = time.time() - start

                st.image(annotated, caption="Camera detection result")

                st.success(f"Completed in {duration:.2f} seconds")

                for item in predictions:
                    st.write(
                        f"🚦 {item['class']} — "
                        f"{item['confidence']*100:.1f}%"
                    )

            except Exception as error:
                st.error(str(error))

# =====================================================
# PAGE 4: TRAFFIC SIGN LIBRARY
# =====================================================

elif page == "Traffic Sign Library":

    st.title("📚 Indian Traffic Sign Library")

    try:
        _, _, class_names = load_models()

        search = st.text_input("🔎 Search for a traffic sign")

        category = st.selectbox(
            "Filter by category",
            ["All", "Warning", "Mandatory", "Prohibitory", "Other"]
        )

        filtered = [
            name for name in class_names
            if search.lower() in name.lower()
        ]

        st.caption(f"{len(filtered)} matching model classes")

        cols = st.columns(3)

        for i, name in enumerate(filtered):
            with cols[i % 3]:
                title, meaning = get_sign_information(name)
                st.markdown(
                    f"<div class='panel'><div style='font-size:1.7rem'>🚦</div>"
                    f"<h4>{html.escape(title)}</h4><p class='muted'>{html.escape(name)}</p>"
                    f"<p>{html.escape(meaning)}</p></div>",
                    unsafe_allow_html=True
                )
                with st.expander("More options"):

                    if name in st.session_state.favorites:
                        st.success("⭐ Favourite")

                    if st.button("Add Favourite", key=f"lib_{name}"):
                        if name not in st.session_state.favorites:
                            st.session_state.favorites.append(name)
                            st.rerun()

        st.caption(
            "Category filtering is available for future expansion. "
            "The current list contains the classifier's supported labels."
        )

    except Exception as error:
        st.error(f"Could not load sign library: {error}")

# =====================================================
# PAGE 5: LEARN AND QUIZ
# =====================================================

elif page == "Learn & Quiz":

    st.title("🎓 Learn Indian Traffic Signs")

    questions = [
        {
            "q": "What should you do at a STOP sign?",
            "options": ["Speed up", "Stop completely", "Ignore it"],
            "answer": "Stop completely",
            "explanation": "A STOP sign requires a complete stop."
        },
        {
            "q": "What does a pedestrian crossing sign indicate?",
            "options": ["People may cross", "Fuel station", "Parking area"],
            "answer": "People may cross",
            "explanation": "Watch for pedestrians crossing the road."
        },
        {
            "q": "What should you do near a school zone?",
            "options": ["Drive faster", "Be alert", "Use your phone"],
            "answer": "Be alert",
            "explanation": "Children may be crossing nearby."
        },
        {
            "q": "What does a speed limit sign communicate?",
            "options": ["A speed restriction", "A parking space", "A road name"],
            "answer": "A speed restriction",
            "explanation": "Follow the displayed speed limit."
        },
        {
            "q": "What should you do when a road hump warning appears?",
            "options": ["Accelerate", "Slow down", "Close your eyes"],
            "answer": "Slow down",
            "explanation": "Reduce speed and approach carefully."
        }
    ]

    if "quiz_order" not in st.session_state:
        st.session_state.quiz_order = random.sample(
            range(len(questions)), len(questions)
        )

    if "quiz_answers" not in st.session_state:
        st.session_state.quiz_answers = {}

    st.write("Answer these questions to test your knowledge.")

    for number, index in enumerate(st.session_state.quiz_order):
        q = questions[index]

        answer = st.radio(
            f"Question {number+1}: {q['q']}",
            q["options"],
            key=f"answer_{number}"
        )

        st.session_state.quiz_answers[number] = answer

    if st.button("Submit Quiz"):
        score = 0

        for number, index in enumerate(st.session_state.quiz_order):
            if st.session_state.quiz_answers.get(number) == questions[index]["answer"]:
                score += 1

        st.session_state.quiz_score = score
        st.session_state.quiz_attempts += 1

        st.success(f"Your score: {score}/{len(questions)}")

        for number, index in enumerate(st.session_state.quiz_order):
            q = questions[index]

            if st.session_state.quiz_answers.get(number) == q["answer"]:
                st.write(f"✅ Question {number+1}: Correct")
            else:
                st.write(f"❌ Question {number+1}: {q['explanation']}")

    if st.button("Start New Quiz"):
        st.session_state.quiz_order = random.sample(
            range(len(questions)), len(questions)
        )
        st.session_state.quiz_answers = {}
        st.rerun()

    st.metric("Latest Quiz Score", st.session_state.quiz_score)

# =====================================================
# PAGE 6: DRIVER ASSISTANCE
# =====================================================

elif page == "Driver Assistance":

    st.title("🔊 Driver Assistance Centre")

    language = st.selectbox(
        "Choose voice language",
        list(LANGUAGE_NAMES.keys())
    )

    st.info(
        "Voice output depends on the browser and installed speech voices. "
        "Translations may require a separate reviewed translation dataset."
    )

    alert_text = st.text_area(
        "Enter a message to test voice assistance",
        "Traffic sign detected. Please drive carefully."
    )

    if st.button("🔊 Speak Message"):
        voice_alert(alert_text, language)

    st.markdown("### Example driver guidance")

    for name in [
        "STOP",
        "SPEED_LIMIT",
        "SCHOOL_AHEAD",
        "PEDESTRIAN_CROSSING"
    ]:
        title, meaning = get_sign_information(name)
        st.markdown(f"**{title}:** {meaning}")

# =====================================================
# PAGE 7: DETECTION HISTORY
# =====================================================

elif page == "Detection History":

    st.title("🕒 Detection History")

    if not st.session_state.history:
        st.info("No detection records yet.")
    else:
        rows = []

        for record in st.session_state.history:
            for item in record["predictions"]:
                rows.append({
                    "Date": record["time"],
                    "Image": record.get("source", "Camera"),
                    "Sign": item["class"],
                    "Classifier Confidence": round(
                        item["confidence"]*100, 2
                    ),
                    "Detector Confidence": round(
                        item.get("yolo_confidence", 0)*100, 2
                    ),
                    "Processing Seconds": round(
                        record.get("time_taken", 0), 2
                    )
                })

        df = pd.DataFrame(rows)

        if not df.empty:
            search = st.text_input("Search history by sign name")

            if search:
                df = df[
                    df["Sign"].str.contains(search, case=False, na=False)
                ]

            st.dataframe(df, use_container_width=True)

            st.download_button(
                "Download History CSV",
                data=df.to_csv(index=False).encode("utf-8"),
                file_name="trafficai_history.csv",
                mime="text/csv"
            )

        if st.button("Clear History"):
            st.session_state.history = []
            st.rerun()

# =====================================================
# PAGE 8: AI ANALYTICS
# =====================================================

elif page == "AI Analytics":

    st.title("📊 AI Model Analytics")

    st.info(
        "The following are previously measured evaluation results, "
        "not live accuracy measurements."
    )

    st.subheader("YOLOv8 Detector — Validation")

    cols = st.columns(4)
    cols[0].metric("Precision", "80.78%")
    cols[1].metric("Recall", "88.97%")
    cols[2].metric("mAP50", "91.84%")
    cols[3].metric("mAP50-95", "85.82%")

    st.subheader("MobileNetV2 Classifier — Test")

    cols = st.columns(2)
    cols[0].metric("Accuracy", "74.68%")
    cols[1].metric("Weighted F1", "74.45%")

    st.markdown("### Current Session Analytics")

    history = st.session_state.history

    if history:
        counts = {}

        for record in history:
            for item in record["predictions"]:
                name = item["class"]
                counts[name] = counts.get(name, 0) + 1

        if counts:
            left_chart, right_chart = st.columns(2)
            with left_chart:
                st.markdown("#### Most detected signs")
                count_df = pd.DataFrame(
                    sorted(counts.items(), key=lambda pair: pair[1], reverse=True)[:10],
                    columns=["Sign", "Detections"]
                ).set_index("Sign")
                st.bar_chart(count_df)

            confidence_rows = []
            for record in history:
                for item in record["predictions"]:
                    confidence_rows.append({
                        "Classifier confidence (%)": round(float(item["confidence"]) * 100, 2),
                        "Detector confidence (%)": round(float(item.get("yolo_confidence", 0)) * 100, 2)
                    })

            confidence_df = pd.DataFrame(confidence_rows)
            with right_chart:
                st.markdown("#### Confidence by detection")
                st.line_chart(confidence_df.reset_index(drop=True))

            st.caption(
                "Charts above describe this browser session only. "
                "They are not independent model-validation results."
            )
    else:
        st.info("Run some detections to see session analytics.")

# =====================================================
# PAGE 9: ROAD SIGN RECORDS
# =====================================================

elif page == "Road Sign Records":

    st.title("📍 Road Sign Records")

    st.write(
        "Save a manually entered location for a detected traffic sign."
    )

    location = st.text_input(
        "Location / road name",
        placeholder="Example: Mangaluru, Karnataka"
    )

    sign_name = st.text_input(
        "Traffic sign name",
        placeholder="Example: SCHOOL_AHEAD"
    )

    notes = st.text_area("Additional notes")

    if st.button("Save Road Record"):
        if location.strip() and sign_name.strip():
            st.session_state.road_records.append({
                "Location": location,
                "Sign": sign_name,
                "Notes": notes,
                "Date": datetime.now().strftime("%d-%m-%Y %H:%M")
            })
            st.success("Road record saved.")
        else:
            st.warning("Enter both location and sign name.")

    if st.session_state.road_records:
        df = pd.DataFrame(st.session_state.road_records)
        st.dataframe(df, use_container_width=True)

        st.download_button(
            "Download Road Records",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="road_sign_records.csv",
            mime="text/csv"
        )

    st.caption(
        "Locations are manually entered. This page does not access GPS."
    )

# =====================================================
# PAGE 10: IMAGE ENHANCEMENT
# =====================================================

elif page == "Image Enhancement":

    st.title("🖼️ Road Image Enhancement")

    uploaded = st.file_uploader(
        "Upload an image to enhance",
        type=["jpg", "jpeg", "png"],
        key="enhance_upload"
    )

    if uploaded:
        original = Image.open(uploaded).convert("RGB")

        brightness = st.slider("Brightness", 0.5, 2.0, 1.0)
        contrast = st.slider("Contrast", 0.5, 2.0, 1.0)
        sharpness = st.slider("Sharpness", 0.5, 3.0, 1.0)

        enhanced = ImageEnhance.Brightness(original).enhance(brightness)
        enhanced = ImageEnhance.Contrast(enhanced).enhance(contrast)
        enhanced = ImageEnhance.Sharpness(enhanced).enhance(sharpness)

        left, right = st.columns(2)

        with left:
            st.image(original, caption="Original")

        with right:
            st.image(enhanced, caption="Enhanced")

        buffer = io.BytesIO()
        enhanced.save(buffer, format="JPEG")

        st.download_button(
            "Download Enhanced Image",
            data=buffer.getvalue(),
            file_name="enhanced_road_image.jpg",
            mime="image/jpeg"
        )

# =====================================================
# PAGE 11: SAFETY CENTRE
# =====================================================

elif page == "Safety Centre":

    st.title("🛡️ TrafficAI Safety Centre")

    st.warning(
        "TrafficAI is an academic prototype, not a certified driving safety system."
    )

    st.markdown("### Understanding AI confidence")

    st.write("""
    - Detector confidence measures how strongly YOLO identifies an object.
    - Classifier confidence measures the classifier's preference for a class.
    - A high score does not guarantee a correct prediction.
    - Small, distant, damaged or poorly lit signs may be misclassified.
    - Always follow actual road signs and traffic rules.
    """)

    st.markdown("### Safety checklist")

    checks = [
        "Verify uncertain predictions",
        "Do not rely only on AI alerts",
        "Keep attention on the road",
        "Follow official traffic signs",
        "Do not operate the application while driving"
    ]

    for item in checks:
        st.checkbox(item)

# =====================================================
# PAGE 13: SETTINGS
# =====================================================

elif page == "Settings":

    st.title("⚙️ TrafficAI Settings")
    st.markdown("Manage the app's display and alert preferences.")

    if "voice_enabled" not in st.session_state:
        st.session_state.voice_enabled = True
    if "show_confidence" not in st.session_state:
        st.session_state.show_confidence = True
    if "ui_density" not in st.session_state:
        st.session_state.ui_density = "Comfortable"

    st.subheader("Driver assistance")
    st.session_state.voice_enabled = st.toggle(
        "Enable voice alert controls", value=st.session_state.voice_enabled,
        help="Controls whether the app offers its browser speech action."
    )
    st.caption("Speech availability depends on the browser and installed voices.")

    st.subheader("Detection display")
    st.session_state.show_confidence = st.toggle(
        "Show confidence values", value=st.session_state.show_confidence
    )
    st.session_state.ui_density = st.selectbox(
        "Interface spacing", ["Comfortable", "Compact"],
        index=["Comfortable", "Compact"].index(st.session_state.ui_density)
    )

    st.subheader("About model status")
    detector_file = ROOT / "outputs/yolo_training/traffic_sign_detector/weights/best.pt"
    classifier_file = ROOT / "models/fine_tuned_mobilenetv2.keras"
    labels_file = ROOT / "outputs/cleaned_class_names.json"
    status = {
        "YOLO detector file": detector_file.exists(),
        "MobileNetV2 file": classifier_file.exists(),
        "Class names file": labels_file.exists(),
    }
    for label, exists in status.items():
        st.write(("🟢 " if exists else "🔴 ") + label + (" found" if exists else " missing"))
    st.caption("File presence does not mean the models are currently loaded into memory.")

    st.warning("TrafficAI is an academic prototype, not a certified driving safety system.")

# =====================================================
# PAGE 12: ABOUT PROJECT
# =====================================================

elif page == "About Project":

    st.title("ℹ️ About TrafficAI")

    st.markdown("""
    <div class="hero">
        <h2>Intelligent Indian Traffic Sign Detection,
        Recognition and Driver Alert System</h2>
        <p>An academic AI/ML prototype for traffic sign assistance.</p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Technology Stack")

    tech = pd.DataFrame({
        "Component": [
            "Object Detection",
            "Image Classification",
            "Interface",
            "Image Processing",
            "Programming",
            "Deep Learning"
        ],
        "Technology": [
            "YOLOv8",
            "MobileNetV2",
            "Streamlit",
            "OpenCV",
            "Python",
            "TensorFlow"
        ]
    })

    st.dataframe(tech, use_container_width=True)

    st.subheader("System Architecture")

    st.code("""
    Road Image / Camera
            |
            v
       YOLOv8 Detector
            |
            v
       Traffic Sign Crops
            |
            v
     MobileNetV2 Classifier
            |
            v
     Sign Name + Confidence
            |
            v
       Driver Guidance
            |
            v
       TrafficAI Website
    """)

    st.subheader("Project Limitations")

    st.write("""
    This prototype may make incorrect predictions on unfamiliar images,
    low-light scenes, distant signs and damaged signs.

    It is intended for educational demonstration and must not be used
    as the sole basis for driving decisions.
    """)

# =====================================================
# FOOTER
# =====================================================

st.markdown("---")
st.markdown(
    "<center><span style='color:#AFA7CA'>"
    "🚦 TrafficAI | Intelligent Indian Traffic Sign Recognition | Academic Prototype · Not for sole driving decisions"
    "</span></center>",
    unsafe_allow_html=True
)
