# ============================================================
# app/app.py - Streamlit Frontend UI
# Potato Disease Detection System
# ============================================================
# Run with:
#   streamlit run app/app.py
#
# Make sure the FastAPI server is running at localhost:8000
# before using this UI.
# ============================================================

import io
import requests
import streamlit as st
from PIL import Image

# ── Configuration ─────────────────────────────────────────────
API_BASE_URL = "http://localhost:8000"   # FastAPI backend URL
API_PREDICT  = f"{API_BASE_URL}/predict"
API_HEALTH   = f"{API_BASE_URL}/health"

# Disease color themes for visual feedback
DISEASE_COLORS = {
    "Potato Early Blight" : "#e67e22",   # Orange
    "Potato Late Blight"  : "#e74c3c",   # Red
    "Healthy Potato Leaf" : "#27ae60",   # Green
}

DISEASE_EMOJI = {
    "Potato Early Blight" : "🟠",
    "Potato Late Blight"  : "🔴",
    "Healthy Potato Leaf" : "🟢",
}


# ─────────────────────────────────────────────────────────────
# PAGE CONFIGURATION
# ─────────────────────────────────────────────────────────────

st.set_page_config(
    page_title = "Potato Disease Detector",
    page_icon  = "🥔",
    layout     = "wide",
    initial_sidebar_state = "expanded"
)


# ─────────────────────────────────────────────────────────────
# CUSTOM CSS STYLING
# ─────────────────────────────────────────────────────────────

st.markdown("""
<style>
    /* Main background */
    .main { background-color: #f8f9fa; }

    /* Header styling */
    .app-header {
        background: linear-gradient(135deg, #2d6a4f, #52b788);
        color: white;
        padding: 2rem;
        border-radius: 12px;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }

    /* Result card */
    .result-card {
        background: white;
        border-radius: 12px;
        padding: 1.5rem;
        box-shadow: 0 2px 10px rgba(0,0,0,0.08);
        margin: 1rem 0;
    }

    /* Disease badge */
    .disease-badge {
        display: inline-block;
        padding: 0.4rem 1.2rem;
        border-radius: 50px;
        font-weight: bold;
        font-size: 1.1rem;
        color: white;
        margin: 0.5rem 0;
    }

    /* Info box */
    .info-box {
        background: #f0f4f8;
        border-left: 4px solid #52b788;
        padding: 1rem 1.2rem;
        border-radius: 0 8px 8px 0;
        margin: 0.5rem 0;
    }

    /* Confidence bar container */
    .confidence-bar {
        height: 10px;
        border-radius: 5px;
        background: #e9ecef;
        margin: 4px 0;
    }

    /* Footer */
    .footer {
        text-align: center;
        color: #6c757d;
        padding: 1rem;
        font-size: 0.85rem;
        border-top: 1px solid #dee2e6;
        margin-top: 2rem;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────────────────────

def check_api_health() -> bool:
    """
    Ping the FastAPI health endpoint.
    Returns True if API is running, False otherwise.
    """
    try:
        response = requests.get(API_HEALTH, timeout=3)
        data     = response.json()
        return data.get("model_loaded", False)
    except Exception:
        return False


def predict_via_api(image_bytes: bytes, filename: str) -> dict:
    """
    Send image to FastAPI /predict endpoint and return results.

    Args:
        image_bytes : Raw image bytes.
        filename    : Original filename for the multipart upload.

    Returns:
        Prediction result dictionary or error dict.
    """
    try:
        files    = {"file": (filename, image_bytes, "image/jpeg")}
        response = requests.post(API_PREDICT, files=files, timeout=30)

        if response.status_code == 200:
            return response.json()
        else:
            return {"error": f"API error {response.status_code}: {response.text}"}

    except requests.exceptions.ConnectionError:
        return {"error": "Cannot connect to API. Is the FastAPI server running?"}
    except Exception as e:
        return {"error": f"Request failed: {str(e)}"}


def render_confidence_bar(label: str, score: float, is_predicted: bool):
    """Render a styled confidence bar for each class."""
    color    = DISEASE_COLORS.get(label, "#6c757d")
    emoji    = DISEASE_EMOJI.get(label, "•")
    bold     = "font-weight: bold;" if is_predicted else ""
    bar_html = f"""
    <div style="margin: 8px 0;">
        <div style="display: flex; justify-content: space-between; {bold}">
            <span>{emoji} {label}</span>
            <span>{score:.1f}%</span>
        </div>
        <div class="confidence-bar">
            <div style="width:{score}%; height:100%; border-radius:5px;
                        background:{color};"></div>
        </div>
    </div>
    """
    st.markdown(bar_html, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────

with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/a/ab/Potato_and_cross_section.jpg/320px-Potato_and_cross_section.jpg",
             caption="Potato Crop Monitoring", use_column_width=True)

    st.markdown("### 🥔 About This App")
    st.info(
        "This AI-powered tool detects diseases in potato leaves "
        "using a Convolutional Neural Network (CNN) trained on the "
        "PlantVillage dataset."
    )

    st.markdown("### 🦠 Detectable Diseases")
    st.markdown("""
    - 🟠 **Early Blight** — *Alternaria solani*
    - 🔴 **Late Blight** — *Phytophthora infestans*
    - 🟢 **Healthy** — No disease detected
    """)

    st.markdown("### 📋 Instructions")
    st.markdown("""
    1. Ensure the **FastAPI server** is running:
       ```
       uvicorn api.main:app --reload
       ```
    2. **Upload** a potato leaf image (JPG/PNG)
    3. Click **Analyze Image**
    4. View results and recommendations
    """)

    # API status indicator
    st.markdown("### 🔌 API Status")
    if check_api_health():
        st.success("✅ API Online & Model Ready")
    else:
        st.error("❌ API Offline — Start the server!")


# ─────────────────────────────────────────────────────────────
# MAIN PAGE HEADER
# ─────────────────────────────────────────────────────────────

st.markdown("""
<div class="app-header">
    <h1>🥔 Potato Disease Detection System</h1>
    <p style="font-size: 1.1rem; margin: 0;">
        AI-powered potato leaf disease diagnosis using Deep Learning
    </p>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# IMAGE UPLOAD SECTION
# ─────────────────────────────────────────────────────────────

col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.markdown("### 📤 Upload Leaf Image")
    uploaded_file = st.file_uploader(
        label       = "Choose a potato leaf image",
        type        = ["jpg", "jpeg", "png"],
        help        = "Upload a clear, close-up image of a potato leaf"
    )

    if uploaded_file is not None:
        # Display the uploaded image
        image = Image.open(uploaded_file)
        st.image(image, caption=f"Uploaded: {uploaded_file.name}",
                 use_column_width=True)

        # Image metadata
        st.markdown(f"""
        <div class="info-box">
            📄 <b>File:</b> {uploaded_file.name}<br>
            📐 <b>Size:</b> {image.size[0]} × {image.size[1]} px<br>
            🎨 <b>Mode:</b> {image.mode}
        </div>
        """, unsafe_allow_html=True)

        # Analyze button
        analyze_btn = st.button(
            "🔍 Analyze Image",
            type="primary",
            use_container_width=True
        )
    else:
        st.markdown("""
        <div style="border: 2px dashed #52b788; border-radius: 12px;
                    padding: 3rem; text-align: center; color: #6c757d;">
            <h3>📷</h3>
            <p>Drag and drop a potato leaf image<br>or click Browse to upload</p>
            <p style="font-size: 0.85rem;">Supported: JPG, JPEG, PNG</p>
        </div>
        """, unsafe_allow_html=True)
        analyze_btn = False


# ─────────────────────────────────────────────────────────────
# PREDICTION RESULTS SECTION
# ─────────────────────────────────────────────────────────────

with col2:
    st.markdown("### 📊 Diagnosis Results")

    if uploaded_file is not None and analyze_btn:

        # Check API is available
        if not check_api_health():
            st.error("""
            ❌ **Cannot reach the API server.**

            Please start the FastAPI server first:
            ```bash
            uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
            ```
            """)
        else:
            # Show loading spinner while predicting
            with st.spinner("🔬 Analyzing leaf image..."):
                # Read image bytes and send to API
                uploaded_file.seek(0)
                image_bytes = uploaded_file.read()
                result      = predict_via_api(image_bytes, uploaded_file.name)

            # ── Display Results ───────────────────────────
            if "error" in result:
                st.error(f"❌ Prediction failed: {result['error']}")

            else:
                predicted    = result["predicted_class"]
                confidence   = result["confidence"]
                all_scores   = result["all_scores"]
                disease_info = result["disease_info"]
                badge_color  = DISEASE_COLORS.get(predicted, "#6c757d")
                emoji        = DISEASE_EMOJI.get(predicted, "•")

                # ── Main prediction badge ─────────────────
                st.markdown(f"""
                <div class="result-card">
                    <h4 style="color: #333; margin: 0 0 8px 0;">Diagnosis</h4>
                    <div class="disease-badge" style="background:{badge_color};">
                        {emoji} {predicted}
                    </div>
                    <p style="margin: 8px 0 0 0; font-size: 1.1rem;">
                        Confidence: <b>{confidence}%</b>
                    </p>
                </div>
                """, unsafe_allow_html=True)

                # ── Confidence breakdown ──────────────────
                st.markdown("**Confidence Breakdown:**")
                for cls, score in all_scores.items():
                    render_confidence_bar(cls, score, cls == predicted)

                # ── Disease info tabs ─────────────────────
                st.markdown("---")
                tab1, tab2, tab3 = st.tabs(["🦠 Cause", "👁️ Symptoms", "💊 Treatment"])

                with tab1:
                    st.info(disease_info["cause"])
                    severity = disease_info.get("severity", "Unknown")
                    color    = {"High": "🔴", "Moderate": "🟠", "None": "🟢"}.get(severity, "⚪")
                    st.markdown(f"**Severity Level:** {color} {severity}")

                with tab2:
                    st.warning(disease_info["symptoms"])

                with tab3:
                    st.success(disease_info["treatment"])

    elif uploaded_file is None:
        # Placeholder before upload
        st.markdown("""
        <div style="border: 1px solid #dee2e6; border-radius: 12px;
                    padding: 3rem; text-align: center; color: #adb5bd;">
            <h3>🔬</h3>
            <p>Results will appear here after<br>uploading and analyzing an image.</p>
        </div>
        """, unsafe_allow_html=True)

    elif uploaded_file is not None and not analyze_btn:
        st.info("👆 Click **Analyze Image** to start the diagnosis.")


# ─────────────────────────────────────────────────────────────
# DEMO / EXAMPLE SECTION
# ─────────────────────────────────────────────────────────────

st.markdown("---")
st.markdown("### 🌿 Disease Reference Guide")

ref_col1, ref_col2, ref_col3 = st.columns(3)

with ref_col1:
    st.markdown("""
    <div class="result-card" style="border-top: 4px solid #e67e22;">
        <h4>🟠 Early Blight</h4>
        <p><b>Pathogen:</b> Alternaria solani</p>
        <p>Brown spots with concentric rings, like a target. Appears on older leaves first.</p>
        <p><b>Risk Level:</b> ⚠️ Moderate</p>
    </div>
    """, unsafe_allow_html=True)

with ref_col2:
    st.markdown("""
    <div class="result-card" style="border-top: 4px solid #e74c3c;">
        <h4>🔴 Late Blight</h4>
        <p><b>Pathogen:</b> Phytophthora infestans</p>
        <p>Water-soaked dark lesions spread rapidly. Responsible for the Irish Famine of 1845.</p>
        <p><b>Risk Level:</b> 🚨 High</p>
    </div>
    """, unsafe_allow_html=True)

with ref_col3:
    st.markdown("""
    <div class="result-card" style="border-top: 4px solid #27ae60;">
        <h4>🟢 Healthy Leaf</h4>
        <p><b>Status:</b> No Disease</p>
        <p>Leaf is green and vibrant with no spots, lesions, or abnormal discoloration.</p>
        <p><b>Risk Level:</b> ✅ None</p>
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────

st.markdown("""
<div class="footer">
    🥔 Potato Disease Detection System &nbsp;|&nbsp;
    Built with TensorFlow, FastAPI & Streamlit &nbsp;|&nbsp;
    Dataset: PlantVillage (Kaggle)
</div>
""", unsafe_allow_html=True)
