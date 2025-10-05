import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow import keras
import time
import base64
from io import BytesIO
from fpdf import FPDF
import re
import cv2
import plotly.express as px
# --- Maintenance AI Assistant Knowledge Base ---
maintenance_qa = {
    "galvanic corrosion": "Use insulating materials between dissimilar metals and apply protective coatings to prevent galvanic corrosion.",
    "pitting corrosion": "Regularly inspect and clean surfaces. Apply passivation treatments to reduce localized attacks.",
    "marine environment": "Use marine-grade stainless steel and apply epoxy coatings or sacrificial anodes to resist saltwater corrosion.",
    "coating": "Zinc-rich epoxy primers and polyurethane topcoats are recommended for long-term corrosion protection.",
    "prevention": "Regular maintenance, use of corrosion-resistant alloys, and environmental control are key to preventing corrosion.",
    "uniform corrosion": "Use barrier coatings and ensure proper drainage to prevent uniform corrosion.",
    "rust removal": "Mechanical brushing, sandblasting, or using rust converters can help remove rust before coating.",
}

st.set_page_config(page_title="Corrosion Detection App", layout="wide")
st.markdown("<h1 style='text-align: center; color: teal;'>🧪 Corrosion Detection App</h1>", unsafe_allow_html=True)
st.markdown("<h3 style='text-align: center; color: gray;'>👋 Welcome! Start by uploading your image below.</h3>", unsafe_allow_html=True)
st.markdown("<h5 style='text-align: center; color: gray;'>🛠️ Your corrosion inspection assistant is ready!</h5>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: darkgray;'>📁 Use the sidebar to upload a single image or multiple images for batch analysis.</p>", unsafe_allow_html=True)

# --- Session State ---
if "history" not in st.session_state:
    st.session_state.history = []

# --- Session State Initialization ---
default_states = {
    "dark_mode": False,
    "image_uploaded": False,
    "run_analysis": False,
    "show_suggestion": False,
    "history": [],
    "uploaded_images": [],
    "batch_results": []
}

for key, default in default_states.items():
    if key not in st.session_state:
        st.session_state[key] = default


# --- Load Model ---
model_path = "C:/MCA/corrosion-detection-app/corrosion_classification_model.keras"
@st.cache_resource
def load_model():
    return keras.models.load_model(model_path)
model = load_model()

# --- Rust Percentage & Severity ---
def classify_severity_numpy(pil_image):
    img = np.array(pil_image.convert("RGB"))
    lower_rust = np.array([80, 20, 0])
    upper_rust = np.array([255, 160, 90])
    rust_mask = np.all((img >= lower_rust) & (img <= upper_rust), axis=-1)
    rust_pixels = np.count_nonzero(rust_mask)
    total_pixels = img.shape[0] * img.shape[1]
    rust_percentage = (rust_pixels / total_pixels) * 100

    if rust_percentage < 30:
        severity = "🟨 Low Severity"
    elif rust_percentage < 70:
        severity = "🟧 Moderate Severity"
    else:
        severity = "🟥 High Severity"

    return severity, rust_percentage
def highlight_rust_areas(pil_image):
    img = np.array(pil_image.convert("RGB"))
    rust_lower = np.array([80, 20, 0])
    rust_upper = np.array([255, 160, 90])

    # Create rust mask
    rust_mask = cv2.inRange(img, rust_lower, rust_upper)

    # Create overlay image
    overlay = img.copy()
    overlay[rust_mask > 0] = [255, 0, 0]  # Red highlight for rust areas

    # Blend original and overlay
    highlighted = cv2.addWeighted(img, 0.7, overlay, 0.3, 0)

    return Image.fromarray(highlighted)
# --- Corrosion Type Suggestion Based on Rust ---
def get_corrosion_type_by_rust(rust_percentage):
    if rust_percentage < 5:
        return "No Corrosion", "No action needed."
    elif rust_percentage < 30:
        return "Uniform Corrosion", "Repaint the surface and monitor regularly."
    elif rust_percentage < 70:
        return "Pitting Corrosion", "Perform localized repairs and apply protective coating."
    else:
        return "Galvanic Corrosion", "Inspect material combinations and apply insulation."

# --- Prediction Function ---
def predict_image(img):
    img_resized = img.resize((224, 224))
    img_array = np.array(img_resized) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    with st.spinner("🔍 Analyzing image... Please wait..."):
        time.sleep(1)
        prediction = model.predict(img_array)[0][0]

    rust_severity, rust_percentage = classify_severity_numpy(img)
    corrosion_type, suggestion = get_corrosion_type_by_rust(rust_percentage)

    if prediction < 0.5:
        corrosion_status = "🛑 Corrosion Detected"
        confidence = f"(Confidence: {100 - prediction * 100:.2f}%)"
        lifespan = "⚠️ Less than 15 years"
    else:
        corrosion_status = "✅ No Corrosion Detected"
        rust_severity = "🟩 No Rust Detected"
        confidence = f"(Confidence: {prediction * 100:.2f}%)"
        lifespan = "✅ 15+ years"
        corrosion_type = "No Corrosion"
        suggestion = "No action needed."

    return corrosion_status, confidence, rust_severity, lifespan, rust_percentage, corrosion_type, suggestion

# --- Emoji Removal ---
def remove_emojis(text):
    return text.encode("latin-1", "ignore").decode("latin-1")

# --- Sidebar Settings ---
with st.sidebar:
    st.header("⚙️ Settings")
    st.session_state.dark_mode = st.toggle("🌙 Dark Mode", value=st.session_state.dark_mode)
    # Sidebar input option
    input_method = st.sidebar.radio("📷 Choose Input Method", ["Upload Image", "Use Webcam"], key="input_source")
if "uploaded_single_img" not in st.session_state:
    st.session_state["uploaded_single_img"] = None


# --- Styling ---
if st.session_state.dark_mode:
    background = "#1c1c1c"
    text_color = "#ffffff"
    container_bg = "rgba(44, 44, 44, 0.95)"
    highlight_bg = "#333333"
else:
    background = "#e0f7fa"
    text_color = "#2c3e50"
    container_bg = "rgba(255, 255, 255, 0.9)"
    highlight_bg = "#f1f1f1"

st.markdown(f"""
    <style>
    html, body, [class*="css"]  {{
        font-family: 'Segoe UI', sans-serif;
        background: linear-gradient(to right, #e0eafc, #cfdef3);
        color: {text_color};
        background-attachment: fixed;
    }}
    .stApp {{
        background: linear-gradient(to right, #e0eafc, #cfdef3);
        background-attachment: fixed;
    }}
    .block-container {{
        background-color: {container_bg};
        border-radius: 15px;
        padding: 2rem;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.1);
    }}
    .suggestion-box {{
        background-color: #fff3e0;
        border-left: 6px solid #fb8c00;
        padding: 1rem;
        border-radius: 8px;
        color: {text_color};
    }}
    .footer-note {{
        color: {text_color};
        opacity: 0.8;
        text-align: center;
        font-size: 0.9rem;
    }}
    .uploaded-img img {{
        width: 220px !important;
        height: 160px !important;
        object-fit: cover;
        display: block;
        margin: 1rem auto;
        border-radius: 12px;
        box-shadow: 0 6px 18px rgba(0, 0, 0, 0.25);
    }}
    .corrosion-info-box {{
        background-color: #e3f2fd;
        padding: 1.5rem;
        border-left: 6px solid #1976d2;
        border-radius: 12px;
        margin-top: 1rem;
    }}
    </style>
""", unsafe_allow_html=True)

# --- Image Upload ---
if input_method != "Use Webcam":
    st.subheader("Step 1️⃣: Upload an Image")
with st.sidebar:
    uploaded_files = st.file_uploader("Upload one or more surface images...", type=["jpg", "png", "jpeg"], accept_multiple_files=True)
    if uploaded_files:
        st.session_state.image_uploaded = True
        st.session_state.run_analysis = False
        st.session_state.show_suggestion = False
        st.session_state.uploaded_images = uploaded_files
if input_method == "Use Webcam":
    st.subheader("Step 1️⃣: Capture Image from Webcam")

    run_webcam = st.checkbox("✅ Turn On Webcam", key="webcam_checkbox_toggle")
    frame_placeholder = st.empty()
    capture_btn_placeholder = st.empty()

    # Initialize session key once
    if "webcam_capture_triggered" not in st.session_state:
        st.session_state.webcam_capture_triggered = False

    if run_webcam and not st.session_state.webcam_capture_triggered:
        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            st.error("Unable to access the webcam.")
        else:
            # Define the capture button once before loop
            if capture_btn_placeholder.button("📷 Capture & Analyze", key="webcam_capture_btn_once"):
                st.session_state.webcam_capture_triggered = True
                


            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    st.error("Failed to read from webcam.")
                    break

                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_placeholder.image(frame_rgb, channels="RGB", caption="Live Webcam Feed")

                if st.session_state.webcam_capture_triggered:
                    img = Image.fromarray(frame_rgb)
                    st.session_state.captured_from_webcam = img
                    st.session_state.image_uploaded = True
                    st.session_state.run_analysis = True
                    st.session_state.analysis_source = "webcam"

                    cap.release()
                    break

            cap.release()
            cv2.destroyAllWindows()


if ("uploaded_images" in st.session_state and len(st.session_state.uploaded_images) == 1 and "captured_from_webcam" not in st.session_state ):

    st.subheader("Step 2️⃣: Run Corrosion Analysis on All Images")
    #if len(st.session_state.uploaded_images) == 1:
    uploaded_files = st.session_state.uploaded_images[0]
    img_bytes = uploaded_files.read()
    img = Image.open(BytesIO(img_bytes))
    #img = Image.open(BytesIO(img_bytes))
    st.session_state['uploaded_single_img'] = img  # ✅ REQUIRED for PDF

    #st.session_state.analysis_source = "upload"  # or "webcam" or "batch"


    if st.button("🔍 Run Analysis"):
        st.session_state.analysis_source = "upload"
        st.session_state.run_analysis = True
        result = predict_image(img)
        highlighted_img = highlight_rust_areas(img)
        st.image(highlighted_img, caption="🔍 Highlighted Rust Areas", width=220)

        # Save all result components to session for single PDF display
        st.session_state.corrosion_status = result[0]
        st.session_state.confidence = result[1]
        st.session_state.rust_severity = result[2]
        st.session_state.lifespan = result[3]
        st.session_state.rust_percentage = result[4]
        st.session_state.corrosion_type = result[5]
        st.session_state.suggestion = result[6]
        from datetime import datetime
        import plotly.express as px
        # 🚀 Initialize timeline history if not already
        if "timeline_history" not in st.session_state:
            st.session_state.timeline_history = []
        # 🧾 Add current timestamp and rust % to the timeline
        st.session_state.timeline_history.append({
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "rust_percentage": st.session_state.rust_percentage
        })
        # 📈 Show timeline only if more than one record exists
        if len(st.session_state.timeline_history) > 1:
            st.subheader("📊 Corrosion Timeline Tracker")
            timestamps = [entry["timestamp"] for entry in st.session_state.timeline_history]
            rust_values = [entry["rust_percentage"] for entry in st.session_state.timeline_history]
            fig = px.line(x=timestamps, y=rust_values,labels={"x": "Time", "y": "Rust Percentage"},title="Rust Progression Over Time")
            st.plotly_chart(fig, use_container_width=True)

        st.session_state.history.append({
            'status': st.session_state.corrosion_status,
            'severity': st.session_state.rust_severity,
            'percentage': st.session_state.rust_percentage,
            'type': st.session_state.corrosion_type,
            'lifespan': st.session_state.lifespan,   # if you're calculating this
            'suggestion': st.session_state.suggestion
        })

    # 🔍 If image is captured from webcam, analyze it here
if "captured_from_webcam" in st.session_state and st.session_state.run_analysis and st.session_state.get("analysis_source") == "webcam":

    st.subheader("Step 2️⃣: Webcam Image Corrosion Analysis")
    img = st.session_state.captured_from_webcam
    st.session_state['uploaded_single_img'] = st.session_state.captured_from_webcam  # ✅ REQUIRED for PDF
    


    result = predict_image(img)
    highlighted_img = highlight_rust_areas(img)
    st.image(highlighted_img, caption="🔍 Highlighted Rust Areas", width=220)

    # Save result components to session (just like in single upload)
    st.session_state.corrosion_status = result[0]
    st.session_state.confidence = result[1]
    st.session_state.rust_severity = result[2]
    st.session_state.lifespan = result[3]
    st.session_state.rust_percentage = result[4]
    st.session_state.corrosion_type = result[5]
    st.session_state.suggestion = result[6]
    # 🧾 Show Prediction Results
    st.markdown("#### 🧠 Prediction Result")
    st.success(f"**Corrosion Status:** {st.session_state.corrosion_status}")
    #st.info(f"**Confidence:** {float(st.session_state.confidence)*100:.2f}%")
    st.warning(f"**Rust Severity:** {st.session_state.rust_severity}")
    st.write(f"**Estimated Lifespan:** {st.session_state.lifespan}")
    st.write(f"**Rust Percentage:** {st.session_state.rust_percentage:.2f}%")
    st.write(f"**Corrosion Type:** {st.session_state.corrosion_type}")

# 💡 Maintenance Suggestion
    st.markdown("#### 🔧 Maintenance Suggestion")
    st.code(st.session_state.suggestion, language="markdown")
    def generate_webcam_pdf():
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Arial", size=12)
        pdf.cell(200, 10, txt="Corrosion Detection Report (Webcam Image)", ln=True, align='C')
        pdf.ln(10)

    # Save webcam image temporarily
        image_path = "temp_webcam_image.jpg"
        st.session_state['uploaded_single_img'].save(image_path)

    # Add image to PDF
        pdf.image(image_path, x=60, y=30, w=90)
        pdf.ln(85)

    # Add analysis results
        pdf.multi_cell(0, 10, txt=f"Status: {remove_emojis(st.session_state.corrosion_status)}\n"
                              f"Confidence: {remove_emojis(str(st.session_state.confidence))}\n"
                              f"Rust Coverage: {st.session_state.rust_percentage:.2f}%\n"
                              f"Rust Severity: {remove_emojis(st.session_state.rust_severity)}\n"
                              f"Corrosion Type: {remove_emojis(st.session_state.corrosion_type)}\n"
                              f"Estimated Lifespan: {remove_emojis(st.session_state.lifespan)}\n"
                              f"Suggestion: {remove_emojis(st.session_state.suggestion)}")

    # Convert to downloadable BytesIO
        pdf_bytes = pdf.output(dest='S').encode('latin-1')
        return BytesIO(pdf_bytes)

# 📄 Add download button
if 'uploaded_single_img' in st.session_state and st.session_state.get("analysis_source") == "webcam":
    webcam_pdf_data = generate_webcam_pdf()
    st.download_button("📄 Download Webcam Report", data=webcam_pdf_data,
                       file_name="webcam_corrosion_report.pdf", mime="application/pdf")









    


    # Add to history
    st.session_state.history.append({
        'status': st.session_state.corrosion_status,
        'severity': st.session_state.rust_severity,
        'percentage': st.session_state.rust_percentage,
        'type': st.session_state.corrosion_type,
        'lifespan': st.session_state.lifespan,
        'suggestion': st.session_state.suggestion
    })

    # Reset run_analysis so it doesn't auto-trigger again
    st.session_state.run_analysis = False
    st.session_state['uploaded_single_img'] = img



elif len(st.session_state.uploaded_images) > 1:
    st.subheader("Step 2️⃣: Run Corrosion Analysis on All Images")
    if st.button("🔍 Run Batch Analysis"):
        st.session_state.run_analysis = True
        st.session_state.batch_results = []
        for idx, uploaded_file in enumerate(st.session_state.uploaded_images, 1):
            image_bytes = uploaded_file.read()
            img = Image.open(BytesIO(image_bytes))
                # Display the image with filename
            highlighted = highlight_rust_areas(img)
            st.markdown(f"#### 📷 Image {idx}: {uploaded_file.name}")
            st.image(highlighted, caption="🔍 Rust Highlight", width=220)
            result = predict_image(img)
            

            st.session_state.batch_results.append({
                "filename": uploaded_file.name,
                "image": img,
                "status": result[0],
                "confidence": result[1],
                "severity": result[2],
                "lifespan": result[3],
                "percentage": result[4],
                "type": result[5],
                "suggestion": result[6],
            })
        st.success(f"✅ Processed {len(st.session_state.batch_results)} images.")
            # 🔽 Add your chart section here
        if st.session_state.get("batch_results"):
            with st.expander("📈 View Analysis Charts"):
                st.subheader("📊 Batch Analysis Charts")
                rust_values = [entry["percentage"] for entry in st.session_state.batch_results]
                filenames = [entry["filename"] for entry in st.session_state.batch_results]
                severities = [remove_emojis(entry["severity"]) for entry in st.session_state.batch_results]
                types = [entry["type"] for entry in st.session_state.batch_results]
                # 1️⃣ Bar Chart for Rust Percentage
                fig1 = px.bar(x=filenames, y=rust_values, labels={'x': 'Image', 'y': 'Rust %'}, title="Rust Percentage per Image", color=rust_values, color_continuous_scale='Reds')
                st.plotly_chart(fig1, use_container_width=True)
                # 2️⃣ Pie Chart for Corrosion Type Distribution
                type_counts = {t: types.count(t) for t in set(types)}
                fig2 = px.pie(names=list(type_counts.keys()), values=list(type_counts.values()), 
                title="Corrosion Type Distribution")
                st.plotly_chart(fig2, use_container_width=True)
                # 3️⃣ Pie Chart for Rust Severity Distribution
                severity_counts = {s: severities.count(s) for s in set(severities)}
                fig3 = px.pie(names=list(severity_counts.keys()), values=list(severity_counts.values()), 
                title="Rust Severity Distribution")
                st.plotly_chart(fig3, use_container_width=True)
import zipfile

def generate_pdf_from_result(entry):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)
    pdf.cell(200, 10, txt="Corrosion Detection Report", ln=True, align='C')
    pdf.ln(10)

    # Save image temporarily
    temp_img_path = "temp_img.jpg"
    entry["image"].save(temp_img_path)

    pdf.image(temp_img_path, x=60, y=30, w=90)
    pdf.ln(85)

    pdf.multi_cell(0, 10, txt=f"Filename: {entry['filename']}\n"
                              f"Status: {remove_emojis(entry['status'])}\n"
                              f"Confidence: {remove_emojis(entry['confidence'])}\n"
                              f"Rust Coverage: {entry['percentage']:.2f}%\n"
                              f"Rust Severity: {remove_emojis(entry['severity'])}\n"
                              f"Corrosion Type: {remove_emojis(entry['type'])}\n"
                              f"Estimated Lifespan: {remove_emojis(entry['lifespan'])}\n"
                              f"Suggestion: {remove_emojis(entry['suggestion'])}")
    return pdf.output(dest="S").encode("latin-1")

# Generate ZIP
if st.session_state.get("batch_results"):
    zip_buffer = BytesIO()
    with zipfile.ZipFile(zip_buffer, "w") as zipf:
        for entry in st.session_state.batch_results:
            pdf_bytes = generate_pdf_from_result(entry)
            zipf.writestr(f"{entry['filename'].split('.')[0]}_report.pdf", pdf_bytes)

    zip_buffer.seek(0)
    st.download_button("📦 Download All PDF Reports (ZIP)", data=zip_buffer, file_name="corrosion_reports.zip", mime="application/zip")



if st.session_state.run_analysis and (("uploaded_images" in st.session_state and len(st.session_state.uploaded_images) == 1)or "captured_from_webcam" in st.session_state):

    st.subheader("Step 3️⃣: Prediction Results")
    st.markdown(f"""
        <div class='corrosion-info-box'>
        <h4>🤖 AI Prediction Result: {st.session_state.corrosion_status}</h4>
        <p><b>Confidence:</b> {st.session_state.confidence}</p>
        <p><b>Rust Coverage:</b> {st.session_state.rust_percentage:.2f}%</p>
        <p><b>Rust Severity:</b> {st.session_state.rust_severity}</p>
        <p><b>Corrosion Type:</b> {st.session_state.corrosion_type}</p>
        <p><b>Estimated Lifespan:</b> {st.session_state.lifespan}</p>
        </div>
    """, unsafe_allow_html=True)

    st.subheader("Step 4️⃣: Maintenance Suggestion")
    with st.expander("📋 View Suggestion"):
        st.markdown(f"""
            <div class='suggestion-box'>
                <strong>🧾 Maintenance Suggestion</strong><br>
                {st.session_state.suggestion}
            </div>
        """, unsafe_allow_html=True)

    # --- PDF Generation ---
    def generate_pdf():
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Arial", size=12)
        pdf.cell(200, 10, txt="Corrosion Detection Report", ln=True, align='C')
        pdf.ln(10)

        # Save uploaded image temporarily
        image_path = "temp_uploaded_image.jpg"
        st.session_state['uploaded_single_img'].save(image_path)


        # Add image to PDF
        pdf.image(image_path, x=60, y=30, w=90)
        pdf.ln(85)

        pdf.multi_cell(0, 10, txt=f"Status: {remove_emojis(st.session_state.corrosion_status)}\n"
                                  f"Confidence: {remove_emojis(st.session_state.confidence)}\n"
                                  f"Rust Coverage: {st.session_state.rust_percentage:.2f}%\n"
                                  f"Rust Severity: {remove_emojis(st.session_state.rust_severity)}\n"
                                  f"Corrosion Type: {remove_emojis(st.session_state.corrosion_type)}\n"
                                  f"Estimated Lifespan: {remove_emojis(st.session_state.lifespan)}\n"
                                  f"Suggestion: {remove_emojis(st.session_state.suggestion)}")
        pdf_bytes = pdf.output(dest='S').encode('latin-1')
        return BytesIO(pdf_bytes)
    if 'uploaded_single_img' in st.session_state:
        pdf_data = generate_pdf()
        st.download_button("📄 Download PDF Report", data=pdf_data, file_name="corrosion_report.pdf", mime="application/pdf")

# --- Playback History ---
if st.session_state.history:
    st.subheader("📜 Previous Analysis Results")
    for idx, entry in enumerate(reversed(st.session_state.history), 1):
        with st.expander(f"🔁 Result {len(st.session_state.history) - idx + 1}"):
            st.markdown(f"""
                <ul>
                    <li><b>Status:</b> {entry['status']}</li>
                    <li><b>Rust Severity:</b> {entry['severity']}</li>
                    <li><b>Rust Coverage:</b> {entry['percentage']:.2f}%</li>
                    <li><b>Corrosion Type:</b> {entry['type']}</li>
                    <li><b>Lifespan:</b> {entry['lifespan']}</li>
                    <li><b>Suggestion:</b> {entry['suggestion']}</li>
                </ul>
            """, unsafe_allow_html=True)

if not st.session_state.image_uploaded:
    st.markdown(f"""
        <div style='color: {text_color}; padding: 1rem;'>
        <h4>ℹ️ Instructions</h4>
        <ul>
            <li>Upload a clear image of a <b>corroded</b> or <b>clean</b> surface.</li>
            <li>Click on <b>Run Analysis</b> to get corrosion insights.</li>
            <li>Results will include rust, severity, confidence, and estimated lifespan, maintanence suggestion.</li>
        </ul>
        </div>
    """, unsafe_allow_html=True)
st.divider()
st.subheader("🧠 Maintenance Assistant")
st.markdown("Ask anything about corrosion types, prevention methods, or maintenance suggestions:")
st.caption("💬 Tip: Try keywords like 'galvanic corrosion', 'marine', 'coating', 'pitting' etc.")


user_query = st.text_input("🔍 Ask your question here:")
if st.button("Ask Assistant") and user_query:
    found = False
    for keyword, answer in maintenance_qa.items():
        if keyword.lower() in user_query.lower():
            st.success(f"💡 {answer}")
            found = True
            break
    if not found:
        st.info("🤖 Sorry, I don't have an answer for that yet. Please try a different question.")


st.divider()
st.markdown(f"<p class='footer-note'>🔬 Built for Industrial Surface Analysis | AI & Materials Research © 2025</p>", unsafe_allow_html=True)


