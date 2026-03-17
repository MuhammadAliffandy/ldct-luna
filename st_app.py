import streamlit as st
import os
import cv2
import numpy as np
import SimpleITK as sitk
from PIL import Image
from dotenv import load_dotenv

# Local imports
from app.services.prediction_engine import PredictionEngine
from app.services.llm_service import get_clinical_report

# --- Initialization ---
load_dotenv()
st.set_page_config(
    page_title="LUNA16 AI Diagnostician",
    page_icon="🤖",
    layout="wide"
)

# --- Enhanced Styles ---
st.markdown("""
<style>
    .reportview-container {
        background: white;
    }
    .main {
        padding: 2rem;
        color: #1a1a1a;
    }
    .metric-card {
        padding: 1.5rem;
        background: #fdfdfd;
        border-radius: 10px;
        border: 1px solid #eee;
        box-shadow: 2px 2px 10px rgba(0,0,0,0.02);
    }
    .status-active {
        color: #ff4b4b;
        font-weight: 700;
    }
    .status-benign {
        color: #28a745;
        font-weight: 700;
    }
</style>
""", unsafe_allow_html=True)

# --- Service Loading ---
@st.cache_resource
def load_engine():
    model_path = os.getenv("MODEL_PATH", "luna16_model/best_mod_seg_se2_v2.keras")
    return PredictionEngine(model_path)

try:
    engine = load_engine()
except Exception as e:
    st.error(f"Failed to load AI Engine: {e}")
    st.stop()

# --- App Layout ---
st.title("🫁 LUNA16 AI Diagnostician")
st.write("Native LUNA16 integration for Lung Nodule Classification and Segmentation.")

col_input, col_viz = st.columns([1, 1.2], gap="large")

with col_input:
    st.subheader("📥 Data Input")
    uploaded_file = st.file_uploader("Upload CT Scan (.mhd, .raw, .png)", type=["mhd", "raw", "png", "jpg"])
    
    threshold = st.slider("Segmentation Confidence Threshold", 0.1, 0.9, 0.5)

    if uploaded_file:
        with st.spinner("Processing image..."):
            fname = uploaded_file.name
            ext = os.path.splitext(fname)[1].lower()
            
            try:
                if ext in ['.mhd', '.raw']:
                    # Temporary save for SimpleITK retrieval
                    with open("temp_upload" + ext, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    
                    itk_img = sitk.ReadImage("temp_upload" + ext)
                    vol = sitk.GetArrayFromImage(itk_img)
                    raw_img = vol[vol.shape[0] // 2] if len(vol.shape) == 3 else vol
                else:
                    img = Image.open(uploaded_file).convert('L')
                    raw_img = np.array(img)
                
                # Perform Prediction
                cls_proba, mask = engine.predict(raw_img)
                bboxes = engine.get_bounding_boxes(mask, threshold=threshold)
                
                # Save to sessions
                st.session_state['analysis'] = {
                    "raw": raw_img,
                    "mask": mask,
                    "bboxes": bboxes,
                    "proba": cls_proba
                }
                st.success("Analysis Complete!")

            except Exception as e:
                st.error(f"Error: {e}")

if 'analysis' in st.session_state:
    data = st.session_state['analysis']
    cls_idx = np.argmax(data['proba'])
    label = "Nodule Detected" if cls_idx == 1 else "Benign / No Nodule"
    confidence = data['proba'][cls_idx]
    
    with col_viz:
        st.subheader("🖼️ Visualization")
        
        # Pre-normalize for display
        norm_img = ((data['raw'] - data['raw'].min()) / (data['raw'].max() - data['raw'].min() + 1e-7) * 255).astype(np.uint8)
        norm_img = cv2.resize(norm_img, (512, 512))
        display_rgb = cv2.cvtColor(norm_img, cv2.COLOR_GRAY2RGB)
        
        # Prepare overlays
        mask_rs = cv2.resize(data['mask'], (512, 512))
        mask_binary = (mask_rs > threshold).astype(np.uint8)
        
        # Draw on copy
        overlay = display_rgb.copy()
        overlay[mask_binary == 1] = [255, 0, 0] # Highlight mask in Red
        
        # Draw Bboxes
        for b in data['bboxes']:
            # Scale coordinates from 256 to 512
            s = 512 / 256
            sx, sy, sw, sh = int(b[0]*s), int(b[1]*s), int(b[2]*s), int(b[3]*s)
            cv2.rectangle(overlay, (sx, sy), (sx+sw, sy+sh), (0, 255, 255), 2)
            
        final_view = cv2.addWeighted(display_rgb, 0.7, overlay, 0.3, 0)
        st.image(final_view, caption=f"{label} (Confidence: {confidence:.1%})", use_container_width=True)
        
        st.markdown(f"**Findings Status:** <span class='{'status-active' if cls_idx==1 else 'status-benign'}'>{label}</span>", unsafe_allow_html=True)
        st.write(f"Confidence score calculated as {confidence:.4f}")

    # --- Clinical Report Partition ---
    st.divider()
    st.subheader("📋 Clinical Diagnostic Report")
    
    if st.button("✨ Generate AI Report"):
        with st.spinner("AI is analyzing findings..."):
            report_data = {
                "label": label,
                "confidence": confidence,
                "num_nodules": len(data['bboxes'])
            }
            report_text = get_clinical_report(report_data)
            st.markdown(report_text)
            st.download_button("Download Report (MD)", report_text, file_name="luna_report.md")
else:
    with col_viz:
        st.info("Input a patient scan on the left to generate the diagnostic dashboard.")
