import streamlit as st
import os
import cv2
import numpy as np
import SimpleITK as sitk
from PIL import Image
from dotenv import load_dotenv

# Local imports
from app.services.prediction_engine import PredictionEngine
from app.services.llm_service import chat_with_radiologyai

# --- Initialization ---
load_dotenv()
st.set_page_config(
    page_title="LDCT AI Diagnostician",
    page_icon="🤖",
    layout="wide"
)

# --- Enhanced Styles ---
st.markdown("""
<style>
    .metric-card {
        padding: 1.5rem;
        background: #ffffff;
        border-radius: 10px;
        border: 1px solid #e5e7eb;
        box-shadow: 0 1px 4px rgba(0,0,0,0.06);
    }
    .status-active {
        color: #dc2626;
        font-weight: 700;
    }
    .status-benign {
        color: #16a34a;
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
st.title("🫁 LDCT AI Diagnostician")
st.write("Native LDCT integration for Lung Nodule Classification and Segmentation.")

col_input, col_viz = st.columns([1, 1.2], gap="large")

with col_input:
    st.subheader("📥 Data Input")
    st.caption("PNG: upload one file. MHD: upload **both** the `.mhd` and `.raw` files together.")
    uploaded_files = st.file_uploader(
        "Upload CT Scan (.mhd + .raw pair, or .png)",
        type=["mhd", "raw", "zraw", "png", "jpg"],
        accept_multiple_files=True
    )

    threshold = st.slider("Segmentation Confidence Threshold", 0.1, 0.9, 0.5)

    if uploaded_files:
        with st.spinner("Processing image..."):
            try:
                raw_img = None
                temp_dir = "temp_mhd_upload"
                os.makedirs(temp_dir, exist_ok=True)

                # Check if MHD/RAW pair was uploaded
                mhd_file = next((f for f in uploaded_files if f.name.lower().endswith('.mhd')), None)
                png_file  = next((f for f in uploaded_files
                                  if f.name.lower().endswith(('.png', '.jpg'))), None)

                if mhd_file:
                    # Save ALL uploaded files to temp dir (mhd + raw/zraw companion)
                    saved_mhd_path = None
                    for uf in uploaded_files:
                        save_path = os.path.join(temp_dir, uf.name)
                        with open(save_path, "wb") as f:
                            f.write(uf.getbuffer())
                        if uf.name.lower().endswith('.mhd'):
                            saved_mhd_path = save_path

                    if saved_mhd_path is None:
                        st.error("Could not locate .mhd file after saving. Please retry.")
                    else:
                        # Check .raw companion exists
                        expected_raw = saved_mhd_path.replace('.mhd', '.raw')
                        expected_zraw = saved_mhd_path.replace('.mhd', '.zraw')
                        has_companion = os.path.exists(expected_raw) or os.path.exists(expected_zraw)
                        if not has_companion:
                            st.warning(
                                "⚠️ `.raw` companion file not found alongside the `.mhd`. "
                                "Please upload **both** `.mhd` and `.raw` files together."
                            )

                        itk_img = sitk.ReadImage(saved_mhd_path)
                        vol = sitk.GetArrayFromImage(itk_img)   # (Z, Y, X) HU values
                        # Pick the middle axial slice
                        raw_img = vol[vol.shape[0] // 2].astype(np.float32) if vol.ndim == 3 else vol.astype(np.float32)

                elif png_file:
                    img = Image.open(png_file).convert('L')
                    raw_img = np.array(img, dtype=np.float32)

                else:
                    st.info("Please upload a .mhd+.raw pair or a .png file.")

                if raw_img is not None:
                    # Perform Prediction
                    cls_proba, mask = engine.predict(raw_img)
                    bboxes = engine.get_bounding_boxes(mask, threshold=threshold)

                    # Grad-CAM (heatmap returned at native conv resolution ~32×32)
                    with st.spinner("Computing Grad-CAM attention map..."):
                        heatmap, gc_cls, gc_prob = engine.compute_gradcam(raw_img)

                    # Save to session
                    st.session_state['analysis'] = {
                        "raw":    raw_img,
                        "mask":   mask,
                        "bboxes": bboxes,
                        "proba":  cls_proba,
                        "heatmap": heatmap,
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
        st.subheader("🖼️ Segmentation Overlay")

        # Pre-normalize raw image → (512, 512) RGB uint8
        norm_img = ((data['raw'] - data['raw'].min()) /
                    (data['raw'].max() - data['raw'].min() + 1e-7) * 255).astype(np.uint8)
        norm_img = cv2.resize(norm_img, (512, 512))
        display_rgb = cv2.cvtColor(norm_img, cv2.COLOR_GRAY2RGB)

        # Segmentation mask overlay
        mask_rs = cv2.resize(data['mask'], (512, 512))
        mask_binary = (mask_rs > threshold).astype(np.uint8)
        overlay = display_rgb.copy()
        overlay[mask_binary == 1] = [255, 0, 0]

        # Segmentation bounding boxes (cyan)
        for b in data['bboxes']:
            s = 512 / 256
            sx, sy, sw, sh = int(b[0]*s), int(b[1]*s), int(b[2]*s), int(b[3]*s)
            cv2.rectangle(overlay, (sx, sy), (sx+sw, sy+sh), (0, 255, 255), 2)

        final_view = cv2.addWeighted(display_rgb, 0.7, overlay, 0.3, 0)
        st.image(final_view,
                 caption=f"{label} (Confidence: {confidence:.1%})",
                 use_container_width=True)

        st.markdown(
            f"**Findings Status:** <span class='{'status-active' if cls_idx==1 else 'status-benign'}'>"
            f"{label}</span>",
            unsafe_allow_html=True
        )
        st.write(f"Confidence score: {confidence:.4f}")

    # ── Grad-CAM Decision Map ────────────────────────────────────────────────
    st.divider()
    st.subheader("🔥 Grad-CAM Decision Map")
    st.caption(
        "AI-powered attention analysis · "
        "The model highlights regions that influenced its decision. "
        "Green boxes mark the highest-attention areas. "
        "The focused view shows attention within the segmented nodule region."
    )

    # ── Shared base image: HU-windowed [0,1] — IDENTICAL to X_test[idx] in notebook ──
    # engine.preprocess() applies the same HU windowing the model was trained with.
    # This is the correct background for overlay_gradcam, matching the notebook:
    #   gradcam_overlay = overlay_gradcam(img, heatmap)   where img = X_test[idx]
    X_display = engine.preprocess(data['raw'])   # (1, 256, 256, 3) float32
    img_rgb_f = X_display[0]                     # (256, 256, 3) float32 in [0,1]
    img_uint8 = np.uint8(255 * img_rgb_f)        # (256, 256, 3) uint8


    # heatmap is at NATIVE conv resolution (e.g. 32×32), same as notebook
    heatmap = data['heatmap']                           # (h, w) float32 in [0,1]
    hm_h, hm_w = heatmap.shape[:2]                     # e.g. 32, 32

    # ── Segmentation mask at 256×256 for display ──────────────────────────────
    seg_mask_f   = data['mask'][:, :, 0] if data['mask'].ndim == 3 else data['mask']
    seg_mask_256 = cv2.resize(seg_mask_f, (256, 256))   # (256,256) float32

    # ── Layout: 4 columns matching notebook's fig axes[row, 0..3] ─────────────
    col_ct, col_gc, col_seg, col_focus = st.columns(4)

    # Col 0 — Original CT (notebook axes[row,0]: imshow(img, cmap='gray'))
    with col_ct:
        st.image(img_uint8, use_container_width=True,
                 caption=f"CT (HU-windowed)\n{label} · p={confidence:.3f}")

    # Col 1 — GradCAM overlay (notebook axes[row,1]: gradcam_overlay = overlay_gradcam(img, heatmap))
    # overlay_gradcam upscales heatmap from 32×32 → 256×256 with INTER_LINEAR (smooth gradient)
    gradcam_img  = engine.overlay_gradcam(img_rgb_f, heatmap, alpha=0.45)
    gc_with_bbox = gradcam_img.copy()

    # get_gradcam_bboxes works on the native-res heatmap → bboxes in 32×32 coords.
    # Scale to 256×256 space before drawing on the display image.
    gc_bboxes_native = engine.get_gradcam_bboxes(heatmap, threshold=0.80)
    scale_x = 256 / hm_w
    scale_y = 256 / hm_h
    for (x, y, w, h) in gc_bboxes_native:
        sx = int(x * scale_x);  sy = int(y * scale_y)
        sw = int(w * scale_x);  sh = int(h * scale_y)
        cv2.rectangle(gc_with_bbox, (sx, sy), (sx + sw, sy + sh), (0, 255, 0), 2)

    with col_gc:
        st.image(gc_with_bbox, use_container_width=True,
                 caption=f"GradCAM · {len(gc_bboxes_native)} region(s) [thresh=0.80]")

    # Col 2 — Segmentation mask (notebook axes[row,2])
    # Notebook: imshow(img, 'gray')  +  imshow(seg_mask, cmap='hot', alpha=0.5)
    # Streamlit equivalent: 50/50 addWeighted of grayscale CT + HOT colormap mask
    seg_hot      = cv2.applyColorMap(np.uint8(255 * seg_mask_256), cv2.COLORMAP_HOT)
    seg_hot      = cv2.cvtColor(seg_hot, cv2.COLOR_BGR2RGB)
    seg_composed = cv2.addWeighted(img_uint8, 0.5, seg_hot, 0.5, 0)

    with col_seg:
        dice_area = float(np.sum(seg_mask_256 > threshold))
        st.image(seg_composed, use_container_width=True,
                 caption=f"Segmentation Mask (hot, α=0.5) · {dice_area:.0f} px > thresh")

    # Col 3 — Focused: GradCAM × Segmentation (notebook axes[row,3])
    # Notebook exact formula:
    #   seg_binary = (seg_mask > 0.5).astype(float32)
    #   masked_heatmap = heatmap * cv2.resize(seg_binary, heatmap.shape[::-1])
    #   seg_focus_overlay = overlay_gradcam(img, masked_heatmap, alpha=0.55)
    #
    # heatmap.shape is (hm_h, hm_w); heatmap.shape[::-1] = (hm_w, hm_h) — cv2 size fmt
    seg_binary = (seg_mask_256 > threshold).astype(np.float32)
    seg_binary_small = cv2.resize(seg_binary, (hm_w, hm_h))        # resize DOWN to 32×32
    masked_hm        = heatmap * seg_binary_small                   # element-wise at 32×32

    if masked_hm.max() > 0:
        # overlay_gradcam upscales masked_hm from 32×32 → 256×256 (smooth)
        focused_overlay = engine.overlay_gradcam(img_rgb_f, masked_hm, alpha=0.55)
        focus_caption   = "Segmentation × GradCAM (decision within seg. region)"
    else:
        focused_overlay = gradcam_img   # fallback: show full GradCAM
        focus_caption   = "⚠️ No segmentation region — showing full GradCAM"

    with col_focus:
        st.image(focused_overlay, use_container_width=True, caption=focus_caption)

    # ── AI Chatbot ────────────────────────────────────────────────────────────
    st.divider()
    st.subheader("💬 Ask RadiologyAI")
    st.caption(
        "Chat with the AI about this scan — ask about the findings, "
        "attention regions, segmentation, or clinical follow-up recommendations."
    )

    # Initialise chat history in session state
    if 'chat_history' not in st.session_state:
        st.session_state['chat_history'] = []

    # Build analysis context for the LLM
    chat_context = {
        "label":      label,
        "confidence": float(confidence),
        "bboxes":     data['bboxes'],
        "heatmap":    data['heatmap'],
    }

    # Render existing conversation
    for msg in st.session_state['chat_history']:
        with st.chat_message(msg['role']):
            st.markdown(msg['content'])

    # Chat input
    user_input = st.chat_input("Ask anything about the scan result...")
    if user_input:
        # Show user message
        st.session_state['chat_history'].append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        # Get AI reply
        with st.chat_message("assistant"):
            with st.spinner("RadiologyAI is thinking..."):
                reply = chat_with_radiologyai(
                    st.session_state['chat_history'],
                    chat_context
                )
            st.markdown(reply)

        st.session_state['chat_history'].append({"role": "assistant", "content": reply})

else:
    with col_viz:
        st.info("Upload a patient scan on the left to generate the diagnostic dashboard.")
