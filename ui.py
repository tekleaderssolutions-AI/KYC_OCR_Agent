"""
ui_streamlit_yolo.py

Streamlit UI that:
- Loads all YOLO .pt models from ./models/
- Runs each model on the uploaded image and picks the best model (highest summed box confidence)
- Crops detected boxes, runs EasyOCR on each crop
- Shows annotated image, detected-field OCR, full-image OCR and allows JSON download

Usage:
    streamlit run ui_streamlit_yolo.py
"""

import os
import glob
import json
from typing import Dict, List, Tuple

import streamlit as st
from PIL import Image
import numpy as np
import cv2
from ultralytics import YOLO
import easyocr

# ----------------------------
# Config
# ----------------------------
MODELS_DIR = r"indian-id-validator\models"          # directory with your .pt models
DETECTION_CONF_THRESHOLD = 0.25  # confidence threshold for counting boxes
EASYOCR_GPU = False            # set True if you want EasyOCR to use GPU (if available)
MAX_IMAGE_DIM = 1600          # resize longest side to this for inference speed/consistency

st.set_page_config(layout="wide", page_title="YOLO KYC Auto-Detect + OCR")

# ----------------------------
# Utility functions
# ----------------------------
@st.cache_resource(show_spinner=False)
def load_models(models_dir: str) -> Dict[str, YOLO]:
    """Load .pt files in models_dir. Returns dict name->YOLO model."""
    models = {}
    pt_files = sorted(glob.glob(os.path.join(models_dir, "*.pt")))
    for p in pt_files:
        model_name = os.path.splitext(os.path.basename(p))[0].lower()
        try:
            models[model_name] = YOLO(p)  # Ultralytics YOLO
            st.info(f"Loaded model: {model_name}")
        except Exception as e:
            st.error(f"Failed to load model {p}: {e}")
    return models

@st.cache_resource(show_spinner=False)
def get_easyocr_reader(use_gpu: bool = EASYOCR_GPU):
    return easyocr.Reader(['en'], gpu=use_gpu)

def pil_to_cv2(pil_img: Image.Image):
    arr = np.array(pil_img.convert("RGB"))
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

def cv2_to_pil(img_bgr: np.ndarray):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(img_rgb)

def resize_keep_ratio_cv2(img_bgr: np.ndarray, max_side: int = MAX_IMAGE_DIM):
    h, w = img_bgr.shape[:2]
    if max(h, w) <= max_side:
        return img_bgr
    scale = max_side / float(max(h, w))
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized

def run_model_inference(model: YOLO, img_bgr: np.ndarray):
    """Runs YOLO model and returns the results object from ultralytics."""
    # ultralytics expects RGB arrays
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    # model.predict returns Results object (list-like)
    results = model.predict(source=img_rgb, conf=0.01, verbose=False)
    return results

def extract_detections_from_results(results, min_conf=0.0) -> List[Dict]:
    """
    Convert ultralytics results to simple list of dicts:
    [{label, conf, xyxy (x1,y1,x2,y2)}...]
    """
    out = []
    if not results or len(results) == 0:
        return out
    r = results[0]
    boxes = getattr(r, "boxes", None)
    if boxes is None:
        return out
    # boxes has attributes .xyxy, .conf, .cls
    try:
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy()
        names = getattr(results[0].model, "names", None) or {}
        for (b, c, cl) in zip(xyxy, confs, clss):
            if float(c) < min_conf:
                continue
            x1, y1, x2, y2 = map(int, b[:4].tolist())
            label = names[int(cl)] if int(cl) in names else str(int(cl))
            out.append({"label": label, "conf": float(c), "xyxy": (x1, y1, x2, y2)})
    except Exception:
        # fallback: try boxes.data
        try:
            data = boxes.data.cpu().numpy()
            for row in data:
                x1, y1, x2, y2, conf, cls = row.tolist()
                if conf < min_conf: continue
                label = str(int(cls))
                out.append({"label": label, "conf": float(conf), "xyxy": (int(x1), int(y1), int(x2), int(y2))})
        except Exception:
            pass
    return out

def crop_and_ocr_text(pil_img: Image.Image, xyxy: Tuple[int,int,int,int], reader) -> str:
    x1, y1, x2, y2 = xyxy
    # clamp to image bounds
    w, h = pil_img.size
    x1 = max(0, min(x1, w-1)); x2 = max(0, min(x2, w-1))
    y1 = max(0, min(y1, h-1)); y2 = max(0, min(y2, h-1))
    if x2 <= x1 or y2 <= y1:
        return ""
    crop = pil_img.crop((x1, y1, x2, y2))
    arr = np.array(crop)
    try:
        ocr_res = reader.readtext(arr, detail=0)  # return strings only
        if isinstance(ocr_res, list):
            text = " ".join([t.strip() for t in ocr_res if isinstance(t, str) and t.strip()])
        else:
            text = str(ocr_res)
    except Exception:
        text = ""
    return text

# ----------------------------
# UI
# ----------------------------
st.title("YOLO KYC Auto-Detect + OCR (Streamlit)")
st.markdown("Upload an Aadhaar/PAN/Passport/Voter/DL image. The app will try each model in `models/`, pick the best one and extract fields.")

# Load models
if not os.path.exists(MODELS_DIR):
    st.error(f"Models directory not found: {MODELS_DIR}. Create it and put your .pt files (aadhaar.pt, pan.pt, ...).")
    st.stop()

with st.spinner("Loading models..."):
    models_dict = load_models(MODELS_DIR)

if not models_dict:
    st.error("No YOLO models loaded. Place your .pt files inside the models directory.")
    st.stop()

st.sidebar.header("Loaded Models")
for k in models_dict.keys():
    st.sidebar.write(f"- {k}")

# EasyOCR reader
reader = get_easyocr_reader()

uploaded = st.file_uploader("Upload image (jpg/png)", type=["jpg","jpeg","png"])
if uploaded is None:
    st.info("Upload an image to begin.")
    st.stop()

# Open and preprocess image
pil_img = Image.open(uploaded).convert("RGB")
cv_img = pil_to_cv2(pil_img)
cv_img = resize_keep_ratio_cv2(cv_img, max_side=MAX_IMAGE_DIM)
display_pil = cv2_to_pil(cv_img)
st.image(display_pil, caption="Input image (resized for inference)", use_column_width=True)

# Run each model and compute score
st.info("Running all models (one per document type) to choose the best match...")
model_scores = {}
model_dets = {}
model_results = {}

for name, model in models_dict.items():
    try:
        results = run_model_inference(model, cv_img)
        dets = extract_detections_from_results(results, min_conf=0.0)
        # score = sum(conf over threshold)
        score = sum(d["conf"] for d in dets if d["conf"] >= DETECTION_CONF_THRESHOLD)
        model_scores[name] = float(score)
        model_dets[name] = dets
        model_results[name] = results
    except Exception as e:
        model_scores[name] = 0.0
        model_dets[name] = []
        model_results[name] = None
        st.warning(f"Model {name} failed inference: {e}")

st.write("### Model scores (higher is better — summed confidences of boxes above threshold)")
st.json(model_scores)

# choose best model
best_model = max(model_scores, key=lambda k: model_scores[k])
best_score = model_scores[best_model]

if best_score <= 0:
    st.warning("No model produced confident detections. Falling back to whole-image OCR.")
    arr = np.array(display_pil)
    whole_ocr = reader.readtext(arr, detail=0)
    st.subheader("Full-image OCR (fallback)")
    st.text_area("OCR text", "\n".join(whole_ocr), height=300)
    st.stop()

st.success(f"Selected model: {best_model} (score={best_score:.3f})")

# Show annotated image for chosen model
best_results = model_results[best_model]
best_detections = [d for d in model_dets[best_model] if d["conf"] >= 0.0]

# Try to use ultralytics built-in plot (may return RGB numpy)
annotated_pil = None
try:
    annotated_np = best_results[0].plot()  # RGB np array
    annotated_pil = Image.fromarray(annotated_np)
except Exception:
    # fallback draw boxes manually
    annotated_cv = cv_img.copy()
    for d in best_detections:
        x1,y1,x2,y2 = d["xyxy"]
        if d["conf"] >= DETECTION_CONF_THRESHOLD:
            color = (0,255,0)
        else:
            color = (0,128,255)
        cv2.rectangle(annotated_cv, (x1,y1), (x2,y2), color, 2)
        label = f"{d['label']} {d['conf']:.2f}"
        cv2.putText(annotated_cv, label, (x1, max(y1-6,0)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    annotated_pil = cv2_to_pil(annotated_cv)

st.image(annotated_pil, caption=f"Detections by {best_model}", use_column_width=True)

# Crop each detected field and run OCR
extracted_fields = {}
for d in best_detections:
    if d["conf"] < DETECTION_CONF_THRESHOLD:
        continue
    label = d["label"]
    xyxy = d["xyxy"]
    text = crop_and_ocr_text(display_pil, xyxy, reader)
    if text:
        if label in extracted_fields:
            extracted_fields[label] += " | " + text
        else:
            extracted_fields[label] = text

# Also provide whole-image OCR to help fill missing fields
arr_full = np.array(display_pil)
whole_ocr_list = reader.readtext(arr_full, detail=0)
whole_ocr_text = "\n".join(whole_ocr_list)

col1, col2 = st.columns([1,1])
with col1:
    st.subheader("Field OCR (from detected boxes)")
    if extracted_fields:
        st.json(extracted_fields)
    else:
        st.info("No fields above confidence threshold were OCR'ed. Try lowering the threshold or check model labels.")

with col2:
    st.subheader("Whole-image OCR")
    st.text_area("OCR text", whole_ocr_text, height=300)

# Download JSON
payload = {
    "model_used": best_model,
    "model_score": best_score,
    "fields": extracted_fields,
    "full_text": whole_ocr_text
}
st.download_button("Download result JSON", data=json.dumps(payload, indent=2), file_name="kyc_result.json", mime="application/json")

st.success("Done — review extracted fields and download JSON.")
