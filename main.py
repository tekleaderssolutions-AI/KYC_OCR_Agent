import os
import re
import json
import csv
import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np
import cv2
import easyocr

# ---------------------------------
# CONFIG
# ---------------------------------
MODELS_DIR = "indian-id-validator/models"
MAX_SIZE = 1600
CSV_PATH = "data/kyc_output.csv"     # safe folder

os.makedirs("data", exist_ok=True)

st.set_page_config(page_title="KYC OCR", layout="wide")


# ---------------------------------
# HELPERS
# ---------------------------------
def resize(img):
    h, w = img.shape[:2]
    if max(h, w) <= MAX_SIZE:
        return img
    scale = MAX_SIZE / max(h, w)
    return cv2.resize(img, (int(w * scale), int(h * scale)))


def pil_to_cv2(img):
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def cv2_to_pil(img):
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


def extract_boxes(result):
    out = []
    boxes = result.boxes
    names = result.names

    for i in range(len(boxes.xyxy)):
        x1, y1, x2, y2 = map(int, boxes.xyxy[i].cpu().numpy())
        label = names[int(boxes.cls[i].cpu().numpy())]
        out.append({"label": label, "xyxy": (x1, y1, x2, y2)})
    return out


def ocr_crop(pil_img, xyxy, reader):
    x1, y1, x2, y2 = xyxy
    crop = pil_img.crop((x1, y1, x2, y2))
    try:
        text_list = reader.readtext(np.array(crop), detail=0)
        return " ".join(text_list)
    except:
        return ""


# ---------------------------------
# SAVE EVERY RUN AS CSV ROW
# ---------------------------------
def append_to_csv(data, path=CSV_PATH):

    row = data["fields"]

    file_exists = os.path.exists(path)

    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


# ---------------------------------
# SMART EXTRACTION
# ---------------------------------
def extract_from_text(full_text, doc_type):

    text = full_text.replace("\n", " ")
    out = {}

    # ======== PAN ========
    if doc_type == "PAN":
        pan = re.search(r"\b[A-Z]{5}\d{4}[A-Z]\b", text)
        out["PAN_Number"] = pan.group() if pan else ""

        name_match = re.findall(r"[A-Z]{3,20}\s[A-Z]{3,20}", text)
        cleaned = [
            n for n in name_match
            if "GOVT" not in n and "INCOME" not in n and "CARD" not in n
        ]

        out["Name"] = cleaned[0] if cleaned else ""
        out["Father_Name"] = cleaned[1] if len(cleaned) > 1 else ""

        dob = re.search(r"\b\d{2}[/-]\d{2}[/-]\d{4}\b", text)
        out["DOB"] = dob.group() if dob else ""

    # ======== Aadhaar ========
    if doc_type == "Aadhaar":
        aadhaar = re.search(r"\b\d{4}\s\d{4}\s\d{4}\b", text)
        out["Aadhaar_Number"] = aadhaar.group() if aadhaar else ""

        dob = re.search(r"\b\d{2}[/-]\d{2}[/-]\d{4}\b", text)
        out["DOB"] = dob.group() if dob else ""

        yob = re.search(r"\b(19|20)\d{2}\b", text)
        out["YOB"] = yob.group() if yob else ""

        gender = re.search(r"\b(Male|Female)\b", text, re.I)
        out["Gender"] = gender.group() if gender else ""

    # ======== Voter ID ========
    if doc_type == "Voter ID":
        voter = re.search(r"\b[A-Z]{3}\d{7}\b", text)
        out["Voter_ID"] = voter.group() if voter else ""

    return out


# ---------------------------------
# UI
# ---------------------------------
st.title("🪪 Automatic KYC Data Extractor (YOLO + OCR + AI Parser)")

DOCUMENT_TYPES = {
    "Aadhaar": "Aadhaar_Card.pt",
    "PAN": "Pan_Card.pt",
    "Passport": "Passport.pt",
    "Driving Licence": "Driving_License.pt",
    "Voter ID": "Voter_Id.pt"
}

doc_type = st.selectbox("Select Document Type", list(DOCUMENT_TYPES.keys()))
uploaded = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])

if uploaded:

    # Load Image
    pil_raw = Image.open(uploaded).convert("RGB")
    cv_img = resize(pil_to_cv2(pil_raw))
    pil_img = cv2_to_pil(cv_img)

    st.image(pil_img, caption="Uploaded Image", use_container_width=True)

    # Load YOLO
    model = YOLO(os.path.join(MODELS_DIR, DOCUMENT_TYPES[doc_type]))
    reader = easyocr.Reader(["en"], gpu=False)

    # Detect fields
    result = model(cv_img, verbose=False)[0]
    boxes = extract_boxes(result)

    # Show annotated
    st.image(result.plot(), caption="Detected Fields", use_container_width=True)

    # Extract YOLO → OCR crops (ignore numeric keys)
    field_data = {}
    for b in boxes:
        txt = ocr_crop(pil_img, b["xyxy"], reader)
        if txt.strip():
            field_data[b["label"]] = txt.strip()

    # Full OCR text
    full_text = "\n".join(reader.readtext(np.array(pil_img), detail=0))
    st.subheader("Full OCR Text")
    st.text_area("OCR Output", full_text, height=200)

    # Smart extraction
    smart_data = extract_from_text(full_text, doc_type)

    # FINAL MERGE — ignore YOLO numeric junk
    final_data = smart_data.copy()
    for k, v in field_data.items():
        if not k.isdigit():      # remove "0", "1", "2" keys
            final_data[k] = v

    # Show final clean result
    st.subheader("Extracted Structured Data")
    st.json(final_data)

    output = {
        "document_type": doc_type,
        "fields": final_data
    }

    # Save CSV row
    append_to_csv(output)
    st.success(f"✔ Saved to CSV: {CSV_PATH}")

    # Download JSON
    st.download_button(
        "Download JSON",
        data=json.dumps(output, indent=2),
        file_name=f"{doc_type}_ocr.json",
        mime="application/json"
    )
