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
CLASSIFIER_MODEL = "Id_Classifier.pt"
MAX_SIZE = 1600
CSV_PATH = "data/kyc_output.csv"

os.makedirs("data", exist_ok=True)

st.set_page_config(page_title="KYC OCR", layout="wide")

# ---------------------------------
# HELPERS (Your previous helpers remain unchanged)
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
    boxes = getattr(result, "boxes", None)
    if boxes is None or boxes.xyxy is None:
        return out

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


# --------------------------
# APPEND TO CSV
# --------------------------
def append_to_csv(rows, path=CSV_PATH):
    if not rows:
        return
    
    fieldnames = sorted({k for row in rows for k in row.keys()})

    file_exists = os.path.exists(path)

    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)

        if not file_exists:
            writer.writeheader()

        for row in rows:
            writer.writerow(row)


# ---------------------------------
# SMART EXTRACTION (Your full logic stays untouched)
# ---------------------------------
def extract_from_text(full_text, doc_type, field_data=None):
    

    if field_data is None:
        field_data = {}

    text = full_text.replace("\n", " ")
    out = {}

    # ======== PAN CARD ========
    if doc_type == "PAN":
        clean_text = text.replace("O", "0")
        pan = re.search(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b", clean_text)
        out["PAN_Number"] = pan.group() if pan else ""

        names = re.findall(r"[A-Z]{3,15}\s[A-Z]{3,15}", text)
        cleaned = [n for n in names if "GOVT" not in n and "INCOME" not in n and "CARD" not in n]

        out["Name"] = cleaned[0] if cleaned else ""
        out["Father_Name"] = cleaned[1] if len(cleaned) > 1 else ""

        dob = re.search(r"\b\d{2}[/-]\d{2}[/-]\d{4}\b", text)
        out["DOB"] = dob.group() if dob else ""

    # ======== AADHAAR ========
    if doc_type == "Aadhaar":
        aadhaar = re.search(r"\b\d{4}\s\d{4}\s\d{4}\b", text)
        out["Aadhaar_Number"] = aadhaar.group() if aadhaar else ""

        yob = re.search(r"\b(19|20)\d{2}\b", text)
        out["YOB"] = yob.group() if yob else ""

    # ======== PASSPORT ========
    if doc_type == "Passport":
        pnum = re.search(r"\b[A-Z]\d{7}\b", text)
        out["passport_number"] = pnum.group() if pnum else ""

        lines = full_text.split("\n")
        mrz1 = next((l for l in lines if l.startswith("P<")), "")
        mrz2 = next((l for l in lines if re.search(r"\d{7}<", l)), "")

        out["mrz1"] = mrz1
        out["mrz2"] = mrz2

        # MRZ parsing
        if mrz1:
            parts = mrz1.split("<<")
            surname = parts[0][2:].replace("<", "")
            given = parts[1].replace("<", " ") if len(parts) > 1 else ""
            out["surname"] = surname.strip()
            out["given_name"] = given.strip()

        if mrz2:
            g = re.search(r"\d{7}<\w{3}\d{6}([MF])", mrz2)
            out["gender"] = "Male" if g and g.group(1) == "M" else "Female"

        # Detect Punjab correctly
        addr = re.search(r"[A-Za-z ]+(PUNJAB|Punjab|PUnJAB)", text)
        if addr:
            out["address"] = addr.group().replace("PUNJ AB", "PUNJAB")
            out["state"] = "Punjab"

        dob = re.search(r"\b\d{2}[/-]\d{2}[/-]\d{4}\b", text)
        out["dob"] = dob.group() if dob else ""

    # ======== VOTER ID ========
    if doc_type == "Voter ID":

        voter_id = ""
        name = ""
        relation = ""

        # Extract EPIC
        m = re.search(r"\b[A-Z0-9]{10,12}\b", text)
        if m:
            voter_id = m.group(0)

        # YOLO fields mapped:
        name = field_data.get("father", "")
        relation = field_data.get("date_of_issue", "")

        return {
            "Voter_ID": voter_id,
            "Name": name,
            "Relation_With": relation
        }

    # ======== DRIVING LICENCE ========
    if doc_type == "Driving Licence":

        dl = re.search(r"[A-Z]{2}\d{2}\s?\d{11}", text)
        out["DL_Number"] = dl.group() if dl else ""

        # Name
        out["Name"] = field_data.get("name", "")

        # DOB
        dob = re.search(r"\d{2}[/-]\d{2}[/-]\d{4}", text)
        out["DOB"] = dob.group() if dob else ""

        # DOI
        doi = re.findall(r"\d{2}[/-]\d{2}[/-]\d{4}", text)
        out["DOI"] = doi[1] if len(doi) >= 2 else ""

        # Expiry
        out["Expiry"] = doi[-1] if len(doi) >= 3 else ""

        # Blood Group
        bg = re.search(r"(A|B|AB|O)[+-]", text)
        out["Blood_Group"] = bg.group() if bg else ""

    return out

    ...  # <-- keep your entire extraction logic unchanged


# ---------------------------------
# NEW MULTI-DOCUMENT WORKFLOW
# ---------------------------------
st.title("🪪 Multi-Document KYC Extractor (Auto Classification → YOLO → OCR)")

uploaded_files = st.file_uploader("Upload One or More ID Images", 
                                  type=["jpg", "jpeg", "png"], 
                                  accept_multiple_files=True)

if not uploaded_files:
    st.stop()


# -----------------------------
# LOAD CLASSIFIER MODEL
# -----------------------------
classifier_model = YOLO(os.path.join(MODELS_DIR, CLASSIFIER_MODEL))

# Mapping document types → model file
DETECTOR_MODELS = {
    "Aadhaar": "Aadhaar_Card.pt",
    "PAN": "Pan_Card.pt",
    "Passport": "Passport.pt",
    "Driving Licence": "Driving_License.pt",
    "Voter ID": "Voter_Id.pt"
}

CLASSIFIER_LABEL_TO_DOC = {
    "aadhar_front": "Aadhaar",
    "aadhar_back": "Aadhaar",
    "pan_card_front": "PAN",
    "passport": "Passport",
    "voter_id": "Voter ID",
    "driving_license_front": "Driving Licence",
    "driving_license_back": "Driving Licence"
}


def classify_document(cv_img):
    result = classifier_model(cv_img, conf=0.01, verbose=False)[0]
    probs = getattr(result, "probs", None)
    if probs is None:
        return None

    top_idx = int(probs.top1)
    label = result.names.get(top_idx)
    doc_type = CLASSIFIER_LABEL_TO_DOC.get(label)
    confidence = float(probs.top1conf) if hasattr(probs, "top1conf") else 0.0

    if not doc_type:
        return None

    return {
        "label": label,
        "doc_type": doc_type,
        "confidence": confidence
    }

# All extracted rows before grouping
all_docs_data = []

reader = easyocr.Reader(["en"], gpu=False)

# ============================================
# PROCESS EACH UPLOADED DOCUMENT
# ============================================
for uploaded in uploaded_files:

    st.subheader(f"📄 Processing: {uploaded.name}")

    pil_raw = Image.open(uploaded).convert("RGB")
    cv_img = resize(pil_to_cv2(pil_raw))
    pil_img = cv2_to_pil(cv_img)

    # Step 1 — Classify document
    classification = classify_document(cv_img)
    if classification is None:
        st.error("❌ Could not classify document")
        continue

    doc_type = classification["doc_type"]
    st.write(f"➡ Detected Document Type: **{doc_type}** ({classification['confidence'] * 100:.1f}%)")

    # Step 2 — Load the right YOLO model
    detector_name = DETECTOR_MODELS.get(doc_type)
    if detector_name is None:
        st.error(f"⚠ No detector configured for document type {doc_type}")
        continue

    det_model = YOLO(os.path.join(MODELS_DIR, detector_name))

    det_result = det_model(cv_img, conf=0.01, verbose=False)[0]
    boxes = extract_boxes(det_result)

    field_data = {}
    for b in boxes:
        text = ocr_crop(pil_img, b["xyxy"], reader)
        if text.strip() and not b["label"].isdigit():
            field_data[b["label"]] = text.strip()

    full_text = "\n".join(reader.readtext(np.array(pil_img), detail=0))

    structured = extract_from_text(full_text, doc_type, field_data)
    structured.update(field_data)
    structured["Document_Type"] = doc_type
    structured["File_Name"] = uploaded.name

    st.json(structured)

    all_docs_data.append(structured)


# ===================================================
# STEP 3 — GROUPING BY NAME → MERGE OR SEPARATE
# ===================================================
def normalize(name):
    return re.sub(r"[^A-Za-z ]", "", name).strip().upper()

grouped = {}

for doc in all_docs_data:
    name = doc.get("Name") or doc.get("given_name") or "UNKNOWN"
    norm = normalize(name)

    if norm not in grouped:
        grouped[norm] = []

    grouped[norm].append(doc)


# ===================================================
# STEP 4 — CREATE FINAL ROWS FOR CSV
# ===================================================
final_rows = []

for name_key, docs in grouped.items():

    if len(docs) == 1:
        # Single user → row contains only that doc
        row = docs[0]
    else:
        # Multiple docs belonging to same user
        row = {}

        for doc in docs:
            for k, v in doc.items():
                if isinstance(v, str):
                    if v.strip():
                        row[k] = v
                elif v not in (None, "", []):
                    row[k] = v

    # Fill missing fields with N/A
    all_keys = {k for doc in docs for k in doc.keys()}
    for k in all_keys:
        row.setdefault(k, "N/A")

    final_rows.append(row)


# ===================================================
# SAVE TO CSV
# ===================================================
append_to_csv(final_rows)

st.success(f"✔ Saved {len(final_rows)} row(s) to CSV: {CSV_PATH}")

st.subheader("Final CSV Rows")
#st.json(final_rows)
st.dataframe(final_rows)

st.download_button(
    "Download JSON Output",
    data=json.dumps(final_rows, indent=2),
    file_name="kyc_output.json",
    mime="application/json"
)
