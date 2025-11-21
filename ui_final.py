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
CSV_PATH = "data/kyc_output.csv"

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
# SAVE EVERY RUN TO CSV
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

    pil_raw = Image.open(uploaded).convert("RGB")
    cv_img = resize(pil_to_cv2(pil_raw))
    pil_img = cv2_to_pil(cv_img)

    st.image(pil_img, caption="Uploaded Image", use_container_width=True)

    model = YOLO(os.path.join(MODELS_DIR, DOCUMENT_TYPES[doc_type]))
    reader = easyocr.Reader(["en"], gpu=False)

    # LOWER CONFIDENCE TO 0.01
    result = model(cv_img, verbose=False, conf=0.01)[0]
    boxes = extract_boxes(result)

    st.image(result.plot(), caption="Detected Fields", use_container_width=True)

    field_data = {}
    for b in boxes:
        txt = ocr_crop(pil_img, b["xyxy"], reader)
        if txt.strip() and not b["label"].isdigit():
            field_data[b["label"]] = txt.strip()

    full_text = "\n".join(reader.readtext(np.array(pil_img), detail=0))

    st.subheader("Full OCR Text")
    st.text_area("OCR Output", full_text, height=200)

    # PASS field_data  ⬇⬇⬇
    smart_data = extract_from_text(full_text, doc_type, field_data)

    final_data = smart_data.copy() if smart_data else {}
    final_data.update(field_data)

    st.subheader("Extracted Structured Data")
    st.json(final_data)

    output = {"fields": final_data}

    append_to_csv(output)
    st.success(f"✔ Saved to CSV: {CSV_PATH}")

    st.dataframe(output)

    st.download_button(
        "Download JSON",
        data=json.dumps(output, indent=2),
        file_name=f"{doc_type}_ocr.json",
        mime="application/json"
    )
