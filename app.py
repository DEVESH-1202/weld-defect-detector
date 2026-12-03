import json
import numpy as np
import onnxruntime as ort
import streamlit as st
from PIL import Image

st.set_page_config(page_title="AI Weld Defect Inspector", layout="centered")

st.title("Automated Welding Defect Detection System")
st.write("Upload a weld photo or capture one with your camera to inspect defect type, severity, root cause, and welding parameter adjustments.")

# Defect engineering knowledge base for parameter reporting
def get_defect_parameters(label: str):
    key = label.lower().replace("-", "_").replace(" ", "_")

    if any(w in key for w in ["good", "no_defect", "normal", "ok", "defect_free", "pass"]):
        return {
            "status": "PASS — Acceptable Weld",
            "severity": "None",
            "cause": "Uniform heat input, proper shielding, and clean base metal.",
            "parameters": "Current: Optimal | Travel Speed: Optimal | Shielding Gas: Optimal",
            "action": "No rework required. Proceed to next quality check.",
            "is_good": True,
        }
    if "poros" in key:
        return {
            "status": "FAIL — Defect Detected",
            "severity": "Medium to High (Gas Pockets)",
            "cause": "Trapped shielding gas, moisture/oil/rust on base metal, or excessive arc length.",
            "parameters": "Shielding Gas Flow: Check/Increase | Surface Prep: Clean oil/rust | Arc Length: Shorten",
            "action": "Grind out porous zone, clean base plate thoroughly, verify gas flow rate, and re-weld.",
            "is_good": False,
        }
    if "crack" in key:
        return {
            "status": "FAIL — Critical Defect",
            "severity": "Critical (Structural Failure Risk)",
            "cause": "High residual thermal stress, rapid cooling rate, or improper filler compatibility.",
            "parameters": "Preheat Temp: Increase | Cooling Rate: Slow down | Heat Input: Stabilize",
            "action": "Reject joint immediately. Excavate crack completely, preheat base metal, and re-weld with low-hydrogen consumables.",
            "is_good": False,
        }
    if "under" in key:
        return {
            "status": "FAIL — Defect Detected",
            "severity": "Medium to High (Stress Riser)",
            "cause": "Excessive welding current, overly high travel speed, or incorrect electrode angle.",
            "parameters": "Welding Current (Amps): Reduce | Travel Speed: Slow down | Electrode Angle: Correct",
            "action": "Reduce amperage/voltage, pause slightly at weld toes, and deposit a small filler stringer pass.",
            "is_good": False,
        }
    if "slag" in key:
        return {
            "status": "FAIL — Defect Detected",
            "severity": "Medium (Internal Inclusion)",
            "cause": "Incomplete slag removal between multi-pass welds or low heat input trapping flux.",
            "parameters": "Inter-pass Cleaning: Chip & wire-brush | Current: Slightly increase | Travel Angle: Adjust",
            "action": "Grind out slag pocket, clean thoroughly with a wire brush, and re-weld.",
            "is_good": False,
        }
    if "fusion" in key or "penetration" in key or "lof" in key:
        return {
            "status": "FAIL — Critical Defect",
            "severity": "High (Weak Joint Bond)",
            "cause": "Insufficient heat input, overly fast travel speed, or narrow joint preparation.",
            "parameters": "Welding Current (Amps): Increase | Travel Speed: Decrease | Joint Gap: Widen",
            "action": "Grind out unfused region, increase amperage/heat input, and re-weld ensuring sidewall fusion.",
            "is_good": False,
        }
    if "spatter" in key:
        return {
            "status": "REVIEW — Surface Defect",
            "severity": "Low to Medium (Cosmetic / Surface)",
            "cause": "Excessive voltage/current instability, damp electrodes, or improper gas mixture.",
            "parameters": "Voltage/Amperage: Fine-tune | Wire Feed / Polarity: Verify | Gas Mix: Check",
            "action": "Remove spatter mechanically with a chipping hammer/grinder and stabilize arc settings.",
            "is_good": False,
        }
    return {
        "status": "FAIL — Weld Defect Detected",
        "severity": "High (Inspection Required)",
        "cause": "Abnormal bead geometry or surface discontinuity detected by CNN.",
        "parameters": "Current, Voltage, Travel Speed, and Shielding Gas require operator verification",
        "action": "Perform manual NDT verification (dye penetrant / ultrasonic) and rework affected zone.",
        "is_good": False,
    }


@st.cache_resource
def load_model():
    session = ort.InferenceSession("weld_model.onnx", providers=["CPUExecutionProvider"])
    with open("classes.json", "r") as f:
        classes = json.load(f)
    return session, classes


session, classes = load_model()

# Let user upload a photo OR capture live with camera
tab1, tab2 = st.tabs(["Upload Weld Photo", "Live Camera Capture"])
img_source = None

with tab1:
    uploaded = st.file_uploader("Choose a weld image (JPG / PNG)", type=["jpg", "jpeg", "png"])
    if uploaded is not None:
        img_source = uploaded

with tab2:
    cam_photo = st.camera_input("Take a close-up photo of a weld bead")
    if cam_photo is not None:
        img_source = cam_photo

if img_source is not None:
    image = Image.open(img_source).convert("RGB")
    st.image(image, caption="Inspected Weld Sample", width="stretch")

    # 1. Image Quality / Surface Parameters
    raw_np = np.array(image, dtype=np.float32)
    gray = raw_np.mean(axis=2)
    brightness = float(gray.mean())
    contrast = float(gray.std())
    width_px, height_px = image.size

    # 2. Preprocess for MobileNetV2 ONNX model
    img_resized = image.resize((224, 224))
    arr = np.array(img_resized, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = (arr - mean) / std
    arr = np.transpose(arr, (2, 0, 1))[np.newaxis, ...]

    # 3. Run Inference
    input_name = session.get_inputs()[0].name
    logits = session.run(None, {input_name: arr})[0][0]
    exp_logits = np.exp(logits - np.max(logits))
    probs = exp_logits / np.sum(exp_logits)

    best_idx = int(np.argmax(probs))
    pred_class = classes[best_idx]
    confidence = float(probs[best_idx] * 100)
    info = get_defect_parameters(pred_class)

    # 4. Display Defect Parameters Dashboard
    st.divider()
    if info["is_good"]:
        st.success(f"**{info['status']}** — Detected: **{pred_class}** ({confidence:.2f}%)")
    else:
        st.error(f"**{info['status']}** — Detected: **{pred_class}** ({confidence:.2f}%)")

    col1, col2, col3 = st.columns(3)
    col1.metric("Predicted Class", pred_class)
    col2.metric("Confidence", f"{confidence:.1f}%")
    col3.metric("Severity", info["severity"].split(" (")[0])

    st.subheader("Defect & Welding Parameters Report")
    st.table({
        "Parameter": [
            "Inspection Verdict",
            "Severity Level",
            "Probable Root Cause",
            "Welding Parameters to Adjust",
            "Recommended Corrective Action",
            "Image Resolution",
            "Surface Brightness / Contrast",
        ],
        "Details": [
            info["status"],
            info["severity"],
            info["cause"],
            info["parameters"],
            info["action"],
            f"{width_px} × {height_px} px",
            f"Brightness: {brightness:.1f}/255 | Contrast: {contrast:.1f}",
        ],
    })

    st.subheader("AI Class Probability Breakdown")
    st.bar_chart({classes[i]: float(probs[i]) for i in range(len(classes))})
