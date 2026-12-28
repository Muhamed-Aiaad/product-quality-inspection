import io
import json
import os

import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError

st.set_page_config(page_title="Product Quality Inspection", page_icon="🔍", layout="centered")

IMG_SIZE = 224
MODEL_PATH = "model.tflite"
LOW_BAND = 0.30
FIG = ""


@st.cache_resource
def load_model(path):
    try:
        from tflite_runtime.interpreter import Interpreter
    except ImportError:
        from tensorflow.lite.python.interpreter import Interpreter
    interp = Interpreter(model_path=path)
    interp.allocate_tensors()
    return interp


def predict(interp, image):
    img = image.convert("L").resize((IMG_SIZE, IMG_SIZE))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = np.stack([arr, arr, arr], axis=-1)[None, ...]

    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    interp.set_tensor(inp["index"], arr)
    interp.invoke()
    return float(np.ravel(interp.get_tensor(out["index"]))[0])


def verdict(p, threshold):
    if p >= threshold:
        return "DEFECTIVE", "#c62828"
    if p <= LOW_BAND:
        return "OK", "#1b7f3b"
    return "SEND TO A HUMAN INSPECTOR", "#a05a00"


def md_table(headers, rows):
    line = "| " + " | ".join(headers) + " |"
    sep = "|" + "|".join([" --- "] * len(headers)) + "|"
    body = ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join([line, sep] + body)


def figure(name, caption):
    path = os.path.join(FIG, name)
    if os.path.exists(path):
        st.image(path, caption=caption, use_container_width=True)
    else:
        st.caption(caption + " (image not uploaded yet)")


st.title("Product Quality Inspection")
st.caption("Upload a photo of a cast part. The model says OK or Defective, and asks for a human when it is not sure.")

if not os.path.exists(MODEL_PATH):
    st.error("model.tflite is missing. Run the notebook and copy the exported model next to app.py.")
    st.stop()

interp = load_model(MODEL_PATH)

with st.sidebar:
    st.subheader("Settings")
    default_thr = 0.70
    if os.path.exists("metrics.json"):
        try:
            default_thr = float(json.load(open("metrics.json"))["threshold"])
        except Exception:
            pass
    threshold = st.slider("Confidence threshold", 0.50, 0.95, default_thr, 0.01)
    st.caption("A part above the threshold is rejected automatically. Between 0.30 and the threshold it goes to a human inspector.")
    st.caption("Model: MobileNetV2, fine-tuned. Input 224x224 grayscale.")

tab_check, tab_report, tab_errors = st.tabs(["Inspection", "Model report", "Wrong examples"])

with tab_check:
    uploaded = st.file_uploader("Upload a part photo", type=["jpg", "jpeg", "png"], accept_multiple_files=True)

    if not uploaded:
        st.info("No photo yet. A JPG or PNG taken under normal light works best.")
    else:
        results = []
        for f in uploaded:
            try:
                image = Image.open(io.BytesIO(f.getvalue()))
            except UnidentifiedImageError:
                st.warning(f"{f.name}: this file is not a readable image (HEIC from an iPhone is not supported, convert it to JPG first).")
                continue
            p = predict(interp, image)
            label, colour = verdict(p, threshold)
            results.append({"file": f.name, "p_defective": round(p, 3), "result": label})

            if len(uploaded) == 1:
                col1, col2 = st.columns([1, 1.2])
                with col1:
                    st.image(image, caption=f"{f.name}  {image.size[0]}x{image.size[1]}", use_container_width=True)
                with col2:
                    st.markdown(f"<div style='background:#f6f7f9;border:1px solid #e3e6ec;border-radius:10px;padding:18px'>"
                                f"<div style='font-size:26px;font-weight:700;color:{colour}'>{label}</div>"
                                f"<div style='margin-top:10px;color:#31333f'>Defective probability: <b>{p*100:.1f}%</b></div>"
                                f"</div>", unsafe_allow_html=True)
                    st.progress(min(p, 1.0))
                    if label == "SEND TO A HUMAN INSPECTOR":
                        st.warning("The model is not confident. A person should look at this part before it is accepted or rejected.")
                    elif label == "DEFECTIVE":
                        st.error("Above the threshold: the part is rejected and logged for the line supervisor.")
                    else:
                        st.success("Below 0.30: the part is accepted.")

        if len(results) > 1:
            st.markdown(md_table(["File", "Defective probability", "Result"],
                                 [[r["file"], r["p_defective"], r["result"]] for r in results]))
            csv = "file,p_defective,result\n" + "\n".join(
                f'{r["file"]},{r["p_defective"]},{r["result"]}' for r in results)
            st.download_button("Download results as CSV", csv.encode("utf-8"),
                               file_name="inspection_results.csv", mime="text/csv")

with tab_report:
    st.subheader("Model results on the test set")
    if os.path.exists("metrics.json"):
        m = json.load(open("metrics.json"))
        rows = []
        for key in ("scratch", "mobilenet"):
            d = m[key]
            rows.append([d["model"], d["threshold"], d["recall"], d["precision"], d["f1"], d["accuracy"]])
        st.markdown(md_table(["Model", "Threshold", "Recall (defective)", "Precision", "F1", "Accuracy"], rows))
        st.caption(f"Test set: {m['test_size']} images the model never saw. Recall is on the defective class, which is the expensive mistake to miss.")
        st.caption("The baseline was scored at its own 0.50 threshold; MobileNetV2 at the chosen 0.90.")
    else:
        st.info("metrics.json not found. Run the notebook to generate it.")

    st.subheader("Confusion matrices")
    figure("confusion-matrices.png", "Left: CNN from scratch. Right: MobileNetV2. Rows are the true class, columns the prediction.")

    st.subheader("Training curves")
    figure("training-curves.png", "Top: CNN from scratch. Middle: MobileNetV2 with the base frozen. Bottom: MobileNetV2 after unfreezing the last layers. Each panel shows loss and recall per epoch.")

with tab_errors:
    st.subheader("Where the model gets it wrong")
    st.caption("Twelve defective parts the model called OK, with the probability it gave. Most of them are small edge cracks and stains that look like casting marks at 300x300.")
    figure("wrong-examples.png", "def -> ok means the part was defective and the model accepted it.")

st.divider()
st.caption("Team: Mohamed Elsayed Abdelsalam Ayad · Ibrahim Mohamed Ibrahim Salem · Yousef Maher Mahmoud Yousef")
