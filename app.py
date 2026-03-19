from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from anpr_core import ANPREngine, normalize_text


ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config.yaml"


@st.cache_resource
def get_engine() -> ANPREngine:
    engine = ANPREngine(ROOT, CONFIG_PATH)
    engine.load_models()
    return engine


def render_inference_panel(engine: ANPREngine, input_bgr: np.ndarray, vehicle_type: str, source_key: str) -> None:
    try:
        result = engine.run_anpr(input_bgr, vehicle_type)
    except Exception as e:
        st.error(f"Inference failed: {e}")
        return

    if not result["ok"]:
        st.warning(result.get("message", "No plate detected."))
        return

    boxed = engine.draw_bbox(input_bgr, result["bbox_xyxy"])
    col1, col2 = st.columns(2)
    with col1:
        st.image(cv2.cvtColor(boxed, cv2.COLOR_BGR2RGB), caption="Detection Preview", use_container_width=True)
    with col2:
        st.image(cv2.cvtColor(result["crop_bgr"], cv2.COLOR_BGR2RGB), caption="Plate Crop", use_container_width=True)

    st.write(f"Final plate: `{result['plate_text'] or 'N/A'}`")
    if result.get("raw_plate_text") and result["raw_plate_text"] != result["plate_text"]:
        st.caption(f"Raw OCR before learning correction: `{result['raw_plate_text']}`")
    st.write(f"Detection conf: `{result['det_conf']:.3f}` | OCR conf: `{result['ocr_conf']:.3f}`")
    if result.get("message"):
        st.caption(result["message"])

    with st.expander("OCR analysis"):
        candidates = result.get("ocr_candidates", [])
        if candidates:
            st.table(candidates)
        else:
            st.write("No OCR candidates.")

    correction_key = f"correction_{source_key}"
    default_text = result["plate_text"] or ""
    edited = st.text_input("Correct plate text", value=default_text, key=correction_key).strip().upper()

    c1, c2 = st.columns(2)
    with c1:
        if st.button("Save as Correct", key=f"save_correct_{source_key}"):
            payload = {
                "raw_bgr": input_bgr,
                "crop_bgr": result["crop_bgr"],
                "vehicle_type": vehicle_type,
                "bbox_xyxy": result["bbox_xyxy"],
                "det_conf": result["det_conf"],
                "ocr_conf": result["ocr_conf"],
                "predicted_text": result["plate_text"],
                "corrected_text": result["plate_text"],
            }
            out = engine.save_sample(payload)
            st.success(f"Saved sample {out['sample_id']}.")

    with c2:
        if st.button("Save with Correction", key=f"save_corrected_{source_key}"):
            corrected = normalize_text(edited)
            if not corrected:
                st.error("Enter a corrected plate text before saving.")
            else:
                payload = {
                    "raw_bgr": input_bgr,
                    "crop_bgr": result["crop_bgr"],
                    "vehicle_type": vehicle_type,
                    "bbox_xyxy": result["bbox_xyxy"],
                    "det_conf": result["det_conf"],
                    "ocr_conf": result["ocr_conf"],
                    "predicted_text": result["plate_text"],
                    "corrected_text": corrected,
                }
                out = engine.save_sample(payload)
                st.success(f"Saved corrected sample {out['sample_id']}.")


def render_stats_tab(engine: ANPREngine) -> None:
    dashboard = engine.compute_dashboard()

    st.subheader("Dataset Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Samples", dashboard.get("total_samples", 0))
    c2.metric("Accuracy (%)", dashboard.get("accuracy", 0.0))
    c3.metric("Learning Samples", dashboard.get("learning_samples", 0))
    c4.metric("Learned Char Rules", dashboard.get("learned_char_map_size", 0))

    st.subheader("Per Vehicle Type")
    per_v = dashboard.get("per_vehicle_type", {})
    if per_v:
        st.json(per_v)
    else:
        st.info("No samples yet.")

    st.subheader("Top OCR Confusions")
    top_conf = dashboard.get("top_ocr_confusions", [])
    if top_conf:
        st.table(top_conf)
    else:
        st.info("No confusion pairs yet.")

    st.caption(f"Dashboard file: {engine.dashboard_path.as_posix()}")
    st.caption(f"Learning state file: {engine.learning_state_path.as_posix()}")


def main() -> None:
    st.set_page_config(page_title="ANPR Prototype", layout="wide")
    st.title("ANPR Active Learning Prototype")

    try:
        engine = get_engine()
    except Exception as e:
        st.error(f"Could not initialize ANPR engine: {e}")
        st.stop()

    vehicle_type = st.selectbox("Vehicle type", ["car", "bike"], index=0)

    tab_upload, tab_camera, tab_stats = st.tabs(["Upload", "Camera", "Dataset/Stats"])

    with tab_upload:
        uploaded = st.file_uploader("Upload a vehicle image", type=["jpg", "jpeg", "png"])
        if uploaded is not None:
            try:
                bgr = engine.decode_upload(uploaded.getvalue())
                render_inference_panel(engine, bgr, vehicle_type, "upload")
            except Exception as e:
                st.error(f"Unable to process uploaded image: {e}")

    with tab_camera:
        cam_file = st.camera_input("Capture from camera")
        if cam_file is not None:
            try:
                bgr = engine.decode_upload(cam_file.getvalue())
                render_inference_panel(engine, bgr, vehicle_type, "camera")
            except Exception as e:
                st.error(f"Unable to process captured image: {e}")

    with tab_stats:
        render_stats_tab(engine)


if __name__ == "__main__":
    main()
