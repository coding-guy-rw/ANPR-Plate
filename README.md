# ANPR Prototype (Streamlit + FastAPI)

This project provides:
- `app.py`: Streamlit app for upload/camera ANPR, correction workflow, and dataset growth.
- `api.py`: FastAPI service for Swift/mobile integration (`POST /anpr`).
- `anpr_core.py`: Shared inference engine (YOLO + OCR ensemble + learning from corrections).
- `config.yaml`: Model/OCR/learning/path configuration.

## Accuracy Improvements Added

- Multi-variant OCR preprocessing (`base`, `gray`, `CLAHE`, adaptive threshold, inverse threshold, upscale).
- Detection crop safety expansion (auto adds margin around YOLO box to avoid clipped edge characters).
- OCR border padding before text extraction to preserve first/last characters.
- OCR candidate ensemble scoring (confidence + regex validity + consensus votes).
- Optional free OCR API fallback (`OCR.Space`) when enabled.
- Online correction learning:
  - Builds learned character confusion rules from `predicted_text -> corrected_text`.
  - Learns dominant character class by plate position per `vehicle_type`.
  - Applies learned rules to future predictions automatically.

The model does not retrain YOLO weights in real time, but OCR post-processing continuously improves from your accepted/corrected labels.

## If Plate Is Captured Halfway

Tune these values in `config.yaml`:
- `detection.bbox_expand_x` (try `0.15` to `0.25`)
- `detection.bbox_expand_y` (try `0.20` to `0.30`)
- `detection.bbox_min_pad_px` (try `12` for low-resolution images)

These expand the detector box before cropping, which usually fixes missing last characters (like trailing `T`).

## Data Outputs

Saved on each accepted/corrected sample:
- `data/raw_images/<uuid>.jpg`
- `data/plate_crops/<uuid>.jpg`
- `data/annotations/<uuid>.json`
- `data/manifest.csv`

Generated stats:
- `stats/dashboard.json`
- `stats/learning_state.json`

## VS Code Setup (Windows)

```powershell
python -m venv .venv
```

Select interpreter:

```powershell
.venv\Scripts\python.exe
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

Run Streamlit:

```powershell
streamlit run app.py
```

Run FastAPI:

```powershell
uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```

## Optional Free OCR API Fallback

In `config.yaml`:
- set `external_ocr.enabled: true`

Set API key (PowerShell):

```powershell
$env:OCR_SPACE_API_KEY="your_key_here"
```

Provider currently implemented:
- OCR.Space (`https://ocr.space/ocrapi`)

## API Contract

`POST /anpr` (`multipart/form-data`)

Fields:
- `image`: image file
- `vehicle_type`: `car` or `bike`

Response JSON:
- `ok`
- `bbox_xyxy`
- `plate_text`
- `det_conf`
- `ocr_conf`
- `vehicle_type`
- `request_id`
- `message`
- `raw_plate_text`
