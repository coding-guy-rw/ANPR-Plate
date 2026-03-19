import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile
from pydantic import BaseModel

from anpr_core import ANPREngine


ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config.yaml"

app = FastAPI(title="ANPR API", version="2.0.0")
engine: ANPREngine | None = None


class ANPRResponse(BaseModel):
    ok: bool
    bbox_xyxy: list[int] | None
    plate_text: str
    det_conf: float
    ocr_conf: float
    vehicle_type: str
    request_id: str
    message: str
    raw_plate_text: str = ""


@app.on_event("startup")
def startup_event() -> None:
    global engine
    engine = ANPREngine(ROOT, CONFIG_PATH)
    engine.load_models()


@app.post("/anpr", response_model=ANPRResponse)
async def anpr(vehicle_type: str = Form("car"), image: UploadFile = File(...)) -> ANPRResponse:
    req_id = str(uuid.uuid4())
    vehicle_type = (vehicle_type or "").strip().lower()
    if vehicle_type not in {"car", "bike"}:
        return ANPRResponse(
            ok=False,
            bbox_xyxy=None,
            plate_text="",
            det_conf=0.0,
            ocr_conf=0.0,
            vehicle_type=vehicle_type or "unknown",
            request_id=req_id,
            message="vehicle_type must be either 'car' or 'bike'.",
            raw_plate_text="",
        )
    if engine is None:
        return ANPRResponse(
            ok=False,
            bbox_xyxy=None,
            plate_text="",
            det_conf=0.0,
            ocr_conf=0.0,
            vehicle_type=vehicle_type,
            request_id=req_id,
            message="ANPR engine not initialized.",
            raw_plate_text="",
        )
    try:
        payload = await image.read()
        frame = engine.decode_upload(payload)
        out = engine.run_anpr(frame, vehicle_type)
    except Exception as e:
        return ANPRResponse(
            ok=False,
            bbox_xyxy=None,
            plate_text="",
            det_conf=0.0,
            ocr_conf=0.0,
            vehicle_type=vehicle_type,
            request_id=req_id,
            message=f"Failed to process request: {e}",
            raw_plate_text="",
        )

    return ANPRResponse(
        ok=bool(out["ok"]),
        bbox_xyxy=out.get("bbox_xyxy"),
        plate_text=str(out.get("plate_text", "")),
        det_conf=float(out.get("det_conf", 0.0)),
        ocr_conf=float(out.get("ocr_conf", 0.0)),
        vehicle_type=vehicle_type,
        request_id=req_id,
        message=str(out.get("message", "")),
        raw_plate_text=str(out.get("raw_plate_text", "")),
    )
