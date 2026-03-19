import csv
import json
import os
import re
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import zip_longest
from pathlib import Path
from typing import Any

import cv2
import easyocr
import numpy as np
import requests
import yaml
from ultralytics import YOLO


def load_config(config_path: Path) -> dict:
    default = {
        "model": {"path": "models/detector/best_ok.pt"},
        "detection": {"conf_threshold": 0.25, "imgsz": 960},
        "ocr": {
            "languages": ["en"],
            "gpu": False,
            "allowlist": "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
            "min_confidence": 0.2,
            "ensemble_variants": ["base", "gray", "clahe", "adaptive", "adaptive_inv", "upscale"],
            "crop_border_ratio": 0.06,
        },
        "external_ocr": {
            "enabled": False,
            "provider": "ocr_space",
            "api_key_env": "OCR_SPACE_API_KEY",
            "timeout_seconds": 12,
        },
        "regex": {
            "default": "^[A-Z0-9-]{4,12}$",
            "car": "^[A-Z0-9-]{4,12}$",
            "bike": "^[A-Z0-9-]{4,12}$",
        },
        "learning": {
            "enabled": True,
            "min_samples_for_rules": 5,
            "min_pair_count": 2,
            "default_char_map": {"O": "0", "Q": "0", "I": "1", "L": "1", "S": "5", "B": "8", "G": "6", "Z": "2"},
        },
        "paths": {
            "raw_images": "data/raw_images",
            "plate_crops": "data/plate_crops",
            "annotations": "data/annotations",
            "manifest": "data/manifest.csv",
            "dashboard": "stats/dashboard.json",
            "learning_state": "stats/learning_state.json",
        },
    }
    if not config_path.exists():
        return default
    with config_path.open("r", encoding="utf-8") as f:
        user_cfg = yaml.safe_load(f) or {}

    def merge(a: dict, b: dict) -> dict:
        out = dict(a)
        for k, v in b.items():
            if isinstance(v, dict) and isinstance(out.get(k), dict):
                out[k] = merge(out[k], v)
            else:
                out[k] = v
        return out

    return merge(default, user_cfg)


def normalize_text(text: str) -> str:
    return re.sub(r"[^A-Z0-9-]", "", (text or "").upper())


def char_class(ch: str) -> str:
    if ch.isdigit():
        return "digit"
    if ch.isalpha():
        return "alpha"
    return "other"


def confusion_pairs(pred: str, corr: str) -> list[str]:
    a = normalize_text(pred).replace("-", "")
    b = normalize_text(corr).replace("-", "")
    pairs = []
    for pa, pb in zip_longest(a, b, fillvalue="_"):
        if pa != pb:
            pairs.append(f"{pa}->{pb}")
    return pairs


class ANPREngine:
    manifest_fields = [
        "uuid",
        "timestamp",
        "vehicle_type",
        "bbox_xyxy",
        "det_conf",
        "ocr_conf",
        "predicted_text",
        "corrected_text",
        "image_path",
        "crop_path",
    ]

    def __init__(self, root_dir: Path, config_path: Path) -> None:
        self.root_dir = root_dir
        self.cfg = load_config(config_path)

        self.raw_dir = self.path(self.cfg["paths"]["raw_images"])
        self.crop_dir = self.path(self.cfg["paths"]["plate_crops"])
        self.ann_dir = self.path(self.cfg["paths"]["annotations"])
        self.manifest_path = self.path(self.cfg["paths"]["manifest"])
        self.dashboard_path = self.path(self.cfg["paths"]["dashboard"])
        self.learning_state_path = self.path(self.cfg["paths"]["learning_state"])
        self.model_path = self.path(self.cfg["model"]["path"])

        self.model: YOLO | None = None
        self.reader: easyocr.Reader | None = None
        self._learning_cache: dict[str, Any] = {}
        self._learning_signature: tuple[int, float] | None = None
        self.ensure_dirs()

    def path(self, path_str: str) -> Path:
        path = Path(path_str)
        return path if path.is_absolute() else (self.root_dir / path)

    def ensure_dirs(self) -> None:
        for d in [
            self.raw_dir,
            self.crop_dir,
            self.ann_dir,
            self.manifest_path.parent,
            self.dashboard_path.parent,
            self.learning_state_path.parent,
        ]:
            d.mkdir(parents=True, exist_ok=True)

    def load_models(self) -> None:
        if not self.model_path.exists():
            raise FileNotFoundError(f"YOLO model not found at {self.model_path.as_posix()}")
        if self.model is None:
            self.model = YOLO(str(self.model_path))
        if self.reader is None:
            ocr_cfg = self.cfg["ocr"]
            self.reader = easyocr.Reader(ocr_cfg.get("languages", ["en"]), gpu=bool(ocr_cfg.get("gpu", False)))

    def decode_upload(self, file_bytes: bytes) -> np.ndarray:
        arr = np.frombuffer(file_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Could not decode image bytes.")
        return bgr

    @staticmethod
    def draw_bbox(image_bgr: np.ndarray, bbox_xyxy: list[int]) -> np.ndarray:
        out = image_bgr.copy()
        x1, y1, x2, y2 = bbox_xyxy
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 220, 0), 2)
        return out

    @staticmethod
    def save_jpg(path: Path, image_bgr: np.ndarray) -> None:
        ok, enc = cv2.imencode(".jpg", image_bgr)
        if not ok:
            raise RuntimeError(f"Failed to encode image for {path}")
        path.write_bytes(enc.tobytes())

    def detect_plate(self, image_bgr: np.ndarray) -> dict:
        self.load_models()
        assert self.model is not None
        dcfg = self.cfg["detection"]
        results = self.model.predict(
            source=image_bgr,
            conf=float(dcfg.get("conf_threshold", 0.25)),
            imgsz=int(dcfg.get("imgsz", 960)),
            verbose=False,
        )
        if not results:
            return {"ok": False, "message": "No inference result."}

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return {"ok": False, "message": "No plate detected."}

        confs = boxes.conf.detach().cpu().numpy()
        idx = int(np.argmax(confs))
        xyxy = boxes.xyxy[idx].detach().cpu().numpy().tolist()

        h, w = image_bgr.shape[:2]
        x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            return {"ok": False, "message": "Invalid plate box."}

        # Expand bbox to reduce right/left character clipping.
        bw = x2 - x1
        bh = y2 - y1
        ex = float(dcfg.get("bbox_expand_x", 0.12))
        ey = float(dcfg.get("bbox_expand_y", 0.18))
        min_pad = int(dcfg.get("bbox_min_pad_px", 8))
        px = max(min_pad, int(round(bw * ex)))
        py = max(min_pad, int(round(bh * ey)))
        x1e, y1e, x2e, y2e = max(0, x1 - px), max(0, y1 - py), min(w, x2 + px), min(h, y2 + py)

        if x2e <= x1e or y2e <= y1e:
            x1e, y1e, x2e, y2e = x1, y1, x2, y2

        crop = image_bgr[y1e:y2e, x1e:x2e].copy()
        return {
            "ok": True,
            "bbox_xyxy": [x1e, y1e, x2e, y2e],
            "bbox_raw_xyxy": [x1, y1, x2, y2],
            "det_conf": float(confs[idx]),
            "crop_bgr": crop,
        }

    def _plate_variants(self, crop_bgr: np.ndarray) -> dict[str, np.ndarray]:
        border_ratio = float(self.cfg.get("ocr", {}).get("crop_border_ratio", 0.06))
        h, w = crop_bgr.shape[:2]
        bx = max(4, int(round(w * border_ratio)))
        by = max(4, int(round(h * border_ratio)))
        padded = cv2.copyMakeBorder(crop_bgr, by, by, bx, bx, cv2.BORDER_REPLICATE)

        gray = cv2.cvtColor(padded, cv2.COLOR_BGR2GRAY)
        denoise = cv2.bilateralFilter(gray, 7, 60, 60)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(denoise)
        adaptive = cv2.adaptiveThreshold(denoise, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 5)
        adaptive_inv = cv2.adaptiveThreshold(
            denoise, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 5
        )
        upscale = cv2.resize(denoise, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        return {
            "base": crop_bgr,
            "gray": gray,
            "clahe": clahe,
            "adaptive": adaptive,
            "adaptive_inv": adaptive_inv,
            "upscale": upscale,
        }

    def _regex_match(self, text: str, vehicle_type: str) -> bool:
        regex_map = self.cfg.get("regex", {})
        pattern = regex_map.get(vehicle_type, regex_map.get("default", r"^[A-Z0-9-]{4,12}$"))
        return bool(re.match(pattern, text or ""))

    def _signature(self) -> tuple[int, float]:
        files = list(self.ann_dir.glob("*.json"))
        if not files:
            return (0, 0.0)
        latest = max((f.stat().st_mtime for f in files), default=0.0)
        return (len(files), latest)

    def _build_learning_state(self) -> dict:
        annotations = []
        for pth in self.ann_dir.glob("*.json"):
            try:
                annotations.append(json.loads(pth.read_text(encoding="utf-8")))
            except Exception:
                continue

        char_map_counts: dict[str, Counter] = defaultdict(Counter)
        position_classes: dict[str, dict[int, Counter]] = defaultdict(lambda: defaultdict(Counter))
        sample_count = 0
        for row in annotations:
            pred = normalize_text(str(row.get("predicted_text", ""))).replace("-", "")
            corr = normalize_text(str(row.get("corrected_text", ""))).replace("-", "")
            vt = str(row.get("vehicle_type", "default"))
            if not corr:
                continue
            sample_count += 1

            for idx, ch in enumerate(corr):
                position_classes[vt][idx][char_class(ch)] += 1

            for pc, cc in zip_longest(pred, corr, fillvalue="_"):
                if pc != cc:
                    char_map_counts[pc][cc] += 1

        min_pair_count = int(self.cfg["learning"].get("min_pair_count", 2))
        learned_map: dict[str, str] = {}
        for src, counter in char_map_counts.items():
            if not counter:
                continue
            dst, count = counter.most_common(1)[0]
            if count >= min_pair_count and src != "_" and dst != "_":
                learned_map[src] = dst

        dominant_position_class: dict[str, dict[str, str]] = {}
        for vt, pos_map in position_classes.items():
            dominant_position_class[vt] = {}
            for pos, counter in pos_map.items():
                if counter:
                    dominant_position_class[vt][str(pos)] = counter.most_common(1)[0][0]

        state = {
            "sample_count": sample_count,
            "learned_char_map": learned_map,
            "dominant_position_class": dominant_position_class,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        self.learning_state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        return state

    def get_learning_state(self) -> dict:
        if not self.cfg["learning"].get("enabled", True):
            return {"sample_count": 0, "learned_char_map": {}, "dominant_position_class": {}}
        sig = self._signature()
        if self._learning_signature == sig and self._learning_cache:
            return self._learning_cache
        state = self._build_learning_state()
        self._learning_cache = state
        self._learning_signature = sig
        return state

    def _expected_class(self, vehicle_type: str, pos: int, learning_state: dict) -> str | None:
        pos_map = learning_state.get("dominant_position_class", {}).get(vehicle_type, {})
        return pos_map.get(str(pos)) or None

    def _swap_by_expected(self, ch: str, expected: str, mapping: dict[str, str]) -> str:
        cand = mapping.get(ch, ch)
        if char_class(cand) == expected:
            return cand
        return ch

    def _apply_learning(self, text: str, vehicle_type: str, learning_state: dict) -> str:
        txt = normalize_text(text)
        if not txt:
            return txt

        base_map = {k.upper(): v.upper() for k, v in self.cfg["learning"].get("default_char_map", {}).items()}
        learned_map = {k.upper(): v.upper() for k, v in learning_state.get("learned_char_map", {}).items()}
        merged = dict(base_map)
        merged.update(learned_map)

        min_samples = int(self.cfg["learning"].get("min_samples_for_rules", 5))
        use_position = int(learning_state.get("sample_count", 0)) >= min_samples

        out = []
        for idx, ch in enumerate(txt):
            replaced = merged.get(ch, ch)
            if use_position:
                expected = self._expected_class(vehicle_type, idx, learning_state)
                if expected and char_class(replaced) != expected:
                    replaced = self._swap_by_expected(ch, expected, merged)
            out.append(replaced)
        return "".join(out)

    def _ocr_space(self, crop_bgr: np.ndarray) -> dict | None:
        ext_cfg = self.cfg.get("external_ocr", {})
        if not ext_cfg.get("enabled", False):
            return None
        if ext_cfg.get("provider") != "ocr_space":
            return None

        api_key = os.getenv(str(ext_cfg.get("api_key_env", "OCR_SPACE_API_KEY")), "").strip()
        if not api_key:
            return None
        ok, encoded = cv2.imencode(".jpg", crop_bgr)
        if not ok:
            return None

        try:
            resp = requests.post(
                "https://api.ocr.space/parse/image",
                data={"apikey": api_key, "language": "eng", "isOverlayRequired": "false", "OCREngine": "2"},
                files={"filename": ("plate.jpg", encoded.tobytes(), "image/jpeg")},
                timeout=float(ext_cfg.get("timeout_seconds", 12)),
            )
            if resp.status_code != 200:
                return None
            payload = resp.json()
            parsed = payload.get("ParsedResults", [])
            if not parsed:
                return None
            text = normalize_text((parsed[0].get("ParsedText") or "").strip())
            if not text:
                return None
            return {"text": text, "conf": 0.45, "source": "ocr_space"}
        except Exception:
            return None

    def run_ocr(self, crop_bgr: np.ndarray, vehicle_type: str) -> dict:
        self.load_models()
        assert self.reader is not None
        ocr_cfg = self.cfg["ocr"]
        allowlist = str(ocr_cfg.get("allowlist", "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"))
        min_conf = float(ocr_cfg.get("min_confidence", 0.2))
        enabled_variants = set(ocr_cfg.get("ensemble_variants", []))

        variants = self._plate_variants(crop_bgr)
        candidates: list[dict] = []
        for name, variant in variants.items():
            if name not in enabled_variants:
                continue
            try:
                rows = self.reader.readtext(variant, allowlist=allowlist, detail=1, paragraph=False)
            except Exception:
                continue
            for row in rows[:3]:
                txt = normalize_text(row[1])
                conf = float(row[2])
                if txt:
                    candidates.append({"text": txt, "conf": conf, "source": f"easyocr:{name}"})

        external = self._ocr_space(crop_bgr)
        if external:
            candidates.append(external)

        if not candidates:
            return {"ok": False, "plate_text": "", "raw_text": "", "ocr_conf": 0.0, "message": "No OCR text found.", "candidates": []}

        vote_counter = Counter(c["text"] for c in candidates)
        best_by_text: dict[str, dict] = {}
        for cand in candidates:
            cur = best_by_text.get(cand["text"])
            if cur is None or cand["conf"] > cur["conf"]:
                best_by_text[cand["text"]] = dict(cand)

        learning_state = self.get_learning_state()
        rescored = []
        for txt, cand in best_by_text.items():
            learned_txt = self._apply_learning(txt, vehicle_type, learning_state)
            regex_bonus = 0.08 if self._regex_match(learned_txt, vehicle_type) else 0.0
            vote_bonus = min(vote_counter[txt] * 0.03, 0.12)
            score = cand["conf"] + regex_bonus + vote_bonus
            rescored.append(
                {
                    "raw_text": txt,
                    "text": learned_txt,
                    "conf": cand["conf"],
                    "source": cand["source"],
                    "votes": vote_counter[txt],
                    "score": score,
                }
            )

        rescored.sort(key=lambda x: x["score"], reverse=True)
        best = rescored[0]
        is_low = best["conf"] < min_conf
        msg = "OCR ensemble complete."
        if best["text"] != best["raw_text"]:
            msg += " Learning correction applied."
        if is_low:
            msg += f" Best raw OCR confidence is low ({best['conf']:.2f})."

        return {
            "ok": True,
            "plate_text": best["text"],
            "raw_text": best["raw_text"],
            "ocr_conf": float(best["conf"]),
            "message": msg,
            "candidates": rescored[:8],
        }

    def run_anpr(self, image_bgr: np.ndarray, vehicle_type: str) -> dict:
        det = self.detect_plate(image_bgr)
        if not det.get("ok"):
            return {
                "ok": False,
                "message": det.get("message", "Detection failed."),
                "bbox_xyxy": None,
                "det_conf": 0.0,
                "plate_text": "",
                "raw_plate_text": "",
                "ocr_conf": 0.0,
                "crop_bgr": None,
                "ocr_candidates": [],
            }

        ocr = self.run_ocr(det["crop_bgr"], vehicle_type)
        text = ocr.get("plate_text", "")
        valid = self._regex_match(text, vehicle_type)
        msg_parts = [ocr.get("message", "")]
        if text and not valid:
            msg_parts.append("Final plate does not match regex pattern.")

        return {
            "ok": True,
            "message": " ".join(p for p in msg_parts if p).strip() or "Inference complete.",
            "bbox_xyxy": det["bbox_xyxy"],
            "det_conf": float(det["det_conf"]),
            "plate_text": text,
            "raw_plate_text": ocr.get("raw_text", ""),
            "ocr_conf": float(ocr.get("ocr_conf", 0.0)),
            "crop_bgr": det["crop_bgr"],
            "plate_valid": valid,
            "ocr_candidates": ocr.get("candidates", []),
        }

    def upsert_manifest(self, record: dict) -> None:
        rows = []
        if self.manifest_path.exists():
            with self.manifest_path.open("r", newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
        replaced = False
        for i, row in enumerate(rows):
            if row.get("uuid") == record["uuid"]:
                rows[i] = record
                replaced = True
                break
        if not replaced:
            rows.append(record)
        with self.manifest_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.manifest_fields)
            writer.writeheader()
            writer.writerows(rows)

    def compute_dashboard(self) -> dict:
        annotations = []
        for pth in self.ann_dir.glob("*.json"):
            try:
                annotations.append(json.loads(pth.read_text(encoding="utf-8")))
            except Exception:
                continue

        total = len(annotations)
        correct = 0
        by_vehicle = defaultdict(lambda: {"total": 0, "correct": 0})
        conf_counter = Counter()

        for row in annotations:
            pred = str(row.get("predicted_text", ""))
            corr = str(row.get("corrected_text", ""))
            vt = str(row.get("vehicle_type", "unknown"))
            is_correct = pred == corr
            if is_correct:
                correct += 1
            by_vehicle[vt]["total"] += 1
            by_vehicle[vt]["correct"] += int(is_correct)
            for pair in confusion_pairs(pred, corr):
                conf_counter[pair] += 1

        accuracy = (correct / total * 100.0) if total else 0.0
        vehicle_stats = {}
        for vt, d in by_vehicle.items():
            vt_acc = (d["correct"] / d["total"] * 100.0) if d["total"] else 0.0
            vehicle_stats[vt] = {"total": d["total"], "accuracy": round(vt_acc, 2)}

        learning_state = self.get_learning_state()
        dashboard = {
            "total_samples": total,
            "accuracy": round(accuracy, 2),
            "per_vehicle_type": vehicle_stats,
            "top_ocr_confusions": [{"pair": k, "count": v} for k, v in conf_counter.most_common(20)],
            "learning_samples": int(learning_state.get("sample_count", 0)),
            "learned_char_map_size": len(learning_state.get("learned_char_map", {})),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        self.dashboard_path.write_text(json.dumps(dashboard, indent=2), encoding="utf-8")
        return dashboard

    def save_sample(self, payload: dict) -> dict:
        sample_id = str(uuid.uuid4())
        ts = datetime.now(timezone.utc).isoformat()

        image_path = self.raw_dir / f"{sample_id}.jpg"
        crop_path = self.crop_dir / f"{sample_id}.jpg"
        ann_path = self.ann_dir / f"{sample_id}.json"

        self.save_jpg(image_path, payload["raw_bgr"])
        self.save_jpg(crop_path, payload["crop_bgr"])

        record = {
            "uuid": sample_id,
            "timestamp": ts,
            "vehicle_type": payload["vehicle_type"],
            "bbox_xyxy": json.dumps(payload["bbox_xyxy"]),
            "det_conf": f"{float(payload['det_conf']):.6f}",
            "ocr_conf": f"{float(payload['ocr_conf']):.6f}",
            "predicted_text": payload["predicted_text"],
            "corrected_text": payload["corrected_text"],
            "image_path": image_path.as_posix(),
            "crop_path": crop_path.as_posix(),
        }
        ann_data = {
            "uuid": sample_id,
            "timestamp": ts,
            "vehicle_type": payload["vehicle_type"],
            "bbox_xyxy": payload["bbox_xyxy"],
            "det_conf": float(payload["det_conf"]),
            "ocr_conf": float(payload["ocr_conf"]),
            "predicted_text": payload["predicted_text"],
            "corrected_text": payload["corrected_text"],
            "image_path": image_path.as_posix(),
            "crop_path": crop_path.as_posix(),
        }
        ann_path.write_text(json.dumps(ann_data, indent=2), encoding="utf-8")
        self.upsert_manifest(record)

        self._learning_signature = None
        self._learning_cache = {}
        dashboard = self.compute_dashboard()
        return {"sample_id": sample_id, "dashboard": dashboard}
