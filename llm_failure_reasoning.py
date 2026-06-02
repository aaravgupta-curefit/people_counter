import argparse
import base64
import json
import os
import re
import tempfile
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import requests
from ultralytics import YOLO


GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


def bbox_area(box: Tuple[float, float, float, float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def bbox_aspect_ratio(box: Tuple[float, float, float, float]) -> float:
    width = max(box[2] - box[0], 1e-6)
    height = max(box[3] - box[1], 1e-6)
    return height / width


def is_person_like_bbox(
    box: Tuple[float, float, float, float],
    frame_shape: Tuple[int, int, int],
    min_bbox_area_ratio: float,
    min_aspect: float = 0.5,
    max_aspect: float = 4.0,
) -> bool:
    frame_area = frame_shape[0] * frame_shape[1]
    if bbox_area(box) < frame_area * min_bbox_area_ratio:
        return False
    aspect = bbox_aspect_ratio(box)
    return min_aspect <= aspect <= max_aspect


def encode_jpeg(image: np.ndarray, quality: int = 85) -> str:
    ok, buffer = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to encode image as JPEG.")
    return base64.b64encode(buffer.tobytes()).decode("utf-8")


def clamp_box(box: Tuple[float, float, float, float], width: int, height: int) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    x1 = max(0, min(int(round(x1)), width - 1))
    y1 = max(0, min(int(round(y1)), height - 1))
    x2 = max(x1 + 1, min(int(round(x2)), width))
    y2 = max(y1 + 1, min(int(round(y2)), height))
    return x1, y1, x2, y2


def expand_box(
    box: Tuple[float, float, float, float],
    width: int,
    height: int,
    margin_ratio: float = 0.2,
) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    w = x2 - x1
    h = y2 - y1
    mx = w * margin_ratio
    my = h * margin_ratio
    return clamp_box((x1 - mx, y1 - my, x2 + mx, y2 + my), width, height)


def draw_box(frame: np.ndarray, box: Tuple[float, float, float, float], label: str) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]
    x1, y1, x2, y2 = clamp_box(box, w, h)
    cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 255), 2)
    cv2.putText(out, label, (x1, max(24, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return out


@dataclass
class DetectionEvidence:
    frame_idx: int
    confidence: float
    class_id: int
    class_name: str
    bbox: Tuple[float, float, float, float]
    bbox_area: float
    aspect_ratio: float
    accepted_by_counter: bool
    frame: np.ndarray


def collect_top_person_evidence(
    video_path: str,
    model: YOLO,
    detection_threshold: float,
    min_bbox_area_ratio: float,
    sample_rate: int,
    top_k: int,
) -> List[DetectionEvidence]:
    resolved_video_path, cleanup_path = resolve_video_source_for_opencv(video_path)
    cap = cv2.VideoCapture(resolved_video_path)
    if not cap.isOpened():
        if cleanup_path and os.path.exists(cleanup_path):
            os.remove(cleanup_path)
        raise RuntimeError(f"Could not open video: {video_path}")

    evidences: List[DetectionEvidence] = []
    frame_idx = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        if frame_idx % sample_rate != 0:
            continue

        results = model.predict(frame, conf=detection_threshold, verbose=False)
        result = results[0]
        if result.boxes is None:
            continue

        classes = result.boxes.cls.tolist()
        confidences = result.boxes.conf.tolist()
        boxes = result.boxes.xyxy.tolist()

        for cls_id, conf, xyxy in zip(classes, confidences, boxes):
            cls_id = int(cls_id)
            if cls_id != 0 or float(conf) < detection_threshold:
                continue

            bbox = tuple(float(v) for v in xyxy)
            evidences.append(
                DetectionEvidence(
                    frame_idx=frame_idx,
                    confidence=float(conf),
                    class_id=cls_id,
                    class_name=model.names.get(cls_id, str(cls_id)),
                    bbox=bbox,
                    bbox_area=bbox_area(bbox),
                    aspect_ratio=bbox_aspect_ratio(bbox),
                    accepted_by_counter=is_person_like_bbox(bbox, frame.shape, min_bbox_area_ratio),
                    frame=frame.copy(),
                )
            )

    cap.release()
    if cleanup_path and os.path.exists(cleanup_path):
        os.remove(cleanup_path)

    evidences.sort(
        key=lambda e: (
            e.accepted_by_counter,
            e.confidence,
            e.bbox_area,
        ),
        reverse=True,
    )
    return evidences[:top_k]


def pick_video_column(df: pd.DataFrame, preferred: Optional[str]) -> str:
    if preferred and preferred in df.columns:
        return preferred

    candidates = [
        "video_path",
        "Video Path",
        "video",
        "video_file",
        "filepath",
        "file_path",
        "path",
        "video_url",
        "url",
        "html",
    ]
    for col in candidates:
        if col in df.columns:
            return col
    raise ValueError(f"Could not infer video path column. Available columns: {list(df.columns)}")


def extract_video_source(value: Any) -> str:
    if pd.isna(value):
        return ""

    text = str(value).strip()
    if not text:
        return ""

    match = re.search(r"https?://[^\s'\">]+", text)
    if match:
        return match.group(0)

    return text


def is_remote_video_source(video_source: str) -> bool:
    return video_source.startswith("http://") or video_source.startswith("https://")


def download_remote_video(video_source: str) -> str:
    response = requests.get(video_source, stream=True, timeout=120)
    response.raise_for_status()

    suffix = ".mp4"
    content_type = response.headers.get("content-type", "")
    if "webm" in content_type:
        suffix = ".webm"
    elif "quicktime" in content_type:
        suffix = ".mov"

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if chunk:
                tmp_file.write(chunk)
        return tmp_file.name


def resolve_video_source_for_opencv(video_source: str) -> Tuple[str, Optional[str]]:
    if is_remote_video_source(video_source):
        local_path = download_remote_video(video_source)
        return local_path, local_path
    return video_source, None


def filter_candidate_rows(
    df: pd.DataFrame,
    mode: str,
    predicted_col: str,
    gt_col: str,
) -> pd.DataFrame:
    if mode == "false_positives":
        if predicted_col not in df.columns or gt_col not in df.columns:
            raise ValueError(
                f"Mode false_positives requires columns '{predicted_col}' and '{gt_col}'."
            )
        return df[(df[predicted_col] == 1) & (df[gt_col] == 0)].copy()

    if mode == "predicted_positive":
        if predicted_col not in df.columns:
            raise ValueError(f"Mode predicted_positive requires column '{predicted_col}'.")
        return df[df[predicted_col] == 1].copy()

    return df.copy()


def call_gemini_with_evidence(
    api_key: str,
    model_name: str,
    prompt: str,
    full_frame: np.ndarray,
    boxed_frame: np.ndarray,
    crop_frame: np.ndarray,
) -> Dict[str, Any]:
    url = GEMINI_API_URL.format(model=model_name)
    parts: List[Dict[str, Any]] = [
        {"text": prompt},
        {"text": "Image 1: full video frame."},
        {"inline_data": {"mime_type": "image/jpeg", "data": encode_jpeg(full_frame)}},
        {"text": "Image 2: same frame with the suspected person detection boxed."},
        {"inline_data": {"mime_type": "image/jpeg", "data": encode_jpeg(boxed_frame)}},
        {"text": "Image 3: cropped suspected region."},
        {"inline_data": {"mime_type": "image/jpeg", "data": encode_jpeg(crop_frame)}},
    ]

    payload = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
        },
    }
    response = requests.post(
        f"{url}?key={api_key}",
        json=payload,
        timeout=90,
    )
    response.raise_for_status()
    data = response.json()

    candidates = data.get("candidates", [])
    if not candidates:
        raise RuntimeError(f"Gemini returned no candidates: {data}")

    text = ""
    for part in candidates[0].get("content", {}).get("parts", []):
        if "text" in part:
            text += part["text"]

    if not text.strip():
        raise RuntimeError(f"Gemini returned no text payload: {data}")

    return json.loads(text)


def build_prompt(
    video_path: str,
    frame_idx: int,
    confidence: float,
    bbox: Tuple[float, float, float, float],
    bbox_area_value: float,
    aspect_ratio: float,
    accepted_by_counter: bool,
) -> str:
    return f"""
You are a senior computer vision audit analyst reviewing "person" detections from a YOLO-based people-counting pipeline.

Detection metadata:
- Video path: {video_path}
- Frame index: {frame_idx}
- Detector class: person
- Detector confidence: {confidence:.4f}
- Bounding box xyxy: {tuple(round(v, 2) for v in bbox)}
- Bounding box area (pixels): {bbox_area_value:.2f}
- Bounding box aspect ratio (height/width): {aspect_ratio:.3f}
- Accepted by downstream size/aspect filter: {accepted_by_counter}

Task:
Determine the single most likely visible reason this region was classified as a person.

You will be shown:
1. full frame
2. full frame with the suspicious box drawn
3. crop of the suspicious region

Important context:
- Many of these cases are expected to contain no real people.
- Focus on visible evidence in this specific case.
- Be conservative before calling something a real person.
- Use the boxed region as the main evidence and the full frame as supporting context.

Use exactly one `reason_family` from this list:
- real_person
- poster_or_screen
- reflection_or_lighting
- hanging_or_static_object
- human_like_shape
- partial_or_occluded_person
- unclear

Category guidance:
- `real_person`: an actual human is visible.
- `poster_or_screen`: printed person, poster, signboard image, TV, monitor, phone, or displayed human image.
- `reflection_or_lighting`: mirror reflection, glass reflection, glare, bright highlight, shadow, or silhouette caused by lighting.
- `hanging_or_static_object`: cloth, bag, helmet, decoration, dangling object, stand, statue, mannequin, or similar stationary item.
- `human_like_shape`: a non-human object or background pattern that resembles a person because of outline, pose, or texture.
- `partial_or_occluded_person`: only a body part or heavily blocked person-like region is visible.
- `unclear`: evidence is too weak or ambiguous to classify confidently.

Return valid JSON only. No markdown. No extra text.

JSON schema:
{{
  "reason_label": "one short label",
  "reason_family": "one allowed value",
  "verdict": "false_positive | real_person | uncertain",
  "why_detector_might_confuse_it": "2-4 concise sentences grounded in visible evidence",
  "visual_cues": [
    "specific cue 1",
    "specific cue 2",
    "specific cue 3"
  ],
  "is_likely_actual_person": true,
  "confidence": 0.0,
  "needs_human_review": false
}}

Quality bar:
- `reason_label` should still be specific, for example "poster of standing man", "door-hung cloth", or "vertical glare silhouette".
- `visual_cues` must mention concrete visible cues, not generic statements.
- `confidence` must be between 0 and 1.
- Set `needs_human_review` to true if the image is ambiguous, blurry, tiny, or conflicting.
""".strip()


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit false positive person detections in videos using YOLO evidence + Gemini vision."
    )
    parser.add_argument("--csv", default=None, help="Path to the input CSV.")
    parser.add_argument("--output-csv", default=None, help="Path to the detailed output CSV.")
    parser.add_argument(
        "--summary-csv",
        default=None,
        help="Path to the aggregated reason summary CSV.",
    )
    parser.add_argument(
        "--video-column",
        default=None,
        help="Column containing video paths. If omitted, the script tries to infer it.",
    )
    parser.add_argument(
        "--predicted-col",
        default="predicted_has_person",
        help="Predicted occupancy column.",
    )
    parser.add_argument(
        "--ground-truth-col",
        default="ground_truth_has_person",
        help="Ground truth occupancy column.",
    )
    parser.add_argument(
        "--mode",
        choices=["false_positives", "predicted_positive", "all_rows"],
        default="false_positives",
        help="Which rows to audit.",
    )
    parser.add_argument(
        "--model-name",
        default="yolov8n.pt",
        help="YOLO checkpoint to use for evidence extraction.",
    )
    parser.add_argument(
        "--gemini-model",
        default="gemini-1.5-flash",
        help="Gemini model name.",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=10,
        help="Read every Nth frame while searching for evidence.",
    )
    parser.add_argument(
        "--detection-threshold",
        type=float,
        default=0.5,
        help="YOLO confidence threshold for person evidence extraction.",
    )
    parser.add_argument(
        "--min-bbox-area-ratio",
        type=float,
        default=0.003,
        help="Same size filter used by your counter.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="How many strongest person detections to inspect per video.",
    )
    parser.add_argument(
        "--max-videos",
        type=int,
        default=None,
        help="Optional cap for faster experimentation.",
    )
    parser.add_argument(
        "--sleep-seconds",
        type=float,
        default=0.5,
        help="Delay between Gemini requests.",
    )
    parser.add_argument(
        "--debug-dir",
        default="fp_audit_debug",
        help="Folder for saving boxed frames and crops.",
    )
    args = parser.parse_args()

    if not args.csv:
        args.csv = input("Enter path to input CSV file: ").strip()
    if not args.csv:
        raise ValueError("An input CSV path is required.")

    input_dir = os.path.dirname(os.path.abspath(args.csv)) or os.getcwd()

    if not args.output_csv:
        output_name = input("Enter detailed output CSV file name: ").strip()
        if not output_name:
            raise ValueError("A detailed output CSV file name is required.")
        args.output_csv = os.path.join(input_dir, output_name)

    if not args.summary_csv:
        summary_name = input(
            "Enter summary output CSV file name (press Enter for reason_summary.csv): "
        ).strip()
        if not summary_name:
            summary_name = "reason_summary.csv"
        args.summary_csv = os.path.join(input_dir, summary_name)

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        api_key = input("Enter Gemini API key: ").strip()
        if not api_key:
            raise EnvironmentError("A Gemini API key is required.")

    df = pd.read_csv(args.csv)

    if args.predicted_col not in df.columns and "unique_person_count" in df.columns:
        df[args.predicted_col] = (
            pd.to_numeric(df["unique_person_count"], errors="coerce").fillna(-1) > 0
        ).astype(int)

    if args.ground_truth_col not in df.columns and "actual_count" in df.columns:
        df[args.ground_truth_col] = (
            pd.to_numeric(df["actual_count"], errors="coerce").fillna(0) > 0
        ).astype(int)

    video_col = pick_video_column(df, args.video_column)
    candidates = filter_candidate_rows(df, args.mode, args.predicted_col, args.ground_truth_col)
    if args.max_videos is not None:
        candidates = candidates.head(args.max_videos).copy()

    ensure_dir(args.debug_dir)
    model = YOLO(args.model_name)
    detailed_rows: List[Dict[str, Any]] = []

    for row_idx, (_, row) in enumerate(candidates.iterrows(), start=1):
        video_path = extract_video_source(row[video_col])
        print(f"[{row_idx}/{len(candidates)}] Auditing {video_path}")

        if not video_path:
            detailed_rows.append(
                {
                    "video_path": "",
                    "status": "video_source_missing",
                }
            )
            continue

        if not is_remote_video_source(video_path) and not os.path.exists(video_path):
            detailed_rows.append(
                {
                    "video_path": video_path,
                    "status": "video_missing",
                }
            )
            continue

        try:
            evidences = collect_top_person_evidence(
                video_path=video_path,
                model=model,
                detection_threshold=args.detection_threshold,
                min_bbox_area_ratio=args.min_bbox_area_ratio,
                sample_rate=args.sample_rate,
                top_k=args.top_k,
            )
        except Exception as exc:
            detailed_rows.append(
                {
                    "video_path": video_path,
                    "status": "evidence_extraction_failed",
                    "error": str(exc),
                }
            )
            continue

        if not evidences:
            detailed_rows.append(
                {
                    "video_path": video_path,
                    "status": "no_person_evidence_found",
                }
            )
            continue

        for ev_idx, ev in enumerate(evidences, start=1):
            frame_h, frame_w = ev.frame.shape[:2]
            crop_box = expand_box(ev.bbox, frame_w, frame_h)
            x1, y1, x2, y2 = crop_box
            crop = ev.frame[y1:y2, x1:x2]
            boxed = draw_box(ev.frame, ev.bbox, f"person {ev.confidence:.2f}")

            stem = f"row{row_idx:04d}_ev{ev_idx:02d}"
            boxed_path = os.path.join(args.debug_dir, f"{stem}_boxed.jpg")
            crop_path = os.path.join(args.debug_dir, f"{stem}_crop.jpg")
            cv2.imwrite(boxed_path, boxed)
            cv2.imwrite(crop_path, crop)

            prompt = build_prompt(
                video_path=video_path,
                frame_idx=ev.frame_idx,
                confidence=ev.confidence,
                bbox=ev.bbox,
                bbox_area_value=ev.bbox_area,
                aspect_ratio=ev.aspect_ratio,
                accepted_by_counter=ev.accepted_by_counter,
            )

            try:
                audit = call_gemini_with_evidence(
                    api_key=api_key,
                    model_name=args.gemini_model,
                    prompt=prompt,
                    full_frame=ev.frame,
                    boxed_frame=boxed,
                    crop_frame=crop,
                )
                status = "ok"
            except Exception as exc:
                audit = {}
                status = "gemini_failed"
                audit["error"] = str(exc)

            detailed_rows.append(
                {
                    "video_path": video_path,
                    "status": status,
                    "evidence_rank": ev_idx,
                    "frame_idx": ev.frame_idx,
                    "det_confidence": ev.confidence,
                    "bbox_xyxy": json.dumps([round(v, 2) for v in ev.bbox]),
                    "bbox_area": round(ev.bbox_area, 2),
                    "aspect_ratio": round(ev.aspect_ratio, 3),
                    "accepted_by_counter": ev.accepted_by_counter,
                    "boxed_frame_path": boxed_path,
                    "crop_path": crop_path,
                    "reason_label": audit.get("reason_label"),
                    "reason_family": audit.get("reason_family"),
                    "verdict": audit.get("verdict"),
                    "why_detector_might_confuse_it": audit.get("why_detector_might_confuse_it"),
                    "visual_cues": json.dumps(audit.get("visual_cues", [])),
                    "is_likely_actual_person": audit.get("is_likely_actual_person"),
                    "llm_confidence": audit.get("confidence"),
                    "needs_human_review": audit.get("needs_human_review"),
                    "llm_error": audit.get("error"),
                }
            )
            time.sleep(args.sleep_seconds)

    detailed_df = pd.DataFrame(detailed_rows)
    detailed_df.to_csv(args.output_csv, index=False)

    if not detailed_df.empty and "reason_family" in detailed_df.columns:
        summary_df = (
            detailed_df[detailed_df["status"] == "ok"]
            .groupby(["reason_family", "reason_label"], dropna=False)
            .size()
            .reset_index(name="count")
            .sort_values("count", ascending=False)
        )
    else:
        summary_df = pd.DataFrame(columns=["reason_family", "reason_label", "count"])

    summary_df.to_csv(args.summary_csv, index=False)
    print(f"Saved detailed audit to {args.output_csv}")
    print(f"Saved summary to {args.summary_csv}")


if __name__ == "__main__":
    main()
