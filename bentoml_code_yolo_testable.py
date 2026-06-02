from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import tempfile
import traceback
from collections import deque
from pathlib import Path

try:
    import bentoml
except Exception:
    import types

    class _ImageStub:
        def __init__(self, base_image=None, lock_python_packages=False):
            self.base_image = base_image
            self.lock_python_packages = lock_python_packages

    def _noop_decorator(*args, **kwargs):
        def _deco(obj):
            return obj

        return _deco

    class _ImportingCM:
        def __enter__(self):
            return None

        def __exit__(self, exc_type, exc, tb):
            return False

    bentoml = types.SimpleNamespace(
        images=types.SimpleNamespace(Image=_ImageStub),
        service=lambda *a, **k: _noop_decorator(),
        api=lambda *a, **k: _noop_decorator(),
        importing=lambda: _ImportingCM(),
    )

with bentoml.importing():
    import cv2
    import numpy as np
    import pandas as pd
    import requests
    from scipy.optimize import linear_sum_assignment
    from ultralytics import YOLO

_image = bentoml.images.Image(
    base_image="asia-south1-docker.pkg.dev/cf-dataplatform-prod/bento-ml/base-deps:latest",
    lock_python_packages=False,
)

class UniquePersonDetector:
    """
    Unique person detection service — counts unique people in a video
    using YOLO object detection with Hungarian algorithm tracking.

    Endpoints
    ---------
    POST /detect_from_url    Pass a video URL, get unique person count.
    POST /detect_from_video  Upload a video file, get unique person count.
    """

    def __init__(self):
        self.model_path = _resolve_yolo_model_path("yolo11s.pt")
        self.model = YOLO(self.model_path)

    @bentoml.api(route="/detect_from_url")
    def detect_from_url(
        self,
        video_url: str,
        detection_threshold: float = 0.5,
        sample_rate: int = 1,
    ) -> dict:
        """Download a video from a URL and count unique people."""
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp_path = tmp.name
            response = requests.get(video_url, timeout=60)
            response.raise_for_status()
            tmp.write(response.content)

        try:
            metrics = self._count_unique_people(tmp_path, detection_threshold, sample_rate)
            return {"video_url": video_url, **metrics}
        finally:
            os.unlink(tmp_path)

    @bentoml.api(route="/detect_from_video")
    def detect_from_video(
        self,
        video: bytes,
        detection_threshold: float = 0.5,
        sample_rate: int = 1,
    ) -> dict:
        """Upload a video file and count unique people."""
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp_path = tmp.name
            tmp.write(video)

        try:
            return self._count_unique_people(tmp_path, detection_threshold, sample_rate)
        finally:
            os.unlink(tmp_path)

    @bentoml.api(route="/detect_from_path")
    def detect_from_path(
        self,
        video_path: str,
        detection_threshold: float = 0.5,
        sample_rate: int = 1,
    ) -> dict:
        """Use a local video path and count unique people."""
        return self.predict_video_path(
            video_path=video_path,
            detection_threshold=detection_threshold,
            sample_rate=sample_rate,
        )

    def predict_video_path(
        self,
        video_path: str,
        detection_threshold: float = 0.5,
        sample_rate: int = 1,
    ) -> dict:
        """Count unique people from a local video path."""
        _validate_video_path(video_path)
        metrics = self._count_unique_people(video_path, detection_threshold, sample_rate)
        return {"video_path": video_path, **metrics}

    def evaluate_video_path(
        self,
        video_path: str,
        actual_count: int,
        detection_threshold: float = 0.5,
        sample_rate: int = 1,
    ) -> dict:
        """Run prediction for one local video and attach evaluation metrics."""
        prediction = self.predict_video_path(
            video_path=video_path,
            detection_threshold=detection_threshold,
            sample_rate=sample_rate,
        )
        return _build_sample_metrics(
            video_path=video_path,
            predicted_count=prediction["unique_person_count"],
            actual_count=actual_count,
            detection_threshold=detection_threshold,
            sample_rate=sample_rate,
        )

    def evaluate_dataset(
        self,
        samples: list[dict],
        detection_threshold: float = 0.5,
        sample_rate: int = 1,
    ) -> dict:
        """Evaluate multiple videos from a manifest of video_path + actual_count."""
        results = []
        for sample in samples:
            video_path = sample["video_path"]
            actual_count = int(sample["actual_count"])
            results.append(
                self.evaluate_video_path(
                    video_path=video_path,
                    actual_count=actual_count,
                    detection_threshold=detection_threshold,
                    sample_rate=sample_rate,
                )
            )

        return _summarize_dataset_metrics(
            results=results,
            detection_threshold=detection_threshold,
            sample_rate=sample_rate,
        )

    def evaluate_presence_dataset(
        self,
        samples: list[dict],
        detection_threshold: float = 0.5,
        sample_rate: int = 1,
        skipped_rows: int = 0,
    ) -> dict:
        """Evaluate person-present vs nobody-present using confusion-matrix metrics."""
        results = []
        for sample in samples:
            prediction = self._predict_source_count(
                source=sample["source"],
                detection_threshold=detection_threshold,
                sample_rate=sample_rate,
            )
            predicted_count = prediction["unique_person_count"]
            predicted_present = predicted_count > 0
            actual_present = bool(sample["actual_present"])
            results.append(
                {
                    "source": sample["source"],
                    "actual_present": actual_present,
                    "predicted_present": predicted_present,
                    "predicted_count": predicted_count,
                    "resolution_reason": sample.get("resolution_reason"),
                    "confusion_bucket": _presence_confusion_bucket(
                        actual_present=actual_present,
                        predicted_present=predicted_present,
                    ),
                    "detection_threshold": detection_threshold,
                    "sample_rate": sample_rate,
                }
            )

        return _summarize_presence_metrics(
            results=results,
            detection_threshold=detection_threshold,
            sample_rate=sample_rate,
            skipped_rows=skipped_rows,
        )

    def _predict_source_count(
        self,
        source: str,
        detection_threshold: float,
        sample_rate: int,
    ) -> dict:
        if _looks_like_url(source):
            return self.detect_from_url(
                video_url=source,
                detection_threshold=detection_threshold,
                sample_rate=sample_rate,
            )
        return self.predict_video_path(
            video_path=source,
            detection_threshold=detection_threshold,
            sample_rate=sample_rate,
        )

    def _count_unique_people(
        self, video_path: str, detection_threshold: float, sample_rate: int
    ) -> dict:
        _validate_sample_rate(sample_rate)
        cap = cv2.VideoCapture(video_path)
        active_tracks: dict = {}
        next_track_id = 0
        frame_count = 0
        processed_count = 0
        frames_with_person_detection = 0
        raw_person_detections_total = 0
        max_detected_people_in_frame = 0
        max_age = max(30, sample_rate * 8)
        #max_age = 4
        min_hits = 2
        max_cost_threshold = 0.6

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            if frame_count % sample_rate != 0:
                continue

            processed_count += 1
            current_dets = []
            detections = self.model.predict(
                frame,
                conf=detection_threshold,
                verbose=False,
            )
            result = detections[0]
            if result.boxes is not None:
                classes = result.boxes.cls.tolist()
                confidences = result.boxes.conf.tolist()
                boxes = result.boxes.xyxy.tolist()
                for cls_id, conf, xyxy in zip(classes, confidences, boxes):
                    if int(cls_id) == 0 and conf >= detection_threshold:
                        current_dets.append(tuple(float(coord) for coord in xyxy))

            raw_person_detections_total += len(current_dets)
            if current_dets:
                frames_with_person_detection += 1
                max_detected_people_in_frame = max(max_detected_people_in_frame, len(current_dets))

            if len(active_tracks) > 0 and len(current_dets) > 0:
                track_ids = list(active_tracks.keys())
                cost_matrix = np.zeros((len(track_ids), len(current_dets)))

                for i, track_id in enumerate(track_ids):
                    predicted_box = _predict_next_bbox(active_tracks[track_id]["history"])
                    for j, det_box in enumerate(current_dets):
                        cost_matrix[i, j] = _box_distance(predicted_box, det_box)

                row_ind, col_ind = linear_sum_assignment(cost_matrix)
                matched_tracks: set = set()
                matched_dets: set = set()

                for track_idx, det_idx in zip(row_ind, col_ind):
                    if cost_matrix[track_idx, det_idx] < max_cost_threshold:
                        track_id = track_ids[track_idx]
                        det_box = current_dets[det_idx]
                        active_tracks[track_id]["history"].append(det_box)
                        active_tracks[track_id]["last_seen"] = processed_count
                        active_tracks[track_id]["misses"] = 0
                        active_tracks[track_id]["hits"] += 1
                        if active_tracks[track_id]["hits"] >= min_hits:
                            active_tracks[track_id]["stable"] = True
                        matched_tracks.add(track_id)
                        matched_dets.add(det_idx)

                for det_idx, det_box in enumerate(current_dets):
                    if det_idx not in matched_dets:
                        is_duplicate = False
                        for tid in track_ids:
                            if tid in matched_tracks:
                                if _calculate_iou(det_box, active_tracks[tid]["history"][-1]) > 0.6:
                                    is_duplicate = True
                                    break
                        if not is_duplicate:
                            for track_data in active_tracks.values():
                                if _calculate_iou(det_box, track_data["history"][-1]) > 0.5:
                                    is_duplicate = True
                                    break
                        if not is_duplicate:
                            active_tracks[next_track_id] = {
                                "history": deque([det_box], maxlen=10),
                                "last_seen": processed_count,
                                "misses": 0,
                                "hits": 1,
                                "stable": False,
                            }
                            next_track_id += 1

                for track_id in track_ids:
                    if track_id not in matched_tracks:
                        active_tracks[track_id]["misses"] += 1

            elif len(current_dets) > 0:
                for det_box in current_dets:
                    active_tracks[next_track_id] = {
                        "history": deque([det_box], maxlen=10),
                        "last_seen": processed_count,
                        "misses": 0,
                        "hits": 1,
                        "stable": False,
                    }
                    next_track_id += 1

            tracks_to_remove = [
                tid for tid, data in active_tracks.items() if data["misses"] > max_age
            ]
            for tid in tracks_to_remove:
                del active_tracks[tid]

        cap.release()

        confirmed_tracks = sum(
            1
            for track in active_tracks.values()
            if track["stable"] or (processed_count - track["last_seen"] <= 2)
        )
        total_tracks_created = next_track_id
        unconfirmed_tracks = max(total_tracks_created - confirmed_tracks, 0)

        return {
            "unique_person_count": confirmed_tracks,
            "confirmed_tracks": confirmed_tracks,
            "confirmed_single_frame_tracks": 0,
            "rescued_rejected_tracks": 0,
            "unconfirmed_tracks": unconfirmed_tracks,
            "total_tracks_created": total_tracks_created,
            "frames_with_raw_person_detection": frames_with_person_detection,
            "raw_person_detections_total": raw_person_detections_total,
            "accepted_person_detections_total": raw_person_detections_total,
            "rejected_by_shape_or_size_total": 0,
            "detection_threshold_used": detection_threshold,
            "used_detection_fallback": False,
            "crowding_level": "unknown",
            "failure_category": "none" if confirmed_tracks > 0 else "no_person_detected",
            "frames_with_person_detection": frames_with_person_detection,
            "max_detected_people_in_frame": max_detected_people_in_frame,
            "sample_rate": sample_rate,
        }


YoloPersonDetectorService = bentoml.service(
    name="unique-person-detector-yolo",
    image=_image,
    resources={"gpu": 1, "memory": "4Gi"},
    traffic={"timeout": 300},
)(UniquePersonDetector)


# ── Helper functions ─────────────────────────────────────────────────────────


def _calculate_iou(box1, box2):
    x1_min, y1_min, x1_max, y1_max = box1
    x2_min, y2_min, x2_max, y2_max = box2
    inter_x_min = max(x1_min, x2_min)
    inter_y_min = max(y1_min, y2_min)
    inter_x_max = min(x1_max, x2_max)
    inter_y_max = min(y1_max, y2_max)
    if inter_x_max < inter_x_min or inter_y_max < inter_y_min:
        return 0.0
    inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
    box1_area = (x1_max - x1_min) * (y1_max - y1_min)
    box2_area = (x2_max - x2_min) * (y2_max - y2_min)
    union_area = box1_area + box2_area - inter_area
    return inter_area / union_area if union_area > 0 else 0.0


def _predict_next_bbox(bbox_history):
    if len(bbox_history) < 2:
        return bbox_history[-1]
    recent = list(bbox_history)[-3:]
    if len(recent) == 1:
        return recent[0]
    velocities = []
    for i in range(1, len(recent)):
        vel = [recent[i][j] - recent[i - 1][j] for j in range(4)]
        velocities.append(vel)
    avg_vel = [sum(v[j] for v in velocities) / len(velocities) for j in range(4)]
    last_box = recent[-1]
    return tuple(last_box[j] + avg_vel[j] for j in range(4))


def _box_distance(box1, box2):
    iou = _calculate_iou(box1, box2)
    c1_x, c1_y = (box1[0] + box1[2]) / 2, (box1[1] + box1[3]) / 2
    c2_x, c2_y = (box2[0] + box2[2]) / 2, (box2[1] + box2[3]) / 2
    frame_diag = np.sqrt(1920**2 + 1080**2)
    center_dist = np.sqrt((c1_x - c2_x) ** 2 + (c1_y - c2_y) ** 2) / frame_diag
    size1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    size2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    size_ratio = min(size1, size2) / (max(size1, size2) + 1e-6)
    return (1 - iou) * 0.6 + center_dist * 0.3 + (1 - size_ratio) * 0.1


def _safe_divide(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def _looks_like_url(value: str) -> bool:
    return value.startswith("http://") or value.startswith("https://")


def _resolve_yolo_model_path(model_name: str) -> str:
    project_root = Path(__file__).resolve().parent
    candidate_paths = [
        Path(model_name),
        project_root / model_name,
    ]
    for candidate in candidate_paths:
        if candidate.is_file():
            return str(candidate)
    raise FileNotFoundError(
        f"YOLO weights file not found: {model_name}. "
        f"Expected it in the current working directory or {project_root}."
    )


def _validate_sample_rate(sample_rate: int) -> None:
    if sample_rate < 1:
        raise ValueError("sample_rate must be >= 1")


def _validate_video_path(video_path: str) -> None:
    if not Path(video_path).is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")


def _build_sample_metrics(
    video_path: str,
    predicted_count: int,
    actual_count: int,
    detection_threshold: float,
    sample_rate: int,
) -> dict:
    true_positive = min(predicted_count, actual_count)
    false_positive = max(predicted_count - actual_count, 0)
    false_negative = max(actual_count - predicted_count, 0)
    precision = _safe_divide(true_positive, predicted_count)
    recall = _safe_divide(true_positive, actual_count)
    f1_score = _safe_divide(2 * precision * recall, precision + recall)
    absolute_error = abs(predicted_count - actual_count)

    return {
        "video_path": video_path,
        "actual_count": actual_count,
        "predicted_count": predicted_count,
        "exact_match": predicted_count == actual_count,
        "absolute_error": absolute_error,
        "squared_error": absolute_error**2,
        "count_precision": precision,
        "count_recall": recall,
        "count_f1": f1_score,
        "true_positive_people": true_positive,
        "false_positive_people": false_positive,
        "false_negative_people": false_negative,
        "detection_threshold": detection_threshold,
        "sample_rate": sample_rate,
    }


def _summarize_dataset_metrics(
    results: list[dict],
    detection_threshold: float,
    sample_rate: int,
) -> dict:
    if not results:
        raise ValueError("No samples were provided for evaluation")

    total_samples = len(results)
    exact_matches = sum(1 for result in results if result["exact_match"])
    total_actual = sum(result["actual_count"] for result in results)
    total_predicted = sum(result["predicted_count"] for result in results)
    total_true_positive = sum(result["true_positive_people"] for result in results)
    total_false_positive = sum(result["false_positive_people"] for result in results)
    total_false_negative = sum(result["false_negative_people"] for result in results)
    mae = sum(result["absolute_error"] for result in results) / total_samples
    rmse = math.sqrt(sum(result["squared_error"] for result in results) / total_samples)
    precision = _safe_divide(total_true_positive, total_true_positive + total_false_positive)
    recall = _safe_divide(total_true_positive, total_true_positive + total_false_negative)
    f1_score = _safe_divide(2 * precision * recall, precision + recall)

    return {
        "summary": {
            "num_videos": total_samples,
            "exact_match_accuracy": exact_matches / total_samples,
            "mean_absolute_error": mae,
            "root_mean_squared_error": rmse,
            "count_precision": precision,
            "count_recall": recall,
            "count_f1": f1_score,
            "total_actual_people": total_actual,
            "total_predicted_people": total_predicted,
            "total_true_positive_people": total_true_positive,
            "total_false_positive_people": total_false_positive,
            "total_false_negative_people": total_false_negative,
            "detection_threshold": detection_threshold,
            "sample_rate": sample_rate,
        },
        "per_video_results": results,
    }


def _load_manifest(manifest_path: str) -> list[dict]:
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open(newline="", encoding="utf-8") as csv_file:
            reader = csv.DictReader(csv_file)
            rows = list(reader)
    elif suffix == ".json":
        with path.open(encoding="utf-8") as json_file:
            rows = json.load(json_file)
    elif suffix == ".jsonl":
        with path.open(encoding="utf-8") as jsonl_file:
            rows = [json.loads(line) for line in jsonl_file if line.strip()]
    else:
        raise ValueError("Manifest must be .csv, .json, or .jsonl")

    if not isinstance(rows, list):
        raise ValueError("Manifest must contain a list of objects")

    samples = []
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            raise ValueError(f"Manifest row {index} is not an object")
        if "video_path" not in row or "actual_count" not in row:
            raise ValueError(
                f"Manifest row {index} must include 'video_path' and 'actual_count'"
            )
        samples.append(
            {
                "video_path": str(row["video_path"]),
                "actual_count": int(row["actual_count"]),
            }
        )

    return samples


def _parse_actual_presence(resolution_reason: str) -> bool | None:
    normalized = (resolution_reason or "").strip().lower()
    if "person detected" in normalized:
        return True
    if "nobody present" in normalized:
        return False
    return None


def _derive_binary_ground_truth(row: dict) -> float:
    normalized = str(row.get("resolution_reason", "")).strip().lower()
    if not normalized or normalized == ".":
        return np.nan
    if "nobody present" in normalized:
        return 0
    if "person detected" in normalized or "preson detected" in normalized:
        return 1
    if "people present" in normalized or "person detected before" in normalized:
        return 1
    return np.nan


def _print_confusion_matrix_summary(valid_eval_df: pd.DataFrame) -> None:
    evaluated = valid_eval_df.copy()
    evaluated["predicted_has_person"] = (evaluated["unique_person_count"] > 0).astype(int)
    evaluated["ground_truth_has_person"] = evaluated["ground_truth_has_person"].astype(int)

    tp = int(
        ((evaluated["predicted_has_person"] == 1) & (evaluated["ground_truth_has_person"] == 1)).sum()
    )
    tn = int(
        ((evaluated["predicted_has_person"] == 0) & (evaluated["ground_truth_has_person"] == 0)).sum()
    )
    fp = int(
        ((evaluated["predicted_has_person"] == 1) & (evaluated["ground_truth_has_person"] == 0)).sum()
    )
    fn = int(
        ((evaluated["predicted_has_person"] == 0) & (evaluated["ground_truth_has_person"] == 1)).sum()
    )

    total = len(evaluated)
    accuracy = (tp + tn) / total if total else np.nan
    precision = tp / (tp + fp) if (tp + fp) else np.nan
    recall = tp / (tp + fn) if (tp + fn) else np.nan
    specificity = tn / (tn + fp) if (tn + fp) else np.nan
    f1_score = (
        (2 * precision * recall) / (precision + recall)
        if pd.notna(precision) and pd.notna(recall) and (precision + recall)
        else np.nan
    )

    print("\nEvaluation summary:")
    print(f"  Alerts evaluated: {total}")
    print("  Confusion matrix (actual x predicted):")
    print("                  Pred 0    Pred 1")
    print(f"    Actual 0      {tn:6d}    {fp:6d}")
    print(f"    Actual 1      {fn:6d}    {tp:6d}")
    print(f"  Accuracy: {accuracy:.2%}" if pd.notna(accuracy) else "  Accuracy: N/A")
    print(f"  Precision: {precision:.2%}" if pd.notna(precision) else "  Precision: N/A")
    print(f"  Recall: {recall:.2%}" if pd.notna(recall) else "  Recall: N/A")
    print(f"  Specificity: {specificity:.2%}" if pd.notna(specificity) else "  Specificity: N/A")
    print(f"  F1 score: {f1_score:.2%}" if pd.notna(f1_score) else "  F1 score: N/A")


def run_csv_batch(
    csv_path: str,
    output_path: str = "yolo_bentoml_output_counts.csv",
    model_name: str = "yolo11s.pt",
) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    if "html" not in df.columns:
        raise ValueError("Input CSV must contain an 'html' column with video URLs.")
    if "resolution_reason" not in df.columns:
        raise ValueError(
            "Input CSV must contain a 'resolution_reason' column for binary occupancy evaluation."
        )

    detector = UniquePersonDetector()
    detector.model_path = _resolve_yolo_model_path(model_name)
    detector.model = YOLO(detector.model_path)

    results = []
    for idx, row in enumerate(df.itertuples(index=False), start=1):
        video_url = row.html
        row_dict = row._asdict()
        ground_truth_has_person = _derive_binary_ground_truth(row_dict)
        video_path = f"temp_yolo_bentoml_video_{idx - 1}.mp4"

        print(f"\n[{idx}/{len(df)}] Processing: {video_url}")
        try:
            print("  Downloading...")
            response = requests.get(video_url, timeout=60)
            response.raise_for_status()
            with open(video_path, "wb") as file_obj:
                file_obj.write(response.content)

            print("  Running YOLO detection with tracking...")
            video_metrics = detector.predict_video_path(
                video_path=video_path,
                detection_threshold=0.5,
                sample_rate=1,
            )
            predicted_count = video_metrics["unique_person_count"]
            predicted_has_person = int(predicted_count > 0)
            prediction_correct = (
                bool(predicted_has_person == int(ground_truth_has_person))
                if pd.notna(ground_truth_has_person)
                else np.nan
            )

            results.append(
                {
                    "video_file": video_url,
                    "ground_truth_has_person": ground_truth_has_person,
                    "unique_person_count": predicted_count,
                    "predicted_has_person": predicted_has_person,
                    "binary_prediction_correct": prediction_correct,
                    "confirmed_tracks": video_metrics["confirmed_tracks"],
                    "confirmed_single_frame_tracks": video_metrics["confirmed_single_frame_tracks"],
                    "rescued_rejected_tracks": video_metrics["rescued_rejected_tracks"],
                    "unconfirmed_tracks": video_metrics["unconfirmed_tracks"],
                    "total_tracks_created": video_metrics["total_tracks_created"],
                    "frames_with_raw_person_detection": video_metrics["frames_with_raw_person_detection"],
                    "raw_person_detections_total": video_metrics["raw_person_detections_total"],
                    "accepted_person_detections_total": video_metrics["accepted_person_detections_total"],
                    "rejected_by_shape_or_size_total": video_metrics["rejected_by_shape_or_size_total"],
                    "detection_threshold_used": video_metrics["detection_threshold_used"],
                    "used_detection_fallback": video_metrics["used_detection_fallback"],
                    "crowding_level": video_metrics["crowding_level"],
                    "failure_category": video_metrics["failure_category"],
                    "frames_with_person_detection": video_metrics["frames_with_person_detection"],
                    "max_detected_people_in_frame": video_metrics["max_detected_people_in_frame"],
                }
            )
            print(
                "  Result: "
                f"{predicted_count} unique people, "
                f"predicted occupancy {predicted_has_person}, "
                f"ground truth occupancy "
                f"{int(ground_truth_has_person) if pd.notna(ground_truth_has_person) else 'N/A'}, "
                f"confirmed {video_metrics['confirmed_tracks']}, "
                f"unconfirmed {video_metrics['unconfirmed_tracks']}, "
                f"raw frames {video_metrics['frames_with_raw_person_detection']}, "
                f"raw dets {video_metrics['raw_person_detections_total']}, "
                f"{video_metrics['frames_with_person_detection']} frames with detections, "
                f"peak {video_metrics['max_detected_people_in_frame']} people in one frame"
            )
        except Exception as exc:
            print(f"  Error: {exc}")
            traceback.print_exc()
            results.append(
                {
                    "video_file": video_url,
                    "ground_truth_has_person": ground_truth_has_person,
                    "unique_person_count": -1,
                    "predicted_has_person": np.nan,
                    "binary_prediction_correct": np.nan,
                    "confirmed_tracks": -1,
                    "confirmed_single_frame_tracks": -1,
                    "rescued_rejected_tracks": -1,
                    "unconfirmed_tracks": -1,
                    "total_tracks_created": -1,
                    "frames_with_raw_person_detection": -1,
                    "raw_person_detections_total": -1,
                    "accepted_person_detections_total": -1,
                    "rejected_by_shape_or_size_total": -1,
                    "detection_threshold_used": np.nan,
                    "used_detection_fallback": False,
                    "crowding_level": "unknown",
                    "failure_category": "execution_error",
                    "frames_with_person_detection": -1,
                    "max_detected_people_in_frame": -1,
                }
            )
        finally:
            if os.path.exists(video_path):
                os.remove(video_path)

    results_df = pd.DataFrame(results)
    valid_eval_df = results_df[
        (results_df["unique_person_count"] >= 0) & results_df["ground_truth_has_person"].notna()
    ]

    if not valid_eval_df.empty:
        _print_confusion_matrix_summary(valid_eval_df)
    else:
        print("\nEvaluation summary:")
        print("  No valid rows available to compute the confusion matrix.")

    results_df.to_csv(output_path, index=False)
    print(f"\nResults saved to {output_path}")
    return results_df


def _load_presence_manifest(manifest_path: str) -> dict:
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open(newline="", encoding="utf-8-sig") as csv_file:
            rows = list(csv.DictReader(csv_file))
    elif suffix == ".json":
        with path.open(encoding="utf-8") as json_file:
            rows = json.load(json_file)
    elif suffix == ".jsonl":
        with path.open(encoding="utf-8") as jsonl_file:
            rows = [json.loads(line) for line in jsonl_file if line.strip()]
    else:
        raise ValueError("Manifest must be .csv, .json, or .jsonl")

    if not isinstance(rows, list):
        raise ValueError("Manifest must contain a list of objects")

    samples = []
    skipped_rows = []
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            raise ValueError(f"Manifest row {index} is not an object")
        source = row.get("video_path") or row.get("video_url") or row.get("html")
        if not source:
            raise ValueError(
                f"Manifest row {index} must include one of 'video_path', 'video_url', or 'html'"
            )
        resolution_reason = str(row.get("resolution_reason", ""))
        actual_present = _parse_actual_presence(resolution_reason)
        if actual_present is None:
            skipped_rows.append(
                {
                    "row_number": index,
                    "source": str(source),
                    "resolution_reason": resolution_reason,
                    "skip_reason": (
                        "resolution_reason does not contain "
                        "'Person Detected' or 'Nobody Present'"
                    ),
                }
            )
            continue
        samples.append(
            {
                "source": str(source),
                "resolution_reason": resolution_reason,
                "actual_present": actual_present,
            }
        )

    if not samples:
        raise ValueError("No labeled rows found in presence manifest")

    return {"samples": samples, "skipped_rows": skipped_rows}


def _presence_confusion_bucket(actual_present: bool, predicted_present: bool) -> str:
    if actual_present and predicted_present:
        return "true_positive"
    if not actual_present and not predicted_present:
        return "true_negative"
    if not actual_present and predicted_present:
        return "false_positive"
    return "false_negative"


def _summarize_presence_metrics(
    results: list[dict],
    detection_threshold: float,
    sample_rate: int,
    skipped_rows: int = 0,
) -> dict:
    if not results:
        raise ValueError("No samples were provided for presence evaluation")

    true_positive = sum(1 for row in results if row["confusion_bucket"] == "true_positive")
    true_negative = sum(1 for row in results if row["confusion_bucket"] == "true_negative")
    false_positive = sum(1 for row in results if row["confusion_bucket"] == "false_positive")
    false_negative = sum(1 for row in results if row["confusion_bucket"] == "false_negative")
    total = len(results)
    accuracy = _safe_divide(true_positive + true_negative, total)
    precision = _safe_divide(true_positive, true_positive + false_positive)
    recall = _safe_divide(true_positive, true_positive + false_negative)
    specificity = _safe_divide(true_negative, true_negative + false_positive)
    f1_score = _safe_divide(2 * precision * recall, precision + recall)

    return {
        "summary": {
            "num_videos": total,
            "num_skipped_rows": skipped_rows,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "specificity": specificity,
            "f1_score": f1_score,
            "detection_threshold": detection_threshold,
            "sample_rate": sample_rate,
        },
        "confusion_matrix": {
            "labels": ["nobody_present", "person_present"],
            "matrix": [
                [true_negative, false_positive],
                [false_negative, true_positive],
            ],
            "true_negative": true_negative,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "true_positive": true_positive,
        },
        "per_video_results": results,
    }


def _write_json_output(payload: dict, output_path: str | None) -> None:
    serialized = json.dumps(payload, indent=2)
    if output_path:
        Path(output_path).write_text(serialized + "\n", encoding="utf-8")
    else:
        print(serialized)


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run unique person counting on local videos and evaluate results."
    )
    parser.add_argument(
        "--detection-threshold",
        type=float,
        default=0.5,
        help="Model confidence threshold for person detections.",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=1,
        help="Process every Nth frame. Must be >= 1.",
    )
    parser.add_argument(
        "--output-json",
        help="Optional file path to save the prediction/evaluation output as JSON.",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    predict_parser = subparsers.add_parser(
        "predict", help="Predict unique person count for one local video."
    )
    predict_parser.add_argument("--video-path", required=True, help="Local video path.")

    evaluate_parser = subparsers.add_parser(
        "evaluate",
        help="Evaluate one video with ground truth or a full manifest.",
    )
    evaluate_parser.add_argument("--video-path", help="Local video path.")
    evaluate_parser.add_argument(
        "--actual-count",
        type=int,
        help="Ground-truth unique person count for --video-path.",
    )
    evaluate_parser.add_argument(
        "--manifest",
        help="CSV/JSON/JSONL manifest with 'video_path' and 'actual_count' fields.",
    )
    evaluate_parser.add_argument(
        "--presence-manifest",
        help=(
            "CSV/JSON/JSONL manifest for presence evaluation. "
            "Rows must include a video source column and 'resolution_reason'. "
            "Accepted source columns: video_path, video_url, or html."
        ),
    )

    return parser


def main() -> None:
    if len(sys.argv) == 1:
        csv_path = input("Enter path to input CSV file: ").strip()
        output_csv = input("Enter path for output CSV file: ").strip()
        model_name = input("Enter YOLO weights name/path (default: yolo11s.pt): ").strip() or "yolo11s.pt"
        run_csv_batch(csv_path, output_csv, model_name)
        return

    parser = _build_cli_parser()
    args = parser.parse_args()
    detector = UniquePersonDetector()

    if args.command == "predict":
        payload = detector.predict_video_path(
            video_path=args.video_path,
            detection_threshold=args.detection_threshold,
            sample_rate=args.sample_rate,
        )
    elif args.presence_manifest:
        manifest = _load_presence_manifest(args.presence_manifest)
        payload = detector.evaluate_presence_dataset(
            samples=manifest["samples"],
            detection_threshold=args.detection_threshold,
            sample_rate=args.sample_rate,
            skipped_rows=len(manifest["skipped_rows"]),
        )
        if manifest["skipped_rows"]:
            payload["skipped_rows"] = manifest["skipped_rows"]
    elif args.manifest:
        payload = detector.evaluate_dataset(
            samples=_load_manifest(args.manifest),
            detection_threshold=args.detection_threshold,
            sample_rate=args.sample_rate,
        )
    else:
        if args.video_path is None or args.actual_count is None:
            parser.error(
                "evaluate requires either --manifest or both --video-path and --actual-count"
            )
        payload = detector.evaluate_video_path(
            video_path=args.video_path,
            actual_count=args.actual_count,
            detection_threshold=args.detection_threshold,
            sample_rate=args.sample_rate,
        )

    _write_json_output(payload, args.output_json)


if __name__ == "__main__":
    main()
