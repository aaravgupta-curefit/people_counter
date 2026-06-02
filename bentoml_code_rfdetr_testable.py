from __future__ import annotations

import argparse
import csv
import json
import math
import os
import tempfile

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

from collections import deque
from pathlib import Path

with bentoml.importing():
    import cv2
    import numpy as np
    import requests
    from scipy.optimize import linear_sum_assignment
    from rfdetr import RFDETRSmall

_image = bentoml.images.Image(
    base_image="asia-south1-docker.pkg.dev/cf-dataplatform-prod/bento-ml/base-deps:latest",
    lock_python_packages=False,
)


@bentoml.service(
    name="unique-person-detector-rfdetr",
    image=_image,
    resources={"gpu": 1, "memory": "4Gi"},
    traffic={"timeout": 300},
)
class UniquePersonDetector:
    """
    Unique person detection service — counts unique people in a video
    using RF-DETR object detection with Hungarian algorithm tracking.

    Endpoints
    ---------
    POST /detect_from_url    Pass a video URL, get unique person count.
    POST /detect_from_video  Upload a video file, get unique person count.
    """

    def __init__(self):
        self.model = RFDETRSmall()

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
            count = self._count_unique_people(tmp_path, detection_threshold, sample_rate)
            return {"video_url": video_url, "unique_person_count": count}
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
            count = self._count_unique_people(tmp_path, detection_threshold, sample_rate)
            return {"unique_person_count": count}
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
        count = self._count_unique_people(video_path, detection_threshold, sample_rate)
        return {
            "video_path": video_path,
            "unique_person_count": count,
            "detection_threshold": detection_threshold,
            "sample_rate": sample_rate,
        }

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
    ) -> int:
        _validate_sample_rate(sample_rate)
        cap = cv2.VideoCapture(video_path)
        active_tracks: dict = {}
        next_track_id = 0
        frame_count = 0
        processed_count = 0

        max_age = max(30, sample_rate * 8)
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
                frame[:, :, ::-1],
                threshold=detection_threshold,
                include_source_image=False,
            )

            for det_index, (class_id, confidence, xyxy) in enumerate(
                zip(
                detections.class_id if detections.class_id is not None else [],
                detections.confidence if detections.confidence is not None else [],
                detections.xyxy,
                )
            ):
                if _is_person_detection(detections, det_index, class_id) and confidence >= detection_threshold:
                    current_dets.append(tuple(float(coord) for coord in xyxy))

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

        return sum(
            1
            for track in active_tracks.values()
            if track["stable"] or (processed_count - track["last_seen"] <= 2)
        )


def _is_person_detection(detections, det_index: int, class_id: int) -> bool:
    class_names = detections.data.get("class_name") if hasattr(detections, "data") else None
    if class_names is not None and len(class_names) > det_index:
        class_name = str(class_names[det_index]).strip().lower()
        if class_name:
            return class_name == "person"
    return int(class_id) == 0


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
