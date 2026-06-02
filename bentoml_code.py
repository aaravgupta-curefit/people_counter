from __future__ import annotations

import os
import tempfile

try:
    import bentoml
except Exception:
    import contextlib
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

with bentoml.importing():
    import cv2
    import numpy as np
    import requests
    from PIL import Image
    from scipy.optimize import linear_sum_assignment

_image = bentoml.images.Image(
    base_image="asia-south1-docker.pkg.dev/cf-dataplatform-prod/bento-ml/base-deps:latest",
    lock_python_packages=False,
)


@bentoml.service(
    name="unique-person-detector",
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
        from rfdetr import RFDETRBase

        self.model = RFDETRBase()
        try:
            self.model.optimize_for_inference(compile=False)
        except Exception:
            pass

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

    def _count_unique_people(
        self, video_path: str, detection_threshold: float, sample_rate: int
    ) -> int:
        cap = cv2.VideoCapture(video_path)
        active_tracks: dict = {}
        next_track_id = 0
        frame_count = 0
        processed_count = 0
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
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(frame_rgb)

            detections = self.model.predict(pil_img, threshold=detection_threshold)
            current_dets = []
            for cls_id, conf, xyxy in zip(
                detections.class_id, detections.confidence, detections.xyxy
            ):
                if cls_id == 1 and conf >= detection_threshold:
                    current_dets.append(tuple(xyxy))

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