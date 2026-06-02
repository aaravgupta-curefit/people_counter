import os
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import requests
from PIL import Image
from scipy.optimize import linear_sum_assignment


def load_rfdetr_base():
    """Import RFDETRBase, falling back to the project's .venv if needed."""
    try:
        from rfdetr import RFDETRBase as _RFDETRBase
        return _RFDETRBase
    except ModuleNotFoundError:
        project_root = Path(__file__).resolve().parent
        lib_dir = project_root / ".venv" / "lib"

        for python_dir in sorted(lib_dir.glob("python*")):
            site_packages = python_dir / "site-packages"
            if site_packages.exists():
                sys.path.insert(0, str(site_packages))
                try:
                    from rfdetr import RFDETRBase as _RFDETRBase
                    return _RFDETRBase
                except ModuleNotFoundError:
                    continue

        raise ModuleNotFoundError(
            "rfdetr is not available in the current interpreter or the project's .venv. "
            "Run this script with ./.venv/bin/python or install rfdetr in the active Python."
        )


RFDETRBase = load_rfdetr_base()


def calculate_iou(box1, box2):
    """Calculate intersection over union between two bounding boxes."""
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


def predict_next_bbox(bbox_history):
    """Predict the next bounding box position using a simple linear motion model."""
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
    predicted = tuple(last_box[j] + avg_vel[j] for j in range(4))
    return predicted


def box_distance(box1, box2):
    """Calculate a normalized matching cost between two boxes."""
    iou = calculate_iou(box1, box2)

    c1_x, c1_y = (box1[0] + box1[2]) / 2, (box1[1] + box1[3]) / 2
    c2_x, c2_y = (box2[0] + box2[2]) / 2, (box2[1] + box2[3]) / 2

    frame_diag = np.sqrt(1920**2 + 1080**2)
    center_dist = np.sqrt((c1_x - c2_x) ** 2 + (c1_y - c2_y) ** 2) / frame_diag

    size1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    size2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    size_ratio = min(size1, size2) / (max(size1, size2) + 1e-6)

    cost = (1 - iou) * 0.6 + center_dist * 0.3 + (1 - size_ratio) * 0.1
    return cost


def count_unique_people_in_video(video_path, model, detection_threshold=0.01, sample_rate=1):
    """Count unique people using RF-DETR detections plus simple track assignment."""
    cap = cv2.VideoCapture(video_path)

    active_tracks = {}
    confirmed_track_ids = set()
    next_track_id = 0

    frame_count = 0
    processed_count = 0

    max_age = 3
    min_hits = 1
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

        detections = model.predict(pil_img, threshold=detection_threshold)
        current_dets = []
        raw_detections = []

        for cls_id, conf, xyxy in zip(detections.class_id, detections.confidence, detections.xyxy):
            raw_detections.append(
                {
                    "class_id": int(cls_id),
                    "confidence": round(float(conf), 4),
                    "bbox": tuple(round(float(coord), 2) for coord in xyxy),
                }
            )
            if cls_id == 1 and conf >= detection_threshold:
                current_dets.append(tuple(xyxy))

        if processed_count <= 3:
            print(f"  Frame {processed_count}: Raw detections: {raw_detections}")
            print(f"  Frame {processed_count}: Detected {len(current_dets)} people, Active tracks: {len(active_tracks)}")

        if len(active_tracks) > 0 and len(current_dets) > 0:
            track_ids = list(active_tracks.keys())
            cost_matrix = np.zeros((len(track_ids), len(current_dets)))

            for i, track_id in enumerate(track_ids):
                predicted_box = predict_next_bbox(active_tracks[track_id]["history"])
                for j, det_box in enumerate(current_dets):
                    cost_matrix[i, j] = box_distance(predicted_box, det_box)

            row_ind, col_ind = linear_sum_assignment(cost_matrix)

            matched_tracks = set()
            matched_dets = set()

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
                        confirmed_track_ids.add(track_id)

                    matched_tracks.add(track_id)
                    matched_dets.add(det_idx)

            for det_idx, det_box in enumerate(current_dets):
                if det_idx not in matched_dets:
                    is_duplicate = False
                    for track_id in track_ids:
                        if track_id in matched_tracks:
                            recent_box = active_tracks[track_id]["history"][-1]
                            if calculate_iou(det_box, recent_box) > 0.6:
                                is_duplicate = True
                                break

                    if not is_duplicate:
                        for track_data in active_tracks.values():
                            if calculate_iou(det_box, track_data["history"][-1]) > 0.5:
                                is_duplicate = True
                                break

                    if not is_duplicate:
                        active_tracks[next_track_id] = {
                            "history": deque([det_box], maxlen=10),
                            "last_seen": processed_count,
                            "misses": 0,
                            "hits": 1,
                            "stable": True,
                        }
                        confirmed_track_ids.add(next_track_id)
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
                    "stable": True,
                }
                confirmed_track_ids.add(next_track_id)
                next_track_id += 1

        tracks_to_remove = []
        for track_id, track_data in active_tracks.items():
            if track_data["misses"] > max_age:
                tracks_to_remove.append(track_id)

        for track_id in tracks_to_remove:
            del active_tracks[track_id]

    cap.release()

    unique_count = len(confirmed_track_ids)
    all_tracks = len(active_tracks)
    stable_only = sum(1 for track in active_tracks.values() if track["stable"])

    print(f"  Total frames: {frame_count}, Processed: {processed_count}")
    print(f"  All tracks: {all_tracks}, Stable: {stable_only}, Confirmed ever: {unique_count}")

    return unique_count


def main(csv_path, output_path="output_counts.csv"):
    df = pd.read_csv(csv_path)

    print("Initializing RF-DETR model...")
    model = RFDETRBase()

    try:
        model.optimize_for_inference(compile=False)
        print("Model optimized for inference")
    except Exception:
        print("Using model without optimization")

    results = []

    for idx, video_url in enumerate(df["html"]):
        print(f"\n[{idx + 1}/{len(df)}] Processing: {video_url}")
        video_path = f"temp_video_{idx}.mp4"

        try:
            print("  Downloading...")
            response = requests.get(video_url, timeout=60)
            response.raise_for_status()

            with open(video_path, "wb") as file_obj:
                file_obj.write(response.content)

            print("  Running detection with tracking...")
            unique_count = count_unique_people_in_video(
                video_path,
                model,
                detection_threshold=0.2,
                sample_rate=1,
            )

            results.append(
                {
                    "video_file": video_url,
                    "unique_person_count": unique_count,
                }
            )
            print(f"  Result: {unique_count} unique people")

        except Exception as exc:
            print(f"  Error: {exc}")
            import traceback

            traceback.print_exc()
            results.append(
                {
                    "video_file": video_url,
                    "unique_person_count": -1,
                }
            )

        finally:
            if os.path.exists(video_path):
                os.remove(video_path)

    pd.DataFrame(results).to_csv(output_path, index=False)
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    csv_path = input("Enter path to input CSV file: ")
    output_csv = input("Enter path for output CSV file: ")
    main(csv_path, output_csv)
