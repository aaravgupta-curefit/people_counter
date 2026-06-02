import os
from collections import deque

import cv2
import numpy as np
import pandas as pd
import requests
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO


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


def load_yolo_model(model_name="yolov8n.pt"):
    """
    Load a YOLO model.

    If the weights are not already cached, Ultralytics will download them on first use.
    """
    print(f"Loading YOLO model: {model_name}")
    return YOLO(model_name)


def detect_people_in_frame(model, frame, detection_threshold):
    """Run YOLO on a frame and return person detections only."""
    results = model.predict(frame, conf=detection_threshold, verbose=False)
    result = results[0]

    current_dets = []
    raw_detections = []

    if result.boxes is None:
        return current_dets, raw_detections

    classes = result.boxes.cls.tolist()
    confidences = result.boxes.conf.tolist()
    boxes = result.boxes.xyxy.tolist()

    for cls_id, conf, xyxy in zip(classes, confidences, boxes):
        cls_id = int(cls_id)
        raw_detections.append(
            {
                "class_id": cls_id,
                "class_name": model.names.get(cls_id, str(cls_id)),
                "confidence": round(float(conf), 4),
                "bbox": tuple(round(float(coord), 2) for coord in xyxy),
            }
        )

        if cls_id == 0 and conf >= detection_threshold:
            current_dets.append(tuple(float(coord) for coord in xyxy))

    return current_dets, raw_detections


def count_unique_people_in_video(video_path, model, detection_threshold=0.6, sample_rate=1):
    """Count unique people using YOLO detections plus simple track assignment."""
    cap = cv2.VideoCapture(video_path)

    active_tracks = {}
    confirmed_track_ids = set()
    next_track_id = 0

    frame_count = 0
    processed_count = 0

    max_age = 4
    min_hits = 1
    max_cost_threshold = 0.45
    frames_with_person_detection = 0
    max_detected_people_in_frame = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        if frame_count % sample_rate != 0:
            continue

        processed_count += 1
        current_dets, raw_detections = detect_people_in_frame(
            model,
            frame,
            detection_threshold,
        )
        if current_dets:
            frames_with_person_detection += 1
        max_detected_people_in_frame = max(max_detected_people_in_frame, len(current_dets))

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
                        is_stable = min_hits <= 1
                        active_tracks[next_track_id] = {
                            "history": deque([det_box], maxlen=10),
                            "last_seen": processed_count,
                            "misses": 0,
                            "hits": 1,
                            "stable": is_stable,
                        }
                        if is_stable:
                            confirmed_track_ids.add(next_track_id)
                        next_track_id += 1

            for track_id in track_ids:
                if track_id not in matched_tracks:
                    active_tracks[track_id]["misses"] += 1

        elif len(current_dets) > 0:
            for det_box in current_dets:
                is_stable = min_hits <= 1
                active_tracks[next_track_id] = {
                    "history": deque([det_box], maxlen=10),
                    "last_seen": processed_count,
                    "misses": 0,
                    "hits": 1,
                    "stable": is_stable,
                }
                if is_stable:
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
    print(
        "  All tracks: "
        f"{all_tracks}, Stable: {stable_only}, Confirmed ever: {unique_count}, "
        f"Frames with detections: {frames_with_person_detection}, "
        f"Max detected in frame: {max_detected_people_in_frame}"
    )

    return {
        "unique_person_count": unique_count,
        "frames_with_person_detection": frames_with_person_detection,
        "max_detected_people_in_frame": max_detected_people_in_frame,
    }


def main(csv_path, output_path="yolo_output_counts.csv", model_name="yolov8n.pt"):
    df = pd.read_csv(csv_path)

    if "html" not in df.columns:
        raise ValueError("Input CSV must contain an 'html' column with video URLs.")
    if "actual_count" not in df.columns:
        raise ValueError("Input CSV must contain an 'actual_count' column for evaluation.")

    model = load_yolo_model(model_name)
    results = []

    for idx, row in enumerate(df.itertuples(index=False), start=1):
        video_url = row.html
        actual_count = pd.to_numeric(getattr(row, "actual_count"), errors="coerce")

        print(f"\n[{idx}/{len(df)}] Processing: {video_url}")
        video_path = f"temp_yolo_video_{idx - 1}.mp4"

        try:
            print("  Downloading...")
            response = requests.get(video_url, timeout=60)
            response.raise_for_status()

            with open(video_path, "wb") as file_obj:
                file_obj.write(response.content)

            print("  Running YOLO detection with tracking...")
            video_metrics = count_unique_people_in_video(
                video_path,
                model,
                detection_threshold=0.6,
                sample_rate=1,
            )

            predicted_count = video_metrics["unique_person_count"]
            error = (
                predicted_count - int(actual_count)
                if pd.notna(actual_count)
                else np.nan
            )
            absolute_error = abs(error) if pd.notna(error) else np.nan
            exact_match = bool(error == 0) if pd.notna(error) else np.nan

            results.append(
                {
                    "video_file": video_url,
                    "actual_count": actual_count,
                    "unique_person_count": video_metrics["unique_person_count"],
                    "error": error,
                    "absolute_error": absolute_error,
                    "exact_match": exact_match,
                    "frames_with_person_detection": video_metrics["frames_with_person_detection"],
                    "max_detected_people_in_frame": video_metrics["max_detected_people_in_frame"],
                }
            )
            print(
                "  Result: "
                f"{predicted_count} unique people, "
                f"actual {int(actual_count) if pd.notna(actual_count) else 'N/A'}, "
                f"error {error if pd.notna(error) else 'N/A'}, "
                f"{video_metrics['frames_with_person_detection']} frames with detections, "
                f"peak {video_metrics['max_detected_people_in_frame']} people in one frame"
            )

        except Exception as exc:
            print(f"  Error: {exc}")
            import traceback

            traceback.print_exc()
            results.append(
                {
                    "video_file": video_url,
                    "actual_count": actual_count,
                    "unique_person_count": -1,
                    "error": np.nan,
                    "absolute_error": np.nan,
                    "exact_match": np.nan,
                    "frames_with_person_detection": -1,
                    "max_detected_people_in_frame": -1,
                }
            )

        finally:
            if os.path.exists(video_path):
                os.remove(video_path)

    results_df = pd.DataFrame(results)
    valid_eval_df = results_df[
        (results_df["unique_person_count"] >= 0) & results_df["actual_count"].notna()
    ]

    if not valid_eval_df.empty:
        mae = valid_eval_df["absolute_error"].mean()
        bias = valid_eval_df["error"].mean()
        exact_matches = int(valid_eval_df["exact_match"].sum())
        exact_match_accuracy = exact_matches / len(valid_eval_df)
        print("\nEvaluation summary:")
        print(f"  Videos evaluated: {len(valid_eval_df)}")
        print(f"  Exact matches: {exact_matches}")
        print(f"  Exact-match accuracy: {exact_match_accuracy:.2%}")
        print(f"  MAE: {mae:.4f}")
        print(f"  Bias: {bias:.4f}")
    else:
        print("\nEvaluation summary:")
        print("  No valid rows available to compute MAE and bias.")

    results_df.to_csv(output_path, index=False)
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    csv_path = input("Enter path to input CSV file: ")
    output_csv = input("Enter path for output CSV file: ")
    model_name = input("Enter YOLO weights name/path (default: yolov8n.pt): ").strip() or "yolov8n.pt"
    main(csv_path, output_csv, model_name)
