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


def bbox_area(box):
    """Return bounding box area."""
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def bbox_center(box):
    """Return the center of a bounding box."""
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def normalized_center_distance(box1, box2, frame_shape):
    """Return normalized center distance between two boxes."""
    frame_h, frame_w = frame_shape[:2]
    frame_diag = np.sqrt(frame_w**2 + frame_h**2)
    c1_x, c1_y = bbox_center(box1)
    c2_x, c2_y = bbox_center(box2)
    return np.sqrt((c1_x - c2_x) ** 2 + (c1_y - c2_y) ** 2) / max(frame_diag, 1.0)


def load_yolo_model(model_name="yolov8n.pt"):
    """Load a YOLO model."""
    print(f"Loading YOLO model: {model_name}")
    return YOLO(model_name)


def detect_people_in_frame(model, frame, detection_threshold, min_bbox_area_ratio):
    """Run YOLO detection on a frame and return accepted person detections only."""
    frame_area = frame.shape[0] * frame.shape[1]
    min_bbox_area = frame_area * min_bbox_area_ratio

    results = model.predict(frame, conf=detection_threshold, verbose=False)
    result = results[0]

    person_detections = []
    raw_detections = []

    if result.boxes is None:
        return person_detections, raw_detections

    classes = result.boxes.cls.tolist()
    confidences = result.boxes.conf.tolist()
    boxes = result.boxes.xyxy.tolist()
    for cls_id, conf, xyxy in zip(classes, confidences, boxes):
        cls_id = int(cls_id)
        bbox = tuple(float(coord) for coord in xyxy)
        area = bbox_area(bbox)
        raw_detections.append(
            {
                "class_id": cls_id,
                "class_name": model.names.get(cls_id, str(cls_id)),
                "confidence": round(float(conf), 4),
                "bbox": tuple(round(float(coord), 2) for coord in xyxy),
                "bbox_area": round(area, 2),
            }
        )

        if cls_id == 0 and conf >= detection_threshold and area >= min_bbox_area:
            person_detections.append(
                {
                    "bbox": bbox,
                    "confidence": float(conf),
                    "area": area,
                }
            )

    return person_detections, raw_detections


def should_confirm_track(track, min_hits, single_frame_confirm_confidence):
    """Confirm robust multi-frame tracks and allow only strong one-frame tracks."""
    if track["hits"] >= min_hits:
        return True

    return track["hits"] == 1 and track["best_confidence"] >= single_frame_confirm_confidence


def is_fragmented_video(total_tracks_created, confirmed_tracks, frames_with_person_detection):
    """Heuristic to detect heavy track fragmentation."""
    if total_tracks_created >= max(6, confirmed_tracks + 3):
        return True
    return total_tracks_created > max(3, frames_with_person_detection + 1)


def should_keep_single_frame_track(track, frame_shape, multi_frame_tracks):
    """Keep single-frame tracks only when they are spatially distinct from stronger tracks."""
    candidate_box = track["history"][-1]
    for other_track in multi_frame_tracks:
        other_box = other_track["history"][-1]
        if calculate_iou(candidate_box, other_box) > 0.2:
            return False
        if normalized_center_distance(candidate_box, other_box, frame_shape) < 0.04:
            return False
    return True


def classify_failure_mode(unique_count, frames_with_person_detection, total_tracks_created, confirmed_single_frame_tracks, unconfirmed_tracks):
    """Return a coarse failure label for easier evaluation."""
    if frames_with_person_detection == 0:
        return "detection_failed"
    if unique_count == 0 and total_tracks_created > 0:
        return "all_tracks_rejected"
    if confirmed_single_frame_tracks >= max(2, unique_count // 2 + 1):
        return "fragmentation_case"
    if unconfirmed_tracks > max(2, unique_count):
        return "underconfirmed_case"
    return "normal"


def count_unique_people_in_video(video_path, model, detection_threshold=0.5, sample_rate=1):
    """Count unique people using custom assignment plus safer track-confirmation heuristics."""
    cap = cv2.VideoCapture(video_path)

    active_tracks = {}
    all_tracks = {}

    frame_count = 0
    processed_count = 0

    max_age = 4
    min_hits = 2
    single_frame_confirm_confidence = 0.65
    min_bbox_area_ratio = 0.003
    max_cost_threshold = 0.4
    min_new_track_confidence = 0.55
    frames_with_person_detection = 0
    max_detected_people_in_frame = 0
    frame_shape = None
    next_track_id = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        if frame_count % sample_rate != 0:
            continue

        processed_count += 1
        frame_shape = frame.shape
        current_dets, raw_detections = detect_people_in_frame(
            model,
            frame,
            detection_threshold,
            min_bbox_area_ratio,
        )
        if current_dets:
            frames_with_person_detection += 1
        max_detected_people_in_frame = max(max_detected_people_in_frame, len(current_dets))

        if processed_count <= 3:
            print(f"  Frame {processed_count}: Raw detections: {raw_detections}")
            print(
                f"  Frame {processed_count}: Detected {len(current_dets)} people, "
                f"Active tracks: {len(active_tracks)}"
            )

        if active_tracks and current_dets:
            track_ids = list(active_tracks.keys())
            cost_matrix = np.full((len(track_ids), len(current_dets)), fill_value=1.0)

            for i, track_id in enumerate(track_ids):
                predicted_box = predict_next_bbox(active_tracks[track_id]["history"])
                for j, det in enumerate(current_dets):
                    distance = box_distance(predicted_box, det["bbox"])
                    center_dist = normalized_center_distance(predicted_box, det["bbox"], frame_shape)
                    if center_dist < 0.15:
                        cost_matrix[i, j] = distance

            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            matched_tracks = set()
            matched_dets = set()

            for track_idx, det_idx in zip(row_ind, col_ind):
                if cost_matrix[track_idx, det_idx] >= max_cost_threshold:
                    continue

                track_id = track_ids[track_idx]
                det = current_dets[det_idx]
                track = active_tracks[track_id]
                track["history"].append(det["bbox"])
                track["hits"] += 1
                track["best_confidence"] = max(track["best_confidence"], det["confidence"])
                track["last_seen"] = processed_count
                track["misses"] = 0
                matched_tracks.add(track_id)
                matched_dets.add(det_idx)

            for track_id in track_ids:
                if track_id not in matched_tracks:
                    active_tracks[track_id]["misses"] += 1

            for det_idx, det in enumerate(current_dets):
                if det_idx in matched_dets or det["confidence"] < min_new_track_confidence:
                    continue

                det_box = det["bbox"]
                should_spawn = True
                for track_data in active_tracks.values():
                    recent_box = track_data["history"][-1]
                    if calculate_iou(det_box, recent_box) > 0.25:
                        should_spawn = False
                        break
                    if normalized_center_distance(det_box, recent_box, frame_shape) < 0.04:
                        should_spawn = False
                        break

                if should_spawn:
                    track = {
                        "history": deque([det_box], maxlen=10),
                        "hits": 1,
                        "best_confidence": det["confidence"],
                        "first_seen": processed_count,
                        "last_seen": processed_count,
                        "misses": 0,
                    }
                    active_tracks[next_track_id] = track
                    all_tracks[next_track_id] = track
                    next_track_id += 1

        elif current_dets:
            for det in current_dets:
                if det["confidence"] < min_new_track_confidence:
                    continue

                track = {
                    "history": deque(maxlen=10),
                    "hits": 1,
                    "best_confidence": 0.0,
                    "first_seen": processed_count,
                    "last_seen": processed_count,
                    "misses": 0,
                }
                track["history"].append(det["bbox"])
                track["best_confidence"] = det["confidence"]
                active_tracks[next_track_id] = track
                all_tracks[next_track_id] = track
                next_track_id += 1

        tracks_to_remove = []
        for track_id, track_data in active_tracks.items():
            if track_data["misses"] > max_age:
                tracks_to_remove.append(track_id)

        for track_id in tracks_to_remove:
            del active_tracks[track_id]

    cap.release()

    total_tracks_created = len(all_tracks)
    multi_frame_tracks = [
        track for track in all_tracks.values()
        if track["hits"] >= min_hits
    ]
    single_frame_candidates = [
        track for track in all_tracks.values()
        if track["hits"] == 1
        and should_confirm_track(track, min_hits, single_frame_confirm_confidence)
    ]

    fragmented = is_fragmented_video(
        total_tracks_created,
        len(multi_frame_tracks),
        frames_with_person_detection,
    )
    if fragmented and frame_shape is not None:
        single_frame_candidates = [
            track for track in single_frame_candidates
            if should_keep_single_frame_track(track, frame_shape, multi_frame_tracks)
        ]

    confirmed_tracks = multi_frame_tracks + single_frame_candidates
    unique_count = len(confirmed_tracks)
    stable_only = unique_count
    confirmed_single_frame_tracks = len(single_frame_candidates)
    unconfirmed_tracks = total_tracks_created - unique_count
    failure_category = classify_failure_mode(
        unique_count,
        frames_with_person_detection,
        total_tracks_created,
        confirmed_single_frame_tracks,
        unconfirmed_tracks,
    )

    print(f"  Total frames: {frame_count}, Processed: {processed_count}")
    print(
        "  All tracks created: "
        f"{total_tracks_created}, Confirmed: {stable_only}, "
        f"Confirmed single-frame: {confirmed_single_frame_tracks}, "
        f"Unconfirmed: {unconfirmed_tracks}, Counted: {unique_count}, "
        f"Frames with detections: {frames_with_person_detection}, "
        f"Max detected in frame: {max_detected_people_in_frame}, "
        f"Failure category: {failure_category}"
    )

    return {
        "unique_person_count": unique_count,
        "frames_with_person_detection": frames_with_person_detection,
        "max_detected_people_in_frame": max_detected_people_in_frame,
        "confirmed_tracks": stable_only,
        "confirmed_single_frame_tracks": confirmed_single_frame_tracks,
        "unconfirmed_tracks": unconfirmed_tracks,
        "total_tracks_created": total_tracks_created,
        "failure_category": failure_category,
    }


def main(csv_path, output_path="yolo_output_counts_v2.csv", model_name="yolov8n.pt"):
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
        video_path = f"temp_yolo_v2_video_{idx - 1}.mp4"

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
                detection_threshold=0.5,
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
                    "unique_person_count": predicted_count,
                    "error": error,
                    "absolute_error": absolute_error,
                    "exact_match": exact_match,
                    "confirmed_tracks": video_metrics["confirmed_tracks"],
                    "confirmed_single_frame_tracks": video_metrics["confirmed_single_frame_tracks"],
                    "unconfirmed_tracks": video_metrics["unconfirmed_tracks"],
                    "total_tracks_created": video_metrics["total_tracks_created"],
                    "failure_category": video_metrics["failure_category"],
                    "frames_with_person_detection": video_metrics["frames_with_person_detection"],
                    "max_detected_people_in_frame": video_metrics["max_detected_people_in_frame"],
                }
            )
            print(
                "  Result: "
                f"{predicted_count} unique people, "
                f"actual {int(actual_count) if pd.notna(actual_count) else 'N/A'}, "
                f"error {error if pd.notna(error) else 'N/A'}, "
                f"confirmed {video_metrics['confirmed_tracks']}, "
                f"confirmed single-frame {video_metrics['confirmed_single_frame_tracks']}, "
                f"unconfirmed {video_metrics['unconfirmed_tracks']}, "
                f"failure {video_metrics['failure_category']}, "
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
                    "confirmed_tracks": -1,
                    "confirmed_single_frame_tracks": -1,
                    "unconfirmed_tracks": -1,
                    "total_tracks_created": -1,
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
