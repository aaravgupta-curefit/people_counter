# This code checks for bounding box rigidity to suppress static objects like posters or TVs
# while preserving transient or stationary real humans in low frame-rate data.
# same as v7_cpu except the track association step is ByteTrack-style two-stage matching
import os
from collections import deque

import cv2
import numpy as np
import pandas as pd
import requests
from rfdetr import RFDETRBase, RFDETRLarge, RFDETRMedium, RFDETRNano, RFDETRSmall
from rfdetr.util.coco_classes import COCO_CLASSES
from scipy.optimize import linear_sum_assignment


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


def bbox_area(box):
    """Return bounding box area."""
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def bbox_center(box):
    """Return the center of a bounding box."""
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def bbox_aspect_ratio(box):
    """Return height/width aspect ratio."""
    width = max(box[2] - box[0], 1e-6)
    height = max(box[3] - box[1], 1e-6)
    return height / width


def normalized_center_distance(box1, box2, frame_shape):
    """Return normalized center distance between two boxes."""
    frame_h, frame_w = frame_shape[:2]
    frame_diag = np.sqrt(frame_w**2 + frame_h**2)
    c1_x, c1_y = bbox_center(box1)
    c2_x, c2_y = bbox_center(box2)
    return np.sqrt((c1_x - c2_x) ** 2 + (c1_y - c2_y) ** 2) / max(frame_diag, 1.0)


def smoothed_bbox(bbox_history):
    """Average the recent boxes to stabilize matching."""
    if not bbox_history:
        raise ValueError("bbox_history must not be empty")

    recent = np.array(list(bbox_history)[-3:], dtype=np.float32)
    return tuple(np.mean(recent, axis=0).tolist())


def predict_next_bbox(bbox_history):
    """Predict the next bounding box position using a simple linear motion model."""
    if len(bbox_history) < 2:
        return smoothed_bbox(bbox_history)

    recent = list(bbox_history)[-3:]
    velocities = []
    for i in range(1, len(recent)):
        vel = [recent[i][j] - recent[i - 1][j] for j in range(4)]
        velocities.append(vel)

    avg_vel = [sum(v[j] for v in velocities) / len(velocities) for j in range(4)]
    last_box = smoothed_bbox(recent)
    predicted = tuple(last_box[j] + avg_vel[j] for j in range(4))
    return predicted


def box_distance(box1, box2, frame_shape):
    """Calculate a normalized matching cost between two boxes."""
    iou = calculate_iou(box1, box2)
    center_dist = normalized_center_distance(box1, box2, frame_shape)

    size1 = bbox_area(box1)
    size2 = bbox_area(box2)
    size_ratio = min(size1, size2) / (max(size1, size2) + 1e-6)

    cost = (1 - iou) * 0.6 + center_dist * 0.3 + (1 - size_ratio) * 0.1
    return cost


def load_rfdetr_model(model_name="rf-detr-small"):
    """Load an RF-DETR model by variant name or checkpoint path on CPU."""
    print(f"Loading RF-DETR model on CPU: {model_name}")

    normalized_name = model_name.strip().lower()
    variant_map = {
        "base": RFDETRBase,
        "rf-detr-base": RFDETRBase,
        "rfdetr-base": RFDETRBase,
        "nano": RFDETRNano,
        "rf-detr-nano": RFDETRNano,
        "rfdetr-nano": RFDETRNano,
        "small": RFDETRSmall,
        "rf-detr-small": RFDETRSmall,
        "rfdetr-small": RFDETRSmall,
        "medium": RFDETRMedium,
        "rf-detr-medium": RFDETRMedium,
        "rfdetr-medium": RFDETRMedium,
        "large": RFDETRLarge,
        "rf-detr-large": RFDETRLarge,
        "rfdetr-large": RFDETRLarge,
    }

    if os.path.isfile(model_name):
        checkpoint_name = os.path.basename(model_name).lower()
        checkpoint_variant = None
        for variant in ("base", "nano", "small", "medium", "large"):
            if variant in checkpoint_name:
                checkpoint_variant = variant
                break

        if checkpoint_variant is None:
            raise ValueError(
                "Could not infer RF-DETR variant from checkpoint filename. "
                "Expected a filename containing base, nano, small, medium, or large."
            )

        model_cls = variant_map[checkpoint_variant]
        return model_cls(pretrain_weights=model_name, device="cpu")

    if normalized_name in variant_map:
        return variant_map[normalized_name](device="cpu")

    raise ValueError(
        "Unsupported RF-DETR model name. Use one of: base, nano, small, medium, large, "
        "or pass a checkpoint path if your installed rfdetr version supports it."
    )


def is_person_like_bbox(box, frame_shape, min_bbox_area_ratio, min_aspect=0.5, max_aspect=4.0):
    """Filter out unlikely person boxes using resolution-aware size and aspect ratio."""
    frame_area = frame_shape[0] * frame_shape[1]
    if bbox_area(box) < frame_area * min_bbox_area_ratio:
        return False

    aspect = bbox_aspect_ratio(box)
    return min_aspect <= aspect <= max_aspect


def is_person_detection(result, det_index, cls_id, class_name):
    """Identify person detections across RF-DETR output variants."""
    normalized_name = str(class_name).strip().lower()
    if normalized_name:
        return normalized_name == "person"

    cls_id = int(cls_id)

    model_class_names = getattr(result, "class_names", None)
    if isinstance(model_class_names, dict):
        for candidate_id in (cls_id, cls_id + 1):
            candidate_name = model_class_names.get(candidate_id)
            if str(candidate_name).strip().lower() == "person":
                return True

    for candidate_id in (cls_id, cls_id + 1):
        candidate_name = COCO_CLASSES.get(candidate_id)
        if str(candidate_name).strip().lower() == "person":
            return True

    return cls_id in {0, 1}


def detect_people_in_frame(model, frame, detection_threshold, min_bbox_area_ratio):
    """Run RF-DETR detection on a frame and return accepted person detections only."""
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = model.predict(
        rgb_frame,
        threshold=detection_threshold,
        include_source_image=False,
    )

    person_detections = []
    raw_detections = []
    diagnostics = {
        "raw_person_detections": 0,
        "accepted_person_detections": 0,
        "rejected_by_shape_or_size": 0,
    }

    if len(result) == 0:
        return person_detections, raw_detections, diagnostics

    classes = result.class_id.tolist() if result.class_id is not None else []
    confidences = result.confidence.tolist() if result.confidence is not None else []
    boxes = result.xyxy.tolist()
    class_names = result.data.get("class_name")
    if class_names is None:
        class_names = [""] * len(boxes)

    for cls_id, conf, xyxy, class_name in zip(classes, confidences, boxes, class_names):
        cls_id = int(cls_id)
        class_name = str(class_name)
        bbox = tuple(float(coord) for coord in xyxy)
        area = bbox_area(bbox)
        aspect = bbox_aspect_ratio(bbox)
        is_person = is_person_detection(model, len(raw_detections), cls_id, class_name)
        accepted = (
            is_person
            and conf >= detection_threshold
            and is_person_like_bbox(bbox, frame.shape, min_bbox_area_ratio)
        )
        if is_person and conf >= detection_threshold:
            diagnostics["raw_person_detections"] += 1
            if not accepted:
                diagnostics["rejected_by_shape_or_size"] += 1

        raw_detections.append(
            {
                "class_id": cls_id,
                "class_name": class_name or str(cls_id),
                "is_person_candidate": is_person,
                "confidence": round(float(conf), 4),
                "bbox": tuple(round(float(coord), 2) for coord in xyxy),
                "bbox_area": round(area, 2),
                "aspect_ratio": round(aspect, 3),
                "accepted": accepted,
            }
        )

        if accepted:
            diagnostics["accepted_person_detections"] += 1
            person_detections.append(
                {
                    "bbox": bbox,
                    "confidence": float(conf),
                    "area": area,
                }
            )

    return person_detections, raw_detections, diagnostics


def should_confirm_track(track, min_hits, single_frame_confirm_confidence):
    """Confirm robust multi-frame tracks and allow only strong one-frame tracks."""
    if track["hits"] >= min_hits:
        return True

    return track["hits"] == 1 and track["best_confidence"] >= single_frame_confirm_confidence


def is_rigid_artifact(track_history):
    """Return True if the track's bounding boxes are mathematically frozen in shape/size."""
    if len(track_history) < 4:
        return False

    areas = []
    aspect_ratios = []

    for box in track_history:
        w = max(box[2] - box[0], 1e-6)
        h = max(box[3] - box[1], 1e-6)
        areas.append(w * h)
        aspect_ratios.append(h / w)

    area_cv = np.std(areas) / (np.mean(areas) + 1e-6)
    aspect_cv = np.std(aspect_ratios) / (np.mean(aspect_ratios) + 1e-6)

    if area_cv < 0.02 and aspect_cv < 0.02:
        return True
    return False


def is_fragmented_video(total_tracks_created, confirmed_tracks, frames_with_person_detection):
    """Heuristic to detect heavy track fragmentation."""
    if total_tracks_created >= max(6, confirmed_tracks + 3):
        return True
    return total_tracks_created > max(3, frames_with_person_detection + 1)


def should_keep_single_frame_track(track, frame_shape, multi_frame_tracks, crowding_level):
    """Keep single-frame tracks only when they are spatially distinct from stronger tracks."""
    if crowding_level == "high":
        return False

    candidate_box = track["history"][-1]
    for other_track in multi_frame_tracks:
        other_box = smoothed_bbox(other_track["history"])
        if calculate_iou(candidate_box, other_box) > 0.2:
            return False
        if normalized_center_distance(candidate_box, other_box, frame_shape) < 0.04:
            return False
    return True


def classify_failure_mode(unique_count, frames_with_person_detection, total_tracks_created, confirmed_single_frame_tracks, unconfirmed_tracks, max_detected_people_in_frame):
    """Return a coarse failure label for easier evaluation."""
    if frames_with_person_detection == 0:
        return "detection_failed"
    if unique_count == 0 and total_tracks_created > 0:
        return "all_tracks_rejected"
    if unique_count > max_detected_people_in_frame + 1 and confirmed_single_frame_tracks >= 1:
        return "fragmentation_case"
    if confirmed_single_frame_tracks >= max(2, unique_count // 2 + 1):
        return "fragmentation_case"
    if unconfirmed_tracks > max(2, unique_count):
        return "underconfirmed_case"
    return "normal"


def should_rescue_rejected_tracks(tracks, frames_with_person_detection, max_detected_people_in_frame, crowding_level):
    """Recover obvious low-crowding one-hit tracks that were too weak to confirm."""
    if crowding_level != "low":
        return False
    if max_detected_people_in_frame > 1:
        return False
    if len(tracks) == 0 or len(tracks) > 2:
        return False
    if frames_with_person_detection != len(tracks):
        return False
    return all(track["hits"] == 1 for track in tracks)


def limit_single_frame_candidates(single_frame_candidates, frames_with_person_detection, max_detected_people_in_frame, crowding_level):
    """Cap one-hit confirmations in sparse clips where track splitting is likely."""
    if crowding_level == "high":
        return single_frame_candidates

    if max_detected_people_in_frame > 1:
        return single_frame_candidates

    if frames_with_person_detection <= 1:
        return single_frame_candidates

    if len(single_frame_candidates) <= 2:
        return single_frame_candidates

    ranked = sorted(
        single_frame_candidates,
        key=lambda track: (
            track["best_confidence"],
            bbox_area(smoothed_bbox(track["history"])),
            track["hits"],
        ),
        reverse=True,
    )
    return ranked[:2]


def find_merge_candidate(det_box, retired_tracks, current_frame_idx, frame_shape, max_gap_frames, max_dist_ratio):
    """Reuse a recently lost ID if a new detection appears nearby soon after."""
    best_track_id = None
    best_distance = max_dist_ratio

    for track_id, retired in retired_tracks.items():
        frame_gap = current_frame_idx - retired["last_seen"]
        if frame_gap > max_gap_frames:
            continue

        dist = normalized_center_distance(det_box, retired["bbox"], frame_shape)
        if dist < best_distance:
            best_distance = dist
            best_track_id = track_id

    return best_track_id


def crowding_level_from_video_stats(frames_with_person_detection, max_detected_people_in_frame, total_tracks_created):
    """Estimate whether the clip is sparse or crowded enough to distrust one-frame tracks."""
    if max_detected_people_in_frame >= 3:
        return "high"
    if total_tracks_created >= 5 and frames_with_person_detection >= 3:
        return "high"
    if max_detected_people_in_frame == 2 and total_tracks_created >= 4:
        return "medium"
    return "low"


def match_tracks_to_detections(active_tracks, track_ids, detections, frame_shape, max_cost_threshold):
    """Match a subset of active tracks to detections using the existing box-distance cost."""
    if not track_ids or not detections:
        return [], set(track_ids), set(range(len(detections)))

    cost_matrix = np.full((len(track_ids), len(detections)), fill_value=1.0, dtype=np.float32)

    for row_idx, track_id in enumerate(track_ids):
        predicted_box = predict_next_bbox(active_tracks[track_id]["history"])
        for det_idx, det in enumerate(detections):
            distance = box_distance(predicted_box, det["bbox"], frame_shape)
            center_dist = normalized_center_distance(predicted_box, det["bbox"], frame_shape)
            if center_dist < 0.15:
                cost_matrix[row_idx, det_idx] = distance

    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    matches = []
    matched_track_ids = set()
    matched_det_indices = set()

    for row_idx, det_idx in zip(row_ind, col_ind):
        if cost_matrix[row_idx, det_idx] >= max_cost_threshold:
            continue

        track_id = track_ids[row_idx]
        matches.append((track_id, det_idx))
        matched_track_ids.add(track_id)
        matched_det_indices.add(det_idx)

    unmatched_track_ids = set(track_ids) - matched_track_ids
    unmatched_det_indices = set(range(len(detections))) - matched_det_indices
    return matches, unmatched_track_ids, unmatched_det_indices


def update_track(track, det, processed_count):
    """Apply a matched detection to an existing track."""
    track["history"].append(det["bbox"])
    track["hits"] += 1
    track["best_confidence"] = max(track["best_confidence"], det["confidence"])
    track["last_seen"] = processed_count
    track["misses"] = 0


def should_spawn_new_track(det_box, active_tracks, frame_shape):
    """Preserve the v7 new-track suppression rules."""
    for track_data in active_tracks.values():
        recent_box = smoothed_bbox(track_data["history"])
        if calculate_iou(det_box, recent_box) > 0.25:
            return False
        if normalized_center_distance(det_box, recent_box, frame_shape) < 0.04:
            return False
    return True


def create_or_restore_track(det, processed_count, active_tracks, retired_tracks, all_tracks, next_track_id, frame_shape, id_merge_max_gap, id_merge_max_dist_ratio):
    """Reuse a recently retired track when possible, otherwise create a new one."""
    merged_track_id = find_merge_candidate(
        det["bbox"],
        retired_tracks,
        processed_count,
        frame_shape,
        id_merge_max_gap,
        id_merge_max_dist_ratio,
    )

    if merged_track_id is not None:
        track = all_tracks[merged_track_id]
        update_track(track, det, processed_count)
        active_tracks[merged_track_id] = track
        del retired_tracks[merged_track_id]
        return next_track_id

    track = {
        "history": deque([det["bbox"]], maxlen=10),
        "hits": 1,
        "best_confidence": det["confidence"],
        "first_seen": processed_count,
        "last_seen": processed_count,
        "misses": 0,
    }
    active_tracks[next_track_id] = track
    all_tracks[next_track_id] = track
    return next_track_id + 1


def count_unique_people_in_video(video_path, model, detection_threshold=0.5, sample_rate=1):
    """Count unique people using ByteTrack-style two-stage association plus v7 filters."""
    cap = cv2.VideoCapture(video_path)

    active_tracks = {}
    retired_tracks = {}
    all_tracks = {}

    frame_count = 0
    processed_count = 0

    max_age = 4
    min_hits = 2
    single_frame_confirm_confidence = 0.55
    min_bbox_area_ratio = 0.0018
    max_cost_threshold = 0.35
    min_new_track_confidence = 0.60
    low_confidence_track_thresh = detection_threshold
    id_merge_max_gap = 6
    id_merge_max_dist_ratio = 0.06
    frames_with_person_detection = 0
    max_detected_people_in_frame = 0
    frame_shape = None
    next_track_id = 0
    frames_with_raw_person_detection = 0
    raw_person_detections_total = 0
    accepted_person_detections_total = 0
    rejected_by_shape_or_size_total = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        if frame_count % sample_rate != 0:
            continue

        processed_count += 1
        frame_shape = frame.shape
        current_dets, raw_detections, detection_diagnostics = detect_people_in_frame(
            model,
            frame,
            detection_threshold,
            min_bbox_area_ratio,
        )
        if detection_diagnostics["raw_person_detections"] > 0:
            frames_with_raw_person_detection += 1
        raw_person_detections_total += detection_diagnostics["raw_person_detections"]
        accepted_person_detections_total += detection_diagnostics["accepted_person_detections"]
        rejected_by_shape_or_size_total += detection_diagnostics["rejected_by_shape_or_size"]
        if current_dets:
            frames_with_person_detection += 1
        max_detected_people_in_frame = max(max_detected_people_in_frame, len(current_dets))

        expired_retired_ids = [
            track_id
            for track_id, retired in retired_tracks.items()
            if processed_count - retired["last_seen"] > id_merge_max_gap
        ]
        for track_id in expired_retired_ids:
            del retired_tracks[track_id]

        if processed_count <= 3:
            print(f"  Frame {processed_count}: Raw detections: {raw_detections}")
            print(
                f"  Frame {processed_count}: Detected {len(current_dets)} people, "
                f"Active tracks: {len(active_tracks)}, Retired tracks: {len(retired_tracks)}"
            )

        high_conf_dets = [
            det for det in current_dets if det["confidence"] >= min_new_track_confidence
        ]
        low_conf_dets = [
            det
            for det in current_dets
            if low_confidence_track_thresh <= det["confidence"] < min_new_track_confidence
        ]

        if active_tracks:
            track_ids = list(active_tracks.keys())
            matched_tracks = set()

            high_matches, unmatched_track_ids, unmatched_high_det_indices = match_tracks_to_detections(
                active_tracks,
                track_ids,
                high_conf_dets,
                frame_shape,
                max_cost_threshold,
            )
            for track_id, det_idx in high_matches:
                update_track(active_tracks[track_id], high_conf_dets[det_idx], processed_count)
                matched_tracks.add(track_id)

            low_matches, still_unmatched_track_ids, _ = match_tracks_to_detections(
                active_tracks,
                sorted(unmatched_track_ids),
                low_conf_dets,
                frame_shape,
                max_cost_threshold,
            )
            for track_id, det_idx in low_matches:
                update_track(active_tracks[track_id], low_conf_dets[det_idx], processed_count)
                matched_tracks.add(track_id)

            for track_id in still_unmatched_track_ids:
                active_tracks[track_id]["misses"] += 1

            for det_idx in sorted(unmatched_high_det_indices):
                det = high_conf_dets[det_idx]
                if not should_spawn_new_track(det["bbox"], active_tracks, frame_shape):
                    continue

                next_track_id = create_or_restore_track(
                    det,
                    processed_count,
                    active_tracks,
                    retired_tracks,
                    all_tracks,
                    next_track_id,
                    frame_shape,
                    id_merge_max_gap,
                    id_merge_max_dist_ratio,
                )

        elif high_conf_dets:
            for det in high_conf_dets:
                next_track_id = create_or_restore_track(
                    det,
                    processed_count,
                    active_tracks,
                    retired_tracks,
                    all_tracks,
                    next_track_id,
                    frame_shape,
                    id_merge_max_gap,
                    id_merge_max_dist_ratio,
                )

        tracks_to_remove = []
        for track_id, track_data in active_tracks.items():
            if track_data["misses"] > max_age:
                tracks_to_remove.append(track_id)

        for track_id in tracks_to_remove:
            retired_tracks[track_id] = {
                "bbox": smoothed_bbox(active_tracks[track_id]["history"]),
                "last_seen": active_tracks[track_id]["last_seen"],
            }
            del active_tracks[track_id]

    cap.release()

    total_tracks_created = len(all_tracks)

    multi_frame_tracks = [
        track for track in all_tracks.values()
        if track["hits"] >= min_hits and not is_rigid_artifact(track["history"])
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
    crowding_level = crowding_level_from_video_stats(
        frames_with_person_detection,
        max_detected_people_in_frame,
        total_tracks_created,
    )
    if fragmented and frame_shape is not None:
        single_frame_candidates = [
            track
            for track in single_frame_candidates
            if should_keep_single_frame_track(track, frame_shape, multi_frame_tracks, crowding_level)
        ]

    single_frame_candidates = limit_single_frame_candidates(
        single_frame_candidates,
        frames_with_person_detection,
        max_detected_people_in_frame,
        crowding_level,
    )

    confirmed_tracks = multi_frame_tracks + single_frame_candidates
    unique_count = len(confirmed_tracks)
    stable_only = unique_count
    confirmed_single_frame_tracks = len(single_frame_candidates)
    unconfirmed_tracks = total_tracks_created - unique_count
    rescued_rejected_tracks = 0

    if unique_count == 0:
        candidate_rejected_tracks = list(all_tracks.values())
        if should_rescue_rejected_tracks(
            candidate_rejected_tracks,
            frames_with_person_detection,
            max_detected_people_in_frame,
            crowding_level,
        ):
            rescued_rejected_tracks = len(candidate_rejected_tracks)
            confirmed_tracks = candidate_rejected_tracks
            unique_count = len(confirmed_tracks)
            stable_only = unique_count
            confirmed_single_frame_tracks = len(confirmed_tracks)
            unconfirmed_tracks = total_tracks_created - unique_count

    failure_category = classify_failure_mode(
        unique_count,
        frames_with_person_detection,
        total_tracks_created,
        confirmed_single_frame_tracks,
        unconfirmed_tracks,
        max_detected_people_in_frame,
    )

    print(f"  Total frames: {frame_count}, Processed: {processed_count}")
    print(
        "  All tracks created: "
        f"{total_tracks_created}, Confirmed: {stable_only}, "
        f"Confirmed single-frame: {confirmed_single_frame_tracks}, "
        f"Rescued rejected: {rescued_rejected_tracks}, "
        f"Unconfirmed: {unconfirmed_tracks}, Counted: {unique_count}, "
        f"Frames with raw person detections: {frames_with_raw_person_detection}, "
        f"Frames with detections: {frames_with_person_detection}, "
        f"Max detected in frame: {max_detected_people_in_frame}, "
        f"Crowding: {crowding_level}, "
        f"Failure category: {failure_category}"
    )

    return {
        "unique_person_count": unique_count,
        "frames_with_person_detection": frames_with_person_detection,
        "max_detected_people_in_frame": max_detected_people_in_frame,
        "confirmed_tracks": stable_only,
        "confirmed_single_frame_tracks": confirmed_single_frame_tracks,
        "rescued_rejected_tracks": rescued_rejected_tracks,
        "unconfirmed_tracks": unconfirmed_tracks,
        "total_tracks_created": total_tracks_created,
        "frames_with_raw_person_detection": frames_with_raw_person_detection,
        "raw_person_detections_total": raw_person_detections_total,
        "accepted_person_detections_total": accepted_person_detections_total,
        "rejected_by_shape_or_size_total": rejected_by_shape_or_size_total,
        "crowding_level": crowding_level,
        "failure_category": failure_category,
    }


def run_count_with_detection_fallback(video_path, model, primary_threshold=0.5, fallback_threshold=0.35, sample_rate=1):
    """Retry truly detector-missed videos at a lower threshold."""
    primary_metrics = count_unique_people_in_video(
        video_path,
        model,
        detection_threshold=primary_threshold,
        sample_rate=sample_rate,
    )
    primary_metrics["detection_threshold_used"] = primary_threshold
    primary_metrics["used_detection_fallback"] = False

    if primary_metrics["frames_with_raw_person_detection"] > 0:
        return primary_metrics

    print(
        f"  No raw person detections at threshold {primary_threshold:.2f}. "
        f"Retrying at {fallback_threshold:.2f}..."
    )
    fallback_metrics = count_unique_people_in_video(
        video_path,
        model,
        detection_threshold=fallback_threshold,
        sample_rate=sample_rate,
    )
    fallback_metrics["detection_threshold_used"] = fallback_threshold
    fallback_metrics["used_detection_fallback"] = True
    return fallback_metrics


def derive_binary_ground_truth(row):
    """Return occupancy ground truth from resolution_reason text only."""
    resolution_reason = str(row.get("resolution_reason", "")).strip().lower()
    if not resolution_reason or resolution_reason == ".":
        return np.nan

    if "nobody present" in resolution_reason:
        return 0

    if "person detected" in resolution_reason or "preson detected" in resolution_reason:
        return 1

    if "people present" in resolution_reason or "person detected before" in resolution_reason:
        return 1

    return np.nan


def print_confusion_matrix_summary(valid_eval_df):
    """Print a binary confusion matrix using predicted occupancy from the count output."""
    evaluated = valid_eval_df.copy()
    evaluated["predicted_has_person"] = (evaluated["unique_person_count"] > 0).astype(int)
    evaluated["ground_truth_has_person"] = evaluated["ground_truth_has_person"].astype(int)

    tp = int(((evaluated["predicted_has_person"] == 1) & (evaluated["ground_truth_has_person"] == 1)).sum())
    tn = int(((evaluated["predicted_has_person"] == 0) & (evaluated["ground_truth_has_person"] == 0)).sum())
    fp = int(((evaluated["predicted_has_person"] == 1) & (evaluated["ground_truth_has_person"] == 0)).sum())
    fn = int(((evaluated["predicted_has_person"] == 0) & (evaluated["ground_truth_has_person"] == 1)).sum())

    total = len(evaluated)
    accuracy = (tp + tn) / total if total else np.nan
    precision = tp / (tp + fp) if (tp + fp) else np.nan
    recall = tp / (tp + fn) if (tp + fn) else np.nan
    specificity = tn / (tn + fp) if (tn + fp) else np.nan
    f1 = (2 * precision * recall) / (precision + recall) if pd.notna(precision) and pd.notna(recall) and (precision + recall) else np.nan

    print("\nEvaluation summary:")
    print(f"  Alerts evaluated: {total}")
    print("  Confusion matrix (actual x predicted):")
    print(f"                  Pred 0    Pred 1")
    print(f"    Actual 0      {tn:6d}    {fp:6d}")
    print(f"    Actual 1      {fn:6d}    {tp:6d}")
    print(f"  Accuracy: {accuracy:.2%}" if pd.notna(accuracy) else "  Accuracy: N/A")
    print(f"  Precision: {precision:.2%}" if pd.notna(precision) else "  Precision: N/A")
    print(f"  Recall: {recall:.2%}" if pd.notna(recall) else "  Recall: N/A")
    print(f"  Specificity: {specificity:.2%}" if pd.notna(specificity) else "  Specificity: N/A")
    print(f"  F1 score: {f1:.2%}" if pd.notna(f1) else "  F1 score: N/A")


def main(csv_path, output_path="rfdetr_output_counts_v8.csv", model_name="rf-detr-small"):
    df = pd.read_csv(csv_path)

    if "html" not in df.columns:
        raise ValueError("Input CSV must contain an 'html' column with video URLs.")
    if "resolution_reason" not in df.columns:
        raise ValueError(
            "Input CSV must contain a 'resolution_reason' column for binary occupancy evaluation."
        )

    model = load_rfdetr_model(model_name)
    results = []

    for idx, row in enumerate(df.itertuples(index=False), start=1):
        video_url = row.html
        row_dict = row._asdict()
        ground_truth_has_person = derive_binary_ground_truth(row_dict)

        print(f"\n[{idx}/{len(df)}] Processing: {video_url}")
        video_path = f"temp_rfdetr_v8_video_{idx - 1}.mp4"

        try:
            print("  Downloading...")
            response = requests.get(video_url, timeout=60)
            response.raise_for_status()

            with open(video_path, "wb") as file_obj:
                file_obj.write(response.content)

            print("  Running RF-DETR detection with ByteTrack-style tracking...")
            video_metrics = run_count_with_detection_fallback(
                video_path,
                model,
                primary_threshold=0.5,
                fallback_threshold=0.3,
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
                f"ground truth occupancy {int(ground_truth_has_person) if pd.notna(ground_truth_has_person) else 'N/A'}, "
                f"confirmed {video_metrics['confirmed_tracks']}, "
                f"confirmed single-frame {video_metrics['confirmed_single_frame_tracks']}, "
                f"rescued rejected {video_metrics['rescued_rejected_tracks']}, "
                f"unconfirmed {video_metrics['unconfirmed_tracks']}, "
                f"threshold {video_metrics['detection_threshold_used']:.2f}, "
                f"fallback {video_metrics['used_detection_fallback']}, "
                f"raw frames {video_metrics['frames_with_raw_person_detection']}, "
                f"raw dets {video_metrics['raw_person_detections_total']}, "
                f"rejected {video_metrics['rejected_by_shape_or_size_total']}, "
                f"crowding {video_metrics['crowding_level']}, "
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
        print_confusion_matrix_summary(valid_eval_df)
    else:
        print("\nEvaluation summary:")
        print("  No valid rows available to compute the confusion matrix.")

    results_df.to_csv(output_path, index=False)
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    csv_path = input("Enter path to input CSV file: ")
    output_csv = input("Enter path for output CSV file: ")
    model_name = (
        input("Enter RF-DETR model name or checkpoint path (default: rf-detr-small): ").strip()
        or "rf-detr-small"
    )
    main(csv_path, output_csv, model_name)
