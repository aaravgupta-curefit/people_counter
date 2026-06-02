import cv2, numpy as np, time, warnings
warnings.filterwarnings('ignore')
from pathlib import Path
from collections import deque
from IPython.display import display as ipy_display
import ipywidgets as widgets
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from tqdm.notebook import tqdm

VIDEO_PATH            = '/Users/vedantmishra/Downloads/tailgating_trial_t9.mp4'
AUTH_TIMEOUT_FRAMES   = 150   # 5s at 30fps — auth expires if unused
ZONE_DWELL_MIN_FRAMES = 5     # frames foot must stay in gate before triggering
MIN_STABLE_FRAMES     = 3     # frames a track must exist before auth decisions
SCANNER_COOLDOWN      = 60    # min frames between re-scans of same ID

# KEY: single shared constant for both setup AND runtime resize
DISPLAY_MAX_DIM = 1000

# Detection thresholds — tuned for overhead camera angle
YOLO_CONF    = 0.35
YOLO_IOU     = 0.35
RFDETR_CONF  = 0.35
MIN_HEIGHT_PX = 30
MIN_WIDTH_PX  = 20
MIN_ASPECT   = 0.5
MAX_ASPECT   = 4.0

# Gate
GATE_OVERLAP_MIN = 0.20
MAX_ZONE_OCCUPANCY_AT_SCAN = 1

# FIX #2: Reduced from 45 → 20 frames (~0.67s at 30fps).
# The original 1.5s window was too long — a fast tailgater
# could exit the zone before the window expired, causing the
# zone-exit check to run but pt.is_in_gate to already be reset.
AUTH_RETROACTIVE_FRAMES = 20

# ID merger
ID_MERGE_DIST    = 80
ID_MERGE_MAX_GAP = 45

TRACKER_NAMES = ['botsort', 'bytetrack', 'strongsort', 'ocsort']

print('✓ Cell 1 — config loaded')
print(f'  DISPLAY_MAX_DIM = {DISPLAY_MAX_DIM} (must match setup AND runtime)')

# ==========CELL 2================

from ultralytics import YOLO

try:
    from rfdetr import RFDETRBase
    RFDETR_AVAILABLE = True
except ImportError:
    RFDETR_AVAILABLE = False
    print('⚠ rfdetr not installed — pip install rfdetr')

try:
    from boxmot import StrongSort, BotSort, ByteTrack, OcSort
    BOXMOT_AVAILABLE = True
    print('✓ boxmot loaded')
except ImportError as e:
    BOXMOT_AVAILABLE = False
    print(f'✗ boxmot import failed: {e}')

print('Loading YOLOv12n...')
yolo_model = YOLO('yolo12n.pt')
print('✓ YOLOv12n loaded')

rfdetr_model = None
if RFDETR_AVAILABLE:
    try:
        rfdetr_model = RFDETRBase()
        print('✓ RF-DETR loaded')
    except Exception as e:
        print(f'⚠ RF-DETR failed to load: {e}')
        print('  Continuing in YOLO-only mode')
else:
    print('⚠ Running in YOLO-only mode')

print('✓ Cell 2 — models loaded')

# =========CELL 3===================
REID_WEIGHTS = Path('osnet_x0_25_msmt17.pt')

# ── Tracker factory ──────────────────────────────────────────
def make_tracker(name):
    n = name.lower()
    if n == 'strongsort':
        return StrongSort(reid_weights=REID_WEIGHTS, device='cpu', half=False)
    elif n == 'botsort':
        return BotSort(reid_weights=REID_WEIGHTS, device='cpu', half=False)
    elif n == 'bytetrack':
        return ByteTrack()
    elif n == 'ocsort':
        return OcSort()
    else:
        raise ValueError(f'Unknown tracker: {name}')

# ── Frame resize — uses shared DISPLAY_MAX_DIM ───────────────
def resize_frame(frame):
    """Resize so longest edge = DISPLAY_MAX_DIM. Used in BOTH setup and runtime."""
    if max(frame.shape[:2]) > DISPLAY_MAX_DIM:
        sc = DISPLAY_MAX_DIM / max(frame.shape[:2])
        frame = cv2.resize(frame, (int(frame.shape[1]*sc), int(frame.shape[0]*sc)))
    return frame

# ── Geometry helpers ─────────────────────────────────────────
def foot_point(bbox):
    """Bottom-center of bbox — physically where a person stands."""
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) // 2, y2)

def filter_det(x1, y1, x2, y2):
    """Filter out non-person detections by size and aspect ratio."""
    w, h = x2 - x1, y2 - y1
    if w < MIN_WIDTH_PX or h < MIN_HEIGHT_PX:
        return False
    aspect = h / max(w, 1)
    return MIN_ASPECT <= aspect <= MAX_ASPECT

def bbox_in_polygon(bbox, poly):
    """
    Returns fraction of test points (center + 4 corners) inside polygon.
    Uses cv2.pointPolygonTest — correct for non-rectangular zones.
    """
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    pts = [(cx,cy), (x1,y1), (x2,y1), (x1,y2), (x2,y2)]
    hits = sum(
        cv2.pointPolygonTest(poly, (float(px), float(py)), False) >= 0
        for px, py in pts
    )
    return hits / len(pts)

def gate_band(poly):
    """Bounding box of the crossing zone polygon."""
    return (int(poly[:,0].min()), int(poly[:,1].min()),
            int(poly[:,0].max()), int(poly[:,1].max()))

def near_gate(bbox, gb, m=40):
    """Quick pre-filter: is bbox close enough to gate to run RF-DETR?"""
    gx1, gy1, gx2, gy2 = gb
    x1, y1, x2, y2 = bbox
    return not (x2 < gx1-m or x1 > gx2+m or y2 < gy1-m or y1 > gy2+m)

def _iou(a, b):
    ax1,ay1,ax2,ay2 = a;  bx1,by1,bx2,by2 = b
    ix1,iy1 = max(ax1,bx1), max(ay1,by1)
    ix2,iy2 = min(ax2,bx2), min(ay2,by2)
    if ix2 <= ix1 or iy2 <= iy1: return 0.0
    inter = (ix2-ix1) * (iy2-iy1)
    return inter / ((ax2-ax1)*(ay2-ay1) + (bx2-bx1)*(by2-by1) - inter + 1e-6)

# ── Detection ────────────────────────────────────────────────
def run_yolo(frame):
    res = yolo_model(frame, conf=YOLO_CONF, iou=YOLO_IOU,
                     classes=[0], imgsz=640, verbose=False)[0]
    dets = []
    for b in res.boxes:
        x1, y1, x2, y2 = map(int, b.xyxy[0])
        if filter_det(x1, y1, x2, y2):
            dets.append([x1, y1, x2, y2, float(b.conf[0]), 0])
    return np.array(dets, dtype=np.float32) if dets else np.empty((0,6), dtype=np.float32)

def run_rfdetr(frame, gb):
    if rfdetr_model is None:
        return np.empty((0,6), dtype=np.float32)
    gx1, gy1, gx2, gy2 = gb
    m = 60;  h, w = frame.shape[:2]
    cx1, cy1 = max(0, gx1-m), max(0, gy1-m)
    cx2, cy2 = min(w, gx2+m), min(h, gy2+m)
    crop = frame[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return np.empty((0,6), dtype=np.float32)
    try:
        results = rfdetr_model.predict(crop, threshold=RFDETR_CONF)
        dets = []
        for d in results:
            if int(d[5]) != 0: continue
            x1 = int(d[0]) + cx1;  y1 = int(d[1]) + cy1
            x2 = int(d[2]) + cx1;  y2 = int(d[3]) + cy1
            if filter_det(x1, y1, x2, y2):
                dets.append([x1, y1, x2, y2, float(d[4]), 0])
        return np.array(dets, dtype=np.float32) if dets else np.empty((0,6), dtype=np.float32)
    except:
        return np.empty((0,6), dtype=np.float32)

def merge_dets(yd, rd, thr=0.5):
    if len(rd) == 0: return yd
    if len(yd) == 0: return rd
    kept = [y for y in yd if not any(_iou(y[:4], r[:4]) > thr for r in rd)]
    all_d = kept + list(rd)
    return np.array(all_d, dtype=np.float32) if all_d else np.empty((0,6), dtype=np.float32)

# ── Classes ──────────────────────────────────────────────────
class Scanner:
    def __init__(self, roi, name, crossing_zone=None):
        self.roi           = roi
        self.name          = name
        self.cooldown      = {}
        self.crossing_zone = crossing_zone

    def _person_already_in_zone(self, bbox):
        if self.crossing_zone is None:
            return False
        cx = (bbox[0] + bbox[2]) // 2
        cy = (bbox[1] + bbox[3]) // 2
        return cv2.pointPolygonTest(
            self.crossing_zone, (float(cx), float(cy)), False
        ) >= 0

    def _count_people_near_gate(self, all_bboxes, margin=60):
        if self.crossing_zone is None:
            return 0
        gx1 = self.crossing_zone[:,0].min() - margin
        gy1 = self.crossing_zone[:,1].min() - margin
        gx2 = self.crossing_zone[:,0].max() + margin
        gy2 = self.crossing_zone[:,1].max() + margin
        count = 0
        for bbox in all_bboxes.values():
            cx = (bbox[0] + bbox[2]) // 2
            cy = (bbox[1] + bbox[3]) // 2
            if gx1 <= cx <= gx2 and gy1 <= cy <= gy2:
                count += 1
        return count

    def check(self, feet, bboxes, fi, active_auths=None):
        x1, y1, x2, y2 = self.roi
        for tid, (fx, fy) in feet.items():
            if tid in self.cooldown and fi - self.cooldown[tid] < SCANNER_COOLDOWN:
                continue

            foot_hit = x1 <= fx <= x2 and y1 <= fy <= y2

            bbox_hit = False
            if tid in bboxes:
                bx1, by1, bx2, by2 = bboxes[tid]
                bbox_hit = not (bx2 < x1 or bx1 > x2 or by2 < y1 or by1 > y2)

            if foot_hit or bbox_hit:
                if tid in bboxes and self._person_already_in_zone(bboxes[tid]):
                    continue

                if active_auths is not None:
                    pending_same_direction = [
                        a for a in active_auths
                        if a.direction == self.name
                        and a.active
                        and not a.used
                        and a.scanner_id != tid
                    ]
                    if pending_same_direction:
                        print(f'[SCANNER BLOCK] F{fi}: ID {tid} blocked — '
                              f'{len(pending_same_direction)} unused auth(s) pending '
                              f'for {self.name}')
                        continue

                self.cooldown[tid] = fi
                return tid
        return None


class Authorization:
    def __init__(self, aid, direction, fi, sid):
        self.auth_id     = aid
        self.direction   = direction
        self.start_frame = fi
        self.scanner_id  = sid
        self.active      = True
        self.used        = False

    def expired(self, f):
        return f - self.start_frame > AUTH_TIMEOUT_FRAMES

    def age(self, f, fps):
        return (f - self.start_frame) / fps


class PersonTracker:
    def __init__(self, tid):
        self.tid                  = tid
        self.bbox_history         = deque(maxlen=5)
        self.stable_frames        = 0
        self.pending_gate_frames  = 0
        self.is_in_gate           = False
        self.first_seen           = None
        self.has_crossed          = False
        self.used_auth            = False
        self.auth_id              = None
        self.pending_auth_check   = False

    def update(self, bbox):
        self.bbox_history.append(bbox)
        self.stable_frames += 1

    def smoothed(self):
        if not self.bbox_history: return None
        return tuple(np.mean(np.array(self.bbox_history), axis=0).astype(int))

    def stable(self):
        return self.stable_frames >= MIN_STABLE_FRAMES


class IDMerger:
    def __init__(self):
        self.aliases  = {}
        self.last_pos = {}

    def resolve(self, tid):
        return self.aliases.get(tid, tid)

    def update(self, tid, pos, f):
        self.last_pos[self.resolve(tid)] = (np.array(pos), f)

    def check(self, ids, positions, f):
        for tid in ids:
            if tid in self.aliases: continue
            pos = np.array(positions[tid])
            best, bd = None, ID_MERGE_DIST
            for oid, (op, lf) in self.last_pos.items():
                if oid in ids or f - lf > ID_MERGE_MAX_GAP: continue
                d = float(np.linalg.norm(pos - op))
                if d < bd:
                    bd, best = d, oid
            if best:
                self.aliases[tid] = best

print('✓ Cell 3 — all helpers loaded')

# ===========CELL 4a==================
from matplotlib.widgets import RectangleSelector

cap_s = cv2.VideoCapture(VIDEO_PATH)
ret, setup_frame = cap_s.read()
cap_s.release()

if not ret:
    raise RuntimeError(f'Cannot read video: {VIDEO_PATH}')

setup_frame = cv2.cvtColor(setup_frame, cv2.COLOR_BGR2RGB)
setup_frame = resize_frame(setup_frame)

roi_state = {
    'entry': None,
    'exit':  None,
    'zone':  [],
}

print(f'✓ Cell 4a — frame loaded: {setup_frame.shape[1]} x {setup_frame.shape[0]}')
print(f'  DISPLAY_MAX_DIM = {DISPLAY_MAX_DIM}')
print('  Proceed to Cell 4b')

# ========CELL 4b — Draw ENTRY Box====================
%matplotlib tk

fig_e, ax_e = plt.subplots(figsize=(12, 7))
ax_e.imshow(setup_frame)
ax_e.set_title('ENTRY scanner — drag to draw, then CLOSE this window',
               color='green', fontsize=12)
_entry_tmp = {}

def _on_entry_select(eclick, erelease):
    _entry_tmp['rect'] = (
        int(min(eclick.xdata, erelease.xdata)),
        int(min(eclick.ydata, erelease.ydata)),
        int(max(eclick.xdata, erelease.xdata)),
        int(max(eclick.ydata, erelease.ydata))
    )
    ax_e.set_title(f'ENTRY: {_entry_tmp["rect"]} — close to confirm',
                   color='green', fontsize=11)
    fig_e.canvas.draw()

def _on_entry_close(event):
    if 'rect' in _entry_tmp:
        roi_state['entry'] = _entry_tmp['rect']
        print(f'✓ Entry ROI saved: {roi_state["entry"]}')
    else:
        print('⚠ No box drawn — rerun this cell and drag before closing')

rs_entry = RectangleSelector(
    ax_e, _on_entry_select, useblit=True,
    props=dict(edgecolor='green', facecolor='green', alpha=0.3, fill=True),
    interactive=True
)
fig_e.canvas.mpl_connect('close_event', _on_entry_close)
plt.tight_layout()
plt.show()

# ======= EXIT scanner =====================
fig_x, ax_x = plt.subplots(figsize=(12, 7))
ax_x.imshow(setup_frame)
ax_x.set_title('EXIT scanner — drag to draw, then CLOSE this window',
               color='red', fontsize=12)
_exit_tmp = {}

def _on_exit_select(eclick, erelease):
    _exit_tmp['rect'] = (
        int(min(eclick.xdata, erelease.xdata)),
        int(min(eclick.ydata, erelease.ydata)),
        int(max(eclick.xdata, erelease.xdata)),
        int(max(eclick.ydata, erelease.ydata))
    )
    ax_x.set_title(f'EXIT: {_exit_tmp["rect"]} — close to confirm',
                   color='red', fontsize=11)
    fig_x.canvas.draw()

def _on_exit_close(event):
    if 'rect' in _exit_tmp:
        roi_state['exit'] = _exit_tmp['rect']
        print(f'✓ Exit ROI saved: {roi_state["exit"]}')
    else:
        print('⚠ No box drawn — rerun this cell and drag before closing')

rs_exit = RectangleSelector(
    ax_x, _on_exit_select, useblit=True,
    props=dict(edgecolor='red', facecolor='red', alpha=0.3, fill=True),
    interactive=True
)
fig_x.canvas.mpl_connect('close_event', _on_exit_close)
plt.tight_layout()
plt.show()

# =============== Crossing Zone ===========
_zone_tmp   = []
_poly_patch = [None]

fig_z, ax_z = plt.subplots(figsize=(12, 7))
ax_z.imshow(setup_frame)
ax_z.set_title('CROSSING ZONE — click 4 corners, then CLOSE this window',
               color='cyan', fontsize=12)
_scatter = ax_z.scatter([], [], c='cyan', s=80, zorder=5)

def _on_zone_click(event):
    if event.inaxes and len(_zone_tmp) < 4:
        _zone_tmp.append((int(event.xdata), int(event.ydata)))
        _scatter.set_offsets(np.array(_zone_tmp))
        if len(_zone_tmp) == 4:
            if _poly_patch[0]:
                _poly_patch[0].remove()
            _poly_patch[0] = plt.Polygon(
                _zone_tmp, closed=True,
                facecolor='cyan', alpha=0.25, edgecolor='cyan', linewidth=2
            )
            ax_z.add_patch(_poly_patch[0])
            ax_z.set_title('✓ 4 points set — close window to confirm',
                           color='cyan', fontsize=12)
        else:
            ax_z.set_title(f'ZONE: {len(_zone_tmp)}/4 — keep clicking',
                           color='cyan', fontsize=11)
        fig_z.canvas.draw()

def _on_zone_close(event):
    if len(_zone_tmp) == 4:
        roi_state['zone'] = _zone_tmp.copy()
        print(f'✓ Zone saved: {roi_state["zone"]}')
    else:
        print(f'⚠ Only {len(_zone_tmp)}/4 points — rerun and click all 4 before closing')

fig_z.canvas.mpl_connect('button_press_event', _on_zone_click)
fig_z.canvas.mpl_connect('close_event', _on_zone_close)
plt.tight_layout()
plt.show()

# =============== ROI state preview ===========
print('ROI state:')
print(f'  Entry : {roi_state["entry"]}')
print(f'  Exit  : {roi_state["exit"]}')
print(f'  Zone  : {roi_state["zone"]}')

fig, ax = plt.subplots(figsize=(12, 7))
ax.imshow(setup_frame)

er = roi_state['entry']
xr = roi_state['exit']
zp = np.array(roi_state['zone'], dtype=np.int32) if roi_state['zone'] else None

if er:
    ax.add_patch(plt.Rectangle(
        (er[0], er[1]), er[2]-er[0], er[3]-er[1],
        edgecolor='green', facecolor='green', alpha=0.2, linewidth=2
    ))
    ax.text(er[0], max(er[1]-8, 10), 'ENTRY',
            color='green', fontsize=11, fontweight='bold')

if xr:
    ax.add_patch(plt.Rectangle(
        (xr[0], xr[1]), xr[2]-xr[0], xr[3]-xr[1],
        edgecolor='red', facecolor='red', alpha=0.2, linewidth=2
    ))
    ax.text(xr[0], max(xr[1]-8, 10), 'EXIT',
            color='red', fontsize=11, fontweight='bold')

if zp is not None and len(zp) == 4:
    ax.add_patch(plt.Polygon(
        zp, closed=True,
        facecolor='cyan', alpha=0.25, edgecolor='cyan', linewidth=2
    ))
    ax.text(zp[:,0].mean(), zp[:,1].mean(), 'ZONE',
            color='cyan', fontsize=13, fontweight='bold', ha='center', va='center')

missing = [k for k, v in roi_state.items() if v is None or v == []]
if missing:
    ax.set_title(f'⚠ Missing zones: {missing} — go back to 4b/4c/4d',
                 color='red', fontsize=12)
else:
    ax.set_title('✓ All zones set — if correct, proceed to Cell 5', fontsize=12)

plt.tight_layout()
plt.show()

# ========CELL 5===========

def frame_to_jpeg(frame_bgr, q=75):
    """Convert BGR frame to JPEG bytes for ipywidgets.Image display."""
    _, buf = cv2.imencode('.jpg', frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, q])
    return buf.tobytes()


def annotate(frame, persons_bboxes, person_trackers,
             entry_roi, exit_roi, crossing_zone, gband,
             active_auths, tracker_name, frame_idx, total_frames,
             fps_actual, total_auths, valid_crossings,
             tailgate_events, timeout_tailgating, people_in_zone):
    """Draw all overlays onto BGR frame and return it."""
    f = frame.copy()

    # ── Zone overlays ──────────────────────────────────────────
    cv2.rectangle(f, (entry_roi[0], entry_roi[1]),
                  (entry_roi[2], entry_roi[3]), (0,255,0), 2)
    cv2.putText(f, 'ENTRY', (entry_roi[0], max(entry_roi[1]-8, 12)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

    cv2.rectangle(f, (exit_roi[0], exit_roi[1]),
                  (exit_roi[2], exit_roi[3]), (255,0,0), 2)
    cv2.putText(f, 'EXIT', (exit_roi[0], max(exit_roi[1]-8, 12)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,0,0), 2)

    ov = f.copy()
    cv2.fillPoly(ov, [crossing_zone], (0,255,255))
    cv2.addWeighted(ov, 0.2, f, 0.8, 0, f)
    cv2.polylines(f, [crossing_zone], True, (0,255,255), 3)

    gx1, gy1, gx2, gy2 = gband
    cv2.rectangle(f, (gx1,gy1), (gx2,gy2), (0,200,255), 1)

    # ── Person boxes ───────────────────────────────────────────
    for tid, bbox in persons_bboxes.items():
        pt = person_trackers.get(tid)
        if pt is None: continue

        stab = 'OK' if pt.stable() else '?'

        if pt.used_auth:
            color, lbl = (0,255,0),   f'ID:{tid} {stab} AUTH'
        elif pt.has_crossed:
            color, lbl = (0,0,255),   f'ID:{tid} {stab} TAIL'
        elif pt.pending_auth_check:
            color, lbl = (0,165,255), f'ID:{tid} {stab} WAIT'
        elif pt.is_in_gate:
            color, lbl = (0,255,255), f'ID:{tid} {stab} IN'
        else:
            color, lbl = (255,165,0), f'ID:{tid} {stab}'

        cv2.rectangle(f, (bbox[0],bbox[1]), (bbox[2],bbox[3]), color, 2)
        lsz = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0]
        ty  = max(bbox[1]-4, lsz[1]+4)
        cv2.rectangle(f, (bbox[0], ty-lsz[1]-4), (bbox[0]+lsz[0]+2, ty+2), color, -1)
        cv2.putText(f, lbl, (bbox[0]+1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,0,0), 1)

        fx, fy = foot_point(bbox)
        cv2.circle(f, (fx, fy), 4, color, -1)

    # ── Active auth list (top-left) ────────────────────────────
    STATS_TOP = f.shape[0] - 100
    y = 30
    for auth in active_auths[:5]:
        if y + 28 >= STATS_TOP: break
        fps_safe = max(fps_actual, 1)
        s = (f'{auth.auth_id} ({auth.direction}) '
             f'ID:{auth.scanner_id} [{auth.age(frame_idx, fps_safe):.1f}s]')
        cv2.rectangle(f, (10,y), (520,y+24), (40,40,40), -1)
        cv2.putText(f, s, (14,y+17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0,255,0), 1)
        y += 27

    # ── Stats panel (bottom) ───────────────────────────────────
    sy = f.shape[0] - 95
    cv2.rectangle(f, (0,sy), (f.shape[1], f.shape[0]), (0,0,0), -1)
    lines = [
        f'Tracker:{tracker_name.upper()}  Frame:{frame_idx}/{total_frames}  FPS:{fps_actual:.1f}',
        f'Auths:{total_auths}  Valid:{valid_crossings}  Tailgate:{tailgate_events}  Timeout:{timeout_tailgating}',
        f'In gate:{people_in_zone}  Active auths:{len(active_auths)}',
    ]
    for i, s in enumerate(lines):
        cv2.putText(f, s, (10, sy+22+i*24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0,255,255), 1)

    return f

print('✓ Cell 5 — annotate() and frame_to_jpeg() defined')


# ===========CELL 6=======

def run_tracker(tracker_name, show_every_n=5):
    """
    Process the full video with the given tracker.

    Auth decision flow (retroactive window):
      1. Person's foot enters crossing zone → pending_auth_check = True
      2. Every subsequent frame while pending:
           - If scanner fired for this ID → VALID (immediate)
           - If another person's auth exists but not this person's → TAILGATE (immediate)  [FIX #3]
           - If AUTH_RETROACTIVE_FRAMES elapsed with no scanner → TAILGATE
      3. If person exits zone before decision:
           - If scanner fired during their time in zone → VALID
           - Otherwise → TAILGATE (caught on exit)

    FIXES applied vs original:
      FIX #1  Zone entry uses >= instead of == so detection gaps don't skip the check.
      FIX #2  AUTH_RETROACTIVE_FRAMES reduced 45 → 20 so fast tailgaters are caught
              before they exit the zone.
      FIX #3  Immediate tailgate flag when an unmatched auth exists in active_auths —
              this is the primary fix for the female-follows-male scenario.
      FIX #4  Stability check is skipped for persons already inside the gate so
              new tracks that appear mid-zone are still evaluated.
    """
    # ── Validate ROIs ─────────────────────────────────────────
    if roi_state['entry'] is None or roi_state['exit'] is None or len(roi_state['zone']) != 4:
        raise RuntimeError(
            f'ROIs not fully set:\n'
            f'  entry={roi_state["entry"]}\n'
            f'  exit={roi_state["exit"]}\n'
            f'  zone={roi_state["zone"]}\n'
            f'Go back to Cell 4 and draw all 3 zones.'
        )

    entry_roi     = roi_state['entry']
    exit_roi      = roi_state['exit']
    crossing_zone = np.array(roi_state['zone'], dtype=np.int32)
    gband         = gate_band(crossing_zone)

    # ── Init ──────────────────────────────────────────────────
    mot          = make_tracker(tracker_name)
    e_sc         = Scanner(entry_roi, 'ENTRY', crossing_zone=crossing_zone)
    x_sc         = Scanner(exit_roi,  'EXIT',  crossing_zone=crossing_zone)
    idm          = IDMerger()
    ptrackers    = {}
    active_auths = []
    auth_log     = []
    total_auths = valid_crossings = tailgate_events = timeout_tailgating = 0

    cap          = cv2.VideoCapture(VIDEO_PATH)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fi           = 0
    t0           = time.time()

    # ── Display widgets ───────────────────────────────────────
    img_w = widgets.Image(format='jpeg', width=780)
    lbl_w = widgets.Label(value=f'Starting {tracker_name.upper()}...')
    ipy_display(widgets.VBox([lbl_w, img_w]))
    pbar  = tqdm(total=total_frames, desc=tracker_name, leave=True)

    while True:
        ret, frame = cap.read()
        if not ret: break

        frame = resize_frame(frame)
        fi   += 1
        pbar.update(1)

        # ── Detection ──────────────────────────────────────────
        yd = run_yolo(frame)
        any_near = any(
            near_gate((int(d[0]),int(d[1]),int(d[2]),int(d[3])), gband)
            for d in yd
        )
        rd   = run_rfdetr(frame, gband) if any_near else np.empty((0,6), dtype=np.float32)
        dets = merge_dets(yd, rd)

        # ── Tracking ───────────────────────────────────────────
        tracks = mot.update(dets, frame)
        pb = {};  pf = {}
        for t in tracks:
            x1,y1,x2,y2,tid = int(t[0]),int(t[1]),int(t[2]),int(t[3]),int(t[4])
            if not filter_det(x1,y1,x2,y2): continue
            cid  = idm.resolve(tid)
            bbox = (x1,y1,x2,y2)
            pb[cid] = bbox
            pf[cid] = foot_point(bbox)
            if cid not in ptrackers:
                ptrackers[cid] = PersonTracker(cid)
            ptrackers[cid].update(bbox)

        idm.check(set(pf.keys()), pf, fi)
        for tid, foot in pf.items():
            idm.update(tid, foot, fi)

        # ── Scanner activations ────────────────────────────────
        for sc_obj, direction in [(e_sc,'ENTRY'), (x_sc,'EXIT')]:
            act = sc_obj.check(pf, pb, fi, active_auths=active_auths)
            if act:
                auth = Authorization(f'A{total_auths}', direction, fi, act)
                active_auths.append(auth)
                total_auths += 1

        # ── Gate crossing logic ────────────────────────────────
        piz = 0
        for tid in list(pb.keys()):
            pt = ptrackers.get(tid)
            if pt is None: continue

            sbbox   = pt.smoothed() or pb[tid]
            in_gate = bbox_in_polygon(sbbox, crossing_zone) >= GATE_OVERLAP_MIN

            # Track gate dwell frames
            if in_gate:
                piz += 1
                pt.pending_gate_frames += 1
            else:
                pt.pending_gate_frames = 0

            # FIX #4: Skip stability check for persons already in the gate.
            # New tracks appearing mid-zone must still be evaluated — not
            # silently ignored because they haven't accumulated MIN_STABLE_FRAMES.
            if not pt.stable() and not in_gate:
                continue

            # ── ZONE ENTRY: start retroactive auth window ──────
            # FIX #1: Use >= instead of == so a detection gap (e.g. frames
            # jump from 4→6) cannot permanently skip the entry trigger.
            if pt.pending_gate_frames >= ZONE_DWELL_MIN_FRAMES and not pt.is_in_gate and not pt.has_crossed:
                pt.is_in_gate         = True
                pt.first_seen         = fi
                pt.pending_auth_check = True

            # ── AUTH CHECK: runs every frame while pending ─────
            if pt.pending_auth_check and not pt.has_crossed:
                auth_found = False

                # Look for an auth created by this specific person
                for auth in active_auths:
                    if auth.active and not auth.used and auth.scanner_id == tid:
                        auth.used             = True
                        auth.active           = False
                        pt.used_auth          = True
                        pt.has_crossed        = True
                        pt.auth_id            = auth.auth_id
                        pt.pending_auth_check = False
                        valid_crossings      += 1
                        active_auths.remove(auth)
                        auth_log.append({
                            'frame': fi, 'id': tid,
                            'result': 'VALID', 'auth': auth.auth_id
                        })
                        auth_found = True
                        break

                if not auth_found:
                    # FIX #3: IMMEDIATE tailgate flag.
                    # If there are active auths in active_auths but NONE
                    # belong to this person, someone else scanned — this
                    # person is piggybacking. Flag immediately; do not wait
                    # for the retroactive window to expire.
                    # This is the primary fix for the female-follows-male case:
                    #   male scans → his auth is created → male crosses → his
                    #   auth is consumed. Female enters zone: active_auths is
                    #   now empty, so she falls through to the window check.
                    #   BUT if she enters while his auth is still active (he
                    #   hasn't crossed yet), we catch her here instantly.
                    unmatched_auths_exist = any(
                        a.active and not a.used and a.scanner_id != tid
                        for a in active_auths
                    )
                    if unmatched_auths_exist:
                        tailgate_events      += 1
                        pt.has_crossed        = True
                        pt.pending_auth_check = False
                        auth_log.append({
                            'frame': fi, 'id': tid,
                            'result': 'TAILGATE (immediate — unmatched auth)',
                            'auth': '--'
                        })
                        print(f'[TAILGATE IMMEDIATE] F{fi}: ID {tid} flagged — '
                              f'entered zone while another person\'s auth is active')
                    else:
                        # No auths at all — use the (now shorter) retroactive window.
                        # FIX #2: Window is 20 frames (~0.67s) instead of 45 (~1.5s).
                        frames_waiting = fi - (pt.first_seen or fi)
                        if frames_waiting >= AUTH_RETROACTIVE_FRAMES:
                            tailgate_events      += 1
                            pt.has_crossed        = True
                            pt.pending_auth_check = False
                            auth_log.append({
                                'frame': fi, 'id': tid,
                                'result': 'TAILGATE', 'auth': '--'
                            })

            # ── ZONE EXIT ──────────────────────────────────────
            elif not in_gate and pt.is_in_gate:
                pt.is_in_gate          = False
                pt.pending_gate_frames = 0
                pt.first_seen          = None

                if pt.pending_auth_check and not pt.has_crossed:
                    pt.pending_auth_check = False

                    auth_found = False
                    for auth in active_auths:
                        if auth.active and not auth.used and auth.scanner_id == tid:
                            auth.used      = True
                            auth.active    = False
                            pt.used_auth   = True
                            pt.has_crossed = True
                            pt.auth_id     = auth.auth_id
                            valid_crossings += 1
                            active_auths.remove(auth)
                            auth_log.append({
                                'frame': fi, 'id': tid,
                                'result': 'VALID (on exit)', 'auth': auth.auth_id
                            })
                            auth_found = True
                            break

                    if not auth_found:
                        tailgate_events += 1
                        pt.has_crossed   = True
                        auth_log.append({
                            'frame': fi, 'id': tid,
                            'result': 'TAILGATE (fast)', 'auth': '--'
                        })

        # ── Auth timeouts ──────────────────────────────────────
        for auth in list(active_auths):
            if auth.expired(fi):
                if not auth.used:
                    timeout_tailgating += 1
                active_auths.remove(auth)

        # ── Inline display every N frames ──────────────────────
        if fi % show_every_n == 0:
            fps_a = fi / max(time.time() - t0, 0.001)
            ann   = annotate(
                frame, pb, ptrackers,
                entry_roi, exit_roi, crossing_zone, gband,
                active_auths, tracker_name,
                fi, total_frames, fps_a,
                total_auths, valid_crossings,
                tailgate_events, timeout_tailgating, piz
            )
            img_w.value = frame_to_jpeg(ann)
            lbl_w.value = (
                f'{tracker_name.upper()} | Frame {fi}/{total_frames} | '
                f'FPS {fps_a:.1f} | Valid:{valid_crossings}  Tailgate:{tailgate_events}'
            )

    pbar.close()
    cap.release()
    elapsed = time.time() - t0

    result = {
        'tracker':            tracker_name,
        'fps':                round(fi / max(elapsed, 0.001), 1),
        'total_auths':        total_auths,
        'valid_crossings':    valid_crossings,
        'tailgate_events':    tailgate_events,
        'timeout_tailgating': timeout_tailgating,
        'id_merges':          len(idm.aliases),
    }

    print(f'\n✓ {tracker_name.upper()} done')
    print(f'  FPS:{result["fps"]}  Auths:{total_auths}  Valid:{valid_crossings}  '
          f'Tailgate:{tailgate_events}  Timeout:{timeout_tailgating}  '
          f'ID merges:{result["id_merges"]}')

    if auth_log:
        print('\nEvent log:')
        ipy_display(pd.DataFrame(auth_log))

    return result

print('✓ Cell 6 — run_tracker() defined')


# ======CELL 7==========

print('ROI check:')
print(f'  Entry : {roi_state["entry"]}')
print(f'  Exit  : {roi_state["exit"]}')
print(f'  Zone  : {roi_state["zone"]}')

missing = [k for k, v in roi_state.items() if v is None or v == []]
if missing:
    print(f'\n⚠ Missing: {missing} — go back to Cell 4 and draw these zones')
else:
    print('\n✓ All ROIs set — starting benchmark...\n')
    all_results = []

    for name in TRACKER_NAMES:
        print(f'\n{"━"*55}')
        print(f'  Running: {name.upper()}')
        print(f'{"━"*55}')
        try:
            r = run_tracker(name, show_every_n=5)
            all_results.append(r)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f'  ✗ {name} failed: {e}')

    if all_results:
        df = pd.DataFrame(all_results).set_index('tracker')
        df.index.name = 'Tracker'

        print('\n' + '='*55)
        print('  BENCHMARK RESULTS')
        print('='*55)
        ipy_display(
            df.style
            .highlight_max(subset=['fps', 'valid_crossings'], color='lightgreen')
            .highlight_min(subset=['tailgate_events','timeout_tailgating','id_merges'],
                           color='lightgreen')
            .format({'fps': '{:.1f}'})
        )

        df['score'] = df['fps']*0.3 - df['id_merges']*5 - df['timeout_tailgating']*2
        best = df['score'].idxmax()
        print(f'\n★ Recommended tracker: {best.upper()}')
    else:
        print('No results — all trackers failed')