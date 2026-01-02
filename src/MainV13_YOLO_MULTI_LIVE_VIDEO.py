"""
Author: Ryan Blumenhorst
Date: 12/8/25

Multi-View Pallet Tracker (YOLO-based, real-time)

Creates and maintains:

logs/
    csv/<camera>/pallet_log.csv
    metadata/<camera>/metadata.json
    metadata/<camera>/pallets/metadata_<CSV_ID>.json
output_videos/<camera>/Output_<camera>.mp4
models/best.pt

Fully supports:
- Live cameras
- Video files
- Per-camera CSV
- Per-camera JSON
- Per-pallet JSON
- Globally unique CSV IDs
- Exit logging guarantee
- Auto directory creation
"""

import cv2
import csv
import os
import math
import json
from datetime import datetime
from typing import List, Tuple, Dict
from collections import deque

import torch
from ultralytics import YOLO

# -----------------------------
# CONFIG
# -----------------------------
VIDEO_SOURCE = "sample_videos/Blob1.mp4"

YOLO_MODEL_PATH = "models/best.pt"

# Detection filtering
MIN_REL_WIDTH = 0.05
MIN_REL_HEIGHT = 0.10
ASPECT_MIN = 0.3
ASPECT_MAX = 3.5
YOLO_CONF_THRESH = 0.75

# Stuck thresholds
YELLOW_THRESHOLD = 5
ORANGE_THRESHOLD = 10
STUCK_SECONDS = 15
STUCK_DISTANCE_THRESHOLD = 10

# YOLO skipping (performance)
SKIP_FRAMES = 4

# Logging controls
MIN_LOG_SECONDS = 5
MIN_FRAMES_TO_CONFIRM = 3
MAX_DISAPPEAR_FRAMES = 7

# Mosaic settings
DISPLAY_W, DISPLAY_H = 640, 360

# Device selection
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", DEVICE)


# -----------------------------
# UTILS
# -----------------------------
def ensure_dir(path: str):
    """Create directory path if it doesn't exist."""
    if not path:
        return
    os.makedirs(path, exist_ok=True)


def write_per_pallet_json(out_dir: str, csv_id: str, payload: Dict):
    """Write metadata_<CSV_ID>.json into pallets folder."""
    ensure_dir(out_dir)
    fname = f"metadata_{csv_id}.json"
    tmp = os.path.join(out_dir, fname + ".tmp")
    out = os.path.join(out_dir, fname)
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    os.replace(tmp, out)


def load_next_local_id(csv_path: str) -> int:
    """Find the next local incremental ID (CameraName-#)."""
    if not os.path.exists(csv_path):
        return 1

    try:
        with open(csv_path, "r", encoding="utf-8") as fh:
            lines = fh.readlines()
            for line in reversed(lines):
                parts = line.strip().split(",")
                if parts:
                    csv_id = parts[0]
                    if "-" in csv_id:
                        suffix = csv_id.split("-")[-1]
                        if suffix.isdigit():
                            return int(suffix) + 1
    except:
        pass

    return 1


def init_csv_writer(csv_path: str):
    """Initialize per-camera CSV file and write header if needed."""
    ensure_dir(os.path.dirname(csv_path))

    write_header = not os.path.exists(csv_path)
    fh = open(csv_path, "a", newline="", encoding="utf-8")
    writer = csv.writer(fh)

    if write_header:
        writer.writerow([
            "CSV_ID",
            "Time_on_Line(s)",
            "Stuck",
            "First_Stuck_Time",
            "Last_Stuck_Time",
            "Stationary_Time(s)",
            "Max_Stationary_Time(s)",
            "Log_Timestamp",
            "Entry_Time",
            "Exit_Time",
            "Camera_Source",
            "Video_Filename",
        ])

    next_local_id = load_next_local_id(csv_path)
    return writer, next_local_id, fh


# -----------------------------
# TRACKED OBJECT
# -----------------------------
class TrackedObject:
    _next_internal_id = 1

    def __init__(self, box, frame_idx, camera_name: str, csv_id: str):
        self.internal_id = TrackedObject._next_internal_id
        TrackedObject._next_internal_id += 1

        self.csv_id = csv_id
        self.camera_name = camera_name
        self.bbox = list(box)

        cx = box[0] + box[2] / 2
        cy = box[1] + box[3] / 2
        self.centers = deque([(cx, cy)], maxlen=8)

        now = datetime.now()
        self.first_seen_time = now
        self.last_update_time = now
        self.total_time_on_line = 0.0
        self.stationary_time = 0.0
        self.max_stationary_time = 0.0

        self.was_stuck = False
        self.first_stuck_time = None
        self.last_stuck_time = None

        self.frames_seen = 0
        self.fragment_boxes = []
        self.miss_count = 0

        self.met_logging_req = False
        self.first_seen_frame = frame_idx

    def add_fragment(self, box):
        self.fragment_boxes.append(box)

    def predict_center(self):
        return self.centers[-1]

    def finalize_step(self, has_detection: bool):
        now = datetime.now()
        dt = (now - self.last_update_time).total_seconds()
        if dt < 0: dt = 0
        self.last_update_time = now

        if not has_detection:
            self.miss_count += 1
            return

        self.miss_count = 0

        xs = [b[0] for b in self.fragment_boxes]
        ys = [b[1] for b in self.fragment_boxes]
        x2s = [b[0] + b[2] for b in self.fragment_boxes]
        y2s = [b[1] + b[3] for b in self.fragment_boxes]

        x1 = min(xs)
        y1 = min(ys)
        x2 = max(x2s)
        y2 = max(y2s)
        self.bbox = [x1, y1, x2 - x1, y2 - y1]

        cx = x1 + (x2 - x1) / 2
        cy = y1 + (y2 - y1) / 2
        self.centers.append((cx, cy))

        dx = cx - self.centers[0][0]
        dy = cy - self.centers[0][1]
        movement = math.hypot(dx, dy)

        if movement < STUCK_DISTANCE_THRESHOLD:
            self.stationary_time += dt
        else:
            self.stationary_time = 0

        self.max_stationary_time = max(self.max_stationary_time, self.stationary_time)

        if self.stationary_time >= STUCK_SECONDS:
            if not self.was_stuck:
                self.was_stuck = True
                self.first_stuck_time = now
            self.last_stuck_time = now

        self.total_time_on_line += dt
        self.frames_seen += 1

        if (
            self.total_time_on_line >= MIN_LOG_SECONDS
            or self.frames_seen >= MIN_FRAMES_TO_CONFIRM
        ):
            self.met_logging_req = True

        self.fragment_boxes.clear()

    def is_disappeared(self):
        return self.miss_count > MAX_DISAPPEAR_FRAMES

    def color_state(self):
        t = self.stationary_time
        if t >= STUCK_SECONDS: return "red"
        if t >= ORANGE_THRESHOLD: return "orange"
        if t >= YELLOW_THRESHOLD: return "yellow"
        return "green"


# -----------------------------
# TRACKER
# -----------------------------
class Tracker:
    def __init__(self):
        self.objects: List[TrackedObject] = []

    def process_frame(self, detections, frame_idx, camera_name,
                      csv_writer, csv_state, master_list,
                      video_filename, per_pallet_dir):

        for obj in self.objects:
            obj.fragment_boxes.clear()

        if not detections:
            exited = []
            for obj in list(self.objects):
                obj.finalize_step(False)
                if obj.is_disappeared():
                    if obj.met_logging_req:
                        self._log_object(obj, csv_writer, master_list,
                                         video_filename, camera_name, per_pallet_dir)
                    exited.append(obj)
                    self.objects.remove(obj)
            return self.objects, exited

        det_centers = [(d[0]+d[2]/2, d[1]+d[3]/2) for d in detections]
        det_areas = [d[2]*d[3] for d in detections]
        assigned = [False] * len(detections)

        for di, det in enumerate(detections):
            cx_det, cy_det = det_centers[di]
            area_det = det_areas[di]

            best_obj = None
            best_score = -1

            for obj in self.objects:
                i = iou_xywh(det, obj.bbox)
                cx, cy = obj.predict_center()
                dist = math.hypot(cx_det - cx, cy_det - cy)
                area_obj = obj.bbox[2] * obj.bbox[3]
                area_ratio = min(area_det, area_obj) / max(area_det, area_obj)

                if dist > 200: continue
                if area_ratio < 0.4: continue

                dist_score = max(0, (200 - dist) / 200)
                score = 0.65 * i + 0.35 * dist_score

                if score > best_score:
                    best_score = score
                    best_obj = obj

            if best_obj:
                best_obj.add_fragment(det)
                assigned[di] = True

        for di, det in enumerate(detections):
            if not assigned[di]:
                local_id = csv_state["next_local_id"]
                csv_state["next_local_id"] += 1
                csv_id = f"{camera_name}-{local_id}"

                new_obj = TrackedObject(det, frame_idx, camera_name, csv_id)
                new_obj.add_fragment(det)
                self.objects.append(new_obj)

        exited = []
        for obj in list(self.objects):
            obj.finalize_step(len(obj.fragment_boxes) > 0)
            if obj.is_disappeared():
                if obj.met_logging_req:
                    self._log_object(obj, csv_writer, master_list,
                                     video_filename, camera_name, per_pallet_dir)
                exited.append(obj)
                self.objects.remove(obj)

        return self.objects, exited

    @staticmethod
    def _log_object(obj, csv_writer, master_list, video_filename,
                    camera_name, per_pallet_dir):

        timestamp = datetime.now().isoformat()

        row = [
            obj.csv_id,
            round(obj.total_time_on_line, 2),
            obj.was_stuck,
            obj.first_stuck_time.isoformat() if obj.first_stuck_time else None,
            obj.last_stuck_time.isoformat() if obj.last_stuck_time else None,
            round(obj.stationary_time, 2),
            round(obj.max_stationary_time, 2),
            timestamp,
            obj.first_seen_time.isoformat(),
            timestamp,
            camera_name,
            video_filename,
        ]

        csv_writer.writerow(row)

        entry = {
            "CSV_ID": obj.csv_id,
            "Time_on_Line(s)": round(obj.total_time_on_line, 2),
            "Stuck": obj.was_stuck,
            "First_Stuck_Time": obj.first_stuck_time.isoformat() if obj.first_stuck_time else None,
            "Last_Stuck_Time": obj.last_stuck_time.isoformat() if obj.last_stuck_time else None,
            "Stationary_Time(s)": round(obj.stationary_time, 2),
            "Max_Stationary_Time(s)": round(obj.max_stationary_time, 2),
            "Entry_Time": obj.first_seen_time.isoformat(),
            "Exit_Time": timestamp,
            "Camera_Source": camera_name,
            "Video_Filename": video_filename,
        }

        master_list.append(entry)
        write_per_pallet_json(per_pallet_dir, obj.csv_id, entry)


# -----------------------------
# DRAWING
# -----------------------------
def iou_xywh(A, B):
    ax, ay, aw, ah = A
    bx, by, bw, bh = B

    xA = max(ax, bx)
    yA = max(ay, by)
    xB = min(ax+aw, bx+bw)
    yB = min(ay+ah, by+bh)

    interW = max(0, xB - xA)
    interH = max(0, yB - yA)
    inter = interW * interH
    if inter <= 0: return 0

    union = aw*ah + bw*bh - inter
    return inter / (union + 1e-9)


def draw_tracked_objects(frame, tracker, camera_name):
    out = frame.copy()

    for obj in tracker.objects:
        if obj.frames_seen < MIN_FRAMES_TO_CONFIRM:
            continue

        x, y, w, h = map(int, obj.bbox)
        color = {
            "green": (0,255,0),
            "yellow": (0,255,255),
            "orange": (0,165,255),
            "red": (0,0,255)
        }[obj.color_state()]

        label = f"{obj.csv_id} | {obj.total_time_on_line:.1f}s"
        if obj.stationary_time >= STUCK_SECONDS:
            label += " STUCK"

        cv2.rectangle(out, (x,y),(x+w,y+h), color, 2)
        cv2.putText(out, label, (x, max(15,y-5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    return out


# -----------------------------
# MAIN RUN FUNCTION
# -----------------------------
def run(video_source=VIDEO_SOURCE, camera_name="Camera_1", return_frames=False):

    # Build full paths
    csv_path = f"logs/csv/{camera_name}/pallet_log.csv"
    master_path = f"logs/metadata/{camera_name}/metadata.json"
    per_pallet_dir = f"logs/metadata/{camera_name}/pallets"
    output_path = f"output_videos/{camera_name}/Output_{camera_name}.mp4"

    ensure_dir(os.path.dirname(csv_path))
    ensure_dir(os.path.dirname(master_path))
    ensure_dir(per_pallet_dir)
    ensure_dir(os.path.dirname(output_path))

    csv_writer, next_local_id, csv_fh = init_csv_writer(csv_path)
    csv_state = {"next_local_id": next_local_id}

    if os.path.exists(master_path):
        try:
            with open(master_path, "r", encoding="utf-8") as f:
                master_list = json.load(f)
            if not isinstance(master_list, list):
                master_list = []
        except:
            master_list = []
    else:
        master_list = []

    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {video_source}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps < 3 or fps > 120:
        fps = 30.0

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video_writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    model = YOLO(YOLO_MODEL_PATH)
    model.to(DEVICE)

    tracker = Tracker()
    frame_idx = 0

    if isinstance(video_source, int):
        video_filename = f"camera_{video_source}"
    else:
        video_filename = os.path.basename(str(video_source))

    print(f"[{camera_name}] Started…")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1

            # If not YOLO frame, draw existing tracks only
            if frame_idx % SKIP_FRAMES != 0:
                disp = draw_tracked_objects(frame, tracker, camera_name)
                video_writer.write(disp)
                if return_frames:
                    yield cv2.resize(disp, (DISPLAY_W, DISPLAY_H))
                else:
                    cv2.imshow(camera_name, disp)
                    if cv2.waitKey(1) & 0xFF == 27:
                        break
                continue

            # YOLO inference
            yres = model(frame, conf=YOLO_CONF_THRESH, imgsz=480, device=DEVICE)[0]

            boxes = []
            fh, fw = frame.shape[:2]

            for det in yres.boxes:
                conf = float(det.conf[0])
                if conf < YOLO_CONF_THRESH:
                    continue

                x1, y1, x2, y2 = det.xyxy[0].tolist()
                x = int(x1)
                y = int(y1)
                w = int(x2 - x1)
                h = int(y2 - y1)

                if w < fw * MIN_REL_WIDTH or h < fh * MIN_REL_HEIGHT:
                    continue

                aspect = w / float(h)
                if not (ASPECT_MIN <= aspect <= ASPECT_MAX):
                    continue

                boxes.append((x, y, w, h))

            tracker.process_frame(
                boxes, frame_idx, camera_name,
                csv_writer, csv_state, master_list,
                video_filename, per_pallet_dir
            )

            disp = draw_tracked_objects(frame, tracker, camera_name)
            video_writer.write(disp)

            if return_frames:
                yield cv2.resize(disp, (DISPLAY_W, DISPLAY_H))
            else:
                cv2.imshow(camera_name, disp)
                if cv2.waitKey(1) & 0xFF == 27:
                    break

    finally:
        print(f"[{camera_name}] Finalizing…")

        for obj in tracker.objects:
            if obj.met_logging_req:
                Tracker._log_object(
                    obj, csv_writer, master_list,
                    video_filename, camera_name, per_pallet_dir
                )

        with open(master_path, "w", encoding="utf-8") as f:
            json.dump(master_list, f, indent=2)

        csv_fh.close()
        cap.release()
        video_writer.release()

        if not return_frames:
            cv2.destroyAllWindows()

        print(f"[{camera_name}] DONE.")
        print(f"CSV → {csv_path}")
        print(f"JSON → {master_path}")
        print(f"Pallet JSONs → {per_pallet_dir}")
        print(f"Output video → {output_path}")


if __name__ == "__main__":
    run(VIDEO_SOURCE, camera_name="Camera_1")
