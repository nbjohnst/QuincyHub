import cv2
import numpy as np
import csv
import os
import math
import json
from datetime import datetime
from typing import List, Tuple, Dict

# -----------------------------
# CONFIG
# -----------------------------
CAMERA_SOURCE = 1 # CHANGE THIS FOR EACH CAMERA
VIDEO_SOURCE = "Sample_Videos/Blob3.mp4"  # or 0 for webcam, or RTSP URL
OUT_FILE = "Output_Videos/Output_With_Mask.mp4"

CSV_FILE = "pallet_log.csv"              # CSV log
MASTER_JSON = "metadata.json"            # master metadata file (you chose option 1)
PER_PALLET_DIR = "metadata_per_pallet"   # directory for per-pallet files (metadata_<CSV_ID>.json)

# Detection / morphology defaults
MIN_AREA = 8000
MIN_MERGED_AREA = 15000
MIN_FRAMES_TO_CONFIRM = 3

# Stuck detection
STUCK_SECONDS = 5
STUCK_DISTANCE_THRESHOLD = 5

# Merge heuristics
BASE_MERGE_IOU = 0.20
BASE_TOUCH_THRESHOLD = 120
ASPECT_RATIO_MIN = 0.4
ASPECT_RATIO_MAX = 6.0
MAX_DISAPPEAR_FRAMES = 7

# Mask cleanup
BLUR_KERNEL = 9
MORPH_KERNEL = 11
FIRST_FEW_FRAMES_IGNORE = 10
BASE_HORIZ_DILATE = (50, 3)

# Frame skipping
SKIP_FRAMES = 4  # process every Nth frame

# Minimum seconds on line to be eligible for logging
MIN_LOG_SECONDS = 5

# -----------------------------
# GLOBALS / TRACKER STATE
# -----------------------------
objects: Dict[int, Dict] = {}   # tracked objects (internal IDs)
next_id = 0
logged_ids = set()              # internal object ids logged this run
metadata_entries: List[Dict] = []  # new master entries collected this run

# -----------------------------
# CSV helpers
# -----------------------------
def load_next_csv_id(csv_path: str) -> int:
    """Return next CSV_ID to use (last numeric first column + 1), or 0 if none."""
    if not os.path.exists(csv_path):
        return 0
    try:
        with open(csv_path, "r", newline="") as fh:
            lines = fh.readlines()
            # find last non-empty line
            for line in reversed(lines):
                line = line.strip()
                if not line:
                    continue
                parts = line.split(",")
                first = parts[0].strip()
                if first.isdigit():
                    return int(first) + 1
    except Exception:
        pass
    return 0

def init_csv_writer(csv_path: str) -> Tuple[csv.writer, int, any]:
    """Open CSV for append, ensure header exists, return (writer, next_csv_id, filehandle)."""
    write_header = not os.path.exists(csv_path)
    fh = open(csv_path, mode="a", newline="")
    writer = csv.writer(fh)
    if write_header:
        writer.writerow([
            "CSV_ID", "Time_on_Line(s)", "Stuck", "Timestamp",
            "Entry_Time", "Exit_Time", "Camera_Source"
        ])
    next_id_local = load_next_csv_id(csv_path)
    return writer, next_id_local, fh

# -----------------------------
# JSON helpers
# -----------------------------
def ensure_dir(path: str):
    if not path:
        return
    os.makedirs(path, exist_ok=True)

def load_master_json(path: str) -> List[Dict]:
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
            if isinstance(data, list):
                return data
    except Exception:
        pass
    return []

def write_master_json_atomic(path: str, entries: List[Dict]):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(entries, fh, indent=2, ensure_ascii=False)
    os.replace(tmp, path)

def write_per_pallet_json(out_dir: str, csv_id: int, payload: Dict):
    ensure_dir(out_dir)
    fname = f"metadata_{csv_id:06d}.json"
    tmp = os.path.join(out_dir, fname + ".tmp")
    out = os.path.join(out_dir, fname)
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    os.replace(tmp, out)

# -----------------------------
# Geometry utils
# -----------------------------
def iou(boxA: Tuple[int,int,int,int], boxB: Tuple[int,int,int,int]) -> float:
    ax, ay, aw, ah = boxA
    bx, by, bw, bh = boxB
    xA = max(ax, bx); yA = max(ay, by)
    xB = min(ax+aw, bx+bw); yB = min(ay+ah, by+bh)
    interW = max(0, xB - xA); interH = max(0, yB - yA)
    interArea = interW * interH
    if interArea == 0:
        return 0.0
    return interArea / float(aw*ah + bw*bh - interArea)

def is_touching_horizontal(boxA: Tuple[int,int,int,int], boxB: Tuple[int,int,int,int], threshold: int) -> bool:
    ax, ay, aw, ah = boxA
    bx, by, bw, bh = boxB
    ax2 = ax + aw; bx2 = bx + bw
    horizontal_touch = not (ax2 + threshold < bx or ax - threshold > bx2)
    vertical_overlap = (ay < by + bh and ay + ah > by)
    return horizontal_touch and vertical_overlap

def merge_frame_boxes(boxes: List[Tuple[int,int,int,int]], merge_iou: float, touch_threshold: int, min_merged_area: int) -> List[Tuple[int,int,int,int]]:
    boxes = boxes.copy()
    merged = []
    while boxes:
        base = boxes.pop(0)
        x1, y1, w1, h1 = base
        x2, y2 = x1 + w1, y1 + h1
        to_merge = []
        for i, other in enumerate(boxes):
            if iou(base, other) > merge_iou or is_touching_horizontal(base, other, touch_threshold):
                ox, oy, ow, oh = other
                x1 = min(x1, ox); y1 = min(y1, oy)
                x2 = max(x2, ox + ow); y2 = max(y2, oy + oh)
                to_merge.append(i)
        for idx in sorted(to_merge, reverse=True):
            boxes.pop(idx)
        area = (x2 - x1) * (y2 - y1)
        if area >= min_merged_area:
            merged.append((x1, y1, x2 - x1, y2 - y1))
    return merged

# -----------------------------
# Mask builder
# -----------------------------
def build_enhanced_mask(frame: np.ndarray, view_mode: str, backSub, horiz_kernel: Tuple[int,int]) -> np.ndarray:
    fgmask = backSub.apply(frame)
    fgmask[fgmask == 127] = 0
    if view_mode == "VERTICAL":
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5,5), 0)
        edges = cv2.Canny(gray, 40, 120)
        enhanced = cv2.bitwise_or(fgmask, edges)
    else:
        enhanced = fgmask
    enhanced = cv2.GaussianBlur(enhanced, (BLUR_KERNEL, BLUR_KERNEL), 0)
    _, enhanced = cv2.threshold(enhanced, 200, 255, cv2.THRESH_BINARY)
    horizontal = cv2.getStructuringElement(cv2.MORPH_RECT, horiz_kernel)
    enhanced = cv2.dilate(enhanced, horizontal, iterations=1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (MORPH_KERNEL, MORPH_KERNEL))
    enhanced = cv2.morphologyEx(enhanced, cv2.MORPH_CLOSE, kernel)
    enhanced = cv2.morphologyEx(enhanced, cv2.MORPH_OPEN, kernel)
    enhanced = cv2.medianBlur(enhanced, 5)
    return enhanced

# -----------------------------
# Core per-frame processing & logging
# -----------------------------
def process_detections(detections: List[Tuple[int,int,int,int]],
                       merge_iou: float,
                       touch_threshold: int,
                       stuck_frames_threshold: int,
                       fps: float,
                       min_merged_area: int,
                       video_filename: str,
                       csv_writer: csv.writer,
                       csv_state: Dict,
                       master_list: List[Dict]):
    """
    detections -> merged -> match/create objects -> update timers -> log when disappears
    csv_state: {"next_csv_id": int}
    master_list: in-memory master metadata list (will be written to MASTER_JSON at end)
    """
    global objects, next_id, logged_ids

    # 1) prefilter
    filtered = []
    for (x,y,w,h) in detections:
        if w == 0 or h == 0:
            continue
        aspect = w / float(h)
        if aspect > 6.0 or aspect < 0.15:
            continue
        if h < 25:
            continue
        if w * h < 2000:
            continue
        filtered.append((x,y,w,h))
    detections = filtered

    # 2) merge
    merged_boxes = merge_frame_boxes(detections, merge_iou, touch_threshold, min_merged_area)
    matched_this_frame = set()

    # 3) match/create
    for det in merged_boxes:
        x,y,w,h = det
        cx, cy = x + w/2.0, y + h/2.0

        # IoU best
        best_id = None; best_score = 0.0
        for obj_id, data in objects.items():
            score = iou(det, data["bbox"])
            if score > best_score:
                best_score = score; best_id = obj_id

        matched = False
        if best_id is not None and (best_score > merge_iou or is_touching_horizontal(det, objects[best_id]["bbox"], touch_threshold)):
            data = objects[best_id]
            movement = math.hypot(cx - data["cx"], cy - data["cy"])
            # advance time by SKIP_FRAMES/fps to account for skipped frames
            data["bbox"] = det
            data["cx"] = cx; data["cy"] = cy
            data["miss"] = 0
            data["time_on_line"] += SKIP_FRAMES / fps
            data["frames_seen"] += 1
            if movement < STUCK_DISTANCE_THRESHOLD:
                data["stuck_counter"] += 1
            else:
                data["stuck_counter"] = 0
            matched = True
            matched_this_frame.add(best_id)

        # fallback: horizontal proximity match
        if not matched:
            closest_id = None; min_dx = touch_threshold
            for obj_id, data in objects.items():
                dx = abs(cx - data["cx"])
                if dx < min_dx:
                    min_dx = dx; closest_id = obj_id
            if closest_id is not None:
                data = objects[closest_id]
                movement = math.hypot(cx - data["cx"], cy - data["cy"])
                data["bbox"] = det
                data["cx"] = cx; data["cy"] = cy
                data["miss"] = 0
                data["time_on_line"] += SKIP_FRAMES / fps
                data["frames_seen"] += 1
                if movement < STUCK_DISTANCE_THRESHOLD:
                    data["stuck_counter"] += 1
                else:
                    data["stuck_counter"] = 0
                matched = True
                matched_this_frame.add(closest_id)

        if not matched:
            # new object
            objects[next_id] = {
                "bbox": det,
                "cx": cx, "cy": cy,
                "miss": 0,
                "stuck_counter": 0,
                "time_on_line": SKIP_FRAMES / fps,
                "frames_seen": 1,
                "entry_time": datetime.now().isoformat()
            }
            matched_this_frame.add(next_id)
            next_id += 1

    # 4) increment misses
    for obj_id, data in list(objects.items()):
        if obj_id not in matched_this_frame:
            data["miss"] += 1

    # 5) remove disappeared and log
    to_delete = []
    for obj_id, data in list(objects.items()):
        if data["miss"] > MAX_DISAPPEAR_FRAMES:
            # eligible?
            if (data["time_on_line"] >= MIN_LOG_SECONDS and
                data["frames_seen"] >= MIN_FRAMES_TO_CONFIRM and
                obj_id not in logged_ids):

                timestamp = datetime.now().isoformat()
                csv_id = csv_state["next_csv_id"]

                # Write CSV row
                csv_writer.writerow([
                    csv_id,
                    round(data["time_on_line"], 1),
                    bool(data["stuck_counter"] >= stuck_frames_threshold),
                    timestamp,
                    data.get("entry_time"),
                    timestamp,  # exit time
                    video_filename
                ])

                # Master list entry (normalized)
                master_entry = {
                    "ID": csv_id,
                    "Time_on_Line(s)": round(data["time_on_line"], 1),
                    "Stuck": bool(data["stuck_counter"] >= stuck_frames_threshold),
                    "Timestamp": timestamp,
                    "Entry_Time": data.get("entry_time"),
                    "Exit_Time": timestamp,
                    "Camera_Source": f"Camera_ {CAMERA_SOURCE}",
                }
                master_list.append(master_entry)

                # Per-pallet JSON: old-style (individual)
                per_payload = {
                    "ID": csv_id,
                    "Time_on_Line": round(data["time_on_line"], 1),
                    "Stuck": bool(data["stuck_counter"] >= stuck_frames_threshold),
                    "Entry_Time": data.get("entry_time"),
                    "Exit_Time": timestamp,
                    "Camera_Source": f"Camera_ {CAMERA_SOURCE}",
                }
                write_per_pallet_json(PER_PALLET_DIR, csv_id, per_payload)

                logged_ids.add(obj_id)
                csv_state["next_csv_id"] = csv_id + 1

            to_delete.append(obj_id)

    for rid in to_delete:
        del objects[rid]

# -----------------------------
# Main runner
# -----------------------------
def run(video_source=VIDEO_SOURCE):
    # CSV init
    csv_writer, next_csv_id, csv_fh = init_csv_writer(CSV_FILE)
    csv_state = {"next_csv_id": next_csv_id}

    # load existing master json (so we can append without losing previous)
    existing_master = load_master_json(MASTER_JSON)
    master_list = existing_master[:]  # we'll append new entries to this

    ensure_dir(PER_PALLET_DIR)

    # Open capture (file, webcam index, or stream)
    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video source: {video_source}")

    # determine filename/label for metadata
    if isinstance(video_source, int):
        video_filename = f"camera_{video_source}"
    else:
        video_filename = os.path.basename(str(video_source)) or "unknown_source"

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps:  # handle None/NaN/0
        fps = 30.0
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
    frame_delay = int(1000 / fps)

    out_width, out_height = frame_width * 2, frame_height
    ensure_dir(os.path.dirname(OUT_FILE) or ".")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(OUT_FILE, fourcc, fps, (out_width, out_height))

    backSub = cv2.createBackgroundSubtractorKNN(history=1000, dist2Threshold=1500, detectShadows=True)

    frame_count = 0
    print("Processing... press ESC to stop")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                # end of stream/file
                break
            frame_count += 1
            h, w = frame.shape[:2]

            # auto-detect view
            view_mode = "VERTICAL" if (h > w * 1.2) else "HORIZONTAL"

            if view_mode == "VERTICAL":
                merge_iou = 0.05
                touch_thresh = int(BASE_TOUCH_THRESHOLD * 1.5)
                horiz_kernel = (80, 3)
                min_merged_area = max(MIN_MERGED_AREA // 2, 8000)
            else:
                merge_iou = BASE_MERGE_IOU
                touch_thresh = BASE_TOUCH_THRESHOLD
                horiz_kernel = BASE_HORIZ_DILATE
                min_merged_area = MIN_MERGED_AREA

            # build mask
            enhanced = build_enhanced_mask(frame, view_mode, backSub, horiz_kernel)

            # warmup frames
            if frame_count < FIRST_FEW_FRAMES_IGNORE:
                mask_color = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
                combined = np.hstack((frame, mask_color))
                out.write(combined)
                cv2.imshow("Frame+Mask", combined)
                if cv2.waitKey(frame_delay) & 0xFF == 27:
                    break
                continue

            # skip frames for detection to speed up
            if frame_count % SKIP_FRAMES != 0:
                # draw and display current tracked boxes (no detection update)
                display = frame.copy()
                for obj_id, data in objects.items():
                    if data.get("frames_seen", 0) < MIN_FRAMES_TO_CONFIRM:
                        continue
                    x, y, w2, h2 = map(int, data["bbox"])
                    color = (0, 255, 0)
                    label = f"ID {obj_id} | {data['time_on_line']:.1f}s"
                    if data["stuck_counter"] >= int(STUCK_SECONDS * fps):
                        color = (0, 0, 255)
                        label += " STUCK!"
                    cv2.rectangle(display, (x, y), (x + w2, y + h2), color, 2)
                    cv2.putText(display, label, (x, max(12, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                mask_color = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
                combined = np.hstack((display, mask_color))
                out.write(combined)
                cv2.imshow("Frame+Mask", combined)
                if cv2.waitKey(1) & 0xFF == 27:
                    break
                continue

            # find contours & boxes
            contours, _ = cv2.findContours(enhanced, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            boxes: List[Tuple[int,int,int,int]] = []
            for cnt in contours:
                x, y, w2, h2 = cv2.boundingRect(cnt)
                area = w2 * h2
                aspect = w2 / float(max(h2, 1))
                if area < MIN_AREA: continue
                if aspect < ASPECT_RATIO_MIN or aspect > ASPECT_RATIO_MAX: continue
                boxes.append((x, y, w2, h2))

            # process detections (this may write CSV + JSON for disappeared objects)
            process_detections(
                boxes,
                merge_iou,
                touch_thresh,
                int(STUCK_SECONDS * fps),
                fps,
                min_merged_area,
                video_filename,
                csv_writer,
                csv_state,
                master_list
            )

            # draw
            display = frame.copy()
            for obj_id, data in objects.items():
                if data.get("frames_seen", 0) < MIN_FRAMES_TO_CONFIRM:
                    continue
                x, y, w2, h2 = map(int, data["bbox"])
                color = (0, 255, 0)
                label = f"ID {obj_id} | {data['time_on_line']:.1f}s"
                if data["stuck_counter"] >= int(STUCK_SECONDS * fps):
                    color = (0, 0, 255)
                    label += " STUCK!"
                cv2.rectangle(display, (x, y), (x + w2, y + h2), color, 2)
                cv2.putText(display, label, (x, max(12, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            cv2.putText(display, f"VIEW: {view_mode}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)
            cv2.putText(display, f"FPS: {fps:.1f}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)

            mask_color = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
            combined = np.hstack((display, mask_color))
            out.write(combined)
            cv2.imshow("Frame+Mask", combined)

            if cv2.waitKey(1) & 0xFF == 27:
                break

    finally:
        # Force-log remaining tracked objects at end / quit
        timestamp = datetime.now().isoformat()
        # load csv_state from local scope created earlier
        try:
            csv_state  # if not defined earlier, NameError
        except NameError:
            # fallback - open writer and find next id (very unlikely)
            _, next_csv_id, _ = init_csv_writer(CSV_FILE)
            csv_state = {"next_csv_id": next_csv_id}

        for obj_id, data in list(objects.items()):
            if data.get("frames_seen", 0) >= MIN_FRAMES_TO_CONFIRM and obj_id not in logged_ids and data["time_on_line"] >= MIN_LOG_SECONDS:
                csv_id = csv_state["next_csv_id"]

                csv_writer.writerow([
                    csv_id,
                    round(data["time_on_line"], 1),
                    bool(data["stuck_counter"] >= int(STUCK_SECONDS * fps)),
                    timestamp,
                    data.get("entry_time"),
                    timestamp,
                    CAMERA_SOURCE
                ])

                # master entry
                master_entry = {
                    "ID": csv_id,
                    "Time_on_Line(s)": round(data["time_on_line"], 1),
                    "Stuck": bool(data["stuck_counter"] >= int(STUCK_SECONDS * fps)),
                    "Timestamp": timestamp,
                    "Entry_Time": data.get("entry_time"),
                    "Exit_Time": timestamp,
                    "Camera_Source": f"Camera_ {CAMERA_SOURCE}",
                }
                master_list.append(master_entry)

                # per-pallet file
                per_payload = {
                    "ID": csv_id,
                    "Time_on_Line": round(data["time_on_line"], 1),
                    "Stuck": bool(data["stuck_counter"] >= int(STUCK_SECONDS * fps)),
                    "Entry_Time": data.get("entry_time"),
                    "Exit_Time": timestamp,
                    "Camera_Source": f"Camera_ {CAMERA_SOURCE}",
                }
                write_per_pallet_json(PER_PALLET_DIR, csv_id, per_payload)

                logged_ids.add(obj_id)
                csv_state["next_csv_id"] = csv_id + 1

        # write master JSON (merge with existing earlier)
        try:
            write_master_json_atomic(MASTER_JSON, master_list)
        except Exception as e:
            print("Failed to write master metadata:", e)

        # cleanup
        try:
            cap.release()
        except:
            pass
        try:
            out.release()
        except:
            pass
        try:
            csv_fh.close()
        except:
            pass
        cv2.destroyAllWindows()
        print("Done.")
        print("CSV saved to:", CSV_FILE)
        print("Master JSON saved to:", MASTER_JSON)
        print("Per-pallet JSON saved to dir:", PER_PALLET_DIR)
        print("Next CSV_ID will be:", csv_state.get("next_csv_id"))

# -----------------------------
# ENTRY POINT
# -----------------------------
if __name__ == "__main__":
    run(VIDEO_SOURCE)

