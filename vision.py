from ultralytics import YOLO
import os
import re
import shutil
from pathlib import Path
from ruamel.yaml import YAML
import cv2
import numpy as np
from datetime import date,datetime,time,timedelta
from collections import Counter
import math
import logging

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)
 
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
 

def detect_segment(frame):
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    model = YOLO(os.path.join(BASE_DIR, "runs", "segment", "detect", "weights", "best.pt"))
    results = model.predict(frame)
    detections_data = []
    for r in results:
        if r.masks is not None and len(r.masks) > 0:
            im_bgr = r.plot(masks=True, boxes=False) 
            n_detections = len(r.boxes) if r.boxes is not None else 0
            classes = [model.names[int(c)] for c in r.boxes.cls] if r.boxes is not None else []
            class_counts = Counter(classes)
            mask_coords = r.masks.xy
            for idx, contour in enumerate(mask_coords): 
                if len(contour) == 0: 
                    continue 
                # Convert contour points to standard OpenCV integer format 
                contour_np = np.array(contour, dtype=np.int32).reshape((-1, 1, 2)) 
                # Fit a minimum area rectangle around the mask polygon 
                # rect format: ((center_x, center_y), (width, height), angle_degrees) 
                rect = cv2.minAreaRect(contour_np) 
                (cx, cy), (w, h), angle = rect # Get the class name for this specific mask index 
                class_name = classes[idx] if idx < len(classes) else "unknown" 
                detections_data.append({ "class": class_name, "x": cx, "y": cy, "angle_rad": math.radians(angle), "box_width": w, "box_height": h })
            return im_bgr, n_detections,classes,class_counts, detections_data
    return frame, 0, [], [], []

def detect_object_orient(frame):
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    model = YOLO(os.path.join(BASE_DIR, "runs", "obb", "orient", "weights", "best.pt"))
    results = model.predict(frame)
    for r in results:
        if r.obb is not None and len(r.obb) > 0:
            im_bgr = r.plot()
            n_detections = len(r.obb) if r.obb is not None else 0
            classes = [model.names[int(c)] for c in r.obb.cls] if r.obb is not None else []
            class_counts = Counter(classes)
            detections_data = []
            class_ids = r.obb.cls.cpu().tolist()
            xywhr_tensor = r.obb.xywhr.cpu().tolist()
            for cls_id, features in zip(class_ids, xywhr_tensor):
                    class_name = model.names[int(cls_id)]
                    x_center = features[0]
                    y_center = features[1]
                    w = features[2]
                    h = features[3]
                    angle_rad = features[4] if w > h else features[4] - (math.pi / 2)
                    angle_deg = math.degrees(angle_rad)
                    detections_data.append({
                        "class": class_name,
                        "x": x_center,
                        "y": y_center,
                        "angle_rad": angle_rad
                    })
            return im_bgr, n_detections,classes,class_counts,detections_data
    return frame, 0, [], [], []

def save_detections(segment_data,orient_data,frame):
    filepath = "Postion_"+str(frame)+".txt"
    with open(filepath, "w") as f:
        # Write Segmentation Results
        f.write("=== SEGMENTATION DETECTION RESULTS ===\n")
        if not segment_data:
            f.write("No segmentations detected.\n")
        for i, det in enumerate(segment_data, 1):
            f.write(f"[{i}] Class: {det['class']}\n")
            f.write(f"    Center (X, Y): ({det['x']}, {det['y']})\n")
            f.write(f"    Orientation Angle: {det['angle_rad']}\n")
            f.write(f"    Dimensions (W x H): {det['box_width']} x {det['box_height']}\n\n")
           
        f.write("-" * 40 + "\n\n")
       
        # Write OBB Orient Results
        f.write("=== ORIENTED BOUNDING BOX (OBB) RESULTS ===\n")
        if not orient_data:
            f.write("No OBB objects detected.\n")
        for i, det in enumerate(orient_data, 1):
            f.write(f"[{i}] Class: {det['class']}\n")
            f.write(f"    Center (X, Y): ({det['x']:.2f}, {det['y']:.2f})\n")
            f.write(f"    Orientation Angle (Rad): {det['angle_rad']:.4f}\n\n")

    print(f"Successfully saved data to {filepath}")

def generate_frame(window_name,frame_count,display,n_detections,classes):
    if frame_count % 2 ==0:
        pframe = str(frame_count // 2)
    else:
        pframe = str(frame_count // 2) + ".5"
    current_time = datetime.now().strftime("%H:%M:%S")
    cv2.putText(display, f"Time[{current_time}] Frame[{pframe}]", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    if n_detections > 0:
        cv2.putText(display, f"Detections[{n_detections}]", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        lines = ["Classes"] + [f"{cls}: {count}" for cls, count in classes.items()]
        for i, line in enumerate(lines):
            cv2.putText(display, line, (10, 90 + i * 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    else:
        cv2.putText(display, f"No Detections", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
    cv2.imshow(window_name, display)    
    return display

def get_capture(frame) -> None:          # accepts a frame directly
    # cv2.destroyAllWindows()            # remove — caller manages windows
    # cap = cv2.VideoCapture(...)        # remove — caller owns the camera
    # ret, frame = cap.read()           # remove
    # if not ret: return                # remove
    result_seg, n_detections_seg, classes_seg, class_counts_seg, detect_seg = detect_segment(frame)
    result_obb, n_detections_obb, classes_obb, class_counts_obb, detect_obb = detect_object_orient(frame)
    display_seg = result_seg.copy()
    display_obb = result_obb.copy()
    if n_detections_obb > 0 and n_detections_seg > 0:
        merged = merge_detections(detect_seg, detect_obb)
        if merged:
            return 2, merged
        return 1, None
    else:
        return 0, None

def get_first_capture(merged):
    return merged[0]["x"], merged[0]["y"], merged[0]["angle_rad"]

def get_first_pick_and_place(frame, pick_class: str, place_class: str):
    """
    Runs both segmentation and OBB pipelines, merges them, 
    and verifies if both the pick target and place target are present.
    """
    status, merged = get_capture(frame)
    if status != 2 or not merged:
        return 0, None
        
    pick_target = None
    place_target = None
    
    for item in merged:
        if item["class"] == pick_class and not pick_target:
            pick_target = item
        elif item["class"] == place_class and not place_target:
            place_target = item
            
    if pick_target and place_target:
        return 2, (pick_target, place_target)
    return 1, None

def get_first_match_cords(frame,target):
    status, merged = get_capture(frame)
    if status != 2 or not merged:
        return 0, None, None
    for item in merged:
        if item['class'] == target:
            return 2,item['x'],item['y']
    return 1, None, None

def get_nearest_match_coords(frame,home_1,home_2,pick_obj):
    status, merged = get_capture(frame)
    if status != 2 or not merged:
        print("ERROR:No detections valid")
        return 0, None, None, None, None, None, None
    print("detections ready")
    pick_target = None
    pick_x,pick_y,pick_rad = 9999,9999,0
    for item in merged:
            if item["class"] == pick_obj and pythagorous(home_1,home_2,item['x'],item['y']) < pythagorous(home_1,home_2,pick_x,pick_y):
                print("Pick")
                pick_target = True
                pick_x,pick_y,pick_rad = item["x"],item["y"],item["angle_rad"]
    if pick_target:
        return 2, pick_x, pick_y, pick_rad
    return 1, None, None, None


def get_pick_and_place_coordinates(targets_tuple):
    """
    Extracts and unpacks coordinates from the matched target items.
    """
    pick, place = targets_tuple
    return (
        pick["x"], pick["y"], pick["angle_rad"],
        place["x"], place["y"], place["angle_rad"]
    )

def pythagorous(x1: float, y1: float, x2: float, y2: float) -> float:
    x = x2 - x1
    y = y2 - y1
    
    # Apply the Pythagorean theorem: c = sqrt(a^2 + b^2)
    return math.sqrt(x**2 + y**2)

def get_nearest_pick_and_place_cords(frame,home_1,home_2,pick_obj,place_obj):
    status, merged = get_capture(frame)
    if status != 2 or not merged:
        print("ERROR:No detections valid")
        return 0, None, None, None, None, None, None
    print("detections ready")
    pick_target = None
    place_target = None
    pick_x,pick_y,pick_rad,place_x,place_y,place_rad = 9999,9999,0,9999,9999,0
    for item in merged:
        if item["class"] == pick_obj and pythagorous(home_1,home_2,item['x'],item['y']) < pythagorous(home_1,home_2,pick_x,pick_y):
            print("Pick")
            pick_target = True
            pick_x,pick_y,pick_rad = item["x"],item["y"],item["angle_rad"]
        elif item["class"] == place_obj and pythagorous(home_1,home_2,item['x'],item['y']) < pythagorous(home_1,home_2,place_x,place_y):
            print("place")
            place_target = True
            place_x,place_y,place_rad = item["x"],item["y"],item["angle_rad"]
    if pick_target and place_target:
        return 2, pick_x, pick_y, pick_rad, place_x, place_y, place_rad
    return 1, None, None, None, None, None, None 

def merge_detections(seg_detections: list, obb_detections: list,
                     max_centre_dist: float = 20.0,
                     obb_position_weight: float = 0.65) -> list:
    seg_weight = 1.0 - obb_position_weight
    used_seg   = set()
    results    = []
 
    # ── Pass 1: match each OBB detection to the closest seg detection ──────
    for obb in obb_detections:
        best_seg  = None
        best_dist = float("inf")
 
        for s_idx, seg in enumerate(seg_detections):
            if s_idx in used_seg:
                continue
            if seg["class"] != obb["class"]:
                continue
            dist = math.hypot(seg["x"] - obb["x"], seg["y"] - obb["y"])
            if dist < best_dist:
                best_dist = dist
                best_seg  = (s_idx, seg)
 
        if best_seg is not None and best_dist <= max_centre_dist:
            s_idx, seg = best_seg
            used_seg.add(s_idx)
 
            # Fused position
            fused_x = obb["x"] * obb_position_weight + seg["x"] * seg_weight
            fused_y = obb["y"] * obb_position_weight + seg["y"] * seg_weight
            results.append({
                "class":            obb["class"],
                "x":                round(fused_x, 2),
                "y":                round(fused_y, 2),
                "angle_rad":        round(obb["angle_rad"], 4),
                "box_width":        seg.get("box_width", 0.0),
                "box_height":       seg.get("box_height", 0.0),
            })
            log.info(
                "FUSED  '%s'  pixel=(%.1f, %.1f)  angle=%.3f rad  "
                "centre_dist=%.1f px",
                obb["class"], fused_x, fused_y, obb["angle_rad"],
                best_dist
            )
    return results

def get_pendulum_hole_offset(merged_detections):
    """
    Calculates the (dx, dy) pixel offset between the Pendulum center 
    and the pivot pendulum hole center.
    """
    pendulum = next((item for item in merged_detections if item["class"] == "Pendulum"), None)
    hole = next((item for item in merged_detections if item["class"] == "pivot pendulum hole"), None)
    
    if pendulum and hole:
        dx = hole["x"] - pendulum["x"]
        dy = hole["y"] - pendulum["y"]
        dx = dx / 2
        dy = dy / 2
        return dx, dy
    return 0.0, 0.0

def get_thinnest_point_offset(base_detection, shift_dist, contour_np=None):
    """
    Calculates the offset shift to target the thinnest section of the base 
    along its major orientation angle.
    """
    angle = base_detection.get("angle_rad", 0.0)
    
    dx_offset = shift_dist * math.cos(angle)
    dy_offset = shift_dist * math.sin(angle)
    return dx_offset, dy_offset

def runtime_deltatimer(camera_index: int = 0) -> None:
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    frame_count = 0
    dtime_dif = 500
    print("Snapshots every 0.5 seconds — press 'q' to quit, 's' to save snapshots")
    if not cap.isOpened():
            print(f"Cannot open camera {camera_index}")
            return
    while True:
        end = False
        milli_sec_base = int(round(datetime.now().timestamp() * 1000))
        ret, frame = cap.read()
        if not ret:
            break
        result_seg,n_detections_seg, classes_seg,class_counts_seg,detect_seg = detect_segment(frame)
        result_obb,n_detections_obb,classes_obb,class_counts_obb,detect_obb = detect_object_orient(frame)
        display_seg = result_seg.copy()
        display_obb = result_obb.copy()
        display_seg = generate_frame("Segment View",frame_count,display_seg,n_detections_seg, class_counts_seg)
        display_obb = generate_frame("Orient View",frame_count,display_obb,n_detections_obb,class_counts_obb)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        print("Segment frame detected, waiting for catchup")
        while milli_sec_base + dtime_dif > int(round(datetime.now().timestamp() * 1000)):
            if key == ord('q'):
                end = True
            elif key == ord('s'):
                cv2.imwrite(f"snapshot_[{frame_count}]_seg.png", display_seg)
                print(f"snapshot_[{frame_count}]_seg.png Saved")
                cv2.imwrite(f"snapshot_[{frame_count}]_obb.png", display_obb)
                print(f"snapshot_[{frame_count}]_obb.png Saved")
                save_detections(detect_seg,detect_obb,frame_count)
        frame_count += 1
        if end:
            break
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    import sys
    cam = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    runtime_deltatimer(cam)