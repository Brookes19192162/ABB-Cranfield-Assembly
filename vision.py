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
                detections_data.append({ "class": class_name, "x": round(cx, 2), "y": round(cy, 2), "angle_deg": round(angle, 2), "box_width": round(w, 2), "box_height": round(h, 2) })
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
                    angle_rad = features[4]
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
            f.write(f"    Orientation Angle: {det['angle_deg']}°\n")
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

def get_capture(camera_index: int = 0) -> None:
    cv2.destroyAllWindows()
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    ret, frame = cap.read()
        if not ret:
            break
        result_seg,n_detections_seg, classes_seg,class_counts_seg,detect_seg = detect_segment(frame)
        result_obb,n_detections_obb,classes_obb,class_counts_obb,detect_obb = detect_object_orient(frame)
        display_seg = result_seg.copy()
        display_obb = result_obb.copy()
        display_seg = generate_frame("Segment View",frame_count,display_seg,n_detections_seg, class_counts_seg)
        display_obb = generate_frame("Orient View",frame_count,display_obb,n_detections_obb,class_counts_obb)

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