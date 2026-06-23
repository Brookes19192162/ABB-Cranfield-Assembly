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
    model = YOLO(os.path.join(BASE_DIR, "runs", "segment", "detect5", "weights", "best.pt"))
    results = model.predict(frame)
    for r in results:
        if r.masks is not None:
            im_bgr = r.plot(masks=True, boxes=False) 
                
        else:
            im_bgr = r.plot()
            
        n_detections = len(r.boxes) if r.boxes is not None else 0
        classes = [model.names[int(c)] for c in r.boxes.cls] if r.boxes is not None else []
        class_counts = Counter(classes)
        return im_bgr, n_detections,classes,class_counts

def detect_object_centre(frame):
    return 0

def detect_object_orient(frame):
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    model = YOLO(os.path.join(BASE_DIR, "runs", "obb", "orient", "weights", "best.pt"))
    results = model.predict(frame)
    for r in results:
        if r.masks is not None:
            im_bgr = r.plot(masks=True, boxes=False) 
                
        else:
            im_bgr = r.plot()
            
        n_detections = len(r.obb) if r.obb is not None else 0
        classes = [model.names[int(c)] for c in r.obb.cls] if r.obb is not None else []
        class_counts = Counter(classes)
        angles = [float(a) for a in r.obb.xywhr[:, 4]] if r.obb is not None else []
        return im_bgr, n_detections,classes,class_counts,angles

def get_detections(camera_index: int = 0):
    return 0

def generate_frame(window_name,frame_count,display,n_detections,classes):
    if frame_count % 2 ==0:
        pframe = str(frame_count // 2)
    else:
        pframe = str(frame_count // 2) + ".5"
    current_time = datetime.now().strftime("%H:%M:%S")

    cv2.putText(display, f"Time[{current_time}] Frame[{pframe}]", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(display, f"Detections[{n_detections}]", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    lines = ["Classes"] + [f"{cls}: {count}" for cls, count in classes.items()]
    for i, line in enumerate(lines):
        cv2.putText(display, line, (10, 90 + i * 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        cv2.imshow(window_name, display)
    return display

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
        result_seg,n_detections_seg, classes_seg,class_counts_seg = detect_segment(frame)
        result_obb,n_detections_obb,classes_obb,class_counts_obb,angles = detect_object_orient(frame)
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
        frame_count += 1
        if end:
            break
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    import sys
    cam = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    runtime_deltatimer(cam)