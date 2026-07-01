from ultralytics import YOLO
import os
import sys
import logging
import math
from collections import Counter
from datetime import datetime
import time

import cv2
import numpy as np

from vision import get_capture,get_first_capture

_seg_model = None
_obb_model = None

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)
 
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
 
def _get_seg_model() -> YOLO:
    global _seg_model
    if _seg_model is None:
        path = os.path.join(BASE_DIR, "runs", "segment", "detect", "weights", "best.pt")
        _seg_model = YOLO(path)
        log.info("Loaded segmentation model: %s", path)
    return _seg_model
 
def _get_obb_model() -> YOLO:
    global _obb_model
    if _obb_model is None:
        path = os.path.join(BASE_DIR, "runs", "obb", "orient", "weights", "best.pt")
        _obb_model = YOLO(path)
        log.info("Loaded OBB model: %s", path)
    return _obb_model

def solve_calibration(robot_pts, pixel_pts):
    """
    Finds a 3x3 Perspective Homography matrix instead of an Affine matrix.
    Maps tilted camera pixels directly to a flat robot plane.
    """
    robot_pts = np.array(robot_pts, dtype=np.float32)
    pixel_pts = np.array(pixel_pts, dtype=np.float32)
 
    if len(robot_pts) < 4:
        raise ValueError("Homography requires at least 4 calibration points.")
 
    # cv2.RANSAC automatically filters out human typos or bad detection frames
    H, mask = cv2.findHomography(pixel_pts, robot_pts, cv2.RANSAC, 3.0)
 
    log.info("─" * 50)
    log.info("Homography Matrix calculated successfully.")
    log.info("─" * 50)
 
    # Calculate and display the new residuals using the perspective transform
    for i, (rp, pp) in enumerate(zip(robot_pts, pixel_pts)):
        # Format point for perspective transform: shape (1, 1, 2)
        pt = np.array([[pp]], dtype=np.float32)
        pred = cv2.perspectiveTransform(pt, H)[0][0]
        
        log.info("  Point %d residual  ΔX=%.2f mm  ΔY=%.2f mm",
                 i, pred[0] - rp[0], pred[1] - rp[1])
 
    # Return the matrix flattened or as a dictionary for your JSON saver
    return {"H": H.tolist()}
 
 
def run_calibration_wizard(camera_index: int = 0,arm: str = "None"):
    """
    Interactive calibration wizard.
 
    Uses detect_object_center() which queries *both* YOLO models so you get
    the same detection logic as the live pipeline.
 
    Controls (click the preview window first):
      SPACE  — freeze frame and record this calibration point
      R      — resume live feed
      D      — done (min 2 points), solve and print constants
      Q      — quit without saving
    """
    print("\n=== YuMi Camera Calibration Wizard ===")
    print("Live preview window will open.")
    print("  SPACE = capture   R = re-capture   D = done   Q = quit")
    print("Click the preview window to give it keyboard focus.\n")
    if arm is None:
        print("You need to add the arm")
        return 
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        log.error("Cannot open camera %d", camera_index)
        sys.exit(1)
 
    robot_pts, pixel_pts = [], []
    point_idx    = 0
    frozen_frame = None
    result       = None
    live         = True
 
    cv2.namedWindow("Calibration Preview", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Calibration Preview", 800, 600)
 
    while True:
        if live:
            n = 0
            ret, frame = cap.read()
            if not ret:
                continue
            display = frame.copy()
            n,result  = get_capture(frame)   # uses both models

            if result and n == 2:
                result = get_first_capture(result)
                px, py, pa = result
                cv2.circle(display, (int(px), int(py)), 12, (0, 255, 0), 3)
                cv2.putText(display, f"({px:.0f}, {py:.0f})",
                            (int(px) + 15, int(py) - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                status = f"Point {point_idx + 1} | SPACE=capture  D=done  Q=quit"
                colour = (0, 200, 0)
            else:
                status = f"Point {point_idx + 1} | No detection — adjust object/lighting"
                colour = (0, 0, 255)
 
            cv2.putText(display, status, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, colour, 2)
            for pp in pixel_pts:
                cv2.circle(display, (int(pp[0]), int(pp[1])), 6, (255, 100, 0), -1)
            cv2.imshow("Calibration Preview", display)
 
        key = cv2.waitKey(1) & 0xFF
 
        if key == ord('q'):
            print("Quit — calibration aborted.")
            break
 
        elif key == ord('d'):
            if len(robot_pts) < 2:
                print("Need at least 2 points before finishing.")
            else:
                break
 
        elif key == ord(' ') and live:
            if result is None:
                print("  [!] No detection in this frame — reposition and try again.")
                cv2.destroyAllWindows()
            else:
                px, py,pa   = result
                live     = False
                frozen_display = frame.copy()
                cv2.circle(frozen_display, (int(px), int(py)), 12, (0, 255, 0), 3)
                cv2.putText(frozen_display, f"FROZEN ({px:.0f}, {py:.0f})",
                            (int(px) + 15, int(py) - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.putText(frozen_display,
                            "Enter robot XY in terminal | R=re-capture",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
                cv2.imshow("Calibration Preview", frozen_display)
                cv2.waitKey(1)
 
                print(f"\n  Detected pixel: ({px:.1f}, {py:.1f})")
                try:
                    rx = float(input("  Enter robot X (mm) from FlexPendant: ").strip())
                    ry = float(input("  Enter robot Y (mm) from FlexPendant: ").strip())
                except ValueError:
                    print("  Invalid input — discarding this point.")
                    live = True
                    continue
 
                robot_pts.append((rx, ry))
                pixel_pts.append((px, py))
                debug_path = f"calib_point_{point_idx}.png"
                cv2.imwrite(debug_path, frozen_display)
                print(f"  ✓ Point {point_idx + 1} recorded: "
                      f"robot ({rx}, {ry}) ↔ pixel ({px:.1f}, {py:.1f})")
                print(f"  Saved to {debug_path}")
                print(f"  Press SPACE for next point, D when done.\n")
                point_idx += 1
                live = True
 
        elif key == ord('r') and not live:
            live = True
 
    cap.release()
    cv2.destroyAllWindows()
 
    if len(robot_pts) >= 2:
        calib_result = solve_calibration(robot_pts, pixel_pts)
        output_path = f"calibration_{arm}.json"
        import json
        with open(output_path, "w") as f:
            json.dump(calib_result, f, indent=2)
        print(f"Saved {arm} arm calibration to {output_path}")
    else:
        print("Not enough points collected — calibration aborted.")

if __name__ == "__main__":
    import sys
    cam = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    arm = str(sys.argv[2]) if len(sys.argv) > 2 else None
    if arm is not None and (arm == "Left" or arm == "Right"):
        run_calibration_wizard(cam,arm)
    else:
        print("Arm needs to be selected")