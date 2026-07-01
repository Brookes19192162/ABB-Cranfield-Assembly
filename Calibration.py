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
    Finds the 2D affine transformation matrix using a direct least-squares solver.
    Maps: X_robot = M00*px + M01*py + M02
          Y_robot = M10*px + M11*py + M12
    """
    robot_pts = np.array(robot_pts, dtype=float)
    pixel_pts = np.array(pixel_pts, dtype=float)
 
    if len(robot_pts) < 3:
        raise ValueError("Affine transformation requires at least 3 calibration points.")
 
    # Build design matrix A for the system: A * X = B
    # Each row in A looks like: [px, py, 1]
    num_pts = len(pixel_pts)
    A = np.hstack([pixel_pts, np.ones((num_pts, 1))])
    
    # Target vectors for Robot X and Robot Y
    B_x = robot_pts[:, 0]
    B_y = robot_pts[:, 1]
    
    # Solve for the coefficients directly using least-squares
    row_x, _, _, _ = np.linalg.lstsq(A, B_x, rcond=None)
    row_y, _, _, _ = np.linalg.lstsq(A, B_y, rcond=None)
 
    result = {
        "M00": float(row_x[0]), "M01": float(row_x[1]), "M02": float(row_x[2]),
        "M10": float(row_y[0]), "M11": float(row_y[1]), "M12": float(row_y[2])
    }
 
    log.info("─" * 50)
    log.info("Direct Affine Calibration Matrix elements:")
    for k, v in result.items():
        log.info("  %-5s = %.6f", k, v)
    log.info("─" * 50)
 
    # Calculate and print residuals to guarantee mathematical fit
    for i, (rp, pp) in enumerate(zip(robot_pts, pixel_pts)):
        pred_x = result["M00"] * pp[0] + result["M01"] * pp[1] + result["M02"]
        pred_y = result["M10"] * pp[0] + result["M11"] * pp[1] + result["M12"]
        log.info("  Point %d residual  ΔX=%.2f mm  ΔY=%.2f mm",
                 i, pred_x - rp[0], pred_y - rp[1])
 
    return result
 
 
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