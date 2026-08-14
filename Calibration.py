from ultralytics import YOLO
import os
import sys
import logging
import math
import statistics
from collections import Counter, deque
from datetime import datetime
import time

import cv2
import numpy as np

from vision import get_capture, get_first_capture
from ABB_RWS_Client import ABBRWSClient

_seg_model = None
_obb_model = None

# Which mechunit each arm corresponds to on the controller
ARM_TO_MECHUNIT = {"Left": "ROB_L", "Right": "ROB_R"}

# Homography needs >=4 points with zero redundancy; set to 6 min, 9+ recommended
MIN_POINTS = 6
RECOMMENDED_POINTS = 9

# How many consecutive live-feed detections to average per calibration point
DETECTION_BUFFER_SIZE = 15
MIN_SAMPLES_TO_CAPTURE = 8

# Max allowed height variance across calibration points before warning
Z_CONSISTENCY_WARN_MM = 2.0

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
    Finds a 3x3 Perspective Homography matrix mapping pixels to robot mm.
    """
    robot_pts = np.array(robot_pts, dtype=np.float32)
    pixel_pts = np.array(pixel_pts, dtype=np.float32)

    if len(robot_pts) < 4:
        raise ValueError("Homography requires at least 4 calibration points.")

    H, mask = cv2.findHomography(pixel_pts, robot_pts, cv2.RANSAC, 3.0)
    inline_mask = mask.ravel()

    log.info("─" * 50)
    log.info("Homography Matrix calculated successfully.")
    log.info("─" * 50)

    for i, (rp, pp) in enumerate(zip(robot_pts, pixel_pts)):
        pt = np.array([[pp]], dtype=np.float32)
        pred = cv2.perspectiveTransform(pt, H)[0][0]

        status = "INLIER" if inline_mask[i] == 1 else "OUTLIER (IGNORED)"

        log.info(
            "  Point %d [%s] residual  ΔX=%.2f mm  ΔY=%.2f mm",
            i,
            status,
            pred[0] - rp[0],
            pred[1] - rp[1],
        )

    return {"H": H.tolist()}


def run_calibration_wizard(
    camera_index: int = 0,
    arm: str = "None",
    robot_ip: str = "192.168.125.1",
    mechunit: str = None,
):
    """
    Two-Phase Interactive Calibration Wizard:

      Phase 1 (Robot): Jog TCP to touch target -> Press SPACE -> Record Robot XYZ (Vision occluded OK)
      Phase 2 (Vision): Jog arm back to clear view -> Press SPACE -> Buffer live detections (Median pixel center)

    Controls:
      SPACE — Confirm step (Phase 1: Record Robot -> Phase 2: Record Vision)
      R     — Reset current point capture
      D     — Done (requires >= MIN_POINTS), solve and save JSON
      Q     — Quit without saving
    """
    print("\n=== Two-Phase YuMi Camera Calibration Wizard ===")
    print("Live preview window will open.")
    print("  Step 1: Jog TCP to target -> Press SPACE (Records Robot Pose)")
    print("  Step 2: Retract arm out of camera view -> Press SPACE (Records Vision Detection)")
    print("  Other Keys: R = restart current point | D = finished | Q = quit\n")

    if arm is None or arm not in ARM_TO_MECHUNIT:
        print(f"Invalid arm '{arm}' specified — must be 'Left' or 'Right'.")
        return

    mechunit = mechunit or ARM_TO_MECHUNIT[arm]

    try:
        robot = ABBRWSClient(robot_ip)
        robot.get_controller_state()
    except Exception as e:
        log.error("Could not reach robot controller at %s: %s", robot_ip, e)
        return

    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        log.error("Cannot open camera %d", camera_index)
        sys.exit(1)

    robot_pts, pixel_pts, z_values = [], [], []
    point_idx = 0

    # Workflow phase tracking: 1 = Robot Touch, 2 = Vision Clear Capture
    phase = 1
    current_rx, current_ry, current_rz = None, None, None

    detect_buffer = deque(maxlen=DETECTION_BUFFER_SIZE)

    cv2.namedWindow("Calibration Preview", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Calibration Preview", 800, 600)

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        display = frame.copy()

        # Render already captured points on preview
        for pp in pixel_pts:
            cv2.circle(display, (int(pp[0]), int(pp[1])), 6, (255, 100, 0), -1)

        if phase == 1:
            detect_buffer.clear()
            status = (
                f"POINT {point_idx + 1} [PHASE 1: ROBOT] - Jog TCP onto target, then SPACE"
            )
            colour = (255, 165, 0)

        elif phase == 2:
            n, result = get_capture(frame)
            if result and n == 2:
                result = get_first_capture(result)
                px, py, pa = result
                detect_buffer.append((px, py))

                cv2.circle(display, (int(px), int(py)), 12, (0, 255, 0), 3)
                cv2.putText(
                    display,
                    f"({px:.0f}, {py:.0f})",
                    (int(px) + 15, int(py) - 15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )

                if len(detect_buffer) >= MIN_SAMPLES_TO_CAPTURE:
                    status = (
                        f"POINT {point_idx + 1} [PHASE 2: VISION] - Clear arm, press SPACE when ready "
                        f"({len(detect_buffer)}/{MIN_SAMPLES_TO_CAPTURE} buffered)"
                    )
                    colour = (0, 255, 0)
                else:
                    status = (
                        f"POINT {point_idx + 1} [PHASE 2: VISION] - Hold clear... "
                        f"({len(detect_buffer)}/{MIN_SAMPLES_TO_CAPTURE} samples)"
                    )
                    colour = (0, 200, 200)
            else:
                detect_buffer.clear()
                status = f"POINT {point_idx + 1} [PHASE 2: VISION] - Retract arm to unblock view!"
                colour = (0, 0, 255)

        cv2.putText(
            display, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2
        )
        cv2.imshow("Calibration Preview", display)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            print("Quit — calibration process aborted.")
            break

        elif key == ord("r"):
            print(f"Resetting capture process for Point {point_idx + 1}.")
            phase = 1
            current_rx, current_ry, current_rz = None, None, None
            detect_buffer.clear()

        elif key == ord("d"):
            if len(robot_pts) < MIN_POINTS:
                print(
                    f"Need at least {MIN_POINTS} points before finishing (have {len(robot_pts)})."
                )
            else:
                if len(robot_pts) < RECOMMENDED_POINTS:
                    print(
                        f"[!] Only {len(robot_pts)} points — {RECOMMENDED_POINTS}+ recommended."
                    )
                break

        elif key == ord(" "):
            if phase == 1:
                try:
                    pose = robot.get_current_cartesian(mechunit)
                    current_rx, current_ry, current_rz = (
                        pose["x"],
                        pose["y"],
                        pose["z"],
                    )
                    print(
                        f"\n  [Phase 1 Complete] Recorded Robot Pose: ({current_rx:.2f}, {current_ry:.2f}, z={current_rz:.2f})"
                    )
                    print(
                        "  -> Now retract the arm away from the camera view and press SPACE."
                    )
                    phase = 2
                except Exception as e:
                    print(f"  [!] Failed to read robot position via RWS: {e}")
                    print("      Check RWS connection and retry pressing SPACE.")

            elif phase == 2:
                if len(detect_buffer) < MIN_SAMPLES_TO_CAPTURE:
                    print(
                        f"  [!] Only {len(detect_buffer)} buffered samples — ensure arm is clear and target is steady."
                    )
                    continue

                xs = [p[0] for p in detect_buffer]
                ys = [p[1] for p in detect_buffer]
                px, py = statistics.median(xs), statistics.median(ys)
                px_std, py_std = statistics.pstdev(xs), statistics.pstdev(ys)

                robot_pts.append((current_rx, current_ry))
                pixel_pts.append((px, py))
                z_values.append(current_rz)

                debug_path = f"calib_point_{point_idx}.png"
                cv2.imwrite(debug_path, display)

                print(
                    f"  ✓ Point {point_idx + 1} locked: robot ({current_rx:.2f}, {current_ry:.2f}) ↔ "
                    f"pixel ({px:.1f} ± {px_std:.1f}, {py:.1f} ± {py_std:.1f})"
                )
                print(
                    f"  Press SPACE to capture Point {point_idx + 2} (Robot Phase), or D when done.\n"
                )

                point_idx += 1
                phase = 1
                current_rx, current_ry, current_rz = None, None, None
                detect_buffer.clear()

    cap.release()
    cv2.destroyAllWindows()

    if len(robot_pts) >= MIN_POINTS:
        if z_values and (max(z_values) - min(z_values)) > Z_CONSISTENCY_WARN_MM:
            print(
                f"[!] Captured points vary in Z by {max(z_values) - min(z_values):.2f} mm. "
                f"Constant height calibration assumption is degraded."
            )

        calib_result = solve_calibration(robot_pts, pixel_pts)
        output_path = f"calibration_{arm}.json"
        import json

        with open(output_path, "w") as f:
            json.dump(calib_result, f, indent=2)
        print(f"Successfully saved {arm} arm calibration to {output_path}")
    else:
        print("Not enough points collected — calibration aborted.")


if __name__ == "__main__":
    cam = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    arm = str(sys.argv[2]) if len(sys.argv) > 2 else None
    robot_ip = str(sys.argv[3]) if len(sys.argv) > 3 else "192.168.125.1"
    if arm in ("Left", "Right"):
        run_calibration_wizard(cam, arm, robot_ip=robot_ip)
    else:
        print("Arm needs to be selected ('Left' or 'Right')")