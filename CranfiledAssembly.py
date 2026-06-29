import argparse
import sys
import time
import logging

import cv2
import numpy as np

from ABB_RWS_Client import ABBRWSClient
import vision  # Import your vision processing pipeline

TASKS_RESET = {
    "LEFT":  {"task_name": "T_ROB_L", "module_file": "SimpleMoveLeft.mod",   "module_name": "SimpleLeft"},
    "RIGHT": {"task_name": "T_ROB_R", "module_file": "SimpleMoveRight.mod", "module_name": "SimpleRight"}
}

TASKS_MAIN = {
    "LEFT":  {"task_name": "T_ROB_L", "module_file": "SimpleMoveLeft.mod",   "module_name": "SimpleLeft"},
    "RIGHT": {"task_name": "T_ROB_R", "module_file": "PickAndPlaceRight.mod", "module_name": "PickAndPlaceRight"}
}
 
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

def demo_load(robot_ip: str, camera_index: int, dry_run: bool, reset_mode: bool):
    client = ABBRWSClient(robot_ip)
    cap = None
    
    if dry_run:
        log.info("Dry run enabled. Vision only, skipping robot commands.")
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            log.error("Cannot open camera %d for dry run evaluation", camera_index)
            sys.exit(1)
            
        ret, frame = cap.read()
        if ret:
            status, targets = vision.get_first_pick_and_place(frame, 'square peg', 'square peg hole')
            if status == 2:
                x1, y1, rad1, x2, y2, rad2 = vision.get_pick_and_place_coordinates(targets)
                log.info(f"[Dry Run] Targets found! Pick: ({x1}, {y1}), Place: ({x2}, {y2})")
            else:
                log.info(f"[Dry Run] Objects missing or partial detection matches. Status code: {status}")
        cap.release()
        return
    
    target_tasks = TASKS_RESET if reset_mode else TASKS_MAIN

    if reset_mode:
        log.info("Reset arms to home defaults, no other task, camera not required")
    else:
        log.info("Running full assembly operation")
        log.info("Opening camera index %d …", camera_index)
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            log.error("Cannot open camera %d", camera_index)
            sys.exit(1)

    try:
        vision_data_ready = False
        x1, y1, rad1, x2, y2, rad2 = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

        if not reset_mode and cap is not None:
            ret, frame = cap.read()
            if not ret:
                log.error("Failed to read frame from camera.")
                sys.exit(1)
            
            status, merged_data = vision.get_first_pick_and_place(frame, 'square peg', 'square peg hole')
            if status == 2 and merged_data:
                x1, y1, rad1, x2, y2, rad2 = vision.get_pick_and_place_coordinates(merged_data)
                
                log.info(f"Pick Target detected: X={x1}, Y={y1}, Angle(rad)={rad1}")
                log.info(f"Place Target detected: X={x2}, Y={y2}, Angle(rad)={rad2}")
                right_task = target_tasks["RIGHT"]["task_name"]
                right_module = target_tasks["RIGHT"]["module_name"]
                
                pick_pose_str = f"[[{x1},{y1},0],[1,0,0,0]]"
                place_pose_str = f"[[{x2},{y2},0],[1,0,0,0]]"
        client.set_motors_on()
        client.request_mastership()
        for side, config in target_tasks.items():
            log.info(f"Configuring {side} Arm ({config['task_name']})...")
            client.upload_file_to_robot(f"./{config['module_file']}", config['module_file'])
            client.unload_module(config['task_name'], config['module_name'])
            client.load_module(config['task_name'], config['module_file'])
        client.reset_program_pointer()
            
        # 6. Run the assembly program on the physical controller
        log.info("Starting Dual-Arm RAPID program execution...")
        client.start_rapid_program()
        
    except Exception as e:
        log.error(f"An error occurred during robot deployment: {e}")
    finally:
        if 'client' in locals():
            client.release_mastership()
        if cap is not None:
            cap.release()
 
def main():
    parser = argparse.ArgumentParser(description="ABB Dual-Arm Robot Vision Pick Controller")
    parser.add_argument("--robot-ip",  default="192.168.125.1", help="IP address of the ABB robot service port")
    parser.add_argument("--camera",    type=int, default=0, help="OpenCV camera index (default 0)")
    parser.add_argument("--dry-run",   action="store_true", help="Run vision only, do not move the robot")
    parser.add_argument("--calibrate", action="store_true", help="Run the interactive calibration wizard")
    parser.add_argument("--reset",     action="store_true", help="Move the arms to the home position")
    args = parser.parse_args()
 
    if args.calibrate:
        print("Not implemented")
    else:
        demo_load(args.robot_ip, args.camera, args.dry_run, args.reset)

if __name__ == "__main__":
    main()