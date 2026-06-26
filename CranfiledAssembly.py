import argparse
import sys
import time
import logging
 
import cv2
import numpy as np
 
from ABB_RWS_Client import ABBRWSClient

# Definitions for both arms (Task Name, Target Module Filename)
TASKS = {
    "LEFT":  {"task_name": "T_ROB_L", "module_file": "SimpleMoveLeft.mod",   "module_name": "SimpleLeft"},
    "RIGHT": {"task_name": "T_ROB_R", "module_file": "SimpleMoveRight.mod", "module_name": "SimpleRight"}
}
 
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

def demo_load(robot_ip: str, camera_index: int, dry_run: bool):
    log.info("Opening camera index %d …", camera_index)
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)   # CAP_DSHOW for Windows
    if not cap.isOpened():
        log.error("Cannot open camera %d", camera_index)
        sys.exit(1)
        
    client = ABBRWSClient(robot_ip)
    
    if dry_run:
        log.info("Dry run enabled. Vision only, skipping robot commands.")
        return

    try:
        # 1. Turn on motors
        client.set_motors_on()
        
        # 2. Acquire Mastership to modify rapid state
        client.request_mastership()
        
        # 3. Handle both arms (Left and Right)
        for side, config in TASKS.items():
            log.info(f"Configuring {side} Arm ({config['task_name']})...")
            
            # Optional: Upload your lodcal file to the robot if needed 
            client.upload_file_to_robot(f"./{config['module_file']}", config['module_file'])
            
            # Unload old module version safely and load the updated module
            client.unload_module(config['task_name'], config['module_name'])
            client.load_module(config['task_name'], config['module_file'])
            
        client.reset_program_pointer()
            
        # 4. Fire up the execution sequence for both arms
        log.info("Starting Dual-Arm RAPID program execution...")
        client.start_rapid_program()
        client.start_rapid_program()
        
    except Exception as e:
        log.error(f"An error occurred during robot deployment: {e}")
    finally:
        client.release_mastership()
        cap.release()
 
def main():
    parser = argparse.ArgumentParser(description="ABB Dual-Arm Robot Vision Pick Controller")
    parser.add_argument("--robot-ip",  default="192.168.125.1",
                        help="IP address of the ABB robot service port")
    parser.add_argument("--camera",    type=int, default=0,
                        help="OpenCV camera index (default 0)")
    parser.add_argument("--dry-run",   action="store_true",
                        help="Run vision only, do not move the robot")
    parser.add_argument("--calibrate", action="store_true",
                        help="Run the interactive calibration wizard")
    args = parser.parse_args()
 
    if args.calibrate:
        print("Not implemented")
        # run_calibration_wizard(args.camera)
    else:
        demo_load(args.robot_ip, args.camera, args.dry_run)

if __name__ == "__main__":
    main()