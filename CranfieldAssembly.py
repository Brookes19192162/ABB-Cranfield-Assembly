import argparse
import sys
import time
import logging
import json
import os
import math
import cv2
import numpy as np

from ABB_RWS_Client import ABBRWSClient
import vision  # Import your vision processing pipeline

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def load_calibration(arm: str) -> dict:
    """Load calibration JSON for the given arm ('Left' or 'Right') expecting a Homography Matrix."""
    path = os.path.join(BASE_DIR, f"calibration_{arm}.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Calibration file not found: {path}")
    with open(path, "r") as f:
        calib = json.load(f)
        
    # Check for the 3x3 homography matrix key instead of affine keys
    if "H" not in calib:
        raise ValueError(f"Calibration file {path} is missing the 'H' matrix key. Please re-run calibration.")
        
    # Convert the loaded list back into a properly typed NumPy array for OpenCV
    calib["H_matrix"] = np.array(calib["H"], dtype=np.float32)
    
    log.info(f"Loaded 3x3 Homography perspective calibration for {arm} arm.")
    return calib

def pixel_to_robot(px: float, py: float, calib: dict, x_adjust: float, y_adjust: float) -> tuple[float, float]:
    """
    Convert pixel coordinates to robot mm coordinates using a 3x3 Perspective Homography matrix.
    Accounts for camera tilt, perspective warp, scaling, translation, and rotation.
    """
    # cv2.perspectiveTransform expects an array of shape (N, 1, 2)
    pixel_point = np.array([[[px, py]]], dtype=np.float32)
    
    # Perform the perspective projection mapping
    robot_point = cv2.perspectiveTransform(pixel_point, calib["H_matrix"])
    
    # Extract calculated X and Y coordinates

    robot_x = robot_point[0][0][0]
    robot_x = robot_x + x_adjust
    robot_y = robot_point[0][0][1] + y_adjust
    
    return round(float(robot_x), 2), round(float(robot_y), 2)


TASKS_RESET = {
    "LEFT":  {"task_name": "T_ROB_L", "module_file": "SimpleMoveLeft.mod",   "module_name": "SimpleLeft"},
    "RIGHT": {"task_name": "T_ROB_R", "module_file": "SimpleMoveRight.mod", "module_name": "SimpleRight"}
}

TASKS_MAIN = {
    "LEFT":  {"task_name": "T_ROB_L", "module_file": "PickAndPlaceLeft.mod",   "module_name": "PickAndPlaceLeft"},
    "RIGHT": {"task_name": "T_ROB_R", "module_file": "PickAndPlaceRight.mod", "module_name": "PickAndPlaceRight"}
}
 
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

def demo_load(robot_ip: str, camera_index: int, dry_run: bool, reset_mode: bool,pick_place: str):
    if pick_place not in ["N","L","R","D"]:
        print("No arm selected in pick place mode, program terminating")
        return 
    client = ABBRWSClient(robot_ip)
    cap = None

    # Load calibration for the right arm (used for pick & place targets)
    try:
        calib_right = load_calibration("Right")
        calib_left = load_calibration("Left")
    except (FileNotFoundError, ValueError) as e:
        log.error("Calibration error: %s", e)
        sys.exit(1)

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
                x1_px, y1_px, rad1, x2_px, y2_px, rad2 = vision.get_pick_and_place_coordinates(targets)
                y = -5 if pick_place == "R" else 5
                x1, y1 = pixel_to_robot(x1_px, y1_px, calib_right,0,0)
                x2, y2 = pixel_to_robot(x2_px, y2_px, calib_right,5,0)
                log.info(f"[Dry Run] Targets found!")
                log.info(f"  Pick:  pixel=({x1_px:.1f}, {y1_px:.1f})  robot=({x1}, {y1}) mm")
                log.info(f"  Place: pixel=({x2_px:.1f}, {y2_px:.1f})  robot=({x2}, {y2}) mm")
            else:
                log.info(f"[Dry Run] Objects missing or partial detection matches. Status code: {status}")
        cap.release()
        return
    
    target_tasks = {}

    if pick_place == "N":
        # Both arms do the same thing based on reset_mode
        if reset_mode:
            target_tasks["LEFT"]  = TASKS_RESET["LEFT"]
            target_tasks["RIGHT"] = TASKS_RESET["RIGHT"]
        else:
            target_tasks["LEFT"]  = TASKS_MAIN["LEFT"]
            target_tasks["RIGHT"] = TASKS_MAIN["RIGHT"]

    elif pick_place == "R":
        # Left arm takes RESET (Simple Move), Right arm takes MAIN (Pick and Place)
        target_tasks["LEFT"]  = TASKS_RESET["LEFT"]
        target_tasks["RIGHT"] = TASKS_MAIN["RIGHT"]

    elif pick_place == "L":
        # Reverse of "R": Left arm takes MAIN, Right arm takes RESET
        target_tasks["LEFT"]  = TASKS_MAIN["LEFT"]
        target_tasks["RIGHT"] = TASKS_RESET["RIGHT"]
    
    elif pick_place == "D":
        log.info("Begining preparations for dual arm")

    if reset_mode:
        log.info("Reset arms to home defaults, camera not required")
    elif pick_place != "N":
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
            if status == 2 and merged_data and pick_place != "D":
                x1_px, y1_px, rad1, x2_px, y2_px, rad2 = vision.get_pick_and_place_coordinates(merged_data)
                calib = calib_right if pick_place == "R" else calib_left
                arm = "RIGHT" if pick_place == "R" else "LEFT"
                x1, y1 = pixel_to_robot(x1_px, y1_px, calib,0,0)
                x2, y2 = pixel_to_robot(x2_px, y2_px, calib,10,5)

                log.info(f"Pick Target:  pixel=({x1_px:.1f}, {y1_px:.1f})  robot=({x1}, {y1}) mm  angle={rad1:.4f} rad")
                log.info(f"Place Target: pixel=({x2_px:.1f}, {y2_px:.1f})  robot=({x2}, {y2}) mm  angle={rad2:.4f} rad")

            elif status == 2 and merged_data and pick_place == "D":
                log.info("Getting arms")
                x1_px, y1_px, rad1, x2_px, y2_px, rad2 = vision.get_pick_and_place_coordinates(merged_data)
                x1_l,y1_l = pixel_to_robot(x1_px, y1_px, calib_left, 0,0)
                x1_r,y1_r = pixel_to_robot(x1_px, y1_px, calib_right, 0,0)
                x2_l,y2_l = pixel_to_robot(x2_px, y2_px, calib_left, 10,5)
                x2_r,y2_r = pixel_to_robot(x2_px, y2_px, calib_right, 10,5)
                home_l_x =70
                home_l_y = 220
                home_r_x = 70
                home_r_y = -220
                mean_l = (math.sqrt((x1_l-home_l_x)**2 + (y1_l - home_l_y)**2) + math.sqrt((x2_l-home_l_x)**2 + (y2_l - home_l_y)**2))/2
                mean_r = (math.sqrt((x1_r-home_r_x)**2 + (y1_r - home_r_y)**2) + math.sqrt((x2_r-home_r_x)**2 + (y2_r - home_r_y)**2))/2
                if mean_l > mean_r:
                    log.info("Right ARM selected")
                    pick_place = "R"
                    x1,y1,x2,y2 = x1_r,y1_r,x2_r,y2_r
                    target_tasks["LEFT"]  = TASKS_RESET["LEFT"]
                    target_tasks["RIGHT"] = TASKS_MAIN["RIGHT"]
                else:
                    log.info("Left ARM selected")
                    pick_place = "L"
                    x1,y1,x2,y2 = x1_l,y1_l,x2_l,y2_l
                    target_tasks["LEFT"]  = TASKS_MAIN["LEFT"]
                    target_tasks["RIGHT"] = TASKS_RESET["RIGHT"]
                log.info(f"Pick Target:  pixel=({x1_px:.1f}, {y1_px:.1f})  robot=({x1}, {y1}) mm  angle={rad1:.4f} rad")
                log.info(f"Place Target: pixel=({x2_px:.1f}, {y2_px:.1f})  robot=({x2}, {y2}) mm  angle={rad2:.4f} rad")
            else:
                log.error("No vision detected")

        client.request_mastership()
        client.set_motors_on()
        for side, config in target_tasks.items():
            log.info(f"Configuring {side} Arm ({config['task_name']})...")
            
            # Upload local RAPID files to the controller
            client.upload_file_to_robot(f"./{config['module_file']}", config['module_file'])
            
            # Unload old module memory spaces and bind updated module tracks
            client.unload_all_modules(config['task_name'])
            client.load_module(config['task_name'], config['module_file'])
            
        client.reset_program_pointer()
        log.info('Setting targets')
        client.release_mastership()
        
        if pick_place != "N" and not reset_mode:
            client.set_target(pick_place,'pick',x1, y1, 50,rad1)
            client.set_target(pick_place,'place',x2, y2, 50,rad2)
        # 6. Run the assembly program on the physical controller
        
        log.info("Starting Dual-Arm RAPID program execution...")
        client.request_mastership()
        client.start_rapid_program()
        
    except Exception as e:
        log.error(f"An error occurred during robot deployment: {e}")
    finally:
        if 'client' in locals():
            client.release_mastership()
        if cap is not None:
            cap.release()

def long_reach(frame): #For one arm or passing
    status, merged_data = vision.get_first_pick_and_place(frame, 'square peg', 'square peg hole')
    co_ords_left = [[home_l_x,home_l_y,0],[home_l_x,home_l_y,0]]
    co_ords_right = [[home_r_x,home_r_y,0],[home_r_x,home_r_y,0]]
    delay_l = 0 #0=exceute immediatly, 1=wait for pick complete, 2=wait for place complete, #3=Do pick simutaneuos, then wait for place to complete, 4=Do nothing
    delay_r = 0
    x1_px, y1_px, rad1, x2_px, y2_px, rad2 = vision.get_pick_and_place_coordinates(merged_data)
    x1_l,y1_l = pixel_to_robot(x1_px, y1_px, calib_left, 0,0) #target near left
    x1_r,y1_r = pixel_to_robot(x1_px, y1_px, calib_right, 0,0) #target near right
    x2_l,y2_l = pixel_to_robot(x2_px, y2_px, calib_left, 10,5) #Base near left
    x2_r,y2_r = pixel_to_robot(x2_px, y2_px, calib_right, 10,5) #Base near right
    home_l_x =70
    home_l_y = 220
    home_r_x = 70
    home_r_y = -220
    safe_x = 200
    safe_y = 0
    mean_l_1 = math.sqrt((x1_l-home_l_x)**2 + (y1_l - home_l_y)**2)
    mean_l_2 = math.sqrt((x2_l-home_l_x)**2 + (y2_l - home_l_y)**2)
    mean_r_1 = math.sqrt((x1_r-home_r_x)**2 + (y1_r - home_r_y)**2)
    mean_r_2 = math.sqrt((x2_r-home_r_x)**2 + (y2_r - home_r_y)**2)
    #get nearest pick arm
    if mean_l_1 > mean_r_1:
        co_ords_left[0][0],co_ords_left[0][1],co_ords_left[0][2] = x1_l,y1_l,rad1
        if mean_l_2 > mean_r_2: #means its just a normal arm
            co_ords_left[1][0],co_ords_left[1][1],co_ords_left[1][2] = x1_r,y1_r,rad2
            delay_r = 4
        else: #means that right arm is closer to place, which means rewrite pick and place to put in garenteed safe(technically invisible to robot so no parts should be there)
            co_ords_left[1][0],co_ords_left[1][1],co_ords_left[1][2] = safe_x,safe_y,0
            delay_r = 2 #wait for arm to place then move
            co_ords_right[0][0],co_ords_right[0][1],co_ords_right[0][2] = safe_x,safe_y,0
            co_ords_right[1][0],co_ords_right[1][1],co_ords_right[1][2] = x2_r,y2_r,rad2
    else:
        co_ords_right[0][0],co_ords_right[0][1],co_ords_right[0][2] = x1_r,y1_r,rad1
        if mean_l_2 > mean_r_2: #means its just a normal arm
            co_ords_right[1][0],co_ords_right[1][1],co_ords_right[1][2] = x1_r,y1_r,rad2
        else: #means that left arm is closer to place, which means rewrite pick and place to put in garenteed safe(technically invisible to robot so no parts should be there)
            co_ords_right[1][0],co_ords_right[1][1],co_ords_right[1][2] = safe_x,safe_y,0
            delay_l = 2 #wait for arm to place then move
            co_ords_left[0][0],co_ords_left[0][1],co_ords_left[0][2] = safe_x,safe_y,0
            co_ords_left[1][0],co_ords_left[1][1],co_ords_left[1][2] = x2_r,y2_r,rad2
    return co_ords_left,delay_l,co_ords_right,delay_r

def demo_assembly(robot_ip: str, camera_index: int):
    #Methods
    #dual-Both arms more to their targets simueltaneously
    #One arm-one arm moves, the other remains still
    #Long reach-one arm picks and then places in a neutral position, so the other arm can grap and place due to it being closer
    invalid_states = ["pivot pendulum hole", "completed assembly", "7 part assembly", "6 part assembly", "5 part assembly", "4 part assembly", "Pendulum", "Pivot", "circle peg"]
    valid_states = ["square peg", "2 part assemby",  "base", "circle peg hole", "square peg hole"]
    #Assembly state register
    #Target point, pick 1, place 1, pick 2, place 2
    state = [["Base","square peg","square peg hole","square peg","square peg hole"],
             ["2 part assembly","square peg","square peg hole","NONE","NONE"]]
    safe_centre = [400,0,0]
    client = ABBRWSClient(robot_ip)
    cap = None
    try:
        calib_right = load_calibration("Right")
        calib_left = load_calibration("Left")
    except (FileNotFoundError, ValueError) as e:
        log.error("Calibration error: %s", e)
        sys.exit(1)
    log.info("Opening camera index %d …", camera_index)
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        log.error("Cannot open camera %d", camera_index)
         sys.exit(1)
    client.request_mastership()
    client.set_motors_on()
    ret, frame = cap.read()
    if not ret:
        log.error("Failed to read frame from camera.")
        sys.exit(1)
    detections = get_capture(frame)
    while "3 Part assembly" is not in detections:
        if invalid_states in detections or valid states not in detections:
            log.error("Invalid state for testing")
            sys.exit(1)
        co_ords_left,delay_l,co_ords_right,delay_r = long_reach(frame)
        for side, config in target_tasks.items():
            log.info(f"Configuring {side} Arm ({config['task_name']})...")
            
            # Upload local RAPID files to the controller
            client.upload_file_to_robot(f"./{config['module_file']}", config['module_file'])
            
            # Unload old module memory spaces and bind updated module tracks
            client.unload_all_modules(config['task_name'])
            client.load_module(config['task_name'], config['module_file'])
        

        client.reset_program_pointer()
        log.info('Setting targets')
        client.release_mastership()
        client.set_target('L','pick',co_ords_left[0][0] co_ords_left[0][1], 50,co_ords_left[0][2])
        client.set_target('L','place',co_ords_left[1][0] co_ords_left[1][1], 50,co_ords_left[1][2])
        client.set_target('R','pick',co_ords_right[0][0] co_ords_right[0][1], 50,co_ords_right[0][2])
        client.set_target('R','place',co_ords_right[0][0] co_ords_right[0][1], 50,co_ords_right[0][2])
        log.info('Setting delays')
        client.set_rapid_variable(
            task="T_ROB_L", 
            module="PickAndPlaceLeft", 
            symbol_name="wait_for", 
            value_string=delay_l
        )
        client.set_rapid_variable(
            task="T_ROB_R", 
            module="PickAndPlaceRight", 
            symbol_name="wait_for", 
            value_string=delay_r
        )
        # 6. Run the assembly program on the physical controller
        
        log.info("Starting Dual-Arm RAPID program execution...")
        client.request_mastership()
        client.start_rapid_program()
        detections = get_capture(frame)

def main():
    parser = argparse.ArgumentParser(description="ABB Dual-Arm Robot Vision Pick Controller")
    parser.add_argument("--robot-ip",  default="192.168.125.1", help="IP address of the ABB robot service port")
    parser.add_argument("--camera",    type=int, default=0, help="OpenCV camera index (default 0)")
    parser.add_argument("--dry-run",   action="store_true", help="Run vision only, do not move the robot")
    parser.add_argument("--reset",     action="store_true", help="Move the arms to the home position")
    parser.add_argument("--pick_place_test", type=str,default="N", help="Run a single arm pick and place using that specific arm")
    args = parser.parse_args()
        if args.pick_place_test == "N" and not args.reset and not args.dry_run:
            demo_assembly(args.robot_ip, args.camera)
    demo_load(args.robot_ip, args.camera, args.dry_run, args.reset,args.pick_place_test)

if __name__ == "__main__":
    main()