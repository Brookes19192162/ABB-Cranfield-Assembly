import argparse
import sys
import time
import logging
import json
import os
import math
import cv2
import numpy as np
from shapely.geometry import Point, Polygon
from shapely.ops import nearest_points

from ABB_RWS_Client import ABBRWSClient
import vision  # Import your vision processing pipeline

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def get_new_caputre(camera_index):
    log.info("Opening camera index %d …", camera_index)
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        log.error("Cannot open camera %d", camera_index)
        sys.exit(1)
        
    # Initial Frame Read
    ret, frame = cap.read()
    while not ret:
        log.error("Failed to read frame from camera. Attempting again")
    if cap is not None:
        cap.release()
        cap = None
    return frame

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
    print("see if working")
    robot_x = robot_point[0][0][0]
    print(robot_x)
    robot_x = robot_x + x_adjust
    print(robot_x)
    robot_y = robot_point[0][0][1] 
    print(robot_y)
    robot_y = robot_y + y_adjust
    print(robot_y)
    return round(float(robot_x), 2), round(float(robot_y), 2)

def robot_to_pixel(rx: float, ry: float, calib: dict) -> tuple[int, int]:
    H_inverse = np.linalg.inv(calib["H_matrix"])
    
    # 3. cv2.perspectiveTransform expects shape (N, 1, 2)
    robot_point = np.array([[[rx, ry]]], dtype=np.float32)
    
    # 4. Perform the inverse perspective projection mapping
    pixel_point = cv2.perspectiveTransform(robot_point, H_inverse)
    
    # 5. Extract coordinates
    px = pixel_point[0][0][0]
    py = pixel_point[0][0][1]
    
    # Pixel coordinates are typically integers, but you can return float if you need sub-pixel accuracy
    return int(round(px)), int(round(py))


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

sync_config = {
    "module_file": "syncData.sys", 
    "tasks": ["T_ROB_L", "T_ROB_R"]  # Must be loaded into both tasks if not a system auto-load
}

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
                x2_l,y2_l = pixel_to_robot(x2_px, y2_px, calib_left, -10,-5)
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
        # Sync module must be uploaded to $HOME before it can be loaded into any task
        client.upload_file_to_robot(f"./{sync_config['module_file']}", sync_config['module_file'])
        for task in sync_config["tasks"]:
            client.load_sys(task, sync_config['module_file'])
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
            client.set_target(pick_place,'pick',x1, y1, 50,rad1,"x","x")
            client.set_target(pick_place,'place',x2, y2, 50,rad2,"x","x")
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

def get_rotated_box_polygon(rx, ry, width, height, angle_rad, safety_margin=10.0):
    """
    Creates a rotated bounding polygon around (rx, ry) in robot space,
    adding a safety margin to avoid collisions.
    """
    w = (width / 2.0) + safety_margin
    h = (height / 2.0) + safety_margin
    
    # 4 local corners relative to center
    local_corners = np.array([
        [-w, -h],
        [ w, -h],
        [ w,  h],
        [-w,  h]
    ])
    
    # 2D Rotation matrix
    cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)
    R = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
    
    # Rotate and translate to robot coordinates
    robot_corners = (local_corners @ R.T) + np.array([rx, ry])
    return Polygon(robot_corners)

def safe_clear_point(target_x, target_y, parts, calib_left, calib_right):
    obstacle_polygons = []
    
    for part in parts:
        xl, yl = pixel_to_robot(part['x'], part['y'], calib_left, 0, 0)
        xr, yr = pixel_to_robot(part['x'], part['y'], calib_right, 0, 0)
        rx = (xl + xr) / 2
        ry = (yl + yr) / 2
        
        poly = get_rotated_box_polygon(
            rx, ry, 
            part['box_width'], 
            part['box_height'], 
            part['angle_rad'], 
            safety_margin=20
        )
        obstacle_polygons.append(poly)
        
    target_point = Point(target_x, target_y)
    
    # 1. Use intersects or distance check so boundary points are caught reliably
    blocking_poly = next((poly for poly in obstacle_polygons if poly.intersects(target_point)), None)
    
    if blocking_poly is None:
        return target_x, target_y
        
    # 2. Find nearest point on the boundary
    nearest_clear_p, _ = nearest_points(blocking_poly.exterior, target_point)
    
    # Optional safety buffer: shift slightly outward (e.g., 1mm extra) to account for float inaccuracy
    buffer_distance = 1.0 
    dx = nearest_clear_p.x - blocking_poly.centroid.x
    dy = nearest_clear_p.y - blocking_poly.centroid.y
    length = (dx**2 + dy**2)**0.5
    
    if length > 0:
        safe_x = nearest_clear_p.x + (dx / length) * buffer_distance
        safe_y = nearest_clear_p.y + (dy / length) * buffer_distance
    else:
        safe_x, safe_y = nearest_clear_p.x, nearest_clear_p.y

    return safe_x, safe_y

def long_reach(frame,calib_left,calib_right,target_point,pick,place): #For one arm or passing
    status, merged_data = vision.get_first_pick_and_place(frame, pick,place)
    delay_l = 0 #0=exceute immediatly, 1=wait for pick complete, 2=wait for place complete, #3=Do pick simutaneuos, then wait for place to complete, 4=Do nothing
    delay_r = 0
    x,y = robot_to_pixel(400,0,calib_right)
    _, bx,by,_ = vision.get_nearest_match_coords(frame,x,y,target_point)
    bx_l,by_l = robot_to_pixel(bx,by,calib_left)
    status_1, x1_px, y1_px, rad1 = vision.get_nearest_match_coords(frame,x,y,pick)
    status_2, x2_px, y2_px, rad2 = vision.get_nearest_match_coords(frame,bx_l,by_l,place)
    x1_l,y1_l = pixel_to_robot(x1_px, y1_px, calib_left, 0,0) #target near left
    x1_r,y1_r = pixel_to_robot(x1_px, y1_px, calib_right, 0,0) #target near right
    x2_l,y2_l = pixel_to_robot(x2_px, y2_px, calib_left, 5,0) #Base near left
    x2_r,y2_r = pixel_to_robot(x2_px, y2_px, calib_right, 5,0) #Base near right
    home_l_x = 70
    home_l_y = 220
    home_r_x = 70
    home_r_y = -220 
    safe_x = 400 #Currently hard coded, need to change to dynamic to avoid part collisons
    safe_y = 0
    safe_x,safe_y = safe_clear_point(safe_x,safe_y,frame,calib_left,calib_right)
    #Todo, make safe variable based on items in sight to avoid overlap.
    mean_l_1 = math.sqrt((x1_l-home_l_x)**2 + (y1_l - home_l_y)**2)
    mean_l_2 = math.sqrt((x2_l-home_l_x)**2 + (y2_l - home_l_y)**2)
    mean_r_1 = math.sqrt((x1_r-home_r_x)**2 + (y1_r - home_r_y)**2)
    mean_r_2 = math.sqrt((x2_r-home_r_x)**2 + (y2_r - home_r_y)**2)
    co_ords_left = [[home_l_x,home_l_y,0],[home_l_x,home_l_y,0]]
    co_ords_right = [[home_r_x,home_r_y,0],[home_r_x,home_r_y,0]]
    print("mean",mean_l_1,mean_l_2,mean_r_1,mean_r_2)
    #get nearest pick arm
    if mean_l_1 < mean_r_1:
        co_ords_left[0][0],co_ords_left[0][1],co_ords_left[0][2] = x1_l,y1_l,rad1
        if mean_l_2 < mean_r_2 or abs(mean_l_2 - mean_r_2) < 100: #means its just a normal arm
            co_ords_left[1][0],co_ords_left[1][1],co_ords_left[1][2] = x2_l,y2_l,rad2
            delay_r = 4
        else: #means that right arm is closer to place, which means rewrite pick and place to put in garenteed safe(technically invisible to robot so no parts should be there)
            co_ords_left[1][0],co_ords_left[1][1],co_ords_left[1][2] = safe_x,safe_y,0
            delay_r = 2 #wait for arm to place then move
            co_ords_right[0][0],co_ords_right[0][1],co_ords_right[0][2] = safe_x,safe_y,0
            co_ords_right[1][0],co_ords_right[1][1],co_ords_right[1][2] = x2_r,y2_r,rad2
    else:
        co_ords_right[0][0],co_ords_right[0][1],co_ords_right[0][2] = x1_r,y1_r,rad1
        if mean_l_2 > mean_r_2 or abs(mean_l_2 - mean_r_2) < 100: #means its just a normal arm
            co_ords_right[1][0],co_ords_right[1][1],co_ords_right[1][2] = x2_r,y2_r,rad2
            delay_l = 4
        else: #means that left arm is closer to place, which means rewrite pick and place to put in garenteed safe(technically invisible to robot so no parts should be there)
            co_ords_right[1][0],co_ords_right[1][1],co_ords_right[1][2] = safe_x,safe_y,0
            delay_l = 2 #wait for arm to place then move
            co_ords_left[0][0],co_ords_left[0][1],co_ords_left[0][2] = safe_x,safe_y,0
            co_ords_left[1][0],co_ords_left[1][1],co_ords_left[1][2] = x2_l,y2_l,rad2
    return co_ords_left,delay_l,co_ords_right,delay_r

def dual_arm_pick_and_place(frame,calib_left,calib_right,target_point,pick_1,place_1,pick_2,place_2): #Order by arm with left arm being 2
    print(pick_1,place_1,pick_2,place_2)
    order = ['square peg','circle peg','Pivot','Pendulum','base']
    try:
        safety = 150 #mm, to prevent early stopping
        co_ords_left = [[0,0,0],[0,0,0]]
        co_ords_right = [[0,0,0],[0,0,0]]
        delay_l = 0
        delay_r = 0 #R is always primary ar
        #Find the nearest to each arm
        lx, ly = robot_to_pixel(70,220,calib_left)
        rx, ry = robot_to_pixel(70,-220,calib_right)
        x,y = robot_to_pixel(400,0,calib_right)
        _, bx,by,_ = vision.get_nearest_match_coords(frame,x,y,target_point)
        bx_l,by_l = robot_to_pixel(bx,by,calib_left)
        bx_r,by_r = robot_to_pixel(bx,by,calib_right)
        mx_l = (bx_l + lx) / 2
        my_l = (by_l + ly) / 2
        mx_r = (bx_r + rx) / 2
        my_r = (by_r + ry) / 2
        status_l_1, x1_px_l, y1_px_l, rad1_l = vision.get_nearest_match_coords(frame,lx,ly,pick_1)
        status_l_2, x2_px_l, y2_px_l, rad2_l = vision.get_nearest_match_coords(frame,mx_l,my_l,place_1)
        status_l = status_l_1 if status_l_1 == status_l_2 else 0
        status_r_1, x1_px_r, y1_px_r, rad1_r = vision.get_nearest_match_coords(frame,rx,ry,pick_2)
        status_r_2, x2_px_r, y2_px_r, rad2_r = vision.get_nearest_match_coords(frame,mx_r,my_r,place_2)
        status_r = status_r_1 if status_r_1 == status_r_2 else 0
        #Do the pick and place
        if status_l == 2:
            x1_l,y1_l = pixel_to_robot(x1_px_l, y1_px_l, calib_left, 0,0)
            x2_l,y2_l = pixel_to_robot(x2_px_l, y2_px_l, calib_left, 5,0) #Base near left
            co_ords_left[0][0],co_ords_left[0][1],co_ords_left[0][2] = x1_l,y1_l,rad1_l
            co_ords_left[1][0],co_ords_left[1][1],co_ords_left[1][2] = x2_l,y2_l,rad2_l
        else:
            delay_l = 4
        if status_r == 2:
            x1_r,y1_r = pixel_to_robot(x1_px_r, y1_px_r, calib_right, 0,0) #target near right
            x2_r,y2_r = pixel_to_robot(x2_px_r, y2_px_r, calib_right, 5,0) #Base near right
            co_ords_right[0][0],co_ords_right[0][1],co_ords_right[0][2] = x1_r,y1_r,rad1_r
            co_ords_right[1][0],co_ords_right[1][1],co_ords_right[1][2] = x2_r,y2_r,rad2_r
        else:
            delay_r = 4
        #Now check for delay blocks(halt right arm by default)
        print("delay calcuatlion")
        if delay_l != 4 and delay_r != 4:
            if vision.pythagorous(co_ords_left[1][0],co_ords_left[1][1],co_ords_right[0][0],co_ords_right[0][1]) < safety  or vision.pythagorous(co_ords_left[0][0],co_ords_left[0][1],co_ords_right[1][0],co_ords_right[1][1]) < safety: #If crossover
                delay_l = 2
            elif vision.pythagorous(co_ords_left[0][0],co_ords_left[0][1],co_ords_right[0][0],co_ords_right[0][1]) < safety : #If pegs are too close
                delay_l =1 #Wait for pick, then do
            elif vision.pythagorous(co_ords_left[1][0],co_ords_left[1][1],co_ords_right[1][0],co_ords_right[1][1]) < safety : #If pegs are too close and not already waiting
                delay_l = 3 #Does pick as thats clear
        #Decision logic positions(make it so assembly is based first on part, then by arm with right priority)
        l_score = 0
        r_score = 0
        t_count = 0
        for item in order:
            if item == pick_1:
                l_score = t_count
            if item == pick_2:
                r_score = t_count
            t_count += 1
        if l_score < r_score: #means when left should be first, swap them
            delay_r = delay_l
            delay_l = 0
        return co_ords_left,delay_l,co_ords_right,delay_r
    except Exception:
        raise

def decision_between_functions(frame,calib_left,calib_right,state): #This already assumes order
    print(frame,calib_left,calib_right,state)
    pick_1,place_1,pick_2,place_2 = state[1],state[2],state[4],state[5]
    shift_1,shift_2 = state[3],state[5]
    target_point = state[0]
    x,y = robot_to_pixel(400,0,calib_right)
    _, bx,by,_ = vision.get_nearest_match_coords(frame,x,y,target_point)
    bx_l,by_l = robot_to_pixel(bx,by,calib_left)
    bx_r,by_r = robot_to_pixel(bx,by,calib_right)
    print(bx_l,by_l,bx_r,by_r)
    print("Deciding")
    lx, ly = robot_to_pixel(70,220,calib_left)
    rx, ry = robot_to_pixel(70,-220,calib_right)
    mx_l = (bx_l + lx) / 2
    my_l = (by_l + ly) / 2
    mx_r = (bx_r + rx) / 2
    my_r = (by_r + ry) / 2
    print(f"Left Arm Home Pixel Map: ({lx}, {ly})")
    print(f"Right Arm Home Pixel Map: ({rx}, {ry})")
    status_l_11, x1_px_l_1, y1_px_l_1, rad1_l_1 = vision.get_nearest_match_coords(frame,lx,ly,pick_1)
    status_l_12, x2_px_l_1, y2_px_l_1, rad2_l_1 = vision.get_nearest_match_coords(frame,mx_l,my_l,place_1)
    status_l_1 = status_l_11 if status_l_11 == status_l_12 else 0
    status_r_11, x1_px_r_1, y1_px_r_1, rad1_r_1 = vision.get_nearest_match_coords(frame,rx,ry,pick_1)
    status_r_12, x2_px_r_1, y2_px_r_1, rad2_r_1 = vision.get_nearest_match_coords(frame,mx_r,my_r,place_1)
    status_r_1 = status_r_11 if status_r_11 == status_r_12 else 0
    status_l_21, x1_px_l_2, y1_px_l_2, rad1_l_2 = vision.get_nearest_match_coords(frame,lx,ly,pick_2)
    status_l_22, x2_px_l_2, y2_px_l_2, rad2_l_2 = vision.get_nearest_match_coords(frame,mx_l,my_l,place_2)
    status_l_2 = status_l_21 if status_l_21 == status_l_22 else 0
    status_r_21, x1_px_r_2, y1_px_r_2, rad1_r_2 = vision.get_nearest_match_coords(frame,rx,ry,pick_2)
    status_r_22, x2_px_r_2, y2_px_r_2, rad2_r_2 = vision.get_nearest_match_coords(frame,mx_r,my_r,place_2)
    status_r_2 = status_r_21 if status_r_21 == status_r_22 else 0
    print(status_l_1,status_l_2,status_r_1,status_r_2)
    print(x1_px_l_1, y1_px_l_1, rad1_l_1, x2_px_l_1, y2_px_l_1, rad2_l_1)
    print(x1_px_r_1, y1_px_r_1, rad1_r_1, x2_px_r_1, y2_px_r_1, rad2_r_1)
    print(x1_px_l_2, y1_px_l_2, rad1_l_2, x2_px_l_2, y2_px_l_2, rad2_l_2)
    print(x1_px_r_2, y1_px_r_2, rad1_r_2, x2_px_r_2, y2_px_r_2, rad2_r_2)
    if (status_l_1 == 2 and status_r_1 == 2) and not (status_l_2 == 2 and status_r_2 == 2): #Means only target one detected, target 2 must never do pick and place out of order
        print("Missing target:Long reaching for target one only")
        a,b,c,d = long_reach(frame,calib_left,calib_right,target_point,pick_1,place_1)
        return a,b,c,d,pick_1,pick_1  #Can do single arm fine
    elif (status_l_1 == 2 and status_r_1 == 2) and (status_l_2 == 2 and status_r_2 == 2): #means both detected fine
        print("dual detections made")
        #GET means for each position then lock it in.
        pick1_robot_l_x, pick1_robot_l_y = pixel_to_robot(x1_px_l_1, y1_px_l_1, calib_left, 0, 0)
        place1_robot_l_x, place1_robot_l_y = pixel_to_robot(x2_px_l_1, y2_px_l_1, calib_left, 5, 0)
        
        pick2_robot_r_x, pick2_robot_r_y = pixel_to_robot(x1_px_r_2, y1_px_r_2, calib_right, 0, 0)
        place2_robot_r_x, place2_robot_r_y = pixel_to_robot(x2_px_r_2, y2_px_r_2, calib_right, 5, 0)
        arm_pick_1 =  "RIGHT" if vision.pythagorous(70, -220, pick1_robot_l_x, pick1_robot_l_y) < vision.pythagorous(70, 220, pick1_robot_l_x, pick1_robot_l_y) else "LEFT"
        arm_place_1 = "RIGHT" if vision.pythagorous(70, -220, place1_robot_l_x, place1_robot_l_y) < vision.pythagorous(70, 220, place1_robot_l_x, place1_robot_l_y) else "LEFT"
        arm_place_1 = arm_place_1 if abs(vision.pythagorous(70, -220, place1_robot_l_x, place1_robot_l_y) - vision.pythagorous(70, 220, place1_robot_l_x, place1_robot_l_y)) > 150 else arm_pick_1 #negate difference if under 100mm
        arm_pick_2 =  "RIGHT" if vision.pythagorous(70, -220, pick2_robot_r_x, pick2_robot_r_y) < vision.pythagorous(70, 220, pick2_robot_r_x, pick2_robot_r_y) else "LEFT"
        arm_place_2 = "RIGHT" if vision.pythagorous(70, -220, place2_robot_r_x, place2_robot_r_y) < vision.pythagorous(70, 220, place2_robot_r_x, place2_robot_r_y) else "LEFT"
        arm_place_2 = arm_place_2 if abs(vision.pythagorous(70, -220, place2_robot_r_x, place2_robot_r_y) - vision.pythagorous(70, 220, place2_robot_r_x, place2_robot_r_y)) > 150 else arm_pick_2 #negate difference if under 150mm
        print(arm_pick_1,arm_place_1,arm_pick_2,arm_place_2)
        #Todo:Add quick fix for arm placement so its not a flat line, but an area
        if arm_pick_1 == arm_place_1 and arm_pick_2 == arm_place_2 and arm_pick_1 != arm_pick_2: #If both arms are different and theres no crossover at all
            print("Dual arm mode selected")
            if arm_pick_1 == "LEFT":
                a,b,c,d = dual_arm_pick_and_place(frame,calib_left,calib_right,target_point,pick_1,place_1,pick_2,place_2)
                return a,b,c,d,pick_1,pick_2
            else: #Means arms are swapped
                a,b,c,d = dual_arm_pick_and_place(frame,calib_left,calib_right,target_point,pick_2,place_2,pick_1,place_1)
                return a,b,c,d,pick_2,pick_1
        else:
            print("Long reaching for target one only")
            a,b,c,d = long_reach(frame,calib_left,calib_right,target_point,pick_1,place_1)
            return a,b,c,d,pick_1,pick_1 #Do either single arm or long reach on first object only to not distrupt order of operations
    else: #No detections or only target 2, fail it
        return None,4,None,4,None,None

def load_homography_matrix(arm: str) -> np.ndarray:
    """Loads the 3x3 Homography matrix for the specified arm ('Left' or 'Right')."""
    filename = f"calibration_{arm}.json"
    try:
        with open(filename, "r") as f:
            data = json.load(f)
            return np.array(data["H"], dtype=np.float32)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Calibration file '{filename}' not found! Run Calibration.py first."
        )

def demo_assembly(robot_ip: str, camera_index: int, speed: str):
    # Methods
    # dual-Both arms move to their targets simultaneously
    # Long reach-one arm picks and then places in a neutral position, so the other arm can grab and place due to it being closer, also handles one arm easily
    
    # Assembly state register, errors in spelling match errors in data_config
    state = [["base","square peg","square peg hole","x","square peg","square peg hole","x"],
             ["2 part assemby","square peg","square peg hole","x","circle peg","circle peg hole","x"],
             ["3 Part assembly","circle peg","circle peg hole","x","circle peg","circle peg hole","x"],
             ["4 part assembly","circle peg","circle peg hole","x","Pivot","Pivot base hole","x"],
             ["5 part assembly","Pivot","Pivot base hole","x","Pendulum","5 part assembly","pivot pendulum hole"],
             ["6 part assembly","Pendulum","6 part assembly","pivot pendulum hole","base","6 part assembly","base_shift"],
             ["7 part assembly","base","7 part assembly","base_shift","none","none","x"],
             ["completed assembly","none","none","none","none","none","none"]]
    hmap = [["square peg",50,50],
            ["circle peg",50,50],
            ["Pivot",50,50],
            ["Pendulum",40,60],
            ["base",36,70]]
    client = ABBRWSClient(robot_ip)
    cap = None
    
    try:
        calib_right = load_calibration("Right")
        calib_left = load_calibration("Left")
    except (FileNotFoundError, ValueError) as e:
        log.error("Calibration error: %s", e)
        sys.exit(1)
        
    frame = get_new_caputre(camera_index)
    status, detections = vision.get_capture(frame, True, 0)
    target_tasks = {}
    target_tasks["LEFT"]  = TASKS_MAIN["LEFT"]
    target_tasks["RIGHT"] = TASKS_MAIN["RIGHT"]
    if status != 2:
        log.error("Intitial frame failed detections")
        sys.exit(1)
    
    try:
        run = True
        f = 0
        while run:
            f += 2
            detected_classes = [item['class'] for item in detections] if detections else []
            highest_state = "none"
            for i in range(8):
                log.warning(state[i][0])
                if state[i][0] in detected_classes:
                    highest_state = state[i][0]
                    p_ref = i
            if highest_state == "none":
                log.error("Invalid state")
                sys.exit(1)
            elif "completed assembly" == highest_state:
                log.info("Assembly is complete")
                run = False
            else:
                log.info(highest_state)
                #co_ords_left, delay_l, co_ords_right, delay_r = long_reach(frame, calib_left, calib_right)
                log.info("Getting co-ords")
                co_ords_left, delay_l, co_ords_right, delay_r,left_target,right_target = decision_between_functions(detections,calib_left,calib_right,state[p_ref])
                # Inside main.py -> demo_assembly loop (around target assignment):

                # 1. Apply Pendulum Offset Adjustment for Placing
                for target, coords, calib in [
                    (left_target, co_ords_left, calib_left),
                    (right_target, co_ords_right, calib_right)
                ]:
                    if target == "Pendulum":
                        status, merged = 2,detections
                        if status == 2:
                            pend_px, hole_px = vision.get_pendulum_and_hole_coords(merged)
                            
                            if pend_px and hole_px:
                                # Convert both absolute pixel points to robot space (mm)
                                pend_rx, pend_ry = pixel_to_robot(pend_px[0], pend_px[1], calib, 0, 0)
                                hole_rx, hole_ry = pixel_to_robot(hole_px[0], hole_px[1], calib, 0, 0)
                                
                                # Calculate the displacement vector from Pendulum to Hole in robot coordinates
                                offset_x = hole_rx - pend_rx
                                offset_y = hole_ry - pend_ry
                                
                                # Apply offset to the placement target coordinates
                                coords[1][0] -= offset_x - 5
                                coords[1][1] += offset_y
                    
                # 2. Apply Base Thinnest Point Shift for Pick & Place
                if left_target == "base" or right_target == "base":
                    status, merged = 2, detections
                    base_item = next((item for item in merged if item["class"] == "base"), None)
                    target_item = next((item for item in merged if item["class"] == state[p_ref][0]), None)

                    if base_item:
                        # Determine active arm and load its specific Homography matrix
                        active_arm = "Left" if left_target == "base" else "Right"
                        H = load_homography_matrix(active_arm)  # <-- Fixes "name 'H' is not defined"

                        # 1. Base centroid in Pixels
                        px_center_1 = base_item["x"]
                        py_center_1 = base_item["y"]
                        px_center_2 = target_item["x"]
                        py_center_2 = target_item["y"]

                        # 2. Pixel shift distance
                        shift_px_1 = -15 if active_arm == "Left" else -15
                        shift_px_2 = -15.0 if p_ref != 6 else -30.0
                        shift_px_2 = shift_px_2 if  active_arm == "Left" else -shift_px_2 

                        # 3. Get vector shift in image space
                        dx_px_1, dy_px_1 = vision.get_thinnest_point_offset(
                            base_item, shift_dist_px=shift_px_1
                        )
                        dx_px_2, dy_px_2 = vision.get_thinnest_point_offset(
                            base_item, shift_dist_px=shift_px_2
                        )

                        # 4. Create shifted target pixel coordinate array
                        target_px_1 = np.array(
                            [[[px_center_1 + dx_px_1, py_center_1 + dy_px_1]]], dtype=np.float32
                        )

                        target_px_2 = np.array(
                            [[[px_center_2 + dx_px_2, py_center_2 + dy_px_2]]], dtype=np.float32
                        )

                        # 5. Transform through Homography Matrix (H) -> Robot (X, Y) in mm
                        robot_target_mm = cv2.perspectiveTransform(target_px_1, H)[0][0]
                        rx_target_1, ry_target_1 = float(robot_target_mm[0]), float(
                            robot_target_mm[1]
                        )
                        robot_target_mm = cv2.perspectiveTransform(target_px_2, H)[0][0]
                        rx_target_2, ry_target_2 = float(robot_target_mm[0]), float(
                            robot_target_mm[1]
                        )

                        # 6. Assign transformed robot coordinates
                        print(co_ords_left,co_ords_right)
                        if left_target == "base":
                            co_ords_left[0][0] = rx_target_1  # Pick X
                            co_ords_left[0][1] = ry_target_1  # Pick Y
                            co_ords_left[1][0] = rx_target_2  # Place X
                            co_ords_left[1][1] = ry_target_2  # Place Y

                        if right_target == "base":
                            co_ords_right[0][0] = rx_target_1
                            co_ords_right[0][1] = ry_target_1
                            co_ords_right[1][0] = rx_target_2
                            co_ords_right[1][1] = ry_target_2
                        print(co_ords_left,co_ords_right)
                
                print(left_target,right_target)
                if left_target == right_target: #For dual arm
                    print("")
                    arm = "L" if delay_l == 0 else "R"
                    print(arm)
                    if arm == "L":
                        co_ords_right[0][2] = co_ords_left[1][2]
                    else:
                        co_ords_left[0][2] = co_ords_right[1][2]

                # --- ACQUIRE MASTERSHIP SINGLE BLOCK ---
                log.info("Requesting mastership for system deployment...")
                client.request_mastership()
                client.set_motors_on()

                # Load global synchronization file across target tasks
                # Sync module must be uploaded to $HOME before it can be loaded into any task
                client.upload_file_to_robot(f"./{sync_config['module_file']}", sync_config['module_file'])
                for task in sync_config["tasks"]:
                    #client.unload_all_sys_modules(task)
                    client.load_sys(task, sync_config['module_file'])
                    
                # Configure left and right motion paths
                for side, config in target_tasks.items():
                    log.info(f"Configuring {side} Arm ({config['task_name']})...")
                    
                    # Upload local RAPID files to the controller
                    client.upload_file_to_robot(f"./{config['module_file']}", config['module_file'])
                    
                    # Unload old module memory spaces and bind updated module tracks
                    client.unload_all_modules(config['task_name'])
                    client.load_module(config['task_name'], config['module_file'])

                log.info("Resetting program pointer...")
                client.reset_program_pointer()
                
                # --- RELEASE MASTERSHIP TO EMIT SYMBOL UPDATES ---
                client.release_mastership()
                h1 = [50,50]
                h2 = [50,50]
                t = 0
                for item in hmap:
                    if item[0] == left_target:
                        h1 = [hmap[t][1],hmap[t][2]]
                    if item[0] == right_target:
                        h2 = [hmap[t][1],hmap[t][2]]
                    t+=1
                print(h1,h2)
                log.info('Setting targets')
                if co_ords_left is not None:
                    client.set_target('L', 'pick', co_ords_left[0][0], co_ords_left[0][1], h1[0], co_ords_left[0][2],left_target,p_ref)
                    client.set_target('L', 'place', co_ords_left[1][0], co_ords_left[1][1], h1[1], co_ords_left[1][2],left_target,p_ref)
                
                if co_ords_right is not None:
                    client.set_target('R', 'pick', co_ords_right[0][0], co_ords_right[0][1], h2[0], co_ords_right[0][2],right_target,p_ref)
                    # FIX: Changed target indices from [0] to [1] so the right arm places at its place coordinates
                    client.set_target('R', 'place', co_ords_right[1][0], co_ords_right[1][1], h2[1], co_ords_right[1][2],right_target,p_ref)
                
                # --- INJECT ROUTINE COORDINATION VARIABLES ---
                log.info('Setting delays')
                print(delay_l,delay_r)
                
                # FIX: Explicitly cast integer values to strings to prevent string-payload parsing exceptions
                client.set_rapid_variable(
                    task="T_ROB_L", 
                    module="PickAndPlaceLeft", 
                    symbol_name="wait_for", 
                    value_string=str(delay_l)
                )
                client.set_rapid_variable(
                    task="T_ROB_R", 
                    module="PickAndPlaceRight", 
                    symbol_name="wait_for", 
                    value_string=str(delay_r)
                )

                #Set speed
                try:
                    if speed == "LightSpeed":
                        print("No, no no, Light speed is too slow, we need to go ludacrous speed")
                        speed = "v1500"
                    elif speed == "v1500":
                        print("ABB Robot, they gone to plaid")
                    else:
                        speed_i = int(speed.replace("v",""))
                        if speed_i < 50:
                            speed = "v50"
                        elif speed_i > 1000:
                            speed = "v1500"
                except:
                    speed = "v100"
                print(speed)
                speed_i = int(speed.replace("v",""))
                speed_t = [speed_i, min(500, max(50, speed_i* 0.5)),5000,1000]
                client.set_rapid_variable(
                    task="T_ROB_L", 
                    module="PickAndPlaceLeft", 
                    symbol_name="speed", 
                    value_string=str(speed_t)
                )
                client.set_rapid_variable(
                    task="T_ROB_R", 
                    module="PickAndPlaceRight", 
                    symbol_name="speed", 
                    value_string=str(speed_t)
                )
                
                log.info("Starting Dual-Arm RAPID program execution...")
                client.request_mastership()
                client.start_rapid_program()
                client.wait_for_completion()
                try:
                    client.release_mastership()
                except:
                    pass
                
                frame = get_new_caputre(camera_index)
                status, detections = vision.get_capture(frame, True, f)
            
    except Exception as e:
        log.error(f"An error occurred during robot deployment: {e}")
    finally:
        if 'client' in locals():
            try:
                client.release_mastership()
            except:
                pass

def main():
    parser = argparse.ArgumentParser(description="ABB Dual-Arm Robot Vision Pick Controller")
    parser.add_argument("--robot-ip",  default="192.168.125.1", help="IP address of the ABB robot service port")
    parser.add_argument("--camera",    type=int, default=0, help="OpenCV camera index (default 0)")
    parser.add_argument("--dry-run",   action="store_true", help="Run vision only, do not move the robot")
    parser.add_argument("--reset",     action="store_true", help="Move the arms to the home position")
    parser.add_argument("--pick_place_test", type=str,default="N", help="Run a single arm pick and place using that specific arm")
    parser.add_argument("--speed",type=str,default="v100",help="Set the speed of the robot using v[number] up to 1500")
    args = parser.parse_args()
    if args.pick_place_test == "N" and not args.reset and not args.dry_run:
        log.info("DOING FULL ASSEMBLY")
        demo_assembly(args.robot_ip, args.camera, args.speed)
    else:
        log.info("Doing staged")
        demo_load(args.robot_ip, args.camera, args.dry_run, args.reset,args.pick_place_test)

if __name__ == "__main__":
    main()