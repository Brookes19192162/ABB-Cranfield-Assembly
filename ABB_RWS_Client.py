import requests
from requests.auth import HTTPDigestAuth
import time
import re
import xml.etree.ElementTree as ET
import math

class ABBRWSClient:
    def __init__(self, robot_ip="192.168.125.1"):
        self.base_url = f"http://{robot_ip}"
        self.auth = HTTPDigestAuth("Default User", "robotics")
        self.session = requests.Session()
        self.session.auth = self.auth

    def get_controller_state(self) -> str:
        r = self.session.get(f"{self.base_url}/rw/panel/ctrlstate",
                             headers={"Accept": "application/xhtml+xml"})
        r.raise_for_status()
        match = re.search(r'class="ctrlstate">([^<]+)<', r.text)
        return match.group(1) if match else "unknown"

    def request_mastership(self):
        r = self.session.post(f"{self.base_url}/rw/mastership/rapid",
                              params={"action": "request"},
                              headers={"Content-Type": "application/x-www-form-urlencoded"})
        r.raise_for_status()
        print("[✓] Mastership acquired")

    def release_mastership(self):
        r = self.session.post(f"{self.base_url}/rw/mastership/rapid",
                              params={"action": "release"},
                              headers={"Content-Type": "application/x-www-form-urlencoded"})
        r.raise_for_status()
        print("[✓] Mastership released")

    def upload_file_to_robot(self, local_path: str, remote_filename: str):
        url = f"{self.base_url}/fileservice/$HOME/{remote_filename}"
        with open(local_path, "rb") as f:
            content = f.read()
        r = self.session.put(url, data=content,
                             headers={"Content-Type": "application/octet-stream"})
        r.raise_for_status()
        print(f"[✓] File uploaded → $HOME/{remote_filename}")

    def unload_all_modules(self, task: str):
        print("Unloading current modules")
        modules_url = f"{self.base_url}/rw/rapid/modules?task={task}"
        r = self.session.get(modules_url)
        r.raise_for_status()
        try:
            root = ET.fromstring(r.text)
        except ET.ParseError as e:
            print(f"[✗] Failed to parse XML response from controller: {e}")
            return
        modules_to_unload = []
        for li in root.iter('{http://www.w3.org/1999/xhtml}li'):
            if li.get('class') == 'rap-module-info-li':
                name_span = li.find(".//{http://www.w3.org/1999/xhtml}span[@class='name']")
                type_span = li.find(".//{http://www.w3.org/1999/xhtml}span[@class='type']")
                
                if name_span is not None and type_span is not None:
                    mod_name = name_span.text
                    mod_type = type_span.text
                    
                    # CRITICAL: Only clear Program Modules (ProgMod). 
                    # Wiping System Modules (SysMod) like BASE or user will crash the RAPID task state.
                    if mod_type == "ProgMod":
                        modules_to_unload.append(mod_name)

        if not modules_to_unload:
            print(f"[-] No user program modules found to unload in task '{task}'.")
            return
        try:
            for module_name in modules_to_unload:
                unload_url = f"{self.base_url}/rw/rapid/tasks/{task}?action=unloadmod"
                
                unload_res = self.session.post(
                    unload_url,
                    data={"module": module_name}
                )
                
                if unload_res.status_code in (200, 204):
                    print(f"[✓] Dynamically wiped '{module_name}' from '{task}'")
                else:
                    print(f"[✗] Couldn't unload '{module_name}'. Status: {unload_res.status_code}")

            print(f"[*] Found {len(modules_to_unload)} program modules to clear: {modules_to_unload}")
        except:
            print(f"[✗] Couldn't unload any modules.")
            raise Exception

    def load_module(self, task: str, remote_filename: str):
        r = self.session.post(f"{self.base_url}/rw/rapid/tasks/{task}?action=loadmod",
                              data={"modulepath": f"$HOME/{remote_filename}", "replace": "true"},
                              headers={"Content-Type": "application/x-www-form-urlencoded"})
        r.raise_for_status()
        print(f"[✓] Module loaded into task '{task}'")
    
    def load_sys(self, task: str, remote_filename: str):
        """
        Safely unloads an existing 'SyncData' module if present, 
        then loads the updated system module into a specific RAPID task.
        """
        # 1. Attempt to force-evict old 'SyncData' if it exists
        unload_url = f"{self.base_url}/rw/rapid/tasks/{task}?action=unloadmod"
        unload_payload = {"module": "SyncData"} 
        
        # CRITICAL: This try/except block stops the 403 or 404 from crashing your deployment
        try:
            r = self.session.post(unload_url, data=unload_payload)
            # Only raise if it's an error we care about; but since we want to skip 
            # both 403 (locked) and 404 (doesn't exist), we catch the exception below.
            r.raise_for_status()
            print(f"[*] Pre-cleared existing 'SyncData' from task '{task}'")
        except Exception:
            # Silently absorb the 403 Forbidden / 404 Not Found error
            # This allows the controller to move right into overwriting via step 2
            pass

        # 2. Load the fresh system module over the top
        load_url = f"{self.base_url}/rw/rapid/tasks/{task}?action=loadmod"
        load_payload = {
            "modulepath": f"$HOME/{remote_filename}", 
            "replace": "true"
        }
        
        r = self.session.post(
            load_url,
            data=load_payload,
            headers={"Content-Type": "application/x-www-form-urlencoded"}
        )
        r.raise_for_status()
        print(f"[✓] System module loaded into task '{task}'")

    def reset_program_pointer(self, task: str = None):
        """
        Resets the program pointer to main.
        """
        if task:
            url = f"{self.base_url}/rw/rapid/tasks/{task}?action=resetpp"
            # Task-specific endpoint does not take parameters; pass completely empty string data
            r = self.session.post(url, data="", headers={"Content-Type": "application/x-www-form-urlencoded"})
            target = f"for task '{task}'"
        else:
            url = f"{self.base_url}/rw/rapid/execution?action=resetpp"
            # Global execution requires no form payload data body
            r = self.session.post(url, data="", headers={"Content-Type": "application/x-www-form-urlencoded"})
            target = "globally for all tasks"

        r.raise_for_status()
        print(f"[✓] Program pointer reset to main {target}")
    
    def set_program_pointer(self, pointer: str, task: str = None):
        if pointer is None:
            print("[→] No pointer set, resetting to main")
            self.reset_program_pointer(task)
            return
        
        url = f"{self.base_url}/rw/rapid/tasks/{task}?action=setpp" if task else f"{self.base_url}/rw/rapid/execution?action=setpp"
        r = self.session.post(
            url,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            data={"routine": pointer}
        )
        r.raise_for_status()
        target = f"in task '{task}'" if task else "globally"
        print(f"[✓] Program pointer set to: {pointer} {target}")

    def set_motors_on(self):
        state = self.get_controller_state()
        if state == "motoron":
            print("[→] Motors are already on")
            return
        r = self.session.post(f"{self.base_url}/rw/panel/ctrlstate",
                              data={"ctrl-state": "motoron"},
                              headers={"Content-Type": "application/x-www-form-urlencoded"})
        r.raise_for_status()
        time.sleep(1)
        print("[✓] Motors active and online")
    
    def start_rapid_program(self):
        r = self.session.post(f"{self.base_url}/rw/rapid/execution?action=start",
                              data={"regain": "continue", "execmode": "continue", "cycle": "once",
                                    "condition": "none", "stopatbp": "disabled", "alltaskbytsp": "false"},
                              headers={"Content-Type": "application/x-www-form-urlencoded"})
        r.raise_for_status()
        print("[✓] RAPID Execution started for active tasks")

    def set_target(self, arm, mode, x, y, z, a, target,step):
        """
        Sets the pick target for a specified YuMi arm.
        :param arm: 'L' or 'left' for Left arm, 'R' or 'right' for Right arm.
        """
        # Normalize arm input
        arm_upper = str(arm).upper()
        if (target == "base" and mode == "pick") or (target == "Pendulum" and mode == "place") or (target == "base" and mode == "place" and step == 5):
            a = a + math.pi/2
        a = abs(a)
        print(a)
        if arm_upper in ['R', 'RIGHT']:
            task = "T_ROB_R"
            orient = f"[0, {-math.cos(a/2)},{math.sin(a/2)}, 0]" # Straight down for Right Arm
            cf = "[1, 2, -2, 3]" 
            mod_arm = "Right"     
            ex = -109       # Calib data (update from FlexPendant if needed)
        elif arm_upper in ['L', 'LEFT']:
            task = "T_ROB_L"
            a = -a
            orient = f"[0, {-math.cos(a/2)},{math.sin(a/2)}, 0]"  # NOTE: Verify on FlexPendant!Left arm 
                                            # often uses [0, 1, 0, 0] or [1, 0, 0, 0] 
                                            # depending on your tool frame (e.g. SmartGripper)
            cf = "[0, -1, 1, 4]"  
            mod_arm = "Left"
            ex = 109            # Calib data for Left Arm (update from FlexPendant)
        else:
            raise ValueError("Invalid arm specified. Use 'L' or 'R'.")

        extax = "9E9"
        value_str = (
            f"[[{x:.2f},{y:.2f},{z:.2f}],"
            f"{orient},"
            f"{cf},"
            f"[{ex},{extax},{extax},{extax},{extax},{extax}]]"
        )

        url = f"{self.base_url}/rw/rapid/symbol/data/RAPID/{task}/PickAndPlace{mod_arm}/{mode}_target"

        print(f"Writing {task} target value: {value_str}")
        
        self.request_mastership()
        try:
            r = self.session.post(
                f"{url}?action=set",
                data={"value": value_str},
                headers={"Content-Type": "application/x-www-form-urlencoded"}
            )
            r.raise_for_status()
            print(f"[✓] {task} {mode} target updated successfully")
        finally:
            self.release_mastership()

    def set_rapid_variable(self, task: str, module: str, symbol_name: str, value_string: str):
        """
        Updates the value of a RAPID variable/symbol within a specific task and module.
        """
        self.request_mastership()
        
        # FIX: Change {value_string} to {symbol_name} at the end of the URL path
        url = f"{self.base_url}/rw/rapid/symbol/data/RAPID/{task}/{module}/{symbol_name}"
        
        try:
            r = self.session.post(
                f"{url}?action=set",
                data={"value": value_string}, # This part is correct!
                headers={"Content-Type": "application/x-www-form-urlencoded"}
            )
            r.raise_for_status()
            print(f"[✓] Successfully injected {symbol_name} = {value_string} into {task}")
        finally:
            self.release_mastership()

    def get_rapid_variable(self, task: str, module: str, symbol_name: str) -> str:
        """
        Reads the value of a RAPID variable/symbol via ABB RWS GET request.
        """
        url = f"{self.base_url}/rw/rapid/symbol/data/RAPID/{task}/{module}/{symbol_name}"
        r = self.session.get(url)
        r.raise_for_status()

        root = ET.fromstring(r.text)
        for span in root.iter('{http://www.w3.org/1999/xhtml}span'):
            if span.get('class') == 'value':
                return span.text.strip('"')
                
        raise ValueError(f"Could not parse symbol value for {symbol_name}")

    def start_rapid_execution(self):
        """
        Sends a command to resume/start execution if stopped by collision or error.
        """
        url = f"{self.base_url}/rw/rapid/execution?action=start"
        try:
            self.request_mastership()
            self.session.post(
                url,
                data={"regain": "continue", "execmode": "continue"},
                headers={"Content-Type": "application/x-www-form-urlencoded"}
            )
        except Exception as e:
            print(f"[!] Warning during restart attempt: {e}")
        finally:
            self.release_mastership()

    def wait_for_completion(self, task="T_ROB_L", module="PickAndPlaceLeft", poll_interval=0.5):
        """
        Blocks until move_complete == 1 in RAPID. Automatically attempts to resume 
        execution if an interruption occurs while move_complete is 0.
        """
        print("[...] Monitoring RAPID move_complete flag...")

        while True:
            try:
                val_str = self.get_rapid_variable(task, module, "move_complete")
                val = float(val_str)

                if val == 1:
                    print("[✓] Movement complete flag received (move_complete = 1).")
                    break
                else:
                    # If execution stopped (e.g. motion supervision hit), trigger restart
                    exec_url = f"{self.base_url}/rw/rapid/execution"
                    r = self.session.get(exec_url)
                    if r.status_code == 200:
                        root = ET.fromstring(r.text)
                        for span in root.iter('{http://www.w3.org/1999/xhtml}span'):
                            if span.get('class') == 'ctrlexecstate' and span.text == 'stopped':
                                print("[!] Controller state 'stopped' while move_complete = 0. Attempting restart on input...")
                                input()
                                self.start_rapid_execution()
                                break

            except Exception as e:
                print(f"[!] Error checking symbol status: {e}")

            time.sleep(poll_interval)