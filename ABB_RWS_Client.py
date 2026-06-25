import requests
from requests.auth import HTTPDigestAuth
import time
import re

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

    def unload_module(self, task: str, module_name: str):
        r = self.session.post(f"{self.base_url}/rw/rapid/tasks/{task}?action=unloadmod",
                              data={"module": module_name},
                              headers={"Content-Type": "application/x-www-form-urlencoded"})
        if r.status_code not in (200, 204, 400):
            r.raise_for_status()
        print(f"[✓] Unloaded '{module_name}' from '{task}'")

    def load_module(self, task: str, remote_filename: str):
        r = self.session.post(f"{self.base_url}/rw/rapid/tasks/{task}?action=loadmod",
                              data={"modulepath": f"$HOME/{remote_filename}", "replace": "true"},
                              headers={"Content-Type": "application/x-www-form-urlencoded"})
        r.raise_for_status()
        print(f"[✓] Module loaded into task '{task}'")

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