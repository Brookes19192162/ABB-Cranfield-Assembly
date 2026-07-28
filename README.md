# ABB-Cranfield-Assembly
Control software for the ABB YuMI IRB 14000 Robot to allow it to build the cranfield assembly benchmark to verify the usability of the ABB robot's mechanical assembly abilities, as part of the project.

#### Please note
This program is designed to run on windows primarily, and has not been tested on non windows devices. The YOLO training however is primarily a unix based device operation.

## Physical requirements

You require for this program:

- ABB YuMi IRB 14000 robot equipped with smart grippers on both arms
- A Flex Pendant connected to the ABB YuMi for controls
- A PC capable of running windows
- A ethernet cable from the service port of the ABB Cranfield Assembly to the PC
- A webcamera placed on the ABB unit, connected to the PC for visual detection
- The Cranfield assembly itself(3d printed files included).

## How to set up the program:

### Python virtual machine and pulling the program

To get the program uploaded, clone into the working directory and set 

```powershell
git clone https://github.com/AdamJ2009/ABB-Cranfield-Assembly.git
python -m venv venv
venv/Scripts/activate
cd ABB-Cranfield-Assembly
pip install -r requirements.txt
```

### Calibration

For both arms, you need to calibrate the JSON file to allow for actual pickup to work as expected. 0 Means camera Index 0, which is the first webcam. If you have multiple, please see the connections on your computer.

#### Right Arm

```powershell
python Calibration.py 0 Right
```

#### Left Arm

```powershell
python Calibration.py 0 Left
```

#### Calibration procedure

To calibrate the ABB YuMi using this method, you need the following:

- The Flex Pendant set to manual mode
- The Square Peg from the 3d printed files

Once you have this you need to do the following:

1. Place the Square peg in an open view point.
2. Freeze the calibration wizard by pressing space.
3. Jog the robot until the grippers are over the square peg.
4. Record the flex pendant X and Y values on the terminal
5. Repeat steps 1-4 at minimum 4 times, preferably more.

This needs to be done for both arms.

#### Validate the calibration

Run this command to see if the camera has been connected properly with the co-ords to passover

```powershell
python CranfieldAssembly.py --camera 0 --dry-run
```
You should see that co-ordinates that are generated look similar to the co-ordinates you entered during calibration.

### Reset movement test

First see if the robot is connected to the default IP address

```powershell
ping 192.168.125.1
```

If you receive packet transfer, there is a connection to the robots default IP address, else find the connection in the windows connections and ping that one.

Set the ABB now to automatic mode, and run this program to get the arms in the correct home positions.

```powershell
python CranfieldAssembly.py --robot-ip 192.168.125.1 --reset
```

### Run the assembly

This program will now run the full assembly once set up, using your robot IP and Camera Index

```powershell
python CranfieldAssembly.py --robot-ip 192.168.125.1 --camera 0
```

