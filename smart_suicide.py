import asyncio
import cv2
import numpy as np
from mavsdk import System
from mavsdk.offboard import (OffboardError, VelocityBodyYawspeed)
from ultralytics import YOLO

# --- CONFIGURATION ---
SEARCH_ALTITUDE = -10.0
SEARCH_SPEED = 2.0
MAX_DIVE_SPEED = 8.0
ALIGNMENT_THRESHOLD = 60  # Pixel error margin to trigger dive
DIVE_TRIGGER_AREA = 1000  # Minimum size to start diving

# --- COLOR SETTINGS (HSV) ---
# Currently set for BRIGHT RED. 
# If your cube is Blue, change to: Lower=[100, 150, 50], Upper=[140, 255, 255]
RED_LOWER1 = np.array([0, 120, 70])
RED_UPPER1 = np.array([10, 255, 255])
RED_LOWER2 = np.array([170, 120, 70])
RED_UPPER2 = np.array([180, 255, 255])

# GStreamer Pipeline
gst_str = (
    "udpsrc port=5600 ! "
    "application/x-rtp, payload=96 ! "
    "rtph264depay ! "
    "avdec_h264 ! "
    "videoconvert ! "
    "appsink drop=1"
)
class PIDController:
    def __init__(self, kp, ki, kd, max_val):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.max_val = max_val
        self.prev_error = 0
        self.integral = 0

    def compute(self, error, dt):
        self.integral += error * dt
        derivative = (error - self.prev_error) / dt
        output = (self.kp * error) + (self.ki * self.integral) + (self.kd * derivative)
        self.prev_error = error
        return max(min(output, self.max_val), -self.max_val)

async def run():
    # 1. SETUP YOLO MODEL (Auto-downloads 'yolov8n.pt' on first run - approx 6MB)
    print("-- Loading AI Model (YOLOv8)...")
    model = YOLO("yolov8n.pt") 
    
    # 2. SETUP CAMERA
    print("-- Opening Camera Feed...")
    cap = cv2.VideoCapture(gst_str, cv2.CAP_GSTREAMER)
    if not cap.isOpened():
        print("ERROR: Camera not detected.")
        return

    # 3. CONNECT TO DRONE
    drone = System()
    await drone.connect(system_address="udpin://127.0.0.1:14540")

    print("-- Waiting for Drone Connection...")
    async for state in drone.core.connection_state():
        if state.is_connected:
            print("-- Connected!")
            break

    print("-- Arming & Taking Off...")
    await drone.action.arm()
    await drone.action.takeoff()
    await asyncio.sleep(8)

    # 4. START OFFBOARD
    print("-- Starting Offboard Mode...")
    await drone.offboard.set_velocity_body(VelocityBodyYawspeed(0.0, 0.0, 0.0, 0.0))
    try:
        await drone.offboard.start()
    except OffboardError as error:
        print(f"Offboard failed: {error}")
        return

    # Climb to search altitude
    print(f"-- Climbing to {SEARCH_ALTITUDE}m...")
    await drone.offboard.set_velocity_body(VelocityBodyYawspeed(0.0, 0.0, -3.0, 0.0))
    await asyncio.sleep(5)

    # PID Controllers
    # Yaw controls turning (X-axis error)
    yaw_pid = PIDController(kp=0.15, ki=0.0, kd=0.05, max_val=40.0) 
    # Pitch controls forward/back (Y-axis error) to stay over target
    fwd_pid = PIDController(kp=0.01, ki=0.0, kd=0.01, max_val=5.0)

    cv2.namedWindow("AI Hunter View", cv2.WINDOW_NORMAL)
    
    print("-- HUNT MODE ENGAGED --")

    while True:
        # A. GET IMAGE
        ret, frame = cap.read()
        if not ret:
            await asyncio.sleep(0.01)
            continue

        height, width, _ = frame.shape
        center_x = width // 2
        center_y = height // 2

        # B. AI DETECTION (YOLO)
        # conf=0.4 means we need 40% confidence it's a car
        results = await asyncio.to_thread(model.predict, frame, conf=0.4, imgsz=320, verbose=False)
        target_found = False
        err_x = 0
        err_y = 0
        box_area = 0

        # Process detections
        for r in results:
            boxes = r.boxes
            for box in boxes:
                cls = int(box.cls[0])
                
                # Check if it is a Car (2), Bus (5), Truck (7) OR if you want custom logic
                # To detect a CUBE, you likely need a custom trained model or fallback to color.
                if cls in [2, 5, 7]: 
                    x1, y1, x2, y2 = box.xyxy[0]
                    cx = int((x1 + x2) / 2)
                    cy = int((y1 + y2) / 2)
                    
                    # Calculate errors (Difference between screen center and object center)
                    err_x = cx - center_x
                    err_y = cy - center_y # Positive means object is below center
                    
                    box_area = (x2 - x1) * (y2 - y1)
                    target_found = True
                    
                    # Draw UI
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 3)
                    cv2.line(frame, (center_x, center_y), (cx, cy), (255, 255, 0), 2)
                    cv2.putText(frame, "TARGET LOCKED", (int(x1), int(y1)-10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
                    
                    # Logic: We only target the first valid object we see to avoid confusion
                    break 
            if target_found: break

        # C. FLIGHT CONTROL LOGIC
        fwd_vel = 0.0
        down_vel = 0.0
        yaw_vel = 0.0

        if not target_found:
            # SEARCH MODE: Spin and move forward slowly
            fwd_vel = SEARCH_SPEED
            yaw_vel = 15.0 
            down_vel = 0.0 # Maintain Altitude
            
            # Reset PID errors so we don't snap when we find a target
            yaw_pid.prev_error = 0
            
            cv2.putText(frame, "STATUS: SEARCHING", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        else:
            # ATTACK MODE: Proportional Navigation
            
            # 1. Calculate Yaw (Turn Left/Right)
            yaw_vel = yaw_pid.compute(err_x, 0.1)

            # 2. Calculate Forward adjustment (Forward/Back)
            # We want the target in the center of Y axis too.
            # If target is at bottom of screen (err_y > 0), we need to fly forward less or back up.
            # Actually, for a dive, we usually just keep constant forward speed, 
            # but here we adjust to stay right on top of it.
            fwd_vel = 2.0 - (err_y * 0.005) # Basic speed + correction

            # 3. DYNAMIC DIVE SPEED
            # Logic: If we are horizontally aligned (X is close to 0), DIVE FAST.
            # If we are not aligned, slow down descent to allow time to turn.
            
            alignment = abs(err_x)
            
            if alignment < ALIGNMENT_THRESHOLD:
                # We are lined up! Full throttle down.
                down_vel = MAX_DIVE_SPEED
                cv2.putText(frame, "STATUS: !!! DIVING !!!", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
            else:
                # Not lined up. Descend slowly while turning.
                down_vel = 1.0 
                cv2.putText(frame, "STATUS: ALIGNING", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

        # D. IMPACT SAFETY CHECK
        # We check telemetry. If relative altitude is very low, we assume impact/landing.
        # Note: MAVSDK telemetry is an async generator, checking it inside a sync loop is tricky.
        # Here we rely on the loop speed. For critical impact, we can check visual size.
        
        if box_area > (width * height * 0.6): # Object fills 60% of screen
            print("-- VISUAL IMPACT IMMINENT - STOPPING --")
            # Break loop or kill motors
            await drone.action.kill()
            break

        # Send Commands
        await drone.offboard.set_velocity_body(
            VelocityBodyYawspeed(fwd_vel, 0.0, down_vel, yaw_vel)
        )

        # Display
        resized = cv2.resize(frame, (1280, 720))
        cv2.imshow("AI Hunter View", resized)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        
        await asyncio.sleep(0.05) # Update rate approx 20Hz

if __name__ == "__main__":
    asyncio.run(run())