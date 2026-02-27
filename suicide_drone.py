import asyncio
import cv2
import numpy as np
from mavsdk import System
from mavsdk.offboard import (OffboardError, VelocityBodyYawspeed)

# --- CONFIGURATION ---
TARGET_ALTITUDE = -10.0  # Fly at 10m height
SEARCH_SPEED = 2.0       # Forward speed while searching
DIVE_SPEED = 8.0         # Speed when attacking
Kp_YAW = 0.2             # How fast to turn towards target

# GStreamer Pipeline (Same as the one that worked in your terminal)
gst_str = (
    "udpsrc port=5600 ! "
    "application/x-rtp, payload=96 ! "
    "rtph264depay ! "
    "avdec_h264 ! "
    "videoconvert ! "
    "appsink drop=1"
)

async def run():
    # 1. SETUP CAMERA
    print("-- Opening Camera Feed...")
    cap = cv2.VideoCapture(gst_str, cv2.CAP_GSTREAMER)
    if not cap.isOpened():
        print("ERROR: Camera not detected. Check GStreamer.")
        return

    # 2. CONNECT TO DRONE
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
    await asyncio.sleep(8) # Wait for takeoff

    # 3. START OFFBOARD MODE
    print("-- Switching to Hunt Mode...")
    await drone.offboard.set_velocity_body(VelocityBodyYawspeed(0.0, 0.0, 0.0, 0.0))
    try:
        await drone.offboard.start()
    except OffboardError as error:
        print(f"Offboard failed: {error}")
        return

    # Climb to hunting altitude
    await drone.offboard.set_velocity_body(VelocityBodyYawspeed(0.0, 0.0, -2.0, 0.0))
    await asyncio.sleep(5)

    # 4. MAIN LOOP (VISION + FLIGHT)
    print("-- SEARCHING FOR TARGET...")
    
    mission_state = "SEARCH" # SEARCH, TRACK, DIVE


    cv2.namedWindow("Hunter-Killer View", cv2.WINDOW_NORMAL) # Allows manual resizing
    cv2.resizeWindow("Hunter-Killer View", 1280, 720)        # Sets a larger default size

    while True:
        # A. GET IMAGE
        ret, frame = cap.read()
        if not ret:
            await asyncio.sleep(0.01)
            continue

        height, width, _ = frame.shape
        center_x = width // 2

        # B. IMAGE PROCESSING (Find Red)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Red has two ranges in HSV (0-10 and 170-180)
        mask1 = cv2.inRange(hsv, np.array([0, 120, 70]), np.array([10, 255, 255]))
        mask2 = cv2.inRange(hsv, np.array([170, 120, 70]), np.array([180, 255, 255]))
        mask = mask1 + mask2
        
        contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        target_found = False
        target_x = 0
        target_area = 0

        # Find the biggest red blob
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            target_area = cv2.contourArea(largest_contour)
            
            if target_area > 500: # Noise filter
                x, y, w, h = cv2.boundingRect(largest_contour)
                target_x = x + w // 2 # Center of the object
                target_found = True
                
                # Draw box on screen
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 3)
                cv2.putText(frame, "TARGET", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

        # C. FLIGHT LOGIC
        
        yaw_command = 0.0
        forward_velocity = 0.0
        down_velocity = 0.0

        if mission_state == "SEARCH":
            # Spin slowly and move forward looking for color
            forward_velocity = 1.0
            yaw_command = 10.0 # Spin 10 deg/s
            
            if target_found:
                print("-- TARGET SPOTTED! ENGAGING.")
                mission_state = "TRACK"

        elif mission_state == "TRACK":
            # Steer the drone to center the target
            error_x = target_x - center_x
            
            # Simple P-Controller for Yaw
            yaw_command = error_x * Kp_YAW
            forward_velocity = 2.0 # Close distance
            
            # If target is huge (we are close), DIVE!
            if target_area > 8000:
                print("-- TARGET LOCKED. DIVING!")
                mission_state = "DIVE"
            
            # If we lost it, go back to search
            if not target_found:
                mission_state = "SEARCH"

        elif mission_state == "DIVE":
            # Full speed ahead and down
            forward_velocity = 1.0
            down_velocity = DIVE_SPEED
            yaw_command = 0.0 # Keep straight
            
            # Check for impact (Altitude < 0.5m)
            async for position in drone.telemetry.position():
                if position.relative_altitude_m < 0.5:
                    print("-- IMPACT DETECTED. MISSION COMPLETE.")
                    cap.release()
                    cv2.destroyAllWindows()
                    await drone.action.kill()
                    return
                break

        # Send Commands to Drone
        await drone.offboard.set_velocity_body(
            VelocityBodyYawspeed(forward_velocity, 0.0, down_velocity, yaw_command)
        )

        # Show Camera Feed
        resized_frame = cv2.resize(frame, (1280, 720)) # Upscale the pixels
        cv2.imshow("Hunter-Killer View", resized_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        
        # Async sleep to let MAVSDK loop run
        await asyncio.sleep(0.01)

if __name__ == "__main__":
    asyncio.run(run())