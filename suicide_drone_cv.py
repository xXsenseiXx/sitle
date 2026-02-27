import asyncio
import cv2
import numpy as np
import math
from mavsdk import System
from mavsdk.offboard import (OffboardError, VelocityBodyYawspeed)

# --- CONFIGURATION ---
SEARCH_ALTITUDE = -5.0   # Fly closer to the ground
SEARCH_SPEED = 2.0
MAX_DIVE_SPEED = 5.0     # Reduced from 8.0 to allow forward momentum to match dive speed
ALIGNMENT_THRESHOLD = 60 # Pixel error margin to trigger dive

# --- TRACKING MEMORY (NEW) ---
MAX_LOST_FRAMES = 15     # How many frames to "coast" if target is temporarily lost during a dive
TRACKING_MAX_DIST = 200  # Max pixel jump allowed between frames to keep lock on the SAME target

# --- COLOR SETTINGS (HSV) ---
RED_LOWER1 = np.array([0, 70, 40])
RED_UPPER1 = np.array([10, 255, 255])
RED_LOWER2 = np.array([160, 70, 40])
RED_UPPER2 = np.array([180, 255, 255])

# GStreamer Pipeline
gst_str = (
    "udpsrc port=5600 ! "
    "application/x-rtp, payload=96 ! "
    "rtph264depay ! "
    "avdec_h264 ! "
    "videoconvert ! "
    "video/x-raw, format=BGR ! "
    "appsink drop=1 max-buffers=1 sync=false"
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
    print("-- Opening Camera Feed...", flush=True)
    cap = cv2.VideoCapture(gst_str, cv2.CAP_GSTREAMER)
    if not cap.isOpened():
        print("ERROR: Camera not detected. Is Gazebo running?", flush=True)
        return

    try:
        drone = System()
        print("-- Connecting to Drone...", flush=True)
        await drone.connect(system_address="udpin://127.0.0.1:14540")

        async for state in drone.core.connection_state():
            if state.is_connected:
                print("-- Connected to drone!", flush=True)
                break

        print("-- Waiting for drone to be completely ready (GPS & Gyro)...", flush=True)
        async for health in drone.telemetry.health():
            # We must wait for `is_armable` to be True!
            if health.is_global_position_ok and health.is_home_position_ok and health.is_armable:
                print("-- Drone is fully locked and armable!", flush=True)
                break

        # Check if the drone is ALREADY armed from a previous test
        is_armed = False
        async for armed_state in drone.telemetry.armed():
            is_armed = armed_state
            break

        if not is_armed:
            print("-- Arming & Taking Off...", flush=True)
            await drone.action.arm()
            await drone.action.takeoff()
            await asyncio.sleep(8)
        else:
            print("-- Drone is already armed! Skipping takeoff sequence...", flush=True)

        print("-- Starting Offboard Mode...", flush=True)
        await drone.offboard.set_velocity_body(VelocityBodyYawspeed(0.0, 0.0, 0.0, 0.0))
        try:
            await drone.offboard.start()
        except OffboardError as error:
            print(f"Offboard failed: {error}")
            return

        print(f"-- Climbing to {SEARCH_ALTITUDE}m...", flush=True)
        await drone.offboard.set_velocity_body(VelocityBodyYawspeed(0.0, 0.0, -3.0, 0.0))
        await asyncio.sleep(5)

        # Yaw PID (Left/Right Alignment)
        yaw_pid = PIDController(kp=0.15, ki=0.0, kd=0.05, max_val=40.0)
        # Pitch PID (Forward speed control for perfect glide slope)
        pitch_pid = PIDController(kp=0.015, ki=0.0, kd=0.005, max_val=3.0) 

        cv2.namedWindow("Hunter View", cv2.WINDOW_NORMAL)
        cv2.namedWindow("AI Brain (Red Filter)", cv2.WINDOW_NORMAL)
        print("-- HUNT MODE ENGAGED --", flush=True)

        # Tracking state variables
        locked = False
        last_cx, last_cy = 0, 0
        lost_frames = 0
        err_x, err_y = 0, 0
        box_area = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                await asyncio.sleep(0.01)
                continue

            height, width, _ = frame.shape
            center_x = width // 2
            center_y = height // 2

            if last_cx == 0 and last_cy == 0:
                last_cx, last_cy = center_x, center_y

            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            
            mask1 = cv2.inRange(hsv, RED_LOWER1, RED_UPPER1)
            mask2 = cv2.inRange(hsv, RED_LOWER2, RED_UPPER2)
            mask = cv2.bitwise_or(mask1, mask2)

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            target_found = False
            best_contour = None

            if contours:
                if not locked:
                    # If not locked onto a target, pick the largest red object to initiate lock
                    largest = max(contours, key=cv2.contourArea)
                    if cv2.contourArea(largest) > 50:
                        best_contour = largest
                else:
                    # If already locked, only look for the target closest to its previous position 
                    # (Ignores other newly appearing targets)
                    min_dist = float('inf')
                    for c in contours:
                        if cv2.contourArea(c) > 50:
                            x, y, w, h = cv2.boundingRect(c)
                            cx = x + (w // 2)
                            cy = y + (h // 2)
                            dist = math.hypot(cx - last_cx, cy - last_cy)
                            
                            if dist < min_dist:
                                min_dist = dist
                                best_contour = c
                    
                    # Reject contour if it "teleported" across the screen (likely a different object)
                    if min_dist > TRACKING_MAX_DIST:
                        best_contour = None

            # Process the selected target
            if best_contour is not None:
                target_found = True
                locked = True
                lost_frames = 0

                box_area = cv2.contourArea(best_contour)
                x, y, w, h = cv2.boundingRect(best_contour)
                cx = x + (w // 2)
                cy = y + (h // 2)

                # Update memory
                last_cx, last_cy = cx, cy

                err_x = cx - center_x
                err_y = cy - center_y

                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 3)
                cv2.line(frame, (center_x, center_y), (cx, cy), (255, 255, 0), 2)
                cv2.putText(frame, "TARGET LOCKED", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
            else:
                if locked:
                    lost_frames += 1
                    if lost_frames > MAX_LOST_FRAMES:
                        # Completely lost the target, clear memory and return to searching
                        locked = False 
                        yaw_pid.prev_error = 0
                        pitch_pid.prev_error = 0

            fwd_vel = 0.0
            down_vel = 0.0
            yaw_vel = 0.0

            if not locked:
                fwd_vel = SEARCH_SPEED
                yaw_vel = 15.0 
                down_vel = 0.0 
                cv2.putText(frame, "STATUS: SEARCHING", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            else:
                # Calculate YAW using PID (Left/Right)
                yaw_vel = yaw_pid.compute(err_x, 0.1)
                
                # Calculate Forward Speed using PID (Up/Down in frame prevents over/under-shooting)
                # Negative err_y (target high up) needs more forward speed.
                fwd_adjust = pitch_pid.compute(-err_y, 0.1)
                fwd_vel = max(0.5, min(4.0, 2.0 + fwd_adjust))
                
                alignment = abs(err_x)
                if alignment < ALIGNMENT_THRESHOLD:
                    down_vel = MAX_DIVE_SPEED
                    if target_found:
                        cv2.putText(frame, "STATUS: !!! DIVING !!!", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
                    else:
                        cv2.putText(frame, "STATUS: COASTING DIVE", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 165, 255), 3)
                else:
                    down_vel = 1.0 
                    if target_found:
                        cv2.putText(frame, "STATUS: ALIGNING", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                    else:
                        cv2.putText(frame, "STATUS: COASTING ALIGN", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 165, 255), 2)

            # Prevent killing motors prematurely by adjusting area threshold slightly higher
            if target_found and box_area > (width * height * 0.45):
                print("-- TARGET HIT - KILLING MOTORS --", flush=True)
                await drone.action.kill()
                break

            await drone.offboard.set_velocity_body(VelocityBodyYawspeed(fwd_vel, 0.0, down_vel, yaw_vel))

            resized = cv2.resize(frame, (1280, 720))
            cv2.imshow("Hunter View", resized)
            cv2.imshow("AI Brain (Red Filter)", mask) 
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            
            await asyncio.sleep(0.05) 

    finally:
        print("-- Cleaning up and shutting down...", flush=True)
        cap.release()
        cv2.destroyAllWindows()
if __name__ == "__main__":
    asyncio.run(run())