import asyncio
import cv2
import numpy as np
import math
import signal
import sys
import functools
import datetime
import os
from mavsdk import System
from mavsdk.offboard import (OffboardError, VelocityBodyYawspeed)

# =========================================================
#                    CONFIGURATION
# =========================================================
SEARCH_ALTITUDE = -5.0    
SEARCH_YAW_SPEED = 20.0   
HUNT_FWD_SPEED = 4.5      
HUNT_MAX_DIVE = 7.0       

RED_LOWER1 = np.array([0, 70, 40])
RED_UPPER1 = np.array([10, 255, 255])
RED_LOWER2 = np.array([160, 70, 40])
RED_UPPER2 = np.array([180, 255, 255])

STOP_EVENT = asyncio.Event()

GST_STR = (
    "udpsrc port=5600 ! "
    "application/x-rtp, payload=96 ! "
    "rtph264depay ! "
    "avdec_h264 ! "
    "videoconvert ! "
    "video/x-raw, format=BGR ! "
    "appsink drop=1 max-buffers=1 sync=false"
)

# DVR OUTPUT DIMENSIONS NATIVELY CONVERTED 
REC_WIDTH = 1080
REC_HEIGHT = 720
REC_FPS = 20.0 # Standard simulation rendering pacing

# =========================================================
#            FLIGHT CONTROL / TRACKING ENGINE
# =========================================================

class PIDController:
    def __init__(self, kp, ki, kd, max_out, min_out=None):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.max_out = max_out
        self.min_out = min_out if min_out is not None else -max_out
        self.integral = 0
        self.prev_error = 0

    def compute(self, error, dt):
        if dt <= 0: return 0.0
        self.integral += error * dt
        derivative = (error - self.prev_error) / dt
        output = (self.kp * error) + (self.ki * self.integral) + (self.kd * derivative)
        self.prev_error = error
        return max(min(output, self.max_out), self.min_out)
        
    def reset(self):
        self.integral = 0
        self.prev_error = 0

class ActiveMemoryTracker:
    def __init__(self, memory_frame_limit=45, tracking_smoothing=0.25):
        self.alpha = tracking_smoothing 
        self.max_memory_frames = memory_frame_limit
        self.smooth_cx, self.smooth_cy = 0.0, 0.0
        self.smooth_w, self.smooth_h = 0.0, 0.0
        self.is_locked = False
        self.target_lost_ticker = 0

    def calculate_distance(self, p1, p2):
        return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

    def push_update(self, raw_contours, screen_cx, screen_cy):
        vision_located = False
        target = None
        
        valid_targets =[]
        if raw_contours:
            for cnt in raw_contours:
                area = cv2.contourArea(cnt)
                if area > 100:  
                    x, y, w, h = cv2.boundingRect(cnt)
                    cnt_cx, cnt_cy = x + (w//2), y + (h//2)
                    valid_targets.append({
                        'rect': (x, y, w, h), 
                        'center': (cnt_cx, cnt_cy), 
                        'area': area,
                        'dist_from_mem': self.calculate_distance((cnt_cx,cnt_cy), (self.smooth_cx, self.smooth_cy))
                    })
        
        if not self.is_locked and valid_targets:
            target = max(valid_targets, key=lambda t: t['area'])
            
        elif self.is_locked and valid_targets:
            closest = min(valid_targets, key=lambda t: t['dist_from_mem'])
            if closest['dist_from_mem'] < 250:  
                target = closest

        if target is not None:
            vision_located = True
            self.target_lost_ticker = 0 
            tx, ty, tw, th = target['rect']
            tcx, tcy = target['center']
            
            if not self.is_locked:
                self.smooth_cx, self.smooth_cy = float(tcx), float(tcy)
                self.smooth_w, self.smooth_h = float(tw), float(th)
                self.is_locked = True
            else:
                self.smooth_cx = (self.alpha * float(tcx)) + ((1.0 - self.alpha) * self.smooth_cx)
                self.smooth_cy = (self.alpha * float(tcy)) + ((1.0 - self.alpha) * self.smooth_cy)
                self.smooth_w = (self.alpha * float(tw)) + ((1.0 - self.alpha) * self.smooth_w)
                self.smooth_h = (self.alpha * float(th)) + ((1.0 - self.alpha) * self.smooth_h)

            current_rect = target['rect']
        else:
            current_rect = None
            if self.is_locked:
                self.target_lost_ticker += 1
                if self.target_lost_ticker > self.max_memory_frames:
                    self.is_locked = False
        
        return vision_located, current_rect

# =========================================================
#            ASYNCHRONOUS SIGTERM SIGNAL KILLERS
# =========================================================

def ask_exit(signame):
    print(f"\n[!!] TERMINATING IN PROGRESS -> OS Detected [CTRL+C] {signame} Signal! Gracefully shutting down... [!!]")
    STOP_EVENT.set() 

async def async_safe_sleep(interval):
    start = asyncio.get_running_loop().time()
    while asyncio.get_running_loop().time() - start < interval:
        if STOP_EVENT.is_set(): return
        await asyncio.sleep(0.01)

# =========================================================
#                   ROOT LIFECYCLE 
# =========================================================

async def run():
    active_loop = asyncio.get_running_loop()
    try:
        for sig in (signal.SIGINT, signal.SIGTERM):
            active_loop.add_signal_handler(sig, functools.partial(ask_exit, signal.strsignal(sig)))
    except NotImplementedError:
        pass 

    print("-- Launching Optics Initialization Thread --")
    cap = cv2.VideoCapture(GST_STR, cv2.CAP_GSTREAMER)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  
    
    if not cap.isOpened():
        print("[CRITICAL ENGINE FAILURE]: Vision Module Not Fired. Simulator stream crashed or offline.")
        return

    # --------- SETUP DIGITAL DVR RECORDER MODULE ---------
    os.makedirs("drone_DVR", exist_ok=True)
    dvr_time_format = datetime.datetime.now().strftime("%Y_%m_%d_%H%M%S")
    out_vid_name = f"drone_DVR/misssile_HUD_{dvr_time_format}.mp4"
    # Using mp4v standardized rendering block native across modern players. 
    fourcc_writer = cv2.VideoWriter_fourcc(*'mp4v')
    vid_writer = cv2.VideoWriter(out_vid_name, fourcc_writer, REC_FPS, (REC_WIDTH, REC_HEIGHT))
    
    if not vid_writer.isOpened():
        print("[!] ERROR INITIALIZING OPEN-CV VIDEO WRITER CACHE! No permissions?")
        # It handles bypass if missing video module safely!

    # -----------------------------------------------------

    drone = System()
    print("-- Accessing Drone Backbone UDIP Network Array --")
    await drone.connect(system_address="udpin://127.0.0.1:14540")
    
    try:
        print("-- Drone Socket established, Handshaking Vehicle Control Authority... --")
        
        async def connection_monitor():
            async for state in drone.core.connection_state():
                if STOP_EVENT.is_set(): break
                if state.is_connected:
                    print("-- >> Control Validated & Registered: Drone Active --")
                    break
        
        conn_task = asyncio.create_task(connection_monitor())
        while not conn_task.done():
            if STOP_EVENT.is_set():
                conn_task.cancel()
                return
            await asyncio.sleep(0.1)
        
        if STOP_EVENT.is_set(): return
        
        print("-- Requesting ARM capability tokens... checking compass bounds... --")
        async for health in drone.telemetry.health():
            if STOP_EVENT.is_set(): return
            if health.is_global_position_ok and health.is_home_position_ok and health.is_armable:
                print("-- Diagnostic Passes 100%. Armable Ready! --")
                break
                
        is_already_armed = False
        async for armed_check in drone.telemetry.armed():
            is_already_armed = armed_check
            break
            
        if not is_already_armed and not STOP_EVENT.is_set():
            print("-- ⚙️ EXECUTING MOTOR ROTATION START & AIRBORNE PROCEDURE! ⚙️ --")
            await drone.action.arm()
            await drone.action.takeoff()
            await async_safe_sleep(7.0)
        
        if STOP_EVENT.is_set(): return
            
        yaw_pid = PIDController(kp=0.18, ki=0.001, kd=0.05, max_out=40.0)
        z_pid = PIDController(kp=0.02, ki=0.001, kd=0.005, max_out=HUNT_MAX_DIVE, min_out=-1.5)

        target_module = ActiveMemoryTracker()
        
        print("-- System Initializing Autonomous Control Sequence... OFFBOARD LAUNCH. --")
        await drone.offboard.set_velocity_body(VelocityBodyYawspeed(0.0, 0.0, 0.0, 0.0))
        await drone.offboard.start()

        await drone.offboard.set_velocity_body(VelocityBodyYawspeed(0.0, 0.0, -3.5, 0.0))
        await async_safe_sleep(5.0)

        cv2.namedWindow("Suicide FPV Terminal", cv2.WINDOW_NORMAL)
        print("====== MISSILE SUBSYSTEM: SEEK & DESTROY =======\n>> LIVE SCAN ENABLED <<", flush=True)

        loop_dt = 0.05   
        
        while not STOP_EVENT.is_set():
            ret, frame = cap.read()
            if not ret:
                await asyncio.sleep(0.01)
                continue
                
            frame_height, frame_width, _ = frame.shape
            scrn_cnt_x = frame_width // 2
            scrn_cnt_y = frame_height // 2

            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            mask1 = cv2.inRange(hsv, RED_LOWER1, RED_UPPER1)
            mask2 = cv2.inRange(hsv, RED_LOWER2, RED_UPPER2)
            mask = cv2.bitwise_or(mask1, mask2)
            mask = cv2.medianBlur(mask, 5)

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            vision_true, active_rect = target_module.push_update(contours, scrn_cnt_x, scrn_cnt_y)

            cmd_fwd = 0.0
            cmd_dwn = 0.0
            cmd_yaw = 0.0

            if not target_module.is_locked:
                cmd_fwd = SEARCH_YAW_SPEED * 0.1  
                cmd_yaw = SEARCH_YAW_SPEED
                cmd_dwn = 0.0  
                yaw_pid.reset()
                z_pid.reset()
                terminal_status = "SCOUT: WAITING LOCK"
                color_hud = (255, 255, 255)
                
            else:
                err_horizontal_x = target_module.smooth_cx - scrn_cnt_x
                err_vertical_y = target_module.smooth_cy - scrn_cnt_y  
                cmd_yaw = yaw_pid.compute(err_horizontal_x, loop_dt)
                cmd_dwn = z_pid.compute(err_vertical_y, loop_dt) 
                cmd_fwd = HUNT_FWD_SPEED

                raw_bbox_size_percentage = (target_module.smooth_w * target_module.smooth_h) / (frame_width * frame_height)
                
                if vision_true:
                    color_hud = (0, 0, 255)
                    terminal_status = f"PURSUIT MODE: Z=({cmd_dwn:.2f}) FWD=({cmd_fwd:.1f})"
                else:
                    color_hud = (0, 165, 255)
                    terminal_status = f"MEMORY TRACK GHOST... {target_module.max_memory_frames - target_module.target_lost_ticker} ticks!"

                # RENDER DRAWINGS TO MEMORY FRAME 
                rect_top_x = int(target_module.smooth_cx - (target_module.smooth_w/2))
                rect_top_y = int(target_module.smooth_cy - (target_module.smooth_h/2))
                cv2.rectangle(frame, (rect_top_x, rect_top_y), (int(target_module.smooth_cx+(target_module.smooth_w/2)), int(target_module.smooth_cy+(target_module.smooth_h/2))), color_hud, 2)
                cv2.line(frame, (scrn_cnt_x, scrn_cnt_y), (int(target_module.smooth_cx), int(target_module.smooth_cy)), color_hud, 3)
                
                if active_rect:
                    rx, ry, rw, rh = active_rect
                    cv2.rectangle(frame, (rx, ry), (rx+rw, ry+rh), (255,0,255), 1, cv2.LINE_AA)
                
                # DRAW CORE CAMERA INTERFACES & UI TEXT ON FRAME
                cv2.line(frame, (scrn_cnt_x, 0), (scrn_cnt_x, frame_height), (0, 255, 0), 1, cv2.LINE_AA) 
                cv2.line(frame, (0, scrn_cnt_y), (frame_width, scrn_cnt_y), (0, 255, 0), 1, cv2.LINE_AA) 
                
                cv2.putText(frame, terminal_status, (20, 40), cv2.FONT_HERSHEY_DUPLEX, 0.7, color_hud, 2)
                cv2.putText(frame, "P R O T O C O L : M I S S I L E    V  4. 0", (20, frame_height-30), cv2.FONT_HERSHEY_PLAIN, 1.2, (0, 255, 0), 2)

                # TRIGGER DETONATION CHECKS AFTER SAVING VIDEO
                if raw_bbox_size_percentage > 0.40 and vision_true:
                    # Final Render scale save! Show giant Impact banner so we capture that 
                    cv2.putText(frame, "IMPACT REGISTERED", (scrn_cnt_x - 100, scrn_cnt_y), cv2.FONT_HERSHEY_DUPLEX, 1.2, (0, 0, 255), 2)
                    ui_feed = cv2.resize(frame, (REC_WIDTH, REC_HEIGHT))
                    if vid_writer.isOpened(): vid_writer.write(ui_feed)
                    print(f"\n>>>> TARGET DEAD ZONE ENGAGED -[ DETONATION EVENT TRIGGERED / AREA={raw_bbox_size_percentage*100:.1f}%] <<<<")
                    try:
                        await drone.action.kill() 
                    except Exception: pass
                    break 

            # OFBOARD THRUST APPLICATION 
            try:
                await drone.offboard.set_velocity_body(VelocityBodyYawspeed(cmd_fwd, 0.0, cmd_dwn, cmd_yaw))
            except OffboardError:
                print(">> [Offboard Signal Authority Rejection]. Overrided. Exiting! <<")
                break
                
            # -- EXECUTE GUI RENDER CYCLE TO OPEN CV PLAYER & MP4 RECORDING! --
            ui_feed = cv2.resize(frame, (REC_WIDTH, REC_HEIGHT))
            cv2.imshow("Suicide FPV Terminal", ui_feed)

            # Dump finalized crosshair tracking frame identically mapped to physical .mp4 chunk! 
            if vid_writer.isOpened(): vid_writer.write(ui_feed)
            
            k = cv2.waitKey(1) & 0xFF
            if k == ord('q'): 
                STOP_EVENT.set()
                
            await asyncio.sleep(loop_dt) 

    except asyncio.CancelledError:
        pass 

    finally:
        print("\n\n-- EXEC SHUTDOWN PROCEDURE FOR CLEAN DISCONNECTION --", flush=True)
        try:
            print("[...] Purging UDP Socket bindings from Linux Core...", flush=True)
            try: 
                await asyncio.wait_for(drone.offboard.stop(), timeout=2.0)
            except Exception: pass
        except Exception: pass

        if vid_writer.isOpened():
            vid_writer.release()
            print(f"[*] >> Saved mission blackbox visual recording block to -> {out_vid_name}")

        if cap.isOpened(): cap.release()
        cv2.destroyAllWindows()
        print("[*] Vision module detached and OpenCV buffers killed. UDP Array Freed Safely.")


if __name__ == "__main__":
    try:
        asyncio.run(run())
        print("\n[*] Sequence fully terminated smoothly to terminal state.")
    except KeyboardInterrupt:
        print("\n[*] Manual System interruption recognized and completed flawlessly.")