import time
from pymavlink import mavutil

# --- CONFIGURATION ---
CONNECTION_STRING = 'udpin:localhost:14540'
TARGET_ALTITUDE = -10  # Negative is UP (NED Coordinates)

# 1. Connect to the Drone
print(f"Connecting to {CONNECTION_STRING}...")
connection = mavutil.mavlink_connection(CONNECTION_STRING)

# Wait for the first heartbeat to make sure the link is working
connection.wait_heartbeat()
print(f"Heartbeat received from System {connection.target_system}")

# --- HELPER FUNCTIONS ---

def set_velocity_body(vx, vy, vz):
    """
    Send a velocity command (in meters/second).
    vx = Forward/Backward
    vy = Right/Left
    vz = Down/Up (Negative is UP)
    """
    connection.mav.set_position_target_local_ned_send(
        0, 0, 0,
        mavutil.mavlink.MAV_FRAME_BODY_NED,
        0b110111000111, # Ignore positions, assume velocities
        0, 0, 0,       # Position (ignored)
        vx, vy, vz,    # Velocity (x, y, z)
        0, 0, 0,       # Acceleration (ignored)
        0, 0           # Yaw (ignored)
    )

def arm_drone():
    connection.mav.command_long_send(
        connection.target_system,
        connection.target_component,
        mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
        0, 1, 0, 0, 0, 0, 0, 0
    )

def set_mode_offboard():
    connection.mav.command_long_send(
        connection.target_system,
        connection.target_component,
        mavutil.mavlink.MAV_CMD_DO_SET_MODE,
        0,
        1, # MAV_MODE_FLAG_CUSTOM_MODE_ENABLED
        6, # PX4 Custom Mode: OFFBOARD
        0, 0, 0, 0, 0
    )

# --- MISSION START ---

# 2. Prepare for Offboard
# PX4 requires a stream of setpoints BEFORE switching to Offboard mode
print("Sending initial setpoints...")
for _ in range(10):
    set_velocity_body(0, 0, 0)
    time.sleep(0.1)

# 3. Arm and Change Mode
print("Arming...")
arm_drone()
time.sleep(1)

print("Switching to OFFBOARD mode...")
set_mode_offboard()

# 4. Takeoff (Fly Up)
print("Taking off (Up 2 m/s)...")
start_time = time.time()
while time.time() - start_time < 5: # Fly up for 5 seconds
    set_velocity_body(0, 0, -2)     # -2 m/s means UP
    time.sleep(0.1)

# 5. Fly a Square
print("Flying North (Forward 5 m/s)...")
start_time = time.time()
while time.time() - start_time < 4:
    set_velocity_body(5, 0, 0)
    time.sleep(0.1)

print("Flying East (Right 5 m/s)...")
start_time = time.time()
while time.time() - start_time < 4:
    set_velocity_body(0, 5, 0)
    time.sleep(0.1)

print("Flying South (Backward 5 m/s)...")
start_time = time.time()
while time.time() - start_time < 4:
    set_velocity_body(-5, 0, 0)
    time.sleep(0.1)

print("Flying West (Left 5 m/s)...")
start_time = time.time()
while time.time() - start_time < 4:
    set_velocity_body(0, -5, 0)
    time.sleep(0.1)

print("Holding Position...")
start_time = time.time()
while time.time() - start_time < 2:
    set_velocity_body(0, 0, 0)
    time.sleep(0.1)

# 6. Land
print("Landing...")
connection.mav.command_long_send(
    connection.target_system,
    connection.target_component,
    mavutil.mavlink.MAV_CMD_NAV_LAND,
    0, 0, 0, 0, 0, 0, 0, 0
)

print("Mission Complete.")