import cv2
import numpy as np

# Typhoon H480 sends video to UDP Port 5600
# We use GStreamer to decode the raw video feed
gst_str = (
    "udpsrc port=5600 ! "
    "application/x-rtp, payload=96 ! "
    "rtph264depay ! "
    "avdec_h264 ! "
    "videoconvert ! "
    "appsink"
)

def run_camera():
    print("Waiting for video stream on Port 5600...")
    cap = cv2.VideoCapture(gst_str, cv2.CAP_GSTREAMER)

    if not cap.isOpened():
        print("Error: Could not open video stream.")
        print("1. Make sure Gazebo is running the Typhoon H480.")
        print("2. Make sure you installed opencv-python.")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        # --- RED OBJECT DETECTION ---
        # Convert BGR image to HSV (Hue Saturation Value)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # Define 'Red' color range (Gazebo red objects are usually in this range)
        lower_red1 = np.array([0, 120, 70])
        upper_red1 = np.array([10, 255, 255])
        lower_red2 = np.array([170, 120, 70])
        upper_red2 = np.array([180, 255, 255])

        # Create masks
        mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
        mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
        mask = mask1 + mask2

        # Find contours (blobs of color)
        contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

        target_detected = False
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 1000: # Only look for big objects
                # Get bounding box
                x, y, w, h = cv2.boundingRect(contour)
                
                # Draw Green Box
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 3)
                
                # Draw Text
                cv2.putText(frame, "TARGET LOCKED", (x, y - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                target_detected = True

        # Show the video
        if target_detected:
            cv2.putText(frame, "STATUS: TRACKING", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        else:
            cv2.putText(frame, "STATUS: SCANNING", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        cv2.imshow("Drone Camera Feed", frame)

        # Press 'q' to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_camera()