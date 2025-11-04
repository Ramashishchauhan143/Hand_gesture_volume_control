import cv2
import numpy as np
import pyautogui
import time

# -------------------------------
# Configuration
# -------------------------------
x0, y0, width, height = 100, 100, 300, 300
GESTURE_HOLD_TIME = 0.9   # seconds to hold gesture
ACTION_COOLDOWN = 1       # seconds between actions

# -------------------------------
# Gesture helpers
# -------------------------------
prev_gesture = None
gesture_start_time = 0
last_action_time = 0

def stable_gesture(current_gesture):
    global prev_gesture, gesture_start_time
    if current_gesture == prev_gesture:
        if time.time() - gesture_start_time > GESTURE_HOLD_TIME:
            return True
    else:
        prev_gesture = current_gesture
        gesture_start_time = time.time()
    return False

def safe_action(action_func):
    global last_action_time
    if time.time() - last_action_time > ACTION_COOLDOWN:
        action_func()
        last_action_time = time.time()

# -------------------------------
# Actions
# -------------------------------
def increase_volume():
    pyautogui.press("volumeup")

def decrease_volume():
    pyautogui.press("volumedown")

def switch_app():
    pyautogui.hotkey('alt', 'tab')

# -------------------------------
# Start webcam
# -------------------------------
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    roi = frame[y0:y0+height, x0:x0+width]

    # Draw ROI
    cv2.rectangle(frame, (x0, y0), (x0+width, y0+height), (0, 255, 0), 2)
    cv2.putText(frame, "Place your hand in the box", (70, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Skin mask
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    lower_skin = np.array([0, 20, 70], dtype=np.uint8)
    upper_skin = np.array([20, 255, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower_skin, upper_skin)
    mask = cv2.GaussianBlur(mask, (5, 5), 0)

    # Contours
    contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    fingers = None
    action_text = "No Action"

    if contours and len(contours) > 0:
        contour = max(contours, key=lambda x: cv2.contourArea(x))
        cv2.drawContours(roi, [contour], -1, (0, 255, 0), 2)
        hull = cv2.convexHull(contour)
        cv2.drawContours(roi, [hull], -1, (0, 0, 255), 2)

        hull_indices = cv2.convexHull(contour, returnPoints=False)
        if len(hull_indices) > 3:
            defects = cv2.convexityDefects(contour, hull_indices)
            if defects is not None:
                count_defects = 0
                for i in range(defects.shape[0]):
                    s, e, f, d = defects[i, 0]
                    start = tuple(contour[s][0])
                    end = tuple(contour[e][0])
                    far = tuple(contour[f][0])
                    a = np.linalg.norm(np.array(end) - np.array(start))
                    b = np.linalg.norm(np.array(far) - np.array(start))
                    c = np.linalg.norm(np.array(end) - np.array(far))
                    angle = np.arccos((b**2 + c**2 - a**2) / (2*b*c)) * 57
                    if angle <= 90:
                        count_defects += 1
                        cv2.circle(roi, far, 5, (0, 0, 255), -1)
                fingers = count_defects

    # -------------------------------
    # Gesture Actions (0.9 sec hold)
    # -------------------------------
    if fingers is not None:
        if fingers == 0:  # Fist
            action_text = "Fist - Decrease Volume"
            if stable_gesture("zero"):
                safe_action(decrease_volume)
        elif fingers == 1:  # Two fingers
            action_text = "2 Fingers - Switch App"
            if stable_gesture("two"):
                safe_action(switch_app)
        elif fingers >= 4:  # Open palm
            action_text = "Open Palm - Increase Volume"
            if stable_gesture("four"):
                safe_action(increase_volume)

    cv2.putText(frame, action_text, (50, 450),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow("Gesture Control", frame)
    cv2.imshow("Mask", mask)

    key = cv2.waitKey(1)
    if key == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()
