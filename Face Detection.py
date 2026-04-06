import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python import BaseOptions
from collections import deque

# Load model
base_options = BaseOptions(model_asset_path="hand_landmarker.task")
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1
)

detector = vision.HandLandmarker.create_from_options(options)

# For stability
history = deque(maxlen=5)

# ----------------------------
# Finger Detection Functions
# ----------------------------

def is_thumb_up(landmarks):
    tip = landmarks[4]
    ip = landmarks[3]
    mcp = landmarks[2]

    # Thumb pointing up (vertical check)
    return tip.y < ip.y < mcp.y


def count_fingers(landmarks):
    fingers = []

    # Thumb
    fingers.append(1 if is_thumb_up(landmarks) else 0)

    # Other fingers
    tip_ids = [8, 12, 16, 20]

    for tip_id in tip_ids:
        tip = landmarks[tip_id]
        pip = landmarks[tip_id - 2]

        if tip.y < pip.y:
            fingers.append(1)
        else:
            fingers.append(0)

    return fingers


# ----------------------------
# Gesture Recognition
# ----------------------------

def recognize_gesture(fingers):
    index = fingers[1]
    middle = fingers[2]
    ring = fingers[3]
    pinky = fingers[4]
    thumb = fingers[0]

    # Peace ✌️ (allow small noise)
    if index == 1 and middle == 1 and ring == 0 and pinky == 0:
        return "Peace"

    # Thumbs Up 👍
    elif thumb == 1 and index == 0 and middle == 0 and ring == 0 and pinky == 0:
        return "Thumbs Up"

    # Stop ✋
    elif sum(fingers) >= 4:
        return "Stop"

    else:
        return "Unknown"


# ----------------------------
# Webcam
# ----------------------------

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    result = detector.detect(mp_image)

    gesture_text = "Detecting..."

    if result.hand_landmarks:
        for hand_landmarks in result.hand_landmarks:

            fingers = count_fingers(hand_landmarks)
            gesture = recognize_gesture(fingers)

            # Stability (majority voting)
            history.append(gesture)
            gesture_text = max(set(history), key=history.count)

            # Draw landmarks (dots)
            h, w, _ = frame.shape
            for lm in hand_landmarks:
                cx, cy = int(lm.x * w), int(lm.y * h)
                cv2.circle(frame, (cx, cy), 5, (0, 255, 0), -1)

    # Display text
    cv2.putText(frame, gesture_text, (50, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5,
                (0, 255, 0), 3)

    cv2.imshow("Gesture Recognition (Stable)", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()