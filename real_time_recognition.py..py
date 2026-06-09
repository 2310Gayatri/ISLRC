import os
import logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
logging.getLogger("absl").setLevel(logging.ERROR)

import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model

# ── Load Model & Labels ───────────────────────────────────────────────────────
if not os.path.isfile("gesture_model.h5"):
    raise FileNotFoundError("❌ 'gesture_model.h5' not found. Run train_model.py first.")
if not os.path.isfile("label_classes.npy"):
    raise FileNotFoundError("❌ 'label_classes.npy' not found. Run train_model.py first.")

model         = load_model("gesture_model.h5")
label_classes = np.load("label_classes.npy", allow_pickle=True)

print(f"✅ Model loaded. Recognising signs: {list(label_classes)}")

# ── Mediapipe Setup ───────────────────────────────────────────────────────────
# Matches collect_data.py: max_num_hands=1, min_detection_confidence=0.7
mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils
hands    = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)

# ── Smoothing: keep last N predictions to avoid flickering ───────────────────
SMOOTH_WINDOW   = 10
pred_buffer     = []
CONFIDENCE_THRESHOLD = 0.85   # only display if model is this confident

# ── Webcam ────────────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("❌ Could not open webcam.")

print("🎥 Starting live recognition. Press Q to quit.\n")

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to grab frame.")
        break

    frame     = cv2.flip(frame, 1)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results   = hands.process(frame_rgb)

    gesture    = None
    confidence = 0.0

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:

            # Extract 63 features — same order as collect_data.py
            row = []
            for lmk in hand_landmarks.landmark:
                row.extend([lmk.x, lmk.y, lmk.z])

            if len(row) != 63:
                continue

            row = np.array(row).reshape(1, -1)

            # Predict
            prediction = model.predict(row, verbose=0)[0]
            confidence = float(np.max(prediction))
            predicted_label = label_classes[np.argmax(prediction)]

            # Smoothing buffer
            pred_buffer.append(predicted_label)
            if len(pred_buffer) > SMOOTH_WINDOW:
                pred_buffer.pop(0)

            # Use majority vote from buffer
            gesture = max(set(pred_buffer), key=pred_buffer.count)

            # Draw hand landmarks
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    # ── UI Overlay ────────────────────────────────────────────────────────────
    h, w = frame.shape[:2]

    # Top banner
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 75), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

    if gesture and confidence >= CONFIDENCE_THRESHOLD:
        # Format label: "i_love_you" → "I Love You"
        display_text = gesture.replace("_", " ").title()
        conf_text    = f"{confidence * 100:.1f}%"

        cv2.putText(frame, display_text,
                    (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        cv2.putText(frame, conf_text,
                    (w - 110, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

    elif gesture and confidence < CONFIDENCE_THRESHOLD:
        cv2.putText(frame, "...",
                    (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (100, 100, 100), 2)

    else:
        cv2.putText(frame, "No hand detected",
                    (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 100, 255), 2)

    # Bottom hint
    cv2.putText(frame, "Press Q to quit",
                (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)

    cv2.imshow("ISL Gesture Recognition", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ── Cleanup ───────────────────────────────────────────────────────────────────
cap.release()
hands.close()
cv2.destroyAllWindows()
print("👋 Recognition stopped.")

