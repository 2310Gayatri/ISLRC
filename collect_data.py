import os
import logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
logging.getLogger("absl").setLevel(logging.ERROR)

import cv2
import numpy as np
import mediapipe as mp
import csv
import time

# ── Config ──────────────────────────────────────────────────────────────────
SIGNS         = ["hello", "i_love_you", "thank_you", "yes", "no"]
SAMPLES_PER_SIGN = 200          # samples to collect per sign
OUTPUT_CSV    = "gesture_data.csv"
COUNTDOWN_SEC = 3               # countdown before collection starts
# ────────────────────────────────────────────────────────────────────────────

# Mediapipe setup
mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils
hands    = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)

# Prepare CSV — write header only if file doesn't exist yet
file_exists = os.path.isfile(OUTPUT_CSV)
csv_file    = open(OUTPUT_CSV, "a", newline="")
writer      = csv.writer(csv_file)
if not file_exists:
    header = [f"{axis}{i}" for i in range(21) for axis in ("x", "y", "z")] + ["label"]
    writer.writerow(header)

cap = cv2.VideoCapture(0)


def draw_ui(frame, sign, collected, total, phase, countdown=None):
    """Overlay info text on frame."""
    h, w = frame.shape[:2]
    # semi-transparent banner
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 90), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

    cv2.putText(frame, f"Sign : {sign.upper().replace('_', ' ')}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.putText(frame, f"Samples: {collected}/{total}",
                (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    if phase == "countdown" and countdown is not None:
        msg = f"GET READY ... {countdown}"
        cv2.putText(frame, msg, (w//2 - 140, h//2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 165, 255), 3)
    elif phase == "collecting":
        cv2.putText(frame, "COLLECTING  (hold the sign!)",
                    (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
    elif phase == "done":
        cv2.putText(frame, "Done! Next sign coming up...",
                    (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 200, 255), 2)
    elif phase == "waiting":
        cv2.putText(frame, "Press SPACE to start collecting",
                    (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 0), 2)

    return frame


print("\n╔══════════════════════════════════════════╗")
print("║   ISL Data Collection — 5 Signs          ║")
print("║   Signs: Hello | I Love You | Thank You  ║")
print("║          Yes | No                        ║")
print("╠══════════════════════════════════════════╣")
print(f"║   Collecting {SAMPLES_PER_SIGN} samples per sign         ║")
print("║   Press SPACE to begin each sign         ║")
print("║   Press  Q    to quit early              ║")
print("╚══════════════════════════════════════════╝\n")

for sign in SIGNS:
    collected = 0

    # ── WAITING phase: show instructions until user presses SPACE ──────────
    print(f"\n▶  Next sign: '{sign.upper().replace('_', ' ')}'")
    print(f"   Perform the sign in front of the camera, then press SPACE.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        frame = draw_ui(frame, sign, collected, SAMPLES_PER_SIGN, "waiting")
        cv2.imshow("ISL Data Collector", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(' '):
            break
        if key == ord('q'):
            print("\n⚠  Collection interrupted by user.")
            cap.release()
            hands.close()
            csv_file.close()
            cv2.destroyAllWindows()
            exit()

    # ── COUNTDOWN phase ────────────────────────────────────────────────────
    start_time = time.time()
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        elapsed   = time.time() - start_time
        remaining = int(COUNTDOWN_SEC - elapsed) + 1
        if elapsed >= COUNTDOWN_SEC:
            break
        frame = draw_ui(frame, sign, collected, SAMPLES_PER_SIGN,
                        "countdown", countdown=remaining)
        cv2.imshow("ISL Data Collector", frame)
        cv2.waitKey(1)

    # ── COLLECTING phase ───────────────────────────────────────────────────
    print(f"   Collecting {SAMPLES_PER_SIGN} samples for '{sign}' ...")
    while collected < SAMPLES_PER_SIGN:
        ret, frame = cap.read()
        if not ret:
            print("❌ Camera read failed.")
            break
        frame = cv2.flip(frame, 1)

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results   = hands.process(frame_rgb)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                row = []
                for lmk in hand_landmarks.landmark:
                    row.extend([lmk.x, lmk.y, lmk.z])

                if len(row) == 63:          # sanity check
                    row.append(sign)
                    writer.writerow(row)
                    csv_file.flush()
                    collected += 1

                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        frame = draw_ui(frame, sign, collected, SAMPLES_PER_SIGN, "collecting")
        cv2.imshow("ISL Data Collector", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("\n⚠  Collection interrupted by user.")
            cap.release()
            hands.close()
            csv_file.close()
            cv2.destroyAllWindows()
            exit()

    print(f"   ✅  '{sign}' — {collected} samples saved.")

    # ── DONE banner for 1.5 s ──────────────────────────────────────────────
    done_start = time.time()
    while time.time() - done_start < 1.5:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        frame = draw_ui(frame, sign, collected, SAMPLES_PER_SIGN, "done")
        cv2.imshow("ISL Data Collector", frame)
        cv2.waitKey(1)

# ── Cleanup ────────────────────────────────────────────────────────────────
cap.release()
hands.close()
csv_file.close()
cv2.destroyAllWindows()

print("\n══════════════════════════════════════════")
print(f"  All done! Data saved to → {OUTPUT_CSV}")
print(f"  Total rows (approx): {len(SIGNS) * SAMPLES_PER_SIGN}")
print("  Run train_model.py to train your model.")
print("══════════════════════════════════════════\n")