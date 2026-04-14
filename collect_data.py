import cv2
import os
import time

GESTURE_NAME = "c"   # change each time
DATASET_TYPE = "train"   # "train" or "val"

base_path = r"C:\Users\namra\Downloads\final-dataset\final-dataset"
save_path = os.path.join(base_path, DATASET_TYPE, GESTURE_NAME)
os.makedirs(save_path, exist_ok=True)

# ✅ Use CAP_DSHOW for stability on Windows
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

# ✅ Only count jpg files (avoids crashes)
existing_files = [f for f in os.listdir(save_path) if f.endswith('.jpg')]
count = len(existing_files)

max_images = 1250 if DATASET_TYPE == "train" else 100

print(f"Collecting data for: {GESTURE_NAME}")
print("Press SPACE to start capturing.")
print("Press Q to quit.")
print("Starting from image number:", count)

capturing = False

try:
    while True:
        ret, frame = cap.read()

        # ✅ Safety check
        if not ret:
            print("Failed to grab frame")
            break

        frame = cv2.flip(frame, 1)

        h, w, _ = frame.shape
        box_size = 300
        x1 = w//2 - box_size//2
        y1 = h//2 - box_size//2
        x2 = x1 + box_size
        y2 = y1 + box_size

        roi = frame[y1:y2, x1:x2]

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        cv2.putText(frame, f"{GESTURE_NAME} | {count}/{max_images}",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 255, 0), 2)

        cv2.imshow("Data Collection", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord(' '):
            capturing = True

        if capturing and count < max_images:
            resized = cv2.resize(roi, (224, 224))
            filename = os.path.join(save_path, f"{GESTURE_NAME}_{count}.jpg")
            cv2.imwrite(filename, resized)
            count += 1
            time.sleep(0.05)

        if count >= max_images:
            print("Done collecting.")
            break

        if key == ord('q'):
            print("Exiting...")
            break

# ✅ This ALWAYS runs (even if crash happens)
finally:
    cap.release()
    cv2.destroyAllWindows()
    cv2.waitKey(500)   # small delay to fully close camera