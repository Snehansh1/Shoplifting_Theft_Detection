import os
import cv2
from ultralytics import YOLO
import pandas as pd

# Load your YOLO model
model = YOLO("yolo11s-pose.pt")

# Video path
cap = cv2.VideoCapture('susup1.mp4')

# Get video properties
frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
fps = cap.get(cv2.CAP_PROP_FPS)
seconds = round(frames / fps)

frame_total = 2000
i = 0
a = 269  # Start from 269 forcefully

all_data = []

# Define output paths
pa = r'C:\softvan_session_tasks\yup_this_is_the _one\yolopose\images'
output_path_dir = r'C:\softvan_session_tasks\yup_this_is_the _one\yolopose\images1'

os.makedirs(pa, exist_ok=True)
os.makedirs(output_path_dir, exist_ok=True)

while cap.isOpened():
    cap.set(cv2.CAP_PROP_POS_MSEC, (i * ((seconds / frame_total) * 1000)))
    flag, frame = cap.read()

    if not flag:
        break

    # Safe image path construction
    image_path = os.path.join(pa, f'img_{i}.jpg')
    cv2.imwrite(image_path, frame)

    # Run YOLO detection
    results = model(frame, verbose=False)

    for r in results:
        bound_box = r.boxes.xyxy
        conf = r.boxes.conf.tolist()
        keypoints = r.keypoints.xyn.tolist()

        for index, box in enumerate(bound_box):
            if conf[index] > 0.75:
                x1, y1, x2, y2 = box.tolist()

                # Ensure cropping doesn't go out of bounds
                h, w, _ = frame.shape
                x1 = max(0, int(x1))
                y1 = max(0, int(y1))
                x2 = min(w, int(x2))
                y2 = min(h, int(y2))

                cropped_person = frame[y1:y2, x1:x2]
                output_path = os.path.join(output_path_dir, f'person_nn_{a}.jpg')

                data = {'image_name': f'person_nn_{a}.jpg'}
                for j in range(len(keypoints[index])):
                    data[f'x{j}'] = keypoints[index][j][0]
                    data[f'y{j}'] = keypoints[index][j][1]

                all_data.append(data)
                cv2.imwrite(output_path, cropped_person)
                a += 1

    i += 1

print(f"Total frames processed: {i-1}, Total cropped images saved: {a-1}")
cap.release()
cv2.destroyAllWindows()

df = pd.DataFrame(all_data)

csv_file_path = r'C:\softvan_session_tasks\yup_this_is_the _one\yolopose\nkeypoint.csv'
if not os.path.isfile(csv_file_path):
    df.to_csv(csv_file_path, index=False)
else:
    df.to_csv(csv_file_path, mode='a', header=False, index=False)

print(f"Keypoint data saved to {csv_file_path}")
