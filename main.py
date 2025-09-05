import cv2
import pandas as pd
from ultralytics import YOLO
import xgboost as xgb
import numpy as np
import cvzone
import os

video_path = "slow_test12.mp4"

def bbox_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    if interArea == 0:
        return 0

    iou = interArea / float(boxAArea + boxBArea - interArea)
    return iou

def hand_keypoints_to_boxes(keypoints, frame_width, frame_height, box_size=20):
    """
    Convert wrist keypoints (COCO indexes 9 and 10) to small bounding boxes.
    keypoints: list of (x, y) normalized coords
    """
    hand_boxes = []
    for idx in [9, 10]:  # left wrist and right wrist
        x_norm, y_norm = keypoints[idx]
        if x_norm == 0 and y_norm == 0:
            continue
        x = int(x_norm * frame_width)
        y = int(y_norm * frame_height)
        x1 = max(0, x - box_size // 2)
        y1 = max(0, y - box_size // 2)
        x2 = min(frame_width, x + box_size // 2)
        y2 = min(frame_height, y + box_size // 2)
        hand_boxes.append([x1, y1, x2, y2])
    return hand_boxes

def detect_shoplifting(video_path):
    if not os.path.exists(video_path):
        print("Error: Video file does not exist.")
        return

    model_yolo = YOLO('yolo11n-pose.pt')
    model = xgb.Booster()
    model.load_model('yolopose/trained_model.json')

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Error: Could not open video.")
        return

    original_fps = int(cap.get(cv2.CAP_PROP_FPS))
    slow_factor = 2
    new_fps = max(1, original_fps // slow_factor)

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_size = (frame_width, frame_height)

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter('output2.mp4', fourcc, new_fps, frame_size)

    frame_tot = 0

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.resize(frame, frame_size)
        results = model_yolo(frame, verbose=False)
        annotated_frame = results[0].plot(boxes=False)

        # Manually specify cart bounding box for now — replace with your cart detection later
        cart_box = [100, 300, 400, 600]  # (x1, y1, x2, y2) in pixels — adjust to your video

        for r in results:
            bound_box = r.boxes.xyxy
            conf = r.boxes.conf.tolist()
            keypoints = r.keypoints.xyn.tolist()

            for index, box in enumerate(bound_box):
                if conf[index] > 0.55:
                    x1, y1, x2, y2 = box.tolist()

                    data = {}
                    for j in range(len(keypoints[index])):
                        data[f'x{j}'] = keypoints[index][j][0]
                        data[f'y{j}'] = keypoints[index][j][1]

                    df = pd.DataFrame(data, index=[0])
                    dmatrix = xgb.DMatrix(df)
                    sus = model.predict(dmatrix)
                    prediction = int((sus > 0.5)[0])

                    # Get hand boxes from keypoints
                    hand_boxes = hand_keypoints_to_boxes(keypoints[index], frame_width, frame_height)

                    # If suspicious but hand on cart, override to normal
                    if prediction == 0:
                        for hand_box in hand_boxes:
                            if bbox_iou(hand_box, cart_box) > 0.1:
                                prediction = 1
                                break

                    if prediction == 0:
                        cv2.rectangle(annotated_frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
                        cvzone.putTextRect(annotated_frame, "Suspicious", (int(x1), int(y1)), 1, 1)
                    else:
                        cv2.rectangle(annotated_frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                        cvzone.putTextRect(annotated_frame, "Normal", (int(x1), int(y1) + 50), 1, 1)

        out.write(annotated_frame)
        cv2.imshow('Frame', annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord("d"):
            break

        frame_tot += 1

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"Processed {frame_tot} frames. Output saved as output2.mp4")

detect_shoplifting(video_path)
