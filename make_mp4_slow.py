import cv2

cap = cv2.VideoCapture("test12.mp4")
 
fps = cap.get(cv2.CAP_PROP_FPS)
width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
 
slow_factor = 2
new_fps = fps / slow_factor
 
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('slow_test12.mp4', fourcc, new_fps, (width, height))

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    out.write(frame)

cap.release()
out.release()
