import cv2
from ultralytics import YOLO
from collections import defaultdict, deque
import numpy as np


model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture("SkatingMikeStrac.mp4")

#keep track of current and next id
id_map = {}
next_id = 1

trail = defaultdict(lambda: deque(maxlen=30))
appear = defaultdict(int)

#resize the window of the video
cv2.namedWindow("Tracking", cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
cv2.resizeWindow("Tracking", 1280, 720)

while True:

    ret, frame = cap.read()
    if not ret:
        print("End of video")
        break
    res = model.track(frame, classes=[0], persist=True, verbose=False)
    annotated_frame = res[0].plot()

    if res[0].boxes.id is not None:
        boxes = res[0].boxes.xyxy.numpy()
        ids = res[0].boxes.id.numpy()

        for box, oid in zip(boxes, ids):
            x1, y1, x2, y2 = map(int, box)
            cx, cy = (x1+x2)//2, (y1+y2)//2

            appear[oid] += 1

            if appear[oid] >= 5 and oid not in id_map:
                id_map[oid] = next_id
                next_id += 1

            if oid in id_map:
                sid = id_map[oid]
                trail[oid].append((cx, cy))
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(annotated_frame, f"ID: {sid}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                cv2.circle(annotated_frame, (cx, cy), 3, (0, 0, 255), -1)

    cv2.imshow("Tracking", annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.waitKey(0)
cv2.destroyAllWindows()