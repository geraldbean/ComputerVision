import cv2
from ultralytics import YOLO
import numpy

capture = cv2.VideoCapture(0) #0=capture from webcam

model = YOLO("yolov8n.pt") 

unique_ids = set()

while True:
    ret, frame = capture.read()
    results = model.track(frame, classes = 0, persist = True, verbose = False)
    #creating an annotated frame
    annotated_frame = results[0].plot()
    #cv2.imshow("Live Camera Feed", annotated_frame)

    if results[0].boxes and results[0].boxes.id is not None:
        ids = results[0].boxes.id.numpy()
        for oid in ids:
            unique_ids.add(oid) #append
        cv2.putText(annotated_frame, f"Count: {len(unique_ids)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("Object Tracking", annotated_frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    
capture.release()
cv2.destroyAllWindows()
