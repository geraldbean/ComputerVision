import cv2
from ultralytics import YOLO

cap = cv2.VideoCapture("cars.mp4")

model = YOLO("yolov8n.pt")

while True:
    ret, frame = cap.read()
    
    results = model.track(frame, classes = 0, persist = True, verbose = False)
    
    annotated_frame = results[0].plot()
    
    cv2.imshow("Annotated Video", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
