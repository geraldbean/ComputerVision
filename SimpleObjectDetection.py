import cv2
from ultralytics import YOLO

model = YOLO("yolov8n.pt")


image = cv2.imread("VisionTest.JPEG")

results = model(image)

annotated_image = results[0].plot()

# shrink image to fit screen
max_width, max_height = 1280, 720
h, w = annotated_image.shape[:2]
scale = min(max_width / w, max_height / h, 1.0)
display_image = cv2.resize(annotated_image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

cv2.imshow("Annotated Image", display_image)

cv2.waitKey(0)
cv2.destroyAllWindows()

