import cv2
from detect_yolo import detect_cells
from classify_cnn import classify

def run(image):
    img = cv2.imread(image)
    yolo_result = detect_cells(image)

    for box in yolo_result.boxes.xyxy:
        x1, y1, x2, y2 = map(int, box)
        crop = img[y1:y2, x1:x2]
        label = classify(crop)
        print("Detected Cell:", label)

run("test.jpg")
