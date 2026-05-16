from ultralytics import YOLO
import cv2

def detect_cells(img_path):
    model = YOLO("../models/yolo_weights.pt")
    results = model(img_path)
    return results[0]
