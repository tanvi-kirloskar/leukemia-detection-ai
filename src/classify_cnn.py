import cv2
import numpy as np
from tensorflow.keras.models import load_model

model = load_model("../models/cnn_model.h5")
labels = ["ALL", "AML", "Normal"]

def classify(crop):
    crop = cv2.resize(crop, (224,224))
    crop = crop.reshape(1,224,224,3)/255.0
    pred = model.predict(crop)
    return labels[np.argmax(pred)]
