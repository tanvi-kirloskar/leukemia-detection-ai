from flask import Flask, render_template, request
from ultralytics import YOLO
import os
import uuid
import cv2

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads/"
RESULT_FOLDER = "static/results/"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

model = YOLO("best.pt")

@app.route("/", methods=["GET", "POST"])
def dashboard():
    if request.method == "POST":

        file = request.files["image"]
        img_id = str(uuid.uuid4())
        img_path = os.path.join(UPLOAD_FOLDER, img_id + ".jpg")
        file.save(img_path)

        # YOLO Prediction
        results = model(img_path)
        img = cv2.imread(img_path)

        # Draw boxes
        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            label = f"{model.names[cls]} {conf:.2f}"
            cv2.rectangle(img, (x1, y1), (x2, y2), (0,255,0), 3)
            cv2.putText(img, label, (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                        (0,255,0), 2)

        result_img_path = os.path.join(RESULT_FOLDER, img_id + "_result.jpg")
        cv2.imwrite(result_img_path, img)

        return render_template(
            "dashboard.html",
            uploaded_image=img_path,
            result_image=result_img_path
        )

    return render_template("dashboard.html")


if __name__ == "__main__":
    app.run(debug=True)
