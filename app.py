import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
import cv2
import os

app = Flask(__name__)

MODEL_PATH = "model/fake_currency_model.keras"

RGB_SIZE = (224, 224)
UV_SIZE = (224, 224)
PATCH_SIZE = (128, 128)

THRESHOLD = 0.75

model = tf.keras.models.load_model(MODEL_PATH)

def load_image_from_file(file, size=None):
    file_bytes = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if img is None:
        raise ValueError("Invalid image file")

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    if size is not None:
        img = cv2.resize(img, size)

    return img

def preprocess(img, size):
    img = cv2.resize(img, size)
    img = img.astype("float32") / 255.0
    return img

def auto_crop_patches(img):
    h, w, _ = img.shape

    patches = []

    # Important fixed regions: left, center, right
    crop_regions = [
        ("Left Security Area", 0.05, 0.25, 0.18, 0.55),
        ("Center Watermark Area", 0.35, 0.25, 0.65, 0.65),
        ("Right Number/Strip Area", 0.70, 0.20, 0.95, 0.60),
    ]

    for name, x1, y1, x2, y2 in crop_regions:
        x1 = int(w * x1)
        y1 = int(h * y1)
        x2 = int(w * x2)
        y2 = int(h * y2)

        patch = img[y1:y2, x1:x2]
        patch = preprocess(patch, PATCH_SIZE)

        patches.append((name, patch))

    return patches

def predict_single(rgb_img, uv_img, patch_img):
    pred = model.predict([
        np.expand_dims(rgb_img, 0),
        np.expand_dims(uv_img, 0),
        np.expand_dims(patch_img, 0)
    ], verbose=0)[0][0]

    return float(pred)

@app.route("/", methods=["GET", "POST"])
def index():
    final_result = None
    final_confidence = None
    avg_score = None
    patch_results = []

    if request.method == "POST":
        rgb_files = request.files.getlist("rgb")
        uv_files = request.files.getlist("uv")

        if len(rgb_files) < 2 or len(uv_files) < 2:
            return "Please upload exactly 2 RGB images and 2 UV images."

        all_scores = []

        for idx in range(2):
            rgb_original = load_image_from_file(rgb_files[idx])
            uv_original = load_image_from_file(uv_files[idx])

            rgb_img = preprocess(rgb_original, RGB_SIZE)
            uv_img = preprocess(uv_original, UV_SIZE)

            rgb_patches = auto_crop_patches(rgb_original)
            uv_patches = auto_crop_patches(uv_original)

            for patch_name, patch_img in rgb_patches:
                score = predict_single(rgb_img, uv_img, patch_img)
                all_scores.append(score)

                result = "REAL" if score >= THRESHOLD else "FAKE"
                confidence = score * 100 if score >= THRESHOLD else (1 - score) * 100

                patch_results.append({
                    "test_no": idx + 1,
                    "type": "RGB Auto Patch",
                    "name": patch_name,
                    "result": result,
                    "confidence": confidence,
                    "score": score
                })

            for patch_name, patch_img in uv_patches:
                score = predict_single(rgb_img, uv_img, patch_img)
                all_scores.append(score)

                result = "REAL" if score >= THRESHOLD else "FAKE"
                confidence = score * 100 if score >= THRESHOLD else (1 - score) * 100

                patch_results.append({
                    "test_no": idx + 1,
                    "type": "UV Auto Patch",
                    "name": patch_name,
                    "result": result,
                    "confidence": confidence,
                    "score": score
                })

        avg_score = float(np.mean(all_scores))
        fake_count = sum(1 for s in all_scores if s < THRESHOLD)

        if fake_count >= 2 and avg_score < 0.90:
          final_result = "FAKE"
          final_confidence = (1 - min(all_scores)) * 100
        else:
          final_result = "REAL"
          final_confidence = avg_score * 100

    return render_template(
        "index.html",
        final_result=final_result,
        final_confidence=final_confidence,
        avg_score=avg_score,
        patch_results=patch_results
    )

if __name__ == "__main__":
    app.run(debug=True)