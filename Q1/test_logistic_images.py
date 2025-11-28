import joblib
import cv2
import numpy as np
import os

IMG_SIZE = 64

model = joblib.load("Assignment2/Q1/cat_dog_model.pkl")
scaler = joblib.load("Assignment2/Q1/scaler.pkl")


def prepare_image(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print("Skipping (not image):", path)
        return None

    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img.flatten()
    img = scaler.transform([img])
    return img


def predict_image(image_path):
    processed = prepare_image(image_path)
    if processed is None:
        return

    pred = model.predict(processed)[0]
    prob = model.predict_proba(processed)[0]

    label = "CAT" if pred == 0 else "DOG"
    confidence = prob[pred] * 100

    print("\nImage:", image_path)
    print("Prediction:", label)
    print(f"Confidence: {confidence:.2f}%")
    print("-" * 35)


testdir = "Assignment2/Q1/cats n dogs"

for filename in os.listdir(testdir):
    filepath = os.path.join(testdir, filename)
    predict_image(filepath)
