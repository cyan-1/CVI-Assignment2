import os
import joblib
import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report


BASE = r"Assignment2/Q1"
IMG_SIZE = 64


def load_images(folder, label):
    data = []
    labels = []

    for file in os.listdir(folder):
        path = os.path.join(folder, file)

        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue

        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = img.flatten()

        data.append(img)
        labels.append(label)

    return data, labels


X_train, y_train = [], []
X_test, y_test = [], []


for label, animal in enumerate(["cat", "dog"]):
    data, labels = load_images(os.path.join(BASE, "train", animal), label)
    X_train += data
    y_train += labels

    data, labels = load_images(os.path.join(BASE, "test", animal), label)
    X_test += data
    y_test += labels


X_train = np.array(X_train)
X_test = np.array(X_test)


scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


model = LogisticRegression(
    max_iter=3000,
    C=1.0,              
    solver="lbfgs"
)

print("Training Logistic Regression...")
model.fit(X_train, y_train)


pred = model.predict(X_test)
acc = accuracy_score(y_test, pred)
print(f"\nLogistic Regression Accuracy: {acc:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, pred, target_names=["Cat","Dog"]))


joblib.dump(model, "cat_dog_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("Model saved as cat_dog_model.pkl")
print("Scaler saved as scaler.pkl")