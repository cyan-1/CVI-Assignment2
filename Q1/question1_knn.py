import os
import cv2
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import joblib


BASE = r"Assignment2/Q1"
IMG_SIZE = 64

def load_images(folder, label):
    data = []
    labels = []
    
    for file in os.listdir(folder):
        path = os.path.join(folder, file)
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = img.flatten()
        
        data.append(img)
        labels.append(label)

    return data, labels


X_train, y_train = [], []
X_test, y_test = [], []

for label, animal in enumerate(['cat', 'dog']):
    data, labels = load_images(os.path.join(BASE, "train", animal), label)
    X_train += data
    y_train += labels

    data, labels = load_images(os.path.join(BASE, "test", animal), label)
    X_test += data
    y_test += labels

best_acc = 0
best_k = None
best_model = None

for k in [1,3,5,7,9,17]:
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    acc = accuracy_score(y_test, predictions)

    print(f"K = {k} → Accuracy = {acc:.4f}")

    if acc > best_acc:
        best_acc = acc
        best_k = k
        best_model = model


joblib.dump(best_model, "knn_cat_dog.pkl")

print("\nBEST MODEL SAVED!")
print("Best K:", best_k)
print("Best Accuracy:", best_acc)
print("Model file: knn_cat_dog.pkl")
