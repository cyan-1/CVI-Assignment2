import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import joblib


train = pd.read_csv("Assignment2/Q2/mnist_train.csv")
test = pd.read_csv("Assignment2/Q2/mnist_test.csv")

X_train = train.iloc[:, 1:].values
y_train = train.iloc[:, 0].values

X_test = test.iloc[:, 1:].values
y_test = test.iloc[:, 0].values


scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


model = LogisticRegression(max_iter=3000)

print("Training Logistic Regression...")
model.fit(X_train, y_train)

pred = model.predict(X_test)
acc = accuracy_score(y_test, pred)

print("\nLogistic Regression Accuracy:", acc)

print("\nClassification Report:")
print(classification_report(y_test, pred))


joblib.dump(model, "mnist_logistic.pkl")
joblib.dump(scaler, "mnist_scaler.pkl")
print("\nModel saved!")
