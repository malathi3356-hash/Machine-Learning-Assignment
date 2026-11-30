import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (mean_absolute_error, r2_score, accuracy_score,
                             confusion_matrix, ConfusionMatrixDisplay,
                             classification_report)

# Q2: Linear Regression and Logistic Regression
data = load_diabetes()
X = data.data
y = data.target

print("Q2: LINEAR REGRESSION AND LOGISTIC REGRESSION")
print("Dataset: Diabetes dataset from scikit-learn")
print("Input feature matrix shape:", X.shape)
print("Number of features:", X.shape[1])
print("Feature names:", data.feature_names)
print("Target: continuous disease-progression measure")
print("First five target values:", y[:5])

# LINEAR REGRESSION: predict a continuous target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
linear_model = LinearRegression()
linear_model.fit(X_train, y_train)
y_pred = linear_model.predict(X_test)

print("\nLINEAR REGRESSION")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Mean Absolute Error:", round(mean_absolute_error(y_test, y_pred), 2))
print("R2 Score:", round(r2_score(y_test, y_pred), 4))
print("\nFirst 10 actual and predicted values:")
for actual, predicted in zip(y_test[:10], y_pred[:10]):
    print("Actual:", round(float(actual), 2),
          "| Predicted:", round(float(predicted), 2))

plt.figure(figsize=(7, 5))
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")
plt.title("Linear Regression: Actual vs Predicted")
plt.tight_layout()
plt.savefig("Q2_Linear_Regression.png", dpi=150)
plt.show()

# LOGISTIC REGRESSION: convert continuous target into two classes using median
# Class 0 = below median; Class 1 = at or above median
y_binary = (y >= np.median(y)).astype(int)
X_train, X_test, y_train, y_test = train_test_split(
    X, y_binary, test_size=0.2, random_state=42, stratify=y_binary
)

# Fit scaler only on training features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

logistic_model = LogisticRegression(max_iter=2000)
logistic_model.fit(X_train_scaled, y_train)
y_pred_logistic = logistic_model.predict(X_test_scaled)

print("\nLOGISTIC REGRESSION")
print("Class 0 = Below Median; Class 1 = At or Above Median")
print("Accuracy:", round(accuracy_score(y_test, y_pred_logistic), 4))
print("\nConfusion matrix:")
print(confusion_matrix(y_test, y_pred_logistic))
print("\nClassification report:")
print(classification_report(
    y_test, y_pred_logistic,
    target_names=["Below Median", "At or Above Median"],
    zero_division=0
))

ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred_logistic,
    display_labels=["Below Median", "At or Above Median"],
    cmap="Blues"
)
plt.title("Logistic Regression Confusion Matrix")
plt.tight_layout()
plt.savefig("Q2_Logistic_Confusion_Matrix.png", dpi=150)
plt.show()

print("Graphs saved as Q2_Linear_Regression.png and Q2_Logistic_Confusion_Matrix.png")
print("Q2 completed successfully.")
