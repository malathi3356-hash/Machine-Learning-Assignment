import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             ConfusionMatrixDisplay, classification_report)

# Q3: Support Vector Machine classifier
data = load_breast_cancer()
X = data.data
y = data.target

print("Q3: SUPPORT VECTOR MACHINE CLASSIFIER")
print("Dataset: Breast Cancer Wisconsin dataset from scikit-learn")
print("Feature matrix shape:", X.shape)
print("Number of features:", X.shape[1])
print("Feature names:", data.feature_names)
print("Target classes:", list(data.target_names))
print("Class labels: 0 =", data.target_names[0],
      "| 1 =", data.target_names[1])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Standardize features for SVM
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

svm_model = SVC(kernel="rbf", C=1.0, gamma="scale")
svm_model.fit(X_train_scaled, y_train)
y_pred = svm_model.predict(X_test_scaled)

cm = confusion_matrix(y_test, y_pred)
print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))
print("Accuracy Score:", round(accuracy_score(y_test, y_pred), 4))
print("\nConfusion Matrix:")
print(cm)
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=data.target_names))

ConfusionMatrixDisplay(
    confusion_matrix=cm, display_labels=data.target_names
).plot(cmap="Blues")
plt.title("SVM Classifier Confusion Matrix")
plt.tight_layout()
plt.savefig("Q3_SVM_Confusion_Matrix.png", dpi=150)
plt.show()

print("Graph saved as Q3_SVM_Confusion_Matrix.png")
print("Q3 completed successfully.")
