"""
Project 2: Data Classification Using AI
DecodeLabs Internship - KNN Classifier on Iris Dataset
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, f1_score, classification_report, ConfusionMatrixDisplay

# -----------------------------
# STEP 1: Load and understand the dataset
# -----------------------------
iris = load_iris()
X = iris.data          # 150 samples, 4 features
y = iris.target        # 150 labels, 3 classes
feature_names = iris.feature_names
target_names = iris.target_names

print("Dataset shape:", X.shape)
print("Classes:", target_names)
print("First 5 rows:\n", X[:5])
print("-" * 50)

# -----------------------------
# STEP 2: Scale the features (Gatekeeper Rule)
# -----------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -----------------------------
# STEP 3: Train-test split (80/20, shuffled)
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, shuffle=True
)

print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])
print("-" * 50)

# -----------------------------
# STEP 4: Train the KNN model (Instantiate -> Fit -> Predict)
# -----------------------------
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)
predictions = model.predict(X_test)

# -----------------------------
# STEP 5: Evaluate (don't trust accuracy alone)
# -----------------------------
cm = confusion_matrix(y_test, predictions)
f1 = f1_score(y_test, predictions, average="macro")

print("Confusion Matrix:\n", cm)
print("F1 Score (macro):", round(f1, 3))
print("\nFull Report:\n", classification_report(y_test, predictions, target_names=target_names))

# Plot confusion matrix
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=target_names)
disp.plot(cmap="Blues")
plt.title("Confusion Matrix - KNN (k=5)")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.close()

# -----------------------------
# BONUS: Tune K - find the "elbow"
# -----------------------------
error_rates = []
k_range = range(1, 21)

for k in k_range:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    pred_k = knn.predict(X_test)
    error_rates.append(np.mean(pred_k != y_test))

plt.figure(figsize=(8, 5))
plt.plot(k_range, error_rates, marker="o", linestyle="--", color="steelblue")
plt.title("Error Rate vs K Value")
plt.xlabel("K")
plt.ylabel("Error Rate")
plt.grid(True)
plt.tight_layout()
plt.savefig("k_tuning.png")
plt.close()

best_k = k_range[int(np.argmin(error_rates))]
print(f"\nBest K found: {best_k} (lowest error rate: {min(error_rates):.3f})")
