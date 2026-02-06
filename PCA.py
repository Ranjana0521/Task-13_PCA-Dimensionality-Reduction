import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

#1.Load MNIST/digits dataset and flatten images into feature vectors.
digits = load_digits()

X = digits.data      # already flattened (64 features)
y = digits.target

print("Feature shape:", X.shape)
print("Labels shape:", y.shape)

#2.Scale features using StandardScaler for correct PCA performance.
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

#3.Apply PCA with multiple component counts like 2, 10, 30, 50.
components = [2, 10, 30, 50]
explained_variance = []

for n in components:
    pca = PCA(n_components=n)
    pca.fit(X_scaled)
    explained_variance.append(np.sum(pca.explained_variance_ratio_))

#4.Track explained variance ratio for each PCA setting.
for c, v in zip(components, explained_variance):
    print(f"PCA Components: {c} → Explained Variance: {v:.4f}")


pca_full = PCA()
pca_full.fit(X_scaled)

#5.Plot cumulative variance to choose best number of components.
cumulative_variance = np.cumsum(pca_full.explained_variance_ratio_)

plt.figure()
plt.plot(cumulative_variance)
plt.xlabel("Number of Components")
plt.ylabel("Cumulative Explained Variance")
plt.title("Explained Variance vs PCA Components")
plt.show()

#6.Transform original dataset into reduced dimensional dataset.
pca = PCA(n_components=30)
X_pca = pca.fit_transform(X_scaled)

print("Reduced dataset shape:", X_pca.shape)

#7.Train Logistic Regression on reduced dataset.
X_train, X_test, y_train, y_test = train_test_split(
    X_pca, y, test_size=0.2, random_state=42
)

lr_pca = LogisticRegression(max_iter=1000)
lr_pca.fit(X_train, y_train)

y_pred_pca = lr_pca.predict(X_test)
pca_accuracy = accuracy_score(y_test, y_pred_pca)


#8.Compare accuracy of original vs reduced dataset model.
X_train_o, X_test_o, y_train_o, y_test_o = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

lr_original = LogisticRegression(max_iter=1000)
lr_original.fit(X_train_o, y_train_o)

y_pred_original = lr_original.predict(X_test_o)
original_accuracy = accuracy_score(y_test_o, y_pred_original)

print("Original Accuracy:", original_accuracy)
print("PCA Reduced Accuracy:", pca_accuracy)

#9.Visualize PCA 2D scatter plot to observe separation.
pca_2d = PCA(n_components=2)
X_2d = pca_2d.fit_transform(X_scaled)

plt.figure()
scatter = plt.scatter(X_2d[:, 0], X_2d[:, 1], c=y, cmap="tab10")
plt.xlabel("PC 1")
plt.ylabel("PC 2")
plt.title("PCA 2D Visualization of Digits")
plt.colorbar(scatter)
plt.show()


