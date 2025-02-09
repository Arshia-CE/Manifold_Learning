import numpy as np
import matplotlib.pyplot as plt

from pca import PCA
from isomap import Isomap
from lle import LLE
from spectral import LaplacianEigenmaps

from geo import KNearestNeighbors, _compute_distance_matrix
from dataset import load_dataset
from metrics import trustworthiness


X, target = load_dataset("datasets/faces.npz")

neighbors = [10, 20, 49]
n_components = 2  
print(X.shape)
for n_neighbors in neighbors:
    print(f"\nRunning for n_neighbors = {n_neighbors}")

    # Define algorithms
    algorithms = {
        "PCA": PCA(n_components=n_components),
        "Isomap": Isomap(n_components=n_components, adj_calculator=KNearestNeighbors(n_neighbors)),
        "LLE": LLE(n_components=n_components, adj_calculator=KNearestNeighbors(n_neighbors)),
        "LaplacianEigenmaps": LaplacianEigenmaps(n_components=n_components, t=1.0, adj_calculator=KNearestNeighbors(n_neighbors))
    }

    # Compute original distance matrix
    D_original = _compute_distance_matrix(X)
    results = {}

    # -------------------------------
    # Dimensionality Reduction Visualization
    # -------------------------------
    plt.figure(figsize=(16, 8))
    plt.suptitle(f"Manifold Learning on ORL Faces (n_neighbors={n_neighbors})", fontsize=16)

    for i, (name, algo) in enumerate(algorithms.items()):
        print(f"Running {name}...")

        # Apply dimensionality reduction
        X_embedded = algo.fit_transform(X)

        # Compute trustworthiness
        D_embedded = _compute_distance_matrix(X_embedded)
        score = trustworthiness(D_original, D_embedded, n_neighbors=n_neighbors)
        results[name] = score

        # Scatter plot of the embeddings
        plt.subplot(2, 2, i + 1)
        scatter = plt.scatter(X_embedded[:, 0], X_embedded[:, 1], c=target, cmap="viridis", s=10)
        plt.colorbar(scatter, label="Subject ID")
        plt.title(f"{name} (Trustworthiness: {score:.4f})", fontsize=12)
        plt.xlabel("Component 1")
        plt.ylabel("Component 2")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()

    # -------------------------------
    # Trustworthiness Score Comparison
    # -------------------------------
    print("\nTrustworthiness Scores:")
    for name, score in results.items():
        print(f"{name}: {score:.4f}")

    plt.figure(figsize=(6, 4))
    plt.bar(results.keys(), results.values(), color=['skyblue', 'lightgreen', 'salmon', 'orange'])
    plt.ylabel("Trustworthiness Score")
    plt.title(f"Trustworthiness Comparison (n_neighbors={n_neighbors})")
    plt.ylim(0, 1)
    for i, score in enumerate(results.values()):
        plt.text(i, score + 0.02, f"{score:.3f}", ha='center', fontsize=12)
    plt.show()

# -------------------------------
# PCA Face Reconstruction Visualization
# -------------------------------
pca_components = 50 
pca = PCA(n_components=pca_components)
X_pca_reduced = pca.fit_transform(X)
X_pca_reconstructed = pca.inverse_transform(X_pca_reduced)

# original vs. reconstructed faces
num_display = 12  
fig, axes = plt.subplots(2, num_display, figsize=(2*num_display, 4))

for i in range(num_display):
    # Original image
    axes[0, i].imshow(X[i].reshape(32, 32), cmap='gray')
    axes[0, i].axis("off")
    if i == 0:
        axes[0, i].set_title("Original", fontsize=10)

    # Reconstructed image
    axes[1, i].imshow(X_pca_reconstructed[i].reshape(32, 32), cmap='gray')
    axes[1, i].axis("off")
    if i == 0:
        axes[1, i].set_title(f"PCA Reconstructed\n({pca_components} comps)", fontsize=10)

plt.suptitle("Original vs. PCA-Reconstructed Faces", fontsize=14)
plt.show()

# -------------------------------
# Cumulative Explained Variance Ratio (EVR) for PCA
# -------------------------------
plt.figure(figsize=(8, 5))
plt.plot(np.cumsum(pca.explained_variance_ratio_), marker="o", linestyle="-", color="b")
plt.xlabel("Number of Principal Components")
plt.ylabel("Cumulative Explained Variance")
plt.title("Cumulative Explained Variance Ratio for PCA on ORL Faces")
plt.grid(True)
plt.show()
