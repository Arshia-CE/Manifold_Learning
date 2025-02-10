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

    algorithms = {
        "PCA": PCA(n_components=n_components),
        "Isomap": Isomap(n_components=n_components, adj_calculator=KNearestNeighbors(n_neighbors)),
        "LLE": LLE(n_components=n_components, adj_calculator=KNearestNeighbors(n_neighbors)),
        "LaplacianEigenmaps": LaplacianEigenmaps(n_components=n_components, t=1.0, adj_calculator=KNearestNeighbors(n_neighbors))
    }

    D_original = _compute_distance_matrix(X)
    results = {}

    # -------------------------------
    #           Visualization
    # -------------------------------
    plt.figure(figsize=(16, 8))
    plt.suptitle(f"Manifold Learning on ORL Faces (n_neighbors={n_neighbors})", fontsize=16)

    for i, (name, algo) in enumerate(algorithms.items()):
        print(f"Running {name}...")

        X_embedded = algo.fit_transform(X)

        D_embedded = _compute_distance_matrix(X_embedded)
        score = trustworthiness(D_original, D_embedded, n_neighbors=n_neighbors)
        results[name] = score

        plt.subplot(2, 2, i + 1)
        scatter = plt.scatter(X_embedded[:, 0], X_embedded[:, 1], c=target, cmap="viridis", s=10)
        plt.colorbar(scatter, label="Subject ID")
        plt.title(f"{name} (Trustworthiness: {score:.4f})", fontsize=12)
        plt.xlabel("Component 1")
        plt.ylabel("Component 2")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(f'outs/4-1-({n_neighbors}).png')
    plt.show()

    # -------------------------------
    #         Trustworthiness 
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
    plt.savefig(f'outs/4-2-({n_neighbors}).png')
    plt.show()

# -------------------------------
#                PCA 
# -------------------------------
pca_components = 50 
pca = PCA(n_components=pca_components)
X_pca_reduced = pca.fit_transform(X)
X_pca_reconstructed = pca.inverse_transform(X_pca_reduced)

# original vs. reconstructed faces
num_display = 12  
fig, axes = plt.subplots(2, num_display, figsize=(2*num_display, 4))

for i in range(num_display):
    axes[0, i].imshow(X[i].reshape(32, 32), cmap='gray')
    axes[0, i].axis("off")
    if i == 0:
        axes[0, i].set_title("Original", fontsize=10)

    axes[1, i].imshow(X_pca_reconstructed[i].reshape(32, 32), cmap='gray')
    axes[1, i].axis("off")
    if i == 0:
        axes[1, i].set_title(f"PCA Reconstructed\n({pca_components} comps)", fontsize=10)

plt.suptitle("Original vs. PCA-Reconstructed Faces", fontsize=14)
plt.savefig(f'outs/4-3.png')
plt.show()

# -------------------------------
#           EVR for PCA
# -------------------------------
plt.figure(figsize=(8, 5))
plt.plot(pca._cumulative_evr(), marker="o", linestyle="-", color="b")
plt.xlabel("Number of Principal Components")
plt.ylabel("Cumulative Explained Variance")
plt.title("Cumulative Explained Variance Ratio for PCA on ORL Faces")
plt.grid(True)
plt.savefig(f'outs/4-4.png')
plt.show()
