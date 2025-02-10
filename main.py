import numpy as np
import matplotlib.pyplot as plt

from pca import PCA
from isomap import Isomap
from lle import LLE
from spectral import LaplacianEigenmaps

from geo import KNearestNeighbors, _compute_distance_matrix
from dataset import load_dataset
from metrics import trustworthiness

X, target = load_dataset("datasets/swissroll.npz")


neighbors = [10, 20, 50]
n_components = 2  


trust_scores_history = {algo: [] for algo in ["PCA", "Isomap", "LLE", "LaplacianEigenmaps"]}

for n_neighbors in neighbors:  
    print(f"------------\nRunning for n_neighbors={n_neighbors}")

    algorithms = {
        "PCA": PCA(n_components=n_components),
        "Isomap": Isomap(n_components=n_components, adj_calculator=KNearestNeighbors(n_neighbors)),
        "LLE": LLE(n_components=n_components, adj_calculator=KNearestNeighbors(n_neighbors)),
        "LaplacianEigenmaps": LaplacianEigenmaps(n_components=n_components, t=1.0, adj_calculator=KNearestNeighbors(n_neighbors))
    }

    D_original = _compute_distance_matrix(X)  
    results = {}

    plt.figure(figsize=(16, 8))
    plt.suptitle(f"Manifold Learning with n_neighbors={n_neighbors}", fontsize=16)

    for i, (name, algo) in enumerate(algorithms.items()):
        print(f"\nRunning {name}...")


        X_embedded = algo.fit_transform(X)
        D_embedded = _compute_distance_matrix(X_embedded)
        
        score = trustworthiness(D_original, D_embedded, n_neighbors=n_neighbors)
        results[name] = score
        
        trust_scores_history[name].append(score)

        plt.subplot(2, 2, i + 1)
        scatter = plt.scatter(X_embedded[:, 0], X_embedded[:, 1], c=target, cmap="viridis", s=10)
        plt.colorbar(scatter, label="Target value")
        plt.title(f"{name}\nTrustworthiness: {score:.4f}", fontsize=12)
        plt.xlabel("Component 1")
        plt.ylabel("Component 2")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(f'outs/3-4-({n_neighbors}).png')
    plt.show()

    print("\nTrustworthiness Scores:")
    for name, score in results.items():
        print(f"{name}: {score:.4f}")

print("\n===========\nAverage Trustworthiness Scores Across All Runs:")
for name, scores in trust_scores_history.items():
    avg_score = np.mean(scores)
    print(f"{name}: {avg_score:.4f}")
