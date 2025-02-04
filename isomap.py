import numpy as np
from geo import KNearestNeighbors, _compute_distance_matrix
from pca import PCA
import matplotlib.pyplot as plt


def dijkstra(distance_matrix):
    """
    Implement Dijkstra's algorithm to find shortest paths between all points.
    
    Parameters:
    - adjacency_matrix: numpy array, binary adjacency matrix 
    
    Returns:
    - numpy array of shortest path distances between all points
    """
    n = distance_matrix.shape[0]
    
    for k in range(n):
        distance_matrix = np.minimum(
            distance_matrix, 
            distance_matrix[:, k:k+1] + distance_matrix[k:k+1, :]
        )
    
    return distance_matrix

class Isomap:
    """
    Isomap for dimensionality reduction by preserving geodesic distances.
    """

    def __init__(self, n_components, *, adj_calculator=KNearestNeighbors(5), decomposer=None):
        """
        Initialize Isomap with the number of components and neighbors.

        Parameters:
        - n_components: int, the number of dimensions to retain in the reduced space.
        - adj_calculator: function, given a dataset, returns the adjacency matrix.
        """
        self.n_components = n_components
        self._adj_calculator = adj_calculator
        self._decomposer = decomposer or PCA(n_components=n_components)

    def _compute_geodesic_distances(self, X):
        D = _compute_distance_matrix(X)
        neighbors = self._adj_calculator(X)
        G = np.where(neighbors == 1, D, np.inf)
        np.fill_diagonal(G, 0)
        return dijkstra(G)

    def _decompose(self, geodesic_distances):
        n = geodesic_distances.shape[0]
        D2 = np.square(geodesic_distances) 
        D2 = np.nan_to_num(D2, nan=0.0, posinf=0.0, neginf=0.0)

        print(geodesic_distances)
        I = np.eye(n)
        J = np.ones((n, n)) / n
        C = I - J
        B = -0.5 * C @ D2 @ C
        
        X_transformed = self._decomposer.fit_transform(B)
        
        return X_transformed

    def fit_transform(self, X):
        """
        Fit the Isomap model to the dataset and reduce its dimensionality.

        Parameters:
        - X: numpy array, the dataset (m x n).
        """
        geodesic_distances = self._compute_geodesic_distances(X)
        embedding = self._decompose(geodesic_distances)
        return embedding


if __name__ == "__main__":
    data = np.load("datasets/swissroll.npz")
    X = data["data"]
    target = data.get("target")  
    isomap = Isomap(n_components=2)
    embedding = isomap.fit_transform(X)
    plt.figure(figsize=(8, 6))
    if target is not None:
        scatter = plt.scatter(embedding[:, 0], embedding[:, 1], c=target, cmap="viridis", s=50)
        plt.colorbar(scatter, label="Target value")
    else:
        plt.scatter(embedding[:, 0], embedding[:, 1], c="red", s=50)
    
    plt.title("Isomap 2D Embedding of Swiss Roll")
    plt.xlabel("Component 1")
    plt.ylabel("Component 2")
    plt.show()
    
    print("Original data shape:", X.shape)
    print("Embedding shape:", embedding.shape)