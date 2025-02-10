import numpy as np
from geo import KNearestNeighbors, _compute_distance_matrix
from pca import PCA
import matplotlib.pyplot as plt
from dataset import load_dataset


def dijkstra(distance_matrix, method = 'dijkstra'):
    """
    Implement Dijkstra's algorithm to find shortest paths between all points.
    
    Parameters:
    - adjacency_matrix: numpy array, binary adjacency matrix 
    
    Returns:
    - numpy array of shortest path distances between all points
    """
    n = distance_matrix.shape[0]
    geodesic_graph = np.zeros((n, n))

    if method == 'dijkstra':    
        def single_source_dijkstra(root, graph):

            distances = graph[root].copy()
            distances[root] = 0
            visited = np.zeros(n, dtype=bool)
            
            for _ in range(n):
                current = np.argmin(np.where(visited, np.inf, distances))
                if distances[current] == np.inf:
                    break
                visited[current] = True
                new_dist = distances[current] + graph[current]
                distances = np.minimum(distances, new_dist)
            return distances
        
        for i in range(n):
            geodesic_graph[i] = single_source_dijkstra(i, distance_matrix)

    elif method =='floyd':
        geodesic_graph = distance_matrix.copy()
        for k in range(n):
            geodesic_graph = np.minimum(
                geodesic_graph, 
                geodesic_graph[:, k:k+1] + geodesic_graph[k:k+1, :]
            )
    
        
    return geodesic_graph


class Isomap:
    """
    Isomap for dimensionality reduction by preserving geodesic distances.
    """

    def __init__(self, n_components, *, adj_calculator=KNearestNeighbors(10), decomposer=None):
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

        I = np.eye(n)
        J = np.ones((n, n)) 
        C = I - J / n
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
        finite_geodesic_distances = geodesic_distances[np.isfinite(geodesic_distances)]
        max_finite = np.max(finite_geodesic_distances)
        min_finite = np.min(finite_geodesic_distances)
        
        geodesic_distances = np.nan_to_num(
            geodesic_distances, 
            posinf=max_finite + np.random.uniform(0, 1e-3), 
            neginf=min_finite - np.random.uniform(0, 1e-3),
            nan=max_finite + np.random.uniform(0, 1e-3)
        )
        embedding = self._decompose(geodesic_distances)
        return embedding


if __name__ == "__main__":
    X, target = load_dataset("datasets/swissroll.npz")
    isomap = Isomap(n_components=2)
    embedding = isomap.fit_transform(X)
    plt.figure(figsize=(8, 6))
    if target is not None:
        scatter = plt.scatter(embedding[:, 0], embedding[:, 1], c=target, cmap="viridis",s=15)
        plt.colorbar(scatter, label="Target value")
    else:
        plt.scatter(embedding[:, 0], embedding[:, 1], c="red", s=15)
    
    plt.title("Isomap 2D Embedding of Swiss Roll")
    plt.xlabel("Component 1")
    plt.ylabel("Component 2")
    plt.savefig('outs/2-4.png')
    plt.show()
    
    print("Original data shape:", X.shape)
    print("Embedding shape:", embedding.shape)