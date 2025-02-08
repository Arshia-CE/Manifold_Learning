import numpy as np
from geo import _compute_distance_matrix, KNearestNeighbors
from dataset import load_dataset
import matplotlib.pyplot as plt

class LaplacianEigenmaps:
    
    def __init__(self, n_components, t=1.0, *, adj_calculator=KNearestNeighbors(10)):
        """
        Initialize the Laplacian Eigenmaps model.
        
        Parameters:
        - n_components: int, the number of dimensions to retain.
        - t: float, the heat kernel parameter (scaling factor for weights).
        - adj_calculator: function, given a dataset, returns an adjacency matrix.
                          If None, uses KNearestNeighbors with default k=10.
        """
        self.n_components = n_components
        self.t = t
        self._adj_calculator = adj_calculator
        self.embedding_ = None

    def fit_transform(self, X):
        """
        Fit the Laplacian Eigenmaps model to the data and return the low-dimensional embedding.
        
        Parameters:
        - X: numpy array of shape (n_samples, n_features)
        
        Returns:
        - embedding: numpy array of shape (n_samples, n_components)
        """
        n = X.shape[0]
        # 1. Compute pairwise Euclidean distances
        D = _compute_distance_matrix(X)  # shape: (n, n)
        
        # 2. Compute the binary adjacency matrix using the provided neighbor calculator.
        binary_adj = self._adj_calculator(X)  # shape: (n, n)
        # Symmetrize the adjacency matrix to ensure an undirected graph
        binary_adj = np.maximum(binary_adj, binary_adj.T)
        
        # 3. Build the weighted adjacency matrix using a heat kernel.
        # For neighbors (binary_adj==1): set W_ij = exp(-||x_i - x_j||^2 / t)
        # Otherwise, W_ij = 0.
        self.t = np.median(D ** 2)
        W = np.where(binary_adj == 1, np.exp(-(D ** 2) / self.t), 0)
        
        # 4. Compute the Degree matrix D_mat, where D_mat[i,i] = sum_j W_ij.
        degree = np.sum(W, axis=1)
        D_mat = np.diag(degree)
        
        L = D - W
        D_sqrt_inv = np.diag(1.0 / np.sqrt(np.diag(D) + 1e-8))  # Avoid division by zero
        L_norm = D_sqrt_inv @ L @ D_sqrt_inv

        
        # 5. Compute the symmetric normalized Laplacian:
        #    L_sym = I - D^{-1/2} W D^{-1/2}.
        # Add a small constant for numerical stability.
        D_inv_sqrt = np.diag(1.0 / np.sqrt(degree + 1e-8))
        L_sym = np.eye(n) - D_inv_sqrt @ W @ D_inv_sqrt
        
        # 6. Compute eigenvalue decomposition of L_sym (symmetric).
        # Use np.linalg.eigh since L_sym is symmetric.
        eigenvalues, eigenvectors = np.linalg.eigh(L_sym)
        
        # 7. Sort eigenvalues and eigenvectors in ascending order.
        sorted_indices = np.argsort(eigenvalues)
        eigenvalues = eigenvalues[sorted_indices]
        eigenvectors = eigenvectors[:, sorted_indices]
        eigenvectors = D_inv_sqrt @ eigenvectors
        
        # 8. The first eigenvector (corresponding to eigenvalue 0) is trivial.
        # Select the next n_components eigenvectors as the embedding.
        self.embedding_ = eigenvectors[:, 1:self.n_components+1]
        return -self.embedding_


if __name__ == "__main__":
    X, color = load_dataset("datasets/swissroll.npz")
    

    lap_eig = LaplacianEigenmaps(n_components=2, t=1.0, adj_calculator=KNearestNeighbors(10))
    embedding = lap_eig.fit_transform(X)
    

    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(embedding[:, 0], embedding[:, 1], c=color, cmap="Spectral", s=15)
    plt.colorbar(scatter, label="Swiss Roll Color")
    plt.title("Laplacian Eigenmaps 2D Embedding of Swiss Roll")
    plt.xlabel("Component 1")
    plt.ylabel("Component 2")
    plt.show()
    
    print("Original data shape:", X.shape)
    print("Embedding shape:", embedding.shape)