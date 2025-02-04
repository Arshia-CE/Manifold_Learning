import numpy as np
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import csr_matrix, eye
from scipy.sparse.linalg import eigsh
import matplotlib.pyplot as plt
from sklearn.datasets import make_swiss_roll

import numpy as np
from geo import KNearestNeighbors, _compute_distance_matrix

class LLE:
    """
    Locally Linear Embedding for nonlinear dimensionality reduction.
    """
    
    def __init__(self, n_components, *, adj_calculator=KNearestNeighbors(5)):
        """
        Initialize LLE with the number of components and neighbors.

        Parameters:
        - n_components: int, the number of dimensions to retain in the reduced space.
        - adj_calculator: function, given a dataset, returns the adjacency matrix.
        """
        self.n_components = n_components
        self._adj_calculator = adj_calculator
        
    def _compute_weights(self, X):
        n = X.shape[0]
        # Get the neighborhood structure (binary matrix, shape (n, n))
        neighbor_matrix = self._adj_calculator(X)
        
        # Initialize weight matrix
        W = np.zeros((n, n))
        
        # Regularization parameter
        reg = 1e-3
        
        # Loop over each data point (allowed outer loop)
        for i in range(n):
            # Find the indices of neighbors for point i
            neighbor_indices = np.where(neighbor_matrix[i] == 1)[0]
            
            # If no neighbors are found (should not happen if k > 0), skip
            if neighbor_indices.size == 0:
                continue
            
            # Compute difference matrix Z: each row is (x_j - x_i)
            Z = X[neighbor_indices] - X[i]  # shape: (k, d)
            
            # Compute the local covariance matrix: C = Z Z^T (shape: (k, k))
            C = Z @ Z.T
            
            # Regularize C to improve numerical stability
            trace_C = np.trace(C)
            if trace_C > 0:
                C += np.eye(C.shape[0]) * reg * trace_C
            else:
                C += np.eye(C.shape[0]) * reg
            
            # Solve for weights: C w = 1, where 1 is a vector of ones
            ones = np.ones(C.shape[0])
            try:
                w = np.linalg.solve(C, ones)
            except np.linalg.LinAlgError:
                # In case of numerical issues, use pseudo-inverse
                w = np.linalg.pinv(C) @ ones
                
            # Normalize the weights so that they sum to one
            w /= w.sum()
            
            # Place the weights into the global weight matrix W
            W[i, neighbor_indices] = w
        
        return W
    
    def _compute_embedding(self, W):
        n = W.shape[0]
        I = np.eye(n)
        M = (I - W).T @ (I - W)
        
        # Compute eigenvalues and eigenvectors of M.
        eigenvalues, eigenvectors = np.linalg.eig(M)
        # Sort eigenvalues and eigenvectors in ascending order
        sorted_indices = np.argsort(eigenvalues.real)
        eigenvalues = eigenvalues.real[sorted_indices]
        eigenvectors = eigenvectors.real[:, sorted_indices]
        
        # In LLE, the smallest eigenvalue is 0 (trivial solution).
        # We discard the first eigenvector and take the next n_components eigenvectors.
        # (Note: if multiple eigenvalues are near zero, ensure proper selection.)
        Y = eigenvectors[:, 1:self.n_components+1]
        return Y
    
    def fit_transform(self, X):
        """
        Fit the LLE model to the dataset and reduce its dimensionality.

        Parameters:
        - X: numpy array, the dataset (m x n).
        """
        W = self._compute_weights(X)
        Y = self._compute_embedding(W)
        return Y


if __name__ == "__main__":
    # Step 1: Load Swiss Roll dataset
    X, color = make_swiss_roll(n_samples=1500,noise=0)  # (1500, 3)

    # Step 2: Initialize and apply LLE
    lle = LLE(n_components=2, adj_calculator=KNearestNeighbors(10))  # 10 nearest neighbors
    embedding = lle.fit_transform(X)  # (1500, 2)

    # Step 3: Visualize the results
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(embedding[:, 0], embedding[:, 1], c=color, cmap="Spectral", s=40)
    plt.colorbar(scatter, label="Swiss Roll Color")
    plt.title("LLE 2D Embedding of Swiss Roll")
    plt.xlabel("Component 1")
    plt.ylabel("Component 2")
    plt.show()

    # Print data shapes
    print("Original data shape:", X.shape)
    print("Embedding shape:", embedding.shape)