import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

class PCA:
    """
    Principal Component Analysis (PCA) for dimensionality reduction.
    """

    def __init__(self, n_components):
        """
        Initialize PCA with the number of components to retain.

        Parameters:
        - n_components: int, the number of principal components to keep.
        """
        self.n_components = n_components
        self.mean = None
        self.components = None
        self.explained_variance_ratio_ = None  

    def _center_data(self, X):
        """Centers the dataset by subtracting the mean."""
        self.mean = np.mean(X, axis=0)
        return X - self.mean
    
    def _create_cov(self, X):
        """Computes the covariance matrix."""
        m = X.shape[0]  # Number of samples
        return (X.T @ X) / m

    def _decompose(self, covariance_matrix):
        """Performs eigendecomposition of the covariance matrix."""
        eigenvalues, eigenvectors = np.linalg.eigh(covariance_matrix)
        sorted_indices = np.argsort(eigenvalues)[::-1]  
        return eigenvalues[sorted_indices], eigenvectors[:, sorted_indices]

    def fit(self, X):
        """
        Fit the PCA model to the dataset by computing the principal components.

        Parameters:
        - X: numpy array, the centered dataset (m x n).
        """
        X_centered = self._center_data(X)
        covariance_matrix = self._create_cov(X_centered)
        eigenvalues, eigenvectors = self._decompose(covariance_matrix)
        self.components = eigenvectors[:, :self.n_components]  
        total_variance = np.sum(eigenvalues)
        self.explained_variance_ratio_ = eigenvalues / total_variance
        pass

    def _cumulative_evr(self):
        """Return the cumulative explained variance ratio."""
        return np.cumsum(self.explained_variance_ratio_[:self.n_components])
    
    def transform(self, X):
        """
        Project the data onto the top principal components.

        Parameters:
        - X: numpy array, the data to project (m x n).

        Returns:
        - transformed_data: numpy array, the data projected onto the top principal components.
        """
        X_centered = X - self.mean
        return X_centered @ self.components

    def fit_transform(self, X):
        """
        Fit the PCA model and transform the data in one step.

        Parameters:
        - X: numpy array, the data to fit and transform (m x n).

        Returns:
        - transformed_data: numpy array, the data projected onto the top principal components.
        """
        self.fit(X)
        return self.transform(X)

    def inverse_transform(self, X_transformed):
        """
        Reconstruct the original data from the transformed data.

        Parameters:
        - X_transformed: numpy array, the data in the reduced dimensional space.

        Returns:
        - original_data: numpy array, the reconstructed data in the original space.
        """
        return X_transformed @ self.components.T + self.mean 


if __name__ == "__main__":
    data = np.load("datasets/swissroll.npz")
    target = np.load("datasets/swissroll.npz")["target"]  
    X = data["data"] 
    
    pca = PCA(n_components=2)
    X_transformed = pca.fit_transform(X)
    X_reconstructed = pca.inverse_transform(X_transformed)
    
    fig = plt.figure(figsize=(12, 5))
    ax1 = fig.add_subplot(131, projection='3d')
    ax1.scatter(X[:, 0], X[:, 1], X[:, 2], c=target, cmap='viridis', alpha=0.5)
    ax1.set_title("Original 3D Data")
    
    ax2 = fig.add_subplot(132)
    ax2.scatter(X_transformed[:, 0], X_transformed[:, 1], c=target, cmap='viridis', alpha=0.5)
    ax2.set_title("PCA Reduced Data (2D)")
    

    ax3 = fig.add_subplot(133, projection='3d')
    ax3.scatter(X_reconstructed[:, 0], X_reconstructed[:, 1], X_reconstructed[:, 2], c=target, cmap='viridis', alpha=0.5)
    ax3.set_title("Reconstructed 3D Data")

    plt.show()
    
    
    