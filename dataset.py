import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from pca import PCA

def generate_plane(d=2, dim=3, classes=2, num_samples=500, noise_std=0.05):
    """
    Generate a d-dimensional plane within a dim-dimensional space,
    add Gaussian noise, and assign labels based on partitioning.

    Parameters:
    - d (int): Dimensionality of the hyperplane.
    - dim (int): Ambient space dimension.
    - classes (int): Number of class partitions.
    - num_samples (int): Number of points to generate.
    - noise_std (float): Standard deviation of Gaussian noise.

    Returns:
    - data (numpy array): Generated points in `dim`-dimensional space.
    - labels (numpy array): Assigned class labels.
    """
    plane = np.random.randn(d, num_samples)
    extra_dims = np.random.randn(dim - d, num_samples) * 0.01  

    data = np.vstack((plane, extra_dims)).T  

    data += np.random.normal(0, noise_std, size=data.shape)

    labels = np.floor((data[:, 0] - np.min(data[:, 0])) / (np.max(data[:, 0]) - np.min(data[:, 0])) * classes)
    
    return data, labels.astype(int)

def load_dataset(path):
    dataset = np.load(path)
    return dataset['data'], dataset['target']

if __name__ == "__main__":
    data, labels = generate_plane(d=2, dim=3, classes=4)

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(121, projection='3d')
    scatter = ax.scatter(data[:, 0], data[:, 1], data[:, 2], c=labels, cmap='jet')

    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(data)

    ax2 = fig.add_subplot(122)
    pl = ax2.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, cmap='jet', alpha=0.5)
    ax2.set_title("PCA Reduced Data (2D)")

    plt.colorbar(pl)
    ax.set_title("Generated 2D Hyperplane in 3D Space")
    plt.show()
