import numpy as np

def trustworthiness(D, D_embedded, *, n_neighbors=5):
    """
    Computes the trustworthiness score to evaluate how well the local structure 
    is preserved after dimensionality reduction.
    
    Parameters:
    - D: numpy array, the distance matrix in the original high-dimensional space.
    - D_embedded: numpy array, the distance matrix in the lower-dimensional space.
    - n_neighbors: int, the number of nearest neighbors to consider.
    
    Returns:
    - float: Trustworthiness score in the range [0, 1], where 1 indicates perfect preservation.
    """
    n_samples = D.shape[0]

    # Check if n_neighbors is less than n_samples / 2
    if n_neighbors >= n_samples / 2:
        raise ValueError(
            f"n_neighbors ({n_neighbors}) should be less than n_samples / 2"
            f" ({n_samples / 2})"
        )

    # Set the diagonal to np.inf to exclude the points themselves from their own neighborhood
    np.fill_diagonal(D, np.inf)
    np.fill_diagonal(D_embedded, np.inf)
    
    # Get the indices of sorted distances in the original space
    ind_X = np.argsort(D, axis=1)
    
    # Get the k nearest neighbors in the embedded space
    ind_X_embedded = np.argsort(D_embedded, axis=1)[:, :n_neighbors]
    
    # Build an inverted index of neighbors in the input space
    inverted_index = np.zeros((n_samples, n_samples), dtype=int)
    ordered_indices = np.arange(n_samples + 1)
    inverted_index[ordered_indices[:-1, np.newaxis], ind_X] = ordered_indices[1:]
    
    # Calculate the ranks
    ranks = (
        inverted_index[ordered_indices[:-1, np.newaxis], ind_X_embedded] - n_neighbors
    )
    
    # Sum the positive ranks
    t = np.sum(ranks[ranks > 0])
    
    # Calculate the trustworthiness score
    denominator = n_samples * n_neighbors * (2.0 * n_samples - 3.0 * n_neighbors - 1.0)
    trust = 1.0 - t * (2.0 / denominator)
    
    return trust

def main():
    # Example data: 5 points in a high-dimensional space (3D) and their reduced 2D representation
    # Original high-dimensional space (3D)
    D_high = np.array([
        [0.0, 1.0, 2.0, 3.0, 4.0],
        [1.0, 0.0, 1.0, 2.0, 3.0],
        [2.0, 1.0, 0.0, 1.0, 2.0],
        [3.0, 2.0, 1.0, 0.0, 1.0],
        [4.0, 3.0, 2.0, 1.0, 0.0]
    ])

    # Reduced low-dimensional space (2D)
    D_low = np.array([
        [0.0, 1.0, 2.0, 3.0, 4.0],
        [1.0, 0.0, 1.0, 2.0, 3.0],
        [2.0, 1.0, 0.0, 1.0, 2.0],
        [3.0, 2.0, 1.0, 0.0, 1.0],
        [24.0, 3.0, 2.0, 21.0, 0.0]
    ])

    # Number of nearest neighbors to consider
    n_neighbors = 2

    # Compute trustworthiness
    trust_score = trustworthiness(D_high, D_low, n_neighbors=n_neighbors)
    print(f"Trustworthiness score: {trust_score}")


if __name__ == "__main__":
    main()
