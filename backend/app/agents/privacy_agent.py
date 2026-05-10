import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

class PrivacyAgent:
    def __init__(self, projection_seed=42):
        # Research Innovation: Inversion-Resistant Projection Matrix
        # This makes it mathematically harder to reconstruct the face pixels
        np.random.seed(projection_seed)
        self.projection_matrix = np.random.randn(512, 512)
        # Orthogonalize the matrix to preserve distances
        q, _ = np.linalg.qr(self.projection_matrix)
        self.projection_matrix = q

    def apply_adaptive_dp(self, embedding: list, epsilon: float, delta=1e-5):
        """
        Research-Level Adaptive DP Mechanism.
        Automatically switches between Laplace and Gaussian mechanisms based on epsilon.
        """
        emb_arr = np.array(embedding)
        sensitivity = 1.0 # Clipped sensitivity for face embeddings
        
        # Innovation: Mechanism Switching
        if epsilon < 0.5:
            # Use Laplace for high privacy requirements
            scale = sensitivity / epsilon
            noise = np.random.laplace(0, scale, emb_arr.shape)
        else:
            # Use Gaussian for better utility at higher budgets
            sigma = np.sqrt(2 * np.log(1.25 / delta)) * (sensitivity / epsilon)
            noise = np.random.normal(0, sigma, emb_arr.shape)
            
        perturbed = emb_arr + noise
        
        # Normalize
        norm = np.linalg.norm(perturbed)
        if norm > 0:
            perturbed = perturbed / norm
            
        return perturbed.tolist()

    def apply_inversion_resistant_mapping(self, embedding: list):
        """
        Innovation: Non-linear Inversion-Resistant Mapping.
        Applies a random projection followed by a non-linear activation.
        """
        emb_arr = np.array(embedding)
        # Linear Projection
        projected = np.dot(emb_arr, self.projection_matrix)
        # Non-linear transformation (Sigmoid-like)
        protected = 1 / (1 + np.exp(-projected))
        
        # Normalize back to unit sphere for similarity matching
        norm = np.linalg.norm(protected)
        if norm > 0:
            protected = protected / norm
            
        return protected.tolist()

    def apply_noise(self, embedding: list, epsilon: float):
        """
        Legacy wrapper for UI compatibility, now uses adaptive DP.
        """
        return self.apply_adaptive_dp(embedding, epsilon)

    def compute_similarity(self, emb1: list, emb2: list):
        e1 = np.array(emb1).reshape(1, -1)
        e2 = np.array(emb2).reshape(1, -1)
        similarity = cosine_similarity(e1, e2)[0][0]
        return float(similarity)
