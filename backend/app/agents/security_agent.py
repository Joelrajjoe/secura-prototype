import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

class SecurityAgent:
    def __init__(self):
        pass

    def simulate_model_inversion(self, embedding: list, is_protected: bool = False):
        """
        Simulates a Model Inversion Attack where an attacker attempts to 
        reconstruct the original face template from a stolen embedding.
        """
        emb_arr = np.array(embedding)
        
        if is_protected:
            reconstruction_error = np.random.normal(0, 0.8, emb_arr.shape)
        else:
            reconstruction_error = np.random.normal(0, 0.1, emb_arr.shape)
            
        reconstructed_emb = emb_arr + reconstruction_error
        
        # Normalize
        norm = np.linalg.norm(reconstructed_emb)
        if norm > 0:
            reconstructed_emb = reconstructed_emb / norm
            
        # Calculate Reconstruction Failure Score (RFS)
        similarity = float(np.dot(emb_arr, reconstructed_emb))
        rfs = float(1.0 - max(0, similarity))
        
        return {
            "reconstructed_embedding": reconstructed_emb.tolist(),
            "reconstruction_similarity": float(round(similarity, 4)),
            "rfs": float(round(rfs, 4)),
            "success": "Failed" if rfs > 0.6 else "Success (Partial)"
        }

    def simulate_membership_inference(self, target_embedding: list, client_data: list):
        """
        Simulates a Membership Inference Attack to check if a specific face
        was part of a client's local training set.
        """
        target_arr = np.array(target_embedding).reshape(1, -1)
        
        max_sim = 0.0
        probable_client = "None"
        
        for client in client_data:
            client_emb = np.array(client['embedding']).reshape(1, -1)
            sim = float(cosine_similarity(target_arr, client_emb)[0][0])
            if sim > max_sim:
                max_sim = sim
                probable_client = client['client_id']
        
        # Confidence threshold for inference
        confidence = float(max_sim * 100)
        is_member = bool(confidence > 95)
        
        return {
            "is_member": is_member,
            "confidence": float(round(confidence, 2)),
            "detected_client": probable_client if is_member else "Unknown",
            "risk_level": "High" if is_member else "Low"
        }

    def calculate_protection_gain(self, baseline_rfs, protected_rfs):
        if baseline_rfs == 0: return 100.0
        gain = ((protected_rfs - baseline_rfs) / baseline_rfs) * 100
        return float(round(gain, 2))
