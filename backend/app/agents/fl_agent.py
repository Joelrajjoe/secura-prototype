import numpy as np

class FederatedLearningAgent:
    def __init__(self):
        # Store reputations of clients across rounds
        self.client_reputations = {}

    def aggregate_embeddings(self, client_data: list):
        """
        Innovation: Secure Aggregation Simulation (Additive Masking).
        Demonstrates how masks cancel out to provide the true aggregate without revealing individuals.
        """
        if not client_data:
            return None
            
        # 1. Masking Phase (Simulated)
        # Each client generates a random mask
        num_clients = len(client_data)
        masks = [np.random.normal(0, 10.0, len(client_data[0]['embedding'])) for _ in range(num_clients)]
        
        # Simulated Additive Masking logic: 
        # Client_i sends (Value_i + Mask_i)
        # However, the masks are pre-coordinated so that sum(masks) = 0
        sum_masks = np.sum(masks, axis=0)
        masks = [m - (sum_masks / num_clients) for m in masks] # Force sum to zero
        
        masked_updates = []
        for i, client in enumerate(client_data):
            emb_arr = np.array(client['embedding'])
            masked_updates.append(emb_arr + masks[i])
            
        # 2. Aggregation Phase
        # Server sums masked updates: sum(Value_i + Mask_i) = sum(Value_i) + sum(Mask_i)
        # Since sum(Mask_i) = 0, server gets the correct aggregate
        aggregate = np.sum(masked_updates, axis=0)
        global_embedding = aggregate / num_clients
        
        # Normalize
        norm = np.linalg.norm(global_embedding)
        if norm > 0:
            global_embedding = global_embedding / norm
            
        return global_embedding.tolist()

    def detect_client_drift(self, client_data: list, global_embedding: list):
        """
        Innovation: Client Drift Detection.
        Identifies outliers or malicious updates based on cosine distance from global center.
        """
        global_arr = np.array(global_embedding)
        updated_clients = []
        
        for client in client_data:
            emb_arr = np.array(client['embedding'])
            similarity = np.dot(emb_arr, global_arr) / (np.linalg.norm(emb_arr) * np.linalg.norm(global_arr))
            
            # Reputation logic: High similarity to global model = high reputation
            cid = client['client_id']
            if cid not in self.client_reputations:
                self.client_reputations[cid] = 1.0
                
            # Decrease reputation if similarity is too low (drift/malicious)
            if similarity < 0.7:
                self.client_reputations[cid] *= 0.9 # Penalty
            else:
                self.client_reputations[cid] = min(1.0, self.client_reputations[cid] * 1.05) # Recovery
                
            client['reputation'] = float(round(self.client_reputations[cid], 3))
            updated_clients.append(client)
            
        return updated_clients

    def simulate_clients(self, original_embedding: list, base_epsilon: float, num_clients: int = 5):
        clients = []
        from sklearn.metrics.pairwise import cosine_similarity
        orig_arr = np.array(original_embedding).reshape(1, -1)

        for i in range(num_clients):
            # Heterogeneity simulation
            client_epsilon = min(max(base_epsilon + np.random.uniform(-0.02, 0.02), 0.01), 0.5)
            
            # Use PrivacyAgent-like adaptive logic
            emb_arr = np.array(original_embedding)
            scale = 1.0 / client_epsilon # Simulation of DP scaling
            noise = np.random.laplace(0, scale * 0.05, emb_arr.shape) 
            perturbed = emb_arr + noise
            
            norm = np.linalg.norm(perturbed)
            if norm > 0:
                perturbed = perturbed / norm
            
            sim = float(cosine_similarity(orig_arr, perturbed.reshape(1, -1))[0][0])

            clients.append({
                "client_id": f"Client_{i+1}",
                "noise_epsilon": float(round(client_epsilon, 3)),
                "similarity": float(round(sim, 4)),
                "embedding": perturbed.tolist(),
                "reputation": float(self.client_reputations.get(f"Client_{i+1}", 1.0))
            })
        return clients
