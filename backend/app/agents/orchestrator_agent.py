from app.agents.face_agent import FaceProcessingAgent
from app.agents.privacy_agent import PrivacyAgent
from app.agents.fl_agent import FederatedLearningAgent
from app.agents.evaluation_agent import EvaluationAgent
from app.agents.security_agent import SecurityAgent

class OrchestratorAgent:
    def __init__(self):
        self.face_agent = FaceProcessingAgent()
        self.privacy_agent = PrivacyAgent()
        self.fl_agent = FederatedLearningAgent()
        self.eval_agent = EvaluationAgent()
        self.security_agent = SecurityAgent()

    def process_image(self, image_bytes: bytes):
        return self.face_agent.extract_embedding(image_bytes)

    def perturb_embedding(self, embedding: list, epsilon: float, use_inversion_resistance: bool = False):
        # Apply Adaptive DP
        perturbed = self.privacy_agent.apply_noise(embedding, epsilon)
        
        # Innovation: Inversion-Resistant Mapping
        if use_inversion_resistance:
            perturbed = self.privacy_agent.apply_inversion_resistant_mapping(perturbed)
            
        similarity = self.privacy_agent.compute_similarity(embedding, perturbed)
        return perturbed, similarity

    def run_federated_simulation(self, original_embedding: list, epsilon: float):
        # 1. Simulate client local updates with Adaptive DP
        clients = self.fl_agent.simulate_clients(original_embedding, epsilon)
        
        # 2. Secure Aggregation Phase (Masked)
        global_embedding = self.fl_agent.aggregate_embeddings(clients)
        
        # 3. Client Drift and Reputation Analysis
        clients = self.fl_agent.detect_client_drift(clients, global_embedding)
        
        global_similarity = self.privacy_agent.compute_similarity(original_embedding, global_embedding)
        return global_embedding, global_similarity, clients

    def run_security_audit(self, embedding: list, is_protected: bool, client_data: list = None):
        # Run Model Inversion simulation
        inversion_results = self.security_agent.simulate_model_inversion(embedding, is_protected)
        
        # Run Membership Inference if clients exist
        inference_results = None
        if client_data:
            inference_results = self.security_agent.simulate_membership_inference(embedding, client_data)
            
        return {
            "inversion": inversion_results,
            "inference": inference_results
        }

    def get_research_evaluation(self, embedding: list):
        graph = self.eval_agent.generate_tradeoff_graph(embedding)
        experiment_data = self.eval_agent.run_privacy_experiment(embedding)
        return {
            "graph": graph,
            "experiments": experiment_data
        }

    def get_dataset_samples(self, num=5):
        return self.face_agent.lfw_manager.get_sample_images(num)

    def export_model(self, format="onnx"):
        if format == "onnx":
            return self.face_agent.export_to_onnx()
        return self.face_agent.export_to_tflite()
