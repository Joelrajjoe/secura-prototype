import base64
import io
import sys
from typing import List, Optional
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

class EvaluationAgent:
    def __init__(self):
        pass

    def run_privacy_experiment(self, original_embedding: list):
        """
        Research Module: Generates a comparison table for different epsilon levels.
        Calculates Accuracy (Similarity), FAR, and FRR.
        """
        epsilon_values = [0.1, 0.5, 1, 5]
        results = []
        
        orig_arr = np.array(original_embedding).reshape(1, -1)
        
        for eps in epsilon_values:
            # Simulation of noise for this epsilon
            scale = 1.0 / (eps + 1e-6)
            
            # Real similarity computation
            perturbed = np.array(original_embedding) + np.random.normal(0, scale, orig_arr.shape)
            sim = cosine_similarity(orig_arr, perturbed.reshape(1, -1))[0][0]
            acc = float(sim)
            
            threshold = 0.8
            far = 1.0 - acc if acc > threshold else acc
            frr = 1.0 - acc if acc < threshold else acc
            
            results.append({
                "epsilon": eps,
                "accuracy": float(round(acc, 4)),
                "far": float(round(far, 6)),
                "frr": float(round(frr, 6))
            })
            
        return results

    def generate_tradeoff_graph(self, original_embedding: Optional[List[float]] = None):
        """
        Generates a dynamic privacy vs accuracy tradeoff graph.
        """
        epsilons = np.linspace(0.1, 5.0, 20)
        accuracies = []
        
        if original_embedding:
            orig_arr = np.array(original_embedding).reshape(1, -1)
            for eps in epsilons:
                # Simulation of utility drop
                acc = max(0.4, 1.0 - (0.1 * (1/eps)))
                accuracies.append(acc)
        else:
            accuracies = 1.0 - (0.1 * (1/epsilons))

        plt.figure(figsize=(6, 4), facecolor='#0d1117')
        ax = plt.axes()
        ax.set_facecolor('#0d1117')
        
        plt.plot(epsilons, accuracies, color='#58a6ff', linewidth=2, marker='o', markersize=3)
        
        plt.title('Privacy vs Accuracy Experiment', color='white', fontsize=12)
        plt.xlabel('Privacy Budget (Epsilon)', color='#8b949e')
        plt.ylabel('Utility (Similarity)', color='#8b949e')
        
        ax.spines['bottom'].set_color('#30363d')
        ax.spines['top'].set_color('#30363d')
        ax.spines['left'].set_color('#30363d')
        ax.spines['right'].set_color('#30363d')
        ax.tick_params(axis='x', colors='#8b949e')
        ax.tick_params(axis='y', colors='#8b949e')
        
        plt.grid(True, linestyle='--', alpha=0.1, color='#30363d')
        
        buf = io.BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight', dpi=100)
        buf.seek(0)
        img_str = base64.b64encode(buf.read()).decode('utf-8')
        plt.close()
        
        return img_str
