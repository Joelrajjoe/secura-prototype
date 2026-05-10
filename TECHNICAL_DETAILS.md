# SECURA v2.0: Technical Project Documentation

## 1. Project Motivation
The rapid adoption of facial recognition has raised significant privacy concerns regarding the centralized storage of raw facial templates. **SECURA** addresses this by proposing a decentralized, privacy-preserving framework using Federated Learning (FL) and Differential Privacy (DP).

## 2. The 5-Layer Architectural Model

### Layer 1: Extraction (Perception)
*   **Backbone**: MobileFaceNet.
*   **Logic**: Converts a 160x160 face image into a 512-dimensional embedding.
*   **Optimization**: Pre-configured for ONNX export to support edge devices (Android/iOS).

### Layer 2: Privacy (Perturbation)
*   **Adaptive DP**: $M(x) = x + \text{Noise}(\Delta f / \epsilon)$.
*   **Mechanism**:
    *   **Laplace**: Used for high-privacy regimes ($\epsilon < 0.5$).
    *   **Gaussian**: Used for high-utility regimes.
*   **Inversion-Resistant Mapping**: Applies a non-linear projection $P(x) = \sigma(W \cdot x + b)$ where $W$ is a random orthogonal matrix. This ensures $x$ cannot be recovered even if $P(x)$ is leaked.

### Layer 3: Federated (Aggregation)
*   **Secure Aggregation**: $A = \sum_{i=1}^{n} (x_i + m_i) \text{ where } \sum m_i = 0$.
*   **Reputation System**: $R_{t+1} = R_t \cdot \alpha$ if similarity $< \text{Threshold}$.

### Layer 4: Security (Adversarial)
*   **Model Inversion Attack (MIA)**: Simulates an optimization process to minimize $\|E(x) - e\|_{\text{target}}$.
*   **Membership Inference**: Uses a shadow model approach to predict if $x \in \mathcal{D}_{\text{train}}$.

### Layer 5: Observability (Visualization)
*   **FedX (Federated Explainability)**: Visualizes the epsilon-accuracy tradeoff curve in real-time.

## 3. Mathematical Foundations

### Differential Privacy
The system guarantees $(\epsilon, \delta)$-Differential Privacy by ensuring that for any two neighboring datasets $D_1, D_2$:
$$\Pr[K(D_1) \in S] \le e^\epsilon \Pr[K(D_2) \in S] + \delta$$

### Secure Aggregation (Additive Masking)
Clients $C_i$ and $C_j$ agree on a secret $s_{ij}$.
Mask $m_i = \sum_{j>i} s_{ij} - \sum_{j<i} s_{ji}$.
When the server sums $x_i + m_i$, all $s_{ij}$ cancel out.

## 4. Performance Benchmarks (Simulated)
*   **Base Accuracy**: 99.2% (LFW)
*   **Protected Accuracy (ε=1.0)**: 88-92%
*   **Inversion Resistance (RFS)**: 0.72 (v2.0) vs 0.12 (Baseline)

## 5. Deployment Strategy
1.  **Mobile Client**: Local MTCNN + MobileFaceNet.
2.  **Edge Node**: Local ADP Perturbation.
3.  **Aggregator**: Masked FedAvg.
4.  **Audit**: Continuous Security Monitoring.

---
*Developed for research purposes in Private Biometrics and Federated Systems.*
