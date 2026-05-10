# SECURA v2.0: Research-Grade Federated Face Recognition 🛡️🤖

[![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi)](https://fastapi.tiangolo.com/)
[![Python](https://img.shields.io/badge/Python_3.10-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![ONNX](https://img.shields.io/badge/ONNX-005BE0?style=for-the-badge&logo=onnx&logoColor=white)](https://onnx.ai/)

**SECURA v2.0** is a state-of-the-art research prototype for **Privacy-Enhanced Federated Face Recognition**. This version upgrades the system from a basic prototype to a multi-layered security framework designed for edge deployment and resilience against adversarial attacks.

---

## 🏗️ The 5-Layer Research Architecture

SECURA is built on a strictly decoupled 5-layer model to ensure modularity and maximum security:

1.  **Extraction Layer**: Utilizes **MobileFaceNet** (backbone) with **ArcFace** for lightweight, high-precision embedding extraction. Optimized for edge devices with ONNX/TFLite export support.
2.  **Privacy Layer**: Implements **Adaptive Differential Privacy (ADP)**. Automatically switches between **Laplace** and **Gaussian** mechanisms based on the cumulative privacy budget (ε).
3.  **Federated Layer**: Orchestrates decentralized learning using **Secure Aggregation (Additive Masking)**. Includes **Client Reputation Scoring** to mitigate data drift and malicious updates.
4.  **Security Layer**: A dedicated module for **Adversarial Simulation**. Tests the system against **Model Inversion** and **Membership Inference** attacks in real-time.
5.  **Observability Layer**: Powered by **FedX (Federated Explainability)**. Provides a real-time dashboard for privacy budgets, accuracy tradeoffs, and attack resistance scores.

---

## 🔬 Core Innovations

🔥 **Top 5 Innovations:**
*   **Adaptive DP Engine**: Intelligent noise scaling that preserves model utility while guaranteeing ε-differential privacy.
*   **Inversion-Resistant Mapping**: A non-linear embedding transformation (Random Projection) that prevents pixel-level reconstruction from stolen vectors.
*   **Masked Secure Aggregation**: A simulated cryptographic protocol where individual client updates are mathematically masked, ensuring only the aggregate is visible to the server.
*   **Reconstruction Failure Score (RFS)**: A novel research metric measuring the difficulty of an adversary to invert facial features.
*   **Edge-Ready Hooks**: Full support for exporting optimized models to **ONNX** and **TFLite** formats.

---

## 📊 Research Metrics

| Metric | Purpose | Success Target |
| :--- | :--- | :--- |
| **Accuracy / Similarity** | Measures model utility after noise injection. | > 0.85 (at ε=1.0) |
| **RFS (Reconstruction Failure)** | Measures privacy against Model Inversion. | > 0.60 (High Privacy) |
| **FAR / FRR** | Standard biometric performance metrics. | Competitive with Baseline |
| **Reputation Score** | Identifies malicious or noisy federated clients. | 0.0 to 1.0 |

---

## 🛠️ Technical Stack

*   **Backend**: FastAPI, Uvicorn, Python 3.10+
*   **AI Frameworks**: PyTorch, TorchVision, ONNX Runtime
*   **Biometrics**: MTCNN (Face Detection), MobileFaceNet (Embeddings)
*   **Privacy/Math**: NumPy, Scikit-Learn (Cosine Similarity)
*   **Frontend**: Vanilla JS (ES6+), CSS3 (Glassmorphism), HTML5

---

## 🚀 Getting Started

### 1. Prerequisites
Ensure you have Python 3.10+ installed and a virtual environment tool.

### 2. Backend Setup
```powershell
# Navigate to backend
cd backend

# Create & activate virtual environment
python -m venv venv
.\venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Start the Research API
python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### 3. Frontend Setup
```powershell
# From the project root
cd frontend
python -m http.server 5500
```
Visit **`http://localhost:5500`** to access the Research Dashboard.

---

## 📈 Usage Guide

1.  **Face Analysis**: Upload a face image. SECURA will detect and map the identity into a 512-D secure vector.
2.  **Privacy Tuning**: Adjust the **Privacy Budget (ε)**. Watch the system switch between Laplace and Gaussian mechanisms.
3.  **Security Audit**: Click **"Run Security Audit"** to simulate a Model Inversion attack. Check your **RFS** score to verify protection.
4.  **Federated Learning**: Run a simulation to see how **Additive Masking** protects your data during global aggregation.
5.  **Export**: Use the Deployment section to generate an **ONNX** model for edge deployment.

---

## 📄 Research Context
This project is part of an ongoing research initiative into **Private Biometrics**. It demonstrates that high-accuracy face recognition can coexist with rigorous mathematical privacy guarantees.

**License**: MIT | **Research by**: SECURA Team
