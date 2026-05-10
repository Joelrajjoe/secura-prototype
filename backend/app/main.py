import os
# Force all models to download into the project folder (E:\secura\backend\models)
# This prevents cluttering the C: drive and ensures research reproducibility
os.environ['TORCH_HOME'] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models")

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from app.agents.orchestrator_agent import OrchestratorAgent
from pydantic import BaseModel
from typing import List, Optional
import traceback
from app.storage import save_user, load_users

app = FastAPI(title="SECURA API v2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

orchestrator = OrchestratorAgent()

@app.get("/")
async def root():
    return RedirectResponse(url="http://localhost:5500")

class PerturbRequest(BaseModel):
    embedding: List[float]
    epsilon: float
    use_inversion_resistance: bool = False

class FederatedRequest(BaseModel):
    embedding: List[float]
    epsilon: float

class AuditRequest(BaseModel):
    embedding: List[float]
    is_protected: bool
    client_data: Optional[List[dict]] = None

@app.post("/extract")
def extract_face(file: UploadFile = File(...)):
    try:
        contents = file.file.read()
        embedding = orchestrator.process_image(contents)
        if embedding is None:
            raise HTTPException(status_code=400, detail="No face detected in the image.")
        return {"embedding": embedding}
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/perturb")
def perturb_embedding(request: PerturbRequest):
    try:
        perturbed, similarity = orchestrator.perturb_embedding(
            request.embedding, 
            request.epsilon, 
            request.use_inversion_resistance
        )
        return {
            "perturbed_embedding": perturbed,
            "similarity": similarity
        }
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/federated")
def federated_simulation(request: FederatedRequest):
    try:
        global_emb, global_sim, clients = orchestrator.run_federated_simulation(request.embedding, request.epsilon)
        return {
            "global_embedding": global_emb,
            "global_similarity": global_sim,
            "clients": clients
        }
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/security_audit")
def security_audit(request: AuditRequest):
    try:
        results = orchestrator.run_security_audit(request.embedding, request.is_protected, request.client_data)
        return results
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

class ExtractRequest(BaseModel):
    embedding: List[float] = None

@app.post("/evaluate")
def evaluate(request: ExtractRequest = None):
    try:
        embedding = request.embedding if request else None
        data = orchestrator.get_research_evaluation(embedding)
        return data
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/export/{format}")
def export_model(format: str):
    try:
        path = orchestrator.export_model(format)
        return {"status": "success", "path": path}
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

class RegisterRequest(BaseModel):
    user_id: str
    embedding: List[float]

@app.post("/register")
async def register_user(request: RegisterRequest):
    save_user(request.user_id, request.embedding)
    return {"status": "success", "user_id": request.user_id}

@app.post("/match")
async def match_user(request: ExtractRequest):
    users = load_users()
    best_match = None
    best_score = 0

    for uid, emb in users.items():
        sim = orchestrator.privacy_agent.compute_similarity(request.embedding, emb)
        if sim > best_score:
            best_score = sim
            best_match = uid

    return {
        "user": best_match,
        "similarity": float(round(best_score, 4))
    }

@app.get("/dataset/samples")
def get_samples(num: int = 5):
    try:
        sample_paths = orchestrator.get_dataset_samples(num)
        samples = []
        import base64
        for path in sample_paths:
            with open(path, "rb") as f:
                encoded = base64.b64encode(f.read()).decode("utf-8")
                samples.append({
                    "name": os.path.basename(os.path.dirname(path)),
                    "image": encoded
                })
        return samples
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
