import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models
from facenet_pytorch import MTCNN
from PIL import Image
import io
import os
import tarfile
import urllib.request
import glob

class MobileFaceNet(nn.Module):
    def __init__(self, embedding_size=512):
        super(MobileFaceNet, self).__init__()
        # Use MobileNetV2 as the backbone for edge optimization
        # Use modern weights API to avoid warnings
        weights = models.MobileNet_V2_Weights.DEFAULT
        backbone = models.mobilenet_v2(weights=weights).features
        self.backbone = backbone
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(1280, embedding_size)

    def forward(self, x):
        x = self.backbone(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

class LFWDatasetManager:
    def __init__(self, root_dir="data/lfw"):
        self.root_dir = root_dir
        self.url = "http://vis-www.cs.umass.edu/lfw/lfw.tgz"
        
    def download_and_extract(self):

        if os.path.exists(self.root_dir) and os.listdir(self.root_dir):
            print("LFW dataset already exists.")
            return

        os.makedirs(self.root_dir, exist_ok=True)

        tgz_path = os.path.join(self.root_dir, "lfw.tgz")

        print("Downloading LFW dataset...")
        urllib.request.urlretrieve(self.url, tgz_path)

        print("Extracting dataset...")
        with tarfile.open(tgz_path, "r:gz") as tar:
            tar.extractall(path=self.root_dir)

        os.remove(tgz_path)
        print("LFW dataset ready.")

    def get_sample_images(self, num=5):
        images = glob.glob(os.path.join(self.root_dir, "lfw", "*", "*.jpg"))
        return images[:num]

class FaceProcessingAgent:
    def __init__(self):
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        
        # Research Upgrade: Store models in the project folder, not C drive
        self.model_dir = os.path.join(os.getcwd(), "models")
        os.makedirs(self.model_dir, exist_ok=True)
        torch.hub.set_dir(self.model_dir)
        os.environ['TORCH_HOME'] = self.model_dir
        
        self.mtcnn = MTCNN(keep_all=False, device=self.device)
        
        # Research Upgrade: MobileFaceNet with ArcFace potential
        self.model = MobileFaceNet().eval().to(self.device)
        self.lfw_manager = LFWDatasetManager()
        self.lfw_manager.download_and_extract()

    def extract_embedding(self, image_bytes: bytes):
        try:
            img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
            face_tensor = self.mtcnn(img)
            
            if face_tensor is None:
                return None
            
            face_tensor = face_tensor.unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                embedding_tensor = self.model(face_tensor)
            
            embedding = embedding_tensor.squeeze().cpu().numpy()
            
            # L2 Normalization
            norm = np.linalg.norm(embedding)
            if norm > 0:
                embedding = embedding / norm
            
            return embedding.tolist()
            
        except Exception as e:
            print(f"Error in extract_embedding: {e}")
            return None

    def export_to_onnx(self, path="models/secura_mobilefacenet.onnx"):
        print(f"Exporting model to ONNX at {path}...")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        dummy_input = torch.randn(1, 3, 160, 160).to(self.device)
        torch.onnx.export(self.model, dummy_input, path, opset_version=11)
        return path

    def export_to_tflite(self, path="models/secura_mobilefacenet.tflite"):
        print("Preparing hooks for TFLite export...")
        # Note: In a real environment, this would involve onnx2tf or similar
        # For research simulation, we log the readiness
        return "TFLite export hook ready (Requires onnx2tf environment)"
