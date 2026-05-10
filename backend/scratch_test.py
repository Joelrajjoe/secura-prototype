import torch
from facenet_pytorch import MTCNN, InceptionResnetV1
from PIL import Image
import io
import numpy as np

def test():
    try:
        print("Checking device...")
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {device}")
        
        print("Initializing MTCNN...")
        mtcnn = MTCNN(keep_all=False, device=device)
        
        print("Initializing InceptionResnetV1...")
        resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)
        
        print("Creating dummy image...")
        # Create a dummy RGB image
        img = Image.fromarray(np.uint8(np.random.rand(160, 160, 3) * 255))
        
        print("Detecting face...")
        face_tensor = mtcnn(img)
        
        if face_tensor is None:
            print("No face detected (expected for random noise)")
        else:
            print("Face detected!")
            face_tensor = face_tensor.unsqueeze(0).to(device)
            print("Extracting embedding...")
            with torch.no_grad():
                embedding_tensor = resnet(face_tensor)
            print(f"Embedding shape: {embedding_tensor.shape}")
        
        print("Test passed!")
    except Exception as e:
        print(f"Test failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test()
