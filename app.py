from io import BytesIO
import os

import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware


# ============================================================
# 1. Device
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# 2. CNN Architecture
#    This must match the architecture used during training.
# ============================================================

class CNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(
                in_channels=1,
                out_channels=32,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),

            nn.Linear(
                64 * 7 * 7,
                128
            ),

            nn.ReLU(),

            nn.Dropout(0.5),

            nn.Linear(
                128,
                10
            )
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# ============================================================
# 3. Load trained model
# ============================================================

MODEL_PATH = "mnist_cnn_pytorch.pth"

model = CNN().to(device)

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model file '{MODEL_PATH}' was not found. "
        "Place the trained .pth file in the same directory as app.py."
    )

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device
    )
)

model.eval()


# ============================================================
# 4. Image preprocessing
#    Same normalization used for MNIST training.
# ============================================================

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize(
        (0.1307,),
        (0.3081,)
    )
])


# ============================================================
# 5. FastAPI application
# ============================================================

app = FastAPI(
    title="MNIST CNN API",
    description="FastAPI inference API for a PyTorch MNIST CNN.",
    version="1.0.0"
)


# ============================================================
# 6. CORS Configuration
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# 7. Root endpoint
# ============================================================

@app.get("/")
def home():

    return {
        "message": "MNIST CNN API is running",
        "model": "PyTorch CNN",
        "device": str(device),
        "classes": list(range(10))
    }


# ============================================================
# 8. Health check
# ============================================================

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_loaded": True,
        "device": str(device)
    }


# ============================================================
# 9. Prediction endpoint
# ============================================================

@app.post("/predict")
async def predict(
    file: UploadFile = File(...)
):

    try:
        # Read uploaded image
        image_bytes = await file.read()

        if not image_bytes:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty."
            )

        # Open and convert image to grayscale
        image = Image.open(
            BytesIO(image_bytes)
        ).convert("L")

        # Apply preprocessing
        image_tensor = transform(image)

        # Add batch dimension: [1, 1, 28, 28]
        image_tensor = image_tensor.unsqueeze(0)

        # Move tensor to CPU/GPU
        image_tensor = image_tensor.to(device)

        # Perform inference
        with torch.no_grad():

            output = model(
                image_tensor
            )

            probabilities = torch.softmax(
                output,
                dim=1
            )

            predicted_digit = torch.argmax(
                probabilities,
                dim=1
            ).item()

            confidence = probabilities[
                0,
                predicted_digit
            ].item()

        # Return probability for every digit
        class_probabilities = {
            str(i): round(
                float(probabilities[0, i]),
                6
            )
            for i in range(10)
        }

        return {
            "filename": file.filename,
            "predicted_digit": predicted_digit,
            "confidence": round(
                confidence,
                6
            ),
            "probabilities": class_probabilities
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Could not process image: {str(e)}"
        )
