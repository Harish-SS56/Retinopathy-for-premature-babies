"""
FastAPI Backend for Medical Image Segmentation
Uses TransUNet model for automatic fundus image segmentation
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
import torch
import numpy as np
from PIL import Image
import io
import base64
from pathlib import Path
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from models import get_model
import albumentations as A
from albumentations.pytorch import ToTensorV2

# Global model variable
model = None
device = None
transform = None

def load_model():
    """Load TransUNet model with trained weights"""
    global model, device, transform
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"✓ Using device: {device}")
    
    # Load model
    checkpoint_path = Path(__file__).parent.parent / "checkpoints" / "RIDGE" / "transunet" / "best_model.pth"
    
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found at {checkpoint_path}")
    
    print("⏳ Loading TransUNet model...")
    model = get_model('transunet', num_classes=1, img_size=512)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    # Define preprocessing transform
    transform = A.Compose([
        A.Resize(512, 512),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])
    
    print("✓ TransUNet model loaded successfully!")

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan event handler - runs on startup and shutdown"""
    # Startup: Load model
    try:
        load_model()
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        print("⚠️  Server will start but segmentation won't work until model is loaded")
    
    yield
    
    # Shutdown: Cleanup if needed
    print("👋 Shutting down...")

app = FastAPI(
    title="Medical Image Segmentation API",
    description="Automatic fundus image segmentation using TransUNet",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware - allow frontend to access API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],  # Vite and CRA default ports
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "status": "online",
        "message": "Medical Image Segmentation API",
        "model_loaded": model is not None
    }

@app.get("/health")
async def health_check():
    """Detailed health check"""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "device": str(device) if device else "not loaded",
        "cuda_available": torch.cuda.is_available()
    }

@app.post("/segment")
async def segment_image(file: UploadFile = File(...)):
    """
    Segment uploaded fundus image using TransUNet
    
    Args:
        file: Image file (PNG, JPG, JPEG)
        
    Returns:
        JSON with original image, segmentation mask, and overlay
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Please restart the server.")
    
    # Validate file type
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        # Read image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert('RGB')
        original_size = image.size
        
        # Preprocess
        image_np = np.array(image)
        transformed = transform(image=image_np)
        image_tensor = transformed['image'].unsqueeze(0).to(device)
        
        # Inference
        with torch.no_grad():
            output = model(image_tensor)
            
            # Handle different output formats
            if isinstance(output, tuple):
                output = output[0]
            
            # Apply sigmoid and threshold
            pred = torch.sigmoid(output)
            pred = (pred > 0.5).float()
            
            # Convert to numpy
            mask = pred.squeeze().cpu().numpy()
        
        # Resize mask to original size
        mask_pil = Image.fromarray((mask * 255).astype(np.uint8)).resize(original_size, Image.NEAREST)
        mask_np = np.array(mask_pil)
        
        # Create colored overlay (green for segmented regions)
        overlay = np.array(image).copy()
        overlay[mask_np > 127] = overlay[mask_np > 127] * 0.4 + np.array([0, 255, 0]) * 0.6
        
        # Convert images to base64
        def image_to_base64(img_array):
            img = Image.fromarray(img_array.astype(np.uint8))
            buffer = io.BytesIO()
            img.save(buffer, format='PNG')
            return base64.b64encode(buffer.getvalue()).decode()
        
        # Prepare response
        response = {
            "success": True,
            "original_image": image_to_base64(np.array(image)),
            "segmentation_mask": image_to_base64(mask_np),
            "overlay": image_to_base64(overlay),
            "image_size": original_size,
            "model": "TransUNet",
            "device": str(device)
        }
        
        return JSONResponse(content=response)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Segmentation failed: {str(e)}")

@app.post("/segment-batch")
async def segment_batch(files: list[UploadFile] = File(...)):
    """
    Segment multiple images at once
    
    Args:
        files: List of image files
        
    Returns:
        JSON with results for all images
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    if len(files) > 10:
        raise HTTPException(status_code=400, detail="Maximum 10 images per batch")
    
    results = []
    
    for file in files:
        try:
            # Process each image
            result = await segment_image(file)
            results.append({
                "filename": file.filename,
                "success": True,
                "data": result
            })
        except Exception as e:
            results.append({
                "filename": file.filename,
                "success": False,
                "error": str(e)
            })
    
    return JSONResponse(content={"results": results})

if __name__ == "__main__":
    import uvicorn
    print("🚀 Starting Medical Image Segmentation API...")
    print("📍 API will be available at: http://localhost:8000")
    print("📍 Docs available at: http://localhost:8000/docs")
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
