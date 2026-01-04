from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from diffusers import StableDiffusionPipeline
import torch
import os
from datetime import datetime
import base64
from pathlib import Path

app = FastAPI(title="AI Image Generator")

# Create outputs directory if it doesn't exist
output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

# Load the Stable Diffusion model (lazy loading on first request)
model = None
device = "cuda" if torch.cuda.is_available() else "cpu"


def get_model():
    """Load the Stable Diffusion model on first use."""
    global model
    if model is None:
        print(f"Loading Stable Diffusion model on {device}...")
        model = StableDiffusionPipeline.from_pretrained(
            "runwayml/stable-diffusion-v1-5",
            torch_dtype=torch.float16 if device == "cuda" else torch.float32
        )
        model = model.to(device)
        print("Model loaded successfully!")
    return model


class GenerateRequest(BaseModel):
    prompt: str


@app.post("/generate")
async def generate_image(request: GenerateRequest):
    """
    Generate an image from a text prompt using Stable Diffusion.
    """
    try:
        if not request.prompt or not request.prompt.strip():
            raise HTTPException(status_code=400, detail="Prompt cannot be empty")
        
        # Get the model
        pipeline = get_model()
        
        # Generate image
        print(f"Generating image for prompt: {request.prompt}")
        with torch.no_grad():
            image = pipeline(request.prompt).images[0]
        
        # Save image
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"image_{timestamp}.png"
        filepath = output_dir / filename
        image.save(filepath)
        
        # Convert image to base64
        with open(filepath, "rb") as image_file:
            image_base64 = base64.b64encode(image_file.read()).decode("utf-8")
        
        return JSONResponse(content={
            "status": "success",
            "filepath": str(filepath),
            "filename": filename,
            "image_base64": image_base64
        })
    
    except Exception as e:
        print(f"Error generating image: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error generating image: {str(e)}")


@app.get("/")
async def root():
    return {"message": "AI Image Generator API", "endpoint": "/generate"}


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "device": device,
        "model_loaded": model is not None
    }

