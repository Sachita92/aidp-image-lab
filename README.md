# AIDP Image Lab (Backend – Initial Implementation)

This repository contains the **initial backend implementation** for an AI image generator.

The backend exposes an API endpoint that accepts a text prompt and generates an image using **Stable Diffusion**.  
This work validates the image generation pipeline before integrating decentralized GPU compute (AIDP).

---

## Work Completed So Far

- FastAPI backend setup
- `POST /generate` endpoint implemented
- Text-to-image generation using Stable Diffusion
- Generated images are saved locally in an `outputs/` folder
- API tested successfully via Swagger UI

---

## Current Scope

At this stage:
- Image generation runs locally (CPU test)
- No frontend integration yet
- No AIDP GPU integration yet

This phase focuses on **verifying the core AI inference logic**.

---

## Tech Stack (Current)

- **Language:** Python  
- **Framework:** FastAPI  
- **AI Model:** Stable Diffusion (Hugging Face Diffusers)  
- **ML Backend:** PyTorch  

---

## Project Structure

backend/
├── main.py            # FastAPI app
├── generate.py        # Image generation logic
├── requirements.txt
└── outputs/           # Generated images


---

## How to Run Locally

```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload
```

In your browser:
```bash
http://127.0.0.1:8000/docs
```

Test the image generation endpoint:

```bash
POST /generate
{
  "prompt": "a cat sitting on a chair"
}
```
---

Output:
One image is generated per request
Generated images are stored in the outputs/ directory

---

Next Steps:
Integrate GPU compute using AIDP
Move inference to decentralized GPU nodes
Add a frontend interface
Improve performance and user experience

---

Note:
This document describes only the work completed so far.
The project will be expanded in future iterations to fully utilize AIDP GPU infrastructure.

---