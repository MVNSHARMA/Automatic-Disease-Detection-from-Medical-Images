import io
import os
import uuid
import base64
from datetime import datetime
from typing import List, Optional

from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.sessions import SessionMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from PIL import Image

from .model import PredictionResult, load_model, predict_image, get_model_status
from .utils import allowed_file, save_upload_to_disk, preprocess_image
from .dataset_upload import router as dataset_router

# Load environment variables (explicit .env path for reliability)
ENV_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".env"))
if os.path.exists(ENV_PATH):
    load_dotenv(ENV_PATH)
else:
    load_dotenv()

UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "..", "uploads")
UPLOAD_DIR = os.path.abspath(UPLOAD_DIR)
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Initialize FastAPI app
app = FastAPI(title="Automatic Disease Detection API", version="1.0.0")

# CORS for local dev
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Session middleware
secret_key = os.getenv("SECRET_KEY")
if not secret_key:
    raise RuntimeError("SECRET_KEY is required. Create backend/.env from .env.example.")
app.add_middleware(SessionMiddleware, secret_key=secret_key)

# Mount uploads as static for previews
app.mount("/uploads", StaticFiles(directory=UPLOAD_DIR), name="uploads")

# Include dataset management routes
app.include_router(dataset_router)

# Lazily load model (mock by default)
MODEL = load_model()


class HistoryItem(BaseModel):
    id: str
    image_url: str
    disease: str
    confidence: float
    timestamp: str
    description: str
    measures: List[str]


class PredictResponse(BaseModel):
    id: str
    disease: str
    confidence: float
    description: str
    measures: List[str]
    image_url: str
    model_info: Optional[str] = None


@app.post("/api/predict", response_model=PredictResponse)
async def predict(request: Request, file: UploadFile = File(...)):
    if file is None or file.filename is None:
        raise HTTPException(status_code=400, detail="No file uploaded")

    if not allowed_file(file.filename):
        raise HTTPException(status_code=400, detail="Unsupported file type")

    # Save uploaded image to disk for history and report use
    try:
        saved_path, rel_url = await save_upload_to_disk(file, UPLOAD_DIR)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to save file: {exc}")

    # Open and preprocess image
    try:
        with Image.open(saved_path) as img:
            image_rgb = img.convert("RGB")
            input_array = preprocess_image(image_rgb)
    except Exception:
        raise HTTPException(status_code=400, detail="Unreadable or corrupted image")

    # Run prediction
    try:
        pred: PredictionResult = predict_image(MODEL, input_array)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Model inference failed: {exc}")

    # Build history item
    item_id = uuid.uuid4().hex
    history_item = {
        "id": item_id,
        "image_url": rel_url,
        "disease": pred.label,
        "confidence": round(pred.confidence * 100.0, 2),
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "description": pred.description,
        "measures": pred.measures,
    }

    # Store in session (per browser session)
    session_history: List[dict] = request.session.get("history", [])
    session_history.append(history_item)
    # keep only latest 20
    session_history = session_history[-20:]
    request.session["history"] = session_history

    return PredictResponse(
        id=item_id,
        disease=pred.label,
        confidence=round(pred.confidence * 100.0, 2),
        description=pred.description,
        measures=pred.measures,
        image_url=rel_url,
        model_info=pred.model_info,
    )


@app.get("/api/history", response_model=List[HistoryItem])
async def history(request: Request):
    return request.session.get("history", [])


@app.get("/api/model/status")
async def model_status():
    """Get information about the current model and available trained models"""
    return get_model_status()


@app.post("/api/model/reload")
async def reload_model():
    """Reload the model (useful after training new models)"""
    global MODEL
    MODEL = load_model()
    return {"message": "Model reloaded successfully", "status": get_model_status()}


# PDF report generation using ReportLab
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from reportlab.lib import utils


def draw_wrapped_text(c: canvas.Canvas, text: str, x: float, y: float, max_width: float, leading: float = 14):
    words = text.split()
    line = ""
    for word in words:
        test_line = (line + " " + word).strip()
        if c.stringWidth(test_line, "Helvetica", 11) <= max_width:
            line = test_line
        else:
            c.drawString(x, y, line)
            y -= leading
            line = word
    if line:
        c.drawString(x, y, line)
        y -= leading
    return y


@app.get("/api/report/{item_id}")
async def report(request: Request, item_id: str):
    # Find item in session history
    items: List[dict] = request.session.get("history", [])
    item = next((h for h in items if h.get("id") == item_id), None)
    if not item:
        raise HTTPException(status_code=404, detail="Report not found in session")

    # Build PDF in-memory
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4

    # Title
    c.setFont("Helvetica-Bold", 18)
    c.drawString(50, height - 50, "Disease Detection Report")

    # Meta
    c.setFont("Helvetica", 11)
    c.drawString(50, height - 80, f"ID: {item['id']}")
    c.drawString(50, height - 100, f"Date (UTC): {item['timestamp']}")

    # Image
    image_path = os.path.join(UPLOAD_DIR, os.path.basename(item["image_url"]))
    try:
        image_reader = ImageReader(image_path)
        img_width, img_height = image_reader.getSize()
        max_img_width = width - 100
        max_img_height = 300
        scale = min(max_img_width / img_width, max_img_height / img_height)
        draw_w = img_width * scale
        draw_h = img_height * scale
        img_x = 50
        img_y = height - 150 - draw_h
        c.drawImage(image_reader, img_x, img_y, width=draw_w, height=draw_h)
    except Exception:
        c.setFillColorRGB(1, 0, 0)
        c.drawString(50, height - 150, "[Image could not be embedded]")
        c.setFillColorRGB(0, 0, 0)

    # Results
    y = height - 470
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, y, f"Predicted Disease: {item['disease']}")
    y -= 20
    c.setFont("Helvetica", 11)
    c.drawString(50, y, f"Confidence: {item['confidence']}%")

    # Description
    y -= 30
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, y, "Description")
    y -= 18
    c.setFont("Helvetica", 11)
    y = draw_wrapped_text(c, item["description"], 50, y, width - 100)

    # Measures
    y -= 10
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, y, "Preventive Measures / Treatments")
    y -= 18
    c.setFont("Helvetica", 11)
    for m in item.get("measures", []):
        y = draw_wrapped_text(c, f"- {m}", 50, y, width - 100)

    c.showPage()
    c.save()
    buffer.seek(0)

    headers = {
        "Content-Disposition": f"attachment; filename=report_{item_id}.pdf"
    }
    return StreamingResponse(buffer, media_type="application/pdf", headers=headers)


@app.get("/api/health")
async def health():
    return {"status": "ok"} 