"""
WeSee IA — serviço de detecção de objetos (YOLO11 + FastAPI).

O Backend-atlas chama `POST /detect` (multipart, campo `file`) e espera:
  {"image_width": 640, "image_height": 480,
   "detections": [{"class": "Person", "confidence": 0.91, "x": 120.0, "y": 40.0, "width": 80.0, "height": 210.0}]}
onde x/y = canto SUPERIOR ESQUERDO da caixa e tudo em pixels da imagem enviada.
Quem calcula posição (esquerda/frente/direita), proximidade e a frase em português é o backend.
"""
import io
import os
import threading

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

MODEL_PATH = os.getenv("WESEE_MODEL", os.path.join(os.path.dirname(os.path.abspath(__file__)), "best.pt"))
CONF = float(os.getenv("WESEE_CONF", "0.25"))      # confiança mínima da IA (o backend filtra de novo com ATLAS_MIN_CONFIDENCE)
IOU = float(os.getenv("WESEE_IOU", "0.5"))
IMGSZ = int(os.getenv("WESEE_IMGSZ", "640"))
MAX_DET = int(os.getenv("WESEE_MAX_DET", "40"))

app = FastAPI(title="WeSee IA", version="1.0.0", description="Detecção de objetos para o app WeSee")

_model = None
_lock = threading.Lock()  # o predict do ultralytics não é thread-safe


def get_model():
    """Carrega o modelo uma única vez (lazy: facilita testar sem GPU/torch)."""
    global _model
    if _model is None:
        from ultralytics import YOLO  # import tardio

        _model = YOLO(MODEL_PATH)
    return _model


def run_inference(image: Image.Image):
    model = get_model()
    with _lock:
        return model.predict(image, conf=CONF, iou=IOU, imgsz=IMGSZ, max_det=MAX_DET, verbose=False)[0]


@app.get("/health")
def health():
    return {"status": "ok", "model": os.path.basename(MODEL_PATH), "conf": CONF, "imgsz": IMGSZ}


@app.post("/detect")
def detect(file: UploadFile = File(...)):
    data = file.file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Imagem vazia.")
    try:
        image = Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="Arquivo não é uma imagem válida (envie JPG ou PNG).")

    result = run_inference(image)
    names = result.names
    width, height = image.size
    detections = []
    for box in result.boxes:
        x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
        detections.append({
            "class": str(names[int(box.cls[0])]),
            "confidence": round(float(box.conf[0]), 4),
            "x": round(max(x1, 0.0), 1),
            "y": round(max(y1, 0.0), 1),
            "width": round(max(x2 - x1, 1.0), 1),
            "height": round(max(y2 - y1, 1.0), 1),
        })
    detections.sort(key=lambda d: d["confidence"], reverse=True)
    return {"image_width": width, "image_height": height, "detections": detections}
