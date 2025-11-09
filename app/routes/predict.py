from fastapi import APIRouter, UploadFile, File
from fastapi.responses import JSONResponse
from PIL import Image
import io

from app.core.model_loader import load_model
from app.utils.image_preprocess import preprocess_image

router = APIRouter(prefix="/predict", tags=["Classificação"])

model, labels = load_model()

@router.post("/")
async def predict(file: UploadFile = File(...)):
    """Recebe uma imagem e retorna a classificação"""
    try:
        image = Image.open(io.BytesIO(await file.read())).convert("RGB")
        features = preprocess_image(image)
        pred = model.predict(features)[0]
        proba = model.predict_proba(features)[0].tolist()

        return JSONResponse({
            "predicted_label": labels.get(int(pred), "Desconhecida"),
            "probabilities": {
                "ARTIFICIAL": round(proba[0], 4),
                "REAL": round(proba[1], 4)
            }
        })
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=400)
