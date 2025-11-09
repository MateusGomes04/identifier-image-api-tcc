from fastapi import FastAPI
from app.routes.predict import router as predict_router
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="Image Classifier API",
    description="Classifica imagens como ARTIFICIAL ou REAL.",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Rotas
app.include_router(predict_router)

@app.get("/", tags=["Status"])
def root():
    return {"message": "🚀 API de classificação de imagens está online!"}
