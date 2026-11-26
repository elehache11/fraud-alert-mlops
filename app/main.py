import joblib
import json
import math

import pandas as pd

from fastapi import FastAPI, HTTPException
from pathlib import Path
from pydantic import BaseModel

#Rutas y configuración del proyecto
BASE = Path(__file__).resolve().parent.parent

with open(BASE / "config/model_config.json", encoding = "utf-8-sig") as f:
    config = json.load(f)

#Carga del modelo entrenado
modelo = joblib.load(BASE / config["model_path"])
UMBRAL = config["threshold"]

#Variables de entrada en el orden original
VARIABLES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]

#Inicialización de la API
app = FastAPI(
    title = "Clasificación de alertas de fraude",
    description = "Servicio de inferencia mediante Random Forest",
    version = config["model_version"]
)

class Transaccion(BaseModel):
    features: list[float]

#Endpoint de verificación del servicio
@app.get("/health")
def health():
    return {
        "estado": "operativo",
        "modelo": config["model_name"],
        "version": config["model_version"],
        "umbral": UMBRAL
    }

#Endpoint de clasificación
@app.post("/predict")
def predict(transaccion: Transaccion):

    if len(transaccion.features) != len(VARIABLES):
        raise HTTPException(
            status_code = 400,
            detail = "Se requieren exactamente 30 variables de entrada."
        )

    if not all(math.isfinite(v) for v in transaccion.features):
        raise HTTPException(
            status_code = 400,
            detail = "Todas las variables deben ser valores finitos."
        )

    datos = pd.DataFrame(
        [transaccion.features],
        columns=VARIABLES
    )

    probabilidad = float(modelo.predict_proba(datos)[0, 1])
    clasificacion = int(probabilidad >= UMBRAL)

    return {
        "probabilidad_fraude": round(probabilidad, 6),
        "clasificacion": clasificacion,
        "resultado": "Fraude" if clasificacion == 1 else "No fraude",
        "umbral": UMBRAL,
        "version_modelo": config["model_version"]
    }
