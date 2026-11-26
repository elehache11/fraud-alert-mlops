import joblib
import json

import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.metrics import recall_score, precision_score

BASE = Path(__file__).resolve().parent.parent

with open(
    BASE / "config/model_config.json",
    encoding="utf-8-sig"
) as f:
    config = json.load(f)

modelo = joblib.load(BASE / config["model_path"])

datos = pd.read_csv(BASE / "data/muestra_ci.csv")

X = datos.drop(columns=["Class"])
y = datos["Class"]

#Prueba 1: compatibilidad del modelo
def test_compatibilidad_modelo():
    assert modelo.n_features_in_ == 30
    assert set(modelo.classes_) == {0, 1}
    assert 0 <= config["threshold"] <= 1

#Prueba 2: validez de las probabilidades
def test_probabilidades():
    probabilidades = modelo.predict_proba(X.head(10))

    assert probabilidades.shape == (10, 2)
    assert np.isfinite(probabilidades).all()
    assert (probabilidades >= 0).all()
    assert (probabilidades <= 1).all()
    assert np.allclose(probabilidades.sum(axis=1), 1)

#Prueba 3: desempeño mínimo
def test_desempeno_modelo():
    probabilidades = modelo.predict_proba(X)[:, 1]

    predicciones = (
        probabilidades >= config["threshold"]
    ).astype(int)

    recall = recall_score(
        y, predicciones, zero_division=0
    )

    precision = precision_score(
        y, predicciones, zero_division=0
    )

    criterios = config["acceptance_criteria"]

    print(f"Recall: {recall:.4f}")
    print(f"Precision: {precision:.4f}")

    assert recall >= criterios["min_recall"]
    assert precision >= criterios["min_precision"]
