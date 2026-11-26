import pandas as pd

from app.main import app
from fastapi.testclient import TestClient
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent

cliente = TestClient(app)

datos = pd.read_csv(BASE / "data/muestra_ci.csv")

VARIABLES = ["Time"] + [
    f"V{i}" for i in range(1, 29)
] + ["Amount"]

#Prueba 1: disponibilidad del servicio
def test_health():
    respuesta = cliente.get("/health")

    assert respuesta.status_code == 200
    assert respuesta.json()["estado"] == "operativo"

#Prueba 2: inferencia de transaccion legitima
def test_transaccion_legitima():
    muestra = datos.loc[
        datos["Class"] == 0, VARIABLES
    ].iloc[0].tolist()

    respuesta = cliente.post(
        "/predict",
        json={"features": muestra}
    )

    assert respuesta.status_code == 200

    resultado = respuesta.json()

    assert 0 <= resultado["probabilidad_fraude"] <= 1
    assert resultado["clasificacion"] in [0, 1]

#Prueba 3: inferencia de transaccion fraudulenta
def test_transaccion_fraudulenta():
    muestra = datos.loc[
        datos["Class"] == 1, VARIABLES
    ].iloc[0].tolist()

    respuesta = cliente.post(
        "/predict",
        json={"features": muestra}
    )

    assert respuesta.status_code == 200

    resultado = respuesta.json()

    assert 0 <= resultado["probabilidad_fraude"] <= 1
    assert resultado["clasificacion"] in [0, 1]

#Prueba 4: rechazo de entradas incorrectas
def test_entrada_incorrecta():
    respuesta = cliente.post(
        "/predict",
        json={"features": [1, 2, 3]}
    )

    assert respuesta.status_code == 400
