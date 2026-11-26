import numpy as np
import pandas as pd

from pathlib import Path

BASE = Path(__file__).resolve().parent.parent

datos = pd.read_csv(BASE / "data/muestra_ci.csv")

VARIABLES = ["Time"] + [
    f"V{i}" for i in range(1, 29)
] + ["Amount"]

#Prueba 1: estructura del dataset
def test_estructura_datos():
    assert len(datos) > 0
    assert datos.columns.tolist() == VARIABLES + ["Class"]

#Prueba 2: calidad de los datos
def test_calidad_datos():
    assert not datos.isnull().any().any()
    assert np.isfinite(datos.to_numpy()).all()

#Prueba 3: clases esperadas
def test_clases_validas():
    assert set(datos["Class"].unique()) == {0, 1}
