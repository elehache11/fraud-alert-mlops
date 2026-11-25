import joblib

import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score

#Rutas del proyecto
BASE = Path(__file__).resolve().parent.parent

modelo = joblib.load(
    BASE / "models" / "modelo_final_Random_Forest.joblib"
)

preprocesador = joblib.load(
    BASE / "models" / "preprocesador.joblib"
)

X_test = pd.read_csv(BASE / "data" / "X_test.csv")
y_test = pd.read_csv(BASE / "data" / "y_test.csv").squeeze("columns")

#Umbral de referencia inicial
UMBRAL = 0.17

print("Modelo:", type(modelo).__name__)
print("Preprocesador:", type(preprocesador).__name__)
print("Dimensiones X_test:", X_test.shape)
print("Dimensiones y_test:", y_test.shape)

if len(X_test) != len(y_test):
    raise ValueError("X_test y y_test no tienen la misma longitud.")

def evaluar(nombre, X):
    probabilidades = modelo.predict_proba(X)[:, 1]
    predicciones = (probabilidades >= UMBRAL).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test, predicciones, labels=[0, 1]
    ).ravel()

    print(f"\n--- {nombre} ---")
    print("Precision:", round(precision_score(
        y_test, predicciones, zero_division = 0), 4))
    print("Recall:", round(recall_score(
        y_test, predicciones, zero_division = 0), 4))
    print("F1:", round(f1_score(
        y_test, predicciones, zero_division = 0), 4))
    print(f"TN = {tn}, FP = {fp}, FN = {fn}, TP = {tp}")
    print("Alertas:", int(predicciones.sum()))

#Probar primero las variables originales
try:
    evaluar("Datos originales", X_test)
except Exception as e:
    print("Error con datos originales:", str(e))

#Probar tambiÃ©n con el preprocesador guardado
try:
    X_procesado = preprocesador.transform(X_test)
    evaluar("Datos preprocesados", X_procesado)
except Exception as e:
    print("Error con datos preprocesados:", str(e))

print("\nValidacion finalizada.")

