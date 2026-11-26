import argparse
import joblib
import json
import mlflow
import time

import pandas as pd

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

#Rutas y configuración
BASE = Path(__file__).resolve().parent.parent

with open(BASE / "config/model_config.json", encoding="utf-8-sig") as f:
    config = json.load(f)

modelo = joblib.load(BASE / config["model_path"])
umbral = config["threshold"]
criterios = config["acceptance_criteria"]

#Selección del entorno de evaluación
parser = argparse.ArgumentParser()

parser.add_argument(
    "--ci",
    action="store_true",
    help="Utilizar la muestra de pruebas de CI/CD"
)

args = parser.parse_args()

#Carga de datos según el entorno
if args.ci:
    datos = pd.read_csv(BASE / "data/muestra_ci.csv")
    X = datos.drop(columns=["Class"])
    y = datos["Class"]
    entorno = "CI/CD"
else:
    X = pd.read_csv(BASE / "data/X_test.csv")
    y = pd.read_csv(BASE / "data/y_test.csv")["Class"]
    entorno = "Local"

print("Entorno de evaluacion:", entorno)

#Evaluación de la inferencia
inicio = time.perf_counter()
probabilidades = modelo.predict_proba(X)[:, 1]
latencia_ms = (time.perf_counter() - inicio) * 1000

predicciones = (probabilidades >= umbral).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y, predicciones, labels=[0, 1]
).ravel()

#Cálculo de métricas
metricas = {
    "accuracy": accuracy_score(y, predicciones),
    "precision": precision_score(y, predicciones, zero_division=0),
    "recall": recall_score(y, predicciones, zero_division=0),
    "f1": f1_score(y, predicciones, zero_division=0),
    "roc_auc": roc_auc_score(y, probabilidades),
    "pr_auc": average_precision_score(y, probabilidades),
    "latencia_lote_ms": latencia_ms,
    "tn": int(tn),
    "fp": int(fp),
    "fn": int(fn),
    "tp": int(tp),
    "alertas": int(predicciones.sum())
}

#Criterios de aceptación
aprobado = (
    metricas["recall"] >= criterios["min_recall"]
    and metricas["precision"] >= criterios["min_precision"]
)

estado = "APROBADO" if aprobado else "RECHAZADO"

#Registro de resultados en MLflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("Actividad_Final_MLOps")

with mlflow.start_run(run_name="Validacion_Automatizada"):

    mlflow.log_params({
        "modelo": config["model_name"],
        "version": config["model_version"],
        "umbral": umbral,
	"entorno": entorno,
        "registros_evaluados": len(X),
        "recall_minimo": criterios["min_recall"],
        "precision_minima": criterios["min_precision"]
    })

    mlflow.log_metrics(metricas)
    mlflow.set_tag("estado_validacion", estado)

    mlflow.log_artifact(str(BASE / "config/model_config.json"))

#Generación de evidencia
resultado = {
    "modelo": config["model_name"],
    "version": config["model_version"],
    "umbral": umbral,
    "entorno": entorno,
    "registros_evaluados": len(X),
    "metricas": metricas,
    "estado": estado
}

with open(
    BASE / "evidence" / (
        "evaluacion_ci.json"
        if args.ci else "evaluacion_automatizada.json"
    ),
    "w",
    encoding="utf-8"
) as f:
    json.dump(resultado, f, indent=4)

#Presentación de resultados
print("\n--- EVALUACION AUTOMATIZADA ---")
print("Modelo:", config["model_name"])
print("Version:", config["model_version"])
print("Umbral:", umbral)
print("Registros evaluados:", len(X))

for nombre, valor in metricas.items():
    print(f"{nombre}: {valor:.4f}")

print("\nEstado:", estado)
print("Metricas registradas en MLflow.")
print("Archivo de evidencia generado.")

#Control automatizado de despliegue
if not aprobado:
    raise SystemExit(1)
