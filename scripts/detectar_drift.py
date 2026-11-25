import json
import mlflow

import numpy as np
import pandas as pd

from datetime import datetime, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
RESULTADOS = BASE / "resultados"
RESULTADOS.mkdir(exist_ok=True)

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("Actividad_8_Monitoreo_Fraude")

referencia = pd.read_csv(
    BASE / "datos" / "X_train.csv"
)["Amount"].dropna()

actual = pd.read_csv(
    BASE / "datos" / "X_test.csv"
)["Amount"].dropna()

#Construir intervalos según la distribución original
bordes = np.unique(
    np.quantile(referencia, np.linspace(0, 1, 11))
)

bordes[0] = -np.inf
bordes[-1] = np.inf

ref_conteos, _ = np.histogram(referencia, bins=bordes)
act_conteos, _ = np.histogram(actual, bins=bordes)

#Proporciones suavizadas para evitar divisiones entre cero
epsilon = 1e-6
ref_prop = np.maximum(
    ref_conteos / ref_conteos.sum(), epsilon
)
act_prop = np.maximum(
    act_conteos / act_conteos.sum(), epsilon
)

psi = float(np.sum(
    (act_prop - ref_prop) * np.log(act_prop / ref_prop)
))

if psi >= 0.25:
    estado = "SIGNIFICATIVO"
elif psi >= 0.10:
    estado = "MODERADO"
else:
    estado = "NORMAL"

registro = {
    "fecha_utc": datetime.now(timezone.utc).isoformat(),
    "variable": "Amount",
    "psi": psi,
    "estado_drift": estado
}

archivo = RESULTADOS / "evaluacion_drift.json"

with open(archivo, "w", encoding="utf-8") as f:
    json.dump(registro, f, indent=2)

with mlflow.start_run(run_name="Evaluacion_Data_Drift"):
    mlflow.set_tag("entorno", "academico_local")
    mlflow.set_tag("estado_drift", estado)
    mlflow.log_param("variable", "Amount")
    mlflow.log_metric("psi_amount", psi)
    mlflow.log_artifact(str(archivo))

print("\n--- EVALUACION DATA DRIFT ---")
print(f"Variable: Amount")
print(f"PSI: {psi:.6f}")
print(f"Estado: {estado}")
print("\nEvaluacion finalizada.")
