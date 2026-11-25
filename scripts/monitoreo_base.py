import joblib
import mlflow

import pandas as pd
from pathlib import Path
from time import perf_counter

from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

#Configuración
BASE = Path(__file__).resolve().parent.parent
UMBRAL = 0.17

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("Actividad_8_Monitoreo_Fraude")

#Cargar modelo y datos
modelo = joblib.load(
    BASE / "modelos" / "modelo_final_Random_Forest.joblib"
)

X_test = pd.read_csv(BASE / "datos" / "X_test.csv")
y_test = pd.read_csv(
    BASE / "datos" / "y_test.csv"
).squeeze("columns")

#Medir tiempo de inferencia del lote completo
inicio = perf_counter()
probabilidades = modelo.predict_proba(X_test)[:, 1]
duracion = perf_counter() - inicio

predicciones = (probabilidades >= UMBRAL).astype(int)

#Calcular métricas
precision = precision_score(
    y_test, predicciones, zero_division = 0
)
recall = recall_score(
    y_test, predicciones, zero_division = 0
)
f1 = f1_score(
    y_test, predicciones, zero_division = 0
)

tn, fp, fn, tp = confusion_matrix(
    y_test, predicciones, labels = [0, 1]
).ravel()

metricas = {
    "precision": float(precision),
    "recall": float(recall),
    "f1": float(f1),
    "latencia_lote_ms": duracion * 1000,
    "tiempo_promedio_registro_ms": (
        duracion * 1000 / len(X_test)
    ),
    "alertas_generadas": int(predicciones.sum()),
    "falsos_positivos": int(fp),
    "falsos_negativos": int(fn),
    "verdaderos_positivos": int(tp),
    "verdaderos_negativos": int(tn)
}

#Registrar ejecución en MLflow
with mlflow.start_run(run_name = "Baseline_Normal") as run:

    mlflow.log_param("modelo", "Random_Forest")
    mlflow.log_param("umbral", UMBRAL)
    mlflow.log_param("registros", len(X_test))

    mlflow.set_tag("escenario", "normal")
    mlflow.set_tag("entorno", "academico_local")

    mlflow.log_metrics(metricas)

    #Guardar resultados locales
    carpeta = BASE / "resultados"
    carpeta.mkdir(parents = True, exist_ok = True)

    archivo = carpeta / "metricas_baseline.csv"

    pd.DataFrame([metricas]).to_csv(
        archivo, index = False
    )

    mlflow.log_artifact(str(archivo))

    print("Registro MLflow:", run.info.run_id)

print("\n--- METRICAS BASELINE ---")

for nombre, valor in metricas.items():
    print(f"{nombre}: {valor:.4f}")

print("\nMonitoreo base completado.")
