import hashlib
import joblib
import json
import mlflow
import mlflow.sklearn

import pandas as pd

from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from pathlib import Path

#Rutas y configuración
BASE = Path(__file__).resolve().parent.parent

with open(BASE / "config/model_config.json", encoding="utf-8-sig") as f:
    config = json.load(f)

with open(BASE / "evidence/evaluacion_automatizada.json", encoding="utf-8") as f:
    evaluacion = json.load(f)

#Verificación de aprobación
if evaluacion["estado"] != "APROBADO":
    raise SystemExit("Modelo no aprobado. Registro bloqueado.")

#Carga del modelo y muestra de entrada
ruta_modelo = BASE / config["model_path"]
modelo = joblib.load(ruta_modelo)
muestra = pd.read_csv(BASE / "data/X_test.csv").head(5)

#Identificación del artefacto
hash_modelo = hashlib.sha256(ruta_modelo.read_bytes()).hexdigest()

#Configuración de MLflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("Actividad_Final_MLOps")

NOMBRE_REGISTRO = "Clasificacion_Alertas_Fraude"

with mlflow.start_run(run_name="Registro_Modelo"):

    mlflow.log_params({
        "modelo": config["model_name"],
        "version": config["model_version"],
        "umbral": config["threshold"],
        "sha256": hash_modelo
    })

    mlflow.log_metrics(evaluacion["metricas"])
    mlflow.set_tag("estado_validacion", "APROBADO")

    firma = infer_signature(
        muestra,
        modelo.predict_proba(muestra)
    )

    informacion = mlflow.sklearn.log_model(
        sk_model=modelo,
        name="random_forest",
        signature=firma,
        pyfunc_predict_fn="predict_proba",
        skops_trusted_types=["sklearn.tree._tree.Tree"]
    )

    version = mlflow.register_model(
        model_uri=informacion.model_uri,
        name=NOMBRE_REGISTRO
    )

    cliente = MlflowClient()

    cliente.set_model_version_tag(
        NOMBRE_REGISTRO,
        version.version,
        "estado_validacion",
        "APROBADO"
    )

    cliente.set_registered_model_alias(
        NOMBRE_REGISTRO,
        "candidato",
        version.version
    )

    mlflow.log_artifact(str(BASE / "config/model_config.json"))

#Presentación de resultados
print("\n--- REGISTRO DEL MODELO ---")
print("Modelo registrado:", NOMBRE_REGISTRO)
print("Version MLflow:", version.version)
print("Version del proyecto:", config["model_version"])
print("Alias: candidato")
print("Umbral:", config["threshold"])
print("SHA-256:", hash_modelo)
print("Estado: REGISTRADO CORRECTAMENTE")
