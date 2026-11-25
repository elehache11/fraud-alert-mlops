import json
import mlflow

import pandas as pd

from datetime import datetime, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
RESULTADOS = BASE / "resultados"
RESULTADOS.mkdir(exist_ok = True)

ARCHIVO_METRICAS = RESULTADOS / "metricas_baseline.csv"
ARCHIVO_HISTORIAL = RESULTADOS / "historial_alertas.csv"
ARCHIVO_LOGS = RESULTADOS / "alertas.jsonl"

MLFLOW_URI = "http://127.0.0.1:5000"
EXPERIMENTO = "Actividad_8_Monitoreo_Fraude"

#Configuración de SLO y alertas
REGLAS = {
    "recall": {
        "objetivo": 0.80,
        "critico": 0.75,
        "tipo": "minimo"
    },
    "precision": {
        "objetivo": 0.50,
        "critico": 0.40,
        "tipo": "minimo"
    },
    "latencia_lote_ms": {
        "objetivo": 1000,
        "critico": 1500,
        "tipo": "maximo"
    }
}

VENTANA = 20
SLO_CUMPLIMIENTO = 0.95

def evaluar_indicador(nombre, valor, regla):
    if regla["tipo"] == "minimo":
        if valor < regla["critico"]:
            return "CRITICO"
        if valor < regla["objetivo"]:
            return "ADVERTENCIA"
    else:
        if valor > regla["critico"]:
            return "CRITICO"
        if valor > regla["objetivo"]:
            return "ADVERTENCIA"

    return "NORMAL"

#Leer métricas registradas previamente
metricas = pd.read_csv(ARCHIVO_METRICAS).iloc[0]

resultados = {}

for nombre, regla in REGLAS.items():
    valor = float(metricas[nombre])
    resultados[nombre] = evaluar_indicador(
        nombre, valor, regla
    )

# Determinar severidad general
if "CRITICO" in resultados.values():
    estado = "CRITICO"
elif "ADVERTENCIA" in resultados.values():
    estado = "ADVERTENCIA"
else:
    estado = "NORMAL"

cumple_slo = int(estado == "NORMAL")

fecha = datetime.now(timezone.utc).isoformat()

registro = {
    "fecha_utc": fecha,
    "escenario": "baseline",
    "recall": float(metricas["recall"]),
    "precision": float(metricas["precision"]),
    "latencia_lote_ms": float(
        metricas["latencia_lote_ms"]
    ),
    "estado": estado,
    "cumple_slo": cumple_slo
}

#Guardar historial de evaluaciones
historial = pd.DataFrame([registro])

if ARCHIVO_HISTORIAL.exists():
    anterior = pd.read_csv(ARCHIVO_HISTORIAL)
    historial = pd.concat(
        [anterior, historial], ignore_index = True
    )

historial.to_csv(ARCHIVO_HISTORIAL, index = False)

#Calcular presupuesto de error
ventana_actual = historial.tail(VENTANA)
total = len(ventana_actual)

incumplimientos = int(
    (ventana_actual["cumple_slo"] == 0).sum()
)

presupuesto = int(VENTANA * (1 - SLO_CUMPLIMIENTO) + 1e-9)
restante = presupuesto - incumplimientos

#Registrar evento estructurado
evento = {
    **registro,
    "indicadores": resultados,
    "ejecuciones_ventana": total,
    "incumplimientos": incumplimientos,
    "error_budget_restante": restante
}

with open(ARCHIVO_LOGS, "a", encoding = "utf-8") as f:
    f.write(json.dumps(evento) + "\n")

#Registrar evaluación en MLflow
mlflow.set_tracking_uri(MLFLOW_URI)
mlflow.set_experiment(EXPERIMENTO)

with mlflow.start_run(run_name = "Evaluacion_SLO"):

    mlflow.set_tag("escenario", "baseline")
    mlflow.set_tag("tipo", "evaluacion_alertas")
    mlflow.set_tag("estado_alerta", estado)

    mlflow.log_metrics({
        "cumple_slo": cumple_slo,
        "incumplimientos_ventana": incumplimientos,
        "error_budget_restante": restante,
        "evaluaciones_ventana": total
    })

    mlflow.log_artifact(str(ARCHIVO_LOGS))
    mlflow.log_artifact(str(ARCHIVO_HISTORIAL))

print("\n--- EVALUACION DE ALERTAS ---")

for nombre, resultado in resultados.items():
    print(f"{nombre}: {resultado}")

print(f"\nEstado general: {estado}")
print(f"Cumple SLO: {bool(cumple_slo)}")

print("\n--- ERROR BUDGET ---")
print(f"Ejecuciones evaluadas: {total}/{VENTANA}")
print(f"Incumplimientos: {incumplimientos}")
print(f"Presupuesto permitido: {presupuesto}")
print(f"Presupuesto restante: {restante}")

if total < VENTANA:
    print("Estado del SLO: PROVISIONAL")
else:
    print("Estado del SLO: VENTANA COMPLETA")
    if restante < 0:
        print("ALERTA: presupuesto de error agotado")

print("\nEvaluacion completada.")
