import json
import requests
import time

import pandas as pd

from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
URL = "http://127.0.0.1:8000"

with open(BASE / "config/model_config.json",
          encoding="utf-8-sig") as f:
    config = json.load(f)

#Esperar disponibilidad del servicio
for intento in range(30):
    try:
        respuesta = requests.get(
            f"{URL}/health", timeout=5
        )

        if respuesta.status_code == 200:
            break

    except requests.RequestException:
        pass

    time.sleep(2)

else:
    raise RuntimeError("El servicio no esta disponible.")

salud = respuesta.json()

assert salud["estado"] == "operativo"
assert salud["version"] == config["model_version"]
assert salud["umbral"] == config["threshold"]

#Prueba de inferencia
datos = pd.read_csv(BASE / "data/muestra_ci.csv")

muestra = datos.drop(columns=["Class"]).iloc[0].tolist()

respuesta = requests.post(
    f"{URL}/predict",
    json={"features": muestra},
    timeout=10
)

assert respuesta.status_code == 200

prediccion = respuesta.json()

assert 0 <= prediccion["probabilidad_fraude"] <= 1
assert prediccion["clasificacion"] in [0, 1]
assert prediccion["version_modelo"] == config["model_version"]

#Prueba de entrada incorrecta
respuesta_invalida = requests.post(
    f"{URL}/predict",
    json={"features": [1, 2, 3]},
    timeout=10
)

assert respuesta_invalida.status_code == 400

#Generacion de evidencia
resultado = {
    "estado": "APROBADO",
    "servicio": salud,
    "prediccion": prediccion,
    "validacion_entrada": "APROBADA"
}

print(json.dumps(resultado, indent=4))

with open(
    BASE / "evidence/validacion_despliegue.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(resultado, f, indent=4)

print("Despliegue validado correctamente.")
