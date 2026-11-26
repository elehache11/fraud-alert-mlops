import pandas as pd

from pathlib import Path

BASE = Path(__file__).resolve().parent.parent

#Carga de datos originales
X = pd.read_csv(BASE / "data/X_test.csv")
y = pd.read_csv(BASE / "data/y_test.csv")

assert len(X) == len(y)

datos = X.copy()
datos["Class"] = y["Class"]

#Selección de registros por clase
legitimas = datos[datos["Class"] == 0].sample(
    n=10000,
    random_state=42
)

fraudes = datos[datos["Class"] == 1]

#Generación de muestra reproducible
muestra = pd.concat(
    [legitimas, fraudes]
).sample(frac=1, random_state=42)

muestra = muestra.reset_index(drop=True)

muestra.to_csv(
    BASE / "data/muestra_ci.csv",
    index=False
)

print("--- MUESTRA PARA CI/CD ---")
print("Registros:", len(muestra))
print("Variables:", muestra.shape[1] - 1)
print("Legitimas:", int((muestra["Class"] == 0).sum()))
print("Fraudes:", int((muestra["Class"] == 1).sum()))
print("Archivo generado: data/muestra_ci.csv")
