\# Clasificación de alertas de fraude — MLOps y GitOps



\## 1. Descripción del proyecto



Solución de inteligencia artificial orientada a la clasificación y priorización de alertas de fraude externo en un entorno bancario simulado.



El proyecto integra prácticas de MLOps y GitOps mediante un pipeline automatizado que contempla la validación del modelo, pruebas automatizadas, versionado, integración continua, despliegue mediante contenedores y trazabilidad de resultados.



\## 2. Modelo de inteligencia artificial



\- Algoritmo: Random Forest.

\- Versión del modelo: 1.0.0.

\- Umbral de clasificación: 0.17.

\- Variables de entrada: 30.

\- Dataset: Credit Card Fraud Detection.

\- Registros de evaluación: 56,962.



\### Resultados de desempeño



| Indicador | Resultado |

|---|---:|

| Accuracy | 99.91% |

| Precision | 69.05% |

| Recall | 88.78% |

| F1-Score | 77.68% |

| ROC-AUC | 95.73% |

| PR-AUC | 86.29% |



\## 3. Stack tecnológico



\- Python 3.11.

\- Scikit-learn.

\- Pandas y NumPy.

\- FastAPI y Swagger UI.

\- Docker y Docker Compose.

\- MLflow y Model Registry.

\- Pytest.

\- Git, GitHub y GitHub Actions.



\## 4. Estructura del repositorio



| Directorio o archivo | Descripción |

|---|---|

| app/ | Servicio de inferencia |

| config/ | Configuración del modelo |

| data/ | Muestra de datos para CI/CD |

| models/ | Modelo entrenado |

| scripts/ | Evaluación, registro y validación |

| tests/ | Pruebas automatizadas |

| evidence/ | Evidencias y resultados |

| .github/workflows/ | Pipeline automatizado |

| Dockerfile | Construcción de la imagen |

| compose.yaml | Configuración declarativa |

| requirements.txt | Dependencias del proyecto |



\## 5. Instalación de dependencias



Ejecutar desde el directorio raíz del proyecto:



`python -m pip install -r requirements.txt`



\## 6. Ejecución de pruebas automatizadas



`python -m pytest tests/ -v`



El proyecto cuenta con diez pruebas automatizadas que verifican la calidad de los datos, el funcionamiento del modelo y la integración de la API.



\## 7. Evaluación del modelo



`python scripts/evaluar\_modelo.py --ci`



El proceso registra las métricas en MLflow y determina el cumplimiento de los criterios mínimos de aceptación:



\- Recall mayor o igual al 80%.

\- Precision mayor o igual al 40%.



La evaluación integral y el registro manual del modelo requieren los archivos originales de prueba, los cuales no se incluyen en el repositorio.



\## 8. Ejecución del servicio de inferencia



`python -m uvicorn app.main:app --host 127.0.0.1 --port 8000`



Endpoints disponibles:



\- Verificación de salud: http://127.0.0.1:8000/health

\- Documentación interactiva: http://127.0.0.1:8000/docs

\- Inferencia: POST /predict



\## 9. Despliegue mediante Docker



Construcción de la imagen:



`docker compose build`



Inicio del servicio:



`docker compose up -d`



Verificación del contenedor:



`docker compose ps`



Detención del servicio:



`docker compose down`



\## 10. Monitoreo y trazabilidad



Para consultar los registros locales de MLflow:



`mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000`



Interfaz disponible en http://127.0.0.1:5000.



El modelo se encuentra registrado localmente bajo el nombre Clasificacion\_Alertas\_Fraude, con versión inicial 1 y alias candidato.



\## 11. Pipeline automatizado



GitHub Actions automatiza las siguientes actividades:



\- Preparación del entorno.

\- Instalación de dependencias.

\- Validación de código.

\- Ejecución de pruebas automatizadas.

\- Evaluación del desempeño del modelo.

\- Construcción de la imagen Docker.

\- Despliegue simulado del servicio.

\- Validación de salud e inferencia.

\- Simulación de reconciliación del estado declarativo.

\- Generación de evidencias y artefactos.



\## 12. Controles de calidad



Se verificaron dos escenarios:



\- Operación normal: ejecución exitosa del pipeline con umbral de 0.17.

\- Degradación controlada: rechazo de la validación al modificar el umbral a 0.99, debido al incumplimiento del criterio mínimo de recall.



\## 13. Alcance y limitaciones



El proyecto fue desarrollado con fines académicos en un entorno simulado.



La implementación de GitOps demuestra principios de configuración declarativa y reconciliación automatizada, sin incorporar un agente de reconciliación continua.



El modelo se reutiliza sin reentrenamiento automatizado. La muestra utilizada en CI/CD tiene una distribución de clases distinta al conjunto original y se utiliza exclusivamente para pruebas de regresión.



El registro de modelos en MLflow fue validado localmente, mientras que el servicio desplegado consume el artefacto Joblib versionado en Git.



\## 14. Estado del proyecto



Desarrollo técnico concluido. Pipeline CI/CD funcional y validado mediante escenarios de operación normal, degradación controlada y recuperación.

