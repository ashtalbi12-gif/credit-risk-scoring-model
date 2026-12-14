# Modelo de Scoring de Riesgo Crediticio

Modelo de clasificación binaria en Python para predecir la probabilidad de impago (`loan_status`) en solicitudes de crédito, ajustado para priorizar la detección de morosos frente a la precisión global.

## Contexto y criterio de negocio

En concesión de crédito, el coste de aprobar un préstamo a un cliente que no va a pagar (falso positivo) es muy superior al coste de oportunidad de rechazar a un cliente solvente (falso negativo). Por eso, el objetivo del proyecto no es maximizar el *accuracy*, sino aumentar el *recall* sobre la clase positiva (impago) para reducir las pérdidas por morosidad.

## Qué hace el código

* **Limpieza de datos (`creditscoring.py`):** El dataset original (`credit_risk_dataset.csv`) cuenta con 32.581 registros y 12 variables. Se eliminan los registros con valores nulos en `person_emp_length` y `loan_int_rate` (~10 % del total) para no introducir ruido mediante imputaciones artificiales, además de filtrar valores erróneos (edades > 100 años y antigüedad laboral > 60 años). El conjunto limpio queda en 28.632 expedientes.
* **Preprocesamiento:** Codificación *one-hot* (`get_dummies` con `drop_first=True`) para variables categóricas, partición 80/20 (*train/test*) y estandarización con `StandardScaler` ajustada únicamente sobre *train*.
* **Modelado y ajuste:**
  1. **Regresión Logística (baseline):** 87,00 % de precisión global, pero con un *recall* de 0,56 en impagos (se cuelan 550 morosos en test).
  2. **Random Forest:** Sube la precisión global al 93,03 % y el *recall* al 72 %, reduciendo los morosos aprobados a 342.
  3. **Random Forest + GridSearchCV (`scoring="recall"`):** Ajuste de hiperparámetros (`n_estimators`, `max_depth`, `min_samples_split`, `class_weight`) que reduce los impagos no detectados hasta 290 a cambio de ser más conservador con las aprobaciones.
* **Variables con mayor peso:** El modelo identifica como factores principales de riesgo la ratio préstamo/ingresos (`loan_percent_income`), el tipo de interés (`loan_int_rate`), los ingresos anuales (`person_income`), el grado del préstamo (`loan_grade`) y el régimen de vivienda (`person_home_ownership`).
* **Interfaz (`app.py`):** Prototipo en Streamlit para simular solicitudes y evaluar el nivel de endeudamiento del cliente.

## Estructura del repositorio

```text
├── app.py                     # Interfaz web en Streamlit
├── creditscoring.py           # Limpieza, entrenamiento, validación y exportación
├── credit_risk_dataset.csv    # Dataset original
├── modelo_riesgo_rf.pkl       # Modelo Random Forest entrenado
├── escalador_datos.pkl        # StandardScaler ajustado
└── requirements.txt           # Dependencias del proyecto


## Cómo ejecutarlo

1. Instalar las librerías necesarias:
```bash
pip install -r requirements.txt
```

2. Ejecutar el entrenamiento y generar los archivos `.pkl` y las gráficas:
```bash
python creditscoring.py
```

3. Lanzar la aplicación en local:
```bash
streamlit run app.py
```
