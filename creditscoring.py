# importo pandas

import pandas as pd
import joblib

# cargo el archivo CSV en un dataframe:


df=  pd.read_csv("credit_risk_dataset.csv")

# visualizo las primeras 5 filas:

print("Las primeras 5 filas del dataset son:")
print(df.head())

# Hacemos un resumen de información del dataset:

print("Información del dataset:")
print(df.info())

""" Observaciones del Análisis Exploratorio Inicial (EDA)

Tras observar e insepccionar los datos, tenemos un dataset de 12 columnas con 32581 registros, al realizar un resumen del dataset se han 
detetado valores nulos en la columna person_emp_length que tiene 31686 registros y la columnaloan_int_rate que tiene 29465 registros.

También se han observado valores atípicos por ejemplo en la fila 0 donde un cliente de 22 años tiene 123 años de vida laboral.

Estos valores deben de ser filtrados para no distorsionar el calculo de riesgo.

"""

"""
Para la limpieza de datos, tenemos dos opciones, borrar completamente los registros de valores nulos o realizar una imputación estadística .

Como tenemos mas de 32 mil registros, tomo la decisión de eliminar los registros nulos en lugar de realizar una imputación estadística. Eliminar los 
valores nulos nos asegura entrenar el modelo con expedientes 100% reales , evitamos asi introducir sesgos matemáticos mediante datos artificiales como 
medias o medianas.

Se asume la perdida de aproximadamente el 10% del dataset al eliminar los nulos de la variable loan_int_rate para evitar introducir mucho ruido en el modelo.

Por otro lado, filtramos los valores atípicos más logicos, como edades por encima de los 100 años o años cotizados superiores a 60 años para mantener la integridad en el dataset.
"""

# Elimino todas las filas que tengan valores NaN:

df_limpieza = df.dropna()

# Filtro los valores atípicos:
df_limpieza  = df_limpieza[(df_limpieza["person_age"] <= 100)& (df_limpieza["person_emp_length"] <=60)]


print(f"Registros originales: {len(df)}")

print(f"Registros después de realizar la limpieza : {len(df_limpieza)}")

"""
Pasamos de tener 32581 registros a 28632 registros despues de realizar la limpieza.
"""


# Transformación de columnas categóricas:

columnas_texto = ["person_home_ownership", "loan_intent", "loan_grade", "cb_person_default_on_file"]

# Aplico One hot encoding utilizando get_dummies:

df_codificado = pd.get_dummies(df_limpieza, columns = columnas_texto, drop_first = True)

print("Nuevas columnas generadas:")
print(df_codificado.columns)


# Train / Test Split

# Utilizaré el 80% de los datos para entrenar al algoritmo y un 20% para realizar el test:

from sklearn.model_selection import train_test_split

# Separo los predictos de la variable objetivo:

X = df_codificado.drop("loan_status", axis = 1)
y = df_codificado["loan_status"]

# divido el dataset en 80/20:

X_train , X_test , y_train , y_test = train_test_split(X, y , test_size = 0.20, random_state=42)


print("--División de los datos--")
print(f"Total de clientes para entrenamiento (Train) : {len(X_train)}")
print(f"Total de clientes de prueba (Test): {len(X_test)}")

from sklearn.preprocessing import StandardScaler 
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Escalo los datos

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)

modelo = LogisticRegression(max_iter = 1000)

print( "Entrenando el modelo...")
modelo.fit(X_train_scaled, y_train)
print("¡Se ha entrenado el modelo correctamente!")

y_pred = modelo.predict(X_test_scaled)

# calculo la precisión del modelo
precision = accuracy_score(y_test, y_pred)
print(f"Precision gloabl del modelo: {precision * 100:.2f}%")


from sklearn.metrics import confusion_matrix , classification_report


# Matriz de confusión:

matriz = confusion_matrix(y_test, y_pred)
print("Matriz de confusión")
print(f"Verdaderos Negativos (Buenos pagadores aprobados): {matriz[0][0]}")
print(f"Falsos Positivos (MOROSOS APROBADOS - ¡Peligro!): {matriz[0][1]}")
print(f"Falsos Negativos (Buenos clientes rechazados que resulta en pérdida de negocio): {matriz[1][0]}")
print(f"Verdaderos Positivos (Morosos detectados y bloqueados): {matriz[1][1]}")


print("Reporte de clasificación")
print(classification_report(y_test, y_pred))

"""
Aunque el modelo de regresión logística obtiene una precisión del 87% , al realizar el analisis de la matriz
de confusión , observamos que se producen 550 falsos positivos. Es decir, el modeo esta aprobando 550 creditos a clientes que no pagan.

Observmaos que la metrica recall es apenas del 0,56 lo que nos indica que solo esta detectando el 56% de morosos reales.

Descarto el modelo y lo mejoro con algoritmom mas robusto, Random Forest Classifier.

"""

from sklearn.ensemble import RandomForestClassifier

modelo_rf = RandomForestClassifier(n_estimators=100, random_state= 42)

print( "Entrenando el nuevo modleo con Random Forest...")
modelo_rf.fit(X_train_scaled, y_train)

print("Entrenamiento completado !")

y_pred_rf = modelo_rf.predict(X_test_scaled)

precision_rf = accuracy_score(y_test, y_pred_rf)
matriz_rf = confusion_matrix(y_test, y_pred_rf)

print(f"\nNueva Precisión global: {precision_rf * 100:.2f}%")
print("\n--- Nueva Matriz de Confusión (Random Forest) ---")
print(f"Fila 0 | Buenos aprobados: {matriz_rf[0][0]} | Falsos Positivos (MOROSOS COLADOS): {matriz_rf[0][1]}")
print(f"Fila 1 | Buenos rechazados: {matriz_rf[1][0]} | Verdaderos Positivos (Morosos bloqueados): {matriz_rf[1][1]}")

print("\n--- Nuevo Reporte de Clasificación ---")
print(classification_report(y_test, y_pred_rf))


"""
Si comparamos este modelo con el anterior observamos que disminuimos el numero de mrososo que se han colado, pasamos de 550 morosos 
a solo 342 y reducimos el numero de clientes que pagaban y fueron rechados de 205 clientes a solo 47. Recuperamos asi a 148 clientes que son rentables para el banco.

Observo también el augmento de la metrica recall, pasamos del 56 al 72%, detectando asi a casi 3 de cada 4 morosos reales.

La precisión del modelo en general augmenta del 87% al 93.03% !!


"""

"""Este modelo ya seria un modelo valido con un 93% de precisión pero intentare mejorarlo con gridSearchCV, crando modelos con diferente cantidad de arboles de decisión para encontrar
el modelo mas preciso"""

from sklearn.model_selection import GridSearchCV

# pondremos diferentes parametros de numero de arboles, profundidades diferentes para ver cual funciona mejor:
parametros = {
    "n_estimators": [50,100,200],
    "max_depth": [10,20,None],
    "min_samples_split": [ 2,5,10],
    "class_weight": ["balanced", None]
}

# preparo el buscador automatico

buscador = GridSearchCV(estimator = RandomForestClassifier(random_state=42), param_grid = parametros, cv = 3, n_jobs = -1, scoring = "recall", verbose = 2)

print(" Buscando configuracion perfecta, espera unos segundos...")

buscador.fit(X_train_scaled, y_train)

# extraigo el mejor modelo
mejor_rf = buscador.best_estimator_

print(f"Busqueda terminada , la mejor configuración es {buscador.best_params_}")


y_pred_optimo = mejor_rf.predict(X_test_scaled)
matriz_optima = confusion_matrix(y_test, y_pred_optimo)

precision_optima = accuracy_score(y_test, y_pred_optimo)
print(f" Precision global del modelo optimizado : { precision_optima * 100:.2f}%")


print("\n--- Matriz de Confusión OPTIMIZADA ---")
print(f"Fila 0 (Eran BUENOS)  | Aprobados correctamente: {matriz_optima[0][0]} | Rechazados por error (Falsas Alarmas): {matriz_optima[0][1]}")
print(f"Fila 1 (Eran MOROSOS) | MOROSOS COLADOS (¡Peligro!): {matriz_optima[1][0]} | Morosos bloqueados correctamente: {matriz_optima[1][1]}")

"""Observamos que este nuevo modelo es mejor ya que, aunque la precisión total del modelo es menor al anterior, el número de morosos que se han 
filtrado ha sido menor (pasamos de 342 a 290). Es cierto que el algoritmo se ha vuelto más conservador y ha pasado de rechazar por error de 57 a 325
clientes buenos. Por lo tanto, me quedo con este modelo ya que, a nivel de negocio, es más óptimo sacrificar un poco el volumen de ventas para evitar
asumir el coste íntegro de los impagos"""

# Top 5 variables mas importantes para el modelo

import numpy as np

print(" Top 5 variables de riesgo ")

# extraigo la importancia de cada variable :

importancias = mejor_rf.feature_importances_


nombres_columnas = X.columns
importancias_df = pd.DataFrame({"Variable": nombres_columnas, "Importancia": importancias })

top_5_variables = importancias_df.sort_values(by = "Importancia", ascending = False).head(5)
print(top_5_variables)

# Visualización de los datos:

import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme (style  = "whitegrid")

# Grafico 1 de la matriz de confusión optimizada

plt.figure(figsize=(8,6))
# creo hetmap:

sns.heatmap(matriz_optima, annot = True, fmt = "g", cmap = "Reds", cbar = False,
            xticklabels=["Aprobados", "Rechados(bloqueados)"],
            yticklabels=["Eran buenos pagadores","Eran morosos"])

plt.title("Impacto en el Negocio : decisiones del modelo optimizado", fontsize = 15, pad =15)
plt.ylabel("Perfil Real del Cliente", fontsize =12)
plt.xlabel("Decision automatica del modelo", fontsize = 12)

plt.tight_layout()
plt.show()

# Grafico para observar las variables de riesgo:

plt.figure(figsize=(10,6))
sns.barplot(x= "Importancia", y= "Variable", data= top_5_variables, palette="viridis")

plt.title("Factores Criticos para predecir el impago", fontsize = 14, pad = 15)
plt.xlabel("Peso en la decision", fontsize = 11)
plt.ylabel("Datos del solicitante", fontsize = 11)

plt.tight_layout()
plt.show()


# Exportacion del modelo creditscoring;

joblib.dump(mejor_rf, "modelo_riesgo_rf.pkl")

# para poder procesar datos nuevos vcon la misma escala guardo el escalador:

joblib.dump(scaler,"escalador_datos.pkl")
print("¡Modelo y escalador exportados correctamente a archivos .pkl!")