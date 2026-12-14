import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import recall_score, accuracy_score, confusion_matrix

# Estilo limpio y profesional (sin bordes innecesarios)
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#CCCCCC"
plt.rcParams["axes.linewidth"] = 0.8

# 1. Cargar datos y replicar el preprocesamiento exacto
df = pd.read_csv("credit_risk_dataset.csv").dropna()
df = df[(df["person_age"] <= 100) & (df["person_emp_length"] <= 60)]

columnas_cat = ["person_home_ownership", "loan_intent", "loan_grade", "cb_person_default_on_file"]
df_cod = pd.get_dummies(df, columns=columnas_cat, drop_first=True)

X = df_cod.drop("loan_status", axis=1)
y = df_cod["loan_status"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

# 2. Cargar artefactos guardados y entrenar baselines rápidos para comparar
scaler = joblib.load("escalador_datos.pkl")
mejor_rf = joblib.load("modelo_riesgo_rf.pkl")

X_train_sc = scaler.transform(X_train)
X_test_sc = scaler.transform(X_test)

lr = LogisticRegression(max_iter=1000).fit(X_train_sc, y_train)
rf_base = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_train_sc, y_train)

modelos = {
    "Regresión Logística\n(Baseline)": lr.predict(X_test_sc),
    "Random Forest\n(Estándar)": rf_base.predict(X_test_sc),
    "Random Forest\n(Optimizado Recall)": mejor_rf.predict(X_test_sc),
}

# Calcular métricas
nombres = list(modelos.keys())
recalls = [recall_score(y_test, pred) * 100 for pred in modelos.values()]
accuracies = [accuracy_score(y_test, pred) * 100 for pred in modelos.values()]
morosos_colados = [confusion_matrix(y_test, pred)[1][0] for pred in modelos.values()]

# ---------------------------------------------------------
# GRÁFICO 1: Comparativa de Recall vs Accuracy y Morosos Colados
# ---------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=300)
fig.patch.set_facecolor("white")

x = np.arange(len(nombres))
width = 0.35

rects1 = ax1.bar(x - width/2, recalls, width, label="Recall Impagos (%)", color="#1B4F72")
rects2 = ax1.bar(x + width/2, accuracies, width, label="Accuracy Global (%)", color="#AEB6BF")

ax1.set_title("Evolución de Métricas por Modelo", fontsize=12, fontweight="bold", pad=12)
ax1.set_xticks(x)
ax1.set_xticklabels(nombres, fontsize=9.5)
ax1.set_ylim(0, 108)
ax1.set_ylabel("Porcentaje (%)", fontsize=10)
ax1.legend(frameon=False, loc="upper left")
ax1.grid(axis="y", linestyle="--", alpha=0.4)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)

for rect in rects1:
    ax1.annotate(f"{rect.get_height():.1f}%",
                 xy=(rect.get_x() + rect.get_width()/2, rect.get_height()),
                 xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5, fontweight="bold", color="#1B4F72")
for rect in rects2:
    ax1.annotate(f"{rect.get_height():.1f}%",
                 xy=(rect.get_x() + rect.get_width()/2, rect.get_height()),
                 xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5, color="#566573")

# Subgráfico derecho: Morosos aprobados por error (Falsos Negativos)
colores_fn = ["#C0392B", "#E67E22", "#1E8449"]
bars_fn = ax2.bar(nombres, morosos_colados, width=0.5, color=colores_fn)
ax2.set_title("Morosos Aprobados por Error (Test Set)", fontsize=12, fontweight="bold", pad=12)
ax2.set_xticks(x)
ax2.set_xticklabels(nombres, fontsize=9.5)
ax2.set_ylim(0, max(morosos_colados) * 1.18)
ax2.set_ylabel("Nº de expedientes fallidos aprobados", fontsize=10)
ax2.grid(axis="y", linestyle="--", alpha=0.4)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

for bar in bars_fn:
    ax2.annotate(f"{int(bar.get_height())}",
                 xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                 xytext=(0, 4), textcoords="offset points", ha="center", fontsize=10, fontweight="bold")

plt.tight_layout(pad=2.0)
plt.savefig("1_comparativa_modelos.png", dpi=300)
plt.close()

# ---------------------------------------------------------
# GRÁFICO 2: Matriz de Confusión del Modelo Final
# ---------------------------------------------------------
cm = confusion_matrix(y_test, modelos["Random Forest\n(Optimizado Recall)"])
plt.figure(figsize=(6.5, 5.2), dpi=300)
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues", cbar=False,
    annot_kws={"size": 13, "weight": "bold"},
    xticklabels=["Aprobado (0)", "Denegado (1)"],
    yticklabels=["Pagador Real (0)", "Moroso Real (1)"]
)
plt.title("Matriz de Confusión - Modelo Final (Test: 5.727 clientes)", fontsize=11.5, fontweight="bold", pad=12)
plt.xlabel("Predicción del Modelo", fontsize=10, labelpad=8)
plt.ylabel("Comportamiento Real", fontsize=10, labelpad=8)
plt.tight_layout()
plt.savefig("2_matriz_confusion.png", dpi=300)
plt.close()

# ---------------------------------------------------------
# GRÁFICO 3: Top 7 Variables Más Influyentes en el Riesgo
# ---------------------------------------------------------
etiquetas_limpias = {
    "loan_percent_income": "Ratio Préstamo / Ingresos",
    "loan_int_rate": "Tipo de Interés (%)",
    "person_income": "Ingresos Anuales",
    "person_home_ownership_RENT": "Vivienda: Alquiler (RENT)",
    "loan_grade_D": "Rating Crediticio: Grade D",
    "person_emp_length": "Antigüedad Laboral (años)",
    "loan_amnt": "Importe Solicitado",
    "person_age": "Edad del Solicitante",
    "loan_grade_C": "Rating Crediticio: Grade C",
    "cb_person_default_on_file_Y": "Impago Previo Registrado"
}

imp_df = pd.DataFrame({
    "Variable": [etiquetas_limpias.get(c, c) for c in X.columns],
    "Importancia": mejor_rf.feature_importances_ * 100
}).sort_values("Importancia", ascending=True).tail(7)

plt.figure(figsize=(8.5, 4.8), dpi=300)
bars = plt.barh(imp_df["Variable"], imp_df["Importancia"], color="#1B4F72", height=0.6)
plt.title("Top 7 Variables Determinantes en el Riesgo de Impago", fontsize=12, fontweight="bold", pad=12)
plt.xlabel("Peso relativo en la decisión del Random Forest (%)", fontsize=10)
plt.xlim(0, imp_df["Importancia"].max() * 1.18)
plt.grid(axis="x", linestyle="--", alpha=0.4)
plt.gca().spines["top"].set_visible(False)
plt.gca().spines["right"].set_visible(False)

for bar in bars:
    plt.annotate(f"{bar.get_width():.1f}%",
                 xy=(bar.get_width(), bar.get_y() + bar.get_height()/2),
                 xytext=(5, 0), textcoords="offset points", va="center", fontsize=9.5, fontweight="bold", color="#1B4F72")

plt.tight_layout()
plt.savefig("3_variables_riesgo.png", dpi=300)
plt.close()

print("Gráficos exportados correctamente: 1_comparativa_modelos.png, 2_matriz_confusion.png, 3_variables_riesgo.png")