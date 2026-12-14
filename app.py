import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Credit Risk Scoring",
    layout="wide"
)

@st.cache_resource
def cargar_artefactos():
    modelo = joblib.load("modelo_riesgo_rf.pkl")
    scaler = joblib.load("escalador_datos.pkl")
    return modelo, scaler

try:
    modelo, scaler = cargar_artefactos()
except Exception as e:
    st.error(f"No se pudieron cargar los archivos del modelo: {e}")
    st.stop()

st.title("Evaluación de Riesgo Crediticio")
st.caption("Modelo Random Forest optimizado para detección de impago (scoring: recall)")
st.divider()

# Barra lateral para los datos de entrada
with st.sidebar:
    st.header("Parámetros de la solicitud")
    
    edad = st.number_input("Edad", min_value=18, max_value=100, value=30)
    ingresos = st.number_input("Ingresos anuales (€)", min_value=1000, value=35000, step=1000)
    antiguedad_laboral = st.number_input("Antigüedad laboral (años)", min_value=0, max_value=60, value=5)
    historial_credito = st.number_input("Historial crediticio (años)", min_value=0, max_value=50, value=4)
    vivienda = st.selectbox("Régimen de vivienda", ["RENT", "MORTGAGE", "OWN", "OTHER"])
    
    st.divider()
    
    cantidad_prestamo = st.number_input("Importe solicitado (€)", min_value=500, value=15000, step=500)
    interes = st.number_input("Tipo de interés (%)", min_value=0.1, max_value=35.0, value=10.5, step=0.1)
    finalidad = st.selectbox(
        "Finalidad",
        ["PERSONAL", "EDUCATION", "MEDICAL", "VENTURE", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"]
    )
    grado_prestamo = st.selectbox("Rating crediticio (Grade)", ["A", "B", "C", "D", "E", "F", "G"])
    impago_previo = st.selectbox("Historial de impago previo", ["No", "Sí"])
    
    evaluar = st.button("Calcular scoring", type="primary", use_container_width=True)

# Panel principal de resultados
if evaluar:
    porcentaje_ingresos = cantidad_prestamo / ingresos if ingresos > 0 else 0

    datos_entrada = {
        "person_age": edad,
        "person_income": ingresos,
        "person_emp_length": antiguedad_laboral,
        "loan_amnt": cantidad_prestamo,
        "loan_int_rate": interes,
        "loan_percent_income": porcentaje_ingresos,
        "cb_person_cred_hist_length": historial_credito,
        "person_home_ownership_OTHER": 1 if vivienda == "OTHER" else 0,
        "person_home_ownership_OWN": 1 if vivienda == "OWN" else 0,
        "person_home_ownership_RENT": 1 if vivienda == "RENT" else 0,
        "loan_intent_EDUCATION": 1 if finalidad == "EDUCATION" else 0,
        "loan_intent_HOMEIMPROVEMENT": 1 if finalidad == "HOMEIMPROVEMENT" else 0,
        "loan_intent_MEDICAL": 1 if finalidad == "MEDICAL" else 0,
        "loan_intent_PERSONAL": 1 if finalidad == "PERSONAL" else 0,
        "loan_intent_VENTURE": 1 if finalidad == "VENTURE" else 0,
        "loan_grade_B": 1 if grado_prestamo == "B" else 0,
        "loan_grade_C": 1 if grado_prestamo == "C" else 0,
        "loan_grade_D": 1 if grado_prestamo == "D" else 0,
        "loan_grade_E": 1 if grado_prestamo == "E" else 0,
        "loan_grade_F": 1 if grado_prestamo == "F" else 0,
        "loan_grade_G": 1 if grado_prestamo == "G" else 0,
        "cb_person_default_on_file_Y": 1 if impago_previo == "Sí" else 0,
    }

    df_cliente = pd.DataFrame([datos_entrada])
    datos_escalados = scaler.transform(df_cliente)
    
    prediccion = modelo.predict(datos_escalados)[0]
    prob_impago = modelo.predict_proba(datos_escalados)[0][1]

    # KPIs principales en columnas
    col1, col2, col3 = st.columns(3)
    col1.metric("Probabilidad de impago (PD)", f"{prob_impago * 100:.1f}%")
    col2.metric("Ratio deuda / ingresos", f"{porcentaje_ingresos * 100:.1f}%")
    col3.metric("Dictamen del modelo", "DENEGADO" if prediccion == 1 else "APROBADO")

    st.divider()

    # Desglose técnico de la operación
    st.subheader("Detalle del expediente")
    resumen = pd.DataFrame({
        "Variable": [
            "Edad", "Ingresos anuales", "Antigüedad laboral", "Historial crediticio",
            "Vivienda", "Importe solicitado", "Tipo de interés", "Finalidad",
            "Rating (Grade)", "Impago previo"
        ],
        "Valor": [
            f"{edad} años", f"{ingresos:,.0f} €", f"{antiguedad_laboral} años",
            f"{historial_credito} años", vivienda, f"{cantidad_prestamo:,.0f} €",
            f"{interes:.2f}%", finalidad, grado_prestamo, impago_previo
        ]
    })
    st.dataframe(resumen, use_container_width=True, hide_index=True)

else:
    st.info("Introduce los datos del solicitante en el panel izquierdo y pulsa 'Calcular scoring'.")