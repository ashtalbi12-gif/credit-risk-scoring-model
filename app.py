import streamlit as st
import pandas as pd
import joblib

# 1. Configuración de la página
st.set_page_config(page_title="Credit Scoring App", page_icon="🏦")

st.title("Sistema de Evaluación de Riesgo Crediticio 🏦")
st.write("Simulador de evaluación de perfiles. Introduce los datos del cliente para determinar la viabilidad del préstamo.")

# 2. Cargar el modelo y el escalador (usamos try-except por si hay algún error de ruta)
try:
    modelo = joblib.load('modelo_riesgo_rf.pkl')
    scaler = joblib.load('escalador_datos.pkl')
    st.success("Motor de IA cargado correctamente.")
except Exception as e:
    st.error("Error al cargar los archivos del modelo. Asegúrate de que .pkl están en la misma carpeta.")

# 3. Formulario de entrada de datos
with st.form("formulario_cliente"):
    st.subheader("Datos Financieros del Solicitante")
    
    col1, col2 = st.columns(2)
    with col1:
        edad = st.number_input("Edad", min_value=18, max_value=100, value=30)
        ingresos = st.number_input("Ingresos anuales (€)", min_value=1000, value=35000)
    
    with col2:
        cantidad_prestamo = st.number_input("Cantidad solicitada (€)", min_value=500, value=15000)
        interes = st.number_input("Tasa de interés (%)", min_value=0.1, value=10.5)
        
    # Calculamos la variable clave que tu modelo determinó como la más importante
    porcentaje_ingresos = cantidad_prestamo / ingresos if ingresos > 0 else 0
    
    submit = st.form_submit_button("Evaluar Riesgo Automáticamente")

# 4. Resultados interactivos
if submit:
    st.info(f"Analizando perfil...")
    st.write(f"**Porcentaje del sueldo comprometido:** {porcentaje_ingresos * 100:.1f}%")
    
    if porcentaje_ingresos > 0.40:
        st.warning("⚠️ Alerta: El porcentaje de ingresos comprometido es muy alto (Top 1 variable de riesgo).")
    else:
        st.success("✅ El nivel de endeudamiento está dentro de parámetros manejables.")
        
    st.write("*(Nota: En la siguiente iteración conectaremos estas variables directamente al motor Random Forest para dar el veredicto final).*")