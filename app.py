# SmartSupplier AI v2 - GP Intelligence
# Autor: Ines Margarita Gonzalez Ponton
# Proyecto Final - Curso IA y Deep Learning

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os
import io
from datetime import datetime
import tensorflow as tf

st.set_page_config(
    page_title="SmartSupplier AI | GP Intelligence",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@300;400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Sora', sans-serif; }
.stApp { background: linear-gradient(135deg, #0a0a1a 0%, #1a1040 50%, #0d0d2b 100%); color: #e8e8f0; }
section[data-testid="stSidebar"] { background: linear-gradient(180deg, #1a1040 0%, #0d0d2b 100%); border-right: 1px solid #423557; }
.hero-header { background: linear-gradient(135deg, #1a1040 0%, #2d1b69 50%, #1a1040 100%); border: 1px solid #600EF6; border-radius: 12px; padding: 28px 32px; margin-bottom: 24px; }
.hero-badge { display: inline-block; background: #600EF6; color: white; font-size: 11px; padding: 3px 10px; border-radius: 20px; margin-bottom: 8px; font-weight: 500; letter-spacing: 0.5px; }
.hero-title { font-size: 2rem; font-weight: 700; color: #ffffff; margin: 0; }
.hero-subtitle { font-size: 0.9rem; color: #a0a0c0; margin: 6px 0 0; }
.riesgo-alto  { background: rgba(220,38,38,0.12); border-left: 4px solid #dc2626; padding: 16px 20px; border-radius: 8px; margin: 12px 0; }
.riesgo-medio { background: rgba(234,179,8,0.12);  border-left: 4px solid #eab308; padding: 16px 20px; border-radius: 8px; margin: 12px 0; }
.riesgo-bajo  { background: rgba(34,197,94,0.12);  border-left: 4px solid #22c55e; padding: 16px 20px; border-radius: 8px; margin: 12px 0; }
.riesgo-title { font-size: 1.4rem; font-weight: 700; margin: 0; }
.riesgo-conf  { font-size: 0.85rem; color: #a0a0c0; margin: 4px 0 0; }
[data-testid="stMetric"] { background: rgba(66,53,87,0.3); border: 1px solid #423557; border-radius: 8px; padding: 12px; }
.stButton > button { background: linear-gradient(135deg, #600EF6, #423557); color: white; border: none; border-radius: 8px; font-family: 'Sora', sans-serif; font-weight: 500; }
.stButton > button:hover { background: linear-gradient(135deg, #7c3aed, #600EF6); box-shadow: 0 4px 20px rgba(96,14,246,0.4); }
.stTabs [data-baseweb="tab-list"] { background: rgba(26,16,64,0.5); border-radius: 10px; padding: 4px; }
.stTabs [data-baseweb="tab"] { background: transparent; color: #a0a0c0; border-radius: 8px; font-family: 'Sora', sans-serif; }
.stTabs [aria-selected="true"] { background: #600EF6; color: white; }
.pilar-card { background: rgba(66,53,87,0.2); border: 1px solid #423557; border-radius: 10px; padding: 16px 18px; margin-bottom: 10px; }
.pilar-title { color: #600EF6; font-weight: 600; font-size: 0.95rem; margin-bottom: 6px; }
.pilar-text  { color: #c0c0d8; font-size: 0.85rem; line-height: 1.6; }
.step-card { background: rgba(26,16,64,0.6); border: 1px solid #600EF6; border-radius: 10px; padding: 14px 18px; margin-bottom: 8px; display: flex; gap: 14px; }
.step-num { background: #600EF6; color: white; width: 28px; height: 28px; border-radius: 50%; display: flex; align-items: center; justify-content: center; font-weight: 700; font-size: 13px; flex-shrink: 0; margin-top: 2px; }
.step-title { color: #e8e8f0; font-weight: 600; font-size: 0.9rem; margin-bottom: 3px; }
.step-desc  { color: #a0a0c0; font-size: 0.82rem; line-height: 1.5; }
.footer-gp { background: linear-gradient(135deg, #1a1040, #0d0d2b); border: 1px solid #423557; border-radius: 10px; padding: 20px 24px; margin-top: 40px; text-align: center; }
.footer-name    { color: #600EF6; font-weight: 600; font-size: 1rem; }
.footer-role    { color: #a0a0c0; font-size: 0.82rem; margin: 4px 0; }
.footer-contact { color: #c0c0d8; font-size: 0.8rem; line-height: 1.8; }
.footer-brand   { color: #666680; font-size: 0.75rem; margin-top: 10px; }
.gp-divider { border: none; height: 1px; background: linear-gradient(90deg, transparent, #600EF6, transparent); margin: 20px 0; }
</style>
""", unsafe_allow_html=True)

# ============================================================
# CARGA DEL MODELO
# ============================================================
@st.cache_resource
def cargar_modelo():
    try:
        model     = tf.keras.models.load_model('models_saved/smartprocess_model.keras')
        scaler    = joblib.load('models_saved/scaler.pkl')
        features  = joblib.load('models_saved/features.pkl')
        label_map = joblib.load('models_saved/label_map.pkl')
        with open('models_saved/config_api.json') as f:
            config = json.load(f)
        return model, scaler, features, label_map, config
    except Exception as e:
        st.error(f"Error cargando modelo: {e}")
        st.stop()

model, scaler, FEATURES, LABEL_MAP_INV, config = cargar_modelo()
COLORES = {'Alto': '#dc2626', 'Medio': '#eab308', 'Bajo': '#22c55e'}

# ============================================================
# ESTADO DE SESION
# ============================================================
if 'evaluaciones' not in st.session_state:
    st.session_state.evaluaciones = []
if 'empresa' not in st.session_state:
    st.session_state.empresa = ''
if 'area' not in st.session_state:
    st.session_state.area = ''
if 'reset_form' not in st.session_state:
    st.session_state.reset_form = False

# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    try:
        st.image('logo_gp.png', use_column_width=True)
    except:
        st.markdown("## GP Intelligence")
        st.caption("Engineering Intelligent Decisions")

    st.markdown('<hr class="gp-divider">', unsafe_allow_html=True)
    st.markdown("**SmartSupplier AI v2**")
    st.caption("Clasificacion de Riesgo de Proveedores")
    st.markdown('<hr class="gp-divider">', unsafe_allow_html=True)

    st.markdown("**Informacion de la empresa**")
    empresa = st.text_input("Nombre de tu empresa", value=st.session_state.empresa,
                             placeholder="Ej: Grupo Nutresa", key="input_empresa")
    area    = st.text_input("Area / Departamento", value=st.session_state.area,
                             placeholder="Ej: Compras, Logistica", key="input_area")
    if empresa: st.session_state.empresa = empresa
    if area:    st.session_state.area    = area

    st.markdown('<hr class="gp-divider">', unsafe_allow_html=True)
    st.metric("Evaluaciones en sesion", len(st.session_state.evaluaciones))
    if st.session_state.evaluaciones:
        altos  = sum(1 for e in st.session_state.evaluaciones if e['Riesgo'] == 'Alto')
        medios = sum(1 for e in st.session_state.evaluaciones if e['Riesgo'] == 'Medio')
        bajos  = sum(1 for e in st.session_state.evaluaciones if e['Riesgo'] == 'Bajo')
        st.write(f"Alto: {altos} | Medio: {medios} | Bajo: {bajos}")

    st.markdown('<hr class="gp-divider">', unsafe_allow_html=True)
    st.caption("Modelo: Red Neuronal Keras\n7 Features | SMOTE\nF1 Weighted: 0.976\nv2.0 - 2025")

# ============================================================
# HERO
# ============================================================
empresa_display = empresa or st.session_state.empresa
area_display    = area or st.session_state.area
subtitulo_extra = f" | {empresa_display} - {area_display}" if empresa_display and area_display else (f" | {empresa_display}" if empresa_display else "")

st.markdown(f"""
<div class="hero-header">
    <div class="hero-badge">GP Intelligence | Deep Learning Project v2</div>
    <h1 class="hero-title">SmartSupplier AI</h1>
    <p class="hero-subtitle">Clasificacion predictiva de riesgo de proveedores - Red neuronal con 7 features validadas. Engineering Intelligent Decisions{subtitulo_extra}.</p>
</div>
""", unsafe_allow_html=True)

# ============================================================
# TABS
# ============================================================
tab_info, tab_eval, tab_hist = st.tabs(["Como funciona", "Evaluar Proveedor", "Historial de Sesion"])

# ============================================================
# TAB: COMO FUNCIONA
# ============================================================
with tab_info:
    st.markdown("## SmartSupplier AI v2 - Documentacion")
    st.markdown('<hr class="gp-divider">', unsafe_allow_html=True)

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("### Decision de Diseno")
        st.markdown("""
        <div class="pilar-card">
            <div class="pilar-title">Por que se excluye Cumplimiento SLA</div>
            <div class="pilar-text">
                SmartSupplier AI es un sistema predictivo: clasifica el riesgo ANTES de que
                ocurra la entrega. Cumplimiento se conoce unicamente post-entrega.
                Incluirlo es data leakage.<br><br>
                Validacion empirica: Con Cumplimiento F1 = 0.628. Sin Cumplimiento F1 = 0.976.
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("### Marco Estrategico de Implementacion")
        pilares = [
            ("Identificacion de objetivos estrategicos",
             "Toda implementacion debe comenzar con la priorizacion de variables clave: lead time, costes logisticos, desviaciones contractuales o nivel de servicio."),
            ("Centralizacion y estructuracion de datos",
             "Es fundamental unificar las fuentes internas y externas (ERP, SRM, contratos, logistica) bajo modelos de datos limpios, consistentes y compatibles entre sistemas."),
            ("Seleccion tecnologica adecuada",
             "Las herramientas de analisis predictivo deben estar integradas con la infraestructura digital existente, facilitando su conexion directa con modulos operativos y dashboards ejecutivos."),
            ("Formacion del equipo de compras",
             "El personal debe comprender como interpretar outputs predictivos, correlacionarlos con los procesos diarios y activar decisiones automaticas o semi-automaticas basadas en los resultados.")
        ]
        for i, (titulo, texto) in enumerate(pilares, 1):
            st.markdown(f"""
            <div class="pilar-card">
                <div class="pilar-title">{i}. {titulo}</div>
                <div class="pilar-text">{texto}</div>
            </div>
            """, unsafe_allow_html=True)

    with col_b:
        st.markdown("### Proceso de Generacion del Modelo")
        pasos = [
            ("Carga y EDA", "777 ordenes de compra reales. Analisis de nulos, distribuciones y relaciones entre variables."),
            ("Validacion de hipotesis", "ANOVA Cantidad vs Categoria (p=0.57, no significativo). Analisis de nulos en Fecha de envio."),
            ("Limpieza con logica de negocio", "Imputacion con mediana por proveedor para Delivered sin fecha. Sin eliminacion de filas."),
            ("Feature Engineering v2", "7 features: defect_rate, discount_pct, cancelled_flag, delay_vs_median, total_order_value, order_month, categoria_entrega_encoded."),
            ("Variable objetivo sin data leakage", "Clasificacion Alto/Medio/Bajo basada solo en factores operativos pre-entrega."),
            ("Balanceo con SMOTE", "Clase Alto con 32 casos. SMOTE k=3 balancea a 464 casos por clase."),
            ("Red neuronal Keras v2", "Input(7) -> Dense(64) -> BN -> Dropout(0.3) -> Dense(32) -> BN -> Dropout(0.2) -> Dense(16) -> Dense(3,softmax)."),
            ("Resultados", "F1 Weighted: 0.976 | Bajo: 0.99 | Medio: 0.93 | Alto: 0.73.")
        ]
        for i, (titulo, desc) in enumerate(pasos, 1):
            st.markdown(f"""
            <div class="step-card">
                <div class="step-num">{i}</div>
                <div>
                    <div class="step-title">{titulo}</div>
                    <div class="step-desc">{desc}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown('<hr class="gp-divider">', unsafe_allow_html=True)
    st.markdown("### Proyecto Educativo Escalable")
    col_e1, col_e2 = st.columns(2)
    with col_e1:
        st.markdown("""
        <div class="pilar-card">
            <div class="pilar-title">Por que es educativo</div>
            <div class="pilar-text">
                SmartSupplier AI nace como proyecto final de un curso de IA y Deep Learning,
                pero disenado con criterios de ingenieria real: validacion estadistica de hipotesis,
                decision documentada sobre data leakage, balanceo SMOTE, pipeline modular
                y artefactos exportables. Cada decision tiene justificacion tecnica demostrable.
            </div>
        </div>
        """, unsafe_allow_html=True)
    with col_e2:
        st.markdown("""
        <div class="pilar-card">
            <div class="pilar-title">Como y por que es escalable</div>
            <div class="pilar-text">
                El modelo puede reentrenarse con datos reales de cualquier empresa reemplazando
                el CSV. La app Streamlit es parametrizable. Los flujos n8n son exportables como JSON.
                SmartSupplier AI es la primera aplicacion bajo la marca GP Intelligence,
                disenada para escalar a: analisis de contratos, prediccion de demanda
                y optimizacion de lead times.
            </div>
        </div>
        """, unsafe_allow_html=True)

    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric("F1 Weighted", "0.976")
    mc2.metric("Clase Bajo",  "F1 0.99")
    mc3.metric("Clase Medio", "F1 0.93")
    mc4.metric("Clase Alto",  "F1 0.73")

# ============================================================
# TAB: EVALUAR PROVEEDOR
# ============================================================
with tab_eval:
    if not (empresa or st.session_state.empresa):
        st.warning("Ingresa el nombre de tu empresa en el panel izquierdo antes de evaluar.")

    st.markdown("### Datos del Proveedor")
    st.caption("Completa todos los campos con el historial operativo del proveedor.")

    # Reset de formulario
    reset = st.session_state.reset_form
    st.session_state.reset_form = False

    col1, col2 = st.columns(2)

    with col1:
        nombre_proveedor = st.text_input(
            "Nombre del proveedor *",
            value='' if reset else st.session_state.get('last_nombre', ''),
            placeholder="Ej: Alpha Inc, Delta Logistics",
            key=f"prov_nombre_{reset}")

        categoria = st.selectbox(
            "Categoria del proveedor",
            ["Raw Materials", "Packaging", "MRO", "Office Supplies", "Otra"],
            key=f"prov_cat_{reset}")

        cantidad = st.number_input(
            "Cantidad ordenada (unidades)",
            min_value=1, value=1000, step=100,
            key=f"prov_cant_{reset}")

        unidades_defectuosas = st.number_input(
            "Unidades defectuosas",
            min_value=0, value=0, step=1,
            key=f"prov_defect_{reset}")

    with col2:
        precio_unitario = st.number_input(
            "Precio unitario (USD)",
            min_value=0.01, value=50.0, step=0.5, format="%.2f",
            key=f"prov_precio_{reset}")

        precio_negociado = st.number_input(
            "Precio negociado (USD)",
            min_value=0.01, value=47.0, step=0.5, format="%.2f",
            key=f"prov_negoc_{reset}")

        dias_entrega = st.number_input(
            "Dias reales de entrega",
            min_value=0, value=12, step=1,
            key=f"prov_dias_{reset}")

        mes_orden = st.selectbox(
            "Mes de la orden",
            options=list(range(1, 13)),
            format_func=lambda x: ['Enero','Febrero','Marzo','Abril','Mayo','Junio',
                                    'Julio','Agosto','Septiembre','Octubre','Noviembre','Diciembre'][x-1],
            key=f"prov_mes_{reset}")

        cancelada = st.toggle("Orden cancelada?", value=False, key=f"prov_cancel_{reset}")

    st.markdown('<hr class="gp-divider">', unsafe_allow_html=True)

    # Preview de indicadores
    with st.expander("Ver indicadores calculados", expanded=False):
        mediana_global     = config.get('mediana_global_delivery', 12.0)
        defect_prev        = unidades_defectuosas / cantidad if cantidad > 0 else 0
        discount_prev      = (precio_unitario - precio_negociado) / precio_unitario if precio_unitario > 0 else 0
        delay_prev         = dias_entrega - mediana_global if not cancelada else 0
        total_value_prev   = cantidad * precio_negociado
        cat_entrega_prev   = 2 if cancelada else (1 if delay_prev > 3 else 0)
        cat_labels         = {0: 'A tiempo', 1: 'Tardia', 2: 'Cancelada'}

        p1, p2, p3, p4 = st.columns(4)
        p1.metric("Tasa defectos",    f"{defect_prev:.1%}")
        p2.metric("Descuento",        f"{discount_prev:.1%}")
        p3.metric("Valor total orden", f"${total_value_prev:,.0f}")
        p4.metric("Cat. entrega",      cat_labels[cat_entrega_prev])

    # Botones
    col_b1, col_b2, col_b3 = st.columns([2, 2, 4])
    with col_b1:
        evaluar = st.button("Evaluar Proveedor", type="primary",
                            use_container_width=True,
                            disabled=not nombre_proveedor)
    with col_b2:
        if st.button("Limpiar formulario", use_container_width=True):
            st.session_state.reset_form = True
            st.rerun()

    # ============================================================
    # PREDICCION
    # ============================================================
    if evaluar and nombre_proveedor:
        mediana_global  = config.get('mediana_global_delivery', 12.0)
        defect_rate     = unidades_defectuosas / cantidad if cantidad > 0 else 0
        discount_pct    = (precio_unitario - precio_negociado) / precio_unitario if precio_unitario > 0 else 0
        cancelled_flag  = 1 if cancelada else 0
        delay_vs_median = (dias_entrega - mediana_global) if not cancelada else 0
        total_order_value = cantidad * precio_negociado
        order_month     = mes_orden
        cat_entrega     = 2 if cancelada else (1 if delay_vs_median > 3 else 0)

        input_data = pd.DataFrame([{
            'defect_rate'              : defect_rate,
            'discount_pct'             : discount_pct,
            'cancelled_flag'           : cancelled_flag,
            'delay_vs_median'          : delay_vs_median,
            'total_order_value'        : total_order_value,
            'order_month'              : order_month,
            'categoria_entrega_encoded': cat_entrega
        }])[FEATURES]

        input_sc   = scaler.transform(input_data)
        pred_proba = model.predict(input_sc, verbose=0)[0]
        pred_idx   = int(np.argmax(pred_proba))
        pred_clase = LABEL_MAP_INV[pred_idx]
        color      = COLORES[pred_clase]

        st.markdown('<hr class="gp-divider">', unsafe_allow_html=True)
        st.markdown(f"### Resultado: {nombre_proveedor}")

        st.markdown(f"""
        <div class="riesgo-{pred_clase.lower()}">
            <div class="riesgo-title" style="color:{color}">Riesgo {pred_clase.upper()}</div>
            <div class="riesgo-conf">Confianza del modelo: {pred_proba[pred_idx]:.1%}</div>
        </div>
        """, unsafe_allow_html=True)

        col_p1, col_p2, col_p3 = st.columns(3)
        col_p1.metric("Bajo",  f"{pred_proba[0]:.1%}")
        col_p2.metric("Medio", f"{pred_proba[1]:.1%}")
        col_p3.metric("Alto",  f"{pred_proba[2]:.1%}")

        if pred_clase == 'Alto':
            st.error("""Accion inmediata requerida:\n- Revisar contrato y SLA\n- Solicitar plan de mejora en 15 dias\n- Considerar proveedor alternativo\n- Incrementar inspecciones de calidad""")
        elif pred_clase == 'Medio':
            st.warning("""Seguimiento recomendado:\n- Programar reunion de revision\n- Monitorear proximas 3 entregas\n- Negociar mejora en tiempos o defectos""")
        else:
            st.success("""Proveedor confiable:\n- Mantener relacion comercial\n- Considerar para mayor volumen\n- Incluir en programa preferente""")

        st.session_state.evaluaciones.append({
            'Empresa'           : empresa or st.session_state.empresa or 'Sin definir',
            'Area'              : area or st.session_state.area or 'Sin definir',
            'Proveedor'         : nombre_proveedor,
            'Categoria'         : categoria,
            'Cantidad'          : cantidad,
            'Precio unitario'   : precio_unitario,
            'Precio negociado'  : precio_negociado,
            'Unidades defect.'  : unidades_defectuosas,
            'Dias entrega'      : dias_entrega if not cancelada else 'Cancelada',
            'Mes orden'         : mes_orden,
            'Cancelada'         : 'Si' if cancelada else 'No',
            'Tasa defectos'     : f"{defect_rate:.1%}",
            'Descuento'         : f"{discount_pct:.1%}",
            'Valor orden'       : f"${total_order_value:,.0f}",
            'Cat. entrega'      : {0:'A tiempo',1:'Tardia',2:'Cancelada'}[cat_entrega],
            'Riesgo'            : pred_clase,
            'Confianza'         : f"{pred_proba[pred_idx]:.1%}",
            'Prob. Bajo'        : f"{pred_proba[0]:.1%}",
            'Prob. Medio'       : f"{pred_proba[1]:.1%}",
            'Prob. Alto'        : f"{pred_proba[2]:.1%}",
            'Fecha evaluacion'  : datetime.now().strftime('%Y-%m-%d %H:%M')
        })
        st.success(f"Evaluacion guardada. Total en sesion: {len(st.session_state.evaluaciones)}")

# ============================================================
# TAB: HISTORIAL
# ============================================================
with tab_hist:
    st.markdown("### Historial de Evaluaciones")

    if not st.session_state.evaluaciones:
        st.info("Aun no hay evaluaciones. Usa el formulario para agregar proveedores.")
    else:
        df_hist = pd.DataFrame(st.session_state.evaluaciones)

        col_r1, col_r2, col_r3, col_r4 = st.columns(4)
        col_r1.metric("Total evaluados", len(df_hist))
        col_r2.metric("Riesgo Alto",  (df_hist['Riesgo'] == 'Alto').sum())
        col_r3.metric("Riesgo Medio", (df_hist['Riesgo'] == 'Medio').sum())
        col_r4.metric("Riesgo Bajo",  (df_hist['Riesgo'] == 'Bajo').sum())

        st.markdown('<hr class="gp-divider">', unsafe_allow_html=True)

        def color_riesgo(val):
            return f"background-color: {{'Alto':'#3d1515','Medio':'#3d3415','Bajo':'#153d1e'}.get(val,'')}"

        cols_ver = ['Proveedor','Categoria','Tasa defectos','Valor orden','Dias entrega',
                    'Cancelada','Cat. entrega','Riesgo','Confianza','Fecha evaluacion']
        st.dataframe(
            df_hist[cols_ver].style.applymap(color_riesgo, subset=['Riesgo']),
            use_container_width=True, hide_index=True
        )

        st.markdown('<hr class="gp-divider">', unsafe_allow_html=True)
        st.markdown("### Exportar resultados")

        fecha_hoy      = datetime.now().strftime('%Y%m%d_%H%M')
        empresa_export = (empresa or st.session_state.empresa or 'SmartSupplier').replace(' ', '_')

        col_d1, col_d2, col_d3 = st.columns(3)

        with col_d1:
            buf = io.BytesIO()
            with pd.ExcelWriter(buf, engine='openpyxl') as w:
                df_hist.to_excel(w, index=False, sheet_name='Evaluaciones')
            buf.seek(0)
            st.download_button("Descargar Excel", data=buf,
                file_name=f"SmartSupplier_{empresa_export}_{fecha_hoy}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True)

        with col_d2:
            lineas = [
                "SmartSupplier AI | GP Intelligence",
                f"Empresa: {empresa or st.session_state.empresa or 'Sin definir'} | Area: {area or st.session_state.area or 'Sin definir'}",
                f"Generado: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
                "=" * 60
            ]
            for _, row in df_hist.iterrows():
                lineas += [f"\nProveedor    : {row['Proveedor']}",
                           f"Categoria    : {row['Categoria']}",
                           f"Riesgo       : {row['Riesgo']} ({row['Confianza']})",
                           f"Tasa defectos: {row['Tasa defectos']}",
                           f"Valor orden  : {row['Valor orden']}",
                           f"Dias entrega : {row['Dias entrega']}",
                           f"Evaluado     : {row['Fecha evaluacion']}"]
            st.download_button("Descargar TXT",
                data="\n".join(lineas).encode('utf-8'),
                file_name=f"SmartSupplier_{empresa_export}_{fecha_hoy}.txt",
                mime="text/plain", use_container_width=True)

        with col_d3:
            if st.button("Limpiar historial", use_container_width=True):
                st.session_state.evaluaciones = []
                st.rerun()

        st.markdown('<hr class="gp-divider">', unsafe_allow_html=True)
        st.info("El envio automatico por correo se configura en n8n. Descarga el Excel mientras tanto.")

# ============================================================
# FOOTER
# ============================================================
st.markdown('<hr class="gp-divider">', unsafe_allow_html=True)
st.markdown("""
<div class="footer-gp">
    <div class="footer-name">Ines Margarita Gonzalez Ponton</div>
    <div class="footer-role">Ingeniera Industrial | Analista de Procesos | IA y Deep Learning</div>
    <div class="footer-contact">
        Telefono: +57 323-2932832 &nbsp;|&nbsp;
        Correo: imgp802@outlook.es &nbsp;|&nbsp;
        LinkedIn: linkedin.com/in/ines-margarita-gonzalez-ponton-295962205
    </div>
    <div class="footer-brand">GP Intelligence | Engineering Intelligent Decisions | SmartSupplier AI v2.0</div>
</div>
""", unsafe_allow_html=True)
