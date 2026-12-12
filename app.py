"""
Interfaz web en Streamlit para Ruta Patrimonial Quito.
Capa de presentación modular que consume la lógica de `src/agentes.py` y `src/rutas.py`.
"""

from __future__ import annotations

import os
import tempfile
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv

from src.agentes import crear_orquestador
from src.rutas import cargar_grafo, planificar_ruta_completa

BASE_DIR = Path(__file__).resolve().parent
GRAPHML_PATH = BASE_DIR / "datos_mapa" / "grafo_centro_historico_walk.graphml"
MAPA_HTML_PATH = BASE_DIR / "mapa_ruta.html"

load_dotenv(BASE_DIR / ".env")

st.set_page_config(
    page_title="Ruta Patrimonial Quito",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

PUNTOS_INICIO = {
    "Plaza Grande (Independencia)": {"nombre": "Plaza Grande", "lat": -0.2201, "lon": -78.5123},
    "Plaza de San Francisco": {"nombre": "Plaza de San Francisco", "lat": -0.2206, "lon": -78.5153},
    "Plaza de Santo Domingo": {"nombre": "Plaza de Santo Domingo", "lat": -0.2237, "lon": -78.5126},
    "Basílica del Voto Nacional": {"nombre": "Basílica del Voto Nacional", "lat": -0.2150, "lon": -78.5076},
}

CANDIDATOS_BASE = [
    {
        "nombre": "Iglesia de la Compañía de Jesús",
        "lat": -0.2210,
        "lon": -78.5137,
        "duracion_min": 45,
        "interes": 9.8,
        "costo_usd": 5.0,
        "horario": "Lunes a Sábado 09:30 a 17:30",
    },
    {
        "nombre": "Museo de la Ciudad",
        "lat": -0.2244,
        "lon": -78.5142,
        "duracion_min": 75,
        "interes": 9.0,
        "costo_usd": 4.0,
        "horario": "Martes a Domingo 09:30 a 17:30",
    },
    {
        "nombre": "Centro Cultural Metropolitano",
        "lat": -0.2204,
        "lon": -78.5130,
        "duracion_min": 70,
        "interes": 8.7,
        "costo_usd": 0.0,
        "horario": "Martes a Domingo 09:00 a 17:00",
    },
    {
        "nombre": "Iglesia y Convento de San Francisco",
        "lat": -0.2206,
        "lon": -78.5156,
        "duracion_min": 50,
        "interes": 9.5,
        "costo_usd": 3.0,
        "horario": "Lunes a Domingo 09:00 a 17:30",
    },
    {
        "nombre": "Museo Casa del Alabado",
        "lat": -0.2214,
        "lon": -78.5162,
        "duracion_min": 70,
        "interes": 9.2,
        "costo_usd": 6.0,
        "horario": "Miércoles a Domingo 09:00 a 17:30",
    },
    {
        "nombre": "Calle La Ronda",
        "lat": -0.2249,
        "lon": -78.5134,
        "duracion_min": 40,
        "interes": 8.5,
        "costo_usd": 0.0,
        "horario": "Abierta todos los días",
    },
    {
        "nombre": "Mirador de El Panecillo",
        "lat": -0.2286,
        "lon": -78.5186,
        "duracion_min": 45,
        "interes": 8.9,
        "costo_usd": 1.0,
        "horario": "Lunes a Domingo 09:00 a 18:00",
    },
]


@st.cache_resource(show_spinner="Cargando grafo peatonal del Centro Histórico...")
def get_grafo():
    return cargar_grafo(GRAPHML_PATH)


@st.cache_resource(show_spinner="Inicializando asistente turístico...")
def get_orquestador():
    return crear_orquestador()


def _extraer_texto_respuesta(resultado: dict) -> str:
    mensajes = resultado.get("messages", [])
    if not mensajes:
        return "No se recibió respuesta del asistente."
    ultimo = mensajes[-1]
    contenido = getattr(ultimo, "content", str(ultimo))
    if isinstance(contenido, list):
        partes = [p.get("text", "") for p in contenido if isinstance(p, dict) and p.get("type") == "text"]
        return "\n".join(partes).strip() or str(contenido)
    return str(contenido)


def render_sidebar() -> bool:
    with st.sidebar:
        st.title("🏛️ Ruta Patrimonial")
        st.caption("Centro Histórico de Quito")

        api_ok = bool(os.getenv("GOOGLE_API_KEY"))
        if api_ok:
            st.success("API Key de Google configurada", icon="✅")
        else:
            st.error("Falta `GOOGLE_API_KEY` en `.env` o variables de entorno.", icon="⚠️")

        st.divider()
        st.markdown(
            "**Capacidades:**\n"
            "- Consulta de normativa y precios (RAG)\n"
            "- Búsqueda semántica de atractivos\n"
            "- Optimización de rutas peatonales\n"
            "- Análisis de imágenes patrimoniales"
        )

        if st.button("🔄 Reiniciar conversación", use_container_width=True):
            st.session_state.messages = []
            st.session_state.thread_id = str(uuid.uuid4())
            st.rerun()

    return api_ok


def render_chat_tab(api_ok: bool) -> None:
    st.subheader("Asistente Turístico Conversacional")

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid.uuid4())

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    uploaded_img = st.file_uploader(
        "Opcional: sube una foto de un edificio o placa patrimonial",
        type=["jpg", "jpeg", "png", "webp"],
        key="chat_image_uploader",
    )

    prompt = st.chat_input("Ej: Estoy en la Plaza Grande, es miércoles 10:00 y tengo 4 horas...")
    if prompt:
        if not api_ok:
            st.warning("Configura `GOOGLE_API_KEY` en `.env` para usar el asistente.")
            return

        user_text = prompt
        if uploaded_img is not None:
            suffix = Path(uploaded_img.name).suffix or ".jpg"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded_img.getvalue())
                tmp_path = tmp.name
            user_text = f"{prompt}\n\n[Imagen adjunta en ruta: {tmp_path}]"

        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Consultando guía patrimonial..."):
                orquestador = get_orquestador()
                config = {"configurable": {"thread_id": st.session_state.thread_id}}
                res = orquestador.invoke({"messages": [("user", user_text)]}, config=config)
                respuesta = _extraer_texto_respuesta(res)
                st.markdown(respuesta)

        st.session_state.messages.append({"role": "assistant", "content": respuesta})


def render_planner_tab() -> None:
    st.subheader("Planificador de Rutas y Mapa Interactivo")

    with st.form("form_planificador"):
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            inicio_key = st.selectbox("Punto de inicio", list(PUNTOS_INICIO.keys()))
        with col2:
            dia_semana = st.selectbox(
                "Día de la semana",
                ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"],
                index=2,
            )
        with col3:
            hora_inicio = st.text_input("Hora de inicio (HH:MM)", value="10:00")
        with col4:
            minutos_disp = st.number_input("Tiempo disponible (min)", min_value=60, max_value=600, value=240, step=30)

        col_a, col_b = st.columns([2, 1])
        with col_a:
            nombres_cand = [c["nombre"] for c in CANDIDATOS_BASE]
            seleccionados = st.multiselect(
                "Atractivos candidatos",
                options=nombres_cand,
                default=nombres_cand[:5],
            )
        with col_b:
            estrategia = st.radio("Estrategia de optimización", ["exacta", "voraz"], horizontal=True)

        submitted = st.form_submit_button("🗺️ Calcular ruta óptima", use_container_width=True)

    if submitted:
        candidatos = [c for c in CANDIDATOS_BASE if c["nombre"] in seleccionados]
        if not candidatos:
            st.warning("Selecciona al menos un atractivo candidato.")
            return

        with st.spinner("Calculando ruta peatonal óptima..."):
            get_grafo()
            resultado = planificar_ruta_completa(
                inicio=PUNTOS_INICIO[inicio_key],
                candidatos=candidatos,
                hora_inicio=hora_inicio,
                minutos_disponibles=int(minutos_disp),
                dia_semana=dia_semana,
                estrategia=estrategia,
                generar_mapa=True,
            )

        itinerario = resultado.get("itinerario", [])
        if not itinerario:
            st.info("No se pudo construir un itinerario con el tiempo y horarios disponibles.")
            return

        m1, m2, m3 = st.columns(3)
        m1.metric("Paradas incluidas", len(itinerario))
        minutos_totales = resultado.get("minutos_usados")
        if minutos_totales is None:
            minutos_totales = int(round(sum(p.get("caminata_min", 0) + p.get("duracion_min", 0) for p in itinerario)))
        m2.metric("Tiempo total", f"{minutos_totales} min")
        m3.metric("Costo estimado", f"${resultado.get('costo_total_usd', 0.0):.2f} USD")

        st.markdown("#### Itinerario sugerido")
        df_it = pd.DataFrame(itinerario)
        cols_visibles = [c for c in ["nombre", "llegada", "salida", "caminata_min", "duracion_min", "costo_usd"] if c in df_it.columns]
        st.dataframe(df_it[cols_visibles], use_container_width=True, hide_index=True)

        descartados = resultado.get("descartados", [])
        if descartados:
            with st.expander(f"Lugares descartados ({len(descartados)})"):
                st.dataframe(pd.DataFrame(descartados), use_container_width=True, hide_index=True)

        mapa_path = Path(resultado.get("mapa_html", MAPA_HTML_PATH))
        if mapa_path.exists():
            st.markdown("#### Mapa interactivo")
            html_content = mapa_path.read_text(encoding="utf-8")
            components.html(html_content, height=560, scrolling=False)


def main() -> None:
    api_ok = render_sidebar()
    tab_chat, tab_plan = st.tabs(["💬 Asistente Conversacional", "🗺️ Planificador y Mapa"])

    with tab_chat:
        render_chat_tab(api_ok)

    with tab_plan:
        render_planner_tab()


if __name__ == "__main__":
    main()
