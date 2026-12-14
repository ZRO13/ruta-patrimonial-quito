"""
Interfaz web en Streamlit para Ruta Patrimonial Quito.
Capa de presentación modular que consume la lógica de `src/agentes.py` y `src/rutas.py`.
"""

from __future__ import annotations

import os
import re
import tempfile
import uuid
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv

from src.agentes import crear_orquestador
from src.rutas import cargar_grafo, planificar_ruta_completa

BASE_DIR = Path(__file__).resolve().parent
GRAPHML_PATH = BASE_DIR / "datos_mapa" / "grafo_centro_historico_walk.graphml"
CACHE_PATH = BASE_DIR / "embeddings_cache.pkl"
MAPA_HTML_PATH = BASE_DIR / "mapa_ruta.html"
RESERVAS_PATH = BASE_DIR / "reserva_itinerario.txt"

load_dotenv(BASE_DIR / ".env")

st.set_page_config(
    page_title="Ruta Patrimonial Quito",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        [data-testid="stToolbarActions"],
        header a[href*="github.com"],
        [data-testid="stHeader"] a[href*="github.com"],
        [data-testid="stToolbar"] a[href*="github.com"],
        #MainMenu {
            display: none !important;
        }
        [data-testid="collapsedControl"],
        [data-testid="stSidebarCollapseButton"],
        [data-testid="stExpandSidebarButton"] {
            display: flex !important;
            visibility: visible !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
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

EJEMPLOS_CHAT = [
    ("🗺️ Ruta 4h desde Plaza Grande", "Estoy en la Plaza Grande, es miércoles 10:00, tengo 4 horas, me gusta el arte colonial y no teatros."),
    ("📸 ¿Se puede usar flash?", "¿Puedo usar flash dentro de las iglesias?"),
    ("🏛️ Museos cerca de San Francisco", "Recomiéndame museos de arte colonial cerca de San Francisco."),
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


def _leer_reservas_df() -> pd.DataFrame:
    cols = ["Reserva", "Turista", "Fecha", "Hora inicio", "Punto inicio", "Personas", "Duración (min)", "Costo (USD)", "Paradas"]
    if not RESERVAS_PATH.exists():
        return pd.DataFrame(columns=cols)

    contenido = RESERVAS_PATH.read_text(encoding="utf-8")
    bloques = [b for b in contenido.split("=== RESERVA DE ITINERARIO") if "Turista:" in b]
    filas = []
    for idx, bloque in enumerate(bloques, start=1):
        def _campo(patron: str) -> str:
            m = re.search(patron, bloque)
            return m.group(1).strip() if m else ""

        paradas = re.findall(r"^\s+\d+\.\s+(.+)$", bloque, flags=re.MULTILINE)
        filas.append({
            "Reserva": f"#{idx}",
            "Turista": _campo(r"Turista:\s*(.+)"),
            "Fecha": _campo(r"Fecha:\s*([^|]+)"),
            "Hora inicio": _campo(r"Hora inicio:\s*([^|]+)"),
            "Punto inicio": _campo(r"Punto inicio:\s*(.+)"),
            "Personas": _campo(r"Personas:\s*(\d+)"),
            "Duración (min)": _campo(r"Duración total:\s*(\d+)"),
            "Costo (USD)": _campo(r"Costo entradas:\s*USD\s*([\d.]+)"),
            "Paradas": " → ".join(paradas),
        })
    return pd.DataFrame(filas, columns=cols)


def _formatear_duracion(minutos: int | float) -> str:
    return f"{int(round(minutos))} min"


def _formatear_tabla_itinerario(itinerario: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(itinerario).copy()
    df.insert(0, "#", range(1, len(df) + 1))
    renombres = {
        "nombre": "Lugar",
        "llegada": "Llegada",
        "salida": "Salida",
        "caminata_min": "Cam. (min)",
        "duracion_min": "Visita (min)",
        "costo_usd": "Entrada",
    }
    cols = ["#"] + [c for c in renombres if c in df.columns]
    df = df[cols].rename(columns=renombres)
    if "Entrada" in df.columns:
        df["Entrada"] = df["Entrada"].map(lambda v: f"${float(v):.2f}")
    return df


def _render_mapa_html(height: int = 520, key_suffix: str = "") -> None:
    if not MAPA_HTML_PATH.exists():
        st.info("Todavía no hay un mapa generado. Pide una ruta en el chat o calcúlala aquí.")
        return

    mtime = datetime.fromtimestamp(MAPA_HTML_PATH.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
    html_content = MAPA_HTML_PATH.read_text(encoding="utf-8")

    col_info, col_ref, col_dl = st.columns([2.2, 1, 1.1])
    with col_info:
        st.caption(f"Última actualización: `{mtime}`")
    with col_ref:
        if key_suffix == "planner" and st.button("🔄 Actualizar", use_container_width=True, key=f"btn_refresh_{key_suffix}"):
            st.rerun()
    with col_dl:
        st.download_button(
            "⬇️ Descargar",
            data=html_content,
            file_name="mapa_ruta.html",
            mime="text/html",
            use_container_width=True,
            key=f"dl_mapa_{key_suffix}",
        )

    components.html(html_content, height=height, scrolling=False)


def render_sidebar() -> bool:
    with st.sidebar:
        st.title("🏛️ Ruta Patrimonial")
        st.caption("Centro Histórico de Quito")

        api_ok = bool(os.getenv("GOOGLE_API_KEY"))
        if api_ok:
            st.success("API Key de Google configurada", icon="✅")
        else:
            st.error("Falta `GOOGLE_API_KEY` en `.env` o variables de entorno.", icon="⚠️")

        with st.expander("Estado del sistema", expanded=False):
            st.write(f"- Grafo OSMnx: {'✅ Listo' if GRAPHML_PATH.exists() else '❌ No encontrado'}")
            st.write(f"- Caché embeddings: {'✅ Listo' if CACHE_PATH.exists() else '❌ No encontrado'}")
            st.write(f"- Mapa actual: {'✅ Disponible' if MAPA_HTML_PATH.exists() else '⏳ Sin generar'}")
            reservas_count = len(_leer_reservas_df())
            st.write(f"- Reservas guardadas: `{reservas_count}`")

        st.divider()
        st.markdown(
            "**Capacidades:**\n"
            "- Consulta de normativa y precios (RAG)\n"
            "- Búsqueda semántica de atractivos\n"
            "- Optimización de rutas peatonales\n"
            "- Análisis de imágenes patrimoniales\n"
            "- Protección contra *prompt injection*"
        )

        if st.button("🔄 Reiniciar conversación", use_container_width=True):
            st.session_state.messages = []
            st.session_state.thread_id = str(uuid.uuid4())
            st.rerun()

    return api_ok


def _enviar_turno_chat(prompt_usuario: str, uploaded_img, api_ok: bool) -> None:
    if not api_ok:
        st.warning("Configura `GOOGLE_API_KEY` en `.env` para usar el asistente.")
        return

    user_text = prompt_usuario
    tmp_path: Path | None = None
    try:
        if uploaded_img is not None:
            suffix = Path(uploaded_img.name).suffix or ".jpg"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded_img.getvalue())
                tmp_path = Path(tmp.name)
            user_text = f"{prompt_usuario}\n\n[Imagen adjunta en ruta: {tmp_path}]"

        st.session_state.messages.append({"role": "user", "content": prompt_usuario})

        mtime_antes = MAPA_HTML_PATH.stat().st_mtime if MAPA_HTML_PATH.exists() else None
        orquestador = get_orquestador()
        config = {"configurable": {"thread_id": st.session_state.thread_id}}

        with st.spinner("Consultando guía patrimonial..."):
            res = orquestador.invoke({"messages": [("user", user_text)]}, config=config)
        respuesta = _extraer_texto_respuesta(res)

        mtime_despues = MAPA_HTML_PATH.stat().st_mtime if MAPA_HTML_PATH.exists() else None
        mapa_actualizado = mtime_despues is not None and mtime_despues != mtime_antes

        st.session_state.messages.append({
            "role": "assistant",
            "content": respuesta,
            "has_map": mapa_actualizado,
        })
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def render_chat_tab(api_ok: bool) -> None:
    st.subheader("Asistente Turístico Conversacional")

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid.uuid4())

    st.caption("Prueba rápida con un clic:")
    cols_ej = st.columns(len(EJEMPLOS_CHAT))
    ejemplo_elegido = None
    for idx, (etiqueta, texto_ej) in enumerate(EJEMPLOS_CHAT):
        if cols_ej[idx].button(etiqueta, use_container_width=True, key=f"ej_btn_{idx}"):
            ejemplo_elegido = texto_ej

    uploaded_img = st.file_uploader(
        "Opcional: sube una foto de un edificio o placa patrimonial",
        type=["jpg", "jpeg", "png", "webp"],
        key="chat_image_uploader",
    )

    if uploaded_img is not None:
        col_prev, col_act = st.columns([1, 3])
        with col_prev:
            st.image(uploaded_img, width=120)
        with col_act:
            if st.button("🔍 Identificar imagen adjunta", key="btn_identificar_img"):
                ejemplo_elegido = "¿Qué lugar o placa es este? ¿Lo puedo agregar a mi itinerario?"

    if not st.session_state.messages:
        st.info(
            "👋 ¡Hola! Pregúntame sobre horarios, precios, museos, iglesias, sube una foto de una placa patrimonial o pídeme que arme tu recorrido.",
        )

    for idx, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("has_map") and MAPA_HTML_PATH.exists():
                with st.expander("🗺️ Ver mapa de la ruta generada", expanded=(idx == len(st.session_state.messages) - 1)):
                    _render_mapa_html(height=460, key_suffix=f"chat_{idx}")

    prompt = st.chat_input("Ej: Estoy en la Plaza Grande, es miércoles 10:00 y tengo 4 horas...")
    texto_a_enviar = prompt or ejemplo_elegido
    if texto_a_enviar:
        _enviar_turno_chat(texto_a_enviar, uploaded_img, api_ok)
        st.rerun()


def render_planner_tab() -> None:
    st.subheader("Planificador de Rutas y Mapa Interactivo")
    st.caption("Elige tu punto de salida, horario y lugares favoritos para ver el itinerario y el recorrido real por las calles.")

    with st.form("form_planificador"):
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            inicio_key = st.selectbox("¿Desde dónde sales?", list(PUNTOS_INICIO.keys()))
        with col2:
            dia_semana = st.selectbox(
                "Día de visita",
                ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"],
                index=2,
            )
        with col3:
            hora_inicio = st.text_input("Hora de salida (HH:MM)", value="10:00")
        with col4:
            minutos_disp = st.number_input("Tiempo libre (min)", min_value=60, max_value=600, value=240, step=30)

        col_a, col_b = st.columns([2.3, 1])
        with col_a:
            nombres_cand = [c["nombre"] for c in CANDIDATOS_BASE]
            seleccionados = st.multiselect(
                "¿Qué lugares te gustaría incluir?",
                options=nombres_cand,
                default=nombres_cand[:5],
                placeholder="Elige uno o más atractivos...",
            )
        with col_b:
            estrategia = st.radio(
                "Modo de cálculo",
                ["exacta", "voraz"],
                horizontal=True,
                help="**exacta** busca el mejor orden posible; **voraz** prioriza el siguiente lugar más cercano/interesante.",
            )

        submitted = st.form_submit_button("🗺️ Calcular ruta óptima", type="primary", use_container_width=True)

    if submitted:
        candidatos = [c for c in CANDIDATOS_BASE if c["nombre"] in seleccionados]
        if not candidatos:
            st.warning("Selecciona al menos un atractivo para calcular la ruta.")
        else:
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
            st.session_state["ultimo_plan_manual"] = resultado

    col_it, col_map = st.columns([1.15, 1.25], gap="large")

    with col_it:
        st.markdown("#### 📋 Tu itinerario")
        resultado = st.session_state.get("ultimo_plan_manual")
        if not resultado:
            st.info("Configura tus preferencias arriba y pulsa **Calcular ruta óptima** para ver el detalle aquí.")
        else:
            itinerario = resultado.get("itinerario", [])
            if not itinerario:
                st.warning("No se pudo armar un itinerario con el tiempo y horarios seleccionados. Prueba ampliar el tiempo o cambiar el día.")
            else:
                m1, m2, m3 = st.columns(3)
                m1.metric("Paradas", len(itinerario))
                m2.metric("Tiempo total", _formatear_duracion(resultado.get("minutos_usados", 0)))
                m3.metric("Costo total", f"${resultado.get('costo_total_usd', 0.0):.2f}")

                df_it = _formatear_tabla_itinerario(itinerario)
                st.dataframe(df_it, use_container_width=True, hide_index=True)

                descartados = resultado.get("descartados", [])
                if descartados:
                    with st.expander(f"Lugares fuera del recorrido ({len(descartados)})"):
                        df_desc = pd.DataFrame(descartados).rename(
                            columns={"nombre": "Lugar", "interes": "Interés", "motivo": "Motivo"}
                        )
                        st.dataframe(df_desc, use_container_width=True, hide_index=True)

    with col_map:
        st.markdown("#### 🗺️ Mapa del recorrido")
        _render_mapa_html(height=520, key_suffix="planner")


def render_reservas_tab() -> None:
    col_t, col_b = st.columns([3, 1])
    with col_t:
        st.subheader("Reservas registradas")
    with col_b:
        if st.button("🔄 Actualizar reservas", use_container_width=True, key="btn_refresh_reservas"):
            st.rerun()

    df_res = _leer_reservas_df()
    if df_res.empty:
        st.info("Aún no hay reservas guardadas. Pídele al asistente registrar una reserva cuando tengas tu itinerario listo.")
        return

    st.dataframe(df_res, use_container_width=True, hide_index=True)
    with st.expander("Ver detalle completo en texto"):
        st.code(RESERVAS_PATH.read_text(encoding="utf-8"), language="text")


def main() -> None:
    api_ok = render_sidebar()
    tab_chat, tab_plan, tab_reservas = st.tabs([
        "💬 Asistente Conversacional",
        "🗺️ Planificador y Mapa",
        "📒 Reservas",
    ])

    with tab_chat:
        render_chat_tab(api_ok)

    with tab_plan:
        render_planner_tab()

    with tab_reservas:
        render_reservas_tab()


if __name__ == "__main__":
    main()
