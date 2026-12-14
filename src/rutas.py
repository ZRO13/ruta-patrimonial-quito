"""
Módulo de cálculo de rutas peatonales en el Centro Histórico de Quito.
Implementa grafo OSMnx, matriz de tiempos con Dijkstra, algoritmo de Orientación
(heurística voraz vs búsqueda exacta) con reglas operativas y visualización en Folium.
"""

from __future__ import annotations

import itertools
import re
from pathlib import Path
from typing import Any

import folium
import networkx as nx
import osmnx as ox

VELOCIDAD_PLANA_M_MIN = 3500 / 60.0  # 3.5 km/h -> 58.33 m/min
DIAS_SEMANA = {
    "lunes": 0,
    "martes": 1,
    "miercoles": 2,
    "miércoles": 2,
    "jueves": 3,
    "viernes": 4,
    "sabado": 5,
    "sábado": 5,
    "domingo": 6,
}

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_GRAPHML_PATH = BASE_DIR / "datos_mapa" / "grafo_centro_historico_walk.graphml"
DEFAULT_MAPA_HTML = BASE_DIR / "mapa_ruta.html"
_GRAFO_CACHE: nx.MultiDiGraph | None = None


def cargar_grafo(ruta_graphml: str | Path = DEFAULT_GRAPHML_PATH) -> nx.MultiDiGraph:
    """Carga el grafo peatonal desde GraphML (con caché en memoria)."""
    global _GRAFO_CACHE
    if _GRAFO_CACHE is None:
        _GRAFO_CACHE = ox.load_graphml(str(ruta_graphml))
    return _GRAFO_CACHE


def hora_a_min(hora_str: str) -> int:
    """Convierte 'HH:MM' a minutos desde medianoche."""
    h, m = map(int, hora_str.strip().split(":"))
    return h * 60 + m


def min_a_hora(minutos: int) -> str:
    """Convierte minutos desde medianoche a 'HH:MM'."""
    h, m = divmod(int(round(minutos)), 60)
    return f"{h:02d}:{m:02d}"


def esta_abierto(horario: str, dia_semana: str, min_llegada: int) -> bool:
    """
    Evalúa si un lugar está abierto en `dia_semana` a `min_llegada`.
    Soporta formatos comunes de las fichas ('Martes a Sábado 09:00 a 17:00',
    'Abierta todos los días', 'Lunes a Domingo 08:00 a 18:00', etc.).
    """
    if not horario or horario.lower() in {"no indica", "siempre abierto", "24 horas"}:
        return True

    txt = horario.lower().replace("á", "a").replace("é", "e").replace("í", "i").replace("ó", "o").replace("ú", "u")
    dia_idx = DIAS_SEMANA.get(dia_semana.lower(), -1)

    if "cerrado" in txt and dia_semana.lower() in txt:
        return False

    # Verificar rango de días si existe "X a Y"
    m_dias = re.search(r"(lunes|martes|miercoles|jueves|viernes|sabado|domingo)\s+a\s+(lunes|martes|miercoles|jueves|viernes|sabado|domingo)", txt)
    if m_dias and dia_idx != -1:
        d_ini = DIAS_SEMANA[m_dias.group(1)]
        d_fin = DIAS_SEMANA[m_dias.group(2)]
        if d_ini <= d_fin:
            if not (d_ini <= dia_idx <= d_fin):
                return False
        else:
            if not (dia_idx >= d_ini or dia_idx <= d_fin):
                return False

    # Verificar rango horario "HH:MM a HH:MM"
    m_horas = re.search(r"(\d{1,2}:\d{2})\s*(?:a|-)\s*(\d{1,2}:\d{2})", txt)
    if m_horas:
        h_ini = hora_a_min(m_horas.group(1))
        h_fin = hora_a_min(m_horas.group(2))
        return h_ini <= min_llegada < h_fin

    return True


def es_museo_grande(lugar: dict[str, Any]) -> bool:
    """Determina si un lugar cuenta como museo grande (duración >= 70 min o nombre clave)."""
    nombre = lugar.get("nombre", "").lower()
    if lugar.get("duracion_min", 0) >= 70:
        return True
    claves = ("museo de la ciudad", "centro cultural metropolitano", "mena caamaño", "alabado", "yaku")
    return any(c in nombre for c in claves)


def calcular_matriz_tiempos(
    G: nx.MultiDiGraph,
    puntos: list[dict[str, Any]],
) -> tuple[list[int], dict[tuple[int, int], float]]:
    """
    Mapea cada punto {lat, lon} al nodo más cercano y calcula tiempos de caminata (min)
    entre pares usando Dijkstra.
    """
    nodos = [ox.distance.nearest_nodes(G, p["lon"], p["lat"]) for p in puntos]
    tiempos: dict[tuple[int, int], float] = {}
    for i, u in enumerate(nodos):
        longitudes = nx.single_source_dijkstra_path_length(G, u, weight="length")
        for j, v in enumerate(nodos):
            if i == j:
                tiempos[(i, j)] = 0.0
            else:
                dist_m = longitudes.get(v, 1500.0)
                tiempos[(i, j)] = max(1.0, dist_m / VELOCIDAD_PLANA_M_MIN)
    return nodos, tiempos


def _simular_secuencia(
    orden_indices: list[int],
    candidatos: list[dict[str, Any]],
    tiempos: dict[tuple[int, int], float],
    min_inicio: int,
    minutos_disponibles: int,
    dia_semana: str,
) -> tuple[bool, list[dict[str, Any]], float, int]:
    """
    Simula una secuencia de visitas (índices en `candidatos`, donde 0 en `tiempos` es el punto de inicio
    y candidato k corresponde al índice k+1 en `tiempos`).
    Aplica: horarios, pausa de almuerzo (13:00-14:30, 45 min) y máx 2 museos grandes seguidos.
    """
    actual_idx = 0  # punto de inicio en matriz de tiempos
    t_actual = float(min_inicio)
    t_limite = float(min_inicio + minutos_disponibles)
    almuerzo_hecho = False
    museos_seguidos = 0
    itinerario: list[dict[str, Any]] = []
    interes_total = 0.0

    for c_idx in orden_indices:
        lugar = candidatos[c_idx]
        matriz_idx = c_idx + 1

        if es_museo_grande(lugar):
            museos_seguidos += 1
            if museos_seguidos > 2:
                return False, [], 0.0, 0
        else:
            museos_seguidos = 0

        t_camino = tiempos[(actual_idx, matriz_idx)]
        t_llegada = t_actual + t_camino

        # Pausa de almuerzo obligatoria si cruza la franja 13:00 (780) - 14:30 (870)
        if not almuerzo_hecho and 780 <= t_llegada <= 870 and t_limite >= 825:
            t_llegada += 45.0
            almuerzo_hecho = True

        if not esta_abierto(lugar.get("horario", ""), dia_semana, int(t_llegada)):
            return False, [], 0.0, 0

        duracion = float(lugar.get("duracion_min", 30))
        t_salida = t_llegada + duracion
        if t_salida > t_limite:
            return False, [], 0.0, 0

        itinerario.append({
            "nombre": lugar["nombre"],
            "lat": lugar["lat"],
            "lon": lugar["lon"],
            "interes": float(lugar.get("interes", 0.5)),
            "duracion_min": int(duracion),
            "costo_usd": float(lugar.get("costo_usd", 0.0)),
            "llegada": min_a_hora(int(round(t_llegada))),
            "salida": min_a_hora(int(round(t_salida))),
            "caminata_min": round(t_camino, 1),
        })
        interes_total += float(lugar.get("interes", 0.5))
        t_actual = t_salida
        actual_idx = matriz_idx

    return True, itinerario, round(interes_total, 4), int(round(t_actual - min_inicio))


def orientacion_voraz(
    candidatos: list[dict[str, Any]],
    tiempos: dict[tuple[int, int], float],
    min_inicio: int,
    minutos_disponibles: int,
    dia_semana: str,
) -> dict[str, Any]:
    """Estrategia 1 (Heurística Voraz): selecciona en cada paso el lugar con mayor interés/minuto."""
    restantes = set(range(len(candidatos)))
    elegidos: list[int] = []
    actual_idx = 0
    t_actual = float(min_inicio)
    t_limite = float(min_inicio + minutos_disponibles)
    almuerzo_hecho = False
    museos_seguidos = 0

    while restantes:
        mejor_c = None
        mejor_ratio = -1.0
        for c_idx in restantes:
            lugar = candidatos[c_idx]
            if es_museo_grande(lugar) and museos_seguidos >= 2:
                continue
            t_cam = tiempos[(actual_idx, c_idx + 1)]
            t_lleg = t_actual + t_cam
            if not almuerzo_hecho and 780 <= t_lleg <= 870 and t_limite >= 825:
                t_lleg += 45.0
            if not esta_abierto(lugar.get("horario", ""), dia_semana, int(t_lleg)):
                continue
            dur = float(lugar.get("duracion_min", 30))
            if t_lleg + dur > t_limite:
                continue
            ratio = float(lugar.get("interes", 0.5)) / max(1.0, t_cam + dur)
            if ratio > mejor_ratio:
                mejor_ratio = ratio
                mejor_c = c_idx

        if mejor_c is None:
            break
        elegidos.append(mejor_c)
        restantes.remove(mejor_c)
        lugar = candidatos[mejor_c]
        museos_seguidos = museos_seguidos + 1 if es_museo_grande(lugar) else 0
        t_lleg = t_actual + tiempos[(actual_idx, mejor_c + 1)]
        if not almuerzo_hecho and 780 <= t_lleg <= 870 and t_limite >= 825:
            t_lleg += 45.0
            almuerzo_hecho = True
        t_actual = t_lleg + float(lugar.get("duracion_min", 30))
        actual_idx = mejor_c + 1

    ok, itin, interes, usados = _simular_secuencia(
        elegidos, candidatos, tiempos, min_inicio, minutos_disponibles, dia_semana
    )
    return {"estrategia": "voraz", "itinerario": itin if ok else [], "interes_total": interes, "minutos_usados": usados}


def orientacion_exacta(
    candidatos: list[dict[str, Any]],
    tiempos: dict[tuple[int, int], float],
    min_inicio: int,
    minutos_disponibles: int,
    dia_semana: str,
    max_candidatos: int = 8,
) -> dict[str, Any]:
    """Estrategia 2 (Exacta / Fuerza Bruta acotada): evalúa permutaciones sobre los top candidatos."""
    top_indices = sorted(range(len(candidatos)), key=lambda i: candidatos[i].get("interes", 0), reverse=True)[:max_candidatos]
    mejor = {"estrategia": "exacta", "itinerario": [], "interes_total": 0.0, "minutos_usados": 0}

    for r in range(1, min(len(top_indices), 6) + 1):
        for perm in itertools.permutations(top_indices, r):
            ok, itin, interes, usados = _simular_secuencia(
                list(perm), candidatos, tiempos, min_inicio, minutos_disponibles, dia_semana
            )
            if ok and interes > mejor["interes_total"]:
                mejor = {
                    "estrategia": "exacta",
                    "itinerario": itin,
                    "interes_total": interes,
                    "minutos_usados": usados,
                }
    return mejor


def generar_mapa_folium(
    G: nx.MultiDiGraph,
    inicio: dict[str, Any],
    itinerario: list[dict[str, Any]],
    salida_html: str | Path = DEFAULT_MAPA_HTML,
) -> str:
    """Genera `mapa_ruta.html` con OpenStreetMap, recorrido por tramos, marcadores numerados y zoom con margen."""
    mapa = folium.Map(location=[inicio["lat"], inicio["lon"]], zoom_start=16, tiles="OpenStreetMap")
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles &copy; Esri",
        name="Esri Street",
        max_zoom=19,
        show=False,
    ).add_to(mapa)

    folium.Marker(
        [inicio["lat"], inicio["lon"]],
        popup=f"<b>Inicio:</b> {inicio.get('nombre', 'Punto de partida')}",
        tooltip=f"Inicio: {inicio.get('nombre', 'Punto de partida')}",
        icon=folium.Icon(color="green", icon="play"),
    ).add_to(mapa)

    puntos = [inicio] + itinerario
    for i in range(len(puntos) - 1):
        u = ox.distance.nearest_nodes(G, puntos[i]["lon"], puntos[i]["lat"])
        v = ox.distance.nearest_nodes(G, puntos[i + 1]["lon"], puntos[i + 1]["lat"])
        try:
            camino = nx.shortest_path(G, u, v, weight="length")
            coords = [(G.nodes[n]["y"], G.nodes[n]["x"]) for n in camino]
            folium.PolyLine(coords, color="#2980b9", weight=5, opacity=0.85).add_to(mapa)
        except nx.NetworkXNoPath:
            folium.PolyLine(
                [(puntos[i]["lat"], puntos[i]["lon"]), (puntos[i + 1]["lat"], puntos[i + 1]["lon"])],
                color="gray",
                weight=3,
                dash_array="6",
            ).add_to(mapa)

    for idx, parada in enumerate(itinerario, start=1):
        popup_html = (
            f"<b>{idx}. {parada['nombre']}</b><br>"
            f"Llegada: {parada['llegada']} | Salida: {parada['salida']}<br>"
            f"Caminata: {parada.get('caminata_min', 0)} min | Entrada: ${parada.get('costo_usd', 0):.2f}"
        )
        icono_numerado = folium.DivIcon(
            html=(
                '<div style="background:#c0392b;color:white;border-radius:50%;width:26px;height:26px;'
                'text-align:center;line-height:22px;font-weight:bold;border:2px solid white;'
                f'box-shadow:0 1px 4px rgba(0,0,0,0.4);">{idx}</div>'
            )
        )
        folium.Marker(
            [parada["lat"], parada["lon"]],
            popup=folium.Popup(popup_html, max_width=260),
            tooltip=f"{idx}. {parada['nombre']} ({parada['llegada']})",
            icon=icono_numerado,
        ).add_to(mapa)

    folium.LayerControl(collapsed=True).add_to(mapa)

    lats = [p["lat"] for p in puntos]
    lons = [p["lon"] for p in puntos]
    if lats and lons:
        mapa.fit_bounds([[min(lats), min(lons)], [max(lats), max(lons)]], padding=(35, 35))

    mapa.save(str(salida_html))
    return str(salida_html)


def planificar_ruta_completa(
    inicio: dict[str, Any],
    candidatos: list[dict[str, Any]],
    hora_inicio: str,
    minutos_disponibles: int,
    dia_semana: str,
    estrategia: str = "exacta",
    generar_mapa: bool = True,
) -> dict[str, Any]:
    """Orquesta carga de grafo, matriz de tiempos, algoritmo de orientación y mapa Folium."""
    G = cargar_grafo()
    puntos = [inicio] + candidatos
    _, tiempos = calcular_matriz_tiempos(G, puntos)
    min_ini = hora_a_min(hora_inicio)

    if estrategia == "voraz":
        res = orientacion_voraz(candidatos, tiempos, min_ini, minutos_disponibles, dia_semana)
    else:
        res = orientacion_exacta(candidatos, tiempos, min_ini, minutos_disponibles, dia_semana)

    incluidos = {p["nombre"] for p in res["itinerario"]}
    descartados = sorted(
        [c for c in candidatos if c["nombre"] not in incluidos],
        key=lambda x: x.get("interes", 0.0),
    )
    res["descartados"] = [
        {"nombre": d["nombre"], "interes": d.get("interes", 0.0), "motivo": "Tiempo insuficiente o horario cerrado"}
        for d in descartados
    ]
    res["costo_total_usd"] = round(sum(p.get("costo_usd", 0.0) for p in res["itinerario"]), 2)

    if generar_mapa and res["itinerario"]:
        res["mapa_html"] = generar_mapa_folium(G, inicio, res["itinerario"])

    return res
