# 🏛️ Ruta Patrimonial Quito — Guía Turístico con Agentes LangChain + Gemini

Link video: https://www.youtube.com/watch?v=Fck2zrXiWIQ&feature=youtu.be

Proyecto desplegado: https://ruta-patrimonial-quito.streamlit.app/

Asistente conversacional para **Ruta Patrimonial Quito** que recomienda atractivos turísticos del Centro Histórico según los gustos del visitante, planifica itinerarios a pie respetando horarios y reglas operativas, identifica placas patrimoniales mediante visión multimodal y registra reservas.

## 📦 Instalación

1. Clonar o abrir la carpeta `Equipo_4_Ruta_Patrimonial/`.
2. Crear un archivo `.env` en la raíz con tu clave de Gemini:
   ```env
   GOOGLE_API_KEY=tu_api_key_aqui
   ```
3. Instalar dependencias:
   ```bash
   pip install -r requirements.txt
   ```
4. Indexar las colecciones en `./chroma_db` **una sola vez** desde la terminal (tarda ~4 minutos por las pausas de 65s entre lotes de 25 documentos para respetar el límite de 100 RPM del Free Tier):
   ```bash
   python indexar_chroma.py
   ```
5. Ejecutar `Proyecto.ipynb` completo de principio a fin (cargará `normativa` y `lugares` desde `./chroma_db` en 1 segundo).
6. Para iniciar la interfaz web en Streamlit:
   ```bash
   streamlit run app.py
   ```
   En despliegue (por ejemplo, Streamlit Community Cloud), configura `GOOGLE_API_KEY` en los _Secrets_ de la plataforma (usando `.env.example` como referencia).

## 🏗️ Arquitectura del Sistema

```text
+-------------------------------------------------------------------+
|                        USUARIO (thread_id)                        |
+---------------------------------+---------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|           ORQUESTADOR (create_agent + InMemorySaver)              |
|               Modelo: gemini-3.1-flash-lite (temp=0)              |
+--+------------+----------------+-----------------+-------------+--+
   |            |                |                 |             |
   v            v                v                 v             v
[Normativa]  [Lugares]        [Rutas]         [Visión]      [Reserva]
Chroma RAG   Chroma RAG    OSMnx + Dijkstra  Gemini 3.1   Validación
(18 secc.)   (117 fichas)  Orientación +     Multimodal   Sección 9 ->
                           Folium (.html)    (placa.png)  reserva.txt
```

## 🗺️ Algoritmos de Rutas (`src/rutas.py`)

El problema se modela como un **Orienteering Problem** sobre el grafo peatonal `datos_mapa/grafo_centro_historico_walk.graphml` (8,362 nodos):

- **Matriz de tiempos:** `ox.distance.nearest_nodes` + Dijkstra (`nx.single_source_dijkstra_path_length`) a 3.5 km/h.
- **Estrategia 1 — Heurística Voraz:** Selecciona iterativamente el atractivo factible con mayor razón `interés / (caminata + visita)`. Rápida ($O(n^2)$), útil como línea base.
- **Estrategia 2 — Búsqueda Exacta (acotada):** Evalúa permutaciones sobre los mejores 8 candidatos para maximizar el interés total cumpliendo:
  - Horarios de apertura/cierre por día (ej. cierres de lunes).
  - Pausa de almuerzo de 45 min entre 13:00 y 14:30.
  - Máximo 2 museos grandes seguidos.
  - Descarte ordenado por menor interés si no alcanza el tiempo.
- **Visualización:** Genera `mapa_ruta.html` con `folium` (`PolyLine` sobre el camino más corto y marcadores numerados).

## 🧠 Decisiones de Chunking y `top_k`

- **Chunking estructural:** En `01_Guia_Operativa...` y `02_Recomendaciones...` cada sección numerada es 1 chunk (18 en total) para citar documento y sección con precisión. En `fichas_atractivos_turisticos.txt` cada ficha es 1 chunk (117 en total), separando texto semántico (Nombre + Descripción) de metadata (lat/lon, horario, mascotas).
- **Elección de `top_k`:** Se usa `k=3` en normativa (suficiente para reglas puntuales sin diluir el prompt) y `k=5` en lugares (permite ofrecer alternativas y detectar ambigüedad cuando la diferencia de similitud coseno entre los 2 primeros es `< 0.05`).

## ⚠️ Limitaciones

- La búsqueda exacta acotada limita las permutaciones a los mejores 8 candidatos para mantener tiempos de respuesta interactivos.
- El cálculo de caminata usa velocidad plana estándar (3.5 km/h) sobre la longitud de aristas OSMnx; la subida a El Panecillo requiere taxi según la sección 7 de la Guía Operativa.
- El Free Tier de `gemini-embedding-2-preview` tiene un límite de 100 RPM, mitigado mediante persistencia en `./chroma_db` e inserción por lotes.
