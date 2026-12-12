import os, re, time
from pathlib import Path
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()
if not os.getenv("GOOGLE_API_KEY"):
    raise ValueError("Falta GOOGLE_API_KEY en .env")

BASE = Path(".")
guia = (BASE / "base_conocimiento" / "01_Guia_Operativa_Visitas_Centro_Historico.txt").read_text(encoding="utf-8")
reco = (BASE / "base_conocimiento" / "02_Recomendaciones_al_Visitante.txt").read_text(encoding="utf-8")
fichas_txt = (BASE / "datos_mapa" / "fichas_atractivos_turisticos.txt").read_text(encoding="utf-8")

def chunkear_guia(texto, nombre_doc):
    cabeceras = list(re.finditer(r"^(\d+)\.\s+(.+)$", texto, flags=re.MULTILINE))
    docs = []
    for i, m in enumerate(cabeceras):
        ini = m.start()
        fin = cabeceras[i + 1].start() if i + 1 < len(cabeceras) else len(texto)
        cuerpo = texto[ini:fin].strip()
        docs.append(Document(
            page_content=f"[{nombre_doc} — sección {m.group(1)}]\n{cuerpo}",
            metadata={"documento": nombre_doc, "seccion": int(m.group(1)), "titulo": m.group(2).strip()},
        ))
    return docs

def parsear_fichas(texto):
    docs = []
    for bloque in re.split(r"\n---\s*\n", texto):
        if "ID:" not in bloque:
            continue
        ficha = {}
        for linea in bloque.strip().splitlines():
            if ":" in linea:
                k, v = linea.split(":", 1)
                ficha[k.strip()] = v.strip()
        docs.append(Document(
            page_content=f"{ficha['Nombre']}. {ficha['Descripción']}",
            metadata={
                "id": ficha["ID"],
                "nombre": ficha["Nombre"],
                "parroquia": ficha["Parroquia"],
                "horario": ficha.get("Horario", "No indica"),
                "mascotas": ficha.get("Admite mascotas", "No indica"),
                "lat": float(ficha["LATITUD"]),
                "lon": float(ficha["LONGITUD"]),
                "centro": ficha["Parroquia"] == "Centro Histórico",
            },
        ))
    return docs

def indexar_coleccion(nombre, docs, embeddings, persist_dir="./chroma_db", batch_size=25, sleep_sec=65):
    vs = Chroma(
        collection_name=nombre,
        embedding_function=embeddings,
        persist_directory=persist_dir,
        collection_metadata={"hnsw:space": "cosine"},
    )
    actual = vs._collection.count()
    if actual >= len(docs):
        print(f"Colección '{nombre}' ya completa ({actual}/{len(docs)}).")
        return vs

    for i in range(0, len(docs), batch_size):
        lote = docs[i : i + batch_size]
        vs.add_documents(lote)
        print(f"[{nombre}] Lote {i // batch_size + 1}: {vs._collection.count()}/{len(docs)} chunks")
        if i + batch_size < len(docs):
            print(f"Pausa de {sleep_sec}s por límite de 100 RPM...")
            time.sleep(sleep_sec)
    return vs

if __name__ == "__main__":
    print("Iniciando indexación en ./chroma_db...")
    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview")
    docs_normativa = chunkear_guia(guia, "Guía Operativa") + chunkear_guia(reco, "Recomendaciones")
    docs_lugares = parsear_fichas(fichas_txt)

    indexar_coleccion("normativa", docs_normativa, embeddings, batch_size=25, sleep_sec=65)
    indexar_coleccion("lugares", docs_lugares, embeddings, batch_size=25, sleep_sec=65)
    print("Listo: normativa y lugares indexados.")
