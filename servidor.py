import os
import json
import time
import sqlite3
import httpx
import re
from datetime import datetime
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import StreamingResponse, HTMLResponse
from pydantic import BaseModel
from typing import List, Dict, Any, Optional

# --- Configuración ---
app = FastAPI()
OLLAMA_URL = "http://127.0.0.1:11434"
DIR_SESIONES = "sesiones_guardadas"
DIR_PROMPTS = "prompts"
DB_FILE = "experimentos.db"

os.makedirs(DIR_SESIONES, exist_ok=True)
os.makedirs(DIR_PROMPTS, exist_ok=True)

if not os.listdir(DIR_PROMPTS):
    with open(os.path.join(DIR_PROMPTS, "experto_ciber.txt"), "w", encoding="utf-8") as f:
        f.write("Eres un experto senior en ciberseguridad. Respondes con precisión técnica, sin saludos y directo al punto.")

# --- Base de Datos ---
def init_db():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS sesiones (
                    id_sesion TEXT PRIMARY KEY,
                    titulo_ia TEXT,
                    subtitulo_humano TEXT,
                    reacciones TEXT,
                    fecha TEXT,
                    duracion_total_s REAL DEFAULT 0
                )''')
    c.execute('''CREATE TABLE IF NOT EXISTS interacciones (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    id_sesion TEXT,
                    turno INTEGER,
                    modelo TEXT,
                    prompt_usuario TEXT,
                    respuesta_modelo TEXT,
                    tiempo_escritura_s REAL DEFAULT 0,
                    tiempo_inferencia_s REAL DEFAULT 0,
                    tps REAL DEFAULT 0,
                    prompt_tokens INTEGER DEFAULT 0,
                    output_tokens INTEGER DEFAULT 0,
                    FOREIGN KEY(id_sesion) REFERENCES sesiones(id_sesion)
                )''')
    # Migración: agregar columnas si la DB existía antes
    for col, definition in [
        ("duracion_total_s", "REAL DEFAULT 0"),
        ("tiempo_escritura_s", "REAL DEFAULT 0"),
        ("prompt_tokens", "INTEGER DEFAULT 0"),
        ("output_tokens", "INTEGER DEFAULT 0"),
    ]:
        try:
            if "duracion_total_s" in col:
                c.execute(f"ALTER TABLE sesiones ADD COLUMN {col} {definition}")
            else:
                c.execute(f"ALTER TABLE interacciones ADD COLUMN {col} {definition}")
        except Exception:
            pass
    conn.commit()
    conn.close()

init_db()

# --- Modelos Pydantic ---
class InferenciaPayload(BaseModel):
    modelo: str
    system_prompt: str
    origen_prompt: str
    mensajes_historial: List[Dict[str, str]]
    prompt_actual: str
    temperatura: float
    top_p: float
    top_k: int
    max_tokens: int
    timeout_s: int = 120
    tiempo_escritura_s: float = 0.0

class IniciarSesionPayload(BaseModel):
    id_sesion: str
    modelo: str
    system_prompt: str
    parametros: Dict[str, Any]

class GuardarTurnoPayload(BaseModel):
    id_sesion: str
    turno: int
    modelo: str
    prompt_usuario: str
    respuesta_modelo: str
    tiempo_escritura_s: float
    tiempo_inferencia_s: float
    tps: float
    prompt_tokens: int
    output_tokens: int

class FinalizarPayload(BaseModel):
    id_sesion: str
    subtitulo_humano: str
    reacciones_viscerales: str
    historial_completo: List[Dict[str, Any]]
    parametros_finales: Dict[str, Any]
    metadatos_modelo: Dict[str, Any]
    duracion_total_s: float = 0.0

class EliminarTurnosPayload(BaseModel):
    id_sesion: str
    turnos: List[int]

# --- Utilidades ---
def safe_prompt_path(nombre: str) -> str:
    """Previene path traversal. Lanza HTTPException si el archivo no está en DIR_PROMPTS."""
    nombre_limpio = os.path.basename(nombre)
    ruta = os.path.realpath(os.path.join(DIR_PROMPTS, nombre_limpio))
    base = os.path.realpath(DIR_PROMPTS)
    if not ruta.startswith(base + os.sep):
        raise HTTPException(status_code=400, detail="Nombre de archivo inválido")
    return ruta

def extraer_metadatos_modelo(model_id: str) -> Dict[str, str]:
    meta = {"cuantizacion": "—", "tamano": "—", "familia": "—"}
    q_match = re.search(r'(q\d[_a-z0-9]*)', model_id, re.IGNORECASE)
    if q_match:
        meta["cuantizacion"] = q_match.group(1).upper()
    b_match = re.search(r'(\d+(?:\.\d+)?b)', model_id, re.IGNORECASE)
    if b_match:
        meta["tamano"] = b_match.group(1).lower()
    familia = model_id.split(":")[0].split("/")[-1]
    meta["familia"] = familia
    return meta

# --- Rutas ---
@app.get("/", response_class=HTMLResponse)
async def index():
    ruta = os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html")
    with open(ruta, "r", encoding="utf-8") as f:
        return f.read()

@app.get("/api/modelos")
async def get_modelos():
    async with httpx.AsyncClient(timeout=5) as client:
        try:
            resp = await client.get(f"{OLLAMA_URL}/api/tags")
            data = resp.json()
            modelos = []
            for m in data.get("models", []):
                mid = m.get("name", "")
                details = m.get("details", {})
                meta = {
                    "cuantizacion": details.get("quantization_level", extraer_metadatos_modelo(mid)["cuantizacion"]),
                    "tamano": details.get("parameter_size", extraer_metadatos_modelo(mid)["tamano"]),
                    "familia": details.get("family", extraer_metadatos_modelo(mid)["familia"]),
                    "contexto_max": m.get("context_length", 4096),
                    "size_gb": round(m.get("size", 0) / 1e9, 1),
                }
                modelos.append({"id": mid, "metadatos": meta})
            return {"data": modelos}
        except Exception as e:
            return {"data": [], "error": str(e)}

@app.get("/api/prompts")
async def listar_prompts():
    archivos = [f for f in sorted(os.listdir(DIR_PROMPTS)) if f.endswith(".txt")]
    return {"prompts": archivos}

@app.get("/api/prompts/{nombre}")
async def cargar_prompt(nombre: str):
    ruta = safe_prompt_path(nombre)
    if not os.path.isfile(ruta):
        raise HTTPException(status_code=404, detail="Archivo no encontrado")
    with open(ruta, "r", encoding="utf-8") as f:
        return {"contenido": f.read()}

@app.post("/api/sesiones/iniciar")
async def iniciar_sesion(payload: IniciarSesionPayload):
    """Crea el registro de sesión en DB al cargar la página."""
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("INSERT OR IGNORE INTO sesiones (id_sesion, titulo_ia, subtitulo_humano, reacciones, fecha, duracion_total_s) VALUES (?, ?, ?, ?, ?, ?)",
              (payload.id_sesion, f"Sesión {payload.modelo}", "", "", datetime.now().isoformat(), 0))
    conn.commit()
    conn.close()

    # JSON vacío como placeholder
    ruta_json = os.path.join(DIR_SESIONES, f"{payload.id_sesion}.json")
    sesion_data = {
        "id_sesion": payload.id_sesion,
        "fecha": datetime.now().isoformat(),
        "titulo_ia": f"Sesión {payload.modelo}",
        "modelo_activo": {"id": payload.modelo},
        "parametros_iniciales": payload.parametros,
        "system_prompt": payload.system_prompt,
        "interacciones": []
    }
    with open(ruta_json, "w", encoding="utf-8") as f:
        json.dump(sesion_data, f, indent=4, ensure_ascii=False)

    return {"status": "ok"}

@app.post("/api/sesiones/turno")
async def guardar_turno(payload: GuardarTurnoPayload):
    """Persiste cada turno inmediatamente después de completarse."""
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("""INSERT INTO interacciones 
                 (id_sesion, turno, modelo, prompt_usuario, respuesta_modelo, 
                  tiempo_escritura_s, tiempo_inferencia_s, tps, prompt_tokens, output_tokens)
                 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
              (payload.id_sesion, payload.turno, payload.modelo, payload.prompt_usuario,
               payload.respuesta_modelo, payload.tiempo_escritura_s, payload.tiempo_inferencia_s,
               payload.tps, payload.prompt_tokens, payload.output_tokens))
    conn.commit()

    # Actualizar duracion acumulada
    c.execute("SELECT SUM(tiempo_escritura_s + tiempo_inferencia_s) FROM interacciones WHERE id_sesion = ?",
              (payload.id_sesion,))
    total = c.fetchone()[0] or 0
    c.execute("UPDATE sesiones SET duracion_total_s = ? WHERE id_sesion = ?", (total, payload.id_sesion))
    conn.commit()
    conn.close()

    # Actualizar JSON
    ruta_json = os.path.join(DIR_SESIONES, f"{payload.id_sesion}.json")
    if os.path.isfile(ruta_json):
        with open(ruta_json, "r", encoding="utf-8") as f:
            data = json.load(f)
        data["interacciones"].append({
            "turno": payload.turno,
            "role_user": payload.prompt_usuario,
            "role_assistant": payload.respuesta_modelo,
            "metricas": {
                "tiempo_escritura_s": payload.tiempo_escritura_s,
                "tiempo_inferencia_s": payload.tiempo_inferencia_s,
                "tps": payload.tps,
                "prompt_tokens": payload.prompt_tokens,
                "output_tokens": payload.output_tokens,
            }
        })
        with open(ruta_json, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4, ensure_ascii=False)

    return {"status": "ok"}

@app.delete("/api/sesiones/{id_sesion}/turnos")
async def eliminar_turnos(id_sesion: str, payload: EliminarTurnosPayload):
    """Elimina turnos específicos por índice."""
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    for turno in payload.turnos:
        c.execute("DELETE FROM interacciones WHERE id_sesion = ? AND turno = ?", (id_sesion, turno))
    conn.commit()
    conn.close()
    return {"status": "ok", "eliminados": len(payload.turnos)}

@app.post("/api/inferencia")
async def inferencia(payload: InferenciaPayload, request: Request):
    mensajes = [{"role": "system", "content": payload.system_prompt}]
    mensajes.extend(payload.mensajes_historial)
    mensajes.append({"role": "user", "content": payload.prompt_actual})

    ollama_payload = {
        "model": payload.modelo,
        "messages": mensajes,
        "stream": True,
        "options": {
            "temperature": payload.temperatura,
            "top_p": payload.top_p,
            "top_k": payload.top_k,
            "num_predict": payload.max_tokens,
        }
    }

    async def stream_generator():
        start_time = time.time()
        texto_completo = ""
        prompt_tokens = 0
        output_tokens = 0
        fase = "processing"  # processing | generating | done

        async with httpx.AsyncClient(timeout=payload.timeout_s) as client:
            try:
                async with client.stream("POST", f"{OLLAMA_URL}/api/chat", json=ollama_payload) as response:
                    async for line in response.aiter_lines():
                        if await request.is_disconnected():
                            break
                        if not line.strip():
                            continue
                        try:
                            data = json.loads(line)
                        except Exception:
                            continue

                        # Métricas de Ollama
                        if "prompt_eval_count" in data:
                            prompt_tokens = data["prompt_eval_count"]
                        if "eval_count" in data:
                            output_tokens = data["eval_count"]

                        token = data.get("message", {}).get("content", "")
                        done = data.get("done", False)

                        if token and fase == "processing":
                            fase = "generating"
                            # Señal de transición de fase
                            elapsed = round(time.time() - start_time, 2)
                            yield f"[FASE]||generating||{prompt_tokens}||{elapsed}\n"

                        if token:
                            texto_completo += token
                            elapsed = round(time.time() - start_time, 3)
                            tps_live = round(output_tokens / elapsed, 1) if elapsed > 0 else 0
                            # Enviar token + métricas en vivo
                            yield f"[TOKEN]||{token}||{output_tokens}||{tps_live}\n"

                        if done:
                            tiempo_total = round(time.time() - start_time, 2)
                            tps_final = round(output_tokens / tiempo_total, 2) if tiempo_total > 0 else 0
                            yield f"[DONE]||{tiempo_total}||{tps_final}||{prompt_tokens}||{output_tokens}\n"

            except httpx.TimeoutException:
                yield "[ERROR]||timeout\n"
            except Exception as e:
                yield f"[ERROR]||{str(e)}\n"

    return StreamingResponse(stream_generator(), media_type="text/plain")

@app.get("/api/sesiones")
async def listar_sesiones():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("""SELECT id_sesion, titulo_ia, subtitulo_humano, fecha, duracion_total_s 
                 FROM sesiones ORDER BY fecha DESC LIMIT 50""")
    rows = c.fetchall()
    conn.close()
    sesiones = []
    for r in rows:
        sesiones.append({
            "id_sesion": r[0],
            "titulo": r[1] or r[0],
            "subtitulo": r[2] or "",
            "fecha": r[3],
            "duracion_total_s": r[4] or 0
        })
    return {"sesiones": sesiones}

@app.get("/api/sesiones/{id_sesion}")
async def cargar_sesion(id_sesion: str):
    # Validación básica de id_sesion
    if not re.match(r'^[a-zA-Z0-9_\-]+$', id_sesion):
        raise HTTPException(status_code=400, detail="ID de sesión inválido")
    ruta = os.path.join(DIR_SESIONES, f"{id_sesion}.json")
    if not os.path.isfile(ruta):
        raise HTTPException(status_code=404, detail="Sesión no encontrada")
    with open(ruta, "r", encoding="utf-8") as f:
        return json.load(f)

@app.post("/api/sesiones/finalizar")
async def finalizar_sesion(payload: FinalizarPayload):
    # Título automático via Ollama
    titulo_ia = payload.parametros_finales.get("modelo", "Sesión")
    try:
        mensajes_resumen = [{"role": "system", "content": "Eres un titulador técnico de documentos. Responde SOLO con el título, máximo 5 palabras, sin comillas ni puntuación final."}]
        for m in payload.historial_completo:
            if m.get("role") in ("user", "assistant"):
                mensajes_resumen.append({"role": m["role"], "content": m.get("content", "")[:500]})
        mensajes_resumen.append({"role": "user", "content": "Dame un título técnico de esta conversación."})

        async with httpx.AsyncClient(timeout=15) as client:
            resp = await client.post(f"{OLLAMA_URL}/api/chat", json={
                "model": payload.parametros_finales.get("modelo", ""),
                "messages": mensajes_resumen,
                "stream": False,
                "options": {"temperature": 0.3, "num_predict": 20}
            })
            titulo_ia = resp.json().get("message", {}).get("content", titulo_ia).strip().strip('"')
    except Exception:
        pass

    fecha = datetime.now().isoformat()
    sesion_data = {
        "id_sesion": payload.id_sesion,
        "fecha": fecha,
        "titulo_ia": titulo_ia,
        "subtitulo_humano": payload.subtitulo_humano,
        "reacciones_viscerales": payload.reacciones_viscerales,
        "duracion_total_s": payload.duracion_total_s,
        "modelo_activo": {
            "id": payload.parametros_finales.get("modelo"),
            "metadata": payload.metadatos_modelo
        },
        "parametros_finales": payload.parametros_finales,
        "interacciones": payload.historial_completo
    }

    ruta_json = os.path.join(DIR_SESIONES, f"{payload.id_sesion}.json")
    with open(ruta_json, "w", encoding="utf-8") as f:
        json.dump(sesion_data, f, indent=4, ensure_ascii=False)

    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("INSERT OR REPLACE INTO sesiones VALUES (?, ?, ?, ?, ?, ?)",
              (payload.id_sesion, titulo_ia, payload.subtitulo_humano,
               payload.reacciones_viscerales, fecha, payload.duracion_total_s))
    conn.commit()
    conn.close()

    return {"status": "ok", "titulo_ia": titulo_ia}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)
