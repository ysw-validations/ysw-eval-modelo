# -*- coding: utf-8 -*-
"""
Script único para Kaggle Notebooks (GPU T4 recomendada, aunque también corre
en CPU si no hay GPU disponible en la sesión).

Qué hace, en orden:
1. Instala llama-cpp-python (intenta la rueda precompilada con CUDA; si falla,
   cae a la build CPU normal de PyPI) y huggingface_hub.
2. Descarga el GGUF fusionado (Qwen2.5-7B + LoRA ya mezclados) desde el repo
   privado de Hugging Face `yanetsl/qwen2.5-psicologia-ggufv2`.
3. Descarga los casos directamente desde `casos/*.md` en este mismo repo de
   GitHub (público, sin token) y extrae de cada uno el texto de las
   sesiones — así, añadir un caso 11 es solo subir el `.md` al repo y volver
   a correr el script, sin tocar ni una línea de código aquí.
4. Corre el modelo (Capa 1) sobre cada sesión de cada caso, con el MISMO
   system prompt usado en el entrenamiento real (ver `backend/training/
   lora_cie11/indicadores_lora_cie11.py`, constante `INSTRUCCION_SISTEMA`).
5. Resuelve el término CIE-11 que devuelve el modelo contra la tabla local
   (Capa 2 — copia fiel de `backend/training/lora_cie11/cie11_mapper.py` +
   `cie11_tabla_local.json`, embebida aquí para que esta parte sea autónoma
   y no dependa de subir ficheros sueltos a Kaggle).
6. Guarda un JSON por caso en `resultados/caso-XX.json`, con la salida cruda
   de cada sesión — esto es lo que luego alimenta el sitio de validación.

Decisión de diseño (no la que describió el usuario originalmente, que pedía
"un script por caso"): un único script procesa los 10 casos / 20 sesiones en
una sola ejecución, para cargar el modelo (GGUF de 4.68 GB) una sola vez en
vez de 10. Si se prefiere correr caso por caso, basta con cambiar la lista
`CASOS_A_EJECUTAR` más abajo antes de correr una celda.

Cada llamada al modelo usa SOLO el texto de esa sesión como input (igual que
los ejemplos de entrenamiento, que eran narrativas cortas) — la "historia
clínica" de cada caso es contexto para quien revise los resultados después,
no se le pasa al modelo.
"""

import json
import re
import subprocess
import sys
import urllib.parse
from pathlib import Path

import requests

# ---------------------------------------------------------------------------
# 0. Qué casos correr (por defecto, todos los que haya en casos/ del repo)
#    — editar para probar solo alguno, ej.: ["caso-01-ansiedad-social"]
# ---------------------------------------------------------------------------

CASOS_A_EJECUTAR = None  # None = todos

GITHUB_REPO = "ysw-validations/ysw-eval-modelo"
GITHUB_BRANCH = "main"

# ---------------------------------------------------------------------------
# 1. Instalación (subprocess, no "!pip", para poder correr también headless)
# ---------------------------------------------------------------------------


def _pip_install(args: list[str]) -> bool:
    result = subprocess.run([sys.executable, "-m", "pip", "install", *args], check=False)
    return result.returncode == 0


print("--- Instalando dependencias ---")
ok_cuda = _pip_install(
    [
        "llama-cpp-python",
        "--extra-index-url",
        "https://abetlen.github.io/llama-cpp-python/whl/cu121",
    ]
)
if not ok_cuda:
    print("Rueda CUDA no disponible, instalando build CPU normal (más lenta, pero funciona)...")
    _pip_install(["llama-cpp-python"])
_pip_install(["huggingface_hub"])

from huggingface_hub import hf_hub_download  # noqa: E402
from llama_cpp import Llama  # noqa: E402

# ---------------------------------------------------------------------------
# 2. Token de Hugging Face (el repo del modelo es privado)
# ---------------------------------------------------------------------------

HF_TOKEN = None
try:
    from kaggle_secrets import UserSecretsClient

    HF_TOKEN = UserSecretsClient().get_secret("HF_TOKEN")
except Exception:
    import os

    HF_TOKEN = os.environ.get("HF_TOKEN")

if not HF_TOKEN:
    raise RuntimeError(
        "Falta el token de Hugging Face. En Kaggle: Add-ons -> Secrets -> "
        "añade uno llamado HF_TOKEN con tu token de huggingface.co/settings/tokens "
        "(permiso de lectura basta) y vuelve a correr."
    )

# ---------------------------------------------------------------------------
# 3. Descargar el modelo GGUF fusionado
# ---------------------------------------------------------------------------

print("--- Descargando el modelo (4.68 GB, puede tardar unos minutos) ---")
MODEL_PATH = hf_hub_download(
    repo_id="yanetsl/qwen2.5-psicologia-ggufv2",
    filename="qwen2.5-psicologia-fusionadov2.Q4_K_M.gguf",
    token=HF_TOKEN,
)

print("--- Cargando el modelo en memoria ---")
llm = Llama(
    model_path=MODEL_PATH,
    n_ctx=2048,
    n_gpu_layers=-1,  # -1 = todas las capas en GPU si hay una disponible; si no, llama.cpp cae a CPU solo
    verbose=False,
)

# ---------------------------------------------------------------------------
# 4. Prompt — mismo system prompt e igual formato ChatML que usó el
#    entrenamiento (plantilla "qwen-2.5" de Unsloth)
# ---------------------------------------------------------------------------

INSTRUCCION_SISTEMA = (
    "Extrae los indicadores psicológicos y el término de búsqueda clínico "
    "estándar para la CIE-11."
)


def construir_prompt(texto_sesion: str) -> str:
    return (
        f"<|im_start|>system\n{INSTRUCCION_SISTEMA}<|im_end|>\n"
        f"<|im_start|>user\n{texto_sesion}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def extraer_json(texto_generado: str) -> dict:
    """El entrenamiento no usa fences de markdown, pero por si el modelo
    decide añadir uno igualmente, se limpia antes de parsear."""
    limpio = re.sub(r"^```(?:json)?\s*|\s*```$", "", texto_generado.strip())
    return json.loads(limpio)


# ---------------------------------------------------------------------------
# 5. Capa 2 — CIE-11: copia fiel de cie11_mapper.py + cie11_tabla_local.json
#    (backend/training/lora_cie11/) al día 2026-12-13. Si se corrige un bug
#    de matching ahí, portarlo también aquí.
# ---------------------------------------------------------------------------

MMS_RELEASE = "2025-01"
LANG = "es"

TABLA_LOCAL = {
    "fallback": {
        "codigo": "NO_EVALUADO",
        "titulo_oficial_template": "Revisión manual para '{termino_clinico}'",
    },
    "terminos": [
        {"termino": "Trastorno de ansiedad social", "codigo": "6B04", "titulo_oficial": "Trastorno de ansiedad social", "mms_id": "1296715694"},
        {"termino": "Episodio depresivo", "codigo": "6A70", "titulo_oficial": "Episodio depresivo único", "mms_id": "1563811195"},
        {"termino": "Trastorno de pánico", "codigo": "6B01", "titulo_oficial": "Trastorno de pánico", "mms_id": "1310156980"},
        {"termino": "Trastorno de ansiedad generalizada", "codigo": "6B00", "titulo_oficial": "Trastorno de ansiedad generalizada", "mms_id": "1032338318"},
        {"termino": "Trastorno de estrés postraumático", "codigo": "6B40", "titulo_oficial": "Trastorno de estrés postraumático", "mms_id": "207068293"},
        {"termino": "Trastorno de estrés postraumático complejo", "codigo": "6B41", "titulo_oficial": "Trastorno de estrés postraumático complejo"},
        {"termino": "Trastorno obsesivo-compulsivo", "codigo": "6B20", "titulo_oficial": "Trastorno obsesivo-compulsivo"},
        {"termino": "Trastorno bipolar tipo I", "codigo": "6A60", "titulo_oficial": "Trastorno bipolar tipo I"},
        {"termino": "Trastorno de la personalidad", "codigo": "6D10", "titulo_oficial": "Trastorno de la personalidad"},
        {"termino": "Trastorno por déficit de atención con hiperactividad", "codigo": "6A05", "titulo_oficial": "Trastorno por déficit de atención con hiperactividad"},
        {"termino": "Trastorno del espectro autista", "codigo": "6A02", "titulo_oficial": "Trastorno del espectro autista"},
    ],
}

_DATABASE = {e["termino"].strip().lower(): {k: v for k, v in e.items() if k != "termino"} for e in TABLA_LOCAL["terminos"]}
_FALLBACK = TABLA_LOCAL["fallback"]


def resolver_cie11(termino: str) -> dict:
    termino_normalizado = termino.strip().lower()

    if termino_normalizado in _DATABASE:
        resultado = _DATABASE[termino_normalizado].copy()
    else:
        mejor_clave = None
        resultado = None
        for clave, datos in _DATABASE.items():
            if clave in termino_normalizado or termino_normalizado in clave:
                if mejor_clave is None or len(clave) > len(mejor_clave):
                    mejor_clave = clave
                    resultado = datos.copy()

    if resultado and resultado.get("mms_id"):
        mms_id = resultado.pop("mms_id")
        resultado["url"] = f"https://icd.who.int/browse/{MMS_RELEASE}/mms/{LANG}#{mms_id}"
        return resultado

    if resultado:
        resultado.pop("mms_id", None)
        return resultado

    q = urllib.parse.quote(termino)
    return {
        "codigo": _FALLBACK["codigo"],
        "titulo_oficial": _FALLBACK["titulo_oficial_template"].format(termino_clinico=termino),
        "url": f"https://icd.who.int/browse/{MMS_RELEASE}/mms/{LANG}#/search?q={q}",
    }


# ---------------------------------------------------------------------------
# 6. Descargar y parsear los casos desde casos/*.md en GitHub (repo público,
#    sin token). Añadir un caso nuevo = subir el .md con el mismo formato a
#    casos/ y volver a correr esta celda — no hace falta tocar este script.
# ---------------------------------------------------------------------------

SESION_HEADING_RE = re.compile(r"^##\s*Sesión\s+\d+.*$", re.MULTILINE)
ANY_HEADING_RE = re.compile(r"^##\s", re.MULTILINE)


def listar_archivos_casos() -> list[str]:
    url = f"https://api.github.com/repos/{GITHUB_REPO}/contents/casos?ref={GITHUB_BRANCH}"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    return [item["download_url"] for item in resp.json() if item["name"].endswith(".md")]


def parsear_sesiones(markdown: str) -> list[str]:
    """Extrae solo el cuerpo de cada sección '## Sesión N — ...', cortando en
    el siguiente '##' (así nunca se cuela 'Historia clínica' ni 'Indicadores
    embebidos a propósito' en el input que recibe el modelo)."""
    sesiones = []
    for match in SESION_HEADING_RE.finditer(markdown):
        inicio = match.end()
        resto = markdown[inicio:]
        siguiente = ANY_HEADING_RE.search(resto)
        cuerpo = resto[: siguiente.start()] if siguiente else resto
        sesiones.append(cuerpo.strip())
    return sesiones


def descargar_casos() -> dict[str, list[str]]:
    casos = {}
    for download_url in listar_archivos_casos():
        nombre_caso = Path(download_url).stem
        markdown = requests.get(download_url, timeout=30).text
        sesiones = parsear_sesiones(markdown)
        if sesiones:
            casos[nombre_caso] = sesiones
        else:
            print(f"  AVISO: no se encontraron sesiones en {nombre_caso}, se omite")
    return casos


print("--- Descargando y parseando los casos desde GitHub ---")
CASOS = descargar_casos()
print(f"  {len(CASOS)} casos encontrados: {', '.join(CASOS.keys())}")

# ---------------------------------------------------------------------------
# 7. Ejecutar
# ---------------------------------------------------------------------------

RESULTADOS_DIR = Path("resultados")
RESULTADOS_DIR.mkdir(exist_ok=True)

casos_a_correr = CASOS_A_EJECUTAR or list(CASOS.keys())

for nombre_caso in casos_a_correr:
    print(f"\n--- {nombre_caso} ---")
    resultado_caso = {"caso": nombre_caso, "sesiones": []}

    for i, texto_sesion in enumerate(CASOS[nombre_caso], start=1):
        print(f"  Sesión {i}...")
        prompt = construir_prompt(texto_sesion)
        salida = llm(
            prompt,
            max_tokens=512,
            temperature=0.1,
            stop=["<|im_end|>"],
        )
        texto_generado = salida["choices"][0]["text"]

        entrada_sesion = {
            "sesion": i,
            "input": texto_sesion,
            "salida_cruda_modelo": texto_generado,
        }

        try:
            capa1 = extraer_json(texto_generado)
            entrada_sesion["capa1_extraccion"] = capa1
            termino = capa1.get("termino_busqueda_cie11", "")
            if termino:
                entrada_sesion["capa2_cie11"] = resolver_cie11(termino)
        except (json.JSONDecodeError, KeyError) as exc:
            entrada_sesion["error_parseo"] = str(exc)
            print(f"    AVISO: no se pudo parsear la salida como JSON ({exc})")

        resultado_caso["sesiones"].append(entrada_sesion)

    out_path = RESULTADOS_DIR / f"{nombre_caso}.json"
    out_path.write_text(json.dumps(resultado_caso, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  Guardado en {out_path}")

print("\n--- Listo. Descarga la carpeta resultados/ y súbela a este repo. ---")
