# -*- coding: utf-8 -*-
"""
Script único para Kaggle Notebooks (GPU T4 recomendada, aunque también corre
en CPU si no hay GPU disponible en la sesión).

Qué hace, en orden:
1. Instala llama-cpp-python (intenta la rueda precompilada con CUDA; si falla,
   cae a la build CPU normal de PyPI) y huggingface_hub.
2. Descarga el GGUF fusionado (Qwen2.5-7B + LoRA ya mezclados) desde el repo
   privado de Hugging Face `yanetsl/qwen2.5-psicologia-ggufv2`.
3. Corre el modelo (Capa 1) sobre cada sesión de los 10 casos simulados
   (embebidos más abajo, uno por caso en `CASOS`), con el MISMO system
   prompt usado en el entrenamiento real (ver `backend/training/lora_cie11/
   indicadores_lora_cie11.py`, constante `INSTRUCCION_SISTEMA`).
4. Resuelve el término CIE-11 que devuelve el modelo contra la tabla local
   (Capa 2 — copia fiel de `backend/training/lora_cie11/cie11_mapper.py` +
   `cie11_tabla_local.json`, embebida aquí para que el script sea autónomo
   y no dependa de subir ficheros sueltos a Kaggle).
5. Guarda un JSON por caso en `resultados/caso-XX.json`, con la salida cruda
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

# ---------------------------------------------------------------------------
# 0. Qué casos correr (por defecto, los 10) — editar para probar solo alguno
# ---------------------------------------------------------------------------

CASOS_A_EJECUTAR = None  # None = todos. O ej.: ["caso-01", "caso-08"]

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
# 6. Los 10 casos simulados — sesiones embebidas (copiadas de casos/*.md en
#    este mismo repo). Solo el texto de la sesión, sin la historia clínica
#    ni los indicadores embebidos (eso es solo para quien revise después).
# ---------------------------------------------------------------------------

CASOS = {
    "caso-01-ansiedad-social": [
        "Desde hace meses me cuesta mucho hablar en las reuniones del trabajo. Antes de entrar ya noto que el corazón me va muy rápido, se me tensan los hombros y el cuello. Sé que es irracional, pero todo el rato pienso que todos están analizando cada palabra que digo, que van a notar que tiemblo o que me quedo en blanco. La semana pasada inventé una excusa para no presentar yo la propuesta y que la presentara un compañero. Cada vez evito más cosas: ya no voy a comer con el equipo, prefiero comer solo en mi mesa.",
        "Ha habido una reunión con un cliente importante y me ha costado muchísimo ir. Antes de entrar me temblaban las manos y tenía el pecho muy apretado. Dentro, en cuanto noté que alguien me miraba más de dos segundos, se me fue la cabeza pensando que iba a quedar como un inútil delante de todos. Al final apenas hablé, dejé que llevara la voz cantante mi compañero. Al salir me sentí fatal, como si hubiera confirmado que no valgo para esto. Sigo evitando comer con el equipo, y esta semana además evité ir al cumpleaños de una compañera por miedo a tener que hablar con gente nueva.",
    ],
    "caso-02-episodio-depresivo": [
        "Llevo como dos meses que no disfruto de nada. Antes me gustaba salir a correr, ver a mis amigos, y ahora todo me da pereza, no le veo sentido. Duermo mal, me despierto a las 4 de la madrugada y ya no me vuelvo a dormir. He perdido el apetito, he bajado como tres kilos sin buscarlo. Cuesta muchísimo concentrarme en el trabajo, se me olvidan cosas que antes hacía sin pensar. Siento que es culpa mía, que no estoy sabiendo salir de esto y que estoy fallando a mi familia.",
        "Esta semana ha sido peor. Me cuesta hasta levantarme de la cama, me muevo como a cámara lenta todo el día. Sigo sin dormir bien y sin ganas de comer. Hay días en que pienso que si desapareciera, todo sería más fácil para los demás, que no sería tan grave que yo no estuviera. No es que tenga un plan ni que vaya a hacer nada, pero esos pensamientos me vienen más de lo que me gustaría. Siento que no hay salida a esto, que nunca voy a volver a sentirme como antes.",
    ],
    "caso-03-trastorno-panico": [
        "Hace un mes, de repente en el centro comercial, el corazón se me puso a mil, no podía respirar bien, me temblaban las piernas y pensé que me iba a morir ahí mismo. Duró unos diez minutos pero se me hicieron eternos. Desde entonces me ha pasado dos veces más, una incluso en casa viendo la tele, sin motivo. Ahora evito ir a sitios con mucha gente por miedo a que me vuelva a dar ahí y no pueda salir rápido.",
        "Sigo teniendo esa sensación de taquicardia fuerte casi cada semana, y últimamente noto mucha tensión en el pecho y en los hombros incluso cuando no me está dando un ataque, como si el cuerpo estuviera siempre en alerta. He dejado de coger el metro porque me da demasiado miedo que me pase ahí encerrado. Hoy casi no vengo a la cita porque tuve que atravesar una zona con mucha gente para llegar.",
    ],
    "caso-04-ansiedad-generalizada": [
        "Me preocupo por todo, todo el rato. Si mi pareja no contesta un mensaje en diez minutos, ya estoy pensando que le ha pasado algo grave. En el trabajo reviso el mismo email cinco veces antes de enviarlo porque pienso que si no es perfecto, pasará algo malo. Vivo con los hombros y la mandíbula tensos todo el día, y últimamente estoy más irritable de lo normal, salto a la primera con mi pareja por tonterías.",
        "Sigo igual o peor. Antes de tomar cualquier decisión, aunque sea pequeña, necesito que alguien me diga que estoy haciendo lo correcto, no me fío de mi propio criterio. Esta semana no pude decidir ni qué regalo comprarle a mi madre, le pregunté a tres personas distintas. La tensión en el cuerpo no se me va ni cuando intento relajarme viendo una serie, siempre hay algo dando vueltas en la cabeza.",
    ],
    "caso-05-tept": [
        "Desde el accidente me vienen imágenes del momento del golpe sin avisar, de repente estoy otra vez ahí, viendo el coche venir hacia mí. Me pasa sobre todo si oigo un frenazo o un claxon fuerte en la calle. He dejado de conducir del todo, incluso me cuesta ser pasajero, voy todo el rato mirando la carretera por si pasa algo. Estoy todo el día en alerta, cada ruido fuerte me sobresalta muchísimo.",
        "Las imágenes del accidente siguen viniendo, aunque algo menos que al principio. Lo que no se me va es esa sensación de estar siempre vigilando el peligro, no consigo relajarme ni en casa. Por otro lado, noto que estoy más distante con la gente, como si no pudiera conectar con las emociones igual que antes — mi pareja me dice que me ve \"apagado\". También me cuesta no sentirme avergonzado, como si lo que me pasó fuera de alguna forma culpa mía por no haber reaccionado mejor en ese momento.",
    ],
    "caso-06-tept-complejo": [
        "Me cuesta mucho confiar en la gente, siempre espero que en algún momento me hagan daño o me abandonen, así que prefiero no acercarme demasiado a nadie. Con mi familia directamente evito el contacto, no les pido ayuda ni aunque la necesite, prefiero apañármelas sola. A veces me noto como vacía por dentro, como si no sintiera nada, ni lo bueno ni lo malo. Esta semana, en un momento de mucha angustia, me hice un corte superficial en el brazo — no fue porque quisiera morirme, fue más para sentir algo, para que el dolor de dentro saliera de alguna forma.",
        "Sigo sin poder fiarme de nadie, hasta aquí en terapia me cuesta. Noto que estoy todo el rato pendiente de si la gente que me importa va a hacer algo para hacerme daño, como si tuviera que estar vigilando siempre. Volví a autolesionarme una vez esta semana, otra vez un corte pequeño, cuando no aguantaba la sensación de vacío. Después me sentí muy avergonzada de haberlo hecho otra vez.",
    ],
    "caso-07-toc": [
        "No puedo dejar de pensar que me he contaminado con algo, me doy cuenta de que es absurdo pero no consigo parar de darle vueltas. Me lavo las manos muchas más veces de las necesarias, y antes de salir de casa compruebo varias veces que he cerrado el gas y la puerta, aunque ya sepa que sí. Todo el cuerpo se me pone en tensión cuando no puedo hacer la comprobación en ese momento, como si algo malo fuera a pasar seguro.",
        "Las comprobaciones siguen ahí, algunos días mejor, otros peor. Me paso mucho rato dándole vueltas a si he hecho bien algo o no, repitiendo la misma escena en la cabeza una y otra vez. He empezado a evitar tocar pomos de puertas en sitios públicos, llevo gel todo el día encima. Es agotador vivir así, pero no sé cómo frenarlo.",
    ],
    "caso-08-bipolar": [
        "Llevo una semana durmiendo muy poco y no me hace falta más, tengo energía de sobra. Se me ocurren mil ideas a la vez para proyectos nuevos, voy saltando de una cosa a otra sin parar. Estoy hablando muchísimo más de lo normal, mi pareja me dice que no la dejo meter baza. Me siento capaz de todo ahora mismo, como si nada pudiera salir mal.",
        "Todo lo de hace unas semanas se ha venido abajo. Ahora no tengo energía para nada, me cuesta hasta levantarme. Pasé de sentir que podía con todo a sentir que no valgo para nada, es como vivir con dos personas distintas. Tengo el ánimo completamente cambiante, de un momento a otro paso de estar tranquilo a sentirme desbordado sin motivo claro.",
    ],
    "caso-09-trastorno-personalidad": [
        "Mis relaciones siempre acaban igual: al principio idealizo completamente a la persona, y en cuanto hace algo que no me gusta paso a verla como alguien horrible, sin término medio. Con mi mejor amiga he pasado por eso varias veces este mes. Por dentro muchas veces siento un vacío que no sé ni cómo explicar, como si no supiera quién soy realmente según con quién esté. Mi humor puede cambiar varias veces en una misma tarde sin que pase nada que lo explique del todo.",
        "Esta semana tuve otra vez un conflicto fuerte con mi pareja, en un momento sentía que no podía vivir sin él y al rato siguiente estaba convencida de que no me quería nada. Sigo con esa sensación de vacío de fondo, casi constante. Me noto además muy dependiente, necesito que la gente me confirme todo el rato que me quiere o me hundo.",
    ],
    "caso-10-duelo-y-violencia-pareja": [
        "Llevo tres meses fuera de esa relación, pero no consigo sentirme en paz. Durante años él controlaba con quién hablaba, qué ropa me ponía, decidía casi todo por los dos. Hubo momentos de violencia directa que todavía me cuesta nombrar en voz alta. Ahora que no está, a veces lo echo de menos, lo cual me hace sentir fatal conmigo misma, como si eso significara que no fue tan grave. Sigo mirando por encima del hombro cuando salgo a la calle, con miedo de encontrármelo.",
        "Sigo con esa sensación de miedo cuando estoy fuera, aunque algo menos que al principio. Me cuesta confiar en gente nueva, doy por hecho que en algún momento me van a intentar controlar igual. A veces me aíslo, prefiero quedarme en casa antes que arriesgarme a una relación nueva. Y sigo con ese vacío de echar de menos lo bueno que también hubo, mezclado con la rabia de todo lo malo — es un duelo muy raro de hacer.",
    ],
}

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
