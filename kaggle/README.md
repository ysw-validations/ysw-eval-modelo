# Cómo correr `ejecutar_validacion.py` en Kaggle

1. Crea un notebook nuevo en Kaggle. Activa GPU (Settings → Accelerator → GPU
   T4 x1 o x2) — no es obligatorio (el script cae a CPU si no hay GPU), pero
   es mucho más rápido.
2. Add-ons → Secrets → añade un secreto llamado `HF_TOKEN` con un token de
   lectura de https://huggingface.co/settings/tokens (necesario porque el
   repo del modelo es privado).
3. Pega todo el contenido de `ejecutar_validacion.py` en una sola celda (o
   sube el archivo al notebook) y ejecútala.
4. Al terminar, descarga la carpeta `resultados/` (botón de salida del
   notebook, o `kaggle kernels output` si lo subiste por CLI) — contiene un
   JSON por caso con la salida cruda del modelo, la extracción parseada
   (Capa 1) y el código CIE-11 resuelto (Capa 2).
5. Sube esos 10 JSON a este mismo repo, en `casos/<nombre-caso>/resultados/`.

## Qué esperar

- Primera ejecución: la descarga del modelo (~4.68 GB) puede tardar varios
  minutos según la conexión de Kaggle ese día.
- Los casos se descargan directamente de `casos/*.md` en este repo (público,
  sin token) — **si añades un caso 11, solo tienes que subir el `.md` con el
  mismo formato (secciones `## Sesión N — ...`) y volver a ejecutar el
  script, sin tocar ninguna línea de código.**
- 10 casos × 2 sesiones = 20 llamadas al modelo. Con GPU debería ser cosa de
  minutos en total; en CPU, más lento pero viable para un lote de 20.
- Si alguna sesión no devuelve JSON válido, el script lo marca con
  `"error_parseo"` en vez de fallar todo el run — revisa esos casos a mano.

## Si algo no coincide con lo que esperas

- Si el modelo real usa un system prompt distinto al de
  `INSTRUCCION_SISTEMA` en este script (por ejemplo, si se volvió a entrenar
  con una instrucción distinta desde que se escribió esto), la salida puede
  ser peor de lo esperado — revisa `backend/training/lora_cie11/
  indicadores_lora_cie11.py` en el repo principal para confirmar cuál es el
  prompt vigente.
