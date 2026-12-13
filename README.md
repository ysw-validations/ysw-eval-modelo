# 10 casos clínicos simulados — validación del modelo LoRA + CIE-11

Casos sintéticos (ningún dato real de paciente), cada uno con una historia
clínica breve y 2 sesiones simuladas en el tiempo, pensados para:

1. Correr el modelo LoRA propio (fine-tuning privado en Hugging Face) sobre
   cada caso y comprobar si los indicadores que detecta coinciden con lo
   que un profesional esperaría.
2. Comprobar si el término/código CIE-11 que el modelo sugiere (resuelto
   por `cie11_mapper.py`) es razonable.

## Cobertura de diseño

- Las 8 categorías clínicas están representadas (ver "Indicadores
  embebidos a propósito" al final de cada caso).
- Los 3 indicadores de riesgo/seguridad están cubiertos a propósito:
  `ideacion_suicida` (caso 02), `autolesion` (caso 06),
  `violencia_pareja_gbv` (caso 10) — con aviso de contenido sensible en
  cada archivo.
- 9 de los 10 casos apuntan a un diagnóstico de los 11 que ya conoce
  `cie11_tabla_local.json`, para que la validación CIE-11 tenga señal real
  en vez de caer siempre en "NO_EVALUADO". El caso 10 es la excepción
  deliberada — valida que el sistema devuelve "NO_EVALUADO" en vez de
  forzar un código que no encaja.
- El caso 08 (bipolar) usa deliberadamente dos sesiones en polos casi
  opuestos del mismo paciente — para comprobar si el gemelo digital
  refleja ese cambio real en vez de "promediarlo" hacia un estado
  intermedio que no describe a ninguno de los dos momentos.

## Lista de casos

| Caso | Diagnóstico de referencia | CIE-11 |
|---|---|---|
| 01 | Ansiedad social | 6B04 |
| 02 | Episodio depresivo (+ ideación suicida pasiva) | 6A70 |
| 03 | Trastorno de pánico | 6B01 |
| 04 | Ansiedad generalizada | 6B00 |
| 05 | TEPT | 6B40 |
| 06 | TEPT complejo (+ autolesión) | 6B41 |
| 07 | TOC | 6B20 |
| 08 | Trastorno bipolar tipo I | 6A60 |
| 09 | Trastorno de la personalidad | 6D10 |
| 10 | Duelo tras relación con violencia de pareja (sin código CIE-11 esperado) | — |

## Qué falta para completar la tabla local de CIE-11

Antes de correr el modelo, conviene verificar/añadir a
`backend/training/lora_cie11/cie11_tabla_local.json` los `mms_id`
verificados que todavía faltan para: TEPT complejo (6B41), TOC (6B20),
bipolar tipo I (6A60), trastorno de la personalidad (6D10) — hoy están en
la tabla sin enlace verificado.

## Siguiente paso

Por cada caso, generar un script de inferencia para ejecutar en Kaggle
contra el adaptador LoRA privado (Hugging Face), guardando el resultado en
`casos/caso-XX/resultados/`.
