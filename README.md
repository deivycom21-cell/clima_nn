# clima_nn — ¿Va a llover en la próxima hora?
Si alguien ve esto, le quiero decir q coma demasiada mrd y q viva Santa fe, los de millos son una lokas 
Red neuronal (`MLPClassifier` de scikit-learn) que predice de forma **binaria** si va a llover en la
**siguiente hora (t + 1)** usando **solo** información disponible hasta la hora actual (t).

Trae **1 año de datos horarios reales de Medellín** (Open-Meteo, 2025-12-19 → 2026-12-18, 8760
horas) en `datos_clima_medellin.csv`, y si no están disponibles usa una **serie sintética de
respaldo** (120 días, ~21 °C) para que nunca falle sin conexión. Incluye dos referencias honestas
para comparar: la **línea base de persistencia** (si ahora llueve, predigo que en t + 1 también
llueve) y una **regresión logística** lineal.

## Reglas contra la fuga temporal (data leakage)

- Cero mezcla de filas: la división es **cronológica por posición** 70 / 15 / 15, nunca `shuffle=True`.
- Rellenado solo hacia atrás con `ffill()`: jamás `bfill()` ni interpolaciones globales antes de partir por tiempo.
- Todas las ventanas móviles usan solo pasos pasados: `shift(1)` **antes** de `rolling(...)`.
- El único `shift(-1)` del proyecto es el objetivo `y` (la lluvia de t + 1).
- El umbral de decisión se elige **solo en validación** y se congela (sin tocar test).
- `early_stopping=False` en el MLP: en scikit-learn hace una partición aleatoria interna que rompería el orden temporal.
- pandas 3.x: siempre `day_of_year` (nunca `dayofyear`).

## Puesta en marcha (menos de 2 minutos)

### Windows (PowerShell)

```powershell
git clone <tu-url-del-repo> clima_nn
cd clima_nn
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Linux / macOS

```bash
git clone <tu-url-del-repo> clima_nn
cd clima_nn
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> En Windows, si la activación está bloqueada, ejecuta una vez:
> `Set-ExecutionPolicy -Scope Process Bypass` y vuelve a activar.

## Comandos listos para copiar y pegar

```bash
# 1) Pruebas (5 tests: fuga temporal, NaN, pipeline, limpieza y CSV de ejemplo)
pytest

# 2) (Opcional) Descarga 1 año de clima real de Medellín desde Open-Meteo
#    Solo usa urllib/json/pathlib + pandas. Si falla la red, train.py y
#    predict.py siguen funcionando con la serie sintética de respaldo.
python descargar_datos.py

# 3) Entrena los modelos y guarda modelo_clima.joblib
python train.py

# 4) Predice sobre la última observación (datos reales si existen)
python predict.py

# 5) Prueba con el CSV de ejemplo incluido (48 horas)
python predict.py ejemplo_clima.csv

# 6) Modo interactivo: te pide las lecturas de ahora por consola
python predict.py --interactivo

# 7) Tu propio CSV (ver columnas requeridas abajo)
python predict.py tu_archivo.csv

# Atajo: si no existe el modelo, entrenarlo en el momento
python predict.py --auto-train
```

## Columnas requeridas para tu propio CSV

| columna | tipo | ejemplo |
|---|---|---|
| `timestamp` | fecha y hora | `2026-01-01 13:00:00` |
| `temperatura_c` | número | `18.5` |
| `humedad_pct` | número (0–100) | `75.0` |
| `presion_hpa` | número | `1013.2` |
| `viento_kmh` | número | `12.0` |
| `llueve` | `0` o `1` | `0` |

Requisitos: una fila por hora, sin horas faltantes (si las hay, se rellenan con `ffill()`), y al menos
7 horas de historia para poder calcular los rezagos (t-1, t-3, t-6) y el promedio móvil de 6 horas.

## Estructura del proyecto

| archivo | qué hace |
|---|---|
| `data.py` | limpia/ordena (ffill, sin fuga) y carga los datos reales, tu CSV o el respaldo sintético |
| `features.py` | construye las features de t (rezagos, deltas, media móvil, tiempo cíclico) y el par (X, y) |
| `descargar_datos.py` | baja 1 año de Medellín desde Open-Meteo (urllib + json + pandas) a `datos_clima_medellin.csv` |
| `train.py` | divide 70/15/15 en orden, entrena, elige umbrales en validación y guarda el modelo |
| `predict.py` | predice t + 1 desde archivo, CSV o modo interactivo |
| `test_clima.py` | 5 pruebas de pytest |
| `datos_clima_medellin.csv` | 8760 horas reales de Medellín (2025-12-19 → 2026-12-18), versionado en el repo |
| `ejemplo_clima.csv` | 48 horas de ejemplo para probar sin configurar nada |
| `requirements.txt` / `.gitignore` | dependencias fijadas y archivos que no se suben (el modelo y `.venv`) |

Si borras `datos_clima_medellin.csv` o corres sin internet, `train.py` y `predict.py` detectan la
ausencia y usan automáticamente la serie sintética de respaldo.

## Métricas reales (datos de Medellín vía Open-Meteo)

Reproduce con: `python descargar_datos.py && python train.py`.

División cronológica: 6127 train / 1313 validación / 1313 test (8753 filas supervisadas).
Umbrales elegidos maximizando F1 **solo en validación** (LogisticRegression = 0.39,
MLPClassifier = 0.46) y aplicados sin reajustar en test.

**Validación (15 %)**

| modelo | umbral | accuracy | precision | recall | f1 |
|---|---|---|---|---|---|
| persistencia | n/a | 0.8492 | 0.7550 | 0.7550 | 0.7550 |
| LogisticRegression | 0.39 | 0.8462 | 0.7285 | 0.7970 | **0.7612** |
| MLPClassifier | 0.46 | 0.8500 | 0.7506 | 0.7673 | 0.7589 |

**Test (15 %)**

| modelo | umbral | accuracy | precision | recall | f1 |
|---|---|---|---|---|---|
| persistencia | n/a | 0.8690 | 0.7897 | 0.7897 | 0.7897 |
| LogisticRegression | 0.39 | 0.8401 | 0.7010 | 0.8484 | 0.7677 |
| **MLPClassifier** | 0.46 | 0.8713 | 0.7752 | 0.8264 | **0.8000** |

**Lectura:** con datos reales la lluvia en Medellín es mucho más persistente (30 % de horas de
lluvia y F1 de persistencia de 0.79 en test frente a 0.52 con la serie sintética), así que la
línea base es dura de verdad. El MLP la supera en test en F1 (0.8000 vs 0.7897), accuracy
(0.8713 vs 0.8690) y sobre todo recall (0.8264 vs 0.7897), pagando un poco de precision; en
validación la regresión logística quedó apenas por encima (0.7612 vs 0.7589). El umbral congelado
desde validación es clave: sin él, el MLP prediciendo a 0.5 perdería contra la persistencia.
