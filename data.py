from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = [
    "timestamp",
    "temperatura_c",
    "humedad_pct",
    "presion_hpa",
    "viento_kmh",
    "llueve",
]

# Datos historicos reales de Medellín (los crea `python descargar_datos.py`)
RUTA_DATOS_REALES = Path(__file__).with_name("datos_clima_medellin.csv")


def generar_datos_sinteticos(
    n_horas: int = 24 * 120,
    seed: int = 42,
    inicio: str = "2026-01-01 00:00:00",
) -> pd.DataFrame:
    """Serie horaria sintetica cronologica: referencia de valle de montana (~21 C)."""
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range(start=inicio, periods=n_horas, freq="h")

    horas = timestamps.hour.to_numpy(dtype=float)
    dias = timestamps.day_of_year.to_numpy(dtype=float)

    # Ciclo diario + estacional suave alrededor de ~21 C
    ciclo_diario = 4.5 * np.sin(2.0 * np.pi * (horas - 8.0) / 24.0)
    ciclo_anual = 1.5 * np.cos(2.0 * np.pi * dias / 365.0)
    temperatura = 21.0 + ciclo_diario + ciclo_anual + rng.normal(0.0, 1.1, size=n_horas)

    # Presion: caminata con reversión a la media en 1013 hPa (sin deriva infinita)
    presion = np.empty(n_horas, dtype=float)
    presion[0] = 1013.0
    for i in range(1, n_horas):
        presion[i] = 1013.0 + 0.92 * (presion[i - 1] - 1013.0) + rng.normal(0.0, 1.4)

    # Humedad coherente: sube cuando baja la temperatura y cuando cae la presion
    humedad = (
        72.0
        - 2.1 * (temperatura - 21.0)
        - 1.3 * (presion - 1013.0)
        + rng.normal(0.0, 5.0, size=n_horas)
    )
    humedad = np.clip(humedad, 20.0, 100.0)

    # Viento coherente: sopla mas cuando hay baja presion
    viento = np.clip(
        9.0 + 0.45 * np.maximum(0.0, 1013.0 - presion) + rng.normal(0.0, 2.5, size=n_horas),
        0.0,
        60.0,
    )

    # Lluvia binaria (0/1) dependiente de humedad, presion, viento y persistencia horaria
    llueve = np.zeros(n_horas, dtype=int)
    for i in range(n_horas):
        previo = llueve[i - 1] if i > 0 else 0
        logit = (
            -2.4
            + 0.08 * (humedad[i] - 72.0)
            - 0.35 * (presion[i] - 1013.0)
            + 0.06 * (viento[i] - 9.0)
            + 1.35 * previo
        )
        prob = 1.0 / (1.0 + np.exp(-logit))
        llueve[i] = int(rng.random() < prob)

    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "temperatura_c": np.round(temperatura, 2),
            "humedad_pct": np.round(humedad, 2),
            "presion_hpa": np.round(presion, 2),
            "viento_kmh": np.round(viento, 2),
            "llueve": llueve,
        }
    )


def limpiar_y_ordenar(df: pd.DataFrame) -> pd.DataFrame:
    """Valida columnas, ordena por tiempo y rellena huecos solo hacia atras (ffill)."""
    faltantes = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if faltantes:
        raise ValueError(f"Faltan columnas obligatorias: {faltantes}")

    limpio = df[REQUIRED_COLUMNS].copy()
    limpio["timestamp"] = pd.to_datetime(limpio["timestamp"], errors="coerce")
    limpio = limpio.dropna(subset=["timestamp"])
    limpio = limpio.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last")
    limpio = limpio.reset_index(drop=True)

    columnas_numericas = ["temperatura_c", "humedad_pct", "presion_hpa", "viento_kmh", "llueve"]
    for col in columnas_numericas:
        limpio[col] = pd.to_numeric(limpio[col], errors="coerce")

    # ffill() arrastra unicamente el ultimo dato pasado: cero fuga del futuro.
    # Nunca se usa bfill() ni interpolaciones globales antes de partir por tiempo.
    limpio[columnas_numericas] = limpio[columnas_numericas].ffill()

    # Si la primera fila venia vacia, ffill() no tiene dato previo y se descarta
    limpio = limpio.dropna(subset=REQUIRED_COLUMNS).reset_index(drop=True)
    limpio["llueve"] = limpio["llueve"].astype(int)
    return limpio


def cargar_datos(
    csv_path: str | Path | None = None,
    n_horas: int = 24 * 120,
    seed: int = 42,
) -> pd.DataFrame:
    """Carga un CSV si se pasa la ruta.

    Sin ruta: usa los datos reales de Medellin (`datos_clima_medellin.csv`,
    generados por `descargar_datos.py`) si existen; si alguien los borra o se
    corre sin conexion, cae en la serie sintetica de respaldo.
    """
    if csv_path is not None:
        ruta = Path(csv_path)
        if not ruta.exists():
            raise FileNotFoundError(f"No se encontro el CSV: {ruta}")
        return limpiar_y_ordenar(pd.read_csv(ruta))

    if RUTA_DATOS_REALES.exists():
        return limpiar_y_ordenar(pd.read_csv(RUTA_DATOS_REALES))
    return limpiar_y_ordenar(generar_datos_sinteticos(n_horas=n_horas, seed=seed))


def fuente_datos(csv_path: str | Path | None = None) -> str:
    """Descripcion legible de la fuente que usara `cargar_datos`."""
    if csv_path is not None:
        return str(csv_path)
    if RUTA_DATOS_REALES.exists():
        return f"{RUTA_DATOS_REALES.name} (datos reales de Medellin)"
    return "serie sintetica de respaldo (falta datos_clima_medellin.csv)"


if __name__ == "__main__":
    datos = cargar_datos()
    print(f"Filas: {len(datos)}")
    print(f"Rango: {datos['timestamp'].min()} -> {datos['timestamp'].max()}")
    print(f"Proporcion de horas con lluvia: {datos['llueve'].mean():.2%}")
    print(datos.head())
