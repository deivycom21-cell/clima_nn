from __future__ import annotations

import numpy as np
import pandas as pd

# Rezagos positivos (solo informacion pasada)
LAGS = (1, 3, 6)

# Columnas que se usan tal cual, en el instante t
COLUMNAS_ACTUALES = ["temperatura_c", "humedad_pct", "presion_hpa", "viento_kmh", "llueve"]

# Columnas con rezagos y derivados temporales
COLUMNAS_CON_LAG = ["temperatura_c", "humedad_pct", "presion_hpa"]


def construir_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features usables en el instante t: solo valores de t y anteriores (sin fuga).

    Todas las operaciones temporales usan shift positivo (pasado) o shift(1)
    previo a rolling(...). El unico shift negativo del proyecto es el objetivo
    en `construir_dataset_supervisado`.
    """
    feats = pd.DataFrame(index=df.index)

    # Variables actuales (informacion disponible hasta t)
    for col in COLUMNAS_ACTUALES:
        feats[col] = df[col]

    # Rezagos positivos: t-1, t-3, t-6
    for col in COLUMNAS_CON_LAG:
        for lag in LAGS:
            feats[f"{col}_lag{lag}"] = df[col].shift(lag)

    # Cambio de presion en 3 horas (t vs t-3)
    feats["presion_delta_3h"] = df["presion_hpa"] - df["presion_hpa"].shift(3)

    # Promedio móvil pasado de humedad de 6 horas: shift(1) ANTES del rolling
    feats["humedad_media_6h"] = df["humedad_pct"].shift(1).rolling(6).mean()

    # Tiempo ciclico: 23:00 queda cerca de 00:00 (sin/cos)
    tiempo = pd.to_datetime(df["timestamp"])
    feats["hora_sin"] = np.sin(2.0 * np.pi * tiempo.dt.hour / 24.0)
    feats["hora_cos"] = np.cos(2.0 * np.pi * tiempo.dt.hour / 24.0)
    feats["dia_sin"] = np.sin(2.0 * np.pi * tiempo.dt.day_of_year / 365.0)
    feats["dia_cos"] = np.cos(2.0 * np.pi * tiempo.dt.day_of_year / 365.0)

    return feats


def construir_dataset_supervisado(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Devuelve (X, y) donde y es `llueve` en t+1 y las filas incompletas se descartan."""
    X = construir_features(df)
    y = df["llueve"].shift(-1)  # unico shift negativo: el futuro que queremos predecir

    valido = X.notna().all(axis=1) & y.notna()
    X = X.loc[valido]
    y = y.loc[valido].astype(int)
    return X, y
