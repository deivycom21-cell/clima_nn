from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data import cargar_datos, generar_datos_sinteticos, limpiar_y_ordenar
from features import construir_dataset_supervisado, construir_features

RAIZ = Path(__file__).resolve().parent
EJEMPLO_CSV = RAIZ / "ejemplo_clima.csv"


def test_sin_fuga_en_features():
    """Modificar la ultima fila no altera las features de ninguna fila anterior."""
    df = generar_datos_sinteticos(n_horas=24 * 20, seed=7)
    feats_antes = construir_features(df)

    df_tocada = df.copy()
    ultima = df_tocada.index[-1]
    df_tocada.loc[ultima, ["temperatura_c", "humedad_pct", "presion_hpa", "viento_kmh", "llueve"]] = [
        999.0,
        1.0,
        500.0,
        0.0,
        1 - int(df_tocada.loc[ultima, "llueve"]),
    ]
    feats_despues = construir_features(df_tocada)

    pd.testing.assert_frame_equal(feats_antes.iloc[:-1], feats_despues.iloc[:-1])


def test_dataset_supervisado_sin_nans():
    """X e y quedan sin NaN, con la misma longitud y y en {0, 1}."""
    df = generar_datos_sinteticos(n_horas=24 * 30, seed=42)
    X, y = construir_dataset_supervisado(df)

    assert not X.isna().any().any()
    assert not y.isna().any()
    assert len(X) == len(y)
    assert set(np.unique(y)) <= {0, 1}


def test_pipeline_entrena_y_predice():
    """El Pipeline (StandardScaler + MLPClassifier) entrena y devuelve probabilidades validas."""
    df = generar_datos_sinteticos(n_horas=24 * 15, seed=0)
    X, y = construir_dataset_supervisado(df)

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=(16,),
                    max_iter=2000,  # converge en este bloque pequeño sin ConvergenceWarning
                    early_stopping=False,
                    random_state=42,
                ),
            ),
        ]
    )
    pipeline.fit(X, y)

    probabilidades = pipeline.predict_proba(X)
    assert probabilidades.shape == (len(X), 2)
    assert np.all(probabilidades >= 0.0) and np.all(probabilidades <= 1.0)
    assert set(np.unique(pipeline.predict(X))) <= {0, 1}


def test_limpiar_y_ordenar_ordena_y_deduplica():
    """Ordena fechas desordenadas, elimina duplicados y no deja NaN."""
    base = generar_datos_sinteticos(n_horas=24, seed=3)
    desordenado = pd.concat([base.iloc[::-1], base.iloc[:3]], ignore_index=True)

    # Se inyecta un NaN que debe resolverse hacia atras con ffill()
    desordenado.loc[5, "humedad_pct"] = np.nan

    limpio = limpiar_y_ordenar(desordenado)

    assert limpio["timestamp"].is_monotonic_increasing
    assert limpio["timestamp"].is_unique
    assert not limpio.isna().any().any()
    assert len(limpio) == 24


def test_ejemplo_csv_valido():
    """ejemplo_clima.csv carga limpio y permite construir features sin NaN."""
    assert EJEMPLO_CSV.exists(), "Falta ejemplo_clima.csv en la raiz del proyecto"

    df = cargar_datos(EJEMPLO_CSV)
    assert len(df) == 48
    assert not df.isna().any().any()

    feats = construir_features(df)
    # Las primeras 6 filas son el calentamiento de los rezagos; el resto, completo
    assert not feats.iloc[6:].isna().any().any()
    assert not feats.dropna().empty
