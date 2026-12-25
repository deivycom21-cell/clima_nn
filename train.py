from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data import cargar_datos, fuente_datos
from features import construir_dataset_supervisado

MODELO_PATH = Path(__file__).with_name("modelo_clima.joblib")

# Rejilla de umbrales recorrida SOLO sobre validacion
UMBRALES = np.linspace(0.20, 0.70, 51)


def metricas(y_verdadero, y_predicho) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_verdadero, y_predicho)),
        "precision": float(precision_score(y_verdadero, y_predicho, zero_division=0)),
        "recall": float(recall_score(y_verdadero, y_predicho, zero_division=0)),
        "f1": float(f1_score(y_verdadero, y_predicho, zero_division=0)),
    }


def elegir_umbral(probabilidades: np.ndarray, y_verdadero) -> float:
    """Elige el umbral que maximiza F1 usando unicamente datos de validacion."""
    mejor_umbral = 0.5
    mejor_f1 = -1.0
    for umbral in UMBRALES:
        f1 = f1_score(y_verdadero, (probabilidades >= umbral).astype(int), zero_division=0)
        if f1 > mejor_f1:
            mejor_f1 = f1
            mejor_umbral = float(umbral)
    return mejor_umbral


def imprimir_tabla(titulo: str, resultados: dict[str, dict[str, float]]) -> None:
    print(f"\n{titulo}")
    print(f"{'modelo':<22}{'umbral':>8}{'accuracy':>10}{'precision':>11}{'recall':>9}{'f1':>9}")
    print("-" * 69)
    for nombre, m in resultados.items():
        umbral = "n/a" if m["umbral"] is None else f"{m['umbral']:.2f}"
        print(
            f"{nombre:<22}{umbral:>8}{m['accuracy']:>10.4f}"
            f"{m['precision']:>11.4f}{m['recall']:>9.4f}{m['f1']:>9.4f}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Entrena los modelos del clima para t+1.")
    parser.add_argument(
        "csv",
        nargs="?",
        default=None,
        help="Ruta opcional a un CSV real con las columnas obligatorias.",
    )
    args = parser.parse_args(argv)

    df = cargar_datos(args.csv)
    X, y = construir_dataset_supervisado(df)

    # Division cronologica estricta por posicion: 70% train / 15% validacion / 15% test.
    # Nunca se barajean filas (shuffle prohibido) porque la serie tiene orden temporal.
    n = len(X)
    corte_train = int(n * 0.70)
    corte_val = int(n * 0.85)

    X_train, y_train = X.iloc[:corte_train], y.iloc[:corte_train]
    X_val, y_val = X.iloc[corte_train:corte_val], y.iloc[corte_train:corte_val]
    X_test, y_test = X.iloc[corte_val:], y.iloc[corte_val:]

    print(f"Datos      : {fuente_datos(args.csv)}")
    print(f"Filas supervisadas: {n}")
    print(f"  train      : {len(X_train):>5}  ({X_train.index[0]}..{X_train.index[-1]})")
    print(f"  validacion : {len(X_val):>5}  ({X_val.index[0]}..{X_val.index[-1]})")
    print(f"  test       : {len(X_test):>5}  ({X_test.index[0]}..{X_test.index[-1]})")
    print(f"  lluvia train/val/test: {y_train.mean():.2%} / {y_val.mean():.2%} / {y_test.mean():.2%}")

    # --- Modelos: todos entrenados unicamente sobre train -------------------
    # Linea base de persistencia: predecir en t+1 el mismo `llueve` observado en t
    logreg = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("logreg", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    # early_stopping=False: en scikit-learn hace una particion aleatoria interna
    # que romperia el orden temporal de la serie. alpha=1.0 y una sola capa
    # oculta reducen el sobreajuste en ~2000 filas de train.
    mlp = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=(16,),
                    alpha=1.0,
                    max_iter=1000,
                    early_stopping=False,
                    random_state=42,
                ),
            ),
        ]
    )
    logreg.fit(X_train, y_train)
    mlp.fit(X_train, y_train)

    # --- Umbral elegido SOLO en validacion (nunca se toca el test) ----------
    prob_logreg_val = logreg.predict_proba(X_val)[:, 1]
    prob_mlp_val = mlp.predict_proba(X_val)[:, 1]
    umbral_logreg = elegir_umbral(prob_logreg_val, y_val)
    umbral_mlp = elegir_umbral(prob_mlp_val, y_val)

    # --- Evaluacion en validacion con el umbral propio ---------------------
    resultados_val = {
        "persistencia": {**metricas(y_val, X_val["llueve"].astype(int)), "umbral": None},
        "LogisticRegression": {
            **metricas(y_val, (prob_logreg_val >= umbral_logreg).astype(int)),
            "umbral": umbral_logreg,
        },
        "MLPClassifier": {
            **metricas(y_val, (prob_mlp_val >= umbral_mlp).astype(int)),
            "umbral": umbral_mlp,
        },
    }

    # --- Evaluacion en test con el MISMO umbral (sin reajustar) ------------
    prob_logreg_test = logreg.predict_proba(X_test)[:, 1]
    prob_mlp_test = mlp.predict_proba(X_test)[:, 1]
    resultados_test = {
        "persistencia": {**metricas(y_test, X_test["llueve"].astype(int)), "umbral": None},
        "LogisticRegression": {
            **metricas(y_test, (prob_logreg_test >= umbral_logreg).astype(int)),
            "umbral": umbral_logreg,
        },
        "MLPClassifier": {
            **metricas(y_test, (prob_mlp_test >= umbral_mlp).astype(int)),
            "umbral": umbral_mlp,
        },
    }

    print("\nUmbrales maximizando F1 en validacion:")
    print(f"  LogisticRegression = {umbral_logreg:.2f}   MLPClassifier = {umbral_mlp:.2f}")
    imprimir_tabla("Validacion (15%)", resultados_val)
    imprimir_tabla("Test (15%) — umbral congelado desde validacion", resultados_test)

    payload = {
        "pipeline": mlp,
        "feature_names": list(X.columns),
        "threshold": umbral_mlp,
        "metricas": {"validacion": resultados_val, "test": resultados_test},
    }
    joblib.dump(payload, MODELO_PATH)
    print(f"\nModelo guardado en {MODELO_PATH}")
    print(f"  (umbral de decision del MLP: {umbral_mlp:.2f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
