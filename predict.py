from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd

from data import cargar_datos, fuente_datos
from features import construir_features

MODELO_PATH = Path(__file__).with_name("modelo_clima.joblib")

MENSAJE_SIN_MODELO = (
    "\nTodavia no existe 'modelo_clima.joblib'.\n"
    "Entrenalo primero con:\n\n"
    "    python train.py\n\n"
    "o vuelve a intentarlo con:\n\n"
    "    python predict.py --auto-train\n"
)


def cargar_modelo(csv: str | None, auto_train: bool) -> dict | None:
    """Carga el modelo; si falta y se pide --auto-train, lo entrena en el momento."""
    if not MODELO_PATH.exists():
        if not auto_train:
            print(MENSAJE_SIN_MODELO)
            return None
        print("Modelo no encontrado: entrenando uno nuevo con --auto-train ...")
        from train import main as train_main  # import tardio para evitar ciclos

        if train_main([csv] if csv else []) != 0 or not MODELO_PATH.exists():
            print("\nNo se pudo entrenar el modelo. Revisa la salida anterior.")
            return None
    return joblib.load(MODELO_PATH)


def decidir(prob_lluvia: float, umbral: float) -> int:
    return int(prob_lluvia >= umbral)


def imprimir_resultado(referencia, prob_lluvia: float, umbral: float, origen: str) -> None:
    prediccion = decidir(prob_lluvia, umbral)
    veredicto = "SI va a llover" if prediccion == 1 else "NO va a llover"
    print(f"\nOrigen       : {origen}")
    print(f"Referencia t : {referencia}")
    print(f"Umbral       : {umbral:.2f}")
    print(f"P(lluvia t+1): {prob_lluvia:.4f}")
    print(f"Prediccion   : {prediccion} -> {veredicto} en la siguiente hora (t+1)")


def predecir_ultima_observacion(modelo: dict, csv: str | None) -> int:
    pipeline = modelo["pipeline"]
    feature_names: list[str] = modelo["feature_names"]
    umbral = float(modelo.get("threshold", 0.5))

    df = cargar_datos(csv)
    X = construir_features(df).dropna()
    if X.empty:
        print("\nNo hay filas suficientes: se necesitan al menos 7 horas de datos.")
        return 1

    # Ultima observacion disponible (t), en el orden exacto con el que se entreno
    fila = X.iloc[[-1]][feature_names]
    prob_lluvia = float(pipeline.predict_proba(fila)[0][list(pipeline.classes_).index(1)])
    imprimir_resultado(
        df["timestamp"].iloc[-1],
        prob_lluvia,
        umbral,
        f"ultima observacion de {fuente_datos(csv)} ({len(df)} horas)",
    )
    return 0


def pedir_numero(texto: str, minimo: float, maximo: float) -> float:
    while True:
        try:
            valor = float(input(texto).strip())
        except ValueError:
            print(f"  Escribe un numero entre {minimo} y {maximo}.")
            continue
        if minimo <= valor <= maximo:
            return valor
        print(f"  El valor debe estar entre {minimo} y {maximo}.")


def ventana_desde_lecturas(
    temp: float, hum: float, pres: float, viento: float, llueve: int, n_horas: int = 12
) -> pd.DataFrame:
    """Ventana horaria reciente y coherente con las lecturas del usuario.

    Repite las lecturas en las horas previas para que los rezagos (t-1, t-3,
    t-6) y el promedio móvil de 6 horas se calculen sin NaN y sin inventar
    datos de estaciones que no existen.
    """
    fin = pd.Timestamp.now().floor("h")
    timestamps = pd.date_range(end=fin, periods=n_horas, freq="h")
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "temperatura_c": temp,
            "humedad_pct": hum,
            "presion_hpa": pres,
            "viento_kmh": viento,
            "llueve": llueve,
        }
    )


def predecir_interactivo(modelo: dict) -> int:
    feature_names: list[str] = modelo["feature_names"]
    umbral = float(modelo.get("threshold", 0.5))

    print("\n--- Prediccion manual (t + 1) ---")
    print("Introduce las lecturas de AHORA (t):")
    temp = pedir_numero("  Temperatura (C, ej. 18.5): ", -60.0, 60.0)
    hum = pedir_numero("  Humedad (%, ej. 75): ", 0.0, 100.0)
    pres = pedir_numero("  Presion (hPa, ej. 1013): ", 800.0, 1100.0)
    viento = pedir_numero("  Viento (km/h, ej. 12): ", 0.0, 300.0)
    llueve = int(pedir_numero("  Llueve ahora? (0 = no, 1 = si): ", 0.0, 1.0))

    ventana = ventana_desde_lecturas(temp, hum, pres, viento, llueve)
    X = construir_features(ventana).dropna()
    fila = X.iloc[[-1]][feature_names]

    pipeline = modelo["pipeline"]
    prob_lluvia = float(pipeline.predict_proba(fila)[0][list(pipeline.classes_).index(1)])
    imprimir_resultado(ventana["timestamp"].iloc[-1], prob_lluvia, umbral, "lectura manual")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Predice si va a llover en la siguiente hora (t + 1)."
    )
    parser.add_argument(
        "csv",
        nargs="?",
        default=None,
        help="Ruta opcional a un CSV con las columnas requeridas (ej. ejemplo_clima.csv).",
    )
    parser.add_argument(
        "--interactivo",
        action="store_true",
        help="Pide las lecturas actuales por consola en vez de leer un archivo.",
    )
    parser.add_argument(
        "--auto-train",
        action="store_true",
        help="Entrena el modelo automaticamente si modelo_clima.joblib no existe.",
    )
    args = parser.parse_args(argv)

    modelo = cargar_modelo(args.csv, args.auto_train)
    if modelo is None:
        return 1

    if args.interactivo:
        return predecir_interactivo(modelo)
    return predecir_ultima_observacion(modelo, args.csv)


if __name__ == "__main__":
    sys.exit(main())
