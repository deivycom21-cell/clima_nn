from __future__ import annotations

import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from data import REQUIRED_COLUMNS, limpiar_y_ordenar

# Solo libreria estandar (urllib, json, pathlib) + pandas: cero dependencias nuevas.
URL = "https://archive-api.open-meteo.com/v1/archive"

# Medellin (America/Bogota, sin horario de verano)
LATITUD = 6.2442
LONGITUD = -75.5812
TIMEZONE = "America/Bogota"

VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "surface_pressure",
    "wind_speed_10m",
    "precipitation",
]

SALIDA = Path(__file__).with_name("datos_clima_medellin.csv")

# Open-Meteo tarda unos dias en publicar las horas mas recientes del archivo
RETRASO_DIAS = 7
DIAS = 365  # 1 anio de datos horarios


def construir_url(inicio: date, fin: date) -> str:
    parametros = {
        "latitude": LATITUD,
        "longitude": LONGITUD,
        "start_date": inicio.isoformat(),
        "end_date": fin.isoformat(),
        "hourly": ",".join(VARIABLES),
        "timezone": TIMEZONE,
    }
    return f"{URL}?{urllib.parse.urlencode(parametros)}"


def descargar_hourly(inicio: date, fin: date) -> dict[str, list]:
    """Descarga el JSON del endpoint de archivo y devuelve el bloque `hourly`."""
    url = construir_url(inicio, fin)
    peticion = urllib.request.Request(url, headers={"User-Agent": "clima_nn/1.0"})
    with urllib.request.urlopen(peticion, timeout=120) as respuesta:
        datos = json.load(respuesta)

    if datos.get("error"):
        raise RuntimeError(f"Open-Meteo devolvio un error: {datos.get('reason', 'desconocido')}")
    hourly = datos.get("hourly")
    if not hourly or any(var not in hourly for var in VARIABLES):
        raise RuntimeError("La respuesta no trae las variables horarias solicitadas.")
    return hourly


def convertir(hourly: dict[str, list]) -> pd.DataFrame:
    """Mapea la respuesta de Open-Meteo a REQUIRED_COLUMNS exactamente."""
    timestamps = pd.to_datetime(pd.Series(hourly["time"])).dt.strftime("%Y-%m-%d %H:%M:%S")

    precipitacion = pd.to_numeric(pd.Series(hourly["precipitation"]), errors="coerce")
    # Donde falta la precipitacion queda NaN y `limpiar_y_ordenar` la arrastra
    # hacia atras con ffill(); donde hay dato, 1 si llovió (> 0 mm) y 0 si no.
    llueve = precipitacion.gt(0).astype(float).where(precipitacion.notna())

    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "temperatura_c": pd.to_numeric(pd.Series(hourly["temperature_2m"]), errors="coerce"),
            "humedad_pct": pd.to_numeric(pd.Series(hourly["relative_humidity_2m"]), errors="coerce"),
            "presion_hpa": pd.to_numeric(pd.Series(hourly["surface_pressure"]), errors="coerce"),
            "viento_kmh": pd.to_numeric(pd.Series(hourly["wind_speed_10m"]), errors="coerce"),
            "llueve": llueve,
        }
    )[REQUIRED_COLUMNS]


def main() -> int:
    fin = date.today() - timedelta(days=RETRASO_DIAS)
    inicio = fin - timedelta(days=DIAS - 1)  # 365 dias incluyendo el ultimo

    print(f"Descargando 1 anio de clima horario de Medellin ({inicio} -> {fin})...")
    print(f"  {URL}")
    print(f"  latitude={LATITUD} longitude={LONGITUD} timezone={TIMEZONE}")

    try:
        hourly = descargar_hourly(inicio, fin)
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as error:
        print(f"\nNo se pudo conectar con Open-Meteo: {error}")
        print("Comprueba tu conexion a internet y vuelve a ejecutar `python descargar_datos.py`.")
        print("Mientras tanto, train.py y predict.py usan la serie sintetica de respaldo.")
        return 1
    except (RuntimeError, ValueError, KeyError) as error:
        print(f"\nRespuesta invalida de Open-Meteo: {error}")
        return 1

    df = convertir(hourly)
    df = limpiar_y_ordenar(df)
    df.to_csv(SALIDA, index=False)

    print(f"\nGuardado en {SALIDA}")
    print(f"  filas            : {len(df)}")
    print(f"  rango            : {df['timestamp'].min()} -> {df['timestamp'].max()}")
    print(f"  horas con lluvia : {df['llueve'].mean():.2%}")
    print(f"  temper media     : {df['temperatura_c'].mean():.1f} C")
    print("\nYa puedes entrenar con `python train.py`.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
