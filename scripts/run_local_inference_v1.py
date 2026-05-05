"""
Corrida local de inferencia para el modelo hibrido residual (CNN1D + GRU).

Objetivo:
- Verificar que el modelo entrenado en Colab funciona localmente.
- Generar pronostico de WSI a 7 dias a partir de la ultima ventana valida.

Notas:
- Este script NO descarga datos nuevos.
- Usa el dataset preprocesado/estandarizado ya existente en el repositorio.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_FEATURE_COLS = [
    "NDVI",
    "GNDVI",
    "EVI",
    "SAVI",
    "NDMI",
    "MSI",
    "NDWI_McFeeters",
    "NBR",
    "precipitation_mm",
]


@dataclass
class InferenceContext:
    run_ts: pd.Timestamp
    anchor_idx: int
    anchor_date: pd.Timestamp
    age_days: int
    mode: str
    confidence: str
    persistence_base: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Infiere WSI a 7 dias con modelo hibrido residual")
    parser.add_argument(
        "--model-path",
        type=str,
        default=(
            "experiments/v1_0_20260424_training_final/train_20260424_180213/"
            "hybrid_residual_main/cnn1d_gru_residual.keras"
        ),
        help="Ruta al archivo .keras del modelo hibrido residual.",
    )
    parser.add_argument(
        "--input-csv",
        type=str,
        default="experiments/v1_0_20260423_limit7/preprocessed/dataset_standardized.csv",
        help="CSV estandarizado con features y WSI.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/inference",
        help="Directorio base de salida para forecast y metadatos.",
    )
    parser.add_argument(
        "--input-len",
        type=int,
        default=30,
        help="Longitud de ventana de entrada esperada por el modelo.",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=7,
        help="Horizonte de pronostico en dias.",
    )
    parser.add_argument(
        "--feature-cols",
        nargs="+",
        default=DEFAULT_FEATURE_COLS,
        help="Lista de columnas de entrada en el mismo orden de entrenamiento.",
    )
    return parser.parse_args()


def _confidence_policy(age_days: int) -> tuple[str, str]:
    if age_days <= 2:
        return "operational", "high"
    if age_days <= 7:
        return "operational_with_warning", "medium"
    return "non_operational", "low"


def _validate_columns(df: pd.DataFrame, feature_cols: list[str]) -> None:
    required = ["date", "WSI"] + list(feature_cols)
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Columnas requeridas faltantes en input-csv: {missing}")


def _find_last_valid_anchor(df: pd.DataFrame, feature_cols: list[str], input_len: int) -> int:
    valid_row = df[feature_cols].notna().all(axis=1).to_numpy()
    dates = pd.to_datetime(df["date"]).reset_index(drop=True)

    for end_idx in range(len(df) - 1, input_len - 2, -1):
        start_idx = end_idx - input_len + 1
        if not valid_row[start_idx : end_idx + 1].all():
            continue

        delta = dates.iloc[start_idx : end_idx + 1].diff().iloc[1:]
        if not (delta == pd.Timedelta(days=1)).all():
            continue

        return end_idx

    raise RuntimeError(
        "No se encontro una ventana valida consecutiva para inferencia. "
        "Revisa huecos en features o longitud de input."
    )


def _build_context(df: pd.DataFrame, anchor_idx: int) -> InferenceContext:
    run_ts = pd.Timestamp(datetime.now()).normalize()
    anchor_date = pd.Timestamp(df.loc[anchor_idx, "date"]).normalize()
    age_days = int((run_ts - anchor_date).days)
    mode, confidence = _confidence_policy(age_days)

    wsi_hist = pd.to_numeric(df.loc[:anchor_idx, "WSI"], errors="coerce").dropna()
    if wsi_hist.empty:
        raise RuntimeError("No hay WSI historico valido para construir persistencia.")
    persistence_base = float(wsi_hist.iloc[-1])

    return InferenceContext(
        run_ts=run_ts,
        anchor_idx=anchor_idx,
        anchor_date=anchor_date,
        age_days=age_days,
        mode=mode,
        confidence=confidence,
        persistence_base=persistence_base,
    )


def _load_model(model_path: Path):
    try:
        import tensorflow as tf  # type: ignore
    except Exception as exc:  # pragma: no cover - mensaje guiado para entorno local
        raise RuntimeError(
            "TensorFlow no esta disponible en el entorno local. "
            "Instala tensorflow para cargar el modelo .keras."
        ) from exc

    return tf.keras.models.load_model(model_path)


def main() -> int:
    args = parse_args()

    model_path = Path(args.model_path)
    input_csv = Path(args.input_csv)

    if not model_path.exists():
        raise FileNotFoundError(f"No se encontro el modelo: {model_path}")
    if not input_csv.exists():
        raise FileNotFoundError(f"No se encontro el CSV de entrada: {input_csv}")

    df = pd.read_csv(input_csv)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    feature_cols = [str(c) for c in args.feature_cols]
    _validate_columns(df, feature_cols)

    anchor_idx = _find_last_valid_anchor(df, feature_cols, args.input_len)
    ctx = _build_context(df, anchor_idx)

    start_idx = anchor_idx - args.input_len + 1
    x_window = (
        df.loc[start_idx : anchor_idx, feature_cols]
        .to_numpy(dtype=np.float32, copy=True)
        .reshape(1, args.input_len, len(feature_cols))
    )

    model = _load_model(model_path)
    y_res = model.predict(x_window, verbose=0)
    y_res = np.asarray(y_res, dtype=np.float32).reshape(args.horizon)

    y_persist = np.full(shape=(args.horizon,), fill_value=ctx.persistence_base, dtype=np.float32)
    y_final = np.clip(y_persist + y_res, 0.0, 1.0)

    forecast_dates = pd.date_range(ctx.anchor_date + pd.Timedelta(days=1), periods=args.horizon, freq="D")

    out_dir = Path(args.output_dir) / f"local_inference_v1_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)

    df_forecast = pd.DataFrame(
        {
            "run_date": [ctx.run_ts.date().isoformat()] * args.horizon,
            "anchor_date": [ctx.anchor_date.date().isoformat()] * args.horizon,
            "anchor_age_days": [ctx.age_days] * args.horizon,
            "mode": [ctx.mode] * args.horizon,
            "confidence": [ctx.confidence] * args.horizon,
            "forecast_date": [d.date().isoformat() for d in forecast_dates],
            "persistence_base": y_persist,
            "residual_pred": y_res,
            "wsi_pred": y_final,
        }
    )

    forecast_csv = out_dir / "forecast_7d.csv"
    df_forecast.to_csv(forecast_csv, index=False)

    summary = {
        "run_date": ctx.run_ts.date().isoformat(),
        "anchor_date": ctx.anchor_date.date().isoformat(),
        "anchor_age_days": ctx.age_days,
        "mode": ctx.mode,
        "confidence": ctx.confidence,
        "model_path": str(model_path.as_posix()),
        "input_csv": str(input_csv.as_posix()),
        "feature_cols": feature_cols,
        "input_len": args.input_len,
        "horizon": args.horizon,
        "persistence_base": ctx.persistence_base,
        "output_forecast_csv": str(forecast_csv.as_posix()),
    }

    summary_json = out_dir / "inference_summary.json"
    summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=True), encoding="utf-8")

    print("Inferencia local completada.")
    print(f"Modelo: {model_path}")
    print(f"Input:  {input_csv}")
    print(f"Anchor date: {ctx.anchor_date.date().isoformat()} (age={ctx.age_days} days)")
    print(f"Mode: {ctx.mode} | Confidence: {ctx.confidence}")
    print(f"Forecast: {forecast_csv}")
    print(f"Summary:  {summary_json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
