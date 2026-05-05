from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

# Allow imports from src/
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data import (
    ForecastV2Config,
    GEEV2Config,
    fetch_forecast_frame_v2,
    fetch_historical_frame_v2,
)
from src.pipeline.build_inputs_v2 import (
    InputBuilderV2Config,
    build_forecast_input,
    build_historical_input,
    save_input_snapshots,
    validate_dual_inputs,
)
from src.pipeline.whittaker_v2 import WhittakerV2Config, interpolate_with_quality_flags


DEFAULT_HISTORICAL_COLS = [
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

DEFAULT_FORECAST_COLS = [
    "precip_mm_forecast",
    "temp_mean_c",
    "temp_max_c",
    "temp_min_c",
    "wind_speed_ms",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inferencia v2 on-demand (dual-input, 7 dias)")
    parser.add_argument("--aoi-geojson", type=str, default="data/raw/aoi.geojson")
    parser.add_argument("--model-path", type=str, default=None, help="Ruta al modelo .keras dual-input v2")
    parser.add_argument(
        "--train-output-dir",
        type=str,
        default="experiments/v2_0_training",
        help="Directorio de corridas train_* para auto-detectar el ultimo modelo si no se pasa --model-path",
    )
    parser.add_argument("--run-date", type=str, default=None, help="Fecha de corrida YYYY-MM-DD (default: hoy)")
    parser.add_argument("--output-dir", type=str, default="results/inference")

    parser.add_argument("--historical-days", type=int, default=30)
    parser.add_argument("--horizon", type=int, default=7)

    parser.add_argument("--cloud-perc", type=int, default=40)
    parser.add_argument("--s2-scale", type=int, default=10)
    parser.add_argument("--chirps-scale", type=int, default=1000)

    parser.add_argument("--whittaker-lambda", type=float, default=100.0)
    parser.add_argument("--whittaker-iterations", type=int, default=3)
    parser.add_argument("--large-gap-threshold", type=int, default=15)

    parser.add_argument("--historical-scaler", type=str, default=None)
    parser.add_argument("--forecast-scaler", type=str, default=None)

    return parser.parse_args()


def _resolve_run_date(run_date: str | None) -> date:
    if run_date is None:
        return date.today()
    return datetime.strptime(run_date, "%Y-%m-%d").date()


def _load_model(model_path: Path):
    try:
        import tensorflow as tf  # type: ignore
    except Exception as exc:
        raise RuntimeError("TensorFlow no esta disponible para cargar el modelo v2.") from exc

    return tf.keras.models.load_model(model_path)


def _resolve_model_path(explicit_model_path: str | None, train_output_dir: str) -> Path:
    if explicit_model_path:
        model_path = Path(explicit_model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"No se encontro modelo v2: {model_path}")
        return model_path

    train_root = Path(train_output_dir)
    if not train_root.exists():
        raise FileNotFoundError(
            "No se especifico --model-path y no existe --train-output-dir para auto-deteccion: "
            f"{train_root}"
        )

    runs = sorted(
        [p for p in train_root.glob("train_*") if p.is_dir()],
        key=lambda p: p.name,
        reverse=True,
    )
    for run in runs:
        candidate = run / "hybrid_dual_input_main" / "model.keras"
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        "No se encontro model.keras en corridas train_* dentro de "
        f"{train_root}. Pasa --model-path manualmente."
    )


def _summarize_quality(hist_df: pd.DataFrame, forecast_df: pd.DataFrame) -> dict:
    hist_quality_cols = [c for c in hist_df.columns if c.endswith("_quality")]
    quality_summary = {}
    for col in hist_quality_cols:
        vals = pd.to_numeric(hist_df[col], errors="coerce")
        quality_summary[col] = {
            "observed_count": int((vals == 1).sum()),
            "interpolated_count": int((vals == 0).sum()),
            "large_gap_count": int((vals == 2).sum()),
        }

    forecast_sources = []
    if "forecast_source" in forecast_df.columns:
        forecast_sources = [str(v) for v in forecast_df["forecast_source"].dropna().unique().tolist()]

    forecast_conf_mean = None
    if "forecast_confidence" in forecast_df.columns:
        conf_vals = pd.to_numeric(forecast_df["forecast_confidence"], errors="coerce")
        if not conf_vals.isna().all():
            forecast_conf_mean = float(conf_vals.mean())

    forecast_availability = None
    if "forecast_available" in forecast_df.columns:
        avail = pd.to_numeric(forecast_df["forecast_available"], errors="coerce")
        if not avail.isna().all():
            forecast_availability = float(avail.mean())

    return {
        "historical_quality": quality_summary,
        "forecast_sources": forecast_sources,
        "forecast_confidence_mean": forecast_conf_mean,
        "forecast_availability_mean": forecast_availability,
    }


def main() -> int:
    args = parse_args()

    run_day = _resolve_run_date(args.run_date)

    model_path = _resolve_model_path(
        explicit_model_path=args.model_path,
        train_output_dir=args.train_output_dir,
    )

    gee_cfg = GEEV2Config(
        max_cloud_cover=args.cloud_perc,
        s2_scale_m=args.s2_scale,
        chirps_scale_m=args.chirps_scale,
        history_days=max(args.historical_days, 35),
    )
    forecast_cfg = ForecastV2Config(horizon_days=args.horizon)
    wh_cfg = WhittakerV2Config(
        lam=args.whittaker_lambda,
        iterations=args.whittaker_iterations,
        large_gap_threshold=args.large_gap_threshold,
    )
    input_cfg = InputBuilderV2Config(
        historical_days=args.historical_days,
        forecast_horizon_days=args.horizon,
    )

    historical_raw = fetch_historical_frame_v2(
        aoi_geojson_path=args.aoi_geojson,
        run_date=run_day,
        config=gee_cfg,
    )
    forecast_raw = fetch_forecast_frame_v2(
        aoi_geojson_path=args.aoi_geojson,
        run_date=run_day,
        config=forecast_cfg,
    )

    historical_interp = interpolate_with_quality_flags(
        df=historical_raw,
        columns=DEFAULT_HISTORICAL_COLS,
        config=wh_cfg,
    )
    forecast_interp = interpolate_with_quality_flags(
        df=forecast_raw,
        columns=DEFAULT_FORECAST_COLS,
        config=wh_cfg,
    )

    input_a = build_historical_input(
        historical_df=historical_interp,
        run_date=run_day,
        feature_cols=DEFAULT_HISTORICAL_COLS + ["NDVI_quality"],
        config=input_cfg,
        scaler_path=args.historical_scaler,
    )
    input_b = build_forecast_input(
        forecast_df=forecast_interp,
        run_date=run_day,
        feature_cols=[
            "precip_mm_forecast",
            "temp_mean_c",
            "temp_max_c",
            "temp_min_c",
            "wind_speed_ms",
            "forecast_confidence",
        ],
        config=input_cfg,
        scaler_path=args.forecast_scaler,
    )

    validate_dual_inputs(input_a=input_a, input_b=input_b)

    model = _load_model(model_path)
    pred = model.predict([input_a, input_b], verbose=0)
    pred = np.asarray(pred, dtype=np.float32).reshape(-1)

    if len(pred) < args.horizon:
        raise RuntimeError(f"Salida del modelo insuficiente: {len(pred)} < {args.horizon}")

    y_pred = np.clip(pred[: args.horizon], 0.0, 1.0)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.output_dir) / f"inference_v2_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)

    snap_path = save_input_snapshots(out_dir, input_a=input_a, input_b=input_b)

    forecast_dates = pd.date_range(start=pd.Timestamp(run_day) + pd.Timedelta(days=1), periods=args.horizon, freq="D")

    forecast_source = "unknown"
    if "forecast_source" in forecast_interp.columns:
        non_null_sources = forecast_interp["forecast_source"].dropna()
        if not non_null_sources.empty:
            forecast_source = str(non_null_sources.iloc[0])

    anchor_date = pd.to_datetime(historical_interp["date"], errors="coerce").max()
    anchor_iso = anchor_date.date().isoformat() if pd.notna(anchor_date) else run_day.isoformat()
    gee_age_days = int((pd.Timestamp(run_day) - pd.Timestamp(anchor_date)).days) if pd.notna(anchor_date) else None

    conf_series = pd.to_numeric(forecast_interp.get("forecast_confidence"), errors="coerce")
    if conf_series.isna().all():
        conf_values = [None] * args.horizon
    else:
        conf_values = conf_series.head(args.horizon).tolist()

    avail_series = pd.to_numeric(forecast_interp.get("forecast_available"), errors="coerce")
    if avail_series.isna().all():
        avail_values = [None] * args.horizon
    else:
        avail_values = avail_series.head(args.horizon).tolist()

    df_pred = pd.DataFrame(
        {
            "run_date": [run_day.isoformat()] * args.horizon,
            "anchor_date": [anchor_iso] * args.horizon,
            "forecast_date": [d.date().isoformat() for d in forecast_dates],
            "wsi_pred": y_pred,
            "model_version": ["v2"] * args.horizon,
            "forecast_source": [forecast_source] * args.horizon,
            "forecast_confidence": conf_values,
            "forecast_available": avail_values,
        }
    )

    forecast_csv = out_dir / "forecast_7d.csv"
    df_pred.to_csv(forecast_csv, index=False)

    quality_summary = _summarize_quality(hist_df=historical_interp, forecast_df=forecast_interp)

    summary = {
        "run_date": run_day.isoformat(),
        "anchor_date": anchor_iso,
        "model_path": str(model_path.as_posix()),
        "aoi_geojson": str(Path(args.aoi_geojson).as_posix()),
        "input_a_shape": list(input_a.shape),
        "input_b_shape": list(input_b.shape),
        "horizon": args.horizon,
        "historical_days": args.historical_days,
        "gee_age_days": gee_age_days,
        "whittaker_lambda": args.whittaker_lambda,
        "forecast_source": forecast_source,
        "forecast_csv": str(forecast_csv.as_posix()),
        "input_snapshot": str(snap_path.as_posix()),
        "forecast_confidence_mean": quality_summary.get("forecast_confidence_mean"),
    }

    quality_report = {
        "run_date": run_day.isoformat(),
        "sources": {
            "historical": "GEE/CHIRPS",
            "forecast": quality_summary.get("forecast_sources", []),
        },
        "gee_age_days": gee_age_days,
        "forecast_availability_mean": quality_summary.get("forecast_availability_mean"),
        "historical_quality": quality_summary.get("historical_quality", {}),
    }

    summary_path = out_dir / "inference_summary.json"
    quality_path = out_dir / "data_quality_report.json"

    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=True), encoding="utf-8")
    quality_path.write_text(json.dumps(quality_report, indent=2, ensure_ascii=True), encoding="utf-8")

    print("Inferencia v2 completada")
    print(f"Modelo: {model_path}")
    print(f"Forecast: {forecast_csv}")
    print(f"Summary: {summary_path}")
    print(f"Quality: {quality_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
