# scripts/diagnose_precip_fill.py
"""
Diagnóstico de relleno de precipitación para la inferencia V1.
No modifica archivos; imprime información útil para entender por qué se aplica rellenado agresivo.
"""
from datetime import datetime
import pandas as pd
from pathlib import Path
import sys

# Ensure project root is on sys.path before importing `src...` modules.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Import GEE helpers and interpolation helpers (no TF model loaded)
from src.data.fetch_gee_v2 import fetch_historical_frame_v2, GEEV2Config
from src.data.fetch_gee import initialize_gee
from src.inference.v1_realtime_inference import (
    _whittaker_interpolate,
    _fill_trailing_gap_with_kalman,
    _aggressive_trailing_fill,
)

ROOT = Path(".").resolve()
DATASET_PATH = ROOT / "experiments/v1_0_20260423_limit7/preprocessed/dataset_standardized.csv"
AOI_GEOJSON = ROOT / "data/raw/aoi.geojson"
GEE_KEY = ROOT / "secret/water-stress-476720-ee67450e54ad.json"
RUN_DATE = datetime(2026, 5, 30)  # ajusta si quieres otra fecha


def safe_print(title, v):
    print("=" * 8, title, "=" * 8)
    print(v)
    print()


def main():
    print("Diagnóstico: precipitación y rellenado (no modifica archivos).")
    if not DATASET_PATH.exists():
        print("ERROR: dataset no encontrado:", DATASET_PATH)
        return
    if not AOI_GEOJSON.exists():
        print("ERROR: AOI geojson no encontrado:", AOI_GEOJSON)
        return
    if not GEE_KEY.exists():
        print("WARNING: GEE key no encontrada; initialize_gee intentará credenciales por defecto.")

    # 1) Cargar histórico
    df_hist = pd.read_csv(DATASET_PATH)
    df_hist["date"] = pd.to_datetime(df_hist["date"], errors="coerce")
    last_hist = df_hist["date"].max()
    safe_print("hist last date", last_hist)

    # 2) Inicializar GEE y descargar GEE para window desde last_hist+1 -> RUN_DATE
    try:
        initialize_gee(key_path=str(GEE_KEY))
        cfg = GEEV2Config(history_days=max(1, (pd.Timestamp(RUN_DATE).normalize() - pd.Timestamp(last_hist).normalize()).days + 2))
        gee_rows = fetch_historical_frame_v2(aoi_geojson_path=str(AOI_GEOJSON), run_date=RUN_DATE, config=cfg, key_path=str(GEE_KEY))
        gee_df = pd.DataFrame(gee_rows)
        safe_print("GEE rows fetched", len(gee_df))
        if len(gee_df) > 0:
            gee_df["date"] = pd.to_datetime(gee_df["date"], errors="coerce")
            safe_print("GEE date min,max", (gee_df["date"].min(), gee_df["date"].max()))
            safe_print("GEE precip non-null count", int(gee_df["precipitation_mm"].notna().sum()))
    except Exception as e:
        print("ERROR descargando GEE (trace):", e)
        return

    # 3) Build combined daily range like engine._combine_and_interpolate (but keep only precipitation for quick check)
    run_date_norm = pd.Timestamp(RUN_DATE).normalize()
    date_range = pd.date_range(start=pd.Timestamp(last_hist) - pd.Timedelta(days=7), end=run_date_norm, freq="D")
    combined = pd.DataFrame({"date": date_range})
    # merge hist
    hist_subset = df_hist[["date", "precipitation_mm"]].copy()
    combined = combined.merge(hist_subset, on="date", how="left")
    # merge gee (prefer gee)
    if not gee_df.empty:
        gee_subset = gee_df[["date", "precipitation_mm"]].copy()
        combined = combined.merge(gee_subset, on="date", how="left", suffixes=("", "_gee"))
        combined["precipitation_mm"] = combined["precipitation_mm_gee"].combine_first(combined["precipitation_mm"])
        combined.drop(columns=[c for c in combined.columns if c.endswith("_gee")], inplace=True)
    combined["date"] = pd.to_datetime(combined["date"])
    combined = combined.sort_values("date").reset_index(drop=True)

    # 4) Inspect missing counts in the tail (last 60 days)
    tail_start = run_date_norm - pd.Timedelta(days=60)
    tail = combined[combined["date"] >= tail_start]
    safe_print("tail date range", (tail["date"].min(), tail["date"].max()))
    safe_print("tail precip null count", int(tail["precipitation_mm"].isna().sum()))
    safe_print("tail length", len(tail))

    # 5) Apply Whittaker + trailing fills to the precipitation series as engine does
    vals = combined["precipitation_mm"].values.astype(float)
    before_nans = int(pd.isna(vals).sum())
    vals_after_whit, large_gaps_mask = _whittaker_interpolate(vals, lam=100.0, max_gap_days=14)
    after_whit_nans = int(pd.isna(vals_after_whit).sum())
    # trailing gap detection & fill
    vals_kalman, trailing_gap = _fill_trailing_gap_with_kalman(vals_after_whit, max_gap_days=14)
    vals_final = vals_kalman.copy()
    used_aggressive = False
    aggr_gap = 0
    if trailing_gap > 14 and trailing_gap <= 35:
        vals_aggr, aggr_gap = _aggressive_trailing_fill(vals_after_whit, ceiling_days=35, recent_window=14)
        vals_final = vals_aggr
        used_aggressive = True

    final_nans = int(pd.isna(vals_final).sum())
    safe_print("precip before_nans, after_whit_nans, after_trailing(final) nans", (before_nans, after_whit_nans, final_nans))
    safe_print("trailing_gap_detected", int(trailing_gap))
    safe_print("aggressive_applied", used_aggressive)
    safe_print("aggressive_gap_length", int(aggr_gap))

    # 6) For the final 30-day window that engine would use (end = run_date - 1)
    window_end = run_date_norm - pd.Timedelta(days=1)
    window_start = window_end - pd.Timedelta(days=29)
    mask = (combined["date"] >= window_start) & (combined["date"] <= window_end)
    win = combined.loc[mask].copy().reset_index(drop=True)
    safe_print("window start,end", (window_start.date(), window_end.date()))
    safe_print("window rows", len(win))
    safe_print("window precip nulls BEFORE any interpolation", int(win["precipitation_mm"].isna().sum()))

    # run interpolation on the window alone (to count how many would be filled)
    wvals = win["precipitation_mm"].values.astype(float)
    w_before = int(pd.isna(wvals).sum())
    w_after_whit, w_large = _whittaker_interpolate(wvals, lam=100.0, max_gap_days=14)
    w_after_whit_n = int(pd.isna(w_after_whit).sum())
    w_kalman, w_trailing_gap = _fill_trailing_gap_with_kalman(w_after_whit, max_gap_days=14)
    w_final = w_kalman.copy()
    w_aggr_used = False
    w_aggr_len = 0
    if w_trailing_gap > 14 and w_trailing_gap <= 35:
        w_final_aggr, w_aggr_len = _aggressive_trailing_fill(w_after_whit, ceiling_days=35, recent_window=14)
        w_final = w_final_aggr
        w_aggr_used = True
    w_final_n = int(pd.isna(w_final).sum())
    safe_print("window before/after_whit/after_fill nans", (w_before, w_after_whit_n, w_final_n))
    safe_print("window trailing_gap", int(w_trailing_gap))
    safe_print("window aggressive_used, aggr_len", (w_aggr_used, int(w_aggr_len)))

    print("\n== Resumen breve ==\n")
    print('GEE fetched rows:', len(gee_df) if 'gee_df' in locals() else None)
    print('GEE precip non-null (total):', int(gee_df["precipitation_mm"].notna().sum()) if 'gee_df' in locals() and not gee_df.empty else None)
    print('Window start/end:', window_start.date(), window_end.date())
    print('Window precip nulls BEFORE:', w_before)
    print('Window precip nulls AFTER:', w_final_n)
    print('Window aggressive fill used:', w_aggr_used, 'aggr_len:', w_aggr_len)


if __name__ == '__main__':
    main()
