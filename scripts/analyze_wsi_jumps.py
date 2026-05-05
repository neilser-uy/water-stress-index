"""
Analisis estadistico de saltos de WSI y su relacion con fuente/ faltantes satelitales.

Objetivo
- Detectar saltos abruptos de WSI en serie diaria.
- Evaluar si se asocian con:
    1) etiqueta de fuente en WSI_source (esquema antiguo o nuevo)
    2) cambios de fuente (transiciones entre etiquetas)
  3) faltantes satelitales en indices espectrales

Entrada esperada
- results/datasets/preprocessed/dataset_with_wsi.csv

Salidas
- results/diagnostics/wsi_jump_daily_flags.csv
- results/diagnostics/wsi_jump_group_summary.csv
- results/diagnostics/wsi_jump_transition_summary.csv
- results/diagnostics/wsi_jump_thresholds.json
- results/diagnostics/wsi_jump_analysis_report.txt
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_INPUT = "results/datasets/preprocessed/dataset_with_wsi.csv"
DEFAULT_OUTPUT_DIR = "results/diagnostics"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analiza saltos abruptos de WSI y su asociacion con fallback.")
    parser.add_argument("--input-csv", type=str, default=DEFAULT_INPUT, help="Ruta a dataset_with_wsi.csv")
    parser.add_argument("--output-dir", type=str, default=DEFAULT_OUTPUT_DIR, help="Directorio de salida")
    parser.add_argument(
        "--abrupt-mode",
        type=str,
        default="hybrid",
        choices=["hybrid", "q95", "mad3"],
        help="Regla para definir salto abrupto",
    )
    parser.add_argument(
        "--satellite-cols",
        nargs="+",
        default=["NDVI", "GNDVI", "EVI", "SAVI", "NDMI", "MSI", "NDWI_McFeeters", "NBR"],
        help="Columnas satelitales para marcar faltantes",
    )
    return parser.parse_args()


def _safe_bool(series: pd.Series) -> pd.Series:
    return series.fillna(False).astype(bool)


def _two_proportion_ztest(x1: int, n1: int, x0: int, n0: int) -> tuple[float, float]:
    """Normal approximation z-test for difference in proportions (two-sided)."""
    if n1 == 0 or n0 == 0:
        return float("nan"), float("nan")

    p1 = x1 / n1
    p0 = x0 / n0
    p = (x1 + x0) / (n1 + n0)
    se = math.sqrt(max(p * (1.0 - p) * (1.0 / n1 + 1.0 / n0), 1e-15))
    z = (p1 - p0) / se
    # p-value bilateral usando funcion error
    p_value = math.erfc(abs(z) / math.sqrt(2.0))
    return z, p_value


def _odds_ratio(a: int, b: int, c: int, d: int) -> float:
    """Odds ratio con correccion de Haldane-Anscombe para evitar division por cero."""
    a_c = a + 0.5
    b_c = b + 0.5
    c_c = c + 0.5
    d_c = d + 0.5
    return (a_c * d_c) / (b_c * c_c)


def load_and_prepare(input_csv: Path, satellite_cols: list[str]) -> pd.DataFrame:
    if not input_csv.exists():
        raise FileNotFoundError(f"No existe archivo de entrada: {input_csv}")

    df = pd.read_csv(input_csv)

    required_cols = {"date", "WSI", "WSI_source"}
    missing = required_cols.difference(df.columns)
    if missing:
        raise ValueError(f"Faltan columnas requeridas: {sorted(missing)}")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.sort_values("date").reset_index(drop=True)
    df = df[df["date"].notna()].copy()

    # Convertir WSI a numerico y filtrar nulos
    df["WSI"] = pd.to_numeric(df["WSI"], errors="coerce")
    df = df[df["WSI"].notna()].copy()

    sat_cols_present = [c for c in satellite_cols if c in df.columns]
    if not sat_cols_present:
        raise ValueError("No se encontro ninguna columna satelital en el CSV para evaluar faltantes.")

    # Dia con faltante satelital si TODOS los indices satelitales estan en NaN ese dia
    df["sat_missing_today"] = df[sat_cols_present].isna().all(axis=1)

    # Features de salto
    df["wsi_prev"] = df["WSI"].shift(1)
    df["source_prev"] = df["WSI_source"].shift(1)
    df["delta_wsi"] = df["WSI"] - df["wsi_prev"]
    df["abs_delta_wsi"] = df["delta_wsi"].abs()

    source_values = set(df["WSI_source"].dropna().astype(str).unique().tolist())

    # Compatibilidad con ambos esquemas de etiquetas:
    # - Antiguo: full_observation / climate_fallback / missing
    # - Nuevo: observed / reconstructed_short_gap / missing_long_gap
    if "reconstructed_short_gap" in source_values:
        focus_label = "reconstructed_short_gap"
        focus_today_col = "reconstructed_today"
        focus_related_col = "reconstructed_related"
    else:
        focus_label = "climate_fallback"
        focus_today_col = "fallback_today"
        focus_related_col = "fallback_related"

    df[focus_today_col] = df["WSI_source"].eq(focus_label)
    df[f"{focus_today_col}_prev"] = df["source_prev"].eq(focus_label)
    df[focus_related_col] = _safe_bool(df[focus_today_col] | df[f"{focus_today_col}_prev"])

    # Grupos adicionales centrados en transiciones hacia/desde la etiqueta foco.
    df["transition_to_focus"] = (
        df["WSI_source"].eq(focus_label)
        & df["source_prev"].notna()
        & (~df["source_prev"].eq(focus_label))
    )
    df["transition_from_focus"] = (
        (~df["WSI_source"].eq(focus_label))
        & df["source_prev"].eq(focus_label)
    )

    df["source_focus_label"] = focus_label
    df["source_focus_today_col"] = focus_today_col
    df["source_focus_related_col"] = focus_related_col

    df["source_changed"] = (df["WSI_source"] != df["source_prev"]) & df["source_prev"].notna()
    df["source_transition"] = np.where(
        df["source_prev"].notna(),
        df["source_prev"].astype(str) + " -> " + df["WSI_source"].astype(str),
        "START",
    )

    df["sat_missing_prev"] = df["sat_missing_today"].shift(1).fillna(False)
    df["sat_missing_related"] = _safe_bool(df["sat_missing_today"] | df["sat_missing_prev"])

    return df


def compute_abrupt_thresholds(abs_delta: pd.Series) -> dict[str, float]:
    vals = abs_delta.dropna().to_numpy(dtype=float)
    if vals.size == 0:
        raise ValueError("No hay valores de abs_delta_wsi para calcular umbrales.")

    q95 = float(np.quantile(vals, 0.95))
    q99 = float(np.quantile(vals, 0.99))
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    robust_sigma = float(1.4826 * mad)
    thr_mad3 = float(med + 3.0 * robust_sigma)
    thr_hybrid = float(max(q95, thr_mad3))

    return {
        "q95": q95,
        "q99": q99,
        "median_abs_delta": med,
        "mad_abs_delta": mad,
        "robust_sigma": robust_sigma,
        "thr_mad3": thr_mad3,
        "thr_hybrid": thr_hybrid,
    }


def choose_threshold(thresholds: dict[str, float], mode: str) -> float:
    if mode == "q95":
        return thresholds["q95"]
    if mode == "mad3":
        return thresholds["thr_mad3"]
    return thresholds["thr_hybrid"]


def group_association(df: pd.DataFrame, group_col: str, abrupt_col: str = "is_abrupt") -> dict[str, float]:
    grp_true = _safe_bool(df[group_col])
    abrupt = _safe_bool(df[abrupt_col])

    n1 = int(grp_true.sum())
    n0 = int((~grp_true).sum())
    x1 = int((abrupt & grp_true).sum())
    x0 = int((abrupt & (~grp_true)).sum())

    rate1 = x1 / n1 if n1 else float("nan")
    rate0 = x0 / n0 if n0 else float("nan")

    rr = (rate1 / rate0) if (n1 and n0 and rate0 > 0) else float("nan")

    a = x1
    b = n1 - x1
    c = x0
    d = n0 - x0
    oratio = _odds_ratio(a, b, c, d) if (n1 and n0) else float("nan")

    z, pval = _two_proportion_ztest(x1, n1, x0, n0)

    return {
        "group": group_col,
        "n_true": n1,
        "n_false": n0,
        "abrupt_true": x1,
        "abrupt_false": x0,
        "abrupt_rate_true": rate1,
        "abrupt_rate_false": rate0,
        "risk_ratio_true_vs_false": rr,
        "odds_ratio_true_vs_false": oratio,
        "z_score": z,
        "p_value_approx": pval,
    }


def build_transition_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    transitions = df["source_transition"].value_counts(dropna=False)

    for transition, n in transitions.items():
        mask = df["source_transition"] == transition
        abrupt_rate = float(df.loc[mask, "is_abrupt"].mean()) if n > 0 else float("nan")
        avg_abs_delta = float(df.loc[mask, "abs_delta_wsi"].mean()) if n > 0 else float("nan")
        rows.append(
            {
                "source_transition": transition,
                "count": int(n),
                "abrupt_rate": abrupt_rate,
                "mean_abs_delta": avg_abs_delta,
            }
        )

    out = pd.DataFrame(rows).sort_values(["abrupt_rate", "count"], ascending=[False, False])
    return out.reset_index(drop=True)


def build_report_text(
    thresholds: dict[str, float],
    selected_threshold: float,
    abrupt_mode: str,
    df: pd.DataFrame,
    assoc_rows: list[dict[str, float]],
) -> str:
    n = len(df)
    abrupt_count = int(df["is_abrupt"].sum())
    abrupt_rate = float(df["is_abrupt"].mean()) if n else float("nan")

    lines = []
    lines.append("ANALISIS DE SALTOS WSI Y FUENTE")
    lines.append("=" * 60)
    lines.append(f"Filas analizadas (con WSI valido): {n}")
    lines.append(f"Saltos abruptos detectados: {abrupt_count} ({abrupt_rate:.2%})")
    lines.append("")

    lines.append("Umbrales de salto (abs_delta_wsi):")
    lines.append(f"- q95: {thresholds['q95']:.6f}")
    lines.append(f"- q99: {thresholds['q99']:.6f}")
    lines.append(f"- mediana: {thresholds['median_abs_delta']:.6f}")
    lines.append(f"- MAD: {thresholds['mad_abs_delta']:.6f}")
    lines.append(f"- thr_mad3: {thresholds['thr_mad3']:.6f}")
    lines.append(f"- thr_hybrid: {thresholds['thr_hybrid']:.6f}")
    lines.append(f"- Umbral seleccionado ({abrupt_mode}): {selected_threshold:.6f}")
    lines.append("")

    lines.append("Asociacion con variables de interes (abrupt_rate_true vs abrupt_rate_false):")
    for row in assoc_rows:
        rate_true = row['abrupt_rate_true']
        rate_false = row['abrupt_rate_false']
        rr = row['risk_ratio_true_vs_false']
        oratio = row['odds_ratio_true_vs_false']
        z = row['z_score']
        pval = row['p_value_approx']

        rate_true_txt = f"{rate_true:.2%}" if pd.notna(rate_true) else "NA"
        rate_false_txt = f"{rate_false:.2%}" if pd.notna(rate_false) else "NA"
        rr_txt = f"{rr:.3f}" if pd.notna(rr) else "NA"
        or_txt = f"{oratio:.3f}" if pd.notna(oratio) else "NA"
        z_txt = f"{z:.3f}" if pd.notna(z) else "NA"
        p_txt = f"{pval:.6f}" if pd.notna(pval) else "NA"

        lines.append(
            f"- {row['group']}: {rate_true_txt} vs {rate_false_txt}; "
            f"RR={rr_txt}; OR={or_txt}; z={z_txt}; p~{p_txt}"
        )

    lines.append("")
    lines.append("Interpretacion rapida:")
    lines.append("- RR > 1 implica mayor probabilidad de salto abrupto en el grupo TRUE.")
    lines.append("- p aproximado pequeno sugiere asociacion no aleatoria (aproximacion normal).")
    lines.append("- Validar tambien magnitud practica del efecto, no solo p-value.")

    return "\n".join(lines)


def main() -> int:
    args = parse_args()

    input_csv = Path(args.input_csv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_and_prepare(input_csv=input_csv, satellite_cols=list(args.satellite_cols))

    # Excluir la primera fila de cambios (no tiene previo)
    analysis_df = df[df["abs_delta_wsi"].notna()].copy()

    thresholds = compute_abrupt_thresholds(analysis_df["abs_delta_wsi"])
    selected_thr = choose_threshold(thresholds, args.abrupt_mode)

    analysis_df["is_abrupt"] = analysis_df["abs_delta_wsi"] >= selected_thr
    analysis_df["is_extreme_q99"] = analysis_df["abs_delta_wsi"] >= thresholds["q99"]

    focus_today_col = str(analysis_df["source_focus_today_col"].iloc[0])
    focus_related_col = str(analysis_df["source_focus_related_col"].iloc[0])
    focus_label = str(analysis_df["source_focus_label"].iloc[0])

    assoc_targets = [
        focus_today_col,
        focus_related_col,
        "source_changed",
        "transition_to_focus",
        "transition_from_focus",
        "sat_missing_today",
        "sat_missing_related",
    ]

    assoc_rows = [group_association(analysis_df, g, abrupt_col="is_abrupt") for g in assoc_targets]
    assoc_df = pd.DataFrame(assoc_rows)

    transition_df = build_transition_summary(analysis_df)

    report_text = build_report_text(
        thresholds=thresholds,
        selected_threshold=selected_thr,
        abrupt_mode=args.abrupt_mode,
        df=analysis_df,
        assoc_rows=assoc_rows,
    )

    report_text += (
        "\n\n"
        f"Esquema detectado: etiqueta foco='{focus_label}' "
        f"(columnas {focus_today_col}, {focus_related_col})."
    )

    # Guardar salidas
    daily_csv = output_dir / "wsi_jump_daily_flags.csv"
    group_csv = output_dir / "wsi_jump_group_summary.csv"
    transition_csv = output_dir / "wsi_jump_transition_summary.csv"
    thresholds_json = output_dir / "wsi_jump_thresholds.json"
    report_txt = output_dir / "wsi_jump_analysis_report.txt"

    analysis_df.to_csv(daily_csv, index=False)
    assoc_df.to_csv(group_csv, index=False)
    transition_df.to_csv(transition_csv, index=False)

    payload = dict(thresholds)
    payload["selected_mode"] = args.abrupt_mode
    payload["selected_threshold"] = selected_thr
    thresholds_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    report_txt.write_text(report_text, encoding="utf-8")

    # Resumen por consola
    print(report_text)
    print("\nArchivos generados:")
    print(f"- {daily_csv}")
    print(f"- {group_csv}")
    print(f"- {transition_csv}")
    print(f"- {thresholds_json}")
    print(f"- {report_txt}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
