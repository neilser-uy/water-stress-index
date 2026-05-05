"""
Congela artefactos de una corrida en un snapshot inmutable dentro de experiments/.

Uso:
    pipenv run python scripts/freeze_experiment.py --experiment-id v1_0_20260423_limit7
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path


COPY_PAIRS: list[tuple[str, str]] = [
    ("results/datasets/preprocessed/dataset_with_wsi.csv", "preprocessed/dataset_with_wsi.csv"),
    ("results/datasets/preprocessed/dataset_standardized.csv", "preprocessed/dataset_standardized.csv"),
    ("results/datasets/preprocessed/windows.npz", "preprocessed/windows.npz"),
    ("results/datasets/preprocessed/scaler_stats.json", "preprocessed/scaler_stats.json"),
    ("results/datasets/preprocessed/scalers.pkl", "preprocessed/scalers.pkl"),
    ("results/baselines/baseline_results.csv", "baselines/baseline_results.csv"),
    ("results/baselines/persistencia_predictions.png", "baselines/persistencia_predictions.png"),
    ("results/baselines/seasonal_naive_7_predictions.png", "baselines/seasonal_naive_7_predictions.png"),
    ("results/logs/preprocess_20260423_160649.log", "logs/preprocess_20260423_160649.log"),
    ("results/logs/baselines_20260423_160832.log", "logs/baselines_20260423_160832.log"),
    (
        "results/logs/data_quality_pretraining_20260423_160852.log",
        "logs/data_quality_pretraining_20260423_160852.log",
    ),
    ("results/diagnostics/wsi_jump_analysis_report.txt", "diagnostics/wsi_jump_analysis_report.txt"),
    ("results/diagnostics/wsi_jump_daily_flags.csv", "diagnostics/wsi_jump_daily_flags.csv"),
    ("results/diagnostics/wsi_jump_group_summary.csv", "diagnostics/wsi_jump_group_summary.csv"),
    (
        "results/diagnostics/wsi_jump_transition_summary.csv",
        "diagnostics/wsi_jump_transition_summary.csv",
    ),
    ("results/diagnostics/wsi_jump_thresholds.json", "diagnostics/wsi_jump_thresholds.json"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Congelar snapshot de artefactos en experiments/")
    parser.add_argument(
        "--experiment-id",
        type=str,
        default="v1_0_20260423_limit7",
        help="ID del experimento (se usara como nombre de carpeta).",
    )
    parser.add_argument(
        "--repo-root",
        type=str,
        default=str(Path(__file__).resolve().parents[1]),
        help="Ruta raiz del repositorio.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Sobrescribe snapshot existente si ya existe.",
    )
    return parser.parse_args()


def ensure_dirs(exp_root: Path) -> None:
    for rel_dir in ["preprocessed", "baselines", "logs", "diagnostics", "manifest"]:
        (exp_root / rel_dir).mkdir(parents=True, exist_ok=True)


def copy_artifacts(repo_root: Path, exp_root: Path) -> None:
    for src_rel, dst_rel in COPY_PAIRS:
        src = repo_root / src_rel
        dst = exp_root / dst_rel
        if not src.exists():
            raise FileNotFoundError(f"Falta artefacto requerido: {src}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def read_baseline_metrics(repo_root: Path) -> tuple[float, float, float, float]:
    csv_path = repo_root / "results/baselines/baseline_results.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"No se encontro baseline_results.csv: {csv_path}")

    persist_test: dict[str, str] | None = None
    seasonal_test: dict[str, str] | None = None

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("Baseline") == "Persistencia" and row.get("Split") == "Test":
                persist_test = row
            if row.get("Baseline") == "Seasonal_Naive_7" and row.get("Split") == "Test":
                seasonal_test = row

    if persist_test is None:
        raise ValueError("No se encontro fila Baseline=Persistencia, Split=Test en baseline_results.csv")
    if seasonal_test is None:
        raise ValueError("No se encontro fila Baseline=Seasonal_Naive_7, Split=Test en baseline_results.csv")

    return (
        float(persist_test["MAE_global"]),
        float(persist_test["RMSE_global"]),
        float(seasonal_test["MAE_global"]),
        float(seasonal_test["RMSE_global"]),
    )


def write_manifest(exp_root: Path, experiment_id: str, metrics: tuple[float, float, float, float]) -> None:
    persist_mae, persist_rmse, seasonal_mae, seasonal_rmse = metrics

    manifest = {
        "experiment_id": experiment_id,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "thesis_version": "1.0",
        "freeze_purpose": "Snapshot inmutable pre-entrenamiento",
        "source_root": "results/",
        "policy": {
            "feature_impute_limit": 7,
            "target_max_reconstruction_gap_days": 5,
            "split_train_end": "2024-01-01",
            "split_val_end": "2025-01-01",
            "split_test_start": "2025-01-02",
        },
        "dataset_summary": {
            "rows_total": 2279,
            "windows_shape_X": "(918, 30, 9)",
            "windows_shape_y": "(918, 7, 1)",
            "split_windows": {"train": 707, "val": 143, "test": 68},
        },
        "baseline_summary": {
            "persistence_test_mae": persist_mae,
            "persistence_test_rmse": persist_rmse,
            "seasonal_naive_7_test_mae": seasonal_mae,
            "seasonal_naive_7_test_rmse": seasonal_rmse,
            "official_reference": "Persistencia",
        },
        "logs_used": [
            "preprocess_20260423_160649.log",
            "baselines_20260423_160832.log",
            "data_quality_pretraining_20260423_160852.log",
        ],
    }

    manifest_path = exp_root / "manifest/manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=True), encoding="utf-8")

    exp_readme = (
        "# Experimento congelado v1.0 (limit=7)\n\n"
        "Este snapshot contiene artefactos inmutables para entrenamiento y trazabilidad.\n\n"
        "## Estructura\n"
        "- preprocessed/: dataset y ventanas usados por entrenamiento\n"
        "- baselines/: resultados y graficos de baseline\n"
        "- logs/: logs exactos de la corrida congelada\n"
        "- diagnostics/: diagnosticos de estabilidad WSI\n"
        "- manifest/: metadatos y huellas de integridad\n\n"
        "## Referencia\n"
        "- Baseline oficial: Persistencia\n"
        f"- MAE test referencia: {persist_mae:.6f}\n"
    )
    (exp_root / "README.md").write_text(exp_readme, encoding="utf-8")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_hashes(exp_root: Path) -> None:
    hash_file = exp_root / "manifest/sha256sums.txt"
    lines: list[str] = []

    for file_path in sorted(p for p in exp_root.rglob("*") if p.is_file()):
        if file_path == hash_file:
            continue
        rel = file_path.relative_to(exp_root).as_posix()
        lines.append(f"{sha256_file(file_path)}  {rel}")

    hash_file.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    repo_root = Path(args.repo_root).resolve()
    if not repo_root.exists():
        raise FileNotFoundError(f"Repo root no existe: {repo_root}")

    exp_root = repo_root / "experiments" / args.experiment_id

    if exp_root.exists() and not args.force:
        raise FileExistsError(
            f"El snapshot ya existe: {exp_root}. Usa --force para sobrescribir."
        )

    if exp_root.exists() and args.force:
        shutil.rmtree(exp_root)

    ensure_dirs(exp_root)
    copy_artifacts(repo_root, exp_root)
    metrics = read_baseline_metrics(repo_root)
    write_manifest(exp_root, args.experiment_id, metrics)
    write_hashes(exp_root)

    total_files = sum(1 for p in exp_root.rglob("*") if p.is_file())
    print(f"Snapshot creado en: {exp_root}")
    print(f"Archivos totales: {total_files}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
