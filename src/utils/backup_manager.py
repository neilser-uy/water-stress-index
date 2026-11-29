from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterable


DEFAULT_BACKUP_ITEMS: tuple[str, ...] = (
    "results/datasets/water_stress_dataset.csv",
    "results/datasets/water_stress_dataset_with_forecast.csv",
    "results/datasets/preprocessed/dataset_with_wsi.csv",
    "results/datasets/preprocessed/dataset_standardized.csv",
    "results/datasets/preprocessed/windows.npz",
    "results/datasets/preprocessed/scaler_stats.json",
    "results/datasets/preprocessed/scalers.pkl",
    "results/forecast_v1_latest.json",
    "results/baselines/baseline_results.csv",
    "results/diagnostics/wsi_jump_analysis_report.txt",
    "results/diagnostics/wsi_jump_daily_flags.csv",
    "results/diagnostics/wsi_jump_group_summary.csv",
    "results/diagnostics/wsi_jump_thresholds.json",
    "results/diagnostics/wsi_jump_transition_summary.csv",
    "experiments/v1_0_20260423_limit7/README.md",
    "experiments/v1_0_20260423_limit7/manifest/manifest.json",
    "experiments/v1_0_20260423_limit7/manifest/sha256sums.txt",
    "experiments/v1_0_20260423_limit7/preprocessed/dataset_with_wsi.csv",
    "experiments/v1_0_20260423_limit7/preprocessed/dataset_standardized.csv",
    "experiments/v1_0_20260423_limit7/preprocessed/windows.npz",
    "experiments/v1_0_20260423_limit7/preprocessed/scaler_stats.json",
    "experiments/v1_0_20260423_limit7/preprocessed/scalers.pkl",
    "experiments/v1_0_20260424_training_final/train_20260424_180213/run_metadata.json",
    "experiments/v1_0_20260424_training_final/train_20260424_180213/model_comparison_summary.csv",
    "experiments/v1_0_20260424_training_final/train_20260424_180213/results_section_hybrid_residual.txt",
    "experiments/v1_0_20260424_training_final/train_20260424_180213/hybrid_residual_main/cnn1d_gru_residual.keras",
    "experiments/v1_0_20260424_training_final/train_20260424_180213/hybrid_residual_main/history_hybrid_residual.csv",
    "experiments/v1_0_20260424_training_final/train_20260424_180213/hybrid_residual_main/metrics_hybrid_residual.json",
    "experiments/v1_0_20260424_training_final/train_20260424_180213/hybrid_residual_main/predictions_test_hybrid_residual.npz",
    "experiments/v2_0_20260501_training_final/train_20260501/metadata_v2.json",
    "experiments/v2_0_20260501_training_final/train_20260501/modelo_v2_actual.keras",
    "results/inference/local_inference_v1_20260427_161351/forecast_7d.csv",
    "results/inference/local_inference_v1_20260427_161351/inference_summary.json",
)


@dataclass(frozen=True)
class BackupItem:
    relative_path: str
    source_path: Path
    backup_path: Path
    sha256: str
    size_bytes: int


@dataclass(frozen=True)
class BackupManifest:
    backup_id: str
    created_at: str
    repo_root: str
    backup_root: str
    items: list[BackupItem] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "backup_id": self.backup_id,
            "created_at": self.created_at,
            "repo_root": self.repo_root,
            "backup_root": self.backup_root,
            "item_count": len(self.items),
            "items": [
                {
                    "relative_path": item.relative_path,
                    "source_path": str(item.source_path.as_posix()),
                    "backup_path": str(item.backup_path.as_posix()),
                    "sha256": item.sha256,
                    "size_bytes": item.size_bytes,
                }
                for item in self.items
            ],
        }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ensure_inside_root(path: Path, root: Path) -> None:
    try:
        path.resolve().relative_to(root.resolve())
    except Exception as exc:
        raise ValueError(f"Path outside repo root: {path}") from exc


def _iter_existing_paths(repo_root: Path, relative_paths: Iterable[str]) -> list[Path]:
    existing_paths: list[Path] = []
    for relative_path in relative_paths:
        source_path = repo_root / relative_path
        _ensure_inside_root(source_path, repo_root)
        if source_path.exists():
            existing_paths.append(source_path)
    return existing_paths


def default_backup_paths(repo_root: Path) -> list[Path]:
    return _iter_existing_paths(repo_root, DEFAULT_BACKUP_ITEMS)


def create_backup_snapshot(
    repo_root: Path,
    backup_root: Path,
    backup_id: str,
    source_paths: Iterable[Path],
    strict: bool = True,
) -> BackupManifest:
    repo_root = repo_root.resolve()
    backup_root = backup_root.resolve()
    snapshot_root = backup_root / backup_id
    snapshot_root.mkdir(parents=True, exist_ok=False)

    items: list[BackupItem] = []
    missing: list[str] = []

    for source_path in source_paths:
        source_path = source_path.resolve()
        _ensure_inside_root(source_path, repo_root)
        if not source_path.exists():
            missing.append(str(source_path.relative_to(repo_root).as_posix()))
            continue

        relative_path = source_path.relative_to(repo_root).as_posix()
        backup_path = snapshot_root / relative_path
        backup_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, backup_path)
        items.append(
            BackupItem(
                relative_path=relative_path,
                source_path=source_path,
                backup_path=backup_path,
                sha256=sha256_file(backup_path),
                size_bytes=backup_path.stat().st_size,
            )
        )

    if strict and missing:
        shutil.rmtree(snapshot_root, ignore_errors=True)
        raise FileNotFoundError(
            "Missing required source artifacts for backup: " + ", ".join(sorted(missing))
        )

    manifest = BackupManifest(
        backup_id=backup_id,
        created_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        repo_root=str(repo_root.as_posix()),
        backup_root=str(backup_root.as_posix()),
        items=items,
    )

    manifest_path = snapshot_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest.to_dict(), indent=2, ensure_ascii=True), encoding="utf-8")

    hashes_path = snapshot_root / "sha256sums.txt"
    hashes_lines = [f"{item.sha256}  {item.relative_path}" for item in items]
    hashes_path.write_text("\n".join(hashes_lines) + "\n", encoding="utf-8")

    readme_path = snapshot_root / "README.md"
    readme_path.write_text(
        "# Backup snapshot\n\n"
        "Snapshot inmutable de artefactos críticos para recuperación y trazabilidad.\n\n"
        f"- backup_id: {backup_id}\n"
        f"- created_at: {manifest.created_at}\n"
        f"- items: {len(items)}\n",
        encoding="utf-8",
    )

    return manifest


def load_backup_manifest(snapshot_root: Path) -> dict:
    manifest_path = snapshot_root / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"No manifest found in backup snapshot: {manifest_path}")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def restore_backup_snapshot(
    snapshot_root: Path,
    repo_root: Path,
    overwrite: bool = False,
) -> list[Path]:
    snapshot_root = snapshot_root.resolve()
    repo_root = repo_root.resolve()
    manifest = load_backup_manifest(snapshot_root)
    restored_paths: list[Path] = []

    items = manifest.get("items", [])
    if not isinstance(items, list) or not items:
        raise ValueError(f"Backup manifest does not contain items: {snapshot_root}")

    for item in items:
        if not isinstance(item, dict):
            continue
        relative_path = str(item.get("relative_path", "")).strip()
        if not relative_path:
            continue

        source_path = snapshot_root / relative_path
        target_path = repo_root / relative_path

        _ensure_inside_root(target_path, repo_root)
        if not source_path.exists():
            raise FileNotFoundError(f"Backup file missing: {source_path}")

        if target_path.exists() and not overwrite:
            raise FileExistsError(
                f"Target already exists and overwrite is disabled: {target_path}"
            )

        target_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, target_path)
        restored_paths.append(target_path)

    return restored_paths


def find_latest_snapshot(backup_root: Path) -> Path:
    backup_root = backup_root.resolve()
    if not backup_root.exists():
        raise FileNotFoundError(f"Backup root not found: {backup_root}")

    candidates = [p for p in backup_root.iterdir() if p.is_dir() and (p / "manifest.json").exists()]
    if not candidates:
        raise FileNotFoundError(f"No backup snapshots found in: {backup_root}")

    return sorted(candidates, key=lambda p: p.name)[-1]


def choose_model_path(snapshot_root: Path) -> Path | None:
    manifest = load_backup_manifest(snapshot_root)
    for item in manifest.get("items", []):
        if not isinstance(item, dict):
            continue
        relative_path = str(item.get("relative_path", ""))
        if relative_path.endswith((".keras", ".h5")):
            candidate = snapshot_root / relative_path
            if candidate.exists():
                return candidate
    return None
