from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Mapping

try:
    import mlflow  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    mlflow = None  # type: ignore


def _coerce_scalar(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (bool, int, float, str)):
        return value
    if hasattr(value, "item"):
        try:
            scalar = value.item()
            if isinstance(scalar, (bool, int, float, str)):
                return scalar
        except Exception:
            pass
    return str(value)


def _normalize_mapping(data: Mapping[str, Any] | None) -> dict[str, Any]:
    normalized: dict[str, Any] = {}
    if not data:
        return normalized
    for key, value in data.items():
        normalized[str(key)] = _coerce_scalar(value)
    return normalized


def is_available() -> bool:
    return mlflow is not None


def default_tracking_uri(project_root: Path) -> str:
    env_uri = os.getenv("MLFLOW_TRACKING_URI")
    if env_uri:
        return env_uri
    return (project_root / "results" / "mlruns").resolve().as_uri()


def default_experiment_name(fallback_name: str) -> str:
    return os.getenv("MLFLOW_EXPERIMENT_NAME", fallback_name)


@contextmanager
def start_run(
    project_root: Path,
    experiment_name: str,
    run_name: str,
    params: Mapping[str, Any] | None = None,
    tags: Mapping[str, Any] | None = None,
):
    if mlflow is None:
        yield None
        return

    mlflow.set_tracking_uri(default_tracking_uri(project_root))
    mlflow.set_experiment(default_experiment_name(experiment_name))

    with mlflow.start_run(run_name=run_name):
        if params:
            mlflow.log_params(_normalize_mapping(params))
        if tags:
            mlflow.set_tags(_normalize_mapping(tags))
        yield mlflow


def log_metrics(metrics: Mapping[str, Any]) -> None:
    if mlflow is None:
        return
    for key, value in metrics.items():
        coerced = _coerce_scalar(value)
        if coerced is None:
            continue
        try:
            mlflow.log_metric(str(key), float(coerced))
        except Exception:
            continue


def log_artifact(path: str | Path, artifact_path: str | None = None) -> None:
    if mlflow is None:
        return
    file_path = Path(path)
    if not file_path.exists():
        return
    mlflow.log_artifact(str(file_path), artifact_path=artifact_path)


def log_artifacts(paths: Iterable[str | Path], artifact_path: str | None = None) -> None:
    if mlflow is None:
        return
    for path in paths:
        log_artifact(path, artifact_path=artifact_path)
