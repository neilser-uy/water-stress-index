from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Allow imports from src/
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pipeline.augmentation_v2 import AugmentationV2Config, augment_dual_inputs
from src.utils.mlflow_tracking import log_artifacts, log_metrics, start_run


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Entrenamiento v2 dual-input (historico + pronostico)")
    parser.add_argument(
        "--windows-npz",
        type=str,
        default="experiments/v2_0/preprocessed/windows.npz",
        help="Ruta a windows.npz con X_train_a, X_train_b, Y_train, X_val_a, X_val_b, Y_val",
    )
    parser.add_argument("--output-dir", type=str, default="experiments/v2_0_training")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-augmentation", action="store_true", help="Desactiva ruido gaussiano")
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--gru-units", type=int, default=64)
    return parser.parse_args()


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def _load_model_module():
    try:
        import tensorflow as tf  # type: ignore
        from tensorflow import keras  # type: ignore
    except Exception as exc:
        raise RuntimeError("TensorFlow no disponible para entrenamiento v2.") from exc
    return tf, keras


def _pick(arrays: dict[str, Any], candidates: list[str]) -> np.ndarray:
    for key in candidates:
        if key in arrays:
            return np.asarray(arrays[key])
    raise KeyError(f"No se encontro ninguna clave esperada: {candidates}")


def _load_windows(npz_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not npz_path.exists():
        raise FileNotFoundError(f"No existe windows.npz: {npz_path}")

    with np.load(npz_path, allow_pickle=False) as data:
        keys = list(data.keys())
        arrays = {k: data[k] for k in keys}

    x_train_a = _pick(arrays, ["X_train_a", "x_train_a", "X_train"])
    x_train_b = _pick(arrays, ["X_train_b", "x_train_b"])
    y_train = _pick(arrays, ["Y_train", "y_train"])

    x_val_a = _pick(arrays, ["X_val_a", "x_val_a", "X_valid_a", "x_valid_a"])
    x_val_b = _pick(arrays, ["X_val_b", "x_val_b", "X_valid_b", "x_valid_b"])
    y_val = _pick(arrays, ["Y_val", "y_val", "Y_valid", "y_valid"])

    return x_train_a, x_train_b, y_train, x_val_a, x_val_b, y_val


def _normalize_targets(y: np.ndarray, horizon: int) -> np.ndarray:
    arr = np.asarray(y, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[:, :, 0]
    if arr.ndim != 2:
        raise ValueError(f"Y debe tener shape (N, horizon) o (N, horizon, 1), recibido {arr.shape}")
    if arr.shape[1] != horizon:
        raise ValueError(f"Horizon inconsistente: esperado={horizon}, recibido={arr.shape[1]}")
    return arr


def _validate_shapes(
    x_train_a: np.ndarray,
    x_train_b: np.ndarray,
    y_train: np.ndarray,
    x_val_a: np.ndarray,
    x_val_b: np.ndarray,
    y_val: np.ndarray,
) -> None:
    if x_train_a.ndim != 3 or x_train_b.ndim != 3:
        raise ValueError(f"X_train debe ser 3D. Recibido A={x_train_a.shape}, B={x_train_b.shape}")
    if x_val_a.ndim != 3 or x_val_b.ndim != 3:
        raise ValueError(f"X_val debe ser 3D. Recibido A={x_val_a.shape}, B={x_val_b.shape}")

    if x_train_a.shape[0] != x_train_b.shape[0] or x_train_a.shape[0] != y_train.shape[0]:
        raise ValueError("Muestras train inconsistentes entre A/B/Y")
    if x_val_a.shape[0] != x_val_b.shape[0] or x_val_a.shape[0] != y_val.shape[0]:
        raise ValueError("Muestras val inconsistentes entre A/B/Y")


def build_dual_input_model(
    keras: Any,
    input_a_shape: tuple[int, int],
    input_b_shape: tuple[int, int],
    horizon: int,
    learning_rate: float,
    dropout: float,
    gru_units: int,
):
    input_a = keras.Input(shape=input_a_shape, name="historical_input")
    x_a = keras.layers.Conv1D(filters=64, kernel_size=5, activation="relu", padding="same")(input_a)
    x_a = keras.layers.Dropout(dropout)(x_a)
    x_a = keras.layers.Conv1D(filters=32, kernel_size=3, activation="relu", padding="same")(x_a)
    x_a = keras.layers.Dropout(dropout)(x_a)

    input_b = keras.Input(shape=input_b_shape, name="forecast_input")
    x_b = keras.layers.Dense(32, activation="relu")(input_b)
    x_b = keras.layers.Dropout(dropout)(x_b)
    x_b = keras.layers.LSTM(16, return_sequences=True)(x_b)

    # 30 -> 7 steps using pool size and stride 4.
    x_a = keras.layers.AveragePooling1D(pool_size=4, strides=4)(x_a)

    merged = keras.layers.Concatenate(axis=-1)([x_a, x_b])
    x = keras.layers.GRU(gru_units, return_sequences=False)(merged)
    x = keras.layers.Dropout(dropout)(x)
    x = keras.layers.Dense(128, activation="relu")(x)
    x = keras.layers.Dropout(dropout)(x)
    output = keras.layers.Dense(horizon, activation="sigmoid", name="wsi_output")(x)

    model = keras.Model(inputs=[input_a, input_b], outputs=output)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=keras.losses.MeanSquaredError(),
        metrics=[keras.metrics.MeanAbsoluteError(name="mae")],
    )
    return model


def _to_float32(*arrays: np.ndarray) -> tuple[np.ndarray, ...]:
    return tuple(np.asarray(a, dtype=np.float32) for a in arrays)


def main() -> int:
    args = parse_args()
    _set_seed(args.seed)
    tf, keras = _load_model_module()
    tf.random.set_seed(args.seed)

    windows_path = Path(args.windows_npz)
    x_train_a, x_train_b, y_train, x_val_a, x_val_b, y_val = _load_windows(windows_path)

    horizon = int(y_train.shape[1] if y_train.ndim == 2 else y_train.shape[1])
    y_train = _normalize_targets(y_train, horizon=horizon)
    y_val = _normalize_targets(y_val, horizon=horizon)

    _validate_shapes(x_train_a, x_train_b, y_train, x_val_a, x_val_b, y_val)

    x_train_a, x_train_b, y_train, x_val_a, x_val_b, y_val = _to_float32(
        x_train_a,
        x_train_b,
        y_train,
        x_val_a,
        x_val_b,
        y_val,
    )

    model = build_dual_input_model(
        keras=keras,
        input_a_shape=(x_train_a.shape[1], x_train_a.shape[2]),
        input_b_shape=(x_train_b.shape[1], x_train_b.shape[2]),
        horizon=y_train.shape[1],
        learning_rate=args.learning_rate,
        dropout=args.dropout,
        gru_units=args.gru_units,
    )

    run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.output_dir) / f"train_{run_ts}"
    model_dir = run_dir / "hybrid_dual_input_main"
    logs_dir = run_dir / "logs"
    model_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=args.patience,
            restore_best_weights=True,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=max(3, args.patience // 4),
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    aug_cfg = AugmentationV2Config()
    history_rows: list[dict[str, float]] = []

    if args.no_augmentation:
        hist = model.fit(
            [x_train_a, x_train_b],
            y_train,
            validation_data=([x_val_a, x_val_b], y_val),
            epochs=args.epochs,
            batch_size=args.batch_size,
            callbacks=callbacks,
            verbose=1,
        )
        history_df = pd.DataFrame(hist.history)
    else:
        # Manual epoch loop to re-sample augmentation each epoch.
        callback_list = keras.callbacks.CallbackList(callbacks, model=model)
        callback_list.on_train_begin()

        stop_training = False
        for epoch in range(args.epochs):
            if stop_training:
                break

            callback_list.on_epoch_begin(epoch)
            x_a_aug, x_b_aug = augment_dual_inputs(
                x_hist=x_train_a,
                x_forecast=x_train_b,
                config=aug_cfg,
                seed=args.seed + epoch,
            )

            hist = model.fit(
                [x_a_aug, x_b_aug],
                y_train,
                validation_data=([x_val_a, x_val_b], y_val),
                epochs=1,
                batch_size=args.batch_size,
                verbose=1,
            )
            row = {k: float(v[-1]) for k, v in hist.history.items()}
            history_rows.append(row)

            callback_list.on_epoch_end(epoch, logs=row)
            stop_training = bool(getattr(model, "stop_training", False))

        callback_list.on_train_end()
        history_df = pd.DataFrame(history_rows)

    model_path = model_dir / "model.keras"
    model.save(model_path)

    history_csv = model_dir / "history.csv"
    history_json = model_dir / "training_history.json"
    history_df.to_csv(history_csv, index=False)
    history_json.write_text(history_df.to_json(orient="records", indent=2), encoding="utf-8")

    summary = {
        "windows_npz": str(windows_path.as_posix()),
        "run_dir": str(run_dir.as_posix()),
        "model_path": str(model_path.as_posix()),
        "train_shape_a": list(x_train_a.shape),
        "train_shape_b": list(x_train_b.shape),
        "val_shape_a": list(x_val_a.shape),
        "val_shape_b": list(x_val_b.shape),
        "target_shape": list(y_train.shape),
        "epochs_requested": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "augmentation_enabled": not args.no_augmentation,
        "dropout": args.dropout,
        "gru_units": args.gru_units,
    }
    summary_path = run_dir / "training_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=True), encoding="utf-8")

    final_metrics: dict[str, float] = {}
    for metric_name in ["loss", "mae", "val_loss", "val_mae"]:
        if metric_name in history_df.columns:
            series = history_df[metric_name].dropna()
            if len(series) > 0:
                final_metrics[f"final_{metric_name}"] = float(series.iloc[-1])
                final_metrics[f"best_{metric_name}"] = float(series.min())

    project_root = Path(__file__).resolve().parents[1]
    with start_run(
        project_root=project_root,
        experiment_name="water-stress-training-v2",
        run_name=f"train_v2_{run_ts}",
        params={
            "windows_npz": str(windows_path.as_posix()),
            "epochs_requested": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "augmentation_enabled": not args.no_augmentation,
            "dropout": args.dropout,
            "gru_units": args.gru_units,
            "seed": args.seed,
            "horizon": int(y_train.shape[1]),
            "train_samples": int(x_train_a.shape[0]),
            "val_samples": int(x_val_a.shape[0]),
            "input_len": int(x_train_a.shape[1]),
            "feature_dim": int(x_train_a.shape[2]),
        },
        tags={
            "project": "water-stress",
            "pipeline": "v2_dual_input",
            "model_family": "cnn1d_lstm_gru",
        },
    ):
        log_metrics(final_metrics)
        log_artifacts(
            [model_path, history_csv, history_json, summary_path],
            artifact_path="training_outputs",
        )

    print("Entrenamiento v2 completado")
    print(f"Modelo: {model_path}")
    print(f"History CSV: {history_csv}")
    print(f"Summary: {summary_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
