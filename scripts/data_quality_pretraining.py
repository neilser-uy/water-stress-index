"""
Chequeo de calidad previo a entrenamiento.

Reporta:
- Cobertura de columnas clave y target WSI
- Conteo de fuentes de WSI (full_observation / climate_fallback / missing)
- Distribucion basica de WSI
- Claves y shapes dentro de windows.npz
- Conteo de ventanas y split temporal train/val/test

Uso:
  pipenv run python scripts/data_quality_pretraining.py
"""

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


def setup_logging() -> logging.Logger:
    log_dir = Path('results/logs')
    log_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = log_dir / f'data_quality_pretraining_{timestamp}.log'

    logger = logging.getLogger('data_quality_pretraining')
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    file_handler = logging.FileHandler(log_file, mode='w', encoding='utf-8')
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    logger.info('Logging configurado: %s', log_file)
    return logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Chequeo de calidad pre-entrenamiento')
    parser.add_argument('--preprocessed-dir', type=str, default='results/datasets/preprocessed')
    parser.add_argument('--dataset-with-wsi', type=str, default='dataset_with_wsi.csv')
    parser.add_argument('--windows-file', type=str, default='windows.npz')
    parser.add_argument('--train-end', type=str, default='2024-01-01')
    parser.add_argument('--val-end', type=str, default='2025-01-01')
    return parser.parse_args()


def log_missing_ratios(logger: logging.Logger, df: pd.DataFrame, cols: list[str]) -> None:
    total = len(df)
    logger.info('Filas dataset: %d', total)
    for col in cols:
        if col not in df.columns:
            logger.warning('Columna faltante: %s', col)
            continue
        missing = int(df[col].isna().sum())
        ratio = (missing / total * 100.0) if total else 0.0
        logger.info('Missing %s: %d/%d (%.2f%%)', col, missing, total, ratio)


def log_wsi_distribution(logger: logging.Logger, df: pd.DataFrame) -> None:
    if 'WSI' not in df.columns:
        logger.warning('No existe columna WSI')
        return

    wsi = pd.to_numeric(df['WSI'], errors='coerce').dropna()
    if wsi.empty:
        logger.warning('WSI sin valores validos')
        return

    logger.info('WSI stats: min=%.4f p10=%.4f p25=%.4f p50=%.4f p75=%.4f p90=%.4f max=%.4f mean=%.4f',
                float(wsi.min()),
                float(wsi.quantile(0.10)),
                float(wsi.quantile(0.25)),
                float(wsi.quantile(0.50)),
                float(wsi.quantile(0.75)),
                float(wsi.quantile(0.90)),
                float(wsi.max()),
                float(wsi.mean()))

    bins = {
        'low_0_0.2': int(((wsi >= 0.0) & (wsi < 0.2)).sum()),
        'moderate_0.2_0.5': int(((wsi >= 0.2) & (wsi < 0.5)).sum()),
        'high_0.5_0.75': int(((wsi >= 0.5) & (wsi < 0.75)).sum()),
        'critical_0.75_1.0': int(((wsi >= 0.75) & (wsi <= 1.0)).sum()),
    }
    logger.info('WSI bins: %s', bins)


def log_wsi_sources(logger: logging.Logger, df: pd.DataFrame) -> None:
    if 'WSI_source' not in df.columns:
        logger.warning('No existe columna WSI_source')
        return
    counts = df['WSI_source'].fillna('missing').value_counts(dropna=False).to_dict()
    logger.info('WSI_source counts: %s', counts)


def inspect_windows(logger: logging.Logger, windows_path: Path) -> dict:
    if not windows_path.exists():
        raise FileNotFoundError(f'No existe archivo windows: {windows_path}')

    data = np.load(windows_path, allow_pickle=True)
    keys = list(data.keys())
    logger.info('windows.npz keys: %s', keys)

    shapes = {}
    for key in keys:
        arr = data[key]
        shapes[key] = arr.shape
        logger.info('windows[%s].shape = %s', key, arr.shape)

    x_shape = data['X'].shape if 'X' in data else None
    y_shape = data['y'].shape if 'y' in data else None

    if x_shape and y_shape:
        logger.info('Window counts: N_X=%d N_y=%d', x_shape[0], y_shape[0])

    if 'window_pct_imputed_days' in data:
        ratios = pd.Series(data['window_pct_imputed_days']).astype(float)
        if len(ratios) > 0:
            logger.info(
                'window_pct_imputed_days stats: min=%.4f p50=%.4f p75=%.4f p90=%.4f max=%.4f mean=%.4f',
                float(ratios.min()),
                float(ratios.quantile(0.50)),
                float(ratios.quantile(0.75)),
                float(ratios.quantile(0.90)),
                float(ratios.max()),
                float(ratios.mean()),
            )

    if 'window_max_consecutive_imputed_days' in data:
        runs = pd.Series(data['window_max_consecutive_imputed_days']).astype(float)
        if len(runs) > 0:
            logger.info(
                'window_max_consecutive_imputed_days stats: min=%.1f p50=%.1f p75=%.1f p90=%.1f max=%.1f mean=%.2f',
                float(runs.min()),
                float(runs.quantile(0.50)),
                float(runs.quantile(0.75)),
                float(runs.quantile(0.90)),
                float(runs.max()),
                float(runs.mean()),
            )

    if 'rejected_nan_count' in data:
        logger.info('Rejected windows (NaN): %d', int(data['rejected_nan_count'][0]))
    if 'rejected_quality_count' in data:
        logger.info('Rejected windows (quality thresholds): %d', int(data['rejected_quality_count'][0]))

    return {
        'keys': keys,
        'shapes': shapes,
        'data': data,
    }


def log_temporal_split_from_end_dates(
    logger: logging.Logger,
    data: np.lib.npyio.NpzFile,
    train_end: str,
    val_end: str,
) -> None:
    if 'end_dates' not in data:
        logger.warning('No existe end_dates en windows.npz')
        return

    end_dates = pd.to_datetime(pd.Series(data['end_dates']).astype(str), errors='coerce')
    train_end_ts = pd.Timestamp(train_end)
    val_end_ts = pd.Timestamp(val_end)

    train_n = int((end_dates <= train_end_ts).sum())
    val_n = int(((end_dates > train_end_ts) & (end_dates <= val_end_ts)).sum())
    test_n = int((end_dates > val_end_ts).sum())

    logger.info('Split temporal (por end_dates): train=%d val=%d test=%d', train_n, val_n, test_n)


def main() -> int:
    args = parse_args()
    logger = setup_logging()

    pre_dir = Path(args.preprocessed_dir)
    dataset_path = pre_dir / args.dataset_with_wsi
    windows_path = pre_dir / args.windows_file

    if not pre_dir.exists():
        logger.error('No existe directorio preprocessed: %s', pre_dir)
        return 1
    if not dataset_path.exists():
        logger.error('No existe dataset_with_wsi: %s', dataset_path)
        return 1

    logger.info('Leyendo dataset: %s', dataset_path)
    df = pd.read_csv(dataset_path)

    key_cols = ['date', 'NDVI', 'NDMI', 'MSI', 'precipitation_mm', 'P30', 'WSI', 'WSI_source']
    log_missing_ratios(logger, df, key_cols)
    log_wsi_sources(logger, df)
    log_wsi_distribution(logger, df)

    logger.info('Inspeccionando windows: %s', windows_path)
    win_info = inspect_windows(logger, windows_path)
    log_temporal_split_from_end_dates(logger, win_info['data'], args.train_end, args.val_end)

    logger.info('Chequeo pre-entrenamiento completado.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
