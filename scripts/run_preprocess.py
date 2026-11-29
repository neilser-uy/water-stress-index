"""
Ejecutor de preprocesamiento para RF-7 y RF-9.

Flujo:
1. Carga CSV integrado (historico o historico+forecast)
2. Calcula percentiles historicos estacionales y target WSI
3. Estandariza columnas seleccionadas
4. Construye ventanas temporales (X, y)
5. Guarda artefactos para entrenamiento/inferencia

Uso ejemplo:
    pipenv run python scripts/run_preprocess.py \
      --input-csv results/datasets/water_stress_dataset.csv \
    --target-cols WSI \
            --input-len 30 --pred-len 7
"""

import argparse
import json
import logging
import pickle
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Permite imports desde src/
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pipeline.preprocess import make_time_windows_with_quality, save_npz
from src.pipeline.target import add_wsi_target
from src.utils.mlflow_tracking import log_artifacts, log_metrics, start_run


DEFAULT_FEATURE_COLS = [
    'NDVI',
    'GNDVI',
    'EVI',
    'SAVI',
    'NDMI',
    'MSI',
    'NDWI_McFeeters',
    'NBR',
    'precipitation_mm',
]


def setup_logging() -> logging.Logger:
    """Configura logging para corrida de preprocesamiento."""
    log_dir = Path('results/logs')
    log_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = log_dir / f'preprocess_{timestamp}.log'

    logger = logging.getLogger('preprocess_runner')
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    file_handler = logging.FileHandler(log_file, mode='w', encoding='utf-8')
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    logger.info('Logging configurado para preprocess')
    logger.info('Archivo de log: %s', log_file)
    return logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Preprocesamiento: estandarizacion + ventanas temporales')
    parser.add_argument(
        '--input-csv',
        type=str,
        default='results/datasets/water_stress_dataset.csv',
        help='Ruta al CSV de entrada.',
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='results/datasets/preprocessed',
        help='Directorio donde se guardaran artefactos.',
    )
    parser.add_argument(
        '--feature-cols',
        nargs='+',
        default=DEFAULT_FEATURE_COLS,
        help='Columnas de features para estandarizar y construir X.',
    )
    parser.add_argument(
        '--target-cols',
        nargs='+',
        default=['WSI'],
        help='Columnas objetivo para construir y.',
    )
    parser.add_argument('--input-len', type=int, default=30, help='Longitud de ventana de entrada.')
    parser.add_argument('--pred-len', type=int, default=7, help='Horizonte de prediccion.')
    parser.add_argument('--step', type=int, default=1, help='Stride de ventanas deslizantes.')
    parser.add_argument('--train-end', type=str, default='2024-01-01', help='Fecha fin de train (inclusive).')
    parser.add_argument('--val-end', type=str, default='2025-01-01', help='Fecha fin de validacion (inclusive).')
    parser.add_argument('--feature-impute-limit', type=int, default=7, help='Maximo de dias consecutivos para interpolacion de features.')
    parser.add_argument('--max-imputed-days-ratio', type=float, default=0.20, help='Maximo ratio de dias imputados permitidos por ventana.')
    parser.add_argument('--max-consecutive-imputed-days', type=int, default=5, help='Maximo de dias imputados consecutivos permitidos por ventana.')
    parser.add_argument('--seasonal-window-days', type=int, default=7, help='Ventana estacional +-dias para percentiles.')
    parser.add_argument('--seasonal-fallback-window-days', type=int, default=14, help='Ventana fallback +-dias si hay poca muestra.')
    parser.add_argument('--seasonal-min-samples', type=int, default=5, help='Muestra minima para percentil estacional.')
    parser.add_argument('--precip-window-days', type=int, default=30, help='Dias para acumulado de precipitacion P30.')
    parser.add_argument('--p-low', type=float, default=0.60, help='Umbral inferior de confort en p_P30.')
    parser.add_argument('--p-high', type=float, default=0.80, help='Umbral superior de confort en p_P30.')
    parser.add_argument('--gamma', type=float, default=2.0, help='Exponente de castigo por deficit.')
    parser.add_argument('--delta', type=float, default=2.0, help='Exponente de castigo por exceso.')
    parser.add_argument('--deficit-scale', type=float, default=1.0, help='Escala del castigo por deficit (analoga a lambda).')
    parser.add_argument('--lambda-excess', type=float, default=0.5, help='Escala del castigo por exceso.')
    parser.add_argument('--alpha', type=float, default=0.40, help='Peso de C_P en WSI.')
    parser.add_argument('--ndmi-weight', type=float, default=0.45, help='Peso de NDMI en C_V.')
    parser.add_argument('--msi-weight', type=float, default=0.30, help='Peso de MSI en C_V.')
    parser.add_argument('--ndvi-weight', type=float, default=0.25, help='Peso de NDVI en C_V.')
    parser.add_argument(
        '--target-max-reconstruction-gap-days',
        type=int,
        default=5,
        help='Maximo de dias consecutivos para reconstruccion lineal de NDVI/NDMI/MSI en target.',
    )
    parser.add_argument(
        '--disable-climate-fallback',
        action='store_true',
        help='Desactiva fallback climatico cuando faltan indices de vegetacion.',
    )
    return parser.parse_args()


def validate_columns(df: pd.DataFrame, cols: list[str], label: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f'Faltan columnas para {label}: {missing}')


def save_scaler_metadata(scalers: dict, output_dir: Path) -> None:
    """Guarda scalers (pickle) y estadisticas basicas (json)."""
    scaler_pkl = output_dir / 'scalers.pkl'
    with open(scaler_pkl, 'wb') as f:
        pickle.dump(scalers, f)

    stats = {}
    for col, scaler in scalers.items():
        stats[col] = {
            'mean': float(scaler.mean_[0]),
            'scale': float(scaler.scale_[0]),
            'var': float(scaler.var_[0]),
        }

    stats_json = output_dir / 'scaler_stats.json'
    stats_json.write_text(json.dumps(stats, indent=2), encoding='utf-8')


def impute_feature_gaps(
    df: pd.DataFrame,
    feature_cols: list[str],
    date_col: str,
    impute_limit: int,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, pd.Series]:
    """Impute feature gaps with bounded time interpolation and return daily imputation flag."""
    out = df.copy()
    out = out.sort_values(date_col).reset_index(drop=True)

    sat_cols = [col for col in feature_cols if col != 'precipitation_mm' and col in out.columns]
    if not sat_cols:
        logger.warning('No se detectaron columnas satelitales para imputar.')
        return out, pd.Series([False] * len(out), index=out.index)

    out_indexed = out.set_index(date_col)
    originally_missing = out_indexed[sat_cols].isna()

    for col in sat_cols:
        out_indexed[col] = (
            pd.to_numeric(out_indexed[col], errors='coerce')
            .interpolate(method='time', limit=impute_limit, limit_direction='forward')
        )

    after_missing = out_indexed[sat_cols].isna()
    imputed_cells = originally_missing & (~after_missing)
    daily_imputed_flag = imputed_cells.any(axis=1)

    out = out_indexed.reset_index()
    logger.info(
        'Imputacion satelital aplicada: sat_cols=%d, impute_limit=%d, dias_con_algun_relleno=%d',
        len(sat_cols),
        impute_limit,
        int(daily_imputed_flag.sum()),
    )
    return out, daily_imputed_flag.reset_index(drop=True)


def _split_temporal(df: pd.DataFrame, train_end: str, val_end: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_end_ts = pd.Timestamp(train_end)
    val_end_ts = pd.Timestamp(val_end)
    if val_end_ts <= train_end_ts:
        raise ValueError(f'val_end ({val_end}) debe ser mayor que train_end ({train_end}).')

    df_train = df[df['date'] <= train_end_ts].copy()
    df_val = df[(df['date'] > train_end_ts) & (df['date'] <= val_end_ts)].copy()
    df_test = df[df['date'] > val_end_ts].copy()
    return df_train, df_val, df_test


def _fit_scalers_train(df_train: pd.DataFrame, feature_cols: list[str], logger: logging.Logger) -> dict[str, StandardScaler]:
    scalers: dict[str, StandardScaler] = {}
    for col in feature_cols:
        scaler = StandardScaler()
        vals = pd.to_numeric(df_train[col], errors='coerce').to_numpy(dtype=float)
        mask = ~pd.isna(vals)
        if int(mask.sum()) == 0:
            logger.warning('Columna %s sin datos validos en TRAIN para estandarizar.', col)
            continue
        scaler.fit(vals[mask].reshape(-1, 1))
        scalers[col] = scaler
    return scalers


def _apply_scalers(df_part: pd.DataFrame, feature_cols: list[str], scalers: dict[str, StandardScaler]) -> pd.DataFrame:
    out = df_part.copy()
    for col in feature_cols:
        if col not in scalers:
            continue
        vals = pd.to_numeric(out[col], errors='coerce').to_numpy(dtype=float)
        mask = ~pd.isna(vals)
        if int(mask.sum()) == 0:
            continue
        vals_scaled = vals.copy()
        vals_scaled[mask] = scalers[col].transform(vals[mask].reshape(-1, 1)).ravel()
        out[col] = vals_scaled
    return out


def main() -> int:
    args = parse_args()
    logger = setup_logging()

    input_csv = Path(args.input_csv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_csv.exists():
        logger.error('No existe input CSV: %s', input_csv)
        return 1

    logger.info('Cargando CSV: %s', input_csv)
    df = pd.read_csv(input_csv)

    if 'date' not in df.columns:
        logger.error("El CSV no tiene columna 'date'.")
        return 1

    validate_columns(df, args.feature_cols, 'features')

    # Asegurar orden temporal y tipos numericos
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df = df.sort_values('date').reset_index(drop=True)

    numeric_cols = list(dict.fromkeys(args.feature_cols + ['NDVI', 'NDMI', 'MSI', 'precipitation_mm']))
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    logger.info('Calculando target WSI con politica de regimen unico y reconstruccion de huecos cortos...')
    use_climate_fallback = False
    logger.info(
        'Politica de faltantes WSI: sin WSI=C_P fallback, max_gap_reconstruccion=%d',
        args.target_max_reconstruction_gap_days,
    )
    df = add_wsi_target(
        df,
        date_col='date',
        precip_col='precipitation_mm',
        precip_window_days=args.precip_window_days,
        seasonal_window_days=args.seasonal_window_days,
        seasonal_fallback_window_days=args.seasonal_fallback_window_days,
        seasonal_min_samples=args.seasonal_min_samples,
        p_low=args.p_low,
        p_high=args.p_high,
        gamma=args.gamma,
        delta=args.delta,
        deficit_scale=args.deficit_scale,
        lambda_excess=args.lambda_excess,
        alpha=args.alpha,
        ndmi_weight=args.ndmi_weight,
        msi_weight=args.msi_weight,
        ndvi_weight=args.ndvi_weight,
        target_max_reconstruction_gap_days=args.target_max_reconstruction_gap_days,
        use_climate_fallback=use_climate_fallback,
        custom_logger=logger,
    )

    wsi_csv = output_dir / 'dataset_with_wsi.csv'
    df.to_csv(wsi_csv, index=False)
    logger.info('CSV enriquecido con WSI guardado: %s', wsi_csv)

    validate_columns(df, args.target_cols, 'targets')

    logger.info('Filas cargadas: %d', len(df))

    logger.info(
        'Split temporal anti-leakage: train<=%s, val<=%s, test>%s',
        args.train_end,
        args.val_end,
        args.val_end,
    )
    df_train, df_val, df_test = _split_temporal(df, train_end=args.train_end, val_end=args.val_end)
    if len(df_train) == 0:
        logger.error('Split invalido: TRAIN quedo vacio. Revisa --train-end/--val-end.')
        return 1

    logger.info('Filas por split: train=%d val=%d test=%d', len(df_train), len(df_val), len(df_test))

    split_frames: list[tuple[str, pd.DataFrame]] = [
        ('train', df_train),
        ('val', df_val),
        ('test', df_test),
    ]
    imputed_parts: list[tuple[str, pd.DataFrame]] = []

    for split_name, split_df in split_frames:
        if len(split_df) == 0:
            continue
        logger.info('Imputando features (%s): forward-only, limit=%d', split_name, args.feature_impute_limit)
        split_imputed, daily_imputed_flag = impute_feature_gaps(
            df=split_df,
            feature_cols=list(args.feature_cols),
            date_col='date',
            impute_limit=args.feature_impute_limit,
            logger=logger,
        )
        reconstructed_flag = (
            split_imputed['WSI_source'].eq('reconstructed_short_gap')
            if 'WSI_source' in split_imputed.columns
            else pd.Series([False] * len(split_imputed))
        )
        split_imputed['is_satellite_imputed_day'] = (daily_imputed_flag.values | reconstructed_flag.values)
        split_imputed['is_valid_target_day'] = (
            split_imputed['WSI_source'].isin(['observed', 'reconstructed_short_gap'])
            if 'WSI_source' in split_imputed.columns
            else pd.Series([False] * len(split_imputed))
        )
        split_imputed['dataset_split'] = split_name
        imputed_parts.append((split_name, split_imputed))

    train_imputed = dict(imputed_parts).get('train')
    if train_imputed is None or len(train_imputed) == 0:
        logger.error('No se pudo construir TRAIN imputado para ajustar scaler.')
        return 1

    logger.info('Estandarizando sin leakage: fit scaler SOLO en TRAIN; transform en VAL/TEST.')
    scalers = _fit_scalers_train(train_imputed, list(args.feature_cols), logger)
    standardized_parts: list[tuple[str, pd.DataFrame]] = []
    for split_name, split_df in imputed_parts:
        split_std = _apply_scalers(split_df, list(args.feature_cols), scalers)
        standardized_parts.append((split_name, split_std))

    df_std = pd.concat([part for _, part in standardized_parts], axis=0, ignore_index=True)
    df_std = df_std.sort_values('date').reset_index(drop=True)

    logger.info(
        'Dias marcados como imputados/reconstruidos en features satelitales: %d/%d (%.2f%%)',
        int(df_std['is_satellite_imputed_day'].sum()),
        len(df_std),
        (float(df_std['is_satellite_imputed_day'].mean()) * 100.0) if len(df_std) else 0.0,
    )
    if 'is_valid_target_day' in df_std.columns:
        logger.info(
            'Dias validos para target (observed + reconstructed_short_gap): %d/%d (%.2f%%)',
            int(df_std['is_valid_target_day'].sum()),
            len(df_std),
            (float(df_std['is_valid_target_day'].mean()) * 100.0) if len(df_std) else 0.0,
        )

    standardized_csv = output_dir / 'dataset_standardized.csv'
    df_std.to_csv(standardized_csv, index=False)
    logger.info('CSV estandarizado guardado: %s', standardized_csv)

    save_scaler_metadata(scalers, output_dir)
    logger.info('Scalers guardados en: %s', output_dir)

    logger.info(
        'Construyendo ventanas: input_len=%d, pred_len=%d, step=%d',
        args.input_len,
        args.pred_len,
        args.step,
    )
    X_parts = []
    y_parts = []
    end_dates_parts = []
    pct_parts = []
    run_parts = []
    rejected_nan_total = 0
    rejected_quality_total = 0
    rejected_invalid_day_total = 0

    for split_name, split_df in standardized_parts:
        if len(split_df) < (args.input_len + args.pred_len):
            logger.warning('Split %s insuficiente para ventanas: filas=%d', split_name, len(split_df))
            continue
        X_i, y_i, end_dates_i, meta_i = make_time_windows_with_quality(
            df=split_df,
            feature_cols=args.feature_cols,
            target_cols=args.target_cols,
            input_len=args.input_len,
            pred_len=args.pred_len,
            step=args.step,
            quality_flag_col='is_satellite_imputed_day',
            valid_day_col='is_valid_target_day',
            max_imputed_days_ratio=args.max_imputed_days_ratio,
            max_consecutive_imputed_days=args.max_consecutive_imputed_days,
        )
        logger.info('Ventanas aceptadas (%s): %d', split_name, X_i.shape[0])
        if X_i.shape[0] > 0:
            X_parts.append(X_i)
            y_parts.append(y_i)
            end_dates_parts.extend(end_dates_i)
            pct_parts.append(meta_i['window_pct_imputed_days'])
            run_parts.append(meta_i['window_max_consecutive_imputed_days'])
        rejected_nan_total += int(meta_i['rejected_nan_count'][0])
        rejected_quality_total += int(meta_i['rejected_quality_count'][0])
        rejected_invalid_day_total += int(meta_i['rejected_invalid_day_count'][0])

    if X_parts:
        X = np.concatenate(X_parts, axis=0)
        y = np.concatenate(y_parts, axis=0)
    else:
        X = np.empty((0, args.input_len, len(args.feature_cols)))
        y = np.empty((0, args.pred_len, len(args.target_cols)))

    window_meta = {
        'window_pct_imputed_days': np.concatenate(pct_parts, axis=0) if pct_parts else np.array([], dtype=float),
        'window_max_consecutive_imputed_days': np.concatenate(run_parts, axis=0) if run_parts else np.array([], dtype=int),
        'rejected_nan_count': np.array([rejected_nan_total], dtype=int),
        'rejected_quality_count': np.array([rejected_quality_total], dtype=int),
        'rejected_invalid_day_count': np.array([rejected_invalid_day_total], dtype=int),
    }
    end_dates = end_dates_parts

    windows_path = output_dir / 'windows.npz'
    save_npz(
        str(windows_path),
        X=X,
        y=y,
        end_dates=pd.Series(end_dates, dtype='datetime64[ns]').astype(str).to_numpy(),
        feature_cols=pd.Series(args.feature_cols, dtype='string').to_numpy(),
        target_cols=pd.Series(args.target_cols, dtype='string').to_numpy(),
        window_pct_imputed_days=window_meta['window_pct_imputed_days'],
        window_max_consecutive_imputed_days=window_meta['window_max_consecutive_imputed_days'],
        rejected_nan_count=window_meta['rejected_nan_count'],
        rejected_quality_count=window_meta['rejected_quality_count'],
        rejected_invalid_day_count=window_meta['rejected_invalid_day_count'],
    )

    preprocess_summary = {
        'input_csv': str(input_csv.as_posix()),
        'output_dir': str(output_dir.as_posix()),
        'rows_total': int(len(df)),
        'rows_train': int(len(df_train)),
        'rows_val': int(len(df_val)),
        'rows_test': int(len(df_test)),
        'windows_x_shape_0': int(X.shape[0]),
        'windows_x_shape_1': int(X.shape[1]) if X.ndim >= 2 else 0,
        'windows_x_shape_2': int(X.shape[2]) if X.ndim >= 3 else 0,
        'windows_y_shape_0': int(y.shape[0]),
        'windows_y_shape_1': int(y.shape[1]) if y.ndim >= 2 else 0,
        'windows_y_shape_2': int(y.shape[2]) if y.ndim >= 3 else 0,
        'feature_cols': len(args.feature_cols),
        'target_cols': len(args.target_cols),
        'feature_impute_limit': args.feature_impute_limit,
        'max_imputed_days_ratio': args.max_imputed_days_ratio,
        'max_consecutive_imputed_days': args.max_consecutive_imputed_days,
        'rejected_nan_total': int(rejected_nan_total),
        'rejected_quality_total': int(rejected_quality_total),
        'rejected_invalid_day_total': int(rejected_invalid_day_total),
    }

    preprocess_summary_path = output_dir / 'preprocess_summary.json'
    preprocess_summary_path.write_text(json.dumps(preprocess_summary, indent=2, ensure_ascii=True), encoding='utf-8')

    project_root = Path(__file__).resolve().parents[1]
    with start_run(
        project_root=project_root,
        experiment_name='water-stress-preprocess',
        run_name=f'preprocess_{datetime.now().strftime("%Y%m%d_%H%M%S")}',
        params={
            'input_csv': str(input_csv.as_posix()),
            'output_dir': str(output_dir.as_posix()),
            'input_len': args.input_len,
            'pred_len': args.pred_len,
            'step': args.step,
            'train_end': args.train_end,
            'val_end': args.val_end,
            'feature_impute_limit': args.feature_impute_limit,
            'max_imputed_days_ratio': args.max_imputed_days_ratio,
            'max_consecutive_imputed_days': args.max_consecutive_imputed_days,
            'seasonal_window_days': args.seasonal_window_days,
            'seasonal_fallback_window_days': args.seasonal_fallback_window_days,
            'seasonal_min_samples': args.seasonal_min_samples,
            'precip_window_days': args.precip_window_days,
            'p_low': args.p_low,
            'p_high': args.p_high,
            'gamma': args.gamma,
            'delta': args.delta,
            'deficit_scale': args.deficit_scale,
            'lambda_excess': args.lambda_excess,
            'alpha': args.alpha,
            'ndmi_weight': args.ndmi_weight,
            'msi_weight': args.msi_weight,
            'ndvi_weight': args.ndvi_weight,
            'target_max_reconstruction_gap_days': args.target_max_reconstruction_gap_days,
        },
        tags={
            'project': 'water-stress',
            'pipeline': 'preprocess_v1',
        },
    ):
        log_metrics({
            'rows_total': int(len(df)),
            'rows_train': int(len(df_train)),
            'rows_val': int(len(df_val)),
            'rows_test': int(len(df_test)),
            'windows_x': int(X.shape[0]),
            'windows_y': int(y.shape[0]),
            'rejected_nan_total': int(rejected_nan_total),
            'rejected_quality_total': int(rejected_quality_total),
            'rejected_invalid_day_total': int(rejected_invalid_day_total),
        })
        log_artifacts(
            [wsi_csv, standardized_csv, windows_path, output_dir / 'scalers.pkl', output_dir / 'scaler_stats.json', preprocess_summary_path],
            artifact_path='preprocess_outputs',
        )

    logger.info('Ventanas generadas correctamente: X%s, y%s', X.shape, y.shape)
    logger.info('Preprocesamiento completado.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
