"""
Baselines de referencia para evaluación de modelos v1.0.

Flujo:
1. Carga ventanas congeladas desde windows.npz
2. Carga dataset con WSI real para obtener valores históricos verdaderos
3. Carga scaler para estandarizar WSI real
4. Separa train/val/test por end_dates con split oficial v1.0
5. Implementa baselines: persistencia (último WSI real) y seasonal naive 7 (WSI de hace 7 días)
6. Calcula métricas: MAE, RMSE, MAE por horizonte 1..7
7. Genera tabla de resultados y gráficos

Ejecutar después de: scripts/run_preprocess.py (congelados v1.0)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import logging
from datetime import datetime
from datetime import timedelta
from sklearn.metrics import mean_absolute_error, mean_squared_error


def setup_logging() -> logging.Logger:
    """Configura logging para experiencia baseline."""
    log_dir = Path('results/logs')
    log_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = log_dir / f'baselines_{timestamp}.log'

    logger = logging.getLogger('baselines')
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    file_handler = logging.FileHandler(log_file, mode='w', encoding='utf-8')
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    logger.info('Logging configurado para baselines')
    logger.info('Archivo de log: %s', log_file)
    return logger


def load_windows_and_split(
    preprocess_dir: str = 'results/datasets/preprocessed',
    train_end: str = '2024-01-01',
    val_end: str = '2025-01-01',
    logger: logging.Logger = None,
) -> tuple:
    """
    Carga ventanas congeladas y dataset con WSI real.
    Divide por end_dates usando split oficial v1.0.

    NOTA: WSI NO se estandariza en el pipeline. Está en escala original [0, 1].
    Usamos WSI directo del dataset sin aplicar scalers.

    Returns:
        (X_train, y_train, X_val, y_val, X_test, y_test,
         end_dates_train, end_dates_val, end_dates_test,
         df_wsi)
    """
    preprocess_dir = Path(preprocess_dir)
    windows_path = preprocess_dir / 'windows.npz'
    dataset_path = preprocess_dir / 'dataset_with_wsi.csv'

    if not windows_path.exists():
        raise FileNotFoundError(f'No encontrado: {windows_path}. Ejecuta primero run_preprocess.py')

    if not dataset_path.exists():
        raise FileNotFoundError(f'No encontrado: {dataset_path}. Ejecuta primero run_preprocess.py')

    if logger:
        logger.info('Cargando windows.npz: %s', windows_path)
        logger.info('Cargando dataset con WSI real: %s', dataset_path)

    # Cargar ventanas
    data = np.load(windows_path, allow_pickle=True)
    X = data['X'].astype(np.float32)
    y = data['y'].astype(np.float32)
    end_dates = pd.to_datetime(pd.Series(data['end_dates']).astype(str))

    # Cargar dataset con WSI real (sin estandarizar, escala [0, 1])
    df_wsi = pd.read_csv(dataset_path)
    df_wsi['date'] = pd.to_datetime(df_wsi['date'])

    train_end_ts = pd.Timestamp(train_end)
    val_end_ts = pd.Timestamp(val_end)

    if logger:
        logger.info('Shapes cargados: X%s, y%s', X.shape, y.shape)
        logger.info('Rango de end_dates: %s a %s', end_dates.min(), end_dates.max())
        logger.info('Split temporal: train<=%s, val<=%s, test>%s', train_end, val_end, val_end)
        logger.info('NOTA: WSI está en escala original [0, 1], SIN estandarizar')

    # Separar por end_dates
    train_mask = end_dates <= train_end_ts
    val_mask = (end_dates > train_end_ts) & (end_dates <= val_end_ts)
    test_mask = end_dates > val_end_ts

    X_train, y_train = X[train_mask], y[train_mask]
    X_val, y_val = X[val_mask], y[val_mask]
    X_test, y_test = X[test_mask], y[test_mask]

    end_dates_train = end_dates[train_mask].reset_index(drop=True)
    end_dates_val = end_dates[val_mask].reset_index(drop=True)
    end_dates_test = end_dates[test_mask].reset_index(drop=True)

    if logger:
        logger.info(
            'Split realizado: train=%d, val=%d, test=%d',
            len(X_train),
            len(X_val),
            len(X_test),
        )

    return (X_train, y_train, X_val, y_val, X_test, y_test, 
            end_dates_train, end_dates_val, end_dates_test,
            df_wsi)


def persistence_baseline(
    end_dates, df_wsi, y_shape, logger=None
):
    """
    Baseline: repeats the last observed real WSI value 7 times.
    
    Uses actual WSI values from dataset_with_wsi.csv (escala original [0, 1]).

    Args:
        end_dates: pd.Series with end_date for each window
        df_wsi: DataFrame with date and WSI columns
        y_shape: shape of target (N, 7, 1)
        logger: optional logger

    Returns:
        y_pred: (N, 7, 1) - WSI predictions (same scale as y)
    """
    n_windows = len(end_dates)
    y_pred = np.zeros((n_windows, y_shape[1], 1), dtype=np.float32)

    missing_count = 0
    for i, end_date_ts in enumerate(end_dates):
        end_date = pd.Timestamp(end_date_ts)
        
        # Find last WSI value in dataset at or before end_date
        mask = (df_wsi['date'] <= end_date) & (df_wsi['WSI'].notna())
        if mask.sum() > 0:
            last_wsi_real = df_wsi.loc[mask, 'WSI'].iloc[-1]
            # Use WSI directamente sin estandarizar (escala [0, 1])
            y_pred[i, :, 0] = last_wsi_real
        else:
            missing_count += 1
            y_pred[i, :, 0] = 0.0  # Fallback

    if logger and missing_count > 0:
        logger.warning(
            'Persistencia: %d/%d ventanas sin WSI real encontrado',
            missing_count,
            n_windows,
        )

    return y_pred


def seasonal_naive_7_baseline(
    end_dates, df_wsi, y_shape, logger=None
):
    """
    Baseline: use WSI value from 7 days ago as forecast for next 7 days.
    
    Uses actual WSI values from dataset_with_wsi.csv (escala original [0, 1]).

    Args:
        end_dates: pd.Series with end_date for each window
        df_wsi: DataFrame with date and WSI columns
        y_shape: shape of target (N, 7, 1)
        logger: optional logger

    Returns:
        y_pred: (N, 7, 1) - WSI predictions (same scale as y)
    """
    n_windows = len(end_dates)
    y_pred = np.zeros((n_windows, y_shape[1], 1), dtype=np.float32)

    missing_count = 0
    for i, end_date_ts in enumerate(end_dates):
        end_date = pd.Timestamp(end_date_ts)
        lag_7_date = end_date - timedelta(days=7)
        
        # Find WSI value from 7 days ago
        mask = (df_wsi['date'] <= lag_7_date) & (df_wsi['WSI'].notna())
        if mask.sum() > 0:
            lag_7_wsi_real = df_wsi.loc[mask, 'WSI'].iloc[-1]
            # Use WSI directamente sin estandarizar (escala [0, 1])
            y_pred[i, :, 0] = lag_7_wsi_real
        else:
            missing_count += 1
            y_pred[i, :, 0] = 0.0  # Fallback

    if logger and missing_count > 0:
        logger.warning(
            'Seasonal Naive 7: %d/%d ventanas sin WSI hace 7 días encontrado',
            missing_count,
            n_windows,
        )

    return y_pred


def compute_metrics(y_true, y_pred, logger=None):
    """
    Calcula MAE, RMSE y MAE por horizonte.

    Args:
        y_true: (N, 7, 1) - valores reales
        y_pred: (N, 7, 1) - predicciones
        logger: opcional, para logging

    Returns:
        dict con métricas
    """
    # Aplanar para MAE/RMSE global
    y_true_flat = y_true.flatten()
    y_pred_flat = y_pred.flatten()

    mae_global = mean_absolute_error(y_true_flat, y_pred_flat)
    rmse_global = np.sqrt(mean_squared_error(y_true_flat, y_pred_flat))

    # MAE por horizonte
    mae_by_horizon = []
    for h in range(y_true.shape[1]):
        mae_h = mean_absolute_error(y_true[:, h, 0], y_pred[:, h, 0])
        mae_by_horizon.append(mae_h)

    metrics = {
        'mae_global': mae_global,
        'rmse_global': rmse_global,
        'mae_by_horizon': mae_by_horizon,
    }

    if logger:
        logger.info('MAE global: %.6f', mae_global)
        logger.info('RMSE global: %.6f', rmse_global)
        for h, mae_h in enumerate(mae_by_horizon, 1):
            logger.info('  MAE horizonte %d: %.6f', h, mae_h)

    return metrics


def create_results_table(results_dict, logger=None):
    """
    Crea tabla de resultados comparativa.

    Args:
        results_dict: dict con estructura
            {
              'persistence': {'val': {...}, 'test': {...}},
              'seasonal_naive_7': {'val': {...}, 'test': {...}},
            }
        logger: opcional

    Returns:
        pd.DataFrame con tabla resumida
    """
    rows = []

    for baseline_name, splits_data in results_dict.items():
        for split_name, metrics in splits_data.items():
            row = {
                'Baseline': baseline_name,
                'Split': split_name,
                'MAE_global': metrics['mae_global'],
                'RMSE_global': metrics['rmse_global'],
            }
            for h, mae_h in enumerate(metrics['mae_by_horizon'], 1):
                row[f'MAE_H{h}'] = mae_h
            rows.append(row)

    df = pd.DataFrame(rows)
    if logger:
        logger.info('\nTabla de resultados:\n%s', df.to_string(index=False))

    return df


def plot_predictions(y_true_test, y_pred_baseline, baseline_name, output_dir=Path('results/baselines'),
                     logger=None):
    """
    Crea gráfico de real vs predicho para primeras ventanas de test.

    Args:
        y_true_test: (N, 7, 1)
        y_pred_baseline: (N, 7, 1)
        baseline_name: str nombre para el título
        output_dir: Path donde guardar
        logger: opcional
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Visualizar primeras 10 ventanas
    n_windows_to_plot = min(10, y_true_test.shape[0])
    horizons = np.arange(1, 8)

    fig, axes = plt.subplots(2, 5, figsize=(15, 8))
    axes = axes.flatten()

    for w in range(n_windows_to_plot):
        ax = axes[w]
        ax.plot(horizons, y_true_test[w, :, 0], 'b-o', label='Real', linewidth=2, markersize=6)
        ax.plot(horizons, y_pred_baseline[w, :, 0], 'r--s', label='Predicho', linewidth=2, markersize=6)
        ax.set_xlabel('Día')
        ax.set_ylabel('WSI')
        ax.set_title(f'Ventana {w+1}')
        ax.legend()
        ax.grid(True, alpha=0.3)

    fig.suptitle(f'{baseline_name} - Primeras 10 ventanas de test', fontsize=14, fontweight='bold')
    plt.tight_layout()

    output_path = output_dir / f'{baseline_name.replace(" ", "_").lower()}_predictions.png'
    plt.savefig(output_path, dpi=100, bbox_inches='tight')
    if logger:
        logger.info('Gráfico guardado: %s', output_path)
    plt.close()


def main():
    logger = setup_logging()
    output_dir = Path('results/baselines')
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        logger.info('=' * 70)
        logger.info('EXPERIMENTO BASELINE v1.0 - CON WSI REAL')
        logger.info('=' * 70)

        # 1. Cargar y splitear datos congelados + dataset con WSI real
        (X_train, y_train, X_val, y_val, X_test, y_test,
         end_dates_train, end_dates_val, end_dates_test,
         df_wsi) = load_windows_and_split(logger=logger)

        # 2. Baseline 1: Persistencia (usando WSI real del último día)
        logger.info('\n--- BASELINE 1: PERSISTENCIA (WSI REAL) ---')
        y_pred_val_persist = persistence_baseline(
            end_dates_val, df_wsi, y_val.shape, logger
        )
        y_pred_test_persist = persistence_baseline(
            end_dates_test, df_wsi, y_test.shape, logger
        )

        metrics_val_persist = compute_metrics(y_val, y_pred_val_persist, logger)
        metrics_test_persist = compute_metrics(y_test, y_pred_test_persist, logger)

        plot_predictions(y_test, y_pred_test_persist, 'Persistencia', output_dir, logger)

        # 3. Baseline 2: Seasonal Naive 7 (usando WSI real de hace 7 días)
        logger.info('\n--- BASELINE 2: SEASONAL NAIVE 7 DÍAS (WSI REAL) ---')
        y_pred_val_seasonal = seasonal_naive_7_baseline(
            end_dates_val, df_wsi, y_val.shape, logger
        )
        y_pred_test_seasonal = seasonal_naive_7_baseline(
            end_dates_test, df_wsi, y_test.shape, logger
        )

        metrics_val_seasonal = compute_metrics(y_val, y_pred_val_seasonal, logger)
        metrics_test_seasonal = compute_metrics(y_test, y_pred_test_seasonal, logger)

        plot_predictions(y_test, y_pred_test_seasonal, 'Seasonal Naive 7', output_dir, logger)

        # 4. Crear tabla de resultados
        logger.info('\n--- TABLA COMPARATIVA ---')
        results_dict = {
            'Persistencia': {
                'Val': metrics_val_persist,
                'Test': metrics_test_persist,
            },
            'Seasonal_Naive_7': {
                'Val': metrics_val_seasonal,
                'Test': metrics_test_seasonal,
            },
        }

        df_results = create_results_table(results_dict, logger)

        # Guardar tabla
        csv_path = output_dir / 'baseline_results.csv'
        df_results.to_csv(csv_path, index=False)
        logger.info('Tabla guardada: %s', csv_path)

        # 5. Resumen y recomendación
        logger.info('\n' + '=' * 70)
        logger.info('RESUMEN Y RECOMENDACIÓN')
        logger.info('=' * 70)

        test_mae_persist = metrics_test_persist['mae_global']
        test_mae_seasonal = metrics_test_seasonal['mae_global']

        if test_mae_seasonal < test_mae_persist:
            mejor = 'Seasonal Naive 7'
            mae_mejor = test_mae_seasonal
        else:
            mejor = 'Persistencia'
            mae_mejor = test_mae_persist

        logger.info('Baseline de referencia oficial para esta tesis: %s', mejor)
        logger.info('MAE en test: %.6f', mae_mejor)
        logger.info('Recomendación: Los modelos profundos deben superar MAE=%.6f en test', mae_mejor)

        logger.info('\n' + '=' * 70)
        logger.info('EXPERIMENTO BASELINE COMPLETADO')
        logger.info('=' * 70)

    except Exception as e:
        logger.error('Error durante ejecución:', exc_info=True)
        raise


if __name__ == '__main__':
    main()
