"""
Ejemplo de cómo cargar datos preprocesados para entrenamiento (RF-10 a RF-13).

Este script muestra el flujo completo desde cargar ventanas hasta split train/val/test.

Ejecutar DESPUÉS de: scripts/run_preprocess.py
"""

import numpy as np
import pickle
from pathlib import Path


def load_preprocessed_data(preprocess_dir: str = 'results/datasets/preprocessed/'):
    """
    Carga ventanas y scalers desde preprocesamiento.

    Returns:
        X: array (N_samples, input_len, n_features)
        y: array (N_samples, pred_len, n_targets)
        end_dates: array de fechas al final de cada ventana
        scalers: dict con StandardScaler por columna
        feature_cols: list de nombres de features
        target_cols: list de nombres de targets
    """
    preprocess_dir = Path(preprocess_dir)

    # Cargar ventanas
    windows_path = preprocess_dir / 'windows.npz'
    if not windows_path.exists():
        raise FileNotFoundError(f'No encontrado: {windows_path}. Ejecuta primero run_preprocess.py')

    data = np.load(windows_path, allow_pickle=True)
    X = data['X']
    y = data['y']
    end_dates = data['end_dates']
    feature_cols = [str(c) for c in data['feature_cols']]
    target_cols = [str(c) for c in data['target_cols']]

    # Cargar scalers
    scalers_path = preprocess_dir / 'scalers.pkl'
    with open(scalers_path, 'rb') as f:
        scalers = pickle.load(f)

    return X, y, end_dates, scalers, feature_cols, target_cols


def split_data_temporal(X, y, end_dates, split_dates=None):
    """
    Divide datos en train/val/test por fechas (temporal, NO aleatorio).

    Args:
        X: (N, input_len, features)
        y: (N, pred_len, targets)
        end_dates: array de Timestamp
        split_dates: dict con 'train_end', 'val_end' (isos string)
            Si None, usa valores por defecto (70/15/15 split)

    Returns:
        X_train, y_train, X_val, y_val, X_test, y_test
        + índices para rastrabilidad
    """
    import pandas as pd

    # Por defecto: 70/15/15
    if split_dates is None:
        split_train = int(0.70 * len(X))
        split_val = int(0.85 * len(X))
    else:
        end_dates_pd = pd.to_datetime(end_dates)
        train_end = pd.Timestamp(split_dates['train_end'])
        val_end = pd.Timestamp(split_dates['val_end'])

        split_train = (end_dates_pd <= train_end).sum()
        split_val = (end_dates_pd <= val_end).sum()

    X_train, y_train = X[:split_train], y[:split_train]
    X_val, y_val = X[split_train:split_val], y[split_train:split_val]
    X_test, y_test = X[split_val:], y[split_val:]

    print(f'Split temporal:')
    print(f'  Train: {X_train.shape[0]} samples ({100*split_train/len(X):.1f}%)')
    print(f'  Val:   {X_val.shape[0]} samples ({100*(split_val-split_train)/len(X):.1f}%)')
    print(f'  Test:  {X_test.shape[0]} samples ({100*(len(X)-split_val)/len(X):.1f}%)')

    return X_train, y_train, X_val, y_val, X_test, y_test


def main():
    """Ejemplo de uso."""

    # 1. Cargar datos preprocesados
    print('=' * 70)
    print('CARGANDO DATOS PREPROCESADOS')
    print('=' * 70)

    X, y, end_dates, scalers, feature_cols, target_cols = load_preprocessed_data()

    print(f'X shape: {X.shape}')  # (N_samples, input_len, n_features)
    print(f'y shape: {y.shape}')  # (N_samples, pred_len, n_targets)
    print(f'Número de ventanas: {len(X)}')
    print(f'Features: {feature_cols}')
    print(f'Targets: {target_cols}')
    print(f'Escaladores disponibles: {list(scalers.keys())}')
    print()

    # 2. Split temporal
    print('=' * 70)
    print('SPLIT TEMPORAL (TRAIN/VAL/TEST)')
    print('=' * 70)

    X_train, y_train, X_val, y_val, X_test, y_test = split_data_temporal(X, y, end_dates)
    print()

    # 3. Verificar shapes para diseño de modelo
    print('=' * 70)
    print('ESPECIFICACIÓNES PARA MODELO (RF-10 a RF-12)')
    print('=' * 70)
    print(f'Input shape (por muestra): {X_train.shape[1:]}')
    print(f'  - Timesteps: {X_train.shape[1]}')
    print(f'  - Features: {X_train.shape[2]}')
    print(f'Output shape (por muestra): {y_train.shape[1:]}')
    print(f'  - Pred timesteps: {y_train.shape[1]}')
    print(f'  - Targets: {y_train.shape[2]}')
    print()
    print('Recomendación de arquitectura CNN1D+GRU:')
    print(f"""
  Input: (batch_size, {X_train.shape[1]}, {X_train.shape[2]})
    ↓
  Conv1D(32, kernel_size=5) → ReLU → BatchNorm
    ↓
  Conv1D(64, kernel_size=3) → ReLU → MaxPool
    ↓
  Flatten → Dense(64) → ReLU
    ↓
  [Concatenar con GRU path]
    ↓
  GRU(64) → GRU(32) → Dense(32) → ReLU
    ↓
  Dense({y_train.shape[2]}) → [Loss según target]
    ↓
  Output: (batch_size, {y_train.shape[2]})
    """)

    # 4. Guardar info para referencia
    print('=' * 70)
    print('INFORMACIÓN PARA MODELO (GUARDAR ESTA OUTPUT)')
    print('=' * 70)

    model_config = {
        'input_timesteps': int(X_train.shape[1]),
        'input_features': int(X_train.shape[2]),
        'pred_timesteps': int(y_train.shape[1]),
        'target_features': int(y_train.shape[2]),
        'n_train': len(X_train),
        'n_val': len(X_val),
        'n_test': len(X_test),
        'feature_cols': feature_cols,
        'target_cols': target_cols,
    }

    import json
    config_path = Path('results/datasets/preprocessed/model_config.json')
    config_path.write_text(json.dumps(model_config, indent=2), encoding='utf-8')
    print(f'Config guardada en: {config_path}')
    print(json.dumps(model_config, indent=2))


if __name__ == '__main__':
    main()
