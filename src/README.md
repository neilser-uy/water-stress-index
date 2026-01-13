# Water Stress Data Pipeline (src)

- Fetch Sentinel-2 indices time series (RF-1–RF-3)
- Fetch CHIRPS daily precipitation (RF-4)
- Merge, synchronize daily cadence, and export CSV (RF-6–RF-8)

## Quick Start

1. Ensure `.env` is configured and GEE initializes.
2. Build the dataset for your AOI and date range:

```
pipenv run python -c "from src.pipeline.dataset import build_and_save_dataset; print(build_and_save_dataset('data/raw/aoi.geojson','2023-01-01','2023-12-31'))"
```
## Add Forecast (RF-5)

Append Open-Meteo daily forecast to the integrated dataset:

```
pipenv run python -c "from src.pipeline.dataset import extend_with_forecast_and_save; print(extend_with_forecast_and_save())"
```

Outputs `results/datasets/water_stress_dataset_with_forecast.csv` with extra columns:
`precipitation_mm_forecast, t2m_max_forecast, t2m_min_forecast, windspeed_10m_max_forecast`.

## Preprocess for ML (RF-7, RF-9)

Standardize variables and build time windows (example: 30-day history → 7-day target):

```
pipenv run python - <<'PY'
from pathlib import Path
import pandas as pd
from src.pipeline.preprocess import standardize_columns, make_time_windows, save_npz

csv_path = 'results/datasets/water_stress_dataset_with_forecast.csv'
df = pd.read_csv(csv_path)

feature_cols = ['NDVI','GNDVI','EVI','SAVI','NDMI','MSI','NDWI_McFeeters','NBR','precipitation_mm']
target_cols = ['precipitation_mm_forecast']

df_std, scalers = standardize_columns(df, feature_cols + target_cols)
X, Y, ends = make_time_windows(df_std, feature_cols, target_cols, input_len=30, pred_len=7, step=1)

save_npz('results/datasets/windows_30_7.npz', X=X, Y=Y)
print('Saved windows:', X.shape, Y.shape)
PY
```

These arrays feed the hybrid CNN1D+GRU model.


This writes `results/datasets/water_stress_dataset.csv` containing daily aligned variables: NDVI, GNDVI, EVI, SAVI, NDMI, MSI, NDWI_McFeeters, NBR, precipitation_mm.

