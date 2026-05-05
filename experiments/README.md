# Congelado de Experimentos

Esta carpeta almacena snapshots inmutables de artefactos ya generados en `results/`.

## Uso recomendado (v1.0)

Ejecuta desde la raiz del repositorio:

```bash
pipenv run python scripts/freeze_experiment.py --experiment-id v1_0_20260423_limit7
```

## Estructura del snapshot

- `preprocessed/`: datasets y ventanas (`dataset_with_wsi.csv`, `windows.npz`, scalers)
- `baselines/`: tabla de metricas y graficos de baselines
- `logs/`: logs exactos usados para la corrida congelada
- `diagnostics/`: analisis de saltos WSI
- `manifest/manifest.json`: metadatos de configuracion y resumen
- `manifest/sha256sums.txt`: huellas SHA256 para verificar integridad

## Convencion de nombres

Usar IDs autoexplicativos: `v<version>_<yyyymmdd>_<tag>`

Ejemplo: `v1_0_20260423_limit7`.
