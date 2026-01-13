"""
Script de ejemplo para probar fetch_gee.py con las mejoras
"""
import sys
from pathlib import Path

# Añadir src al path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from data.fetch_gee import (
    initialize_gee,
    geojson_to_ee_geometry,
    prepare_collection,
    mask_s2_sr,
    add_indices
)

def main():
    # Inicializar GEE
    print("Inicializando Google Earth Engine...")
    initialize_gee()
    
    # Cargar área de interés
    print("Cargando área de interés...")
    aoi_path = Path(__file__).parent.parent / 'data' / 'raw' / 'aoi.geojson'
    aoi = geojson_to_ee_geometry(str(aoi_path))
    
    # Preparar colección
    print("Preparando colección de imágenes...")
    collection = prepare_collection(
        aoi=aoi,
        start='2023-01-01',
        end='2023-12-31',
        cloud_perc=60
    )
    
    print(f"✓ Colección preparada exitosamente")
    print(f"  Total de imágenes: {collection.size().getInfo()}")
    
    # Probar máscara y añadir índices
    print("\nProcesando primera imagen...")
    first_image = collection.first()
    masked = mask_s2_sr(first_image)
    with_indices = add_indices(masked)
    
    bands = with_indices.bandNames().getInfo()
    print(f"✓ Imagen procesada con {len(bands)} bandas:")
    print(f"  {', '.join(bands[:5])}... (+{len(bands)-5} más)")

if __name__ == '__main__':
    main()