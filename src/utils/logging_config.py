"""
Configuración centralizada de logging para todo el pipeline.

Este módulo configura logging una sola vez al inicio, evitando
conflictos entre múltiples llamadas a basicConfig().
"""

import logging
import sys
from pathlib import Path
from datetime import datetime


# Directorio de logs
LOG_DIR = Path('results/logs')


def configure_logging(log_level=logging.INFO):
    """
    Configura logging centralizado una sola vez.
    
    Debe llamarse al INICIO de scripts, antes de importar otros módulos.
    
    Args:
        log_level: Nivel de logging (default: logging.INFO)
    
    Returns:
        Logger configurado
    """
    # Crear directorio si no existe
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    
    # Nombre de archivo con timestamp
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = LOG_DIR / f'pipeline_{timestamp}.log'
    
    # Configurar logging SOLO SI NO está configurado
    root_logger = logging.getLogger()
    
    # Si ya hay handlers (p.ej., de ejecución anterior), limpiar
    if root_logger.handlers:
        for handler in root_logger.handlers[:]:
            root_logger.removeHandler(handler)
    
    # Crear formato
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Handler para archivo
    file_handler = logging.FileHandler(log_file, mode='w')
    file_handler.setLevel(log_level)
    file_handler.setFormatter(formatter)
    
    # Handler para consola
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(log_level)
    console_handler.setFormatter(formatter)
    
    # Configurar logger root
    root_logger.setLevel(log_level)
    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)
    
    # Logger principal
    logger = logging.getLogger(__name__)
    logger.info(f"Logging centralizado configurado")
    logger.info(f"Archivo de log: {log_file}")
    
    return logger, log_file
