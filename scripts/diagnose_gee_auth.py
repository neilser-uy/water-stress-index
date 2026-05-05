"""
Diagnostico de autenticacion de Google Earth Engine con service account.

Uso:
  pipenv run python scripts/diagnose_gee_auth.py
  pipenv run python scripts/diagnose_gee_auth.py --key-path secret/water-stress-476720-ee67450e54ad.json
  pipenv run python scripts/diagnose_gee_auth.py --service-account gee-water-stress-sa@water-stress-476720.iam.gserviceaccount.com

Este script NO imprime secretos. Solo muestra metadatos seguros y errores diagnosticos.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import ee


DEFAULT_KEY_PATH = "secret/water-stress-476720-ee67450e54ad.json"
DEFAULT_SERVICE_ACCOUNT = "water-stress-476720@appspot.gserviceaccount.com"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diagnostico de autenticacion GEE con service account")
    parser.add_argument("--key-path", default=DEFAULT_KEY_PATH, help="Ruta al archivo JSON de credenciales")
    parser.add_argument("--service-account", default=DEFAULT_SERVICE_ACCOUNT, help="Email del service account")
    return parser.parse_args()


def print_header(title: str) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def read_key_metadata(key_path: Path) -> dict:
    data = json.loads(key_path.read_text(encoding="utf-8"))
    safe = {
        "type": data.get("type"),
        "project_id": data.get("project_id"),
        "client_email": data.get("client_email"),
        "client_id": data.get("client_id"),
        "token_uri": data.get("token_uri"),
    }
    return safe


def diagnose_exception(exc: Exception) -> None:
    msg = str(exc)
    print_header("ERROR DETECTADO")
    print(f"Tipo: {type(exc).__name__}")
    print(f"Mensaje: {msg}")

    lower = msg.lower()

    print_header("ANALISIS PROBABLE")
    if "403" in msg or "forbidden" in lower or "permission" in lower:
        print("- Error 403/Forbidden: credenciales validas pero sin permisos efectivos para GEE.")
        print("- Posibles causas:")
        print("  1) Service account no habilitado para Earth Engine.")
        print("  2) Earth Engine API deshabilitada en el proyecto GCP.")
        print("  3) Permisos IAM/restricciones organizacionales cambiaron.")
        print("  4) El proyecto de la clave no coincide con el proyecto habilitado en GEE.")
    elif "401" in msg or "unauthorized" in lower or "invalid_grant" in lower:
        print("- Error 401/Unauthorized: problema de token o credencial invalida/expirada.")
    elif "file" in lower and "not found" in lower:
        print("- Archivo de credenciales no encontrado o ruta incorrecta.")
    else:
        print("- Error no clasificado automaticamente. Revisar stacktrace y configuracion GCP/GEE.")

    print_header("ACCIONES RECOMENDADAS")
    print("1) Verificar en GCP que el service account exista y este activo.")
    print("2) Verificar que Earth Engine API este habilitada en el proyecto.")
    print("3) Confirmar que el service account este autorizado para Earth Engine.")
    print("4) Confirmar que key JSON y service account pertenezcan al mismo proyecto.")
    print("5) Reintentar el script despues de aplicar cambios.")


def main() -> int:
    args = parse_args()
    key_path = Path(args.key_path)

    print_header("ENTORNO")
    print(f"CWD: {Path.cwd()}")
    print(f"Key path: {key_path}")
    print(f"Service account (arg): {args.service_account}")
    print(f"ENV GEE_SERVICE_ACCOUNT: {os.getenv('GEE_SERVICE_ACCOUNT')}")
    print(f"ENV GEE_KEY_PATH: {os.getenv('GEE_KEY_PATH')}")

    if not key_path.exists():
        print_header("FALLO PREVIO")
        print("No existe el archivo de credenciales.")
        return 1

    try:
        meta = read_key_metadata(key_path)
        print_header("METADATA DE CREDENCIAL")
        for k, v in meta.items():
            print(f"{k}: {v}")

        key_email = meta.get("client_email")
        if key_email and key_email != args.service_account:
            print_header("ADVERTENCIA")
            print("El email de --service-account no coincide con client_email del JSON.")
            print(f"  --service-account: {args.service_account}")
            print(f"  client_email json: {key_email}")

        service_account = args.service_account or key_email
        if not service_account:
            print_header("FALLO PREVIO")
            print("No se pudo determinar service account a usar.")
            return 1

        print_header("PRUEBA 1: CREAR CREDENCIALES")
        creds = ee.ServiceAccountCredentials(service_account, str(key_path))
        print("OK: ee.ServiceAccountCredentials creado.")

        print_header("PRUEBA 2: INITIALIZE")
        ee.Initialize(creds)
        print("OK: ee.Initialize exitoso.")

        print_header("PRUEBA 3: LLAMADA REAL A API")
        _ = ee.data.getAlgorithms()
        print("OK: ee.data.getAlgorithms() exitoso.")

        print_header("RESULTADO")
        print("Autenticacion y permisos GEE parecen correctos.")
        return 0

    except Exception as exc:
        diagnose_exception(exc)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
