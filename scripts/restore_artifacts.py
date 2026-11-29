"""Restore a backup snapshot back into the repository root.

This script restores the files listed in the backup manifest to their original
relative locations. It can optionally run a light smoke test on restored model
artifacts without changing model logic.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

# Allow imports from src/
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.backup_manager import choose_model_path, find_latest_snapshot, restore_backup_snapshot


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Restore a backup snapshot")
    parser.add_argument(
        "--repo-root",
        type=str,
        default=str(Path(__file__).resolve().parents[1]),
        help="Repository root where artifacts will be restored.",
    )
    parser.add_argument(
        "--backup-root",
        type=str,
        default="backups",
        help="Directory that stores backup snapshots.",
    )
    parser.add_argument(
        "--backup-id",
        type=str,
        default=None,
        help="Backup identifier. If omitted, the latest snapshot is used.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing files in the repository root.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be restored without copying files.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Try loading the restored .keras/.h5 model with TensorFlow after restore.",
    )
    return parser.parse_args()


def smoke_test_model(model_path: Path) -> bool:
    try:
        import tensorflow as tf  # type: ignore
    except Exception:
        print("TensorFlow is not available; smoke test skipped.")
        return False

    try:
        _ = tf.keras.models.load_model(model_path, compile=False)
        print(f"Smoke test passed for model: {model_path}")
        return True
    except Exception as exc:
        print(f"Smoke test failed for model {model_path}: {exc}")
        return False


def main() -> int:
    args = parse_args()
    repo_root = Path(args.repo_root).resolve()
    backup_root_arg = Path(args.backup_root)
    backup_root = backup_root_arg if backup_root_arg.is_absolute() else repo_root / backup_root_arg
    backup_root = backup_root.resolve()

    if not repo_root.exists():
        raise FileNotFoundError(f"Repo root not found: {repo_root}")
    if not backup_root.exists():
        raise FileNotFoundError(f"Backup root not found: {backup_root}")

    snapshot_root = find_latest_snapshot(backup_root) if args.backup_id is None else backup_root / args.backup_id
    if not snapshot_root.exists():
        raise FileNotFoundError(f"Backup snapshot not found: {snapshot_root}")

    if args.dry_run:
        print(f"Dry run: restore would use snapshot {snapshot_root}")
        print(f"Dry run: target repo root {repo_root}")
        return 0

    restored_paths = restore_backup_snapshot(
        snapshot_root=snapshot_root,
        repo_root=repo_root,
        overwrite=args.overwrite,
    )

    print(f"Restored {len(restored_paths)} files from {snapshot_root}")

    if args.smoke_test:
        model_path = choose_model_path(snapshot_root)
        if model_path is None:
            print("No .keras/.h5 model found in snapshot; smoke test skipped.")
        else:
            smoke_test_model(repo_root / model_path.relative_to(snapshot_root))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
