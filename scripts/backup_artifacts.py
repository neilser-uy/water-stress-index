"""Create a safe backup snapshot of critical artifacts.

The snapshot is stored under backups/<backup_id>/ and contains a manifest,
SHA256 checksums, and a README with the snapshot metadata.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys

# Allow imports from src/
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.backup_manager import create_backup_snapshot, default_backup_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a backup snapshot of critical artifacts")
    parser.add_argument(
        "--repo-root",
        type=str,
        default=str(Path(__file__).resolve().parents[1]),
        help="Repository root.",
    )
    parser.add_argument(
        "--backup-root",
        type=str,
        default="backups",
        help="Directory where snapshots will be stored.",
    )
    parser.add_argument(
        "--backup-id",
        type=str,
        default=None,
        help="Snapshot identifier. Defaults to a timestamp.",
    )
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="Allow missing artifacts instead of failing the backup.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = Path(args.repo_root).resolve()
    backup_root_arg = Path(args.backup_root)
    backup_root = backup_root_arg if backup_root_arg.is_absolute() else repo_root / backup_root_arg
    backup_root = backup_root.resolve()
    backup_id = args.backup_id or f"backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    if not repo_root.exists():
        raise FileNotFoundError(f"Repo root not found: {repo_root}")

    source_paths = default_backup_paths(repo_root)
    manifest = create_backup_snapshot(
        repo_root=repo_root,
        backup_root=backup_root,
        backup_id=backup_id,
        source_paths=source_paths,
        strict=not args.allow_missing,
    )

    snapshot_root = backup_root / backup_id
    print(f"Backup snapshot created: {snapshot_root}")
    print(f"Items backed up: {len(manifest.items)}")
    print(f"Manifest: {snapshot_root / 'manifest.json'}")
    print(f"Checksums: {snapshot_root / 'sha256sums.txt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
