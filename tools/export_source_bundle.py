"""Create a portable source-only bundle for this project.

The bundle includes source, configs, scripts, docs, and lightweight metadata.
It excludes clips, extracted frames, logs, checkpoints, caches, virtual
environments, archives, and generated artifacts.

Usage:
    python tools/export_source_bundle.py --dry-run
    python tools/export_source_bundle.py
    python tools/export_source_bundle.py --output dist/custom_name.zip
"""

from __future__ import annotations

import argparse
import json
import os
import zipfile
from datetime import datetime
from pathlib import Path


SOURCE_SUFFIXES = {
    ".py",
    ".md",
    ".txt",
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".ini",
    ".cfg",
    ".sh",
    ".ps1",
    ".html",
    ".css",
    ".js",
    ".jsx",
    ".ts",
    ".tsx",
}

SOURCE_FILENAMES = {
    "LICENSE",
    "Makefile",
    "requirements.txt",
}

EXCLUDED_DIR_NAMES = {
    ".git",
    ".idea",
    ".mypy_cache",
    ".pip-cache",
    ".pytest_cache",
    ".rocm-cache",
    ".ruff_cache",
    ".tmp-rocm",
    ".venv",
    ".venv-rocm",
    ".venv-wsl-rocm",
    ".vscode",
    "__MACOSX",
    "__pycache__",
    "build",
    "checkpoints",
    "dist",
    "logs",
    "node_modules",
    "venv",
}

EXCLUDED_TOP_LEVEL_NAMES = {
    "Good clips copy",
    "problem_clips",
    "review_contact_sheets",
    "training data",
    "training data staging good clips 3",
}

EXCLUDED_PATH_PREFIXES = {
    "etc/good_clips",
    "etc/problem_clips",
    "etc/sorted_clips",
}

EXCLUDED_SUFFIXES = {
    ".3gp",
    ".7z",
    ".avi",
    ".bmp",
    ".ckpt",
    ".flv",
    ".gif",
    ".gz",
    ".heic",
    ".jpeg",
    ".jpg",
    ".m4v",
    ".mkv",
    ".mov",
    ".mp4",
    ".mpeg",
    ".mpg",
    ".npy",
    ".npz",
    ".onnx",
    ".pkl",
    ".png",
    ".pt",
    ".pth",
    ".pyc",
    ".tar",
    ".tif",
    ".tiff",
    ".webm",
    ".webp",
    ".wmv",
    ".zip",
}

EXCLUDED_FILENAMES = {
    ".DS_Store",
}


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def default_output(root: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return root / "dist" / f"referee_source_bundle_{stamp}.zip"


def is_excluded_dir(rel_dir: Path) -> bool:
    parts = rel_dir.parts
    if any(part in EXCLUDED_DIR_NAMES for part in parts):
        return True
    if parts and parts[0] in EXCLUDED_TOP_LEVEL_NAMES:
        return True
    rel_posix = rel_dir.as_posix()
    return any(rel_posix == prefix or rel_posix.startswith(prefix + "/") for prefix in EXCLUDED_PATH_PREFIXES)


def should_include(rel_path: Path) -> bool:
    if rel_path.name in EXCLUDED_FILENAMES:
        return False
    if rel_path.name.startswith("frame_"):
        return False
    if rel_path.suffix.lower() in EXCLUDED_SUFFIXES:
        return False
    if rel_path.name in SOURCE_FILENAMES:
        return True
    return rel_path.suffix.lower() in SOURCE_SUFFIXES


def iter_source_files(root: Path) -> list[Path]:
    included: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        current = Path(dirpath)
        rel_dir = current.relative_to(root)
        dirnames[:] = [
            name for name in sorted(dirnames)
            if not is_excluded_dir(rel_dir / name)
        ]
        for filename in sorted(filenames):
            path = current / filename
            rel = path.relative_to(root)
            if should_include(rel):
                included.append(rel)
    return included


def manifest(files: list[Path]) -> dict:
    return {
        "generated_by": "tools/export_source_bundle.py",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "included_file_count": len(files),
        "included_files": [path.as_posix() for path in files],
        "exclusion_rules": {
            "excluded_dir_names": sorted(EXCLUDED_DIR_NAMES),
            "excluded_top_level_names": sorted(EXCLUDED_TOP_LEVEL_NAMES),
            "excluded_path_prefixes": sorted(EXCLUDED_PATH_PREFIXES),
            "excluded_suffixes": sorted(EXCLUDED_SUFFIXES),
            "excluded_filenames": sorted(EXCLUDED_FILENAMES),
            "frame_name_prefix": "frame_",
        },
    }


def write_zip(root: Path, output: Path, files: list[Path]) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output_resolved = output.resolve()
    with zipfile.ZipFile(output_resolved, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in files:
            path = root / rel
            if path.resolve() == output_resolved:
                continue
            zf.write(path, rel.as_posix())
        zf.writestr(
            "SOURCE_BUNDLE_MANIFEST.json",
            json.dumps(manifest(files), indent=2, sort_keys=True) + "\n",
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a source-only project bundle.")
    parser.add_argument("--dry-run", action="store_true", help="List files without creating a zip.")
    parser.add_argument("--output", help="Output zip path. Defaults to dist/referee_source_bundle_<timestamp>.zip")
    args = parser.parse_args()

    root = repo_root()
    output = Path(args.output) if args.output else default_output(root)
    if not output.is_absolute():
        output = root / output

    files = iter_source_files(root)
    print(f"Project root: {root}")
    print(f"Files selected: {len(files)}")
    print(f"Output: {output}")
    for rel in files:
        print(rel.as_posix())

    if args.dry_run:
        print("Dry run only; no zip written.")
        return

    write_zip(root, output, files)
    print(f"Wrote {output}")
    print("Manifest entry: SOURCE_BUNDLE_MANIFEST.json")


if __name__ == "__main__":
    main()
