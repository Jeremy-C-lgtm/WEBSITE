"""Dataset preprocessing cache used by training entry points.

The canonical dataset stays in ``training data``. Expensive derived datasets,
such as background-darkened frames, are generated into a cache directory from
the config so training commands do not have to point at hand-managed copies.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _image_signature(dataset_root: Path) -> str:
    """Return a stable-ish signature for the current frame dataset contents."""
    digest = hashlib.sha256()
    image_paths = sorted(
        path for path in dataset_root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    for path in image_paths:
        stat = path.stat()
        rel = path.relative_to(dataset_root).as_posix()
        digest.update(rel.encode("utf-8"))
        digest.update(str(stat.st_size).encode("ascii"))
        digest.update(str(stat.st_mtime_ns).encode("ascii"))
    return digest.hexdigest()[:16]


def _recipe_key(params: dict[str, Any]) -> str:
    recipe_params = {
        key: value
        for key, value in params.items()
        if key not in {"source_signature"}
    }
    return hashlib.sha256(
        json.dumps(recipe_params, sort_keys=True).encode("utf-8")
    ).hexdigest()[:12]


def _sync_removed_source_files(source: Path, output: Path) -> int:
    """Remove generated cache files whose matching source frame no longer exists."""
    if not output.exists():
        return 0

    removed = 0
    for cached_path in sorted(output.rglob("*"), reverse=True):
        if cached_path.name in {"darkening_manifest.json", "preprocessing_manifest.json"}:
            continue
        relative = cached_path.relative_to(output)
        source_path = source / relative
        if cached_path.is_file() and cached_path.suffix.lower() in IMAGE_EXTENSIONS:
            if not source_path.exists():
                cached_path.unlink()
                removed += 1
        elif cached_path.is_dir():
            try:
                cached_path.rmdir()
            except OSError:
                pass
    return removed


def _count_missing_source_frames(source: Path, output: Path) -> int:
    """Count source frames that do not yet exist in the generated cache."""
    if not output.exists():
        return 1

    missing = 0
    for source_path in source.rglob("*"):
        if not source_path.is_file() or source_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        cached_path = output / source_path.relative_to(source)
        if not cached_path.exists():
            missing += 1
    return missing


def _normalise_preprocessing(cfg: dict[str, Any]) -> dict[str, Any] | None:
    data_cfg = cfg.get("data", {})
    preprocessing = data_cfg.get("preprocessing")
    if not preprocessing or not preprocessing.get("enabled", False):
        return None

    kind = preprocessing.get("kind", "darken_background_clip_union")
    if kind not in {"darken_background_clip_union", "none"}:
        raise ValueError(f"Unsupported data.preprocessing.kind: {kind}")
    if kind == "none":
        return None
    return preprocessing


def resolve_preprocessed_dataset(
    dataset_root: str | Path,
    cfg: dict[str, Any],
    device: str = "auto",
) -> Path:
    """Return the dataset path training should use, generating it if needed."""
    source = Path(dataset_root).resolve()
    preprocessing = _normalise_preprocessing(cfg)
    if preprocessing is None:
        return source

    cache_dir = Path(preprocessing.get("cache_dir", ".generated_datasets"))
    if not cache_dir.is_absolute():
        cache_dir = (_repo_root() / cache_dir).resolve()

    background_factor = float(preprocessing.get("background_factor", 0.50))
    params = {
        "kind": preprocessing.get("kind", "darken_background_clip_union"),
        "background_factor": background_factor,
        "detection_stride": int(preprocessing.get("detection_stride", 15)),
        "score_threshold": float(preprocessing.get("score_threshold", 0.45)),
        "fallback_score_threshold": float(
            preprocessing.get("fallback_score_threshold", 0.15)
        ),
        "padding_fraction": float(preprocessing.get("padding_fraction", 0.28)),
        "feather_radius": float(preprocessing.get("feather_radius", 8.0)),
    }
    # The cache key is recipe-based so trims do not force a full rebuild.
    # Stale/deleted frames are handled by _sync_removed_source_files below.
    params["source_signature"] = "incremental-cache"
    key = _recipe_key(params)
    output = cache_dir / f"darkened_bg_{int(background_factor * 100):02d}_{key}"
    manifest = output / "preprocessing_manifest.json"
    sync_removed = bool(preprocessing.get("sync_removed", True))
    removed_stale_files = _sync_removed_source_files(source, output) if sync_removed else 0
    missing_frames = _count_missing_source_frames(source, output)
    if manifest.exists() and missing_frames == 0:
        if removed_stale_files:
            print(
                f"Using cached preprocessed dataset after removing "
                f"{removed_stale_files} stale frames: {output}"
            )
        else:
            print(f"Using cached preprocessed dataset: {output}")
        return output

    output.mkdir(parents=True, exist_ok=True)
    script = _repo_root() / "tools" / "build_darkened_dataset_clip_union.py"
    command = [
        sys.executable,
        str(script),
        "--source",
        str(source),
        "--output",
        str(output),
        "--device",
        str(preprocessing.get("device", device)),
        "--batch-size",
        str(int(preprocessing.get("batch_size", 16))),
        "--detection-stride",
        str(params["detection_stride"]),
        "--score-threshold",
        str(params["score_threshold"]),
        "--fallback-score-threshold",
        str(params["fallback_score_threshold"]),
        "--background-factor",
        str(params["background_factor"]),
        "--padding-fraction",
        str(params["padding_fraction"]),
        "--feather-radius",
        str(params["feather_radius"]),
    ]
    if preprocessing.get("overwrite", False):
        command.append("--overwrite")

    print(f"Building/updating preprocessed dataset cache: {output}")
    print(f"Canonical source dataset: {source}")
    if removed_stale_files:
        print(f"Removed {removed_stale_files} stale cached frames not present in source.")
    if missing_frames:
        print(f"Darkening {missing_frames} missing cached frames.")
    started = time.time()
    subprocess.run(command, cwd=_repo_root(), check=True)

    manifest.write_text(
        json.dumps(
            {
                "source": str(source),
                "output": str(output),
                "params": params,
                "cache_key": key,
                "generated_by": "data.preprocessing.resolve_preprocessed_dataset",
                "incremental": True,
                "sync_removed": sync_removed,
                "removed_stale_files": removed_stale_files,
                "missing_frames_before_update": missing_frames,
                "elapsed_seconds": time.time() - started,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return output
