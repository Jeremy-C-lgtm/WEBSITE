"""Train a temporary random-forest baseline without touching the neural model."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from data.dataset import _discover_clips, _split_samples
from data.sampling import sample_partitioned_paths


def _frame_paths(clip_dir: Path) -> list[Path]:
    exts = {".jpg", ".jpeg", ".png"}
    paths = sorted(p for p in clip_dir.iterdir() if p.suffix.lower() in exts)
    if not paths:
        raise RuntimeError(f"No frames found in {clip_dir}")
    return paths


def _clip_features(clip_dir: Path, image_size: int) -> np.ndarray:
    sampled = sample_partitioned_paths(_frame_paths(clip_dir), mode="eval")
    lowres_features = []
    stats_features = []

    for frame_path in sampled:
        with Image.open(frame_path) as image:
            rgb = image.convert("RGB")
            small = rgb.resize((image_size, image_size), Image.Resampling.BILINEAR)
            arr = np.asarray(small, dtype=np.float32) / 255.0
            lowres_features.append(arr.reshape(-1))
            stats_features.extend(arr.mean(axis=(0, 1)).tolist())
            stats_features.extend(arr.std(axis=(0, 1)).tolist())

    features = np.concatenate(
        [
            np.concatenate(lowres_features),
            np.asarray(stats_features, dtype=np.float32),
        ]
    )
    return features.astype(np.float32)


def _build_matrix(samples: list[tuple[Path, int]], image_size: int) -> tuple[np.ndarray, np.ndarray]:
    x = np.stack([_clip_features(path, image_size) for path, _ in samples])
    y = np.asarray([label for _, label in samples], dtype=np.int64)
    return x, y


def _report(name: str, model: RandomForestClassifier, x: np.ndarray, y: np.ndarray, class_names: list[str]):
    pred = model.predict(x)
    acc = accuracy_score(y, pred)
    correct = int((pred == y).sum())
    total = int(y.size)
    print(f"\n=== {name.upper()} ===")
    print(f"accuracy: {correct}/{total} = {acc:.4f}")
    print("confusion matrix rows=true cols=pred:")
    print(confusion_matrix(y, pred, labels=list(range(len(class_names)))))
    print(classification_report(y, pred, target_names=class_names, zero_division=0))
    return acc


def _make_forest(args, **params) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=args.trees,
        class_weight="balanced",
        random_state=args.seed,
        n_jobs=-1,
        **params,
    )


def _pruning_sweep(args, x_train, y_train, x_val, y_val):
    candidates = []
    max_depth_values = [None, 3, 5, 7, 9, 12]
    min_leaf_values = [1, 2, 4, 8]
    ccp_alpha_values = [0.0, 0.0005, 0.001, 0.002, 0.005, 0.01]

    for max_depth in max_depth_values:
        for min_samples_leaf in min_leaf_values:
            for ccp_alpha in ccp_alpha_values:
                params = {
                    "max_depth": max_depth,
                    "min_samples_leaf": min_samples_leaf,
                    "ccp_alpha": ccp_alpha,
                }
                model = _make_forest(args, **params)
                model.fit(x_train, y_train)
                train_acc = accuracy_score(y_train, model.predict(x_train))
                val_acc = accuracy_score(y_val, model.predict(x_val))
                candidates.append((val_acc, train_acc, params, model))

    candidates.sort(key=lambda item: (item[0], -abs(item[1] - item[0])), reverse=True)
    return candidates


def main():
    parser = argparse.ArgumentParser(description="Random-forest baseline for clip classification.")
    parser.add_argument("--dataset", default="training data")
    parser.add_argument("--config", default="configs/rocm_13epoch_cleaned_no_flips_lr2e3_20260601.yaml")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trees", type=int, default=500)
    parser.add_argument("--image-size", type=int, default=24)
    parser.add_argument("--sweep-pruning", action="store_true")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    samples = _discover_clips(Path(args.dataset))
    train_samples, val_samples, test_samples = _split_samples(
        samples,
        train_ratio=cfg["data"]["train_split"],
        val_ratio=cfg["data"]["val_split"],
        seed=args.seed,
    )

    print(
        "Split sizes: "
        f"train={len(train_samples)}, val={len(val_samples)}, test={len(test_samples)}"
    )
    print(f"Extracting features with image_size={args.image_size}...")
    x_train, y_train = _build_matrix(train_samples, args.image_size)
    x_val, y_val = _build_matrix(val_samples, args.image_size)
    x_test, y_test = _build_matrix(test_samples, args.image_size)

    print(f"Feature shape: {x_train.shape[1]} features/clip")
    if args.sweep_pruning:
        print("Sweeping pruning settings...")
        candidates = _pruning_sweep(args, x_train, y_train, x_val, y_val)
        print("\nTop pruning candidates by validation accuracy:")
        for rank, (val_acc, train_acc, params, _) in enumerate(candidates[:10], start=1):
            print(
                f"{rank:2d}. val={val_acc:.4f} train={train_acc:.4f} "
                f"params={params}"
            )
        model = candidates[0][3]
        print(f"\nSelected params: {candidates[0][2]}")
    else:
        model = _make_forest(args)
        model.fit(x_train, y_train)

    class_names = cfg["class_names"]
    _report("train", model, x_train, y_train, class_names)
    _report("val", model, x_val, y_val, class_names)
    _report("test", model, x_test, y_test, class_names)


if __name__ == "__main__":
    main()
