"""
evaluate.py — run evaluation on a saved checkpoint.

Usage:
    # Evaluate on a dataset (computes all splits or just test)
    python evaluate.py --checkpoint checkpoints/best.pt --dataset /path/to/dataset

    # Predict a single clip from a directory of frames
    python evaluate.py --checkpoint checkpoints/best.pt --clip /path/to/clip_dir

    # Predict from a video file
    python evaluate.py --checkpoint checkpoints/best.pt --video clip.mp4 --start 12.3 --end 13.1
"""

import argparse
import copy

import torch
import yaml

from data import build_dataloaders
from evaluation import Evaluator
from inference import FencingPredictor
from utils.checkpoint import CheckpointManager


def resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_str)


def main():
    parser = argparse.ArgumentParser(description="Evaluate / infer with the referee model")
    parser.add_argument("--checkpoint", required=True, help="Path to .pt checkpoint file")
    parser.add_argument("--config", default=None, help="Config YAML (overrides checkpoint cfg)")
    parser.add_argument("--device", default="auto")

    # Bulk evaluation
    parser.add_argument("--dataset", default=None, help="Dataset root for bulk evaluation")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])

    # Single-clip inference
    parser.add_argument("--clip", default=None, help="Directory of frame images for one clip")
    parser.add_argument("--video", default=None, help="Video file path for one clip")
    parser.add_argument("--start", type=float, default=0.0, help="Start time (seconds) in video")
    parser.add_argument("--end", type=float, default=None, help="End time (seconds) in video")

    args = parser.parse_args()

    # Load checkpoint
    ckpt = CheckpointManager.load(args.checkpoint)

    if args.config:
        with open(args.config) as f:
            cfg = yaml.safe_load(f)
    else:
        cfg = ckpt.get("cfg")
        if cfg is None:
            raise ValueError("No config in checkpoint. Pass --config explicitly.")

    device = resolve_device(args.device)

    # ---------------------------------------------------------------
    # Single-clip inference mode
    # ---------------------------------------------------------------
    if args.clip or args.video:
        predictor = FencingPredictor.from_checkpoint(args.checkpoint, cfg=cfg, device=str(device))

        if args.clip:
            result = predictor.predict_from_dir(args.clip)
        else:
            result = predictor.predict_from_video(args.video, args.start, args.end)

        print(f"\nPrediction: {result.predicted_label}")
        print(f"Confidence: {result.confidence:.1%}")
        print("\nProbabilities:")
        for label, prob in result.probabilities.items():
            bar = "█" * int(prob * 30)
            print(f"  {label:<12} {prob:.1%}  {bar}")
        return

    # ---------------------------------------------------------------
    # Bulk dataset evaluation mode
    # ---------------------------------------------------------------
    if args.dataset:
        from models import build_model

        model_cfg = copy.deepcopy(cfg)
        model_cfg["model"]["pretrained"] = False
        model = build_model(model_cfg)
        model.load_state_dict(ckpt["model_state_dict"])

        train_loader, val_loader, test_loader, _ = build_dataloaders(
            dataset_root=args.dataset, cfg=cfg
        )
        loaders = {"train": train_loader, "val": val_loader, "test": test_loader}

        evaluator = Evaluator(cfg, device)
        metrics = evaluator.evaluate(
            model, loaders[args.split], split=args.split
        )

        print(f"\n{args.split.upper()} metrics:")
        for k, v in sorted(metrics.items()):
            print(f"  {k}: {v:.4f}")
        return

    parser.print_help()


if __name__ == "__main__":
    main()
