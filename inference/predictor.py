"""
FencingPredictor - production inference interface.

This is the plug-in component designed to be dropped into any pipeline:
camera feed, video file, streaming service, and so on.

Usage:
    predictor = FencingPredictor.from_checkpoint("checkpoints/best.pt")

    # From a list of PIL Images (one action sequence)
    result = predictor.predict_from_images(frames)
    print(result.predicted_label, result.confidence)

    # From a directory of frame files
    result = predictor.predict_from_dir("clips/action_042/")

    # From a video file (requires opencv)
    result = predictor.predict_from_video("match_clip.mp4", start_sec=12.3, end_sec=13.1)
"""

import copy
from pathlib import Path
from typing import List, Optional, Union

import torch
from PIL import Image

from data.augmentations import ValTransform
from data.sampling import sample_partitioned_items, validate_partitioned_num_frames
from models.referee import PredictionResult, RefereeModel, build_model


_DEFAULT_CONFIDENCE_THRESHOLD = 0.5
_DEFAULT_TEMPERATURE = 1.0


class FencingPredictor:
    """
    Wrap a trained RefereeModel for single-clip inference.

    Args:
        model: trained RefereeModel
        cfg: config dict (for transforms, class names, and sampling contract)
        device: torch device to run inference on
        threshold: confidence below this value triggers a warning flag
    """

    def __init__(
        self,
        model: RefereeModel,
        cfg: dict,
        device: torch.device,
        threshold: float = _DEFAULT_CONFIDENCE_THRESHOLD,
        temperature: float = _DEFAULT_TEMPERATURE,
    ):
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}.")
        self.model = model.to(device).eval()
        self.cfg = cfg
        self.device = device
        self.threshold = threshold
        self.temperature = temperature
        self.sampling_segments = cfg["data"].get("sampling_segments")
        self.num_frames = validate_partitioned_num_frames(
            cfg["data"]["num_frames"],
            self.sampling_segments,
        )
        self.class_names = cfg["class_names"]
        self.transform = ValTransform(cfg)

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str,
        cfg: Optional[dict] = None,
        device: Optional[str] = None,
    ) -> "FencingPredictor":
        """
        Load a predictor from a saved checkpoint file.

        If cfg is not provided, the config is read from the checkpoint.
        """
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

        if cfg is None:
            if "cfg" not in ckpt:
                raise ValueError(
                    "Checkpoint does not contain a config. Pass cfg explicitly."
                )
            cfg = ckpt["cfg"]

        if device == "auto" or device is None:
            if torch.cuda.is_available():
                resolved = torch.device("cuda")
            elif torch.backends.mps.is_available():
                resolved = torch.device("mps")
            else:
                resolved = torch.device("cpu")
        else:
            resolved = torch.device(device)

        model_cfg = copy.deepcopy(cfg)
        model_cfg["model"]["pretrained"] = False
        model = build_model(model_cfg)
        model.load_state_dict(ckpt["model_state_dict"])

        threshold = cfg.get("inference", {}).get(
            "confidence_threshold", _DEFAULT_CONFIDENCE_THRESHOLD
        )
        temperature = cfg.get("inference", {}).get(
            "temperature", _DEFAULT_TEMPERATURE
        )
        return cls(model, cfg, resolved, threshold, temperature)

    def predict_from_images(self, frames: List[Image.Image]) -> PredictionResult:
        """
        Predict from a list of PIL Images representing one action sequence.

        Inference uses the same deterministic unequal frame sampler as
        validation and test data loading.
        """
        frames = self._sample_frames(frames)
        clip = self.transform(frames).unsqueeze(0).to(self.device)  # (1, T, C, H, W)
        results = self.model.predict(
            clip,
            self.class_names,
            temperature=self.temperature,
        )
        result = results[0]
        self._warn_if_low_confidence(result)
        return result

    def predict_from_dir(self, clip_dir: Union[str, Path]) -> PredictionResult:
        """
        Predict from a directory containing frame image files.

        Files are sorted lexicographically, which works for zero-padded names
        such as frame_000.jpg, frame_001.jpg, and so on.
        """
        clip_dir = Path(clip_dir)
        exts = {".jpg", ".jpeg", ".png"}
        frame_paths = sorted(p for p in clip_dir.iterdir() if p.suffix.lower() in exts)
        if not frame_paths:
            raise ValueError(f"No image files found in {clip_dir}")

        frames = []
        for path in frame_paths:
            with Image.open(path) as image:
                frames.append(image.convert("RGB"))
        return self.predict_from_images(frames)

    def predict_from_video(
        self,
        video_path: Union[str, Path],
        start_sec: float = 0.0,
        end_sec: Optional[float] = None,
    ) -> PredictionResult:
        """
        Predict from a video file by extracting frames in a time window.

        Requires opencv-python (cv2).
        """
        try:
            import cv2
        except ImportError as exc:
            raise ImportError(
                "opencv-python is required for video inference. "
                "Install with: pip install opencv-python"
            ) from exc

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise IOError(f"Cannot open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if fps > 0 else 0

        start_frame = int(start_sec * fps)
        end_frame = int((end_sec or duration) * fps)
        end_frame = min(end_frame, total_frames)

        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        frames = []
        for _ in range(end_frame - start_frame):
            ret, bgr = cap.read()
            if not ret:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(rgb))
        cap.release()

        if not frames:
            raise ValueError(
                f"No frames extracted from {video_path} "
                f"between {start_sec:.1f}s and {end_sec}s"
            )

        return self.predict_from_images(frames)

    def _sample_frames(self, frames: List[Image.Image]) -> List[Image.Image]:
        """Deterministically sample the shared unequal frame partition."""
        sampled = sample_partitioned_items(
            frames,
            mode="eval",
            segments=self.sampling_segments,
        )
        if len(sampled) != self.num_frames:
            raise RuntimeError(
                f"Expected {self.num_frames} sampled frames, got {len(sampled)}."
            )
        return sampled

    def _warn_if_low_confidence(self, result: PredictionResult):
        if result.confidence < self.threshold:
            print(
                f"[WARNING] Low confidence prediction: "
                f"{result.predicted_label} ({result.confidence:.1%}). "
                f"Consider flagging for manual review."
            )
