# Dark Fencing Pipeline

1. Extract all frames from each clip.
2. Detect both fencers on anchor frames every 15 frames.
3. Build one stable two-fencer union mask for the entire clip.
4. Keep foreground unchanged and retain 50% background brightness.
5. Sample 20 frames: 2 from 0-37%, 17 from 37-94%, and 1 from 94-100%.
6. Resize frames to 420x420 and apply deterministic validation normalization.
7. Process frames with ResNet-18 and left/center/right spatial pooling.
8. Aggregate temporal features with a two-layer transformer.
9. Predict Person A or Person B.

Training uses Strategy A: a stratified 20% subset first, followed by the disjoint remaining 60% subset. The frozen 10% validation and 10% test sets are not used for training.

The packaged checkpoint is `dark fencing.pt`. The matching configuration is `config/dark_fencing.yaml`, model and inference source is under `model_pipeline/`, preprocessing and curriculum code is under `tools/`, and run evidence is under `logs/`.
