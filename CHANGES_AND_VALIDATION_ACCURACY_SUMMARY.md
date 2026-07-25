# Referee Model Changes, Checkpoints, and Accuracy Summary

This document summarizes the model changes, checkpoint inventory, training accuracy, validation accuracy, and the current best model direction.

## Headline Result

The best current verified modern ROCm experiment is:

```text
Run: logs/rocm_15epoch_center_transformer_hsa_20260512
Config: configs/rocm_15epoch_center_transformer_hsa_20260512.yaml
Checkpoint folder: checkpoints/rocm_15epoch_center_transformer_hsa_20260512
Best validation accuracy: 0.741935, about 74.2%
Best validation macro F1: 0.735043
Final training accuracy: 0.843750, about 84.4%
```

This is the run we have been referring to as the roughly **76% validation accuracy** milestone. The exact value currently verified in the saved CSV log is **74.19% validation accuracy**, with the best macro F1 at **73.50%**.

There is also an older top-level `logs/training_metrics.csv` run that reached **78.26% validation accuracy** at epoch 3, but that appears to be from an earlier/non-ROCm experiment log and is not the main current checkpointed ROCm model.

## Best Run Details

Best ROCm/current run:

```text
logs/rocm_15epoch_center_transformer_hsa_20260512/training_metrics.csv
```

Epoch 15:

| Metric | Value |
|---|---:|
| train_loss | 0.497575 |
| train_accuracy | 0.843750 |
| val_loss | 0.894958 |
| val_accuracy | 0.741935 |
| val_f1_macro | 0.735043 |
| val_precision_person_a | 0.700000 |
| val_recall_person_a | 0.875000 |
| val_f1_person_a | 0.777778 |
| val_precision_person_b | 0.818182 |
| val_recall_person_b | 0.600000 |
| val_f1_person_b | 0.692308 |
| epoch_time_s | 225.383816 |

Epoch 14 had the same validation accuracy:

| Metric | Value |
|---|---:|
| train_accuracy | 0.822917 |
| val_accuracy | 0.741935 |
| val_f1_macro | 0.728070 |
| val_recall_person_a | 0.937500 |
| val_recall_person_b | 0.533333 |
| epoch_time_s | 227.129688 |

The epoch 15 checkpoint is preferred by macro F1 because it kept the same accuracy while improving `val_f1_macro` from `0.728070` to `0.735043`.

## Training Run Summary

| Metrics file | Epochs | Best val acc | Best val acc epoch | Best val F1 | Best F1 epoch | Final train acc | Final val acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| `logs/training_metrics.csv` | 4 | 0.782609 | 3 | 0.775828 | 3 | 0.626168 | 0.652174 |
| `logs/rocm_12epoch_flips_hsa_20260511/training_metrics.csv` | 12 | 0.677419 | 7 | 0.677083 | 7 | 0.802083 | 0.677419 |
| `logs/rocm_15epoch_center_transformer_hsa_20260512/training_metrics.csv` | 15 | 0.741935 | 14 | 0.735043 | 15 | 0.843750 | 0.741935 |
| `logs/rocm_3epoch/training_metrics.csv` | 3 | 0.500000 | 3 | 0.333333 | 3 | 0.443396 | 0.500000 |
| `logs/rocm_anti_collapse_15epoch/training_metrics.csv` | 12 | 0.592593 | 7 | 0.590345 | 3 | 0.856061 | 0.555556 |
| `logs/rocm_anti_collapse_16epoch/training_metrics.csv` | 14 | 0.666667 | 4 | 0.659187 | 4 | 0.840909 | 0.555556 |
| `logs/rocm_anti_collapse_17epoch/training_metrics.csv` | 15 | 0.655172 | 7 | 0.654762 | 4 | 0.864286 | 0.586207 |
| `logs/rocm_anti_collapse_8epoch_val_loss/training_metrics.csv` | 8 | 0.655172 | 7 | 0.651442 | 7 | 0.714286 | 0.620690 |
| `logs/rocm_no_recrop_12epoch/training_metrics.csv` | 12 | 0.592593 | 4 | 0.590345 | 7 | 0.840909 | 0.481481 |

The important pattern is that several runs reached high training accuracy but weaker validation accuracy. The center-aware transformer HSA run was the best balance among the current ROCm runs.

## Checkpoint Inventory

| Checkpoint | Size | Modified |
|---|---:|---|
| `checkpoints/best.pt` | 134.5 MB | 2026-04-19 20:29:14 |
| `checkpoints/latest.pt` | 134.5 MB | 2026-04-19 20:43:08 |
| `checkpoints/rocm_12epoch_flips_hsa_20260511/best.pt` | 134.2 MB | 2026-05-11 20:37:01 |
| `checkpoints/rocm_12epoch_flips_hsa_20260511/latest.pt` | 134.2 MB | 2026-05-11 20:54:45 |
| `checkpoints/rocm_15epoch_center_transformer_hsa_20260512/best.pt` | 135.0 MB | 2026-05-12 19:41:34 |
| `checkpoints/rocm_15epoch_center_transformer_hsa_20260512/latest.pt` | 135.0 MB | 2026-05-12 19:41:32 |
| `checkpoints/rocm_3epoch/best.pt` | 48.9 MB | 2026-04-24 11:46:04 |
| `checkpoints/rocm_3epoch/latest.pt` | 134.2 MB | 2026-04-24 11:48:31 |
| `checkpoints/rocm_anti_collapse_15epoch/best.pt` | 48.9 MB | 2026-05-10 18:48:06 |
| `checkpoints/rocm_anti_collapse_15epoch/latest.pt` | 134.2 MB | 2026-05-10 19:05:40 |
| `checkpoints/rocm_anti_collapse_16epoch/best.pt` | 48.9 MB | 2026-04-25 16:16:59 |
| `checkpoints/rocm_anti_collapse_16epoch/latest.pt` | 134.2 MB | 2026-04-25 16:38:52 |
| `checkpoints/rocm_anti_collapse_17epoch/best.pt` | 48.9 MB | 2026-04-25 12:16:07 |
| `checkpoints/rocm_anti_collapse_17epoch/latest.pt` | 134.2 MB | 2026-04-25 12:40:15 |
| `checkpoints/rocm_anti_collapse_8epoch_val_loss/best.pt` | 134.2 MB | 2026-04-25 15:12:26 |
| `checkpoints/rocm_anti_collapse_8epoch_val_loss/latest.pt` | 134.2 MB | 2026-04-25 15:14:30 |
| `checkpoints/rocm_no_recrop_12epoch/best.pt` | 48.9 MB | 2026-05-10 20:20:13 |
| `checkpoints/rocm_no_recrop_12epoch/latest.pt` | 134.2 MB | 2026-05-10 20:37:30 |

For the best current run, both `best.pt` and `latest.pt` exist under:

```text
checkpoints/rocm_15epoch_center_transformer_hsa_20260512
```

The training config uses:

```yaml
evaluation:
  save_best_metric: "val_f1_macro"
```

So `best.pt` should correspond to the best validation macro F1 checkpoint for that run.

## Model Summary

The model is an end-to-end binary sabre fencing referee classifier. It predicts which fencer scored the point:

```text
0 = person_a
1 = person_b
```

Best current config:

```yaml
backbone: resnet18
pretrained: true
num_frames: 20
frame_size: 224x224
temporal_dim: 128
temporal_heads: 4
temporal_layers: 2
spatial_pooling: left_center_right
temporal_aggregator: transformer
use_feature_deltas: false
num_classes: 2
batch_size: 2
learning_rate: 1.0e-4
mixed_precision: true
```

Architecture flow:

```text
video clip
  -> sample 20 frames
  -> resize/augment frames
  -> ResNet18 frame encoder
  -> left/center/right spatial feature pooling
  -> project each frame to 128-dimensional embedding
  -> 2-layer temporal transformer with 4 attention heads
  -> mean pooled sequence representation
  -> classifier head
  -> person_a/person_b logits
```

The backbone uses ImageNet-pretrained `resnet18` through `timm`. The original classifier and global pooling are removed so the code can preserve spatial feature maps. Instead of collapsing the whole frame at once, the best model pools three horizontal regions:

```text
left region
center region
right region
```

Those region features are concatenated and projected into the temporal model. This was added because left/right-only pooling could discard useful center evidence during close actions.

The temporal model takes the 20 frame embeddings and reasons over time with a transformer encoder. The best config uses:

```yaml
temporal_dim: 128
temporal_heads: 4
temporal_layers: 2
attention_dropout: 0.1
dropout: 0.25
```

The classifier head is:

```text
Dropout
Linear(128 -> 64)
GELU
Dropout
Linear(64 -> 2)
```

## Data and Sampling Summary

The system uses a fixed 20-frame unequal temporal sampler:

```text
early segment:  0% to 37% of clip, 2 bins
middle segment: 37% to 94% of clip, 17 bins
late segment:   94% to 100% of clip, 1 bin
```

This puts most frame coverage in the middle of the exchange where contact and scoring action are most likely to happen.

Training mode samples randomly inside each bin. Evaluation mode samples deterministically from each bin, which makes validation/test/inference repeatable.

## Changes Implemented

## 1. Binary-Only Labels

The model was kept to the two real labeled classes:

```text
person_a
person_b
```

We avoided adding `no_point` because there were not enough reliable labeled examples for that class.

## 2. Shared 20-Frame Sampler

Training, validation, test, and inference were aligned around the same sampler in:

```text
data/sampling.py
```

This prevents train/inference mismatch.

## 3. Deterministic Validation/Test/Inference

Validation, test, and inference now use deterministic bin-center sampling. This makes metrics stable enough to compare across runs.

## 4. Label-Safe Horizontal Flips

Training supports label-swapped horizontal flips:

```text
person_a -> person_b
person_b -> person_a
```

Plain random horizontal flips remain disabled because they would corrupt left/right scoring labels.

## 5. Data Contract Checks

Added:

```text
tools/check_data_contract.py
```

It checks split overlap, flip label correctness, and effective label balance after flip expansion.

## 6. Center-Aware Spatial Pooling

Added `left_center_right` pooling in:

```text
models/backbone.py
```

This became part of the best current run.

## 7. Temporal Aggregator Options

Added configurable temporal aggregation:

```text
transformer
mean_pool
attention_pool
```

Files changed:

```text
models/temporal.py
models/referee.py
```

## 8. Optional Feature Deltas

Added optional frame-to-frame embedding deltas through:

```yaml
use_feature_deltas: true/false
```

The best current run keeps this off:

```yaml
use_feature_deltas: false
```

## 9. Safer Augmentations

Added conservative regularization:

```yaml
gaussian_blur_prob: 0.15
jpeg_compression_prob: 0.10
jpeg_quality: [90, 100]
color_jitter:
  brightness: 0.1
  contrast: 0.1
  saturation: 0.05
  hue: 0.02
```

## 10. Cross-Validation Support

Added:

```text
cross_validate.py
data/dataset.py::build_dataloaders_from_samples(...)
```

This allows fold-specific train/validation splits while preserving the held-out test set.

## 11. `--skip-test` Training Option

Added:

```text
train.py --skip-test
```

This lets baseline-search runs stop after validation and avoids repeatedly touching the held-out test split.

## 12. Source Bundle Exporter

Added:

```text
tools/export_source_bundle.py
```

It exports code/config/docs/scripts and current confusion matrix images while excluding training data, checkpoints, videos, caches, and virtual environments.

## Best Current Interpretation

The most useful improvements were the data/model alignment changes:

- fixed binary target
- shared 20-frame sampler
- deterministic evaluation sampling
- label-safe flip expansion
- center-aware spatial pooling
- balanced training batches
- validation-first checkpointing on macro F1

The best current model is not just the one with the highest training accuracy. Several models reached 84-86% training accuracy but validated worse. The best current ROCm run is the one that kept validation accuracy and macro F1 highest together:

```text
rocm_15epoch_center_transformer_hsa_20260512
```

Recommended checkpoint to use from the current ROCm experiments:

```text
checkpoints/rocm_15epoch_center_transformer_hsa_20260512/best.pt
```
