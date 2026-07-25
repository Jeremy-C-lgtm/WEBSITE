# Random Proportional Flip and Lightweight Cross-Validation Plan

## Goal

Replace the current always-on training flip expansion with random proportional
label-safe horizontal flips, then validate the change with a small
cross-validation pass before using the held-out test set again.

Current behavior:

```text
144 original train clips
+ 144 flipped label-swapped copies
= 288 fixed training samples per epoch
```

Target behavior:

```text
144 original train clips
each clip has p chance of horizontal flip during training
if flipped, label is swapped
validation/test remain deterministic and unflipped
```

This should keep the useful left/right invariance while reducing the risk that
the model overfits to a perfectly mirrored artificial dataset.

## Why Change This

The dataset is small:

```text
original clips: 208
train: 144
val: 31
test: 33
```

The train split is already close to balanced:

```text
person_a: 74
person_b: 70
```

Because class balance is already reasonable, duplicating every training clip
with a mirrored copy is probably more augmentation than the model needs. It may
help validation stability, but it also doubles the number of highly correlated
training samples. A random proportional flip gives the model variation without
making every mirrored clip a permanent second data point.

## Implementation Plan

## 1. Add A Configurable Flip Probability

Add a training config option:

```yaml
augmentation:
  horizontal_flip_label_swap: true
  horizontal_flip_label_swap_prob: 0.5
```

Recommended starting values:

```text
0.00 = no label-swapped flips
0.25 = light flip regularization
0.50 = balanced random flip regularization
1.00 = every sample flipped when selected, but not duplicated
```

The first experiment should use:

```text
horizontal_flip_label_swap_prob: 0.5
```

## 2. Stop Expanding The Train Dataset With Fixed Flip Copies

Current code path:

```text
data/dataset.py::_with_label_swapped_horizontal_flips(...)
```

This currently returns:

```text
original samples + flipped samples
```

Change the training dataset behavior so it keeps only the original train
samples and decides at `__getitem__` time whether to flip.

Desired behavior:

```python
if training and horizontal_flip_label_swap and random() < flip_prob:
    mirror every sampled frame
    label = 1 - label
else:
    keep frames and label unchanged
```

Important constraints:

- Only apply this to the training dataset.
- Never apply this to validation or test.
- Never use ordinary horizontal flip without label swap.
- Do not shuffle frame order; temporal order is part of the signal.

## 3. Keep Deterministic Evaluation

Validation, test, and inference should remain unchanged:

```text
eval sampler: deterministic 20-frame unequal partition
eval transforms: deterministic resize/normalize
horizontal flip: disabled
label swap: disabled
```

This keeps metrics comparable across runs.

## 4. Update Data Contract Checks

Update `tools/check_data_contract.py` so it reports:

```text
original train clips
effective train dataset length
configured flip probability
whether val/test flip probability is zero
```

The old expectation:

```text
effective train with flips: 288
```

should become something like:

```text
train clips: 144
random label-swapped flip probability: 0.50
expected flipped views per epoch: about 72
val/test flipped views: 0
```

## 5. Add A Small Unit/Smoke Test

Add a minimal check that proves:

- a flipped `person_a` sample returns label `person_b`
- a flipped `person_b` sample returns label `person_a`
- validation/test datasets never flip labels
- the dataset length stays equal to the original train split when random flips
  are enabled

This prevents accidentally reintroducing label corruption.

## Lightweight Cross-Validation Plan

## 1. Use Existing CV Script

Use the existing:

```text
cross_validate.py
```

It already follows the right protocol:

- create the normal train/val/test split
- freeze the held-out test split
- combine train+val into the development pool
- run stratified K-fold only on that development pool
- leave test unused during model selection

## 2. Keep CV Non-Intensive

Start with:

```text
3 folds
6 to 8 epochs per fold
same resnet18 backbone
temporal_dim: 128
temporal_layers: 2
batch_size: 2
```

Avoid testing larger transformer variants during this first flip experiment.
The purpose is to measure whether random proportional flipping is healthier
than fixed full duplication.

## 3. Compare Four Flip Settings

Run the same lightweight CV protocol for:

```text
flip_prob: 0.00
flip_prob: 0.25
flip_prob: 0.50
current fixed duplicate-flip baseline, if still available
```

Primary metrics:

```text
mean validation accuracy across folds
mean validation macro F1 across folds
std validation macro F1 across folds
recall_person_a / recall_person_b balance
```

Preferred result:

```text
best or near-best macro F1
lower fold-to-fold variance
less recall imbalance between person_a and person_b
```

Do not choose a setting based only on one fold.

## 4. Suggested Commands

After implementation, use quick smoke runs first:

```bash
python cross_validate.py --dataset "training data" --config configs/default.yaml --device cuda --folds 3 --epochs 1
```

Then run the real lightweight CV:

```bash
python cross_validate.py --dataset "training data" --config configs/default.yaml --device cuda --folds 3 --epochs 8
```

For separate flip probabilities, create small config variants:

```text
configs/flip_prob_000.yaml
configs/flip_prob_025.yaml
configs/flip_prob_050.yaml
```

Each should only change the flip probability and output paths.

## Decision Rule

Use random proportional flipping if it improves or preserves mean macro F1 while
reducing instability compared with fixed full flip duplication.

Recommended starting checkpoint-selection rule:

```text
save_best_metric: val_f1_macro
```

Only after choosing the flip probability from cross-validation should the final
candidate be trained on the normal train split and evaluated once on the frozen
held-out test split.

## Expected Outcome

This change should make training less dependent on duplicated mirrored samples
while preserving the useful left/right augmentation signal. It may not increase
single-split validation accuracy immediately, but it should give a cleaner read
on generalization and reduce the chance that a model looks good on validation
but falls back toward chance on the held-out test set.
