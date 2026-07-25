# Codebase Cleanup and Organization Plan

Date: 2026-05-19

Purpose: give Codex a clear policy for keeping this project directory clean,
traceable, and easy to resume. This document is a plan and handoff. Do not move
or delete files until the user explicitly approves the cleanup pass.

## Goals

Keep the project root focused on active source code and current project state.

The root should contain:

- core source directories
- active configs
- current project overview
- latest validation/test confusion matrices
- the most recent run scripts needed for reproduction
- current plans and handoffs

Older completed notes, stale run helpers, old logs, old PowerShell/WSL checks,
and superseded experiment files should move out of the root so the next Codex
agent does not confuse old status with current status.

## Proposed Folder Layout

```text
.
├── data/
├── evaluation/
├── inference/
├── models/
├── training/
├── utils/
├── tools/
├── configs/
├── docs/
│   ├── active/
│   ├── implemented/
│   ├── read/
│   ├── handoffs/
│   └── reference/
├── runs/
│   ├── active/
│   └── recent/
├── junk/
│   └── 2026-05-19_cleanup_hold/
├── train.py
├── evaluate.py
├── cross_validate.py
├── requirements.txt
├── PROJECT_OVERVIEW.md
├── confusion_matrix_val.png
└── confusion_matrix_test.png
```

## Markdown Naming Policy

Every Markdown file created after this cleanup should include:

```text
status__YYYY-MM-DD__short-name.md
```

Allowed status values:

```text
planned
implemented
read
active
superseded
reference
handoff
```

Examples:

```text
planned__2026-05-19__random-proportional-flip-cv.md
read__2026-05-19__model-review-verdicts.md
implemented__2026-05-19__valid-changes.md
handoff__2026-05-19__gpu-agent-handoff.md
```

Meaning:

- `planned`: proposed but not yet implemented.
- `implemented`: changes were made and verified.
- `read`: Codex read this file and used it as context, but did not change code.
- `active`: current source of truth or current working plan.
- `superseded`: kept for history, no longer current.
- `reference`: persistent setup or usage information.
- `handoff`: instructions intended for another machine, GPU agent, or future Codex run.

## Persistent Files To Keep Accessible

Move persistent documents into `docs/` instead of leaving every note in the
project root.

Suggested persistent docs:

```text
PROJECT_OVERVIEW.md
GPU_CODEX_COMMANDS.md
ROCM_WSL_SETUP.md
MODEL_REVIEW_VERDICTS.md
VALID_CHANGES_IMPLEMENTED.md
CHANGES_AND_VALIDATION_ACCURACY_SUMMARY.md
RANDOM_PROPORTIONAL_FLIP_AND_CV_PLAN.md
CODEBASE_CLEANUP_ORGANIZATION_PLAN_2026-05-19.md
```

Suggested destination:

```text
docs/active/active__2026-05-19__project-overview.md
docs/reference/reference__2026-05-19__gpu-codex-commands.md
docs/reference/reference__2026-05-19__rocm-wsl-setup.md
docs/read/read__2026-05-19__model-review-verdicts.md
docs/implemented/implemented__2026-05-19__valid-changes.md
docs/implemented/implemented__2026-05-19__changes-validation-accuracy-summary.md
docs/active/planned__2026-05-19__random-proportional-flip-cv.md
docs/active/planned__2026-05-19__codebase-cleanup-organization.md
```

Keep `PROJECT_OVERVIEW.md` in the root only if the team wants a single visible
entry point. Otherwise move it to `docs/active/` and create a short root
`README.md` that points there.

## Old Or Finished Files

Create a dated junk holding folder before removing anything:

```text
junk/2026-05-19_cleanup_hold/
```

This folder is for old files that are probably no longer needed but should not
be deleted yet.

Examples from the current folder that could move to junk after review:

```text
enable_wsl_admin.ps1
wsl_gpu_check.py
wsl_one_step_check.py
wsl_step_timing.py
summary_changes.py
ZIP_SOURCE_HANDOFF (1).md
major_changes.md/
```

Why:

- these appear to be setup, one-off checks, or completed handoff artifacts
- they are useful for recovery, but noisy in the project root

Do not move source directories, current configs, or current evaluator/training
scripts into junk.

## Run Script Cleanup

Keep only active or recent run scripts in the root or under `runs/recent/`.

Current run/evaluation helpers found in root:

```text
run_8epoch_val_loss.sh
run_12epoch_flips_hsa_20260511.sh
run_15epoch_center_transformer_hsa_20260512.sh
run_16epoch.sh
evaluate_best_8epoch_val_loss.sh
evaluate_best_16epoch_test.sh
```

Suggested rule:

- keep the last 3 useful epoch run scripts
- move older completed run scripts to `junk/2026-05-19_cleanup_hold/runs_old/`
- keep final evaluation commands only if they reproduce the latest matrices

Example for this folder:

```text
runs/recent/run_12epoch_flips_hsa_20260511.sh
runs/recent/run_15epoch_center_transformer_hsa_20260512.sh
runs/recent/run_16epoch.sh
```

Potential junk/archive candidates:

```text
junk/2026-05-19_cleanup_hold/runs_old/run_8epoch_val_loss.sh
junk/2026-05-19_cleanup_hold/runs_old/evaluate_best_8epoch_val_loss.sh
```

If `evaluate_best_16epoch_test.sh` is still needed to reproduce the latest
test matrix, move it to:

```text
runs/recent/evaluate_best_16epoch_test.sh
```

Otherwise place it in the dated junk holding folder.

## Logs And Generated Artifacts

The current source bundle does not include a `logs/` directory, but future GPU
runs may create one.

Policy for logs:

- keep only the latest 3 epoch/run folders needed for comparison
- keep the latest `confusion_matrix_val.png`
- keep the latest `confusion_matrix_test.png`
- keep the latest `training_metrics.csv` for the selected model
- move older logs to `junk/YYYY-MM-DD_cleanup_hold/logs_old/`

If timestamped run artifacts exist, keep the newest per split:

```text
logs/run_artifacts/confusion_matrix_val_<latest>.png
logs/run_artifacts/confusion_matrix_test_<latest>.png
```

Move older duplicates to junk rather than deleting them immediately.

## Config Cleanup

Configs are important for reproducibility. Do not junk configs just because a
run is old.

Suggested organization:

```text
configs/default.yaml
configs/active/
configs/archive/
```

Example active configs:

```text
configs/default.yaml
configs/rocm_15epoch_center_transformer_hsa_20260512.yaml
configs/rocm_12epoch_center_mean_pool.yaml
configs/rocm_12epoch_center_attention_deltas.yaml
```

Example archive candidates after review:

```text
configs/archive/rocm_3epoch.yaml
configs/archive/rocm_5epoch.yaml
configs/archive/rocm_no_recrop_12epoch.yaml
configs/archive/rocm_anti_collapse_15epoch.yaml
configs/archive/rocm_anti_collapse_16epoch.yaml
configs/archive/rocm_anti_collapse_8epoch_val_loss.yaml
```

Archive configs should stay in the repo because they document experiments.
They should not go to junk unless they are broken, duplicated, or not useful.

## Example Cleanup For The Current Folder

Example only. Review before running.

Create folders:

```text
docs/active/
docs/implemented/
docs/read/
docs/handoffs/
docs/reference/
runs/recent/
junk/2026-05-19_cleanup_hold/
junk/2026-05-19_cleanup_hold/runs_old/
```

Move persistent Markdown:

```text
MODEL_REVIEW_VERDICTS.md
  -> docs/read/read__2026-05-19__model-review-verdicts.md

VALID_CHANGES_IMPLEMENTED.md
  -> docs/implemented/implemented__2026-05-19__valid-changes.md

CHANGES_AND_VALIDATION_ACCURACY_SUMMARY.md
  -> docs/implemented/implemented__2026-05-19__changes-validation-accuracy-summary.md

RANDOM_PROPORTIONAL_FLIP_AND_CV_PLAN.md
  -> docs/active/planned__2026-05-19__random-proportional-flip-cv.md

GPU_CODEX_COMMANDS.md
  -> docs/reference/reference__2026-05-19__gpu-codex-commands.md

ROCM_WSL_SETUP.md
  -> docs/reference/reference__2026-05-19__rocm-wsl-setup.md
```

Move handoffs:

```text
GPU_AGENT_HANDOFF.md/GPU_AGENT_HANDOFF.md
  -> docs/handoffs/handoff__2026-05-19__gpu-agent-handoff.md

ZIP_SOURCE_HANDOFF (1).md
  -> junk/2026-05-19_cleanup_hold/ZIP_SOURCE_HANDOFF (1).md
```

Move recent run scripts:

```text
run_12epoch_flips_hsa_20260511.sh
  -> runs/recent/run_12epoch_flips_hsa_20260511.sh

run_15epoch_center_transformer_hsa_20260512.sh
  -> runs/recent/run_15epoch_center_transformer_hsa_20260512.sh

run_16epoch.sh
  -> runs/recent/run_16epoch.sh
```

Move older completed run helpers:

```text
run_8epoch_val_loss.sh
  -> junk/2026-05-19_cleanup_hold/runs_old/run_8epoch_val_loss.sh

evaluate_best_8epoch_val_loss.sh
  -> junk/2026-05-19_cleanup_hold/runs_old/evaluate_best_8epoch_val_loss.sh
```

Move old setup/check scripts only after confirming they are no longer active:

```text
enable_wsl_admin.ps1
  -> junk/2026-05-19_cleanup_hold/enable_wsl_admin.ps1

wsl_gpu_check.py
  -> junk/2026-05-19_cleanup_hold/wsl_gpu_check.py

wsl_one_step_check.py
  -> junk/2026-05-19_cleanup_hold/wsl_one_step_check.py

wsl_step_timing.py
  -> junk/2026-05-19_cleanup_hold/wsl_step_timing.py
```

Keep in root:

```text
train.py
evaluate.py
cross_validate.py
requirements.txt
SOURCE_BUNDLE_MANIFEST.json
confusion_matrix_val.png
confusion_matrix_test.png
```

Keep source directories in place:

```text
data/
evaluation/
inference/
models/
training/
utils/
tools/
etc/
configs/
```

## Safety Rules For Codex

Before moving files:

1. List proposed moves.
2. Ask for user approval.
3. Create the dated junk folder first.
4. Move files, do not delete them.
5. Do not move source code unless it is part of a clear refactor.
6. Do not move checkpoint files or training data unless specifically asked.
7. Do not overwrite files with the same destination name.
8. After moving, run a quick import/compile check if Python paths changed.

Recommended verification after cleanup:

```bash
python -m py_compile train.py evaluate.py cross_validate.py models/*.py data/*.py training/*.py evaluation/*.py inference/*.py utils/*.py tools/*.py
```

If scripts are moved under `runs/recent/`, update any docs that reference their
old root paths.

## Done Criteria

Cleanup is complete when:

- root contains only active source, current entry docs, current matrices, and
  essential scripts
- persistent docs are renamed by status, date, and name
- old completed files are in `junk/2026-05-19_cleanup_hold/`
- recent run helpers are in `runs/recent/`
- no source import paths are broken
- a short cleanup summary is added to `docs/implemented/`
