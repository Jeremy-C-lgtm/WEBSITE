# Project Cleanup Summary

Date: 2026-05-19

Status: implemented

## What Changed

Created organized project folders:

```text
docs/active/
docs/implemented/
docs/read/
docs/handoffs/
docs/reference/
runs/recent/
junk/2026-05-19_cleanup_hold/
```

Moved persistent Markdown files into `docs/` using the
`status__YYYY-MM-DD__name.md` convention.

Moved the latest/relevant run helpers into:

```text
runs/recent/
```

Moved older completed run helpers, one-off WSL/PowerShell setup scripts,
completed handoff clutter, and superseded notes into:

```text
junk/2026-05-19_cleanup_hold/
```

No files were deleted.

## Root Files Intentionally Kept

The root now keeps active source entry points, current matrices, package
metadata, and Codex instructions:

```text
AGENTS.md
train.py
evaluate.py
cross_validate.py
requirements.txt
SOURCE_BUNDLE_MANIFEST.json
confusion_matrix_val.png
confusion_matrix_test.png
```

Source/config directories remain in place.

## Important Rule

Future Codex agents should treat `junk/` as archival quarantine and avoid
searching or reading it unless the user explicitly asks for archived material.
