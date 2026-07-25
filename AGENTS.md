# Codex Project Instructions

## Junk Folder Rule

`junk/` is archival quarantine.

During normal project work, Codex must not search, read, summarize, or use files
under `junk/`.

Only inspect `junk/` when one of these is true:

- the user explicitly asks to recover, inspect, or compare archived material
- the user directly references a specific file under `junk/`
- a current non-junk document points to a specific archived file that is needed
  to complete the task

Default broad search commands must exclude `junk/`:

```bash
rg "search term" --glob '!junk/**'
find . -path './junk' -prune -o -type f -print
```

Treat `junk/` as out of scope unless there is a clear reason to enter it.
