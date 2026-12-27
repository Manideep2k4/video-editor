# Agents

## Architecture
- The EDL (Edit Decision List) JSON is the single source of truth for every edit.
- Typed tools return a `Patch`; `apply_patch` applies it to a copy and validates the result.
- The LLM only plans tool calls; it never touches video or the EDL directly.
- Rendering turns a final EDL into one ffmpeg `-filter_complex` command.
- `space/` wraps this pipeline in Gradio; `research/` holds offline evaluations.

Read `CODEMAP.md` first, open only the files you need; avoid repo-wide search.

## Rules
- Stage files by name only; never `git add -A`; do not push.
- Never open `.env` or print keys. Keep tokens low.

## Final report
Every task ends with a compact final report listing every file created/changed/deleted
(`path | what changed and why`), commit hashes, test counts, and anything uncommitted and why.
