---
title: Agentic video editor
emoji: 🎬
colorFrom: blue
colorTo: purple
sdk: gradio
app_file: app.py
pinned: false
---

# Agentic video editor

Upload a short talking-head video, type an instruction, and the app plans concrete edit steps (cut silences, remove fillers, add captions, crop aspect, apply a colour grade). You review the plan, untick anything you don't want, then render.

## What it does
- Transcribes speech with Groq Whisper (`--asr --engine groq`) for the languages you select (Hindi, Telugu, English by default).
- Builds a media index (silence detection, no VAD / no audio-class / no visual-importance on the Space).
- Plans edits with the Groq LLM planner and falls back to the rule-based planner when needed.
- Shows each step as a selectable item with estimated seconds saved, then renders the selected steps with ffmpeg.
- Lets you download the rendered video, captions `.srt`, and the plan JSON.

## Your Groq API key
- The key is used **only for the request** (transcription + planning) and is **never stored**, logged, or written to disk.
- It is set in the process environment only inside a lock for the duration of the request and removed in `finally`.
- Bring your own free Groq key (`gsk_...`).

## Limits
- Max upload: **40 MB**.
- Max duration: **60 seconds**.
- Supported uploads: mp4, mov, mkv, webm, m4v, avi.
- One render at a time (`queue` concurrency limit 1).

## Language focus
Optimised for short talking-head clips in **Hindi (`hi`)**, **Telugu (`te`)**, and **English (`en`)**. You can tick which languages to allow before analysing.

## Notes
- This Space pins the editor package to a specific commit for reproducible builds.
- `fonts-noto-core` is installed so burned captions can render Devanagari and Telugu text.
