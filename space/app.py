## WHY: Provide a small public Hugging Face Space UI for the editor
## WHAT: Gradio app that indexes a video, plans edits, lets the user pick steps, and renders
## RAISES: gr.Error for friendly user-facing failures; never exposes tracebacks or API keys
## CHANGE HERE: UI wiring, defaults, and request lifecycle

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

import gradio as gr

from editor.agent import FallbackPlanner, LLMPlanner, RuleBasedPlanner, run_agent
from editor.agent.plan_items import PlanItem, apply_selected, plan_items
from editor.edl import Edl, Source, new_edl
from editor.index import MediaIndex
from editor.index.asr_groq import GroqTranscriber
from editor.index.pipeline import build_index
from editor.llm import OpenAICompatClient
from editor.llm.providers import PRESETS
from editor.media_probe import probe_display_size
from editor.render import build_command, to_srt
from limits import friendly_error, validate_upload

_LOCK = threading.Lock()
QUALITY_CHOICES = ["fast", "balanced", "high"]
LANG_CHOICES = ["te", "hi", "en"]
GROQ_URL = "https://api.groq.com/openai/v1"
PLANNER_MODEL = PRESETS["groq"].default_model


def _make_planner(api_key: str):
    client = OpenAICompatClient(base_url=GROQ_URL, api_key=api_key, model=PLANNER_MODEL, provider="groq")
    return FallbackPlanner(LLMPlanner(client), RuleBasedPlanner())


def _make_transcriber(languages: list[str]) -> GroqTranscriber:
    allowed = [l.strip().lower() for l in (languages or []) if l and str(l).strip()]
    chunk_s = 10.0 if len(allowed) >= 2 else 25.0
    return GroqTranscriber(
        language=None,
        allowed_languages=allowed or None,
        verify_model=None,
        chunk_s=chunk_s,
        max_attempts=4,
        compare_indic=None,
    )


def _with_groq_key(api_key: str, fn):
    # GroqTranscriber reads GROQ_API_KEY from env; keep it scoped to this request.
    with _LOCK:
        old = os.environ.get("GROQ_API_KEY")
        old_editor = os.environ.get("EDITOR_LLM_API_KEY")
        os.environ["GROQ_API_KEY"] = api_key
        os.environ["EDITOR_LLM_API_KEY"] = api_key
        try:
            return fn()
        finally:
            for name, old_val in (("GROQ_API_KEY", old), ("EDITOR_LLM_API_KEY", old_editor)):
                if old_val is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = old_val


def _probe_size(path: str) -> tuple[int | None, int | None]:
    """Rotation-aware (display_width, display_height) of the first video stream."""
    dw, dh, _rot = probe_display_size(path)
    return dw, dh


def _item_label(item: dict) -> str:
    saved = float(item.get("seconds_saved", 0.0) or 0.0)
    label = str(item.get("label") or item.get("tool") or "step")
    if item.get("flagged"):
        label = f"{label} (flagged: would cut too much)"
    return f"{label} (-{saved:.1f} s)" if saved > 0 else label


def _build_state(video_path: str, instruction: str, api_key: str, languages: list[str]):
    def work():
        index = build_index("v1", video_path, _make_transcriber(languages), use_vad=False, jobs=1)
        width, height = _probe_size(video_path)
        source = Source(
            id="v1",
            path=os.path.abspath(video_path),
            duration_s=float(index.duration_s),
            width=width,
            height=height,
            has_audio=True,
        )
        edl = new_edl([source])
        result = run_agent(instruction, edl, {"v1": index}, _make_planner(api_key))
        items = plan_items(edl, result.steps)
        return {
            "video_path": os.path.abspath(video_path),
            "instruction": instruction,
            "edl_before": edl.model_dump(),
            "indexes": {"v1": index.model_dump()},
            "items": [i.model_dump() for i in items],
            "planner": result.planner,
            "clarification": result.clarification,
        }

    return _with_groq_key(api_key, work)


def analyse(video, instruction, api_key, languages, quality):
    try:
        video_path, text, key, _duration = validate_upload(video, instruction, api_key)
        langs = [l for l in (languages or []) if l in LANG_CHOICES] or ["te", "hi", "en"]
        state = _build_state(video_path, text, key, langs)
        items = state.get("items", [])
        choices = [(_item_label(it), it["id"]) for it in items]
        values = [it["id"] for it in items if it.get("selected", True)]
        total = round(sum(float(it.get("seconds_saved", 0.0) or 0.0) for it in items), 1)
        msg = f"Planned {len(items)} step(s). Estimated time saved: {total:.1f} s. Untick any step you don't want."
        if state.get("clarification") and not items:
            msg = str(state["clarification"])
        elif not items:
            msg = "No editable steps were planned for that instruction. Try: cut silences, remove filler words, add captions, or make it vertical."
        return state, gr.update(choices=choices, value=values, visible=True), msg, gr.update(visible=bool(items))
    except gr.Error:
        raise
    except Exception as exc:  # noqa: BLE001
        raise gr.Error(friendly_error(exc, api_key or "")) from None


def _cleanup_state_dir(state: dict | None):
    old = (state or {}).get("workdir")
    if old and os.path.isdir(old):
        shutil.rmtree(old, ignore_errors=True)


def render_selected(state, selected_ids, quality):
    if not state or not state.get("items"):
        raise gr.Error("Analyse a video first.")
    try:
        edl_before = Edl.model_validate(state["edl_before"])
        plan = [PlanItem.model_validate(it) for it in state["items"]]
        chosen_ids = set(selected_ids or [])
        wanted = {it.id for it in plan if it.id in chosen_ids or _item_label(it.model_dump()) in chosen_ids}
        indexes = {
            k: MediaIndex.model_validate(v)
            for k, v in (state.get("indexes") or {}).items()
        } or None
        result = apply_selected(
            edl_before, plan, wanted, indexes, intent=state.get("instruction") or ""
        )

        _cleanup_state_dir(state)
        workdir = Path(tempfile.mkdtemp(prefix="editor-space-"))
        state["workdir"] = str(workdir)
        out_path = workdir / "edit.mp4"
        srt_path = workdir / "captions.srt"
        plan_path = workdir / "plan.json"

        cmd = build_command(result, str(out_path), quality=(quality or "balanced"))
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise gr.Error("Video rendering failed. Try a different quality or a shorter clip.")

        srt_path.write_text(to_srt(result), encoding="utf-8")
        plan_doc = {
            "instruction": state.get("instruction"),
            "planner": state.get("planner"),
            "selected_ids": sorted(wanted),
            "items": state.get("items", []),
            "skipped": [i.model_dump() for i in result.skipped],
            "rejected": [i.model_dump() for i in result.rejected],
        }
        plan_path.write_text(json.dumps(plan_doc, indent=2, ensure_ascii=False), encoding="utf-8")
        return str(out_path), str(srt_path), str(plan_path), state
    except gr.Error:
        raise
    except Exception as exc:  # noqa: BLE001
        # ffmpeg/subprocess errors get a friendly message; never leak key/traceback
        raise gr.Error(friendly_error(exc, "")) from None


def build_demo():
    with gr.Blocks(title="Agentic video editor") as demo:
        gr.Markdown(
            "# Agentic video editor\n"
            "Upload a short talking-head video, describe the edit, and pick which planned steps to apply.\n\n"
            "**Privacy:** your Groq API key is used only for this request and is never stored. "
            "This Space is focused on Hindi/Telugu/English speech."
        )
        state = gr.State({})
        with gr.Row():
            video = gr.Video(label="Video (max 40 MB / 60 s)")
            with gr.Column():
                instruction = gr.Textbox(label="Instruction", placeholder="e.g. cut silences, add captions, make it vertical", lines=2)
                api_key = gr.Textbox(label="Groq API key", type="password", placeholder="gsk_...")
                languages = gr.CheckboxGroup(choices=LANG_CHOICES, value=["te", "hi", "en"], label="Speech languages")
                quality = gr.Dropdown(choices=QUALITY_CHOICES, value="balanced", label="Render quality")
        analyse_btn = gr.Button("Analyse", variant="primary")
        status = gr.Markdown("")
        steps = gr.CheckboxGroup(label="Plan (tick steps to apply)", choices=[], value=[], visible=False)
        render_btn = gr.Button("Render", visible=False)
        out_video = gr.Video(label="Rendered video")
        with gr.Row():
            srt_file = gr.File(label="Captions (.srt)")
            plan_file = gr.File(label="Plan (JSON)")

        analyse_btn.click(
            analyse,
            inputs=[video, instruction, api_key, languages, quality],
            outputs=[state, steps, status, render_btn],
        )
        render_btn.click(
            render_selected,
            inputs=[state, steps, quality],
            outputs=[out_video, srt_file, plan_file, state],
        )

    demo.queue(default_concurrency_limit=1)
    return demo


demo = build_demo()

if __name__ == "__main__":
    demo.launch()
