## WHY: Expose cheap proxy rendering and inspection
## WHAT: Exports PreviewResult, inspect_preview, probe_media, render_preview and scan_video
## RAISES: re-export errors follow the imported modules
## CHANGE HERE: Add a name here when it becomes part of the public preview API
"""Cheap preview rendering and signal-based inspection for the verify loop."""

from .inspect import inspect_preview, probe_media, scan_video
from .render import render_preview
from .schema import PreviewResult

__all__ = [
    "PreviewResult",
    "inspect_preview",
    "probe_media",
    "render_preview",
    "scan_video",
]
