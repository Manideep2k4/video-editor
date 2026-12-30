## WHY: One offline command reports quality changes against a stored baseline
## WHAT: Runs cases, renders fixtures, prints a table and compares evals/baseline.json
## RAISES: ffprobe/ffmpeg or config errors; returns 1 on failures/regressions
## CHANGE HERE: Case loop, table columns and baseline comparison
"""Run the offline evaluation harness.

    python -m evals.run --synthetic
    python -m evals.run --synthetic --compare evals/baseline.json

Writes evals/report.json. When no baseline exists yet, the first report is also
saved as evals/baseline.json so later runs can show regressions.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

from editor.agent.loop import run_agent
from editor.agent.planner import RuleBasedPlanner
from editor.edl import Source, new_edl
from editor.index import MediaIndex
from editor.media_probe import stream_display_size
from editor.render import build_command, to_srt

from . import make_fixtures, metrics

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MANIFEST = HERE / "manifest.json"
REPORT = HERE / "report.json"
BASELINE = HERE / "baseline.json"
REGRESSION_TOLERANCE = 0.02


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _probe(path: Path) -> dict:
    out = subprocess.run(
        [
            "ffprobe", "-v", "error", "-show_entries",
            "format=duration:stream=codec_type,width,height:stream_side_data=rotation:stream_tags=rotate",
            "-of", "json", str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        cwd=ROOT,
    ).stdout
    data = json.loads(out)
    streams = data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), {})
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    try:
        w, h, _rot = stream_display_size(video) if video else (0, 0, 0)
    except (KeyError, TypeError, ValueError):
        w, h = 0, 0
    return {
        "duration_s": float(data["format"]["duration"]),
        "width": w,
        "height": h,
        "has_audio": audio is not None,
    }


def _pairs(text: str, start_name: str, end_name: str) -> list[list[float]]:
    starts = [float(x) for x in re.findall(rf"{start_name}:\s*([\d.]+)", text)]
    ends = [float(x) for x in re.findall(rf"{end_name}:\s*([\d.]+)", text)]
    return [[s, e] for s, e in zip(starts, ends) if e > s]


def _render_info(path: Path) -> dict:
    probe = _probe(path)
    info = {
        **probe,
        "frozen_spans": [],
        "black_spans": [],
        "mean_volume_db": None,
    }
    scan = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-nostats", "-i", str(path),
            "-vf", "freezedetect=n=0.003:d=0.5,blackdetect=d=0.5:pix_th=0.10",
            "-an", "-f", "null", "-",
        ],
        capture_output=True,
        text=True,
        cwd=ROOT, check=False,
    )
    if scan.returncode == 0:
        info["frozen_spans"] = _pairs(scan.stderr, "freeze_start", "freeze_end")
        info["black_spans"] = _pairs(scan.stderr, "black_start", "black_end")
    else:
        info["scan_error"] = scan.stderr[-400:]

    if info["has_audio"]:
        level = subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-nostats", "-i", str(path),
                "-af", "volumedetect", "-vn", "-f", "null", "-",
            ],
            capture_output=True,
            text=True,
            cwd=ROOT, check=False,
        )
        match = re.search(r"mean_volume:\s*(-?[\d.]+|-?inf) dB", level.stderr)
        if match:
            try:
                info["mean_volume_db"] = float(match.group(1))
            except ValueError:
                info["mean_volume_db"] = None
    return info


def run_case(case: dict, _fixtures: dict) -> dict:
    expected_path = ROOT / case["expected_file"]
    index_path = ROOT / case["index"]
    video_path = ROOT / case["video"]
    expected = _read_json(expected_path)
    index = MediaIndex(**_read_json(index_path))
    video = _probe(video_path)

    source = Source(
        id=index.source_id,
        path=str(video_path),
        duration_s=index.duration_s,
        width=expected.get("width") or video["width"] or None,
        height=expected.get("height") or video["height"] or None,
        has_audio=video["has_audio"],
    )
    edl = new_edl([source])
    planner = RuleBasedPlanner()
    result = run_agent(case["intent"], edl, {index.source_id: index}, planner)

    out = HERE / "fixtures" / f"{case['id']}.render.mp4"
    srt = out.with_suffix(".srt")
    if srt.exists():
        srt.unlink()
    if result.edl.captions:
        srt.write_text(to_srt(result.edl), encoding="utf-8")
    cmd = build_command(
        result.edl,
        str(out),
        srt_path=str(srt) if result.edl.captions else None,
    )
    rendered = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, check=False)
    if rendered.returncode != 0:
        return {
            "id": case["id"],
            "skipped": False,
            "error": rendered.stderr[-600:],
            "metrics": {},
            "failures": ["render_failed"],
        }

    info = _render_info(out)
    enriched = dict(case, expected=expected)
    values = metrics.evaluate_case(enriched, result.edl, info)
    failures = metrics.check_thresholds(values, case.get("thresholds", {}))
    return {
        "id": case["id"],
        "skipped": False,
        "intent": case["intent"],
        "planner": result.planner,
        "steps": [{"tool": s.tool, "status": s.status, "note": s.note} for s in result.steps],
        "findings": [f.code for f in result.findings],
        "edl": {
            "duration_s": round(result.edl.duration_s, 4),
            "clips": len(result.edl.clips),
            "captions": len(result.edl.captions),
            "aspect": result.edl.output.aspect,
        },
        "render": info,
        "metrics": values,
        "failures": failures,
    }


def _fmt(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def _print_table(results: list[dict]) -> None:
    keys = ["speech_retention", "silence_iou", "filler_recall", "caption_coverage",
            "caption_edge_error_s", "aspect_correct", "validator_issues",
            "duration_error_s", "render_sanity", "framing_score", "word_error_rate"]
    print("case       " + " ".join(f"{k[:9]:>9}" for k in keys) + "  status")
    for row in results:
        if row.get("skipped"):
            print(f"{row['id']:<10} {'skipped':>82}")
            continue
        vals = " ".join(f"{_fmt(row['metrics'].get(k)):>9}" for k in keys)
        status = "FAIL " + ", ".join(row["failures"]) if row["failures"] else "PASS"
        print(f"{row['id']:<10} {vals}  {status}")


def _compare(baseline_path: Path, results: list[dict]) -> list[str]:
    if not baseline_path.exists():
        print(f"error: baseline not found: {baseline_path}", file=sys.stderr)
        return ["baseline missing"]
    base = {c["id"]: c for c in _read_json(baseline_path).get("cases", [])}
    regressions: list[str] = []
    print("\ncomparison with baseline (- means better):")
    for row in results:
        if row.get("skipped") or row["id"] not in base:
            continue
        old = base[row["id"]].get("metrics", {})
        for name, value in row["metrics"].items():
            if value is None or name not in old or old[name] is None:
                continue
            delta = float(value) - float(old[name])
            if abs(delta) < 1e-9:
                continue
            lower_is_better = name in {
                "caption_edge_error_s", "validator_issues", "duration_error_s", "word_error_rate"
            }
            worse = delta > REGRESSION_TOLERANCE if lower_is_better else delta < -REGRESSION_TOLERANCE
            mark = "REGRESSION" if worse else "improved" if (
                delta < -REGRESSION_TOLERANCE if lower_is_better else delta > REGRESSION_TOLERANCE
            ) else ""
            if mark:
                print(f"  {row['id']}.{name}: {old[name]} -> {value} ({delta:+.3f}) {mark}")
            if worse:
                regressions.append(f"{row['id']}.{name}: {old[name]} -> {value}")
    if not regressions:
        print("  no regressions")
    return regressions


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.run", description=__doc__)
    parser.add_argument("--synthetic", action="store_true", help="only offline generated fixtures")
    parser.add_argument("--compare", metavar="BASELINE.json", default=None)
    args = parser.parse_args(argv)

    make_fixtures.ensure_all()
    manifest = _read_json(MANIFEST)
    results: list[dict] = []
    for case in manifest["cases"]:
        if args.synthetic and case.get("requires_media"):
            continue
        needed = [ROOT / case["video"], ROOT / case["index"], ROOT / case["expected_file"]]
        if case.get("requires_media") and not all(p.exists() for p in needed):
            results.append({"id": case["id"], "skipped": True, "reason": "media/index not present"})
            continue
        results.append(run_case(case, {}))

    report = {"version": 1, "cases": results}
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if not BASELINE.exists() and args.compare is None:
        BASELINE.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"baseline: wrote {BASELINE.relative_to(ROOT)}")

    _print_table(results)
    failures = [f"{r['id']}: {f}" for r in results if not r.get("skipped") for f in r["failures"]]
    regressions = _compare(ROOT / args.compare, results) if args.compare else []
    print(f"\nreport: {REPORT.relative_to(ROOT)}")
    if failures or regressions:
        for line in failures + regressions:
            print(f"FAIL: {line}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
