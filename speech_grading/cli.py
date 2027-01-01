"""Command-line interface for orator.

Examples:
  orator sample.json --html report.html --json report.json
  orator talk.wav --backend faster-whisper --acoustic --html report.html
  orator talk.wav --content-request --occasion "wedding toast"     (then have an agent or person fill it in)
  orator talk.wav --content-json reply.json --html report.html
  orator talk.wav --backend crisper-whisper --allow-noncommercial
  orator meeting.json --group --out-dir out/meeting
  orator "Zoom/Audio Record" --group --acoustic --asr-model small.en --out-dir out/zoom
"""

from __future__ import annotations

import argparse
import importlib.util
import datetime
import json
import os
import sys
from typing import Optional

from .config import Config, load_config
from .content import build_content_request
from .group import grade_group
from .pipeline import load_input, run_pipeline
from .report import render_group_html, render_group_json, render_html, render_json, why


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="orator", description="Grade a speech sample.")
    p.add_argument("input", help="audio (.wav/.mp3/...), video (.mp4/.mov/...), Transcript JSON (.json), "
                                 "text (.txt/.md/.vtt/.srt), or a folder of per-speaker audio tracks")
    p.add_argument("--config", help="YAML/JSON config file", default=None)
    p.add_argument("--backend", default=None,
                   choices=["faster-whisper", "crisper-whisper", "vosk"],
                   help="ASR backend (default: faster-whisper)")
    p.add_argument("--allow-noncommercial", action="store_true",
                   help="permit CC BY-NC backends (CrisperWhisper)")
    p.add_argument("--llm", dest="use_llm", action="store_true",
                   help="use Claude for word-choice (needs ANTHROPIC_API_KEY); else offline")
    p.add_argument("--offline", dest="use_llm", action="store_false",
                   help="force the offline lexicon word-choice analyzer")
    p.add_argument("--effort", default=None, choices=["low", "medium", "high"],
                   help="LLM effort (default: high)")
    p.add_argument("--wordchoice-json", default=None,
                   help="agent-handoff: use word-choice findings from this JSON (no API key)")
    p.add_argument("--emit-request", nargs="?", const=True, default=None,
                   help="also write the agent word-choice request packet "
                        "(default <input>.llm-request.json)")
    p.add_argument("--content-request", nargs="?", const=True, default=None, metavar="PATH",
                   help="write the content judging packet for an agent or person to fill in "
                        "(default <input>.content-request.json; --group writes one per speaker in --out-dir)")
    p.add_argument("--content-json", default=None, metavar="PATH",
                   help="score content from this filled-in reply (--group: a folder of <speaker>.json)")
    p.add_argument("--occasion", default=None, help="content judging: what the speech was for")
    p.add_argument("--audience", default=None, help="content judging: who it was for")
    p.add_argument("--acoustic", action=argparse.BooleanOptionalAction, default=None,
                   help="measure pitch, loudness and silence from the audio (on when its packages are installed)")
    p.add_argument("--html", default=None, help="write an HTML report to this path")
    p.add_argument("--json", dest="json_out", default=None,
                   help="write a JSON report to this path")
    p.add_argument("--log", default=None,
                   help="append a one-line summary row to this markdown ledger "
                        "(circles every grade back to one place)")
    p.add_argument("--mode", default=None,
                   choices=["default", "zoom", "phone", "stage", "interview"],
                   help="speaking mode: sets visual cues and thresholds; stage (speeches) also uses a 110 to 150 wpm pace band")
    p.add_argument("--visual-rows", default=None,
                   help="video only: write windowed visual feature JSONL here (training data)")
    p.add_argument("--camera-level", action="store_true",
                   help="video only: camera sits at eye level, so head angle (chin up) is meaningful")
    p.add_argument("--av-offset", type=float, default=None, metavar="SEC",
                   help="video only: seconds added to transcript times so sentence ends line up with video frames")
    p.add_argument("--speaker", default=None,
                   help="grade words for this speaker label only (e.g. SPEAKER_00 or Alice)")
    p.add_argument("--group", action="store_true",
                   help="grade every labelled speaker: <label>.html/.json plus group.html/.json in --out-dir")
    p.add_argument("--out-dir", default="orator-group",
                   help="--group output folder (default: orator-group)")
    p.add_argument("--asr-language", default=None, metavar="CODE",
                   help="Whisper language (default en; 'auto' = detect)")
    p.add_argument("--asr-model", default=None,
                   help="faster-whisper model size (default: medium, decoded as English; e.g. small.en for speed)")
    p.add_argument("--diarize", action="store_true",
                   help="one shared mic (stage, room): split speakers by voice, then use --group or --speaker")
    p.add_argument("--speakers", type=int, default=None, metavar="N",
                   help="--diarize: number of speakers if known (better than automatic)")
    p.add_argument("--names", default=None,
                   help="--diarize: comma-separated names in order of who speaks first (default Speaker 1..N)")
    p.set_defaults(use_llm=None)
    return p


def _config_from_args(args) -> Config:
    cfg = load_config(args.config)
    if args.backend:
        cfg.asr_backend = args.backend
    if args.allow_noncommercial:
        cfg.allow_noncommercial = True
    if args.use_llm is not None:
        cfg.use_llm = args.use_llm
    if args.effort:
        cfg.llm_effort = args.effort
    # Without the audio measures there is no physical total, so they are on unless declined or not installed.
    if args.acoustic is not None:
        cfg.enable_acoustic = args.acoustic
    elif cfg.enable_acoustic is None:
        cfg.enable_acoustic = all(importlib.util.find_spec(m) for m in ("parselmouth", "librosa"))
    if args.wordchoice_json:
        cfg.wordchoice_json = args.wordchoice_json
    if args.content_json:
        cfg.content_json = args.content_json
    if args.occasion:
        cfg.occasion = args.occasion
    if args.audience:
        cfg.audience = args.audience
    if args.mode:
        cfg.mode = args.mode
    if args.visual_rows:
        cfg.visual_rows = args.visual_rows
    if args.speaker:
        cfg.speaker = args.speaker
    if args.camera_level:
        cfg.camera_level = True
    if args.av_offset is not None:
        cfg.av_offset_sec = args.av_offset
    if args.asr_model:
        cfg.asr_model_size = args.asr_model
    if args.asr_language:
        cfg.asr_language = None if args.asr_language == "auto" else args.asr_language
    if args.diarize:
        cfg.diarize = True
        cfg.diarize_speakers = args.speakers
        cfg.diarize_names = [n.strip() for n in (args.names or "").split(",") if n.strip()]
    return cfg


_LOG_HEADER = (
    "# orator grading ledger\n\n"
    "Every transcript graded across the workspace, newest rows appended at the bottom.\n\n"
    "| date | source | scores | lowest criteria | content judge |\n"
    "|------|--------|--------|-----------------|---------------|\n"
)


def _shown(axis) -> str:
    return "not scored" if axis.score is None else f"{axis.score:.0f}"


def _write_content_request(path: str, t, cfg: Config) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(build_content_request(t, cfg.occasion, cfg.audience), fh, indent=2, ensure_ascii=False)
    print(f"wrote content request: {path}")


def _append_log(log_path: str, source: str, report) -> None:
    """Append a one-line summary row to a markdown ledger (creating it if absent)."""
    scored = [c for a in (report.content, report.physical) for c in a.criteria if c.score is not None]
    low = ", ".join(f"{c.name} {c.score:.0f}" for c in sorted(scored, key=lambda c: c.score)[:2]) or "n/a"
    judge = report.content.basis.split(":")[0].split(".")[0].replace("|", "/")
    date = datetime.date.today().isoformat()
    row = (
        f"| {date} | {os.path.basename(source)} | content {_shown(report.content)}, "
        f"physical {_shown(report.physical)} | {low} | {judge} |\n"
    )
    new = not os.path.exists(log_path)
    parent = os.path.dirname(log_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as fh:
        if new:
            fh.write(_LOG_HEADER)
        fh.write(row)


def _run_group(args, cfg: Config, t) -> int:
    """--group: one report per speaker plus group.html/.json. No visual tier (one-face tracker)."""
    try:
        res = grade_group(t, cfg)
    except ValueError as e:
        print(f"orator: error: {e}", file=sys.stderr)
        return 2
    out = args.out_dir
    os.makedirs(out, exist_ok=True)
    if os.path.isdir(args.input):  # multitrack: keep the ASR result for instant offline re-grades
        with open(os.path.join(out, "merged.json"), "w", encoding="utf-8") as fh:
            fh.write(t.model_dump_json(indent=2))
    source = os.path.normpath(args.input)
    for label, rep in res["reports"].items():
        base = os.path.join(out, res["files"][label])
        render_html(rep, base + ".html")
        render_json(rep, base + ".json")
        if args.log:
            _append_log(args.log, f"{source}#{label}", rep)
    if args.content_request is not None:
        for label in res["reports"]:
            _write_content_request(os.path.join(out, res["files"][label] + ".content-request.json"),
                                   t.filter_by_speaker(label), cfg)
    render_group_html(res, os.path.join(out, "group.html"))
    render_group_json(res, os.path.join(out, "group.json"))

    per = res["per_speaker"]
    board = sorted(res["reports"].items(), key=lambda kv: -per[kv[0]]["share"])
    line = " | ".join(f"{s} content {_shown(r.content)}, physical {_shown(r.physical)} "
                      f"({per[s]['words']} words, {per[s]['share']:.0%})" for s, r in board) or "nobody had enough words to grade"
    if res["not_graded"]:
        line += " | not graded: " + ", ".join(f"{s} ({n} words)" for s, n in res["not_graded"].items())
    print("leaderboard:", line)
    print(f"wrote {os.path.join(out, 'group.html')}")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "grade":  # tolerate an optional "grade" subcommand
        argv = argv[1:]
    args = _build_parser().parse_args(argv)
    if args.group and args.speaker:
        print("orator: error: --group grades every speaker; drop --speaker", file=sys.stderr)
        return 2
    if os.path.isdir(args.input) and not (args.group or args.speaker):
        print("orator: error: a folder of per-speaker tracks needs --group (or --speaker <label>); "
              "without it every voice is graded as one speaker", file=sys.stderr)
        return 2
    if args.diarize and (os.path.isdir(args.input) or os.path.splitext(args.input)[1].lower()
                         in (".json", ".txt", ".md", ".vtt", ".srt")):
        print("orator: error: --diarize needs one audio or video file", file=sys.stderr)
        return 2
    if args.diarize and not (args.group or args.speaker):
        print("orator: error: --diarize needs --group (or --speaker \"Speaker 1\")", file=sys.stderr)
        return 2
    if (args.speakers or args.names) and not args.diarize:
        print("orator: error: --speakers/--names only apply with --diarize", file=sys.stderr)
        return 2
    cfg = _config_from_args(args)

    try:
        t = load_input(args.input, cfg)
    except (RuntimeError, ValueError, FileNotFoundError) as e:
        print(f"orator: error: {e}", file=sys.stderr)
        return 2

    min_words = cfg.thresholds.get("min_words", 20)
    if not args.group and t.total_words < min_words:  # an empty file used to grade 91.4 "excellent"
        print(f"orator: error: {t.total_words} words is too short to grade (need {min_words})", file=sys.stderr)
        return 2

    if args.group:
        return _run_group(args, cfg, t)

    if args.emit_request is not None:
        from .wordchoice.llm import build_handoff_request

        req_path = (
            args.emit_request if isinstance(args.emit_request, str)
            else args.input + ".llm-request.json"
        )
        with open(req_path, "w", encoding="utf-8") as fh:
            json.dump(build_handoff_request(t, cfg), fh, indent=2)
        print(f"wrote word-choice request packet: {req_path}")
        print("  (an agent fills {\"findings\": [...]} -> save as a response JSON, "
              "then re-run with --wordchoice-json <response>)")

    if args.content_request is not None:
        _write_content_request(args.content_request if isinstance(args.content_request, str)
                               else args.input + ".content-request.json", t, cfg)

    try:
        report = run_pipeline(args.input, cfg, t)
    except (ValueError, OSError) as e:  # a reply that is missing or does not match this transcript
        print(f"orator: error: {e}", file=sys.stderr)
        return 2
    vis = report.metrics.get("visual")
    if vis:
        print("visual:", vis["skipped"] if "mode" not in vis else f"{vis['mode']} mode, rates/min {vis['rates_per_min'] or vis.get('rates_note')}, "
              f"face visible {vis['quality']['face_visible_pct']:.0f}%, gaze on camera {vis.get('gaze_on_camera_pct')}%, "
              f"posture {vis.get('posture')}")

    if args.json_out:
        render_json(report, args.json_out)
    if args.html:
        render_html(report, args.html)
    if args.log:
        _append_log(args.log, args.input, report)

    print(report.summary)
    for title, axis in (("Content", report.content), ("Physical delivery", report.physical)):
        print(title)
        for c in axis.criteria:
            print(f"  {c.name.replace('_', ' '):<25} {'  -' if c.score is None else f'{c.score:>3.0f}'}  {c.feedback}")
            if quoted := why(c):
                print(f"  {'':<30}  {quoted}")
        if axis.score is None and axis.axis == "content":
            print("  not judged: " + axis.basis)
        elif axis.unavailable:
            print(f"  not measured: {'; '.join(axis.unavailable).replace('_', ' ')}")
    if report.content.score is None and args.content_request is None:
        print("\n(tip: --content-request writes a packet that an agent or person fills in to score content)")
    if not args.html and not args.json_out:
        print("\n(tip: pass --html report.html for the highlighted transcript)")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
