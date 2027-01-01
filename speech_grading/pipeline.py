"""End-to-end orchestration: (transcribe | load) -> analyze -> word-choice -> score -> report.

Two entry points:
  * :func:`run_pipeline` -- full run from an audio file or a Transcript JSON fixture.
  * :func:`run_on_transcript` -- analysis-only path over an in-memory Transcript
    (no ASR, no network). This is what the tests exercise.
"""

from __future__ import annotations

import os
import warnings

from .analysis.fillers import detect_fillers
from .analysis.pace import compute_pace
from .analysis.pauses import detect_pauses
from .analysis.readability import compute_readability
from .analysis.repetitions import detect_repetitions
from .analysis.vocabulary import compute_vocabulary
from .analysis.weak_words import detect_weak_words
from .analysis.prosody import compute_prosody
from .config import MODE_THRESHOLDS, Config
from .content import content_axis, load_content_response
from .delivery import compute_physical
from .schema import (
    Criterion,
    Finding,
    Report,
    Transcript,
    WordChoiceFinding,
    derive_transcript_fields,
    load_transcript_json,
    load_transcript_text,
)
from .scorer import score
from .wordchoice.base import analyze_word_choice

# Praat and librosa open these directly; phone and call formats (.m4a, .aac, .wma) need a WAV copy.
_PRAAT_READS = (".wav", ".flac", ".mp3", ".aif", ".aiff")

# WordChoiceFinding.issue_type -> Finding.kind
_ISSUE_KIND = {"tripped_up": "tripped_up", "weak": "weak_word", "hedge": "hedge", "filler": "filler"}


def _attach_acoustic_silences(t: Transcript, cfg: Config) -> None:
    """Pin audio silences the ASR timestamps hid to their word boundary (analysis.silence)."""
    if not (cfg.enable_acoustic and t.has_timing and t.audio_path and os.path.exists(t.audio_path)):
        return
    from .analysis.visual import is_video

    if is_video(t.audio_path):
        return
    try:
        from .analysis.silence import attach_silences, find_silences

        # shortcut: loads the audio a second time (prosody loads it again); share the load if grading time matters.
        attach_silences(t, find_silences(t.audio_path, cfg.thresholds.get("pause_long", 0.7)))
        t.silences = find_silences(t.audio_path, 0.25, steady=True)
    except ImportError:  # librosa missing: prosody already says so; word gaps stand alone
        return
    except Exception as e:  # a format librosa cannot open, or a damaged file: keep the word gaps
        warnings.warn(f"Pauses come from word times only, the audio could not be read: {e}", stacklevel=2)


def _wordchoice_to_findings(t: Transcript, wcs: list[WordChoiceFinding]) -> list[Finding]:
    out: list[Finding] = []
    n = len(t.words)
    for wc in wcs:
        if not (0 <= wc.word_index < n):
            continue
        w = t.words[wc.word_index]
        out.append(
            Finding(
                kind=_ISSUE_KIND.get(wc.issue_type, "weak_word"),
                word_index=wc.word_index,
                start=w.start,
                end=w.end,
                original=wc.original or w.text,
                suggestion=wc.suggestion,
                rationale=wc.rationale,
                score=wc.confidence,
                source="wordchoice",
            )
        )
    return out


def run_on_transcript(t: Transcript, cfg: Config) -> Report:
    """Run the full analysis + scoring stack over an already-built Transcript."""
    if cfg.speaker and not t.turn_starts:  # turn_starts: load_input already filtered it
        t = t.filter_by_speaker(cfg.speaker)
    _attach_acoustic_silences(t, cfg)
    findings: list[Finding] = []
    findings += detect_fillers(t, cfg.thresholds)
    findings += detect_repetitions(t)
    findings += detect_weak_words(t)

    dim_scores = [
        compute_vocabulary(t),
        compute_readability(t),
    ]

    # Timing-dependent dimensions only apply when the transcript carries word
    # timestamps (audio or a timed JSON fixture); a text-only transcript skips them
    # and the scorer redistributes their weight.
    if t.has_timing:
        findings += detect_pauses(t, cfg.thresholds)
        dim_scores.append(compute_pace(t, {**cfg.thresholds, **MODE_THRESHOLDS.get(cfg.mode, {})}))

    prosody_ds, prosody_findings = compute_prosody(t, cfg)
    if prosody_ds is not None:
        dim_scores.append(prosody_ds)
        findings += prosody_findings

    # Word choice (LLM with deterministic offline fallback) -> tripped-up + suggestions.
    wcs, wc_mode = analyze_word_choice(t, cfg)
    findings += _wordchoice_to_findings(t, wcs)

    report = score(t, findings, dim_scores, cfg, word_choice_mode=wc_mode)
    report.physical = compute_physical(t, cfg)
    report.physical.unavailable.append("gaze, gestures and posture: no video was read")
    judgment = load_content_response(cfg.content_json, t) if cfg.content_json else None
    report.content = content_axis(t, judgment)
    report.summary = axes_summary(report)
    return report


def axes_summary(report: Report) -> str:
    """One line per run: both scores and the lowest-scoring criterion of each axis."""
    parts = []
    for title, a in (("Content", report.content), ("Physical delivery", report.physical)):
        scored = [c for c in a.criteria if c.score is not None]
        if a.score is None:
            parts.append(f"{title}: not scored.")
        else:
            low = min(scored, key=lambda c: c.score)
            parts.append(f"{title}: {a.score:.0f}/100, lowest on {low.name.replace('_', ' ')} ({low.score:.0f}).")
    return " ".join(parts)


def find_ffmpeg() -> str | None:
    """Locate the ffmpeg binary on PATH."""
    import shutil

    return shutil.which("ffmpeg")


def extract_audio_from_video(video_path: str) -> str:
    """Extract 16kHz mono WAV audio from a video container using ffmpeg."""
    import atexit
    import subprocess
    import tempfile

    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError(
            f"ffmpeg not found: cannot extract audio from {video_path} "
            "(install ffmpeg and put it on PATH)"
        )
    fd, out_path = tempfile.mkstemp(suffix=".wav", prefix="orator_audio_")
    os.close(fd)
    cmd = [
        ffmpeg,
        "-y",
        "-loglevel", "error",
        "-i", str(video_path),
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", "16000",
        "-ac", "1",
        out_path,
    ]

    def _cleanup():
        try:
            os.remove(out_path)
        except OSError:
            pass

    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        _cleanup()
        raise RuntimeError(f"ffmpeg audio extraction failed (code {res.returncode}): {res.stderr.strip()}")

    atexit.register(_cleanup)
    return out_path


def wav_or_original(path: str) -> str:
    """A WAV copy the audio measures can read, or ``path`` itself when ffmpeg cannot make one."""
    try:
        return extract_audio_from_video(path)
    except RuntimeError as e:
        warnings.warn(f"The audio measures may be missing: {e}", stacklevel=2)
        return path


def load_input(input_path: str, cfg: Config) -> Transcript:
    """Resolve an input path to a canonical Transcript.

    ``.json`` -> timed Transcript fixture; ``.txt/.md/.vtt/.srt`` -> text-only
    Transcript (no timestamps); a directory -> one audio track per speaker, merged
    (see :func:`speech_grading.group.load_multitrack`); anything else -> transcribe
    via the ASR backend. ``cfg.speaker`` keeps only that speaker's words, so handoff,
    scoring and visual share one index space.
    """
    ext = os.path.splitext(input_path)[1].lower()
    if os.path.isdir(input_path):
        from .group import load_multitrack

        t = load_multitrack(input_path, cfg)
    elif ext == ".json":
        t = load_transcript_json(input_path)
    elif ext in (".txt", ".md", ".vtt", ".srt"):
        t = load_transcript_text(input_path)
    else:
        from .analysis import visual

        backend = _make_backend(cfg)
        audio_path = input_path
        # Video: always hand ASR and prosody a WAV. Backends that read video directly
        # (faster-whisper via PyAV) still leave audio_path on the .mp4, which parselmouth
        # cannot open, and prosody would silently score the speaker as monotone.
        if visual.is_video(input_path) and find_ffmpeg():
            try:
                audio_path = extract_audio_from_video(input_path)
            except RuntimeError as e:
                raise RuntimeError(f"cannot read audio from {input_path} (no audio track?): {e}") from e
        elif cfg.enable_acoustic and ext not in _PRAAT_READS:
            audio_path = wav_or_original(input_path)
        t = backend.transcribe(audio_path)
        if not t.audio_path:
            t.audio_path = audio_path
        if cfg.diarize:
            from .diarize import diarize

            diarize(t, audio_path, cfg.diarize_speakers, cfg.diarize_names)
        t = derive_transcript_fields(t)
    return t.filter_by_speaker(cfg.speaker) if cfg.speaker else t


def add_visual(report: Report, t: Transcript, input_path: str, cfg: Config) -> Report:
    """Video input: run the visual tier and attach findings + rates to the report.

    Degrades gracefully: any VisualUnavailable becomes a note in report.metrics.
    """
    from .analysis import visual, visual_events

    if not (cfg.enable_video and visual.is_video(input_path)):
        return report
    try:
        frames = visual.extract_frames(input_path)
    except visual.VisualUnavailable as e:
        report.metrics["visual"] = {"skipped": str(e)}
        return report
    ends = [t.words[e].end + cfg.av_offset_sec for _, e in t.sentences if 0 <= e < len(t.words)]
    res = visual_events.summarize(frames, ends, cfg.mode,
                                  speaking_sec=t.duration_sec if cfg.speaker else None,
                                  camera_level=cfg.camera_level)
    report.findings += res.pop("findings")
    report.metrics["visual"] = res
    if report.physical is not None:
        gaze = res.get("gaze_on_camera_pct")
        kept = [u for u in report.physical.unavailable if not u.startswith("gaze")]
        report.physical.unavailable = kept + (["gaze: no face could be read in the video"] if gaze is None else [])
        seen = f"Face visible {res['quality']['face_visible_pct']:.0f}% of the time"
        if gaze is not None:
            seen += f", eyes on the camera {gaze:.0f}%"
        rates = ", ".join(f"{k.replace('_', ' ')} {v}/min" for k, v in (res.get("rates_per_min") or {}).items())
        report.physical.criteria.append(Criterion(
            name="visible_behavior", observed={k: v for k, v in res.items() if k != "feature_rows"},
            feedback=f"{seen}{'; ' + rates if rates else ''}. Observed, not scored."))
    if cfg.visual_rows:
        import json

        with open(cfg.visual_rows, "w", encoding="utf-8") as fh:
            for row in visual_events.feature_rows(frames, mode=cfg.mode):
                fh.write(json.dumps(row) + "\n")
    return report


def run_pipeline(input_path: str, cfg: Config, t: Transcript | None = None) -> Report:
    """Full run: load, grade, add the visual tier. Pass ``t`` if :func:`load_input` already ran."""
    if t is None:
        t = load_input(input_path, cfg)
    return add_visual(run_on_transcript(t, cfg), t, input_path, cfg)


def _make_backend(cfg: Config, vad_filter: bool = False):
    name = cfg.asr_backend
    if name == "faster-whisper":
        from .asr.faster_whisper_backend import FasterWhisperBackend

        return FasterWhisperBackend(
            model_size=cfg.asr_model_size,
            device=cfg.asr_device,
            compute_type=cfg.asr_compute_type,
            vad_filter=vad_filter,
            language=cfg.asr_language,
        )
    if name == "crisper-whisper":
        from .asr.crisper_whisper_backend import CrisperWhisperBackend

        return CrisperWhisperBackend(cfg)
    if name == "vosk":
        from .asr.vosk_backend import VoskBackend

        return VoskBackend()
    raise ValueError(f"Unknown ASR backend: {name!r}")
