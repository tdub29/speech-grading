"""Acoustic silences that the ASR word timestamps hide.

faster-whisper stretches or compresses word times across a silence: a 1.5 s stall inserted
mid-clause read as a 0.00 s word gap on 3 of 5 test clips (one word held 2.56 s). This reads the
silence from the audio and pins it to the word boundary it sits on, so ``Transcript.gap_before``
and every pause and pace reader see it.
"""

from __future__ import annotations

import bisect
import itertools

from ..schema import Transcript

# Quiet = this many dB below the loud-speech level (95th-percentile frame RMS). A share of the
# max RMS read 34 to 86% of frames as silence on peaky recordings (applause, shouted lines).
_BELOW_SPEECH_DB = 35.0
_HOP = 512


def find_silences(audio_path: str, min_sec: float, steady: bool = False) -> list[tuple[float, float]]:
    """(start, end) of every run of quiet frames lasting at least ``min_sec``.

    ``steady`` sets the speech level from speech frames only, on a 10 ms grid, so adding a pause in
    one place cannot change what counts as quiet elsewhere. The default keeps the older scores."""
    import librosa  # type: ignore

    y, sr = librosa.load(audio_path, sr=None, mono=True)
    return _quiet_spans(y, sr, min_sec, steady)


def _quiet_spans(y, sr: int, min_sec: float, steady: bool) -> list[tuple[float, float]]:
    import librosa  # type: ignore
    import numpy as np  # type: ignore

    hop = round(sr / 100) if steady else _HOP
    rms = librosa.feature.rms(y=y, hop_length=hop)[0]
    if rms.size == 0 or float(rms.max()) <= 0:
        return []
    db = 20 * np.log10(np.maximum(rms, 1e-10))
    level = float(np.percentile(db, 95))
    for _ in range(8 if steady else 0):
        level = float(np.percentile(db[db >= level - _BELOW_SPEECH_DB], 95))
    quiet = db < level - _BELOW_SPEECH_DB
    times = librosa.frames_to_time(np.arange(rms.size), sr=sr, hop_length=hop)
    spans, run = [], None
    for k, q in enumerate(quiet):
        if q and run is None:
            run = k
        elif not q and run is not None:
            spans.append((float(times[run]), float(times[k])))
            run = None
    if run is not None:
        spans.append((float(times[run]), float(times[-1])))
    return [(a, b) for a, b in spans if b - a >= min_sec]


# Speech recognition times and punctuates words differently when a silence is added, so it hears every
# silence of at least the first length cut down to the second.
_TIGHTEN_SEC, _KEPT_SEC = 0.5, 0.3
_PEAK = 0.9


def tighten(y, sr: int):
    """(audio with long silences cut to ``_KEPT_SEC`` and its peak set to ``_PEAK``, cuts). Each cut is
    (second in the returned audio, seconds removed there); see :func:`untighten`."""
    import numpy as np  # type: ignore

    peak = float(np.abs(y).max()) if len(y) else 0.0
    if peak <= 0:
        return y, []
    keep, cuts, at, removed = [], [], 0, 0.0
    for a, b in _quiet_spans(y, sr, _TIGHTEN_SEC, steady=True):
        lo, hi = round((a + _KEPT_SEC / 2) * sr), round((b - _KEPT_SEC / 2) * sr)
        keep.append(y[at:lo])
        cuts.append((lo / sr - removed, (hi - lo) / sr))
        removed += (hi - lo) / sr
        at = hi
    return np.concatenate([*keep, y[at:]]) * (_PEAK / peak), cuts


def untighten(start: float, end: float, cuts: list[tuple[float, float]]) -> tuple[float, float]:
    """A word's times in the original audio. A word across a cut stays on the side holding more of it."""
    before = after = 0.0
    for at, sec in cuts:
        if at <= start:
            before, after = before + sec, after + sec
        elif at < end:
            if at - start >= end - at:
                return start + before, at + before
            before, after, start = before + sec, after + sec, at
    return start + before, end + after


# Whisper hears 30 s at a time. A piece ends at the quietest 0.2 s between these two lengths.
_PIECE_SEC = (18, 28)


def pieces(y, sr: int) -> list[tuple[int, int]]:
    """(start, end) samples of consecutive pieces that cover ``y``, none longer than 28 s."""
    import numpy as np  # type: ignore

    (lo, hi), half = (sec * sr for sec in _PIECE_SEC), sr // 10
    out, at = [], 0
    while len(y) - at > hi:
        energy = np.concatenate([[0.0], np.cumsum(y[at + lo : at + hi].astype(np.float64) ** 2)])
        end = at + lo + half + int(np.argmin(energy[2 * half :] - energy[: -2 * half]))
        out.append((at, end))
        at = end
    return [*out, (at, len(y))]


def longer(sec: float, limit: float) -> bool:
    """``sec`` is over ``limit``, ignoring float error: a 0.70 s gap can compute as 0.7000000000000028."""
    return sec > limit + 1e-6


# Length of a voiced sound between two silences that can be an unwritten "um".
_UNWRITTEN_SEC = (0.15, 0.75)
_CLAUSE_END = (".", "?", "!", ",", ";", ":")


def _boundary_for(t: Transcript, a: float, b: float, first: int = 0, to_clause: bool = True) -> int | None:
    """Boundary index (silence before word i) for a silence (a, b): the gap holding its centre, else
    an edge of the word whose ASR span swallowed it. A silence covering most of that word goes to the
    word's punctuated edge when it has one (a held "You" opening a sentence pauses at the sentence
    edge); otherwise the nearer edge. The search starts at word ``first``. ``to_clause=False`` always takes
    the nearer edge: a stall that grows must not turn into a free clause pause."""
    words = t.words
    c = (a + b) / 2
    for k in range(first, len(words)):
        w = words[k]
        if c < w.start:
            return k  # in the gap before word k
        if c <= w.end:
            span = w.end - w.start
            covered = (min(b, w.end) - max(a, w.start)) / span if span > 0 else 1.0
            if to_clause and covered >= 0.5:
                if k > 0 and words[k - 1].text.rstrip().endswith(_CLAUSE_END):
                    return k
                if w.text.rstrip().endswith(_CLAUSE_END):
                    return k + 1
            return k + 1 if c > (w.start + w.end) / 2 else k
    return None


def pauses_by_boundary(t: Transcript, pause_long: float = 0.7) -> dict[int, list[tuple[float, float]]]:
    """Word index -> the pauses heard just before that word, from ``t.silences``.

    Whisper drops an "um" and stretches a neighbour over it, so a stall reads as two short
    silences around a sound no word accounts for. Those two are returned as one pause, unless one is
    already over ``pause_long`` seconds: that one counts by itself, and joining could only lose a stall."""
    words, spans = t.words, []
    starts, ends = [w.start for w in words], [w.end for w in words]
    for a, b in t.silences:
        short = spans and not longer(max(b - a, spans[-1][1] - spans[-1][0]), pause_long)
        if short and _UNWRITTEN_SEC[0] <= a - spans[-1][1] <= _UNWRITTEN_SEC[1]:
            a0 = spans[-1][0]
            near = range(bisect.bisect_left(starts, a0 - 0.1), len(words))
            written = any(ends[k] <= b + 0.1 for k in itertools.takewhile(lambda k: starts[k] < b, near))
            if not written:
                spans[-1] = (a0, b)
                continue
        spans.append((a, b))
    out: dict[int, list[tuple[float, float]]] = {}
    for a, b in spans:
        i = _boundary_for(t, a, b, max(0, bisect.bisect_left(ends, (a + b) / 2) - 5), to_clause=False)
        if i is not None and i not in t.turn_starts:
            out.setdefault(i, []).append((a, b))
    return out


def attach_silences(t: Transcript, spans: list[tuple[float, float]]) -> None:
    """Pin each silence hidden inside ASR word spans to the boundary at its centre. A silence the
    word gaps already show is skipped (no double count), as are leading and trailing silence and
    turn changes."""
    words = t.words
    if len(words) < 2:
        return
    for a, b in spans:
        if a < words[0].start or b > words[-1].end:
            continue
        shown = sum(max(0.0, min(b, words[j].start) - max(a, words[j - 1].end)) for j in range(1, len(words)))
        if shown >= 0.5 * (b - a):
            continue
        i = _boundary_for(t, a, b)
        if i is None or not 0 < i < len(words) or i in t.turn_starts:
            continue
        if b - a > t.gap_before(i):
            t.acoustic_gaps[i] = (a, b)
