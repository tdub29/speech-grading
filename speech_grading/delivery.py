"""Physical delivery axis: pace, hesitation and vocal variety.

Every score rests on fluent lexical words (no ums, no clipped starts, no repeated copies), so a
hesitation can only add to the hesitation rate. It cannot move the pace, the per-100-word
denominator or the pitch and loudness samples. Wording is never judged here; that is content.
"""

from __future__ import annotations

import bisect
import math
import os
import re
import statistics
from dataclasses import dataclass

from speech_grading.analysis.pace import compute_pace, count_syllables
from speech_grading.analysis.repetitions import detect_repetitions
from speech_grading.analysis.silence import longer, pauses_by_boundary
from speech_grading.config import Config
from speech_grading.lexicons import is_spelled_out, is_um
from speech_grading.schema import AxisScore, Criterion, Finding, Transcript, Word, normalize_token

# Development choices to be tuned, not validated quality bands.
SCORING = {
    "weights": {"pace": 0.25, "hesitation": 0.45, "vocal_variety": 0.30},
    "pace_full_sps": (3.5, 5.5),   # full points inside this syllables-per-second range
    "pace_falloff_sps": 1.5,       # this far outside the range scores 100/e
    "hesitation_half_rate": 6.0,   # charges per 100 fluent words that score 50
    "extra_signal": 0.25,          # each signal after the first at one boundary
    "stall_ramp_sec": 0.5,         # a stall's charge grows from 0 to 1 over this long past the limit
    "joined_gap_sec": 0.5,         # a shorter gap between two fluent words is speech, not a pause
    "joined_gap_heard_sec": 1.0,   # the same, when the audio was checked and no silence was heard in the gap
    "pitch_full_st": 4.0,          # pitch SD that earns full pitch points
    "loudness_full_db": 7.0,       # loudness SD that earns full loudness points
    "pitch_share": 0.7,            # pitch part of vocal variety; loudness is the rest
}
_CHUNK_WORDS = 40
# Praat's default 15 ms grid shifted against the words when a pause was added, moving the score.
_FRAME_SEC = 0.01
_MIN_VOICED_FRAMES = 100
_FIRST_PASS_HZ = (75.0, 600.0)

_CLOSERS = "[\"')\\]\u201d\u2019]*$"
_STRONG = re.compile("(?:(?<!\\.)\\.|[?!;:\u2013\u2014]|--)" + _CLOSERS)
# An ellipsis is not here: it marks a sentence that trailed off, which is the stall itself.
_WEAK = re.compile("," + _CLOSERS)
_CLIPPED = re.compile(r"\w-$")
# Listener noises: `is_um` matches them, but they answer someone rather than stall.
_BACKCHANNEL = {"mhm", "uh-huh", "huh"}
# Doubled, these are stumbles even across an ASR comma ("the, the").
_REPAIR = {"the", "a", "an", "and", "but", "or", "of", "to", "for", "with", "at", "from", "my", "our",
           "your", "their", "his", "i", "we", "i'm", "we're"}
# Grammatical across a comma ("if you want it, it works"), so only an unpunctuated double counts.
_REPAIR_NO_COMMA = _REPAIR | {"you", "it", "he", "she", "they", "in", "on", "as", "if", "it's", "was", "are"}


@dataclass
class _Boundary:
    """What happened between fluent word ``a`` and the next, ``b`` (None at a turn edge)."""

    a: int | None
    b: int | None
    ums: list[int]
    repairs: list[int]
    pause: float  # total interval in seconds, ums and repairs included
    start: float
    end: float
    at_clause: bool
    shown: float  # length to report: the silence itself when the audio heard it, else ``pause``


def _norm(w: Word) -> str:
    return w.normalized or normalize_token(w.text)


def _is_um(w: Word) -> bool:
    return w.is_filled_pause or (is_um(_norm(w)) and not is_spelled_out(w.text))


def _clock(sec: float) -> str:
    return f"{int(sec // 60)}:{int(sec % 60):02d}"


def _turns(t: Transcript) -> list[range]:
    cuts = sorted({0, *t.turn_starts}) + [len(t.words)]
    return [range(a, b) for a, b in zip(cuts, cuts[1:]) if b > a]


def _repairs(t: Transcript, turn: range) -> set[int]:
    """Clipped starts, plus the later copy of each immediate function-word repeat, ums ignored."""
    words = t.words
    lex = [i for i in turn if not _is_um(words[i]) and _norm(words[i])]
    out = {i for i in lex if _CLIPPED.search(words[i].text.strip())}
    lex = [i for i in lex if i not in out]
    plain = Transcript(words=[words[i].model_copy(update={"normalized": _norm(words[i])}) for i in lex])
    for f in detect_repetitions(plain):
        if f.kind != "repetition":
            continue
        a, b = f.resolved_span()
        mid = (a + b) // 2  # last word of the first copy
        copy = lex[mid + 1:b + 1]
        text = words[lex[mid]].text.strip()
        um_between = any(_is_um(words[k]) for k in range(lex[mid], lex[mid + 1]))
        # A comma beside an um is ASR's guess at the stall, not a clause edge.
        allowed = _REPAIR if _WEAK.search(text) and not um_between else _REPAIR_NO_COMMA
        if not _STRONG.search(text) and all(_norm(words[i]) in allowed for i in copy):
            out.update(copy)
    return out


def _merged(spans) -> list[tuple[float, float]]:
    """``spans`` in time order with overlaps joined."""
    out: list[tuple[float, float]] = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def _covered(spans) -> float:
    """Seconds covered by the union of ``spans``."""
    return sum(b - a for a, b in _merged(spans))


def _boundaries(t: Transcript, pause_long: float = 0.7) -> tuple[list[int], list[_Boundary]]:
    """(fluent word indices, every boundary between them, turn openings and endings included)."""
    words = t.words
    fluent_all: list[int] = []
    out: list[_Boundary] = []
    heard = pauses_by_boundary(t, pause_long)
    for turn in _turns(t):
        repairs = _repairs(t, turn)
        fluent = [i for i in turn if _norm(words[i]) and not _is_um(words[i]) and i not in repairs]
        if not fluent:
            continue  # a turn of only "mhm" is listening, not a stall
        fluent_all += fluent
        for a, b in zip([None, *fluent], [*fluent, None]):
            lo = turn.start if a is None else a + 1
            hi = turn.stop if b is None else b
            inside = range(lo, hi)
            ums = [i for i in inside if _is_um(words[i]) and _norm(words[i]) not in _BACKCHANNEL]
            fixed = [i for i in inside if i in repairs]
            if (a is None or b is None) and not ums and not fixed:
                continue
            start = words[lo].start if a is None else words[a].end
            end = words[hi - 1].end if b is None else words[b].start
            first_gap = lo + 1 if a is None else lo  # silence before a turn belongs to nobody
            hidden = [t.acoustic_gaps[i] for i in range(first_gap, hi + (b is not None)) if i in t.acoustic_gaps]
            texts = [words[i].text.strip() for i in ([a] if a is not None else []) + fixed]
            at_clause = any(_STRONG.search(x) for x in texts) or (
                not ums and any(_WEAK.search(x) for x in texts))
            hidden += [s for i in range(first_gap, hi + (b is not None)) for s in heard.get(i, [])]
            # Word times and audio together: trusting one alone lets a new pause cancel an older one.
            pause = _covered([(start, max(start, end)), *hidden])
            if hidden and max(y - x for x, y in hidden) >= end - start:
                start, end = max(hidden, key=lambda h: h[1] - h[0])
            quiet = _covered(hidden)
            out.append(_Boundary(a, b, ums, fixed, pause, start, end, at_clause, quiet if longer(quiet, pause_long) else pause))
    return fluent_all, out


def _rated_words(t: Transcript, fluent: list[int], cfg: Config) -> list[tuple[int, int, float]]:
    """(word index, syllables, phonation seconds) for each fluent word whose syllables are countable."""
    words = t.words
    gaps = _merged(t.silences or t.acoustic_gaps.values())
    ends = [b for _, b in gaps]
    spoken = set(fluent)

    def silent(lo: float, hi: float) -> float:
        out = 0.0
        for a, b in gaps[bisect.bisect_right(ends, lo):]:
            if a >= hi:
                break
            out += min(hi, b) - max(lo, a)
        return out

    between = [(words[i].end, words[i + 1].start) for i in fluent if i + 1 in spoken and i + 1 not in t.turn_starts]
    # A long gap in which the audio hears nothing means noise is hiding pauses, so its silence proves nothing.
    hears = t.silences and all(silent(a, b) for a, b in between if b - a >= SCORING["joined_gap_heard_sec"])
    joined = SCORING["joined_gap_heard_sec" if hears else "joined_gap_sec"]
    rows, links = [], []
    for i in fluent:
        w = words[i]
        syl = 0 if any(c.isdigit() for c in w.text) else count_syllables(w.text)
        if not syl:  # "2024" has no countable letters: drop its time along with its syllables
            continue
        link = None
        if i + 1 in spoken and i + 1 not in t.turn_starts:
            gap = max(0.0, words[i + 1].start - w.end)
            if gap < joined and not silent(w.end, words[i + 1].start):
                link = gap
                links.append(gap)
        rows.append((i, syl, max(0.0, w.duration - silent(w.start, w.end)), link))
    # Whisper leaves small gaps between connected words, and dropping them made every clip read fast.
    # A word before an um or a pause gets the usual gap, so a hesitation cannot move the pace.
    usual = statistics.median(links) if links else 0.0
    cap = cfg.thresholds.get("wpm_word_cap_sec", 1.5)
    typical = statistics.median(d for _, _, d, _ in rows) if rows else 0.0
    return [(i, s, (typical if d > cap else d) + (usual if link is None else link)) for i, s, d, link in rows]


def _chunks(items: list) -> list[list]:
    """About 40 words each; a short tail joins the last chunk."""
    cuts = list(range(0, len(items), _CHUNK_WORDS))
    if len(cuts) > 1 and len(items) - cuts[-1] < _CHUNK_WORDS / 2:
        cuts.pop()
    return [items[a:b] for a, b in zip(cuts, [*cuts[1:], len(items)])]


def _pace_points(sps: float) -> float:
    lo, hi = SCORING["pace_full_sps"]
    off = max(lo - sps, sps - hi, 0.0) / SCORING["pace_falloff_sps"]
    return 100.0 * math.exp(-off * off)


def _pace(t: Transcript, rated: list[tuple[int, int, float]], cfg: Config) -> Criterion:
    sps = sum(s for _, s, _ in rated) / sum(d for _, _, d in rated)
    chunks = []
    for c in _chunks(rated):
        sec = sum(d for _, _, d in c)
        if sec > 0:
            chunks.append({"start": t.words[c[0][0]].start, "end": t.words[c[-1][0]].end,
                           "sps": round(sum(s for _, s, _ in c) / sec, 2)})
    lo, hi = SCORING["pace_full_sps"]
    where = "above" if sps > hi else "below" if sps < lo else "inside"
    text = (f"You averaged {sps:.1f} syllables per second while speaking, {where} the {lo} to {hi} range"
            " that gets full points.")
    if len(chunks) > 1:
        fast, slow = max(chunks, key=lambda c: c["sps"]), min(chunks, key=lambda c: c["sps"])
        text += (f" Fastest stretch: {_clock(fast['start'])} to {_clock(fast['end'])} at {fast['sps']:.1f}."
                 f" Slowest: {_clock(slow['start'])} to {_clock(slow['end'])} at {slow['sps']:.1f}.")
    if where == "above":
        text += " Stretch the stressed words in the fastest part."
    elif where == "below":
        text += " Say each phrase in the slowest part as one unit."
    return Criterion(name="pace", score=_pace_points(sps), weight=SCORING["weights"]["pace"], feedback=text, observed={
        "articulation_sps": round(sps, 3), "elapsed_wpm": round(compute_pace(t, cfg.thresholds).raw, 1),
        "rated_words": len(rated), "chunks": chunks})


_COSTLIEST = {
    "um": ("Ums", "Stay silent in those spots."),
    "restart": ("Restarts", "Keep going from where you are instead of saying the words again."),
    "stall": ("Stalls", "Finish the phrase, then pause at its end."),
}


def _hesitation(t: Transcript, fluent: list[int], bounds: list[_Boundary],
                pause_long: float) -> tuple[Criterion, list[Finding]]:
    words = t.words
    charge, stalls, evidence, notes = 0.0, [], [], []
    causes: dict[str, list[Finding]] = {"um": [], "restart": [], "stall": []}
    for b in bounds:
        at = b.b if b.b is not None else b.a
        long = longer(b.pause, pause_long)
        stall = long and not b.at_clause
        n = len(b.ums) + len(b.repairs) + stall
        if not n:
            if long:
                notes.append(Finding(kind="deliberate_pause", word_index=at, start=b.start, end=b.end,
                                     original=f"(pause {b.shown:.2f}s)", score=0.0,
                                     rationale="Pause at a sentence or clause boundary. Not scored."))
            continue
        # Grows with length: 0.1 s of timing error at the limit must not cost a whole hesitation.
        share = min(1.0, (b.pause - pause_long) / SCORING["stall_ramp_sec"]) if stall else 0.0
        words_n = n - stall
        cost = 1.0 + SCORING["extra_signal"] * (words_n - 1 + share) if words_n else share
        charge += cost
        if stall:
            stalls.append(b)
        parts = [f'"{words[i].text}"' for i in b.ums]
        parts += [f'restart "{words[i].text}"' for i in b.repairs]
        parts += [f"{b.shown:.1f}s mid-clause"] if stall else []
        lo = b.a if b.a is not None else min(b.ums + b.repairs)
        hi = b.b if b.b is not None else max(b.ums + b.repairs)
        evidence.append(Finding(kind="hesitation", word_index=at, span=(lo, hi), start=b.start,
                                end=max(b.start, b.end), score=cost, rationale="Hesitation: " + ", ".join(parts),
                                original=" ".join(w.text for w in words[lo:hi + 1])))
        causes["um" if b.ums else "restart" if b.repairs else "stall"].append(evidence[-1])
    ums = sum(len(b.ums) for b in bounds)
    repairs = sum(len(b.repairs) for b in bounds)
    rate = 100.0 * charge / len(fluent)
    text = (f"Um or uh written down: {ums} (an estimate)." if ums else
            "No ums were written down, which does not prove there were none.")
    text += f" Mid-clause stalls over {pause_long:g}s: {len(stalls)}. Restarted or repeated words: {repairs}."
    if evidence:
        cause = max(causes, key=lambda c: sum(f.score for f in causes[c]))
        worst = sorted(causes[cause], key=lambda f: (-f.score, -(f.end - f.start)))[:3]
        text += f" {_COSTLIEST[cause][0]} cost the most: " + "; ".join(
            f"{_clock(f.start)} ({f.rationale.removeprefix('Hesitation: ')}"
            + (f' after "{words[f.span[0]].text}")' if cause == "stall" else ")") for f in worst) + f". {_COSTLIEST[cause][1]}"
    crit = Criterion(name="hesitation", weight=SCORING["weights"]["hesitation"], feedback=text, evidence=evidence,
                     score=100.0 / (1.0 + rate / SCORING["hesitation_half_rate"]), observed={
                         "filled_pauses": ums, "filled_pauses_exact": False, "midclause_pauses": len(stalls), "repairs": repairs,
                         "hesitation_boundaries": len(evidence), "hesitations_per_100w": round(rate, 2),
                         "fluent_words": len(fluent), "deliberate_pauses": len(notes)})
    return crit, notes


def _vocal_variety(t: Transcript, fluent: list[int], cfg: Config) -> tuple[Criterion | None, str]:
    """(criterion, "") or (None, why it could not be measured)."""
    if not cfg.enable_acoustic:
        return None, "acoustic analysis is off"
    if not t.audio_path or not os.path.exists(t.audio_path):
        return None, "no audio file"
    from speech_grading.analysis.visual import is_video

    if is_video(t.audio_path):
        return None, "audio was not extracted from the video"
    try:
        import numpy as np  # type: ignore
        import parselmouth  # type: ignore
    except ImportError as e:
        return None, f"{e.name} is not installed"
    from speech_grading.analysis.prosody import _F0_MAX_HZ, _F0_MIN_HZ, _f0_semitone_stdev

    try:
        sound = parselmouth.Sound(t.audio_path).convert_to_mono()
        pitch = sound.to_pitch(time_step=_FRAME_SEC, pitch_floor=_FIRST_PASS_HZ[0], pitch_ceiling=_FIRST_PASS_HZ[1])
        rough = pitch.selected_array["frequency"]
        if (rough > 0).any():
            # One wide range for everyone reads half or double the true pitch on some voices, and
            # each jump counted as lively. The second pass searches this speaker's own range.
            q25, q75 = np.percentile(rough[rough > 0], [25, 75])
            pitch = sound.to_pitch(time_step=_FRAME_SEC, pitch_floor=max(_F0_MIN_HZ, 0.75 * q25),
                                   pitch_ceiling=min(_F0_MAX_HZ, 2.5 * q75))
        level = sound.to_intensity(minimum_pitch=_F0_MIN_HZ, time_step=_FRAME_SEC)
    except Exception:  # Praat raises its own error types on short or unreadable audio
        return None, "the audio could not be read"
    times, f0 = pitch.xs(), pitch.selected_array["frequency"]
    db = np.interp(times, level.xs(), level.values[0])

    def measure(idx: list[int]) -> tuple[float, float, int]:
        # Only frames inside this speaker's fluent words: other voices, ums and room sound stay out.
        keep = np.zeros(len(times), dtype=bool)
        for i in idx:
            a, b = np.searchsorted(times, (t.words[i].start, t.words[i].end))
            keep[a:b] = True
        keep &= (f0 >= _F0_MIN_HZ) & (f0 <= _F0_MAX_HZ)
        n = int(keep.sum())
        return (_f0_semitone_stdev(f0[keep], np)[0], float(np.std(db[keep])), n) if n else (0.0, 0.0, 0)

    pitch_sd, loud_sd, n = measure(fluent)
    if n < _MIN_VOICED_FRAMES:
        return None, "too little voiced speech in the audio"
    share = SCORING["pitch_share"]
    points = 100.0 * (share * min(1.0, pitch_sd / SCORING["pitch_full_st"])
                      + (1 - share) * min(1.0, loud_sd / SCORING["loudness_full_db"]))
    text = f"Pitch varied by {pitch_sd:.1f} semitones and loudness by {loud_sd:.1f} dB (standard deviations)."
    parts = [(c, m) for c in _chunks(fluent) if (m := measure(c))[2] >= _MIN_VOICED_FRAMES]
    pitch_cost = share * (1 - min(1.0, pitch_sd / SCORING["pitch_full_st"]))
    loud_cost = (1 - share) * (1 - min(1.0, loud_sd / SCORING["loudness_full_db"]))
    if loud_cost > pitch_cost:
        text += " Loudness costs more here than pitch: say the key word in each sentence louder than its neighbours."
    elif pitch_cost > 0 and len(parts) > 1:
        c, m = min(parts, key=lambda p: p[1][0])
        text += (f" Flattest stretch: {_clock(t.words[c[0]].start)} to {_clock(t.words[c[-1]].end)}"
                 f" at {m[0]:.1f} semitones. Pick one word in each sentence there and lift it.")
    return Criterion(name="vocal_variety", score=points, weight=SCORING["weights"]["vocal_variety"], feedback=text,
                     observed={"pitch_sd_st": round(pitch_sd, 2), "loudness_sd_db": round(loud_sd, 2),
                               "voiced_frames": n}), ""


def compute_physical(t: Transcript, cfg: Config) -> AxisScore:
    """Score physical delivery. Hidden silences must already be attached (analysis.silence)."""
    weights = SCORING["weights"]
    criteria: dict[str, Criterion] = {}
    missing: dict[str, str] = {}
    notes: list[Finding] = []
    pause_long = cfg.thresholds.get("pause_long", 0.7)
    fluent, bounds = _boundaries(t, pause_long) if t.has_timing else ([], [])
    rated = _rated_words(t, fluent, cfg)
    if sum(d for _, _, d in rated) <= 0:
        why = "no spoken words with timestamps" if t.has_timing else "the transcript has no word timestamps"
        missing = dict.fromkeys(weights, why)
    else:
        criteria["pace"] = _pace(t, rated, cfg)
        crit, notes = _hesitation(t, fluent, bounds, pause_long)
        texts = [t.words[i].text.strip() for i in fluent]
        if any(_STRONG.search(x) or _WEAK.search(x) for x in texts):
            criteria["hesitation"] = crit
        else:
            missing["hesitation"] = "the transcript has no punctuation, so mid-clause pauses cannot be told apart"
        vocal, why = _vocal_variety(t, fluent, cfg)
        if vocal:
            criteria["vocal_variety"] = vocal
        else:
            missing["vocal_variety"] = why
    total = sum(c.weight for c in criteria.values())
    # A missing part is not a good part: dropping it and rescaling gave a talk full of ums 100.
    score = round(sum(c.score * c.weight for c in criteria.values()) / total, 1) if total and not missing else None
    for c in criteria.values():
        c.score = round(c.score, 1)
    basis = ""
    if criteria:
        basis = "word timings and audio" if "vocal_variety" in criteria else "word timings"
        basis = f"Measured from {basis}. Transcripts miss many ums and sometimes add one, so the um count is an estimate."
        if missing:
            basis += " No total is given because part of the delivery could not be measured."
        if "vocal_variety" in criteria and not t.silences and len(fluent) >= 100:
            basis += " No clear silence was heard, often because of background noise, so pace and pauses are less certain."
    return AxisScore(
        axis="physical", score=score, basis=basis, notes=notes,
        criteria=[criteria.get(n) or Criterion(name=n, weight=w, feedback=f"Not measured: {missing[n]}.")
                  for n, w in weights.items()],
        unavailable=[f"{n}: {why}" for n, why in missing.items()])
