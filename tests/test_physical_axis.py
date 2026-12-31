"""Property tests for the physical axis: a hesitation never helps, and never moves the pace."""

from __future__ import annotations

import os
import sys

import pytest

from speech_grading.analysis.pace import count_syllables
from speech_grading.config import Config
from speech_grading.delivery import compute_physical
from speech_grading.schema import Transcript, Word, derive_transcript_fields

CFG = Config()
TEXT = (
    "We came here to fix the budget, and we will finish it today. The first plan cost too much money. "
    "So our team cut the travel line, moved two projects to the spring, and kept every single job. "
    "I want you to look at the last page. That number is the one the board will ask about. "
    "If you agree with it, tell them why before they vote."
)


def _timed(text: str = TEXT, step: float = 0.3, dur: float = 0.24, gaps: dict | None = None) -> Transcript:
    clock, words = 1.0, []
    for i, tok in enumerate(text.split()):
        clock += (gaps or {}).get(i, 0.0)
        words.append(Word(text=tok, start=clock, end=clock + dur))
        clock += step
    return derive_transcript_fields(Transcript(words=words))


def _insert(t: Transcript, i: int, tokens: list[tuple[str, float]], before: float = 0.0,
            after: float = 0.05, absorb: bool = False, comma: bool = False) -> Transcript:
    """Copy of ``t`` with tokens spoken at the boundary before word i. ``absorb`` puts them
    inside the silence already there; otherwise everything later moves by the added time."""
    words = [w.model_copy() for w in t.words]
    if comma and i > 0 and words[i - 1].text[-1].isalnum():
        words[i - 1].text += ","
    clock = (words[i - 1].end if i else words[0].start) + before
    new = []
    for text, dur in tokens:
        new.append(Word(text=text, start=clock, end=clock + dur))
        clock += dur + after
    shift = 0.0 if absorb else clock - (words[i - 1].end if i else words[0].start)
    if absorb:
        assert clock <= words[i].start, "the pause is too short to hold the tokens"
    grow = lambda x: x + shift  # noqa: E731
    out = Transcript(
        words=words[:i] + new + [w.model_copy(update={"start": grow(w.start), "end": grow(w.end)}) for w in words[i:]],
        turn_starts=[k + len(new) if k > i else k for k in t.turn_starts],
        acoustic_gaps={k + len(new) if k >= i else k: (grow(a), grow(b)) if k >= i else (a, b)
                       for k, (a, b) in t.acoustic_gaps.items()})
    if t.silences:  # the audio hears the added quiet too
        cut = words[i - 1].end if i else words[0].start
        spans = [(a, b) if absorb or b <= cut else (grow(a), grow(b)) if a > cut else (a, grow(b)) for a, b in t.silences]
        if absorb:
            spans = [p for a, b in spans for p in ([(a, new[0].start), (new[-1].end, b)]
                                                   if a <= new[0].start and b >= new[-1].end else [(a, b)])]
        elif not any(a <= cut < b for a, b in t.silences):
            stop = cut + shift
            spans += [(cut, new[0].start), (new[-1].end, stop)] if new else [(cut, stop)]
        out.silences = sorted((a, b) for a, b in spans if b - a >= 0.25)
    return derive_transcript_fields(out)


def _variants(t: Transcript, i: int):
    """(name, transcript) for every unwanted hesitation at the boundary before word i."""
    for sec in (0.75, 1.5, 4.0):
        yield f"silence {sec}", _insert(t, i, [], before=sec)
    um = [("um", 0.3)]
    yield "um", _insert(t, i, um, before=0.05)
    yield "um with commas", _insert(t, i, [("um,", 0.3)], before=0.05, comma=True)
    yield "um as a sentence", _insert(t, i, [("Um.", 0.3)], before=0.05)
    yield "pause um pause", _insert(t, i, [("uh,", 0.3)], before=0.9, after=0.9, comma=True)
    yield "two ums", _insert(t, i, um * 2, before=0.05)
    if i and i not in t.turn_starts:
        prev = t.words[i - 1]
        copy = (prev.text, prev.end - prev.start)
        yield "um plus repeat", _insert(t, i, um + [copy], before=0.05)
        yield "um plus repeat with commas", _insert(t, i, [("um,", 0.3), copy], before=0.05, comma=True)
        if t.words[i].start - prev.end >= 0.7:
            yield "um inside the pause", _insert(t, i, um, before=0.2, absorb=True)
            yield "um inside the pause, commas", _insert(t, i, [("um,", 0.3)], before=0.2, absorb=True, comma=True)


def _timed_score(axis):
    """The parts word timing can measure, at their weights. The real total also needs the audio."""
    parts = [c for c in axis.criteria if c.score is not None]
    return sum(c.score * c.weight for c in parts) / sum(c.weight for c in parts)


def _crit(axis, name):
    return next(c for c in axis.criteria if c.name == name)


def _violations(t: Transcript) -> list[str]:
    """Every way an inserted hesitation raised a score or moved the pace."""
    base = compute_physical(t, CFG)
    bad = []
    if _crit(base, "hesitation").score is None:
        return bad
    lexical_repeat = {k for k in range(1, len(t.words)) if t.words[k].normalized != ""}
    for i in range(len(t.words)):
        for name, v in _variants(t, i):
            new = compute_physical(v, CFG)
            silence = name.startswith("silence")
            old_h, new_h = _crit(base, "hesitation"), _crit(new, "hesitation")
            if _timed_score(new) > _timed_score(base) or new_h.score > old_h.score:
                bad.append(f"{i} {name}: total {_timed_score(base)} -> {_timed_score(new)}")
            if not silence and "repeat" not in name and i in lexical_repeat | {0} \
                    and "inside" not in name and new_h.score >= old_h.score:
                bad.append(f"{i} {name}: um was free")
            # A repeated content word may be emphasis, so its copy counts as ordinary speech.
            if "repeat" in name and new_h.observed["fluent_words"] != old_h.observed["fluent_words"]:
                continue
            a, b = (_crit(x, "pace").observed["articulation_sps"] for x in (base, new))
            if abs(a - b) > 0.0011 or _crit(new, "pace").score != _crit(base, "pace").score:
                bad.append(f"{i} {name}: pace {a} -> {b}")
    return bad


# 8: mid-clause, 7: after "budget,", 13: after "today."
@pytest.mark.parametrize("gaps", [{}, {8: 1.2}, {5: 1.2}, {7: 1.2, 13: 1.5}, {5: 0.65, 20: 2.5}])
def test_no_hesitation_helps_at_any_boundary(gaps):
    assert _violations(_timed(gaps=gaps)) == []


def test_slow_and_fast_speakers_have_no_floor_to_exploit():
    slow, fast = _timed(step=0.95, dur=0.9), _timed(step=0.12, dur=0.11)
    assert _violations(slow) == [] and _violations(fast) == []
    slower = _timed(step=1.25, dur=1.2)
    assert _crit(compute_physical(slower, CFG), "pace").score < _crit(compute_physical(slow, CFG), "pace").score


def test_each_boundary_is_charged_once():
    t = _timed()
    rate = lambda v: _crit(compute_physical(v, CFG), "hesitation").observed["hesitations_per_100w"]  # noqa: E731
    per = 100 / len(t.words)
    assert rate(t) == 0
    assert rate(_insert(t, 5, [], before=1.5)) == pytest.approx(per, abs=0.01)
    assert rate(_insert(t, 5, [("um", 0.3)])) == pytest.approx(per, abs=0.01)
    assert rate(_insert(t, 5, [("um,", 0.3)], before=1.5, comma=True)) == pytest.approx(1.25 * per, abs=0.01)
    # "the um the budget" and an um that ASR wrote as its own sentence
    assert rate(_insert(t, 6, [("um", 0.3), ("the", 0.24)])) == pytest.approx(1.25 * per, abs=0.01)
    assert rate(_insert(t, 13, [("Um.", 0.3)])) == pytest.approx(per, abs=0.01)


def test_boundary_pause_is_a_note_with_no_points_either_way():
    base, paused = compute_physical(_timed(), CFG), compute_physical(_timed(gaps={7: 1.2, 13: 2.0}), CFG)
    assert _timed_score(paused) == _timed_score(base)
    assert [n.kind for n in paused.notes] == ["deliberate_pause"] * 2
    assert _crit(paused, "hesitation").observed["deliberate_pauses"] == 2


def test_um_that_opens_a_turn_is_charged_and_the_turn_gap_is_not():
    t = _timed(gaps={13: 9.0})
    t.turn_starts = [0, 13]
    base = compute_physical(t, CFG)
    assert base.notes == [] and _crit(base, "hesitation").score == 100
    opened = compute_physical(_insert(t, 13, [("Um,", 0.3)]), CFG)
    assert _crit(opened, "hesitation").observed["filled_pauses"] == 1
    assert _timed_score(opened) < _timed_score(base)
    assert _violations(t) == []


def test_a_turn_of_only_listener_noise_is_not_a_hesitation():
    t = derive_transcript_fields(Transcript(
        words=[Word(text="Mhm.", start=0, end=0.3)] + _timed().words, turn_starts=[0, 1]))
    assert _crit(compute_physical(t, CFG), "hesitation").score == 100


def test_silence_hidden_inside_a_word_is_charged_and_leaves_pace_alone():
    t = _timed()
    stretched = _insert(t, 5, [], before=1.0)
    a, b = stretched.words[4].end, stretched.words[5].start
    stretched.words[4].end = b - 0.06  # ASR held the word across the silence
    stretched.acoustic_gaps = {5: (a, b - 0.06)}
    base, new = compute_physical(t, CFG), compute_physical(stretched, CFG)
    assert _crit(new, "pace").observed["articulation_sps"] == _crit(base, "pace").observed["articulation_sps"]
    assert _crit(new, "hesitation").observed["midclause_pauses"] == 1


def test_equal_syllable_swap_leaves_the_total_unchanged():
    t = _timed(gaps={5: 1.2, 30: 0.9})
    base = compute_physical(t, CFG)
    swaps = {1: "blorp", 2: "granma"}
    for i, w in enumerate(t.words):
        if (new := swaps.get(count_syllables(w.text))) is None:
            continue
        v = t.model_copy(deep=True)
        tail = w.text[len(w.text.rstrip(".,")):]
        v.words[i].text, v.words[i].normalized = new + tail, new
        assert _timed_score(compute_physical(v, CFG)) == _timed_score(base), w.text


def test_repairs_are_function_word_repeats_and_clipped_starts_only():
    def repairs(text):
        return _crit(compute_physical(_timed(text), CFG), "hesitation").observed["repairs"]

    assert repairs("We went to the, the store, and it was fine.") == 1
    assert repairs("We went in the in the store, and it was fine.") == 2
    assert repairs("We bud- budget for this, and it was fine.") == 1
    assert repairs("No, no, no, we will never, never quit.") == 0
    assert repairs("We did it. It was good. If you want it, it works.") == 0


def test_missing_inputs_are_none_never_a_guess():
    text_only = derive_transcript_fields(Transcript(words=[Word(text=x, start=0, end=0) for x in TEXT.split()],
                                                    has_timing=False))
    axis = compute_physical(text_only, CFG)
    assert axis.score is None and len(axis.unavailable) == 3
    assert compute_physical(Transcript(), CFG).score is None
    timed = compute_physical(_timed(), Config(enable_acoustic=True))
    assert _crit(timed, "vocal_variety").score is None and "no audio file" in timed.unavailable[0]
    bare = compute_physical(_timed(TEXT.replace(",", "").replace(".", "")), CFG)
    assert _crit(bare, "hesitation").score is None and _crit(bare, "pace").score is not None


def test_feedback_names_times():
    axis = compute_physical(_timed(gaps={5: 1.2}), CFG)
    assert "0:0" in _crit(axis, "pace").feedback
    assert '0:02 (1.3s mid-clause after "fix")' in _crit(axis, "hesitation").feedback


def _voice(np, sr, spans, sweep_st, seconds):
    """Harmonic tone inside each span: a talker whose pitch and level move."""
    x = np.arange(int(seconds * sr)) / sr
    f0 = 140 * 2 ** (sweep_st * np.sin(2 * np.pi * 0.4 * x) / 12)
    phase = 2 * np.pi * np.cumsum(f0) / sr
    tone = sum(np.sin(k * phase) / k for k in range(1, 8)) * (0.1 + 0.05 * np.sin(2 * np.pi * 0.3 * x))
    on = np.zeros_like(x)
    for a, b in spans:
        on[(x >= a) & (x < b)] = 1
    return tone * on


def test_vocal_variety_ignores_gain_silence_and_the_other_speaker(tmp_path):
    np = pytest.importorskip("numpy")
    pytest.importorskip("parselmouth")
    sf = pytest.importorskip("soundfile")
    sr, cfg = 16000, Config(enable_acoustic=True)
    t = _timed()
    end = t.words[-1].end + 1

    def grade(y, tr):
        path = str(tmp_path / f"{len(os.listdir(tmp_path))}.wav")
        sf.write(path, y, sr, subtype="FLOAT")
        return compute_physical(tr.model_copy(update={"audio_path": path}), cfg)

    y = _voice(np, sr, [(w.start, w.end) for w in t.words], 3, end)
    base = grade(y, t)
    want = _crit(base, "vocal_variety").observed
    assert want["pitch_sd_st"] > 1 and want["loudness_sd_db"] > 1

    louder = _crit(grade(y * 0.3, t), "vocal_variety").observed
    assert louder["loudness_sd_db"] == pytest.approx(want["loudness_sd_db"], abs=0.02)

    paused = _insert(t, 5, [], before=2.0)
    cut = int(t.words[4].end * sr)
    axis = grade(np.concatenate([y[:cut], np.zeros(2 * sr), y[cut:]]), paused)
    got = _crit(axis, "vocal_variety").observed
    assert got["pitch_sd_st"] == pytest.approx(want["pitch_sd_st"], abs=0.05)
    assert got["loudness_sd_db"] == pytest.approx(want["loudness_sd_db"], abs=0.1)
    assert axis.score < base.score

    other = t.model_copy(update={"turn_starts": [0]})
    shout = 5 * _voice(np, sr, [(end + 0.5, end + 6)], 11, end + 7)
    shout[: len(y)] += y
    assert _crit(grade(shout, other), "vocal_variety").observed["pitch_sd_st"] == pytest.approx(want["pitch_sd_st"], abs=0.05)


def test_no_audio_library_import_without_acoustics():
    before = "parselmouth" in sys.modules
    compute_physical(_timed(), CFG)
    assert ("parselmouth" in sys.modules) == before


def test_unwritten_um_between_two_short_silences_is_one_stall():
    t = _timed()
    v = _insert(t, 5, [], before=1.4)
    a = v.words[4].end
    v.words[4].end = v.words[5].start  # the transcriber dropped the um and held the word over it
    v.silences = [(a, a + 0.45), (a + 0.9, a + 1.35)]
    crit = _crit(compute_physical(v, CFG), "hesitation")
    assert crit.observed["midclause_pauses"] == 1
    assert crit.evidence[0].end - crit.evidence[0].start == pytest.approx(1.35, abs=0.01)


def test_a_written_word_between_two_short_silences_is_not_an_um():
    t = _timed(gaps={5: 0.4, 6: 0.4})
    w = t.words
    t.silences = [(w[4].end, w[5].start), (w[5].end, w[6].start)]
    assert _crit(compute_physical(t, CFG), "hesitation").score == 100


@pytest.mark.parametrize("gaps,heard", [
    ({5: 1.0, 24: 1.0, 40: 1.0}, [5]),  # one of three pauses heard: a noisy room
    ({5: 1.0, 24: 1.0, 30: 1.0, 40: 1.0, 46: 0.6}, [5, 24]),
    ({5: 0.9, 13: 1.4, 24: 0.4}, [5, 13, 24])])
def test_no_hesitation_helps_when_the_audio_hears_only_some_pauses(gaps, heard):
    t = _timed(gaps=gaps)
    t.silences = [(t.words[i - 1].end, t.words[i].start) for i in heard]
    assert _violations(t) == []


def test_a_pause_added_between_two_stalls_does_not_join_them():
    t = _timed()
    w = t.words
    w[4].end, w[5].start, w[5].end, w[6].start = 2.3, 2.3, 5.2, 5.2  # two words stretched over it all
    for x in w[6:]:
        x.start, x.end = x.start + 3, x.end + 3
    two = t.model_copy(update={"silences": [(2.0, 2.8), (4.2, 5.0)]})
    three = t.model_copy(update={"silences": [(2.0, 2.8), (3.2, 3.8), (4.2, 5.0)]})
    assert _timed_score(compute_physical(three, CFG)) <= _timed_score(compute_physical(two, CFG)) < _timed_score(compute_physical(t, CFG))


def test_a_longer_stall_stays_on_its_side_of_a_stretched_word():
    # "today. The [stall] first": the recognizer held "The" over the stall
    t = _timed(gaps={14: 0.76})
    w = t.words
    t.silences = [(w[13].end, w[14].start)]
    longer = _insert(t, 14, [], before=0.9)
    longer.words[13].end = longer.words[14].start - 0.01
    assert w[12].text == "today." and longer.silences[0][1] - longer.silences[0][0] > 1.6
    assert _timed_score(compute_physical(longer, CFG)) <= _timed_score(compute_physical(t, CFG)) < 100


def test_reported_length_is_the_silence_heard_not_the_word_gap():
    t = _timed(gaps={5: 1.5})
    a, b = t.words[4].end, t.words[5].start
    t.silences = [(a + 0.3, b)]
    crit = _crit(compute_physical(t, CFG), "hesitation")
    assert f"{b - a - 0.3:.1f}s mid-clause" in crit.evidence[0].rationale


def test_long_spellings_of_um_count():
    v = _insert(_timed(), 5, [("ummm", 0.3)])
    assert _crit(compute_physical(v, CFG), "hesitation").observed["filled_pauses"] == 1


def test_a_pause_at_the_limit_does_not_flip_on_float_error():
    """Lengthening one pause moves every later word; a 0.70 s gap must stay on the same side of 0.7."""
    text = "Thank you. We will finish the whole plan today and then go home.".split()

    def score(first):
        words, at = [], 0.0
        for w in text:
            at += {"finish": first, "whole": 0.70}.get(w, 0.0)
            words.append(Word(text=w, start=at, end=at + 0.36))
            at += 0.36
        return _timed_score(compute_physical(derive_transcript_fields(Transcript(words=words)), CFG))

    scores = [score(1.3 + k / 100) for k in range(60)]
    assert max(scores) == min(scores)


def test_transcription_hears_the_same_sound_whatever_the_volume_or_added_silence():
    pytest.importorskip("librosa")
    np = pytest.importorskip("numpy")
    from speech_grading.analysis.silence import tighten, untighten

    sr, rng = 16000, np.random.default_rng(1)
    hush = rng.normal(0, 1e-5, sr)
    a, b = rng.normal(0, 0.1, 2 * sr), rng.normal(0, 0.1, 2 * sr)
    short, long = np.concatenate([a, hush, b]), np.concatenate([a, hush, hush, hush, b])
    one, cut1 = tighten(short, sr)
    three, cut3 = tighten(long * 0.5, sr)
    assert abs(len(one) - len(three)) <= 0.03 * sr and abs(np.abs(one).max() - np.abs(three).max()) < 1e-9
    assert abs(cut3[0][1] - cut1[0][1] - 2.0) < 0.03
    at = cut3[0][0]
    assert untighten(0.5, 1.0, cut3) == (0.5, 1.0)
    start, end = untighten(at + 0.2, at + 0.6, cut3)
    assert abs(start - 5.05) < 0.1 and abs(end - start - 0.4) < 1e-6
    # a word laid across the cut keeps to the side holding more of it
    assert untighten(at - 0.3, at + 0.1, cut3) == (at - 0.3, at)
    assert untighten(at - 0.1, at + 0.3, cut3)[0] >= at + 2.0
    assert tighten(np.zeros(sr), sr)[1] == []


def test_a_stall_costs_more_as_it_grows_and_little_at_the_limit():
    def score(sec):
        t = _timed()
        i = next(k for k in range(2, len(t.words)) if t.words[k - 1].text[-1].isalnum())
        return _timed_score(compute_physical(_insert(t, i, [], before=sec), Config()))

    costs = [score(0.0) - score(s) for s in (0.75, 0.9, 1.5, 3.0)]
    assert 0 <= costs[0] < costs[1] < costs[2] == costs[3]
    assert costs[0] < 0.3 * costs[2]


def test_a_gap_with_no_silence_in_it_is_speaking_time():
    from speech_grading.config import Config
    from speech_grading.delivery import _rated_words

    t = _timed()
    fluent = list(range(5))
    for w in t.words[3:]:  # the word before trails off for 0.8 s and the audio hears no silence there
        w.start, w.end = w.start + 0.8, w.end + 0.8
    before = sum(d for *_, d in _rated_words(t, fluent, Config()))
    t.silences = [(t.words[-1].end, t.words[-1].end + 1)]
    assert sum(d for *_, d in _rated_words(t, fluent, Config())) == pytest.approx(before + 0.8, abs=0.1)
