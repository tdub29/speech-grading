"""Defects found by checking each measure against human labels (2026-12-30)."""
import numpy as np
import pytest

from speech_grading.asr.base import make_word
from speech_grading.config import Config
from speech_grading.delivery import compute_physical
from speech_grading.report import highlight_transcript_html
from speech_grading.schema import Report, Transcript, derive_transcript_fields

WORDS = "we built the plan with care and then we showed the team how it works.".split()


def _t(texts, step=0.3, length=0.25, gaps=None):
    words, at = [], 0.0
    for i, w in enumerate(texts):
        at += (gaps or {}).get(i, 0.0)
        words.append(make_word(w, at, at + length, None))
        at += step
    return derive_transcript_fields(Transcript(words=words))


def _crit(axis, name):
    return next(c for c in axis.criteria if c.name == name)


def test_a_missing_part_never_gives_a_physical_total():
    axis = compute_physical(_t(WORDS * 3), Config())
    assert axis.score is None and _crit(axis, "pace").score is not None
    assert "No total" in axis.basis


def test_spelled_out_capitals_are_words_and_hummed_ums_are_not():
    assert not make_word("HMM,", 0, 1, None).is_filled_pause
    assert make_word("hmm", 0, 1, None).is_filled_pause and make_word("[UM]", 0, 1, None).is_filled_pause
    axis = compute_physical(_t(["the", "HMM", "model", "works."] * 4), Config())
    assert _crit(axis, "hesitation").observed["filled_pauses"] == 0


@pytest.mark.parametrize("mark", ["...", "\u2026"])
def test_an_ellipsis_does_not_excuse_the_stall_after_it(mark):
    texts = [*WORDS, "so", "it's" + mark, "that", "people", "like."]
    axis = compute_physical(_t(texts, gaps={len(WORDS) + 2: 1.5}), Config())
    assert _crit(axis, "hesitation").observed["midclause_pauses"] == 1


def test_small_gaps_between_words_count_as_speech_but_pauses_do_not():
    joined = _crit(compute_physical(_t(WORDS * 3), Config()), "pace").observed["articulation_sps"]
    tight = _crit(compute_physical(_t(WORDS * 3, length=0.3), Config()), "pace").observed["articulation_sps"]
    paused = _crit(compute_physical(_t(WORDS * 3, gaps={15: 2.0}), Config()), "pace").observed["articulation_sps"]
    assert joined == pytest.approx(tight, rel=0.01) and paused == pytest.approx(joined, rel=0.01)


def test_advice_names_the_costliest_cause_and_never_a_clean_um_count():
    texts = ["we", "um,", "built", "uh,", "the", "um,", "plan", "for", "the", "team."] * 2
    text = _crit(compute_physical(_t(texts, gaps={7: 0.9}), Config()), "hesitation").feedback
    assert "Ums cost the most" in text and "estimate" in text and "0:00" in text
    clean = _crit(compute_physical(_t(WORDS * 2), Config()), "hesitation").feedback
    assert "does not prove" in clean


def test_transcript_marks_follow_the_physical_verdict():
    texts = [*WORDS, "and", "the", "team", "said", "yes."]
    t = _t(texts, gaps={len(WORDS): 1.2, len(WORDS) + 2: 1.5})
    html = highlight_transcript_html(Report(transcript=t, physical=compute_physical(t, Config())))
    assert html.count('class="pause free"') == 1 and html.count('class="pause"') == 1


def test_pitch_spread_matches_a_known_voice(tmp_path):
    pytest.importorskip("parselmouth")
    sf = pytest.importorskip("soundfile")
    sr, sec = 16000, 12
    st = 2.0 * np.sqrt(2) * np.sin(2 * np.pi * 0.5 * np.arange(sr * sec) / sr)
    phase = 2 * np.pi * np.cumsum(210 * 2 ** (st / 12)) / sr
    y = sum(np.sin(k * phase) / k for k in range(1, 12)) * 0.1
    # Every second pulse a little weaker, as in a creaky voice: a wide search reads half the pitch.
    y = y + 0.05 * np.sin(phase / 2)
    path = tmp_path / "v.wav"
    sf.write(path, y, sr)
    t = _t((WORDS * 3)[:39])
    t.audio_path = str(path)
    got = _crit(compute_physical(t, Config(enable_acoustic=True)), "vocal_variety").observed["pitch_sd_st"]
    assert got == pytest.approx(2.0, abs=0.35)
