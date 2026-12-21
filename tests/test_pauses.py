"""Tests for the pause-analysis module against the canonical sample fixture."""

from __future__ import annotations

from speech_grading.analysis.pauses import detect_pauses
from speech_grading.config import Config
from speech_grading.schema import derive_transcript_fields


def test_detect_pauses_flags_midclause_long_pause(sample_transcript):
    # The fixture's only long gap follows "uh,": fillers.py scores that hesitation, so no pause finding (D3).
    assert detect_pauses(sample_transcript, Config().thresholds) == []
    # The same gap after a lexical word is a mid-clause pause.
    words = [w.model_copy(update={"text": "the", "normalized": "the", "is_filled_pause": False}) if w.text == "uh," else w
             for w in sample_transcript.words]
    sample_transcript = derive_transcript_fields(sample_transcript.model_copy(update={"words": words}))
    ps = detect_pauses(sample_transcript, Config().thresholds)

    # At least one long pause is detected, and every finding is a long_pause.
    assert len(ps) >= 1
    assert all(f.kind == "long_pause" for f in ps)

    # A mid-clause long pause is surfaced with the awkward-hesitation rationale.
    assert any(f.rationale and "mid-clause" in f.rationale for f in ps)

    # The largest gap sits right before the weak verb 'utilize'.
    largest = max(ps, key=lambda f: f.end - f.start)
    assert sample_transcript.words[largest.word_index].normalized == "utilize"


def test_detect_pauses_sorted_and_well_formed(sample_transcript):
    thresholds = Config().thresholds
    ps = detect_pauses(sample_transcript, thresholds)

    # Findings are sorted by start time.
    assert ps == sorted(ps, key=lambda f: f.start)

    pause_long = thresholds["pause_long"]
    for f in ps:
        # Every flagged gap genuinely exceeds the long-pause threshold.
        gap = f.end - f.start
        assert gap > pause_long
        # Span boundaries match the surrounding words' timing.
        i = f.word_index
        assert f.start == sample_transcript.words[i - 1].end
        assert f.end == sample_transcript.words[i].start
        assert f.original == "(pause %.2fs)" % gap
        # Scores stay within the documented 0-1 range.
        assert 0.0 < f.score <= 1.0


def test_sentence_boundary_pauses_are_not_disfluency(sample_transcript):
    """Long pauses at sentence edges are listed but do not count toward the pauses load."""
    from speech_grading.schema import Finding
    from speech_grading.scorer import _pauses_dim

    def pause(rationale, midclause=False):
        return Finding(kind="long_pause", word_index=1, start=0.0, end=1.0, original="(pause 1.00s)",
                       rationale=rationale, score=0.8, source="rule", midclause=midclause)

    edge = [pause("Long pause at a sentence boundary")] * 5
    assert _pauses_dim(edge, sample_transcript).raw == 0.0
    ds = _pauses_dim(edge + [pause("Long mid-clause pause (awkward)", midclause=True)], sample_transcript)
    assert ds.raw > 0 and ds.detail["midclause_pauses"] == 1 and ds.detail["long_pauses"] == 6


def test_pause_after_comma_is_clause_boundary_not_midclause():
    from speech_grading.analysis.pauses import detect_pauses as _dp
    from speech_grading.schema import Transcript, Word, derive_transcript_fields
    ws = [Word(text="Today,", start=0.0, end=0.4), Word(text="we", start=1.6, end=1.8),
          Word(text="stand", start=1.9, end=2.2), Word(text="uh,", start=2.3, end=2.5),
          Word(text="together", start=3.7, end=4.2)]
    t = derive_transcript_fields(Transcript(words=ws, has_timing=True))
    r = [f.rationale for f in _dp(t, {})]
    # The gap after "uh," is the filler's hesitation, scored once by fillers.py (D3), not a pause finding.
    assert r == ["Long pause at a clause boundary"]
