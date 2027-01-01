"""The verbatim prompt reaches only the first 30 s of a call, so long audio goes to Whisper in pieces."""
import sys
import types

import numpy as np
import pytest

from speech_grading.analysis.silence import pieces
from speech_grading.asr import faster_whisper_backend as backend
from speech_grading.asr.faster_whisper_backend import FasterWhisperBackend

SR = 16000


def test_pieces_cover_the_audio_and_cut_in_the_quiet():
    y = np.random.default_rng(0).normal(0, 0.3, 70 * SR).astype(np.float32)
    y[22 * SR : 22 * SR + SR // 2] = 0
    got = pieces(y, SR)
    assert got[0][0] == 0 and got[-1][1] == len(y)
    assert all(a[1] == b[0] for a, b in zip(got, got[1:]))
    assert all(0 < b - a <= 28 * SR for a, b in got)
    assert 22 * SR < got[0][1] < 22.5 * SR


def test_short_and_empty_audio_is_one_piece():
    assert pieces(np.zeros(5 * SR), SR) == [(0, 5 * SR)]
    assert pieces(np.zeros(0), SR) == [(0, 0)]


def test_every_piece_gets_the_prompt_and_times_stay_absolute(monkeypatch):
    y = np.random.default_rng(1).normal(0, 0.3, 65 * SR).astype(np.float32)
    calls = []

    class Model:
        def __init__(self, *a, **k): ...

        def transcribe(self, audio, **k):
            calls.append((len(audio), k["initial_prompt"]))
            word = types.SimpleNamespace(word=" um", start=1.0, end=1.4, probability=0.9)
            return [types.SimpleNamespace(words=[word])], None

    monkeypatch.setitem(sys.modules, "faster_whisper",
                        types.SimpleNamespace(WhisperModel=Model, decode_audio=lambda p, sampling_rate: y))
    monkeypatch.setattr(backend, "Aligner", lambda: lambda y, sr, words, quiet: words)
    t = FasterWhisperBackend().transcribe("x.wav")
    assert len(calls) == len(pieces(y, SR)) >= 3 and all("uh" in prompt for _, prompt in calls)
    offsets = np.cumsum([0] + [n for n, _ in calls[:-1]]) / SR
    assert np.allclose([w.start for w in t.words], offsets + 1.0)


def test_without_the_aligner_whisper_times_are_kept_and_said_to_be_rougher(monkeypatch):
    def offline():
        raise FileNotFoundError("no network")

    monkeypatch.setattr(backend, "Aligner", offline)
    b = FasterWhisperBackend()
    with pytest.warns(UserWarning, match="rougher"):
        assert not b._can_align()
    assert not b._can_align()  # asked once, not per piece
    assert not FasterWhisperBackend(language=None)._can_align()


def test_a_piece_the_aligner_cannot_read_keeps_whisper_times(monkeypatch):
    class Model:
        def __init__(self, *a, **k): ...

        def transcribe(self, audio, **k):
            word = types.SimpleNamespace(word=" hi", start=0.0, end=0.01, probability=0.9)
            return [types.SimpleNamespace(words=[word])], None

    def refuse(y, sr, words, quiet):
        raise RuntimeError("input too short")

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(
        WhisperModel=Model, decode_audio=lambda p, sampling_rate: np.full(300, 0.1, np.float32)))
    monkeypatch.setattr(backend, "Aligner", lambda: refuse)
    with pytest.warns(UserWarning, match="rougher"):
        assert [w.end for w in FasterWhisperBackend().transcribe("x.wav").words] == [0.01]


def test_a_piece_that_echoes_the_prompt_is_heard_again_without_it(monkeypatch):
    asked = []

    class Model:
        def __init__(self, *a, **k): ...

        def transcribe(self, audio, **k):
            asked.append(k["initial_prompt"])
            said = " here, but, er, hmm, er, hmm," if k["initial_prompt"] else " search by user memory"
            words = [types.SimpleNamespace(word=" " + w, start=i / 2, end=i / 2 + 0.4, probability=0.9)
                     for i, w in enumerate(said.split())]
            return [types.SimpleNamespace(words=words)], None

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(
        WhisperModel=Model, decode_audio=lambda p, sampling_rate: np.ones(10 * SR, dtype=np.float32) * 0.1))
    monkeypatch.setattr(backend, "Aligner", lambda: lambda y, sr, words, quiet: words)
    with pytest.warns(UserWarning, match="run of ums"):
        t = FasterWhisperBackend().transcribe("x.wav")
    assert [w.normalized for w in t.words] == ["search", "by", "user", "memory"]
    assert len(asked) == 2 and asked[1] is None
    assert not backend._echoes_prompt("my PhD thesis. Mmm, ah, ah, no, not".split())
