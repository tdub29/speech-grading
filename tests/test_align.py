"""Word times come from where the letters sound, not from Whisper's guess."""
import numpy as np
import pytest

from speech_grading.asr.align import letter_times, settle

VOCAB = {"<pad>": 0, "|": 1, **{c: i + 2 for i, c in enumerate("ABCDEFGHIJKLMNOPQRSTUVWXYZ'")}}


def _logp(frames: str):
    """One likely symbol per 0.1 s frame: a letter, or "." for a gap."""
    p = np.full((len(frames), len(VOCAB)), 0.001)
    for f, c in enumerate(frames):
        p[f, 0 if c == "." else VOCAB[c]] = 1.0
    return np.log(p / p.sum(axis=1, keepdims=True))


def _spans(frames, words):
    return letter_times(_logp(frames), words, len(frames) / 10, VOCAB)


def test_each_word_gets_the_time_its_letters_sound():
    but, twice = _spans("..B.U.T.........TWICE...", [" but", " twice,"])
    assert but[:2] == pytest.approx((0.2, 0.7)) and twice[:2] == pytest.approx((1.6, 2.1))


def test_a_repeated_letter_needs_a_gap_and_digits_match_any_letter():
    see, year = _spans("SE.E....TWO", ["see", "2"])
    assert see[:2] == pytest.approx((0.0, 0.4)) and year is not None
    assert _spans("AB......", ["...", "ab"])[0] is None


def test_too_many_letters_for_the_audio_gives_no_times():
    assert _spans("AB", ["abcdef"]) == [None]


def test_a_word_whisper_put_after_the_stall_moves_back_before_it():
    # "once, but [stall] twice": Whisper squeezed "but" to nothing after the stall
    words = [("once,", 0.0, 0.5), ("but", 2.3, 2.3), ("twice", 2.3, 2.8)]
    got = settle(words, [(0.04, 0.45, -0.1), (0.64, 0.8, -0.2), (2.34, 2.7, -0.1)], [(0.9, 2.25)])
    assert [w[0] for w in got] == ["once,", "but", "twice"]
    assert got[1][1:] == pytest.approx((0.6, 0.9)) and got[2][1] == pytest.approx(2.3)


def test_poorly_fitting_letters_keep_whispers_time_between_the_sure_neighbours():
    words = [("a", 0.0, 0.2), ("b", 5.0, 5.2), ("c", 1.0, 1.2)]
    got = settle(words, [(0.0, 0.2, -0.1), (0.3, 0.4, -9.0), (1.04, 1.2, -0.1)], [])
    assert all(x[2] <= y[1] + 1e-9 for x, y in zip(got, got[1:])) and got[2][1] == pytest.approx(1.0)
    kept = settle([("a", 0.0, 0.2), ("b", 0.5, 0.7)], [None, None], [])
    assert kept == [("a", 0.0, 0.2), ("b", 0.5, 0.7)]
