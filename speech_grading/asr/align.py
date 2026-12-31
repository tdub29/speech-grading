"""Word times from the sound of each letter, given the words Whisper wrote.

Whisper guesses word times from its attention and can put a word on the wrong side of a pause: a
stall in "but [stall] twice" landed after the comma of "once," and read as a clause pause. A small
letter recognizer (wav2vec2, Apache-2.0, 95 MB, run by the onnxruntime that faster-whisper installs)
finds where the known letters sound instead. On 12 development clips the median word-start error
fell from 0.08 s to 0.03 s.
"""

from __future__ import annotations

import json
import re

_REPO, _REVISION = "Xenova/wav2vec2-base-960h", "a19f851b3d42865797e410752b4c570c871e4825"
_MIN_LOGP = -3.0      # a word whose letters fit the sound worse than this keeps Whisper's times
_LEAD_SEC = 0.04      # a letter is recognized slightly after it starts
_JOIN_SEC = 0.25      # shorter gaps with no quiet in them belong to the word before
_HOLD_SEC = 0.5       # a word can ring this long after its last letter, up to the next quiet
_NEVER = -1e9

Times = tuple[float, float]


class Aligner:
    def __init__(self) -> None:
        import onnxruntime  # type: ignore
        from huggingface_hub import hf_hub_download  # type: ignore

        path = hf_hub_download(_REPO, "onnx/model_quantized.onnx", revision=_REVISION)
        self._net = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
        with open(hf_hub_download(_REPO, "vocab.json", revision=_REVISION), encoding="utf8") as f:
            self._vocab = json.load(f)

    def __call__(self, y, sr: int, words: list[tuple[str, float, float]],
                 quiet: list[Times]) -> list[tuple[str, float, float]]:
        """``words`` (text, start, end) of the 16 kHz audio ``y`` with their times corrected."""
        import numpy as np  # type: ignore

        x = ((y - y.mean()) / np.sqrt(y.var() + 1e-7)).astype(np.float32)
        logits = self._net.run(None, {self._net.get_inputs()[0].name: x[None]})[0][0].astype(float)
        logp = logits - np.logaddexp.reduce(logits, axis=1, keepdims=True)
        spans = letter_times(logp, [w for w, _, _ in words], len(y) / sr, self._vocab)
        return settle(words, spans, quiet)


def letter_times(logp, words: list[str], sec: float, vocab: dict[str, int]) -> list[tuple[float, float, float] | None]:
    """(start, end, mean letter log probability) of each word along the best path through ``logp``
    (frames x symbols), or None for a word with nothing to sound out. Digits and other characters
    the recognizer has no letter for match whatever letter is likeliest."""
    import numpy as np  # type: ignore

    blank, bar = vocab["<pad>"], vocab["|"]
    any_letter = np.delete(logp, [blank, bar], axis=1).max(axis=1)
    letters = [(k, c) for k, w in enumerate(words)
               for c in re.sub(r"[^A-Z0-9']", "", w.upper().replace("\u2019", "'"))]
    frames, n = len(logp), len(letters)
    out: list[tuple[float, float, float] | None] = [None] * len(words)
    if not n or frames < 2 * n:
        return out
    # States: gap, letter, gap, letter ... gap. A gap can be skipped unless the same letter repeats.
    emit = np.empty((frames, 2 * n + 1))
    emit[:, 0::2] = np.logaddexp(logp[:, blank], logp[:, bar])[:, None]
    skip = np.zeros(2 * n + 1, dtype=bool)
    for i, (k, c) in enumerate(letters):
        emit[:, 2 * i + 1] = logp[:, vocab[c]] if c in vocab else any_letter
        if i and letters[i - 1][0] == k:
            emit[:, 2 * i] = logp[:, blank]  # no word break inside a word
        skip[2 * i + 1] = i > 0 and letters[i - 1][1] != c
    best = np.full(2 * n + 1, _NEVER)
    best[:2] = emit[0, :2]
    came = np.zeros(emit.shape, dtype=np.int8)
    states = np.arange(2 * n + 1)
    for f in range(1, frames):
        options = np.stack([best, np.r_[_NEVER, best[:-1]],
                            np.where(skip, np.r_[_NEVER, _NEVER, best[:-2]], _NEVER)])
        came[f] = options.argmax(axis=0)
        best = options[came[f], states] + emit[f]
    path = np.empty(frames, dtype=int)
    at = 2 * n if best[-1] >= best[-2] else 2 * n - 1
    for f in range(frames - 1, -1, -1):
        path[f] = at
        at -= int(came[f, at])
    owner = np.array([k for k, _ in letters])
    step = sec / frames
    for k in np.unique(owner):
        mine = np.flatnonzero(owner == k)
        f = np.flatnonzero((path >= 2 * mine[0] + 1) & (path <= 2 * mine[-1] + 1))
        sounded = f[path[f] % 2 == 1]
        out[k] = (f[0] * step, (f[-1] + 1) * step, float(emit[sounded, path[sounded]].mean()))
    return out


def settle(words: list[tuple[str, float, float]], spans: list[tuple[float, float, float] | None],
           quiet: list[Times]) -> list[tuple[str, float, float]]:
    """Whisper's times replaced by the letter times that fit well, each word held to the next quiet
    or the next word, and never overlapping."""
    sure = [s is not None and s[2] >= _MIN_LOGP for s in spans]
    starts = [max(0.0, float(s[0]) - _LEAD_SEC) if ok else a for s, ok, (_, a, _) in zip(spans, sure, words)]
    for k, ok in enumerate(sure):  # an unsure word stays between its sure neighbours
        if not ok:
            before = next((spans[j][1] for j in range(k - 1, -1, -1) if sure[j]), 0.0)
            after = next((starts[j] for j in range(k + 1, len(words)) if sure[j]), float("inf"))
            starts[k] = float(min(max(starts[k], before), after))
    out, floor = [], 0.0
    for k, (text, _, end) in enumerate(words):
        start = max(floor, starts[k])
        if sure[k]:
            last = float(spans[k][1])
            follow = starts[k + 1] if k + 1 < len(words) else last + _JOIN_SEC
            hush = next((a for a, b in quiet if b > last and a < follow), None)
            if hush is not None:
                end = max(last, hush) if hush - last < _HOLD_SEC else last
            else:
                end = follow if follow - last < _JOIN_SEC else last
        if k + 1 < len(words) and starts[k + 1] > start:
            end = min(end, starts[k + 1])
        end = max(start, end)
        out.append((text, start, end))
        floor = end
    return out
