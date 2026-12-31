"""Default MIT-licensed ASR backend (faster-whisper), tuned for verbatim output.

Standard Whisper deletes fillers; we counteract that with verbatim decode settings:
``word_timestamps=True`` (gives per-word start/end/probability),
``condition_on_previous_text=False`` (stops cross-window "cleanup"), and a
filler-laden ``initial_prompt`` to prime the model to keep um/uh. The prompt reaches only the
first 30 s window of a call, so the audio is sent in pieces shorter than that. faster-whisper is
installed only when this backend is actually used (lazy import). Decoding is pinned to
English (``language="en"``) because unpinned language detection drifted English speech
into other languages on long recordings.
"""

from __future__ import annotations

from ..analysis.silence import pieces, tighten, untighten
from ..schema import Transcript
from .base import ASRBackend, make_word, normalize_confidence

_VERBATIM_PROMPT = "Umm, uh, like, you know, I mean, so, basically, er, hmm..."


class FasterWhisperBackend(ASRBackend):
    engine_id = "faster-whisper"

    def __init__(self, model_size: str = "medium", device: str = "cpu",
                 compute_type: str = "int8", vad_filter: bool = False,
                 language: str | None = "en") -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        # Off by default so single-file baselines stay put; multitrack turns it on so
        # long silent stretches of a per-speaker track do not hallucinate words.
        self.vad_filter = vad_filter
        self.language = language  # None restores Whisper's own language detection
        self._model = None  # loaded once, reused across files (multitrack transcribes N)

    def transcribe(self, audio_path: str) -> Transcript:
        from faster_whisper import WhisperModel, decode_audio  # lazy: heavy optional dep

        if self._model is None:
            self._model = WhisperModel(self.model_size, device=self.device, compute_type=self.compute_type)
        audio, cuts = tighten(decode_audio(audio_path, sampling_rate=16000), 16000)
        raw_words = []
        probs = []
        for at, end in pieces(audio, 16000):
            segments, _info = self._model.transcribe(
                audio[at:end],
                word_timestamps=True,
                condition_on_previous_text=False,
                initial_prompt=_VERBATIM_PROMPT,
                vad_filter=self.vad_filter,
                language=self.language,
            )
            for seg in segments:
                for w in seg.words or []:
                    raw_words.append((w.word, *untighten(w.start + at / 16000, w.end + at / 16000, cuts)))
                    probs.append(float(w.probability))

        confidences = normalize_confidence(probs, self.engine_id)
        words = [make_word(*raw, conf) for raw, conf in zip(raw_words, confidences)]
        return Transcript(words=words, audio_path=audio_path, engine=self.engine_id)
