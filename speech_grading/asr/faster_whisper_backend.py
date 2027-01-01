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

import warnings

from ..analysis.silence import _quiet_spans, pieces, tighten, untighten
from ..lexicons import is_um
from ..schema import Transcript, normalize_token
from .align import Aligner
from .base import ASRBackend, make_word, normalize_confidence

_VERBATIM_PROMPT = "Umm, uh, like, you know, I mean, so, basically, er, hmm..."


def _echoes_prompt(words: list[str]) -> bool:
    """Four ums in any six words: Whisper lost the speech and is repeating the prompt. Real talk
    reached three in six at most on 109 transcripts; the one run of this kind reached six."""
    ums = [is_um(normalize_token(w)) for w in words]
    return any(sum(ums[i : i + 6]) >= 4 for i in range(len(ums)))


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
        self._aligner: Aligner | None = None  # loaded with the first words
        self._align = language == "en"  # the letters it knows are English
        self._model = None  # loaded once, reused across files (multitrack transcribes N)

    def transcribe(self, audio_path: str) -> Transcript:
        from faster_whisper import WhisperModel, decode_audio  # lazy: heavy optional dep

        if self._model is None:
            self._model = WhisperModel(self.model_size, device=self.device, compute_type=self.compute_type)
        try:
            audio = decode_audio(audio_path, sampling_rate=16000)
        except IndexError as e:  # PyAV found no audio stream
            raise RuntimeError(f"no audio track in {audio_path}") from e
        audio, cuts = tighten(audio, 16000)
        raw_words = []
        probs = []
        for at, end in pieces(audio, 16000):
            heard = self._hear(audio[at:end], _VERBATIM_PROMPT)
            if _echoes_prompt([w.word for w in heard]):
                warnings.warn("A stretch came back as a run of ums and was transcribed again; real ums there may be missing",
                              stacklevel=2)
                heard = self._hear(audio[at:end], None)
            probs += [float(w.probability) for w in heard]
            timed = [(w.word, w.start, w.end) for w in heard]
            if timed and self._can_align():
                piece = audio[at:end]
                try:
                    timed = self._aligner(piece, 16000, timed, _quiet_spans(piece, 16000, 0.1, steady=True))
                except Exception as e:  # onnxruntime errors share no base class; a very short piece raises one
                    self._keep_whisper_times(e)
            raw_words += [(text, *untighten(a + at / 16000, b + at / 16000, cuts)) for text, a, b in timed]

        confidences = normalize_confidence(probs, self.engine_id)
        words = [make_word(*raw, conf) for raw, conf in zip(raw_words, confidences)]
        return Transcript(words=words, audio_path=audio_path, engine=self.engine_id)

    def _hear(self, piece, prompt: str | None) -> list:
        segments, _info = self._model.transcribe(
            piece,
            word_timestamps=True,
            condition_on_previous_text=False,
            initial_prompt=prompt,
            vad_filter=self.vad_filter,
            language=self.language,
        )
        return [w for seg in segments for w in seg.words or []]

    def _can_align(self) -> bool:
        if self._align and self._aligner is None:
            try:
                self._aligner = Aligner()
            except Exception as e:  # no network on the first run, no onnxruntime, or a damaged download
                self._align = False
                self._keep_whisper_times(e)
        return self._align

    @staticmethod
    def _keep_whisper_times(why: Exception) -> None:
        warnings.warn(f"Word times stay as Whisper guessed them, so pause and pace scores are rougher: {why}", stacklevel=3)
