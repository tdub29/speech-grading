"""The config file can switch the audio measures off; a flag still wins."""
import json

from speech_grading.cli import _build_parser, _config_from_args


def test_config_file_can_switch_the_audio_measures_off(tmp_path):
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"enable_acoustic": False}), "utf8")
    args = ["talk.wav", "--config", str(path)]
    assert _config_from_args(_build_parser().parse_args(args)).enable_acoustic is False
    assert _config_from_args(_build_parser().parse_args([*args, "--acoustic"])).enable_acoustic is True


def test_a_phone_recording_nothing_can_convert_still_gets_a_report(tmp_path, monkeypatch, sample_transcript):
    import pytest

    from speech_grading import pipeline
    from speech_grading.config import Config

    path = tmp_path / "talk.m4a"
    path.write_bytes(b"not audio librosa can open")

    class Backend:
        def transcribe(self, p):
            return sample_transcript.model_copy(update={"audio_path": p})

    monkeypatch.setattr(pipeline, "_make_backend", lambda cfg: Backend())
    monkeypatch.setattr(pipeline, "find_ffmpeg", lambda: None)
    cfg = Config(enable_acoustic=True)
    with pytest.warns(UserWarning, match="audio"):
        report = pipeline.run_on_transcript(pipeline.load_input(str(path), cfg), cfg)
    assert report.physical.score is None
    assert {c.name for c in report.physical.criteria if c.score is not None} == {"pace", "hesitation"}
