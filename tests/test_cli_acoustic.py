"""The config file can switch the audio measures off; a flag still wins."""
import json

from speech_grading.cli import _build_parser, _config_from_args


def test_config_file_can_switch_the_audio_measures_off(tmp_path):
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"enable_acoustic": False}), "utf8")
    args = ["talk.wav", "--config", str(path)]
    assert _config_from_args(_build_parser().parse_args(args)).enable_acoustic is False
    assert _config_from_args(_build_parser().parse_args([*args, "--acoustic"])).enable_acoustic is True
