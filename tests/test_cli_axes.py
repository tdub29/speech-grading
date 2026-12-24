"""Command line: content packet out, content reply in, both scores shown."""
import json

import pytest

from speech_grading.cli import main

TEXT = ("We should fund the clinic because it cut emergency visits by a third last year. "
        "The city already owns the building, and two nurses have agreed to staff it.")


@pytest.fixture
def talk(tmp_path):
    p = tmp_path / "talk.txt"
    p.write_text(TEXT, encoding="utf-8")
    return p


def _reply(packet, quote="cut emergency visits by a third last year"):
    return {"judge": "test", "relevance_basis": "occasion",
            "criteria": [{"name": n, "score": 80, "quotes": [quote], "reason": "clear", "change": "add a cost"}
                         for n in packet["criteria"]]}


def test_round_trip(talk, tmp_path, capsys):
    assert main([str(talk), "--content-request", "--occasion", "budget hearing"]) == 0
    packet = json.loads((tmp_path / "talk.txt.content-request.json").read_text(encoding="utf-8"))
    assert packet["data"]["occasion"] == "budget hearing"
    assert "Content: not scored" in capsys.readouterr().out

    reply, ledger = tmp_path / "reply.json", tmp_path / "ledger.md"
    reply.write_text(json.dumps(_reply(packet)), encoding="utf-8")
    assert main([str(talk), "--content-json", str(reply), "--log", str(ledger)]) == 0
    assert "Content: 80/100" in capsys.readouterr().out
    assert "content 80, physical not scored" in ledger.read_text(encoding="utf-8")


def test_malformed_reply_is_an_error_not_a_score(talk, tmp_path, capsys):
    reply = tmp_path / "reply.json"
    reply.write_text('{"criteria": []}', encoding="utf-8")
    assert main([str(talk), "--content-json", str(reply)]) == 2
    assert "error" in capsys.readouterr().err


def test_group_writes_one_packet_per_speaker(tmp_path):
    talk = tmp_path / "meet.txt"
    talk.write_text(f"Ann: {TEXT * 3}\nBo: {TEXT * 3}\n" * 2, encoding="utf-8")
    out = tmp_path / "out"
    assert main([str(talk), "--group", "--out-dir", str(out), "--content-request"]) == 0
    packets = sorted(p.name for p in out.glob("*.content-request.json"))
    assert len(packets) == 2
