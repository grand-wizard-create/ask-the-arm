"""Reading the model's answer (the JSON fields, then RUA's ``ANSWER:`` line as the fallback), the prompt, the
question, the settings, the budget arithmetic and the camera check."""

from __future__ import annotations

import json
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from conftest import APP_DIR, FAKE_KEY


@pytest.mark.parametrize(("data", "text", "answer", "how"), [
    ({"sentence": "Two blocks, one on the other.", "answer": "YES"}, "", "YES", "schema"),
    ({"sentence": "Three blocks, none stacked.", "answer": "no"}, "", "NO", "schema"),
    ({"sentence": "One block.", "answer": " No. "}, "", "NO", "schema"),
    ({"sentence": "Two blocks.", "answer": "ANSWER: yes"}, "", "YES", "regex"),
    ({"sentence": "Two blocks, stacked. ANSWER: YES", "answer": "maybe"}, "", "YES", "regex"),
    (None, "Four blocks on the mat.\nANSWER: NO", "NO", "regex"),
    ({"sentence": "I can't tell.", "answer": "UNSURE"}, "", None, "none"),
    ({"sentence": "Yes and no.", "answer": "YES NO"}, "", None, "none"),
    (None, "", None, "none"),
    ("not a dict", "no answer line here", None, "none"),
])
def test_read_answer(main: ModuleType, data, text: str, answer, how: str) -> None:
    reading = main.read_answer(data, text)
    assert reading.answer == answer
    assert reading.how == how


def test_the_sentence_is_one_line_and_kept_short(main: ModuleType) -> None:
    reading = main.read_answer({"sentence": "A  very\nlong " * 200, "answer": "YES"})
    assert "\n" not in reading.sentence and "  " not in reading.sentence
    assert len(reading.sentence) <= main.MAX_SENTENCE_CHARS


def test_rua_answer_regex_is_kept(main: ModuleType) -> None:
    assert main.ANSWER.pattern == r"ANSWER:\s*(YES|NO)\b"


def test_the_schema_asks_for_a_sentence_and_an_answer(main: ModuleType) -> None:
    from monorobot.sdk.models import fits_schema

    schema = main.ANSWER_SCHEMA
    assert schema["required"] == ["sentence", "answer"] and schema["additionalProperties"] is False
    assert fits_schema(schema, {"sentence": "Two blocks.", "answer": "YES"})
    assert not fits_schema(schema, {"sentence": "Two blocks."})
    assert not fits_schema(schema, {"sentence": "x", "answer": "YES", "x": 1})


def test_the_prompt_is_marked_as_adapted(main: ModuleType) -> None:
    source = (APP_DIR / "main.py").read_text()
    assert "# Adapted from Hebbian RUA inspect_blocks.py@bda5b94, MIT; modified." in source
    prompt = main.SYSTEM_PROMPT.format(area="the green mat", count=6)
    assert "the green mat" in prompt and "6 pictures" in prompt
    assert "exactly YES or NO" in prompt
    assert "stacked" in prompt


@pytest.mark.parametrize(("text", "question", "cut"), [
    ("  are two  blocks\nstacked? ", "are two blocks stacked?", False),
    ("x" * 400, "x" * 300, True),
    ("   ", "", False),
])
def test_clean_question(main: ModuleType, text: str, question: str, cut: bool) -> None:
    assert main.clean_question(text) == (question, cut)


@pytest.mark.parametrize("text", ["stop", "STOP", " halt! ", "wait."])
def test_typed_stop_words(main: ModuleType, text: str) -> None:
    assert main.is_typed_stop(text)
    assert not main.is_typed_stop("stop the blocks?")


def test_settings_defaults_and_wrong_values(main: ModuleType, tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    settings, notes = main.load_settings(path)
    assert settings == main.Settings() and notes == []
    path.write_text(json.dumps({"rehearse": True, "area": "  the  green mat ", "question_budget_usd": 0.1,
                                "run_budget_usd": 99, "colour": "red"}))
    settings, notes = main.load_settings(path)
    assert settings.rehearse is True and settings.area == "the green mat"
    assert settings.question_budget_usd == 0.1 and settings.run_budget_usd == 2.0
    assert len(notes) == 2
    path.write_text("{not json")
    settings, notes = main.load_settings(path)
    assert settings == main.Settings() and len(notes) == 1


def test_the_worst_question_fits_the_budget_only_with_the_fallback_price(main: ModuleType) -> None:
    """The verifiers' point: the SDK has no Opus price, so without the role's price every Opus call would be
    refused by a $0.25 budget. With it, Sonnet and then Opus, both at their worst, stay under $0.10."""
    from monorobot.sdk.models import ModelClient

    client = ModelClient(FAKE_KEY, base_url="http://127.0.0.1:9", roles=main.model_roles())
    try:
        text = "Question: " + "x" * 300 + main.SYSTEM_PROMPT.format(area=main.DEFAULT_AREA, count=6)
        sonnet = client.reservation(main.ROLE, main.SEER_MODEL, text, 6, main.MAX_TOKENS)
        opus = client.reservation(main.ROLE, main.FALLBACK_MODEL, text, 6, main.MAX_TOKENS)
        unpriced = client.reservation("seer", main.FALLBACK_MODEL, text, 6, main.MAX_TOKENS)
    finally:
        client.close()
    assert sonnet < 0.03 and opus < 0.06
    assert sonnet + opus < 0.10 < main.QUESTION_BUDGET_USD
    assert unpriced > main.QUESTION_BUDGET_USD


def test_the_role(main: ModuleType) -> None:
    role = main.model_roles()[main.ROLE]
    assert role.models == ("anthropic/claude-sonnet-5.5", "anthropic/claude-opus-5.5")
    assert role.price_per_m == (4.0, 20.0)
    assert main.MAX_TOKENS == 800 and main.MODEL_TIMEOUT_S == 60.0


def test_the_camera_check(main: ModuleType) -> None:
    rng = np.random.default_rng(1)
    wrist = [rng.integers(0, 256, (48, 64, 3), dtype=np.uint8) for _ in range(6)]
    assert main.most_changed_share([main.thumbnail(f) for f in wrist]) > main.CAMERA_MOVED_SHARE
    desk = rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)
    front = []
    for i in range(6):
        frame = desk.copy()
        frame[10:16, 5 + 6 * i:11 + 6 * i] = 255
        front.append(frame)
    assert main.most_changed_share([main.thumbnail(f) for f in front]) < main.CAMERA_MOVED_SHARE


def test_pictures_are_encoded_for_the_model(main: ModuleType) -> None:
    frame = np.random.default_rng(2).integers(0, 256, (480, 640, 3), dtype=np.uint8)
    data, ext = main.encode_picture(frame)
    if ext == "png":            # no OpenCV here: our own PNG, which the model client sends as it is
        assert data[:8] == b"\x89PNG\r\n\x1a\n"
    else:
        assert ext == "jpg" and data[:3] == b"\xff\xd8\xff"
    from monorobot.sdk.models import encode_image

    try:
        sent, media = encode_image(data)
    except ValueError:
        pytest.fail("the model client can't send the picture")
    assert media in ("image/png", "image/jpeg") and sent


def test_our_png_decodes_to_the_same_picture(main: ModuleType) -> None:
    import struct
    import zlib

    rgb = np.random.default_rng(3).integers(0, 256, (20, 30, 3), dtype=np.uint8)
    data = main.png_bytes(rgb)
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos, chunks = 8, {}
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos:pos + 4])
        kind, body = data[pos + 4:pos + 8], data[pos + 8:pos + 8 + length]
        (crc,) = struct.unpack(">I", data[pos + 8 + length:pos + 12 + length])
        assert crc == zlib.crc32(kind + body) & 0xFFFFFFFF
        chunks[kind] = body
        pos += 12 + length
    width, height, depth, colour = struct.unpack(">IIBB", chunks[b"IHDR"][:10])
    assert (width, height, depth, colour) == (30, 20, 8, 2)
    raw = zlib.decompress(chunks[b"IDAT"])
    rows = [raw[r * (1 + 90) + 1:(r + 1) * (1 + 90)] for r in range(20)]
    assert np.array_equal(np.frombuffer(b"".join(rows), dtype=np.uint8).reshape(20, 30, 3), rgb)
