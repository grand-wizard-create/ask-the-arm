"""Whole questions on a recording fake arm with drawn pictures, against the SDK's stand-in OpenRouter on 127.0.0.1:
the tour, one model call with six pictures, the gesture, the saved files, the fallback, the budget, Stop during
the model call, a typed stop, and the camera checks. No network, no real key, no camera."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

pytest.importorskip("monorobot.sdk.testing.openrouter")

from conftest import FAKE_KEY, Rig, assert_motion_ok, write_settings  # noqa: E402
from monorobot.sdk.testing.openrouter import Reply, StandIn  # noqa: E402

CHAT = "/api/v1/chat/completions"
SONNET, OPUS = "anthropic/claude-sonnet-5.5", "anthropic/claude-opus-5.5"


def answering(answer: str, sentence: str = "Two blocks, the red one on the blue one.") -> Any:
    def policy(call: Any) -> Reply | None:
        if call.path == CHAT:
            return Reply.json({"sentence": sentence, "answer": answer}, model=call.model, cost=0.004)
        return None

    return policy


@pytest.fixture
def standin(fake_key: str) -> Iterator[StandIn]:
    server = StandIn(key=fake_key, policy=answering("YES"))
    try:
        yield server
    finally:
        server.close()


@pytest.fixture
def rig(main: ModuleType, standin: StandIn) -> Iterator[Rig]:
    r = Rig(main, standin=standin)
    try:
        yield r
    finally:
        r.close()


def _images(body: dict[str, Any]) -> int:
    return sum(1 for m in body.get("messages") or [] if isinstance(m.get("content"), list)
               for p in m["content"] if isinstance(p, dict) and p.get("type") == "image_url")


def _texts(body: dict[str, Any]) -> str:
    out = []
    for m in body.get("messages") or []:
        content = m.get("content")
        out += [content] if isinstance(content, str) else [p.get("text", "") for p in content or []
                                                           if isinstance(p, dict)]
    return "\n".join(out)


def _gesture_moves(arm: Any, label: str, present: tuple[float, ...]) -> np.ndarray:
    return np.array(arm.during(label)) - np.array(present)


def test_a_yes_question_nods(main: ModuleType, rig: Rig, standin: StandIn, data_dir: Path,
                             caplog: pytest.LogCaptureFixture) -> None:
    assert rig.ask("are two blocks stacked?") == "yes"
    paths = [c.path for c in standin.calls]
    assert paths == ["/api/v1/key", CHAT]                        # the key checked once at start, then one call
    call = standin.calls[1]
    assert call.model == SONNET and call.key_matched is True
    assert _images(call.body) == 6
    assert call.body["max_tokens"] == 800
    assert call.body["response_format"]["json_schema"]["schema"]["required"] == ["sentence", "answer"]
    assert "Question: are two blocks stacked?" in _texts(call.body)
    assert "exactly YES or NO" in _texts(call.body)
    assert call.headers.get("x-title") == "ask-the-arm"
    assert FAKE_KEY not in json.dumps(call.body) and FAKE_KEY not in caplog.text

    labels = rig.arm.labels()
    order = [label for i, label in enumerate(labels) if i == 0 or labels[i - 1] != label]
    assert order == ["high-left", "high-centre", "high-right", "low-right", "low-centre", "low-left",
                     "present", "nod", "back to rest"]
    moves = _gesture_moves(rig.arm, "nod", main.PRESENT_DEG)
    assert np.allclose(moves[:, [0, 1, 2, 4]], 0.0)              # only the wrist bends
    assert moves[:, 3].max() == pytest.approx(17.0) and moves[:, 3].min() == pytest.approx(-17.0)
    assert "shake" not in labels
    assert rig.arm.joints_deg == pytest.approx(rig.app.rest_deg)  # back to rest
    assert_motion_ok(rig.arm, 30.0)

    folders = list((data_dir / "runs").iterdir())
    assert len(folders) == 1
    files = sorted(p.name for p in folders[0].iterdir())
    assert files[:6] == [f"0{i}-{v.name}.{files[0].rsplit('.', 1)[1]}" for i, v in enumerate(main.VIEWS, start=1)]
    assert set(files[6:]) == {"question.txt", "answer.json"}
    assert (folders[0] / "question.txt").read_text() == "are two blocks stacked?\n"
    record = json.loads((folders[0] / "answer.json").read_text())
    assert record["answer"] == "YES" and record["read_by"] == "schema" and record["model"] == SONNET
    assert record["sentence"] == "Two blocks, the red one on the blue one."
    assert len(record["pictures"]) == 6 and record["cost_usd"] == pytest.approx(0.004)


def test_a_no_question_shakes(main: ModuleType, rig: Rig, standin: StandIn) -> None:
    standin.policy = answering("NO", "Three blocks, none stacked.")
    assert rig.ask("are two blocks stacked?") == "no"
    labels = rig.arm.labels()
    assert "shake" in labels and "nod" not in labels
    moves = _gesture_moves(rig.arm, "shake", main.PRESENT_DEG)
    assert np.allclose(moves[:, 1:], 0.0)                         # only the base turns
    assert moves[:, 0].max() == pytest.approx(20.0) and moves[:, 0].min() == pytest.approx(-20.0)
    assert_motion_ok(rig.arm, 30.0)


def test_the_answer_line_is_the_fallback_parse(main: ModuleType, rig: Rig, standin: StandIn, data_dir: Path) -> None:
    standin.policy = answering("ANSWER: NO", "One block.")
    assert rig.ask("are two blocks stacked?") == "no"
    record = json.loads(next((data_dir / "runs").iterdir()).joinpath("answer.json").read_text())
    assert record["read_by"] == "regex"


def test_no_clear_answer_means_no_gesture(main: ModuleType, rig: Rig, standin: StandIn) -> None:
    standin.policy = answering("maybe", "I can't see the blocks well.")
    assert rig.ask("are two blocks stacked?") == "no clear answer"
    assert not {"present", "nod", "shake"} & set(rig.arm.labels())
    assert rig.arm.joints_deg == pytest.approx(rig.app.rest_deg)
    assert_motion_ok(rig.arm, 30.0)


def test_opus_answers_when_sonnet_is_down(main: ModuleType, rig: Rig, standin: StandIn, data_dir: Path) -> None:
    yes = answering("YES")
    standin.policy = lambda call: Reply.error(503, "down") if call.model == SONNET else yes(call)
    assert rig.ask("is there a red block?") == "yes"
    chats = standin.calls_to(CHAT)
    assert [c.model for c in chats] == [SONNET, OPUS]
    assert _images(chats[1].body) == 6
    record = json.loads(next((data_dir / "runs").iterdir()).joinpath("answer.json").read_text())
    assert record["model"] == OPUS


def test_both_models_down_means_no_gesture(main: ModuleType, rig: Rig, standin: StandIn, data_dir: Path) -> None:
    standin.policy = lambda call: Reply.error(503, "down") if call.path == CHAT else None
    assert rig.ask("is there a red block?") == "model error: unavailable"
    assert [c.model for c in standin.calls_to(CHAT)] == [SONNET, OPUS]
    assert not {"present", "nod", "shake"} & set(rig.arm.labels())
    assert rig.arm.joints_deg == pytest.approx(rig.app.rest_deg)
    record = json.loads(next((data_dir / "runs").iterdir()).joinpath("answer.json").read_text())
    assert record["outcome"] == "model error: unavailable"


def test_a_question_over_its_budget_is_not_sent(main: ModuleType, standin: StandIn, data_dir: Path,
                                                caplog: pytest.LogCaptureFixture) -> None:
    write_settings(data_dir, question_budget_usd=0.01)       # under one call's worst cost with six pictures
    r = Rig(main, standin=standin)
    try:
        assert r.ask("are two blocks stacked?") == "model error: budget"
    finally:
        r.close()
    assert standin.calls_to(CHAT) == []                       # refused before it was sent; no fallback
    assert not {"present", "nod", "shake"} & set(r.arm.labels())
    assert r.arm.joints_deg == pytest.approx(r.app.rest_deg)
    assert "budget" in caplog.text
    record = json.loads(next((data_dir / "runs").iterdir()).joinpath("answer.json").read_text())
    assert record["outcome"] == "model error: budget" and record["answer"] is None


def test_the_run_budget_stops_new_questions(main: ModuleType, standin: StandIn, data_dir: Path) -> None:
    write_settings(data_dir, run_budget_usd=0.25)
    r = Rig(main, standin=standin)
    try:
        assert r.ask("are two blocks stacked?") == "yes"
        sent = len(r.arm.targets)
        assert r.ask("and now?") == "run budget spent"
    finally:
        r.close()
    assert len(standin.calls_to(CHAT)) == 1
    assert len(r.arm.targets) == sent                         # nothing moved for the refused question


def _until_thinking(r: Rig, standin: StandIn) -> None:
    """Set up (the key check answered at once), then a question whose model call answers only after 30 s."""
    r.setup()
    standin.script.append(Reply.json({"sentence": "late", "answer": "YES"}, delay_s=30.0))
    r.hold = True
    r.inbox.say("are two blocks stacked?")
    r.run(lambda rig: type(rig.app._effect).__name__ == "Think")


def test_stop_during_the_model_call(main: ModuleType, standin: StandIn) -> None:
    r = Rig(main, standin=standin)
    _until_thinking(r, standin)
    pending = r.app._effect.pending
    time.sleep(0.2)
    assert not pending.done()
    sent = len(r.arm.targets)

    r.app.finish()                                            # what Stop, Ctrl+C or the run ending sets
    started = time.monotonic()
    r.app.loop()
    assert time.monotonic() - started < 0.5                   # the loop doesn't wait for the call
    assert r.app._halted and pending.done()
    with pytest.raises(Exception, match="cancelled"):
        pending.result(0)
    for _ in range(30):
        r.app.loop()
        r.app.tick += 1
    assert len(r.arm.targets) == sent                         # nothing more is sent
    r.app.on_shutdown()
    assert r.app.models._closed
    assert len(standin.calls_to(CHAT)) == 1
    assert r.app.outcomes == ["stopped"]


def test_a_stop_latched_by_the_sdk_ends_the_app(main: ModuleType, standin: StandIn) -> None:
    from monorobot.hal.rpc_protocol import StoppedByUser

    r = Rig(main, standin=standin)
    try:
        r.inbox.say("are two blocks stacked?")
        r.run(lambda rig: len(rig.arm.targets) > 10)
        r.arm.latch()
        with pytest.raises(StoppedByUser):
            r.tick()
    finally:
        r.close()


def test_a_typed_stop_during_the_model_call(main: ModuleType, standin: StandIn) -> None:
    r = Rig(main, standin=standin)
    try:
        _until_thinking(r, standin)
        pending = r.app._effect.pending
        r.inbox.say("stop")
        r.hold = False
        r.run(lambda rig: rig.idle())
        assert pending.done()
        assert r.app.outcomes == ["stopped", "back to rest"]
        assert not {"present", "nod", "shake"} & set(r.arm.labels())
        assert r.arm.joints_deg == pytest.approx(r.app.rest_deg)
        assert_motion_ok(r.arm, 30.0)
    finally:
        r.close()


def test_a_camera_not_on_the_wrist_is_caught_before_any_model_call(main: ModuleType, standin: StandIn,
                                                                     caplog: pytest.LogCaptureFixture) -> None:
    r = Rig(main, standin=standin, camera="front")
    try:
        assert r.ask("are two blocks stacked?") == "not the wrist camera"
    finally:
        r.close()
    assert standin.calls_to(CHAT) == []
    assert "Pick the wrist camera" in caplog.text
    assert r.arm.joints_deg == pytest.approx(r.app.rest_deg)


def test_a_camera_that_sends_nothing(main: ModuleType, standin: StandIn) -> None:
    r = Rig(main, standin=standin, camera="blank")
    try:
        assert r.ask("are two blocks stacked?") == "no picture"
    finally:
        r.close()
    assert standin.calls_to(CHAT) == []
    assert "high-centre" not in r.arm.labels()                # it stops at the first view
    assert r.arm.joints_deg == pytest.approx(r.app.rest_deg)


class _StallsAt:
    """The wrist camera that sends nothing once the arm is at ``pose`` (and says why)."""

    def __init__(self, arm: Any, pose: tuple[float, ...]) -> None:
        from conftest import FakeCamera, wrist_scene

        self.arm, self.pose = arm, pose
        self.inner = FakeCamera(wrist_scene(arm))

    def is_connected(self) -> bool:
        return True

    def latest_frame(self) -> tuple[np.ndarray | None, int]:
        if np.allclose(self.arm.joints_deg, self.pose, atol=0.5):
            raise OSError("camera unplugged")
        return self.inner.latest_frame()


def test_a_camera_that_stalls_at_a_middle_view_goes_back_to_rest(main: ModuleType, standin: StandIn,
                                                                  caplog: pytest.LogCaptureFixture,
                                                                  data_dir: Path) -> None:
    r = Rig(main, standin=standin)
    low_centre = next(v for v in main.VIEWS if v.name == "low-centre")
    r.arm.devices["wrist"] = _StallsAt(r.arm, low_centre.joints_deg)
    try:
        assert r.ask("are two blocks stacked?") == "no picture"
    finally:
        r.close()
    assert standin.calls_to(CHAT) == []
    labels = r.arm.labels()
    assert "low-centre" in labels and "low-left" not in labels and labels[-1] == "back to rest"
    assert r.arm.joints_deg == pytest.approx(r.app.rest_deg)
    assert "camera unplugged" in caplog.text
    record = json.loads(next((data_dir / "runs").iterdir()).joinpath("answer.json").read_text())
    assert record["view"] == "low-centre" and record["camera_error"] == "camera unplugged"
    assert_motion_ok(r.arm, 30.0)


def test_a_way_back_to_rest_that_crosses_the_blocks_is_never_sent(main: ModuleType, standin: StandIn,
                                                                  caplog: pytest.LogCaptureFixture) -> None:
    """Belt and braces: had the start check let such a rest through, the way back from a middle view is checked
    again before it is sent, and refused, so the arm stays at the view."""
    from monorobot.sdk.motion import clip_to_envelope, envelope_for

    r = Rig(main, standin=standin)
    low_centre = next(v for v in main.VIEWS if v.name == "low-centre")
    r.arm.devices["wrist"] = _StallsAt(r.arm, low_centre.joints_deg)
    try:
        r.setup()
        r.app.rest_deg = clip_to_envelope((9.0, -32.0, 16.0, -28.0, 0.0), envelope_for(main.SO101))
        assert r.ask("are two blocks stacked?") == "refused"
    finally:
        r.close()
    assert "back to rest" not in r.arm.labels()
    assert r.arm.joints_deg == pytest.approx(low_centre.joints_deg)
    assert "block area" in caplog.text


def test_a_start_whose_way_back_crosses_the_blocks_moves_nothing(main: ModuleType, standin: StandIn) -> None:
    r = Rig(main, standin=standin, start=(9.0, -32.0, 16.0, -28.0, 0.0))
    with pytest.raises(RuntimeError, match="low-centre.*Fold the arm"):
        r.setup()
    assert r.arm.targets == []


def test_a_question_while_busy_waits_and_only_the_newest(main: ModuleType, rig: Rig, standin: StandIn) -> None:
    rig.inbox.say("first?")
    rig.run(lambda r: r.app.job is not None)
    rig.inbox.say("second?")
    rig.inbox.say("third?")
    rig.run(lambda r: len(r.app.outcomes) == 2 and r.idle())
    asked = [c.body["messages"][-1]["content"][0]["text"] for c in standin.calls_to(CHAT)]
    assert asked == ["Question: first?", "Question: third?"]


# --------------------------------------------------------------------------- refusing to start


def test_the_real_arm_needs_its_wrist_camera(main: ModuleType, standin: StandIn) -> None:
    r = Rig(main, standin=standin, camera=None)
    with pytest.raises(RuntimeError, match="wrist camera"):
        r.setup()
    assert standin.calls == []


def test_the_real_arm_needs_a_key(main: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MONOROBOT_API_KEYS", json.dumps({"model": {"provider": "openrouter",
                                                                   "env": "OPENROUTER_API_KEY"}}))
    r = Rig(main)
    with pytest.raises(RuntimeError, match="needs an OpenRouter key"):
        r.setup()


def test_a_refused_key_stops_the_start(main: ModuleType, standin: StandIn) -> None:
    standin.script.append(Reply.error(401, "No auth credentials found"))
    r = Rig(main, standin=standin)
    with pytest.raises(RuntimeError, match="OpenRouter refused the key"):
        r.setup()


def test_another_robot_is_refused(main: ModuleType) -> None:
    r = Rig(main, robot_type="lynxmotion_al5d")
    with pytest.raises(RuntimeError, match="SO-101"):
        r.setup()


def test_a_start_inside_the_block_space_moves_nothing(main: ModuleType, standin: StandIn) -> None:
    r = Rig(main, standin=standin, start=(0.0, -30.0, 70.0, -20.0, 0.0))
    with pytest.raises(RuntimeError, match="Fold the arm"):
        r.setup()
    assert r.arm.targets == []


def test_the_key_never_reaches_the_log(main: ModuleType, rig: Rig, standin: StandIn,
                                       caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    rig.ask("are two blocks stacked?")
    assert FAKE_KEY not in caplog.text
    assert all(c.headers.get("authorization") == "(blanked)" for c in standin.calls)
