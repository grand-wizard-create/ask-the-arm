"""The rehearsal: on the simulated SO-101 follower (no camera), and with the rehearse setting on the real arm, a
question runs the tour and both gestures with no picture and no model call. Then a whole run on the SDK's own
simulated follower under the SDK's own ``run()``."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from conftest import SIM, Rig, assert_motion_ok, run_under_sdk, write_settings

ORDER = ["high-left", "high-centre", "high-right", "low-right", "low-centre", "low-left",
         "present", "nod", "shake", "back to rest"]   # the nod ends at the present pose, so the shake starts there


def _no_models(app) -> None:
    def refuse() -> None:
        raise AssertionError("a rehearsal must not make a model client")

    app.make_models = refuse


def _order(labels: list[str]) -> list[str]:
    return [label for i, label in enumerate(labels) if i == 0 or labels[i - 1] != label]


@pytest.mark.parametrize("camera", [None, "wrist"])
def test_the_simulated_arm_rehearses(main: ModuleType, data_dir: Path, camera: str | None,
                                     caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    r = Rig(main, robot_type=SIM, camera=camera)
    _no_models(r.app)
    try:
        assert r.ask("are two blocks stacked?") == "rehearsed"
    finally:
        r.close()
    assert r.app.rehearsal and r.app.models is None and r.app.frames is None
    if r.camera is not None:
        assert r.camera.reads == 0                    # a host webcam on the simulated arm is never read
    assert _order(r.arm.labels()) == ORDER
    assert "Rehearsal (the simulated arm has no camera)" in caplog.text
    assert "this is the nod, for YES" in caplog.text and "this is the shake, for NO" in caplog.text
    assert not (data_dir / "runs").exists()           # nothing to save
    assert r.arm.joints_deg == pytest.approx(r.app.rest_deg)
    assert_motion_ok(r.arm, 30.0)


def test_the_rehearse_setting_on_the_real_arm(main: ModuleType, data_dir: Path) -> None:
    write_settings(data_dir, rehearse=True)
    r = Rig(main, camera=None)                        # no camera and no key needed
    _no_models(r.app)
    try:
        assert r.ask("are two blocks stacked?") == "rehearsed"
    finally:
        r.close()
    assert _order(r.arm.labels()) == ORDER
    nod = np.array(r.arm.during("nod")) - np.array(main.PRESENT_DEG)
    shake = np.array(r.arm.during("shake")) - np.array(main.PRESENT_DEG)
    assert np.abs(nod[:, 3]).max() == pytest.approx(17.0) and np.allclose(nod[:, [0, 1, 2, 4]], 0.0)
    assert np.abs(shake[:, 0]).max() == pytest.approx(20.0) and np.allclose(shake[:, 1:], 0.0)
    assert_motion_ok(r.arm, 30.0)


def test_the_tour_takes_about_15_seconds(main: ModuleType) -> None:
    r = Rig(main, robot_type=SIM, camera=None)
    try:
        r.inbox.say("x")
        r.run(lambda rig: rig.arm.labels() and rig.arm.labels()[-1] == "present")
    finally:
        r.close()
    seconds = r.app.tick / r.app.rate_hz
    assert 12.0 <= seconds <= 18.0, seconds


@pytest.mark.slow
def test_a_rehearsal_on_the_simulated_follower_under_run(main: ModuleType, data_dir: Path, tmp_path: Path,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    run_input = data_dir / "run.input.jsonl"
    run_input.write_text(json.dumps({"seq": 1, "at": 1765670400000, "kind": "text",
                                     "text": "are two blocks stacked?"}) + "\n")
    run_input.chmod(0o600)
    monkeypatch.setenv("MONOROBOT_RUN_INPUT", str(run_input))
    app, code, state = run_under_sdk(main, tmp_path, until=lambda a: a.outcomes == ["rehearsed"] and a.job is None)
    assert code == 0
    assert app.outcomes == ["rehearsed"] and app.models is None
    assert state
    from monorobot.sdk.motion import envelope_for, inside_envelope

    assert app._at == pytest.approx(app.rest_deg)       # the last target sent was the rest pose
    assert inside_envelope(app.rest_deg, envelope_for("hf_so101_follower"))
