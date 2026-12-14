"""Test set-up and doubles for Ask the Arm.

``main.py`` is loaded by path, listed in ``sys.modules`` as ``monorobot start`` lists it. Every test runs
with HOME, MONOROBOT_HOME and the app's data folder in its own temp folder, the sim-only interlock on and
no real key in the environment. No real camera, microphone, robot or model is ever used: pictures are
drawn, the arm is ``FakeArm`` (it records every target) or the SDK's simulated SO-101 follower, and the
model is the SDK's stand-in OpenRouter on 127.0.0.1 (``monorobot.sdk.testing.openrouter.StandIn``) with a
made-up key.

Run with the engine's Python, from the app folder: ``"$MR/.venv/bin/python" -m pytest tests -q``.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import math
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

APP_DIR = Path(__file__).resolve().parents[1]
APP_CLASS = "AskTheArm"
SO101 = "hf_so101_follower"
SIM = "sim_so101_follower"

REST_DEG: tuple[float, ...] = (0.0, -98.0, 94.0, -94.0, 0.0)     # the follower's folded rest pose
MAX_STEP_DEG = 3.0
EPS = 1e-6
SIM_SPEEDUP = 4.0
SINGLE_GOAL = "single goal"
CUT_GOAL = "was cut to"
TOKEN_VARS = ("MONOROBOT_GITHUB_TOKEN", "MONOROBOT_SIGNING_KEY", "GH_TOKEN", "GITHUB_TOKEN", "HF_TOKEN",
              "OPENROUTER_API_KEY", "MONOROBOT_API_KEYS", "MONOROBOT_RUN_INPUT", "MONOROBOT_MODELS_URL",
              "MONOROBOT_TEST_SEAMS", "MONOROBOT_SERVE_REPORT")
SIM_ONLY_SWITCHES = {"MONOROBOT_SIM_ONLY": "1", "MONOROBOT_USB_WATCH": "0", "MONOROBOT_FAKE_CAMERAS": "0"}
# A made-up key shaped like an OpenRouter key: tests check it never shows up in a log line or a request body.
FAKE_KEY = "sk-or-v1-" + "5e1f" * 16


def load_main() -> ModuleType:
    name = f"{APP_DIR.name.replace('-', '_')}_main"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, APP_DIR / "main.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "slow: runs the app under the SDK's own run() on the simulated follower")


@pytest.fixture(scope="session")
def main() -> ModuleType:
    pytest.importorskip("monorobot.sdk.motion")
    pytest.importorskip("monorobot.sdk.kinematics.so101")
    return load_main()


@pytest.fixture(autouse=True)
def _sandbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """HOME, MONOROBOT_HOME and MONOROBOT_APP_DATA inside the test's temp folder, checked before the test runs."""
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    data = tmp_path / "app-data"
    data.mkdir(exist_ok=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("MONOROBOT_HOME", str(tmp_path / "monorobot-home"))
    monkeypatch.setenv("MONOROBOT_APP_DATA", str(data))
    for name in ("HOME", "MONOROBOT_HOME", "MONOROBOT_APP_DATA"):
        assert Path(os.environ[name]).resolve().is_relative_to(tmp_path.resolve()), f"{name} is outside the temp folder"
    assert Path.home().resolve().is_relative_to(tmp_path.resolve())
    for name in TOKEN_VARS:
        monkeypatch.delenv(name, raising=False)
    for name, value in SIM_ONLY_SWITCHES.items():
        monkeypatch.setenv(name, value)
    return data


@pytest.fixture
def data_dir(_sandbox: Path) -> Path:
    return _sandbox


@pytest.fixture
def fake_key(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> str:
    """The made-up key the way serve hands one over: the slot named in MONOROBOT_API_KEYS, the value in its variable."""
    monkeypatch.setenv("MONOROBOT_API_KEYS", json.dumps({"model": {"provider": "openrouter",
                                                                   "env": "OPENROUTER_API_KEY"}}))
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    caplog.set_level(logging.INFO)
    return FAKE_KEY


def write_settings(data_dir: Path, **values: Any) -> None:
    (data_dir / "settings.json").write_text(json.dumps(values))


# --------------------------------------------------------------------------- doubles


class FakeArm:
    """An SO-101 follower double: keeps a joint state and records every commanded target, in order.

    ``targets`` holds ``(method, joints_deg, gripper, label)``; ``label()`` names the app's motion at each
    command. ``latch()`` makes every later command raise ``StoppedByUser``, as a Stop does.
    """

    def __init__(self, start_deg: tuple[float, ...] | list[float] = REST_DEG, gripper: float = 0.0, *,
                 devices: dict[str, Any] | None = None) -> None:
        self.start_deg = [float(v) for v in start_deg]
        self.joints_deg = list(self.start_deg)
        self.start_gripper = float(gripper)
        self.gripper = float(gripper)
        self.devices: dict[str, Any] = dict(devices or {})
        self.targets: list[tuple[str, list[float], float | None, str]] = []
        self.label: Callable[[], str] = lambda: ""
        self.latched = False

    def latch(self) -> None:
        self.latched = True

    def get_joint_positions(self) -> list[float]:
        return [math.radians(v) for v in self.joints_deg]

    def gripper_get_width(self) -> float:
        return self.gripper

    def send_teleop_action(self, arm_joints_rad: list[float], gripper_width: float) -> bool:
        if self.latched:
            from monorobot.hal.rpc_protocol import StoppedByUser

            raise StoppedByUser("[SO101FollowerAdapter.send_teleop_action] not run: stopped by the user",
                                call="SO101FollowerAdapter.send_teleop_action")
        assert len(arm_joints_rad) == 5, arm_joints_rad
        assert all(math.isfinite(v) for v in arm_joints_rad)
        assert 0.0 <= gripper_width <= 1.0, gripper_width
        self._record("send_teleop_action", [math.degrees(v) for v in arm_joints_rad], float(gripper_width))
        return True

    def move_joints(self, joints: list[float], speed: float = 0.5, **kwargs: Any) -> bool:
        self._record("move_joints", [math.degrees(v) for v in joints], None)
        return True

    def move_to_pose(self, *args: Any, **kwargs: Any) -> bool:
        raise AssertionError("the app must never call move_to_pose")

    def gripper_close(self, *args: Any, **kwargs: Any) -> bool:
        raise AssertionError("the app must never grip")

    def _record(self, method: str, joints_deg: list[float], gripper: float | None) -> None:
        self.targets.append((method, joints_deg, gripper, self.label()))
        self.joints_deg = list(joints_deg)
        if gripper is not None:
            self.gripper = gripper

    def labels(self) -> list[str]:
        return [label for *_, label in self.targets]

    def during(self, label: str) -> list[list[float]]:
        return [joints for _m, joints, _g, lab in self.targets if lab == label]


def wrist_scene(arm: FakeArm) -> Callable[[int], np.ndarray]:
    """What a camera on the wrist sees: a picture that depends on where the arm is (noise seeded by the pose)."""

    def scene(_n: int) -> np.ndarray:
        seed = int(sum(round(v) * (i + 1) * 7919 for i, v in enumerate(arm.joints_deg))) % (2 ** 32)
        rng = np.random.default_rng(seed)
        return rng.integers(0, 256, size=(48, 64, 3), dtype=np.uint8)

    return scene


def front_scene(arm: FakeArm) -> Callable[[int], np.ndarray]:
    """What a camera on a stand sees: the same desk every time, with the arm a small patch that moves."""
    desk = np.random.default_rng(7).integers(0, 256, size=(48, 64, 3), dtype=np.uint8)

    def scene(_n: int) -> np.ndarray:
        frame = desk.copy()
        col = int(20 + arm.joints_deg[0] / 2)
        row = int(10 + (arm.joints_deg[2] % 20))
        frame[row:row + 6, col:col + 6] = 255
        return frame

    return scene


class FakeCamera:
    """A camera in its own process: ``latest_frame()`` gives ``(frame, seq)``, a new frame per read."""

    def __init__(self, scene: Callable[[int], np.ndarray], *, blank: bool = False) -> None:
        self.scene = scene
        self.reads = 0
        self.blank = blank

    def is_connected(self) -> bool:
        return True

    def latest_frame(self) -> tuple[np.ndarray | None, int]:
        if self.blank:
            return None, 0
        self.reads += 1
        return self.scene(self.reads), self.reads


class FakeInbox:
    def __init__(self) -> None:
        self.waiting: list[Any] = []

    def say(self, text: str) -> None:
        self.waiting.append(SimpleNamespace(text=text, kind="text"))

    def poll(self) -> list[Any]:
        out, self.waiting = self.waiting, []
        return out


# --------------------------------------------------------------------------- the app on a fake arm


class Rig:
    """The app on a ``FakeArm`` with a camera, an inbox and (optionally) the stand-in model, stepped tick by tick.

    A tick waits in real time for a model call in flight (unless ``hold``), so a run takes no robot time while
    the stand-in answers over HTTP as OpenRouter would.
    """

    def __init__(self, main: ModuleType, *, robot_type: str = SO101, camera: str | None = "wrist",
                 standin: Any = None, start: tuple[float, ...] = REST_DEG) -> None:
        from monorobot.sdk.app_config import AppConfig

        self.arm = FakeArm(start)
        self.camera: FakeCamera | None = None
        if camera == "wrist":
            self.camera = FakeCamera(wrist_scene(self.arm))
        elif camera == "front":
            self.camera = FakeCamera(front_scene(self.arm))
        elif camera == "blank":
            self.camera = FakeCamera(wrist_scene(self.arm), blank=True)
        if self.camera is not None:
            self.arm.devices["wrist"] = self.camera
        config = AppConfig.load(APP_DIR / "robot.yaml")
        config.robot.type = robot_type
        self.app = getattr(main, APP_CLASS)(config)
        self.app.robot = self.arm
        self.inbox = FakeInbox()
        self.app.make_inbox = lambda: self.inbox
        if standin is not None:
            self.app.models_url = standin.url
        self.arm.label = lambda: self.app._motion.label if getattr(self.app, "_motion", None) is not None else ""
        self.hold = False
        self.set_up = False

    def setup(self) -> None:
        self.app.setup()
        self.set_up = True

    def tick(self) -> None:
        if not self.set_up:
            self.setup()
        effect = getattr(self.app, "_effect", None)
        pending = getattr(effect, "pending", None)
        deadline = time.monotonic() + 15.0
        while pending is not None and not self.hold and not pending.done() and time.monotonic() < deadline:
            time.sleep(0.002)
        self.app.loop()
        self.app.tick += 1

    def run(self, until: Callable[[Rig], bool], *, limit: int = 20000) -> int:
        for n in range(limit):
            if self.set_up and until(self):
                return n
            self.tick()
        raise AssertionError(f"not done after {limit} ticks; outcomes {getattr(self.app, 'outcomes', None)}")

    def idle(self) -> bool:
        return self.app.job is None and not self.app.queue

    def ask(self, text: str) -> str:
        """Types ``text`` once the app is idle, and runs until that question is over; its outcome."""
        self.run(lambda r: r.idle())
        before = len(self.app.outcomes)
        self.inbox.say(text)
        self.run(lambda r: len(r.app.outcomes) > before and r.idle())
        return self.app.outcomes[-1]

    def close(self) -> None:
        if self.set_up:
            self.app.on_shutdown()


# --------------------------------------------------------------------------- the motion rules


def urdf_limits_deg() -> list[tuple[float, float]]:
    from monorobot.sdk.kinematics.so101 import JOINTS, urdf_path

    limits: dict[str, tuple[float, float]] = {}
    for joint in ET.parse(urdf_path()).getroot().iter("joint"):
        limit = joint.find("limit")
        if joint.get("name") in JOINTS and limit is not None:
            limits[joint.get("name", "")] = (math.degrees(float(limit.get("lower", "0"))),
                                             math.degrees(float(limit.get("upper", "0"))))
    return [limits[name] for name in JOINTS]


def _outside_by(joints: list[float], limits: list[tuple[float, float]]) -> list[float]:
    return [max(lo - v, v - hi, 0.0) for v, (lo, hi) in zip(joints, limits, strict=True)]


def assert_motion_ok(arm: FakeArm, rate_hz: float, *, deg_per_s: float = 34.0) -> None:
    """Every target the app sent to the fake arm follows the rules:

    - no joint more than ``deg_per_s / rate_hz`` from the last target (the first from where the arm started),
      and never more than 3 degrees;
    - inside the SDK's SO-101 envelope (or, in a glide that starts outside it, never further out), inside the
      URDF limits, and through the SDK's own safety check;
    - never ``move_joints`` on an SO-101; the gripper at 0.1 once it got there, and never faster than 0 to 1
      in a second.
    """
    from monorobot.hal.adapters.hf_so101.follower import SO101FollowerAdapter
    from monorobot.hal.safety import SafetyMonitor
    from monorobot.sdk.motion import envelope_for

    assert arm.targets, "the app commanded nothing"
    assert {m for m, *_ in arm.targets} == {"send_teleop_action"}, "only send_teleop_action on an SO-101"
    envelope = list(envelope_for(SO101).values())
    urdf = urdf_limits_deg()
    monitor = SafetyMonitor.for_adapter(SO101FollowerAdapter)
    step = min(MAX_STEP_DEG, deg_per_s / rate_hz)
    prev, prev_gripper = arm.start_deg, arm.start_gripper
    for i, (_method, joints, gripper, label) in enumerate(arm.targets):
        for a, b in zip(prev, joints, strict=True):
            assert abs(b - a) <= step + EPS, f"target {i} ({label}): a joint moves {abs(b - a):.3f} degrees in a tick"
        out, prev_out = _outside_by(joints, envelope), _outside_by(prev, envelope)
        if any(o > EPS for o in out):
            assert all(o <= p + EPS for o, p in zip(out, prev_out, strict=True)), \
                f"target {i} ({label}): further outside the envelope"
        assert not any(o > EPS for o in _outside_by(joints, urdf)), f"target {i} ({label}): outside the URDF limits"
        monitor.validate_call("move_joints", [[math.radians(v) for v in joints]], {})
        assert gripper is not None and 0.0 <= gripper <= 0.1 + EPS, f"target {i}: the gripper at {gripper}"
        assert abs(gripper - prev_gripper) <= 1.0 / rate_hz + EPS, f"target {i}: the gripper snaps"
        prev, prev_gripper = joints, gripper


# --------------------------------------------------------------------------- the simulated follower under run()


class _Records(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def run_under_sdk(main: ModuleType, tmp_path: Path, *, until: Callable[[Any], bool],
                  timeout_s: float = 120.0) -> tuple[Any, int, dict[str, Any]]:
    """Run the app with the SDK's own ``run()`` on the simulated follower, in this process (its clock
    ``SIM_SPEEDUP`` times real time); ``until(app)``, checked from another thread, ends the run with ``finish()``.
    Returns ``(app, exit code, the simulated arm's state)``. Fails on a "single goal" or "was cut to" warning."""
    pytest.importorskip("monorobot.hal.adapters.sim_so101")
    from monorobot.sdk.app_config import AppConfig

    config = AppConfig.load(APP_DIR / "robot.yaml")
    config.robot.type = SIM
    config.robot.isolate = False
    config.robot.kwargs = {"robot_id": "sim-follower-1", "state_dir": str(tmp_path / "sim"), "time_scale": SIM_SPEEDUP}
    config.devices = []
    app = getattr(main, APP_CLASS)(config)
    done, timed_out = threading.Event(), threading.Event()

    def watch() -> None:
        deadline = time.monotonic() + timeout_s
        while not done.wait(0.02):
            if time.monotonic() > deadline:
                timed_out.set()
                app.finish()
                return
            try:
                if until(app):
                    app.finish()
                    return
            except AttributeError:      # setup() hasn't run yet
                pass

    records = _Records()
    sim_log = logging.getLogger("monorobot.hal.adapters.sim_so101")
    sim_log.addHandler(records)
    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        code = app.run()
    finally:
        done.set()
        watcher.join(timeout=1.0)
        sim_log.removeHandler(records)
    assert not timed_out.is_set(), f"the run took over {timeout_s} s"
    jumps = [m for m in records.messages if SINGLE_GOAL in m or CUT_GOAL in m]
    assert not jumps, jumps
    assert app.robot.big_goals == 0 and getattr(app.robot, "cut_goals", 0) == 0
    state = json.loads((tmp_path / "sim" / "sim-follower-1.json").read_text())
    return app, code, state


# --------------------------------------------------------------------------- build


def built_package(tmp_path: Path) -> tuple[dict[str, Any], list[str]]:
    """``monorobot build`` on a copy of the app folder, in a sandbox home with no tokens; the manifest and names."""
    copy = tmp_path / "build" / APP_DIR.name
    shutil.copytree(APP_DIR, copy, ignore=shutil.ignore_patterns(".git", "dist", "__pycache__", ".pytest_cache",
                                                                  ".ruff_cache", ".venv"))
    home = tmp_path / "build-home"
    (home / "gh").mkdir(parents=True)
    env = {k: v for k, v in os.environ.items() if k not in TOKEN_VARS}
    env.update({"HOME": str(home), "MONOROBOT_HOME": str(home / ".monorobot"), "GH_CONFIG_DIR": str(home / "gh")})
    env.update(SIM_ONLY_SWITCHES)
    out = tmp_path / "build" / "out"
    proc = subprocess.run([sys.executable, "-m", "monorobot", "build", str(copy), "--out-dir", str(out)],
                          cwd=copy, env=env, capture_output=True, text=True, timeout=180, check=False)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    packages = list(out.glob("*.mrbot"))
    assert len(packages) == 1, packages
    with tarfile.open(packages[0], "r:gz") as tar:
        names = tar.getnames()
        member = tar.extractfile("manifest.json")
        assert member is not None
        manifest = json.loads(member.read())
    return manifest, names
