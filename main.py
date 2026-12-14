"""Ask the Arm: type a yes/no question about the blocks on your desk; the SO-101 looks, then nods or shakes.

For each question the arm visits six fixed viewpoints and takes one picture from its wrist camera at each:
high on its left, in the centre and on its right, then low and side-on from its right, the centre and its
left. One call to a vision model (Claude Sonnet via OpenRouter, Claude Opus if Sonnet fails) gets all six
pictures and the question, and answers with one sentence and YES or NO. The arm then moves to a pose that
faces you and nods (YES, the wrist bends 17 degrees each way, three times) or shakes its head (NO, the base
turns 20 degrees each way, three times), and goes back to where it rests.

The model chooses nothing about the motion: every pose is a constant of this app, checked by the SDK's
SO-101 planner and by this app's own block-area check before anything moves. Every move streams one small
step per tick at 34 degrees a second. The gripper stays nearly closed (0.1) and never grips.

On the simulated SO-101 follower, which has no camera, the app rehearses: the same tour and both gestures,
with no picture and no model call. The ``rehearse`` setting does the same on the real arm.

The loop never blocks: the model call runs on the model client's own worker and the loop polls it, so a
Stop lands on the next tick, even during the call.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import struct
import time
import zlib
from collections import deque
from collections.abc import Callable, Generator, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from monorobot.sdk.app import App

log = logging.getLogger("ask-the-arm")

APP_NAME = "ask-the-arm"
SO101 = "hf_so101_follower"
CAMERA = "wrist"
JOINTS: tuple[str, ...] = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
PAN, FLEX = 0, 3                    # the joints the gestures move: the base and the wrist's bend

# ---- motion

MOVE_DEG_S = 34.0                   # every move, the gestures included
GRIPPER = 0.1                       # nearly closed, the whole run; the app never grips
NOD_DEG = 17.0                      # YES: wrist_flex swings this far each way
SHAKE_DEG = 20.0                    # NO: shoulder_pan swings this far each way
GESTURE_CYCLES = 3
SETTLE_S = 0.8                      # at a viewpoint, wait this long after arriving before taking the picture
FRAME_WAIT_S = 3.0                  # then wait at most this long for a new picture
FRAME_EVERY_TICKS = 3               # the camera's newest frame is read 10 times a second at 30 Hz
MAX_FRAME_AGE_S = 1.0

# ---- where the arm may be (millimetres; x forward from the base's turning axis, z up from the table)

FLOOR_MM = 15.0                     # the SDK planner's own floor for the elbow, wrist, gripper base and tip
CAMERA_CLEARANCE_MM = 50.0          # extra, for the wrist camera's housing, which the planner does not check
AREA_NEAR_MM = 260.0                # the block area: 26 to 40 cm out from the base's turning axis,
AREA_FAR_MM = 400.0
AREA_HALF_WIDTH_MM = 120.0          # 24 cm wide
BLOCKS_TALL_MM = 80.0               # stacks at most 8 cm tall
KEEP_OUT_MARGIN_MM = 20.0           # the box no checked point of the arm may enter: the area plus this all
KEEP_OUT_TOP_MM = BLOCKS_TALL_MM + CAMERA_CLEARANCE_MM   # round, up to 13 cm above the table
PATH_STEP_DEG = 1.0

# ---- the poses (degrees, in JOINTS order), worked out from the SO-101 URDF the engine ships and not yet
# measured on a real arm. High views: the gripper's tip about 18 cm above the table and 18 cm out, pointing
# 45 degrees below level, so the camera looks at the middle of the area (36 cm out). Low views: the tip about
# 8 cm above the table and 23 cm out, pointing 16 degrees below level, across the area. Present: the tip about
# 17 cm up and 20 cm out, the gripper 30 degrees below level, facing you across the area.

VIEW_PAN_DEG = 25.0
HIGH_DEG = (-45.0, 10.0, 80.0)      # shoulder_lift, elbow_flex, wrist_flex
LOW_DEG = (-42.0, 84.0, -26.0)
PRESENT_DEG: tuple[float, ...] = (0.0, -61.0, 36.0, 55.0, 0.0)


@dataclass(frozen=True)
class View:
    name: str
    joints_deg: tuple[float, ...]
    low: bool


def _view(name: str, pan: float, arm: tuple[float, float, float], low: bool) -> View:
    return View(name, (pan, *arm, 0.0), low)


# A positive pan turns the arm to its own right. Left and right are the arm's, so your right and left as you
# face it. The low views go back from right to left, so the base never sweeps across twice.
VIEWS: tuple[View, ...] = (
    _view("high-left", -VIEW_PAN_DEG, HIGH_DEG, False),
    _view("high-centre", 0.0, HIGH_DEG, False),
    _view("high-right", VIEW_PAN_DEG, HIGH_DEG, False),
    _view("low-right", VIEW_PAN_DEG, LOW_DEG, True),
    _view("low-centre", 0.0, LOW_DEG, True),
    _view("low-left", -VIEW_PAN_DEG, LOW_DEG, True),
)

# ---- the model

ROLE = "ask_seer"
SEER_MODEL = "anthropic/claude-sonnet-5.5"
FALLBACK_MODEL = "anthropic/claude-opus-5.5"
# OpenRouter price of the fallback, USD per million tokens in and out. The SDK's price list has no Opus, and
# without a price the client reserves an unknown model's worst cost, over this app's budget for every call.
FALLBACK_PRICE_PER_M = (4.0, 20.0)
MAX_TOKENS = 800
MODEL_TIMEOUT_S = 60.0
QUESTION_BUDGET_USD = 0.25
RUN_BUDGET_USD = 2.00
MAX_QUESTION_CHARS = 300
MAX_SENTENCE_CHARS = 400
DEFAULT_AREA = "the area marked out for the blocks on the desk in front of the arm"

# The camera check: between the six pictures, at least this share of a small grey thumbnail must change by
# more than CHANGED_LEVEL (of 255) for one pair, or the camera is not on the wrist.
THUMB_W, THUMB_H = 32, 24
CHANGED_LEVEL = 24.0
CAMERA_MOVED_SHARE = 0.5
MAX_PICTURE_SIDE = 640              # a picture saved or sent without OpenCV (PNG) is at most this wide

STOP_WORDS = frozenset({"stop", "halt", "wait"})

# Adapted from Hebbian RUA inspect_blocks.py@bda5b94, MIT; modified.
# (The wording of the workspace rules, the stacking hint and the one-sentence answer come from RUA's Inspect
# Blocks prompt; the fixed viewpoints, the JSON answer and the rest are ours.)
SYSTEM_PROMPT = """You answer yes/no questions about blocks. The user has arranged blocks on the
workspace and asked a question about them. The workspace is {area}. Every question is only about objects
resting on the workspace: ignore everything else the pictures show, such as the desk beyond the workspace,
the floor, furniture, devices, cables and the robot itself. An object counts only if it rests on the
workspace.

You get {count} pictures from a camera on the robot's wrist, taken from fixed places, in this order: three
from about 18 cm above the table looking down at the workspace, from the robot's left, centre and right;
then three from about 8 cm above the table looking side-on across it, from the robot's right, centre and
left. From above, blocks stacked on each other look like a single block, so use the low side-on pictures to
judge heights and stacking before counting. You can't move the robot or ask for more pictures.

Answer with "sentence": one sentence stating how many blocks are on the workspace, where, and which are
stacked; and "answer": exactly YES or NO. If you are unsure, give your best guess and say so in the
sentence."""

ANSWER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "sentence": {"type": "string", "description": "One sentence: how many blocks, where, which are stacked."},
        "answer": {"type": "string", "description": "Exactly YES or NO."},
    },
    "required": ["sentence", "answer"],
    "additionalProperties": False,
}
# RUA's answer line, kept as the fallback parse when the answer field is not a bare YES or NO.
ANSWER = re.compile(r"ANSWER:\s*(YES|NO)\b", re.IGNORECASE)
BARE_ANSWER = re.compile(r"^\W*(YES|NO)\W*$", re.IGNORECASE)


# --------------------------------------------------------------------------- small helpers


def first_line(exc: BaseException) -> str:
    text = str(exc).strip()
    return text.splitlines()[0] if text else type(exc).__name__


def money(usd: float) -> str:
    return f"${usd:.2f}" if usd >= 0.01 or usd == 0 else f"${usd:.4f}"


def app_data_dir() -> Path:
    """The app's data folder: ``MONOROBOT_APP_DATA`` under Robot App Store, else ``data/`` (a terminal run)."""
    path = Path(os.environ.get("MONOROBOT_APP_DATA") or "data").expanduser()
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    return path


def real_type(robot_type: str) -> str | None:
    """``hf_so101_follower`` for the SO-101 follower or a simulated one; None for anything else."""
    if robot_type == SO101:
        return SO101
    from monorobot.detect.types import stands_in_for

    return SO101 if stands_in_for(robot_type) == SO101 else None


def clean_question(text: str) -> tuple[str, bool]:
    """The question on one line, at most ``MAX_QUESTION_CHARS``; and whether it was cut."""
    words = " ".join(str(text or "").split())
    return words[:MAX_QUESTION_CHARS], len(words) > MAX_QUESTION_CHARS


def is_typed_stop(text: str) -> bool:
    return " ".join(str(text or "").lower().split()).strip(".!") in STOP_WORDS


# --------------------------------------------------------------------------- settings


@dataclass
class Settings:
    rehearse: bool = False
    area: str = DEFAULT_AREA
    question_budget_usd: float = QUESTION_BUDGET_USD
    run_budget_usd: float = RUN_BUDGET_USD


def _flag(value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError("true or false")
    return value


def _area(value: Any) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > 200:
        raise ValueError("a description of up to 200 characters")
    return " ".join(value.split())


def _usd(low: float, high: float) -> Callable[[Any], float]:
    def check(value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= float(value) <= high:
            raise ValueError(f"a number of dollars from {low:g} to {high:g}")
        return float(value)

    return check


SETTING_CHECKS: dict[str, Callable[[Any], Any]] = {
    "rehearse": _flag,
    "area": _area,
    "question_budget_usd": _usd(0.01, 1.0),
    "run_budget_usd": _usd(0.25, 10.0),
}


def load_settings(path: Path) -> tuple[Settings, list[str]]:
    """``settings.json``: every key optional; a wrong value keeps its default, with a note saying so."""
    settings, notes = Settings(), []
    if not path.exists():
        return settings, notes
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return settings, [f"settings.json can't be read ({first_line(exc)}); using the defaults."]
    if not isinstance(data, dict):
        return settings, ["settings.json is not a JSON object; using the defaults."]
    for key, value in data.items():
        check = SETTING_CHECKS.get(key)
        if check is None:
            notes.append(f"settings.json: {key!r} is not a setting; it is ignored.")
            continue
        try:
            setattr(settings, key, check(value))
        except ValueError as exc:
            notes.append(f"settings.json: {key} must be {exc}; keeping {getattr(settings, key)!r}.")
    return settings, notes


# --------------------------------------------------------------------------- poses and checks


class Refused(RuntimeError):
    """A pose or a path this app won't send; one line a person can read."""


def gesture_poses(answer: str) -> list[tuple[float, ...]]:
    """The gesture for ``answer`` from the present pose: three swings each way, then the present pose again."""
    joint, swing = (FLEX, NOD_DEG) if answer == "YES" else (PAN, SHAKE_DEG)
    poses: list[tuple[float, ...]] = []
    for _ in range(GESTURE_CYCLES):
        for offset in (swing, -swing):
            pose = list(PRESENT_DEG)
            pose[joint] += offset
            poses.append(tuple(pose))
    poses.append(PRESENT_DEG)
    return poses


def fixed_poses() -> list[tuple[str, tuple[float, ...], bool]]:
    """Every pose this app ever aims at, but the rest pose: ``(name, joints, low)``."""
    out = [(v.name, v.joints_deg, v.low) for v in VIEWS]
    out.append(("present", PRESENT_DEG, False))
    for answer in ("YES", "NO"):
        out += [(f"{'nod' if answer == 'YES' else 'shake'} {i + 1}", pose, False)
                for i, pose in enumerate(gesture_poses(answer)[:-1])]
    return out


def segments_to(poses: Iterable[tuple[float, ...]], label: str, say: str | None = None) -> list[Any]:
    from monorobot.sdk.motion import Segment

    out = []
    for i, pose in enumerate(poses):
        out.append(Segment(tuple(pose), GRIPPER, MOVE_DEG_S, label, say=say if i == 0 else None))
    return out


class Checker:
    """The SDK's SO-101 planner with a floor of 65 mm (its 15 mm plus 50 for the wrist camera's housing), and this
    app's block-area check: none of the planner's four checked points (the elbow, the wrist, the base of the
    gripper and its tip) inside the box over the block area, at any pose or anywhere on the way between two."""

    def __init__(self, planner: Any | None = None) -> None:
        if planner is None:
            from monorobot.sdk.kinematics.so101 import SO101Planner

            planner = SO101Planner(floor_mm=FLOOR_MM + CAMERA_CLEARANCE_MM)
        self.planner = planner
        self.kin = planner.kin
        self.axis_x_mm = float(self.kin.pan_axis_xy[0]) * 1000.0
        self.axis_y_mm = float(self.kin.pan_axis_xy[1]) * 1000.0

    def points_mm(self, joints_deg: Sequence[float]) -> np.ndarray:
        """The checked points, ``(4, 3)``: x forward from the turning axis, y to the arm's left, z up."""
        from monorobot.sdk.kinematics.so101 import CHECK_FRAMES

        frames = self.kin.frames(joints_deg)
        pts = np.array([frames[f][:3, 3] * 1000.0 for f in CHECK_FRAMES])
        pts[:, 0] -= self.axis_x_mm
        pts[:, 1] -= self.axis_y_mm
        return pts

    @staticmethod
    def in_keep_out(points_mm: np.ndarray) -> np.ndarray:
        x, y, z = points_mm[:, 0], points_mm[:, 1], points_mm[:, 2]
        return ((x >= AREA_NEAR_MM - KEEP_OUT_MARGIN_MM) & (x <= AREA_FAR_MM + KEEP_OUT_MARGIN_MM)
                & (np.abs(y) <= AREA_HALF_WIDTH_MM + KEEP_OUT_MARGIN_MM) & (z < KEEP_OUT_TOP_MM))

    def check_pose(self, joints_deg: Sequence[float], label: str) -> None:
        from monorobot.sdk.kinematics.so101 import PlanError

        try:
            self.planner.check_pose(joints_deg, kind=label)
        except PlanError as exc:
            raise Refused(str(exc)) from None
        if self.in_keep_out(self.points_mm(joints_deg)).any():
            raise Refused(f"{label}: the arm would reach into the space over the block area")

    def _samples(self, a: Sequence[float], b: Sequence[float]) -> Iterable[np.ndarray]:
        a_, b_ = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        n = max(2, int(math.ceil(float(np.max(np.abs(b_ - a_))) / PATH_STEP_DEG)) + 1)
        for t in np.linspace(0.0, 1.0, n):
            yield a_ + (b_ - a_) * t

    def check_keep_out_path(self, a: Sequence[float], b: Sequence[float], label: str) -> None:
        for joints in self._samples(a, b):
            if self.in_keep_out(self.points_mm(joints)).any():
                raise Refused(f"{label}: the way there passes through the space over the block area")

    def check_path(self, a: Sequence[float], b: Sequence[float], label: str) -> None:
        from monorobot.sdk.kinematics.so101 import PlanError

        try:
            self.planner.check_path(a, b, label)
        except PlanError as exc:
            raise Refused(str(exc)) from None
        self.check_keep_out_path(a, b, label)

    def check_leg(self, low_end: Sequence[float], high_end: Sequence[float], label: str) -> None:
        """A leg one end of which is where the arm started (or rests): the floor as the SDK's ``check_start``
        has it (no point lower than it starts there, when it starts low), and the block area as always."""
        from monorobot.sdk.kinematics.so101 import PlanError

        try:
            self.planner.check_start(low_end, high_end)
        except PlanError as exc:
            raise Refused(f"{label}: {exc}") from None
        if self.in_keep_out(self.points_mm(low_end)).any():
            raise Refused(f"{label}: the arm is in the space over the block area now")
        self.check_keep_out_path(low_end, high_end, label)

    def check_fixed(self) -> None:
        """Every fixed pose, and every way between them: the tour, to the present pose, and each gesture."""
        for name, pose, _low in fixed_poses():
            self.check_pose(pose, name)
        chain = [v.joints_deg for v in VIEWS] + [PRESENT_DEG]
        for a, b in zip(chain, chain[1:], strict=False):
            self.check_path(a, b, "the tour")
        for answer in ("YES", "NO"):
            here = PRESENT_DEG
            for pose in gesture_poses(answer):
                self.check_path(here, pose, "the gesture")
                here = pose

    def check_from(self, start: Sequence[float], rest: Sequence[float]) -> None:
        """The legs that depend on where the arm is: from it to the first view, and back to rest from every view
        (a question can end at any of them, when the camera sends no picture) and from the present pose."""
        self.check_leg(start, VIEWS[0].joints_deg, "from where the arm is to the first view")
        for view in VIEWS:
            self.check_leg(rest, view.joints_deg, f"back to rest from {view.name}")
        self.check_leg(rest, PRESENT_DEG, "back to rest after the gesture")


# --------------------------------------------------------------------------- pictures


class FrameKeeper:
    """The camera's newest picture and when it was first seen (by the app's clock)."""

    def __init__(self, camera: Any, clock: Callable[[], float]) -> None:
        self.camera = camera
        self.clock = clock
        self.frame: np.ndarray | None = None
        self.seq: Any = None
        self.seen_at = -1e18
        self.failed: str | None = None

    def update(self) -> None:
        try:
            latest = getattr(self.camera, "latest_frame", None)
            if callable(latest):
                frame, seq = latest()
                if frame is None or (seq is not None and seq == self.seq):
                    return
            else:
                frame, seq = self.camera.get_frame(), None
                if frame is None:
                    return
        except Exception as exc:  # a camera that went away: its pictures just get old
            self.failed = first_line(exc)
            return
        self.frame, self.seq, self.seen_at = np.asarray(frame), seq, self.clock()
        self.failed = None

    def newest(self, not_before: float) -> np.ndarray | None:
        """The newest picture if first seen at ``not_before`` or later and at most a second old, else None."""
        if self.frame is None or self.seen_at < not_before or self.clock() - self.seen_at > MAX_FRAME_AGE_S:
            return None
        return self.frame


def as_rgb(frame: Any) -> np.ndarray:
    rgb = np.asarray(frame)
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    if rgb.ndim == 2:
        rgb = np.stack([rgb] * 3, axis=2)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[0] < 8 or rgb.shape[1] < 8:
        raise ValueError(f"the camera frame has shape {rgb.shape}, not height x width x 3")
    return np.ascontiguousarray(rgb)


def png_bytes(rgb: np.ndarray) -> bytes:
    """An RGB picture as a PNG file, with the standard library only."""
    height, width = rgb.shape[:2]
    raw = b"".join(b"\x00" + rgb[row].tobytes() for row in range(height))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")


def encode_picture(frame: Any) -> tuple[bytes, str]:
    """``(bytes, extension)``: a JPEG as the model client sends one (at most 1,024 px, needs OpenCV, which the
    camera itself needs), or, without OpenCV, a PNG at most 640 px wide."""
    rgb = as_rgb(frame)
    from monorobot.sdk.models import encode_image

    try:
        data, _media = encode_image(rgb)
        return data, "jpg"
    except ValueError as exc:
        if "OpenCV" not in str(exc):
            raise
    step = max(1, math.ceil(max(rgb.shape[:2]) / MAX_PICTURE_SIDE))
    return png_bytes(np.ascontiguousarray(rgb[::step, ::step])), "png"


def thumbnail(frame: Any) -> np.ndarray:
    rgb = as_rgb(frame).astype(np.float32)
    rows = np.linspace(0, rgb.shape[0] - 1, THUMB_H).astype(int)
    cols = np.linspace(0, rgb.shape[1] - 1, THUMB_W).astype(int)
    return rgb[np.ix_(rows, cols)].mean(axis=2)


def most_changed_share(thumbs: Sequence[np.ndarray]) -> float:
    """The largest share of thumbnail pixels that changed between any two of the pictures."""
    best = 0.0
    for i in range(len(thumbs)):
        for j in range(i + 1, len(thumbs)):
            best = max(best, float(np.mean(np.abs(thumbs[i] - thumbs[j]) > CHANGED_LEVEL)))
    return best


# --------------------------------------------------------------------------- the answer


@dataclass(frozen=True)
class Reading:
    answer: str | None          # "YES", "NO", or None when neither could be read
    sentence: str
    how: str                    # "schema", "regex" or "none"


def read_answer(data: Any, text: str = "") -> Reading:
    """YES or NO from the model's JSON (``{"sentence", "answer"}``); RUA's ``ANSWER: YES`` line as the fallback,
    in the answer, the sentence or the whole text."""
    sentence, answer_field = "", ""
    if isinstance(data, dict):
        sentence = " ".join(str(data.get("sentence") or "").split())
        answer_field = str(data.get("answer") or "")
    sentence = sentence[:MAX_SENTENCE_CHARS]
    bare = BARE_ANSWER.match(answer_field)
    if bare:
        return Reading(bare.group(1).upper(), sentence, "schema")
    for where in (answer_field, sentence, text or ""):
        found = ANSWER.search(where)
        if found:
            return Reading(found.group(1).upper(), sentence or ANSWER.sub("", where).strip()[:MAX_SENTENCE_CHARS],
                           "regex")
    return Reading(None, sentence, "none")


def model_roles() -> dict[str, Any]:
    from monorobot.sdk.models import Role

    return {ROLE: Role((SEER_MODEL, FALLBACK_MODEL), price_per_m=FALLBACK_PRICE_PER_M)}


# --------------------------------------------------------------------------- what a question's job asks the loop for


@dataclass(frozen=True)
class Move:
    segments: tuple[Any, ...]


@dataclass(frozen=True)
class Pause:
    seconds: float


@dataclass(frozen=True)
class Look:
    view: str


@dataclass(frozen=True)
class Think:
    pending: Any


@dataclass
class Run:
    """One question's folder: ``runs/<timestamp>/`` in the app's data folder."""

    folder: Path
    question: str
    pictures: list[str] = field(default_factory=list)

    @classmethod
    def start(cls, data_dir: Path, question: str, stamp: str) -> Run:
        base = data_dir / "runs" / stamp
        folder, n = base, 1
        while folder.exists():
            n += 1
            folder = base.with_name(f"{stamp}-{n}")
        folder.mkdir(parents=True, mode=0o700)
        (folder / "question.txt").write_text(question + "\n", encoding="utf-8")
        return cls(folder, question)

    def save_picture(self, index: int, view: str, data: bytes, ext: str) -> None:
        name = f"{index:02d}-{view}.{ext}"
        (self.folder / name).write_bytes(data)
        self.pictures.append(name)

    def save_answer(self, record: dict[str, Any]) -> None:
        body = {"question": self.question, "pictures": list(self.pictures), **record}
        (self.folder / "answer.json").write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- the app


class AskTheArm(App):
    models_url: str | None = None       # a test points the model client at a stand-in; None is OpenRouter

    # ---- what setup makes; a test replaces these

    def make_models(self) -> Any:
        from monorobot.sdk.api_keys import MissingApiKey
        from monorobot.sdk.models import Budget, ModelClient

        try:
            client = ModelClient(slot="model", app=APP_NAME, base_url=self.models_url,
                                 budget=Budget(self.settings.question_budget_usd), roles=model_roles())
        except MissingApiKey as exc:
            raise RuntimeError(f"Ask the Arm needs an OpenRouter key on the real arm. {exc}") from None
        try:
            client.check_key()
        except Exception as exc:  # the client's ModelError
            if getattr(exc, "kind", None) in ("key_rejected", "no_credit"):
                client.close()
                raise RuntimeError(first_line(exc)) from None
            log.warning("Couldn't check the OpenRouter key (%s); going on.", first_line(exc))
        return client

    def make_inbox(self) -> Any:
        return self.inbox

    def make_checker(self) -> Checker:
        return Checker()

    # ---- start

    def setup(self) -> None:
        if real_type(self.config.robot.type) is None:
            raise RuntimeError("Ask the Arm runs on the SO-101 follower arm (or the simulated one).")
        self.simulated = self.config.robot.type != SO101
        self.data_dir = app_data_dir()
        self.settings, notes = load_settings(self.data_dir / "settings.json")
        for note in notes:
            log.warning("%s", note)
        self.rehearsal = self.simulated or self.settings.rehearse
        self._halted = False
        self._motion: Any = None
        self._effect: Any = None
        self._until = 0.0
        self.job: Generator[Any, Any, str] | None = None
        self.queue: deque[str] = deque(maxlen=1)
        self.outcomes: list[str] = []
        self.questions = 0
        self.runs: list[Path] = []
        self.models: Any = None
        self.frames: FrameKeeper | None = None

        from monorobot.sdk.motion import clip_to_envelope, envelope_for

        self.checker = self.make_checker()
        self.checker.check_fixed()
        self._at = [math.degrees(float(v)) for v in self.robot.get_joint_positions()][:len(JOINTS)]
        self._grip = min(1.0, max(0.0, float(self.robot.gripper_get_width())))
        self.rest_deg = clip_to_envelope(self._at, envelope_for(SO101))
        try:
            self.checker.check_from(self._at, self.rest_deg)
        except Refused as exc:
            raise RuntimeError(f"Ask the Arm won't move from where the arm is ({exc}). Fold the arm to its rest "
                               "pose and start again.") from None

        if self.rehearsal:
            why = "the simulated arm has no camera" if self.simulated else "the rehearse setting is on"
            log.info("Rehearsal (%s): each question runs the tour and both gestures, with no picture and no "
                     "model call.", why)
        else:
            camera = (getattr(self.robot, "devices", None) or {}).get(CAMERA)
            if camera is None:
                raise RuntimeError(f"Ask the Arm needs the arm's wrist camera ({CAMERA}): pick it for the arm in "
                                   "My robots, or turn on the rehearse setting to run the motion only.")
            self.frames = FrameKeeper(camera, self.now)
            self.models = self.make_models()
            log.info("Each question: six pictures, one call to %s (%s if it fails), at most %s a question and "
                     "%s a run.", SEER_MODEL, FALLBACK_MODEL, money(self.settings.question_budget_usd),
                     money(self.settings.run_budget_usd))
        self.messages = self.make_inbox()
        log.info("Ready. Type a yes/no question about the blocks, such as \"are two blocks stacked?\".")

    def now(self) -> float:
        """The app's clock: ticks over the loop rate, so a test runs without sleeping."""
        return self.tick / self.rate_hz

    # ---- the loop

    def loop(self) -> None:
        if self._halted:
            return
        if self.stopping:
            self._halt()
            return
        if self.frames is not None and self.tick % FRAME_EVERY_TICKS == 0:
            self.frames.update()
        for message in self.messages.poll():
            self._take(str(getattr(message, "text", "") or ""))
        if self.job is None:
            self._start_next()
            if self.job is None:
                return
        self._step()

    def _take(self, text: str) -> None:
        if is_typed_stop(text):
            self._typed_stop()
            return
        question, cut = clean_question(text)
        if not question:
            return
        if cut:
            log.warning("The question is over %d characters, so only the start is used.", MAX_QUESTION_CHARS)
        if self.job is not None:
            log.info("Got it; I'll ask that once this question is done%s.",
                     " (it replaces the one waiting)" if self.queue else "")
        self.queue.append(question)

    def _start_next(self) -> None:
        if not self.queue:
            return
        question = self.queue.popleft()
        self.questions += 1
        log.info('Question %d: "%s"', self.questions, question)
        self.job = self._rehearse(question) if self.rehearsal else self._ask(question)
        self._advance(None)

    def _step(self) -> None:
        effect = self._effect
        if isinstance(effect, Move):
            self._step_motion()
        elif isinstance(effect, Pause):
            if self.now() >= self._until - 1e-9:
                self._advance(None)
        elif isinstance(effect, Look):
            assert self.frames is not None
            frame = self.frames.newest(self._until)
            if frame is not None:
                self._advance(frame)
            elif self.now() >= self._until + FRAME_WAIT_S:
                self._advance(None)
        elif isinstance(effect, Think):
            if effect.pending.done():
                try:
                    value = effect.pending.result(0)
                except Exception as exc:
                    self._advance(throw=exc)
                    return
                self._advance(value)

    def _advance(self, value: Any = None, *, throw: BaseException | None = None) -> None:
        assert self.job is not None
        try:
            effect = self.job.throw(throw) if throw is not None else self.job.send(value)
        except StopIteration as done:
            self._job_done(str(done.value))
            return
        except Refused as exc:
            log.warning("Refused: %s", exc)
            self._job_done("refused")
            return
        self._effect = effect
        if isinstance(effect, Move):
            from monorobot.sdk.motion import MotionRunner

            self._motion = MotionRunner(self._at, self._grip, effect.segments, self.rate_hz)
        elif isinstance(effect, Pause):
            self._until = self.now() + effect.seconds
        elif isinstance(effect, Look):
            self._until = self.now()

    def _job_done(self, outcome: str) -> None:
        log.info("Question %d: %s.", self.questions, outcome)
        self.outcomes.append(outcome)
        self.job, self._effect, self._motion = None, None, None

    def _step_motion(self) -> None:
        from monorobot.sdk.motion import send_tick

        tick = self._motion.step()
        if tick is None:
            self._motion = None
            self._advance(None)
            return
        if tick.say:
            log.info("%s", tick.say)
        if not tick.send:
            return
        # Not caught: a command refused because Stop latched the arm ends the app, as the SDK intends.
        ok = send_tick(self.robot, self.config.robot.type, tick, rate_hz=self.rate_hz)
        self._at, self._grip = list(tick.joints_deg), float(tick.gripper)
        if not ok:
            log.warning("The arm refused a move, so this question stops here and the arm stays where it is.")
            self._end_job("arm refused")

    # ---- a question

    def _back_to_rest(self, say: str | None = None, *, start: Sequence[float] | None = None) -> Move:
        """The way back to rest from ``start`` (where the arm is, by default), checked first: a refused way raises
        ``Refused``, so the question ends and the arm stays where it is."""
        self.checker.check_leg(self.rest_deg, self._at if start is None else start, "back to rest")
        return Move(tuple(segments_to([self.rest_deg], "back to rest", say)))

    def _tour(self) -> Generator[Any, Any, list[tuple[str, Any]]]:
        """The six views; at each, the arm settles and the newest picture is taken (None in a rehearsal)."""
        self.checker.check_leg(self._at, VIEWS[0].joints_deg, "from where the arm is to the first view")
        taken: list[tuple[str, Any]] = []
        for view in VIEWS:
            yield Move(tuple(segments_to([view.joints_deg], view.name, f"Looking from {view.name}.")))
            yield Pause(SETTLE_S)
            if self.rehearsal:
                taken.append((view.name, None))
                continue
            frame = yield Look(view.name)
            taken.append((view.name, frame))
            if frame is None:
                break
        return taken

    def _ask(self, question: str) -> Generator[Any, Any, str]:
        settings = self.settings
        spent = float(self.models.spent_usd)
        if spent + settings.question_budget_usd > settings.run_budget_usd + 1e-9:
            log.warning("This run has spent %s of its %s, so it takes no more questions. Start it again for more.",
                        money(spent), money(settings.run_budget_usd))
            return "run budget spent"
        from monorobot.sdk.models import Budget, ModelError

        run = Run.start(self.data_dir, question, time.strftime("%Y%m%d-%H%M%S"))
        self.runs.append(run.folder)
        pictures: list[bytes] = []
        thumbs: list[np.ndarray] = []
        for index, (view, frame) in enumerate((yield from self._tour()), start=1):
            if frame is None:
                why = self.frames.failed if self.frames is not None else None
                log.warning("The wrist camera sent no new picture at %s%s, so there is nothing to ask about.", view,
                            f" (the camera said: {why})" if why else "")
                run.save_answer({"answer": None, "outcome": "no picture", "view": view, "camera_error": why})
                yield self._back_to_rest()
                return "no picture"
            data, ext = encode_picture(frame)
            run.save_picture(index, view, data, ext)
            pictures.append(data)
            thumbs.append(thumbnail(frame))
            yield Pause(0.0)                                  # one picture a tick, so no tick runs long
        share = most_changed_share(thumbs)
        if share < CAMERA_MOVED_SHARE:
            log.warning("The camera's pictures barely changed while the arm moved (at most %.0f%% of each), so it "
                        "doesn't look like the wrist camera. Pick the wrist camera for the arm in My robots (or "
                        "in the binding's devices) and ask again. No model was asked.", share * 100)
            run.save_answer({"answer": None, "outcome": "not the wrist camera", "changed_share": round(share, 3)})
            yield self._back_to_rest()
            return "not the wrist camera"

        log.info("Asking the vision model; the arm holds still until it answers.")
        self.models.budget = Budget(settings.question_budget_usd)
        system = SYSTEM_PROMPT.format(area=settings.area, count=len(pictures))
        try:
            answer = yield Think(self.models.background(
                "chat", f"Question: {question}", role=ROLE, system=system, images=pictures, schema=ANSWER_SCHEMA,
                max_tokens=MAX_TOKENS, timeout_s=MODEL_TIMEOUT_S))
        except Exception as exc:  # the client's ModelError, or a picture it couldn't send
            kind = exc.kind if isinstance(exc, ModelError) else "error"
            if kind == "budget":
                log.warning("Not asked: the call could cost more than this question's budget (%s). %s",
                            money(settings.question_budget_usd), first_line(exc))
            else:
                log.warning("No answer: %s", first_line(exc))
            run.save_answer({"answer": None, "outcome": f"model error: {kind}", "error": first_line(exc),
                             "spent_usd": round(float(self.models.budget.spent_usd), 6)})
            yield self._back_to_rest()
            return f"model error: {kind}"

        reading = read_answer(answer.data, answer.text)
        run.save_answer({"answer": reading.answer, "sentence": reading.sentence, "read_by": reading.how,
                         "model": answer.model, "cost_usd": round(float(answer.cost_usd), 6),
                         "seconds": round(float(answer.seconds), 2), "outcome": "answered"})
        log.info("The model (%s, %.1f s, %s): %s", answer.model, answer.seconds, money(answer.cost_usd),
                 reading.sentence or "(no sentence)")
        if reading.answer is None:
            log.warning("The model gave no clear YES or NO, so the arm doesn't gesture.")
            yield self._back_to_rest()
            return "no clear answer"
        word = "nods: YES" if reading.answer == "YES" else "shakes its head: NO"
        segments = [*segments_to([PRESENT_DEG], "present", f"The arm {word}."),
                    *segments_to(gesture_poses(reading.answer), "nod" if reading.answer == "YES" else "shake"),
                    *self._back_to_rest(start=PRESENT_DEG).segments]
        yield Move(tuple(segments))
        return reading.answer.lower()

    def _rehearse(self, question: str) -> Generator[Any, Any, str]:
        log.info("Rehearsal: no picture is taken and no model is asked.")
        yield from self._tour()
        segments = [*segments_to([PRESENT_DEG], "present", "Rehearsal: this is the nod, for YES."),
                    *segments_to(gesture_poses("YES"), "nod"),
                    *segments_to([PRESENT_DEG], "present", "Rehearsal: this is the shake, for NO."),
                    *segments_to(gesture_poses("NO"), "shake"),
                    *self._back_to_rest(start=PRESENT_DEG).segments]
        yield Move(tuple(segments))
        return "rehearsed"

    # ---- stopping

    def _end_job(self, outcome: str) -> None:
        effect = self._effect
        if isinstance(effect, Think):
            effect.pending.cancel()
        if self.job is not None:
            self.job.close()
            self._job_done(outcome)
        self._effect, self._motion = None, None

    def _typed_stop(self) -> None:
        """A typed stop: the question ends now (a model call in flight is dropped) and the arm goes back to rest."""
        self.queue.clear()
        if self.job is None:
            log.info("Typed stop: nothing to stop.")
            return
        log.info("Typed stop: the question ends and the arm goes back to rest.")
        self._end_job("stopped")

        def back() -> Generator[Any, Any, str]:
            yield self._back_to_rest()
            return "back to rest"

        self.job = back()
        self._advance(None)

    def _halt(self) -> None:
        """Stop in the window, Ctrl+C or the run ending: nothing more is sent, and a model call is dropped."""
        self._halted = True
        self.queue.clear()
        self._end_job("stopped")
        if self.models is not None:
            self.models.close()

    def on_shutdown(self) -> None:
        if hasattr(self, "_halted"):
            self._halt()
        models = getattr(self, "models", None)
        spent = float(getattr(models, "spent_usd", 0.0) or 0.0) if models is not None else 0.0
        count = getattr(self, "questions", 0)
        log.info("Done: %d question%s, about %s spent on models.", count, "" if count == 1 else "s", money(spent))
