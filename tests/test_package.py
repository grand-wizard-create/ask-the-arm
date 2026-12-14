"""The listing, robot.yaml, README, NOTICE and licence files say what the proposal and the house style ask, and
``monorobot build`` packages the app."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest
from conftest import APP_DIR, built_package

FORBIDDEN = ("RUA", "Hebbian", "Unitree", "RobotSkills", "Navi", "Roomba")
CREDIT = (
    "Adapted from the Inspect Blocks example in Hebbian Robotics' RUA (https://github.com/Hebbian-Robotics/rua, "
    "commit bda5b94, files examples/applications/inspect-blocks/inspect_blocks.py and schemas/robot-context.json), "
    "MIT, Copyright (c) 2026 Hebbian Robotics. We adapted the prompt wording, the nod/shake gesture and its "
    "0.3/0.35 rad amplitudes, and the safety lines. What differs: fixed viewpoints, no model-driven motion, a "
    "different model, and none of RUA's server, compiler or driver code. Not affiliated with or endorsed by "
    "Hebbian Robotics."
)
SHIPPED = ["main.py", "robot.yaml", "pyproject.toml", "README.md", "LICENSE", "NOTICE", ".gitignore"]


def text(name: str) -> str:
    return (APP_DIR / name).read_text(encoding="utf-8")


def flat(value: str) -> str:
    return " ".join(value.split())


def has_word(value: str, word: str) -> bool:
    return re.search(rf"\b{re.escape(word)}\b", value) is not None


def test_pyproject() -> None:
    data = tomllib.loads(text("pyproject.toml"))
    project, tool = data["project"], data["tool"]["monorobot"]
    assert project["name"] == "ask-the-arm" and project["version"] == "0.1.0"
    assert project["dependencies"] == ["monorobot"] and project["requires-python"] == ">=3.12"
    assert tool["author"] == "grand-wizard-create" and tool["license"] == "Apache-2.0"
    assert tool["network"] is True                      # it calls a model
    assert tool["robots"] == ["hf_so101_follower"]
    assert tool["inputs"] == ["text"] and tool["whats_new"] == "First version."
    assert tool["description"] == project["description"]
    assert tool["api_keys"] == [{
        "name": "model", "providers": ["openrouter"], "required": False,
        "description": "Answers each question from the six pictures. Needed on the real arm; the simulated arm's "
                       "rehearsal makes no model call."}]
    description = tool["description"]
    for word in (*FORBIDDEN, "Claude", "OpenRouter", "Sonnet", "Opus"):
        assert not has_word(description, word), word     # no third-party names in the listing
    assert "not yet run on a real robot" in description
    assert "simulated arm" in description and "stand-in model" in description


def test_robot_yaml() -> None:
    from monorobot.sdk.app_config import AppConfig

    config = AppConfig.load(APP_DIR / "robot.yaml")
    assert config.rate_hz == 30 and config.robot.type == "hf_so101_follower" and config.robot.isolate is True
    assert config.robot.kwargs == {"use_default_calibration": True}
    assert [(d.name, d.type, d.required) for d in config.devices] == [("wrist", "camera", False)]


def test_the_simulated_follower_plays_the_so101_with_no_camera() -> None:
    from monorobot.sdk.app_config import AppConfig
    from monorobot.sdk.bindings import RunSettings, apply_run_settings

    out = apply_run_settings(AppConfig.load(APP_DIR / "robot.yaml"),
                             RunSettings(robot_type="sim_so101_follower", devices={}),
                             app_robots=["hf_so101_follower"])
    assert out.robot.type == "sim_so101_follower" and out.devices == []


def test_names_appear_only_in_the_credits() -> None:
    readme = text("README.md")
    body, credits = readme.split("## Credits", 1)
    assert readme.splitlines()[0] == "# Ask the Arm"
    for word in FORBIDDEN:
        assert not has_word(body, word), word
    assert CREDIT in flat(credits)
    assert "Not affiliated with or endorsed by Hebbian Robotics." in credits


def test_main_names_them_only_in_credit_comments() -> None:
    """In main.py the names appear only in comments and a docstring that say where something came from, never in
    a string the app shows or sends."""
    for n, line in enumerate(text("main.py").splitlines(), start=1):
        if any(has_word(line, w) for w in FORBIDDEN):
            stripped = line.lstrip()
            assert stripped.startswith("#") or stripped.startswith('"""YES or NO'), (n, line)
    from conftest import load_main

    main = load_main()
    for value in (main.SYSTEM_PROMPT, main.DEFAULT_AREA, *(v.name for v in main.VIEWS)):
        assert not any(has_word(value, w) for w in FORBIDDEN)


def test_readme_says_what_was_tested_and_no_more() -> None:
    readme = flat(text("README.md"))
    assert "has not yet run on a real robot or a real camera" in readme
    assert "stand-in model server and the simulated SO-101 only" in readme
    for section in ("## What it does, honestly", "## What it runs on", "## What was tested", "## What you need",
                    "## Set it up", "## Ask it things", "## Settings", "## What it costs", "## Safety",
                    "## Limits", "## Not measured yet", "## Stop it", "## Credits", "## License"):
        assert section in text("README.md"), section
    assert "vision model (Claude Sonnet/Opus via OpenRouter" in readme
    assert "frontier" not in readme.lower()
    assert "works in simulation" not in readme.lower()


def test_notice_and_licences() -> None:
    notice = text("NOTICE")
    assert notice.startswith("Ask the Arm\n\nThis product is licensed under the Apache License, Version 2.0 (see "
                             "LICENSE).")
    assert ("Portions adapted from Hebbian Robotics RUA (MIT), Copyright (c) 2026 Hebbian Robotics; see "
            "licenses/hebbian-rua-MIT.txt") in notice
    mit = text("licenses/hebbian-rua-MIT.txt")
    assert mit.startswith("MIT License\n\nCopyright (c) 2026 Hebbian Robotics\n")
    assert "THE SOFTWARE IS PROVIDED \"AS IS\"" in mit
    assert mit.strip() in notice                         # the package carries NOTICE, so the MIT text travels
    assert "Version 2.0, January 2004" in text("LICENSE")


@pytest.mark.slow
def test_it_builds(tmp_path: Path) -> None:
    manifest, names = built_package(tmp_path)
    for name in SHIPPED:
        assert name in names, name
    assert not any(n.startswith("tests") for n in names)
    assert manifest["name"] == "ask-the-arm" and manifest["version"] == "0.1.0"
    assert manifest["permissions"]["network"] is True
    assert manifest["compat"]["robots"] == ["hf_so101_follower"]
    assert manifest["api_keys"][0]["name"] == "model" and manifest["api_keys"][0]["required"] is False
    assert manifest["inputs"] == ["text"]
