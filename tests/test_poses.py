"""Every viewpoint, the present pose and every gesture pose pass the SDK's SO-101 planner and the block-area check,
and so do the ways between them. The gestures are the sizes and lengths the app says."""

from __future__ import annotations

import math
from types import ModuleType

import numpy as np
import pytest
from conftest import REST_DEG


@pytest.fixture(scope="module")
def checker(main: ModuleType):
    return main.Checker()


def test_the_planner_floor_is_raised_by_50_mm_for_the_camera(main: ModuleType, checker) -> None:
    assert checker.planner.floor_mm == pytest.approx(65.0)
    assert main.CAMERA_CLEARANCE_MM == 50.0 and main.FLOOR_MM == 15.0


def test_every_fixed_pose_and_way_between_passes(main: ModuleType, checker) -> None:
    checker.check_fixed()       # raises Refused otherwise


@pytest.mark.parametrize("index", range(19))
def test_each_pose_passes_the_sdk_planner_with_its_own_floor_and_the_raised_one(main: ModuleType, checker,
                                                                              index: int) -> None:
    from monorobot.sdk.kinematics.so101 import SO101Planner

    poses = main.fixed_poses()
    assert len(poses) == 19     # 6 views, present, 6 nod and 6 shake swings
    name, pose, _low = poses[index]
    SO101Planner().check_pose(pose, kind=name)          # the SDK's 15 mm floor
    checker.planner.check_pose(pose, kind=name)         # 65 mm
    assert not checker.in_keep_out(checker.points_mm(pose)).any(), name
    assert pose[4] == 0.0                               # the wrist never rolls


def test_low_views_keep_every_checked_point_65_mm_up(main: ModuleType, checker) -> None:
    lows = [v for v in main.VIEWS if v.low]
    assert [v.name for v in lows] == ["low-right", "low-centre", "low-left"]
    for view in lows:
        assert checker.kin.heights_mm(view.joints_deg).min() >= 65.0, view.name


def test_six_views_in_order(main: ModuleType) -> None:
    assert [v.name for v in main.VIEWS] == ["high-left", "high-centre", "high-right",
                                           "low-right", "low-centre", "low-left"]
    assert [v.joints_deg[0] for v in main.VIEWS] == [-25.0, 0.0, 25.0, 25.0, 0.0, -25.0]


def _camera_ray(checker, pose):
    t = checker.kin.tip(pose)
    p = t[:3, 3] * 1000.0
    d = t[:3, 2]
    p[0] -= checker.axis_x_mm
    return p, d


def test_high_views_look_down_at_the_area_and_low_views_across_it(main: ModuleType, checker) -> None:
    for view in main.VIEWS:
        p, d = _camera_ray(checker, view.joints_deg)
        below_level = math.degrees(math.asin(-d[2]))
        if view.low:
            assert 70.0 <= p[2] <= 100.0, (view.name, p)
            assert 5.0 <= below_level <= 25.0, (view.name, below_level)      # side-on
        else:
            assert 160.0 <= p[2] <= 200.0, (view.name, p)
            hit = p + (-p[2] / d[2]) * d
            out = math.hypot(hit[0], hit[1])
            assert main.AREA_NEAR_MM <= out <= main.AREA_FAR_MM, (view.name, out)
        # the camera stays short of the blocks: its tip is nearer than the area's near edge, less the margin
        assert math.hypot(p[0], p[1]) < main.AREA_NEAR_MM - main.KEEP_OUT_MARGIN_MM, view.name


def test_present_pose_faces_forward_30_degrees_below_level(main: ModuleType, checker) -> None:
    p, d = _camera_ray(checker, main.PRESENT_DEG)
    assert math.degrees(math.asin(-d[2])) == pytest.approx(30.0, abs=2.0)
    assert d[0] > 0.8 and abs(d[1]) < 1e-3


def test_gestures_are_three_swings_each_way_of_17_and_20_degrees(main: ModuleType) -> None:
    nod, shake = main.gesture_poses("YES"), main.gesture_poses("NO")
    present = np.array(main.PRESENT_DEG)
    assert len(nod) == len(shake) == 7 and nod[-1] == shake[-1] == main.PRESENT_DEG
    for pose in nod[:-1]:
        diff = np.array(pose) - present
        assert abs(diff[3]) == 17.0 and np.count_nonzero(diff) == 1
    for pose in shake[:-1]:
        diff = np.array(pose) - present
        assert abs(diff[0]) == 20.0 and np.count_nonzero(diff) == 1
    # RUA's amplitudes, 0.3 and 0.35 rad, rounded to whole degrees
    assert main.NOD_DEG == round(math.degrees(0.3)) and main.SHAKE_DEG == round(math.degrees(0.35))


def test_a_gesture_takes_6_to_7_seconds_at_34_degrees_a_second(main: ModuleType) -> None:
    from monorobot.sdk.motion import MotionRunner

    for answer, low, high in (("YES", 5.9, 6.2), ("NO", 6.9, 7.2)):
        runner = MotionRunner(main.PRESENT_DEG, main.GRIPPER, main.segments_to(main.gesture_poses(answer), "g"), 30.0)
        ticks = 0
        while runner.step() is not None:
            ticks += 1
        assert low <= ticks / 30.0 <= high, (answer, ticks / 30.0)


def test_every_segment_is_34_degrees_a_second_with_the_gripper_at_0_1(main: ModuleType) -> None:
    segments = main.segments_to([v.joints_deg for v in main.VIEWS] + main.gesture_poses("YES"), "x")
    assert {s.deg_per_s for s in segments} == {34.0}
    assert {s.gripper for s in segments} == {0.1}


@pytest.mark.parametrize("start", [REST_DEG, (0.0, -90.0, 86.8, -85.0, 0.0), (5.0, -95.0, 90.0, -90.0, 3.0)])
def test_the_ways_from_a_folded_start_and_back_to_rest_pass(main: ModuleType, checker, start) -> None:
    from monorobot.sdk.motion import clip_to_envelope, envelope_for

    rest = clip_to_envelope(start, envelope_for(main.SO101))
    checker.check_from(start, rest)


def test_an_arm_started_stretched_out_is_refused(main: ModuleType, checker) -> None:
    """Straight out, the arm would rest there, and the way back from the low views to it crosses the block area."""
    with pytest.raises(main.Refused, match="block area"):
        checker.check_from((0.0, 0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0, 0.0))


def test_a_start_whose_way_back_from_a_middle_view_crosses_the_blocks_is_refused(main: ModuleType, checker) -> None:
    """A question can end at any view (the camera sent no picture there), so the way back to rest from each is
    checked at start, not just the way back from the last view."""
    from monorobot.sdk.motion import clip_to_envelope, envelope_for

    start = (9.0, -32.0, 16.0, -28.0, 0.0)
    rest = clip_to_envelope(start, envelope_for(main.SO101))
    checker.check_leg(start, main.VIEWS[0].joints_deg, "to the first view")      # these pass...
    checker.check_leg(rest, main.VIEWS[-1].joints_deg, "back from the last view")
    with pytest.raises(main.Refused, match="back to rest from low-centre: .*block area"):
        checker.check_from(start, rest)                                           # ...but low-centre's doesn't


def test_a_pose_reaching_over_the_blocks_is_refused(main: ModuleType, checker) -> None:
    over_blocks = (0.0, -30.0, 70.0, -20.0, 0.0)
    pts = checker.points_mm(over_blocks)
    assert checker.in_keep_out(pts).any(), pts
    with pytest.raises(main.Refused, match="block area"):
        checker.check_pose(over_blocks, "test")
    with pytest.raises(main.Refused, match="block area"):
        checker.check_path(main.VIEWS[1].joints_deg, over_blocks, "test")
    with pytest.raises(main.Refused):
        checker.check_from(over_blocks, over_blocks)


def test_the_poses_are_ours_not_rua_radians(main: ModuleType) -> None:
    rua_present = tuple(math.degrees(v) for v in (0.0, -1.341, 0.926, 0.955, 0.049))
    assert max(abs(a - b) for a, b in zip(main.PRESENT_DEG, rua_present, strict=True)) > 5.0
