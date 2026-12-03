from pathlib import Path

import numpy as np
import pinocchio as pin

from robot.robot_semantics import DEFAULT_G1_DEXTEROUS_URDF
from retargeting.upper_body_refinement import _apply_final_mimic_feasible_bounds
from retargeting.body_retargeting import BodyRetargeter
from retargeting.hand_retargeting import HandRetargeter
from solvers.mimic_constraints import mimic_feasible_position_bounds


PROJECT_ROOT = Path(__file__).parents[1]
ROBOT_URDF = Path(DEFAULT_G1_DEXTEROUS_URDF)
SYNTHETIC_CHAIN_COUPLINGS = ((0, 1, 1.1425, 0.0), (1, 2, 0.7508, 0.1))


def test_mimic_bounds_propagate_a_distal_limit_through_the_complete_chain() -> None:
    lower, upper = mimic_feasible_position_bounds(np.zeros(3), np.asarray((0.5236, 0.3578, 0.2775)), tuple(reversed(SYNTHETIC_CHAIN_COUPLINGS)))

    expected_driver_upper = ((0.2775 - 0.1) / 0.7508) / 1.1425
    np.testing.assert_allclose(upper, np.asarray((expected_driver_upper, 1.1425 * expected_driver_upper, 0.2775)), atol=1e-15, rtol=0.0)
    np.testing.assert_allclose(lower, np.asarray((0.0, 0.0, 0.1)), atol=1e-15, rtol=0.0)


def test_final_uses_the_complete_transitive_mimic_source_bounds() -> None:
    side_cfg = {"L": {"mimic_couplings": SYNTHETIC_CHAIN_COUPLINGS}, "R": {"mimic_couplings": ()}}
    lower, upper = _apply_final_mimic_feasible_bounds(np.zeros(3), np.asarray((0.5236, 0.3578, 0.2775)), side_cfg)

    source_bounds = {source_q: (lo, hi) for source_q, lo, hi in side_cfg["L"]["mimic_source_bounds"]}
    expected_driver_upper = ((0.2775 - 0.1) / 0.7508) / 1.1425
    np.testing.assert_allclose(source_bounds[0], (0.0, expected_driver_upper), atol=1e-15, rtol=0.0)
    np.testing.assert_allclose(source_bounds[1], (0.0, (0.2775 - 0.1) / 0.7508), atol=1e-15, rtol=0.0)
    assert upper[0] < 0.5236 and lower[2] == 0.1


def test_micro_outputs_exact_mimics_inside_all_joint_limits_without_hand_targets() -> None:
    solver = HandRetargeter(str(ROBOT_URDF), "L")
    result = solver.retarget_frame(pin.neutral(solver.model), {"source_dataset": "HUMOTO"})

    assert np.all(result >= solver.model.lowerPositionLimit - 1e-12)
    assert np.all(result <= solver.model.upperPositionLimit + 1e-12)
    for source_q, target_q, multiplier, offset in solver.mimic_couplings:
        np.testing.assert_allclose(result[target_q], multiplier * result[source_q] + offset, atol=1e-15, rtol=0.0)
    thumb_pitch_q = solver.primary_idx[1]
    thumb_dependents = [(target, multiplier, offset) for source, target, multiplier, offset in solver.mimic_couplings if source == thumb_pitch_q]
    assert {multiplier for _, multiplier, _ in thumb_dependents} == {1.6, 2.4}
    expected_upper = min([solver.model.upperPositionLimit[thumb_pitch_q]] + [(solver.model.upperPositionLimit[target] - offset) / multiplier for target, multiplier, offset in thumb_dependents])
    np.testing.assert_allclose(solver.mimic_feasible_upper[thumb_pitch_q], expected_upper, atol=1e-15, rtol=0.0)


def test_macro_initial_seed_projects_mimic_roots_into_the_exact_joint_limit_manifold() -> None:
    solver = BodyRetargeter(str(ROBOT_URDF))
    raw_neutral = pin.neutral(solver.model)
    root_sources = np.asarray(solver._finger_mimic_root_sources, dtype=int)
    raw_neutral[root_sources] = solver.model.upperPositionLimit[root_sources] + .1
    projected = solver._project_finger_mimics(raw_neutral)
    assert np.any(projected[root_sources] != raw_neutral[root_sources])
    assert np.all(projected >= solver.q_lower)
    assert np.all(projected <= solver.q_upper)
    for source_q, target_q, multiplier, offset in solver._finger_mimic_couplings:
        np.testing.assert_allclose(projected[target_q], multiplier * projected[source_q] + offset, atol=0.0, rtol=0.0)
    np.testing.assert_array_equal(solver._require_finger_mimics(projected, owner="test"), projected)
