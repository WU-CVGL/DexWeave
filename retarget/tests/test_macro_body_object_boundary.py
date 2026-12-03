from types import SimpleNamespace

import numpy as np
import pinocchio as pin
import pytest

from robot.robot_semantics import DEFAULT_G1_DEXTEROUS_URDF
from retargeting.body_retargeting import BodyRetargeter, _MacroClearanceMotionTask
from solvers.task_ik_solver import FramePositionTask


@pytest.fixture(scope="module")
def macro():
    return BodyRetargeter(DEFAULT_G1_DEXTEROUS_URDF)


def test_motion_metric_has_no_force_toward_an_infeasible_tracking_target(macro):
    backend = macro.stage12_ik
    q = macro._project_finger_mimics(pin.neutral(macro.model))
    backend.configuration.update(backend.pin_to_mj_q(q))
    objectives = []
    for offset in (0.0, 10.0):
        tasks = backend._convert_tasks((FramePositionTask(macro.ids["pelvis"], np.asarray([offset, 0.0, 0.0]), 3.0),), backend.configuration.q)
        task = _MacroClearanceMotionTask(tasks)
        objective = task.compute_qp_objective(backend.configuration)
        np.testing.assert_array_equal(objective.c, 0.0)
        np.testing.assert_array_equal(task.compute_error(backend.configuration), 0.0)
        assert np.linalg.eigvalsh(objective.H).min() >= -1e-10
        objectives.append(objective.H)
    np.testing.assert_allclose(objectives[0], objectives[1], atol=1e-12, rtol=0.0)
    assert objectives[0][0, 0] > 0.0


def test_phase_one_reaches_geometry_beyond_the_old_iteration_budget(macro):
    backend = macro.stage12_ik
    q = macro._project_finger_mimics(pin.neutral(macro.model))
    pin.forwardKinematics(macro.model, macro.data, q)
    pin.updateFramePlacements(macro.model, macro.data)
    target = np.asarray(macro.data.oMf[macro.ids["pelvis"]].translation).copy()
    target[0] += 0.06
    limit = SimpleNamespace(margins=lambda configuration: np.asarray([configuration.q[0] - 0.06]))
    options = dict(active_v_indices=[0], max_step=0.001, damping=0.0, termination_feasibility_limits=(limit,), feasibility_tolerance=1e-6)
    tasks = (FramePositionTask(macro.ids["pelvis"], target, 1.0),)
    capped = backend.solve(q, tasks, max_iters=44, ftol=1e-12, **options)
    assert not capped.success and capped.nit == 44
    restored = backend.solve(q, tasks, max_iters=None, ftol=1e-12, **options)
    assert restored.success and restored.nit > 44 and restored.x[0] >= 0.06 - 1e-6
    with pytest.raises(ValueError, match="explicit termination feasibility"):
        backend.solve(q, tasks, max_iters=None)


def test_initial_recovery_prefers_translation_without_freezing_articulation(macro):
    backend = macro.stage12_ik
    q = macro._project_finger_mimics(pin.neutral(macro.model))
    backend.configuration.update(backend.pin_to_mj_q(q))
    tasks = backend._convert_tasks((FramePositionTask(macro.ids["l_foot"], np.zeros(3), 3.0),), backend.configuration.q)
    free_indices = backend.pin_v_to_mj_v[:3]
    objective = _MacroClearanceMotionTask(tasks, free_v_indices=free_indices).compute_qp_objective(backend.configuration)
    np.testing.assert_array_equal(objective.H[free_indices], 0.0)
    np.testing.assert_array_equal(objective.H[:, free_indices], 0.0)
    leg_indices = backend.pin_v_to_mj_v[macro._qidx_to_vidx(macro.leg_q_indices_l)]
    assert np.isfinite(objective.H).all() and np.trace(objective.H[np.ix_(leg_indices, leg_indices)]) > 0.0
