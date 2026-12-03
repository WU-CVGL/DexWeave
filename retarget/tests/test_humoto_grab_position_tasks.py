from types import SimpleNamespace

import mink
import mujoco
import numpy as np
import pinocchio as pin
import pytest

from robot.robot_semantics import DEFAULT_G1_DEXTEROUS_URDF
from retargeting.body_retargeting import BodyRetargeter
from solvers.mujoco_mink_ik_solver import _PointTask
from solvers.task_ik_solver import FramePositionTask
import retargeting.upper_body_refinement as final


@pytest.fixture(scope="module")
def backend():
    macro = BodyRetargeter(DEFAULT_G1_DEXTEROUS_URDF)
    q = pin.neutral(macro.model)
    q[2] = 0.8
    q[3:7] = pin.Quaternion(pin.exp3(np.array([0.3, -0.4, 1.7]))).coeffs()
    q[np.asarray(macro.arm_q_indices_l + macro.arm_q_indices_r)] = 0.25
    macro.stage12_ik.configuration.update(macro.stage12_ik.pin_to_mj_q(q))
    return macro, macro.stage12_ik


@pytest.mark.parametrize("name", ["pelvis", "torso", "l_shoulder", "r_elbow", "l_hand", "r_hand"])
def test_world_position_cost_jacobian_and_damping(backend, name):
    macro, solver = backend
    solver.use_world_position_tasks = True
    frame = macro.ids[name]
    body, point = solver._body_local_point(frame, None)
    current = np.asarray(solver.configuration.data.xpos[body]) + np.asarray(solver.configuration.data.xmat[body]).reshape(3, 3) @ point
    target = current + np.array([0.012, -0.007, 0.004])
    tasks = [solver._convert_tasks((FramePositionTask(frame, target, 240000.0, blocked),), solver.configuration.q)[0] for blocked in (None, np.zeros(0, dtype=int))]
    for task in tasks:
        assert isinstance(task, _PointTask)
        np.testing.assert_allclose(task.compute_error(solver.configuration), current-target, rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(task.cost, np.full(3, np.sqrt(480000.0)))
        assert task.lm_damping == 1.0
    objectives = [task.compute_qp_objective(solver.configuration) for task in tasks]
    np.testing.assert_array_equal(objectives[0].H, objectives[1].H)
    np.testing.assert_array_equal(objectives[0].c, objectives[1].c)
    task, anchor, jacobian = tasks[0], solver.configuration.q.copy(), tasks[0].compute_jacobian(solver.configuration)
    finite_difference = np.empty_like(jacobian)
    for column in range(solver.model.nv):
        velocity = np.zeros(solver.model.nv)
        velocity[column] = 1.0
        errors = []
        for sign in (-1.0, 1.0):
            q = anchor.copy()
            mujoco.mj_integratePos(solver.model, q, velocity, sign*1e-6)
            solver.configuration.update(q)
            errors.append(task.compute_error(solver.configuration))
        finite_difference[:, column] = (errors[1]-errors[0]) / 2e-6
    solver.configuration.update(anchor)
    np.testing.assert_allclose(jacobian, finite_difference, rtol=1e-6, atol=1e-8)


def test_nonselected_backend_is_bitwise_unchanged(backend):
    macro, solver = backend
    solver.use_world_position_tasks = False
    target, frame = np.array([0.2, -0.3, 0.7]), macro.ids["r_hand"]
    task = solver._convert_tasks((FramePositionTask(frame, target, 240000.0),), solver.configuration.q)[0]
    frame_name, frame_type, _, _, _ = solver._frame_spec(frame)
    original = solver._frame_task(frame_name, frame_type, target, np.sqrt(480000.0))
    assert isinstance(task, mink.FrameTask)
    for method in ("compute_error", "compute_jacobian"):
        np.testing.assert_array_equal(getattr(task, method)(solver.configuration), getattr(original, method)(solver.configuration))
    actual, expected = task.compute_qp_objective(solver.configuration), original.compute_qp_objective(solver.configuration)
    np.testing.assert_array_equal(actual.H, expected.H)
    np.testing.assert_array_equal(actual.c, expected.c)


def test_explicit_blocked_columns_and_full_root_jacobian(backend):
    macro, solver = backend
    solver.use_world_position_tasks = True
    frame, target = macro.ids["r_hand"], np.array([0.2, -0.3, 0.7])
    blocked = np.asarray(macro._qidx_to_vidx(macro.arm_q_indices_r[:2]), dtype=int)
    full, partial = [solver._convert_tasks((FramePositionTask(frame, target, 1.0, indices),), solver.configuration.q)[0] for indices in (None, blocked)]
    expected = full.compute_jacobian(solver.configuration)
    assert np.linalg.norm(expected[:, :6]) > 0.0
    expected[:, solver.pin_v_to_mj_v[blocked]] = 0.0
    np.testing.assert_array_equal(partial.compute_jacobian(solver.configuration), expected)


@pytest.mark.parametrize("dataset,expected", [("HUMOTO", True), ("GRAB", True), ("OMOMO", True), ("LAFAN1", True), ("", False)])
def test_final_only_scope_does_not_depend_on_previous_macro(monkeypatch, dataset, expected):
    macro = SimpleNamespace(stage12_ik=SimpleNamespace(use_world_position_tasks=not expected), q_to_v=np.zeros(1, dtype=int))
    monkeypatch.setattr(final, "_build_ik_tasks", lambda *a, **kw: ([], np.zeros(0, dtype=int)))
    final._solve_frame(np.zeros(1), None, {"L": {"source_dataset": dataset}, "R": None}, {"L": {"arm_idx": []}}, macro, None, np.zeros(1), np.ones(1), frame_idx=0)
    assert macro.stage12_ik.use_world_position_tasks is expected
