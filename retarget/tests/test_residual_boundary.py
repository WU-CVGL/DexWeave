"""Accepted floating point contact residuals cannot accumulate across solves."""
import numpy as np
import pinocchio as pin
from robot.robot_semantics import DEFAULT_G1_DEXTEROUS_URDF
from retargeting.body_retargeting import BodyRetargeter
from solvers.mujoco_mink_ik_solver import COLLISION_FEASIBILITY_COMPARISON_EPSILON_M
from solvers.task_ik_solver import LinearVelocityTask

def test_repeated_solves_keep_one_fixed_numerical_boundary(monkeypatch):
    macro = BodyRetargeter(DEFAULT_G1_DEXTEROUS_URDF)
    backend = macro.stage12_ik; seed = pin.neutral(macro.model)
    joint = macro.model.joints[macro.model.getJointId('right_shoulder_pitch_joint')]
    v, qidx = int(joint.idx_v), int(joint.idx_q)
    mv, mq = int(backend.pin_v_to_mj_v[v]), int(backend.pin_q_to_mj_q[qidx])
    origin = float(backend.pin_to_mj_q(seed)[mq]); tolerance = 1e-5
    class Boundary:
        allow_initial_infeasibility = True
        nonlinear_feasibility_tolerance = tolerance
        use_first_verified_feasible_backtracking = True
        configuration_velocity_indices = np.array([mv])
        def margins(self, configuration): return np.array([-tolerance-(float(configuration.q[mq])-origin)])
        nonlinear_feasibility_margins = margins
    limit = Boundary(); velocity = np.zeros(backend.model.nv); velocity[mv] = .001/backend.dt
    monkeypatch.setattr("solvers.mujoco_mink_ik_solver.solve_collision_envelope_ik", lambda *args, **kwargs: velocity.copy())
    task = LinearVelocityTask(np.array([v]), np.array([1.]), np.array([1.]))
    for _ in range(8):
        result = backend.solve(seed, (task,), active_v_indices=np.array([v]), max_iters=1, max_step=.1, feasibility_limits=(limit,))
        assert result.success, result.message
        backend.configuration.update(backend.pin_to_mj_q(result.x))
        assert limit.margins(backend.configuration)[0] >= -(tolerance+COLLISION_FEASIBILITY_COMPARISON_EPSILON_M)
        seed = result.x
