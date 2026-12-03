"""Free-hand shape must not chase a rigid displacement used for body clearance."""
import numpy as np
import pytest
from retargeting.upper_body_refinement import _build_ik_tasks
from solvers.task_ik_solver import FramePointTask, FrameRelativePointTask

def tip_tasks(alpha, shift):
    local = np.array([.09, .02, -.01]); world = local+shift
    target = dict(length_scale=.1, hand_id=1, source_dataset='HUMOTO', arm_tracking_frame='world', target_alpha=alpha, tip_entries=[dict(finger='thumb', fid=2, local_offset=np.zeros(3), target_world=world.copy(), target_local=local.copy())], chain_entries=(), palm_local=np.zeros(3), palm_ref_world=None, wrist_ref_world=None, elbow_ref_world=None, semantic_basis_local=np.eye(3), R_sem_world=np.eye(3))
    cfg = dict(arm_idx=np.zeros(0, dtype=int), primary_idx=np.zeros(0, dtype=int), torso_id=0)
    tasks, _ = _build_ik_tasks(np.zeros(3), None, {'L': target}, {'L': cfg}, None, np.full(3, -1.), np.ones(3), np.arange(3))
    np.testing.assert_array_equal(target['tip_entries'][0]['target_world'], world)
    return [task for task in tasks if isinstance(task, (FramePointTask, FrameRelativePointTask))]

def test_noninteraction_shape_target_is_invariant_to_rigid_hand_placement():
    first, shifted = tip_tasks(0., np.zeros(3)), tip_tasks(0., np.array([.04, -.02, .01]))
    assert len(first) == len(shifted) == 1
    assert isinstance(first[0], FrameRelativePointTask)
    np.testing.assert_array_equal(first[0].target_local, shifted[0].target_local)

def test_interaction_uses_the_original_world_point():
    tasks = tip_tasks(1., np.array([.04, -.02, .01]))
    assert len(tasks) == 1 and isinstance(tasks[0], FramePointTask)
    np.testing.assert_allclose(tasks[0].target, [.13, 0., 0.])

@pytest.mark.parametrize('endpoint', [0., 1.])
def test_task_weights_are_continuous_at_mode_endpoints(endpoint):
    epsilon = 1e-6
    boundary = tip_tasks(endpoint, np.zeros(3))
    inside = tip_tasks(epsilon if endpoint == 0. else 1.-epsilon, np.zeros(3))
    active = next(task for task in inside if isinstance(task, type(boundary[0])))
    inactive = next(task for task in inside if not isinstance(task, type(boundary[0])))
    assert abs(active.weight/boundary[0].weight-1.) < 3*epsilon
    assert inactive.weight/boundary[0].weight < 2*epsilon**2
