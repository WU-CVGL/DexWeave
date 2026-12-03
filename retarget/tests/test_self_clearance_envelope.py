"""A max-clearance linearization must include both sides of a contact corner."""
import mink
import mujoco
import numpy as np
import pytest
from solvers.mujoco_mink_ik_solver import MujocoGeomSelfCollisionTask, solve_collision_envelope_ik

@pytest.mark.parametrize('duplicates', [1, 3, 10])
def test_same_worst_depth_objective_at_simultaneous_contacts(duplicates):
    model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body><joint type="slide"/><geom type="sphere" size=".01" mass="1"/></body></worldbody></mujoco>')
    configuration = mink.Configuration(model)
    class Collision:
        detection_distance = 1.
        group_pairs = (('hand', 'body'),)
        _evaluated = np.ones(2*duplicates, dtype=bool)
        _group_slot_by_pair_slot = np.zeros(2*duplicates, dtype=int)
        _minimum_group_distances = _target_group_distances = np.zeros(1)
        def _update_cache(self, configuration):
            self._distances = np.tile([-.01-configuration.q[0], -.01+configuration.q[0]], duplicates)
            self._group_active_pair_slots = np.array([int(np.argmin(self._distances))])
        def _distance_jacobian(self, configuration, slot):
            return np.array([-1. if slot % 2 == 0 else 1.])
        def pair_margin_jacobian(self, configuration, slots):
            return np.asarray([self._distance_jacobian(configuration, int(slot)) for slot in slots])
        def margins(self, configuration):
            self._update_cache(configuration); return np.array([self._distances.min()])
        physical_margins = margins
    collision = Collision(); collision.model = model
    clearance = MujocoGeomSelfCollisionTask(collision)
    tracking = mink.PostureTask(model, cost=1.); tracking.set_target(np.array([.02]))
    velocity = solve_collision_envelope_ik(configuration, [tracking, clearance], .02, 'daqp', damping=0., limits=[])
    # min 1/2*(x-.02)^2 + 1/2*(.01+abs(x))^2 has the unique solution x=.005.
    np.testing.assert_allclose(.02*velocity, [.005], atol=1e-9)
    before = .5*.02**2+.5*.01**2
    after = .5*(.005-.02)**2+.5*(.01+.005)**2
    assert after < before

def test_non_collision_problem_is_unchanged():
    model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body><joint type="slide"/><geom type="sphere" size=".01" mass="1"/></body></worldbody></mujoco>')
    configuration = mink.Configuration(model)
    task = mink.PostureTask(model, cost=2.); task.set_target(np.array([.02]))
    expected = mink.solve_ik(configuration, [task], .02, 'daqp', damping=.5, limits=[])
    actual = solve_collision_envelope_ik(configuration, [task], .02, 'daqp', damping=.5, limits=[])
    np.testing.assert_array_equal(actual, expected)
