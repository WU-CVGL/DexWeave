"""Native complete-contact expansion must preserve the scalar solver's exact arrays."""
from types import SimpleNamespace

import mink
import mujoco
import numpy as np
import trimesh

from solvers.mujoco_mink_ik_solver import ObjectCollisionEnvelopeTask, MujocoGeomObjectCollisionLimit


def test_complete_contact_batch_preserves_scalar_arrays_across_motion():
    model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body pos=".035 0 0"><freejoint/><geom type="sphere" size=".02" mass="1"/></body><body pos="-.03725 .013 .004"><freejoint/><geom type="sphere" size=".02" mass="1"/></body><body pos="0 0 0"><freejoint/><geom type="sphere" size=".02" mass="1"/></body></worldbody></mujoco>')
    configuration = mink.Configuration(model)
    mesh = trimesh.creation.box(extents=(.08, .12, .1))
    source = SimpleNamespace(model=model, _objects=[dict(name='box', sdf=SimpleNamespace(mesh=mesh), pose=np.eye(4), scale=1.)])
    geometry = MujocoGeomObjectCollisionLimit(model, {0:'left', 1:'right', 2:'unweighted'}, source)
    geometry.sync_objects(); geometry.set_enabled_groups({'left', 'right', 'unweighted'})
    sampled = SimpleNamespace(model=model, aggregate_per_primitive=False, normalize_groups=True, _row_groups=np.array(['left','left','right','unweighted']), cost=np.array([3.,4.,2.,0.]), compute_error=lambda _:np.array([-.01,-.03,-.04,-.5]), compute_jacobian=lambda _:np.random.default_rng(89).normal(size=(4,model.nv)))
    task = ObjectCollisionEnvelopeTask(sampled, geometry)
    near_rows = None
    for offset in (0., .007, .5, 0.):
        q = model.qpos0.copy(); q[[0,7,14]] += offset; configuration.update(q)
        actual = task.linearized_clearance_envelope(configuration)
        errors = sampled.compute_error(configuration); sample_jacobian = sampled.compute_jacobian(configuration)
        margins, groups, jacobian = [], [], []
        for group, rows in enumerate(task.sample_rows):
            norm = np.linalg.norm(sampled.cost[rows]*errors[rows]); margins.append(-norm); groups.append(group)
            jacobian.append(-np.einsum('i,ij->j', np.square(sampled.cost[rows])*errors[rows], sample_jacobian[rows])/norm)
        for row, contacts in geometry._contact_features.items():
            geom_id = int(geometry._pair_geom_ids[row]); name = geometry.geom_groups[geom_id]
            if name not in task.group_indices: continue
            group = task.group_indices[name]
            for distance, point, normal in zip(*contacts):
                jp, jr = np.zeros((3,model.nv)), np.zeros((3,model.nv))
                mujoco.mj_jac(model, configuration.data, jp, jr, point, int(model.geom_bodyid[geom_id]))
                margins.append(task.group_costs[group]*distance); groups.append(group)
                jacobian.append(task.group_costs[group]*(normal.reshape(1,3)@jp).reshape(model.nv))
        expected = (np.asarray(jacobian), np.asarray(margins), np.asarray(groups), np.ones(len(task.groups)))
        for value, reference in zip(actual, expected):
            assert value.shape == reference.shape and value.dtype == reference.dtype
            assert value.tobytes() == reference.tobytes()
        expected_error = np.zeros(len(task.groups)); np.minimum.at(expected_error, expected[2], expected[1])
        assert task.compute_error(configuration).tobytes() == expected_error.tobytes()
        if offset == 0.:
            assert len(actual[1]) > len(task.groups)
            if near_rows is None: near_rows = actual[1].copy()
            else: assert near_rows.tobytes() == actual[1].tobytes()
        elif offset == .5: assert len(actual[1]) == len(task.groups)
