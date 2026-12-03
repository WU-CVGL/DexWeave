import numpy as np
import pinocchio as pin
import pytest
from scipy.spatial import cKDTree
from robot.robot_semantics import DEFAULT_G1_DEXTEROUS_URDF
from retargeting.body_retargeting import BodyRetargeter
from retargeting.upper_body_refinement import _build_side_configs, _omomo_distal_surface_workspaces, _annotate_omomo_robot_surface_contacts, _final_driver_indices, _reachable_mimic_couplings, OMOMO_HAND_OBJECT_CONTACT_BAND_M
from solvers.mujoco_mink_ik_solver import PrimitiveCollisionShape, SDFObjectCollisionLimit, SDFObjectCollisionTask


@pytest.fixture(scope='module')
def robot():
    urdf=DEFAULT_G1_DEXTEROUS_URDF
    macro=BodyRetargeter(urdf,use_omomo_material_sdf=True,use_body_object_surface_mesh=True)
    configs=_build_side_configs(macro.model,macro.data,macro,urdf)
    primitives=[]
    for side,cfg in configs.items():
        solver=cfg['solver']
        for finger,fid in solver.tip_ids.items():
            body,point=macro.stage12_ik._body_local_point(fid,solver.tip_local_offsets[finger])
            primitives.append(PrimitiveCollisionShape(f'{side}:{finger}',f'{side.lower()}_hand',body,point,point,0.0,sample_points_local=np.asarray(point)[None]))
    limit=SDFObjectCollisionLimit(macro.stage12_ik.model,primitives,use_omomo_signed_sdf=True)
    clouds=_omomo_distal_surface_workspaces(limit,macro,configs)
    return macro,configs,limit,clouds


def test_workspace_covers_random_fk_to_contact_band_and_keeps_exact_mimics(robot):
    macro,configs,_,clouds=robot; rng=np.random.default_rng(11)
    for side,cfg in configs.items():
        solver=cfg['solver']
        for finger,cloud in clouds[side].items():
            drivers=_final_driver_indices(solver,(finger,)); couplings=_reachable_mimic_couplings(cfg['mimic_couplings'],drivers)
            tree=cKDTree(cloud['points_local'])
            for _ in range(30):
                q=macro._project_finger_mimics(pin.neutral(macro.model));q[drivers]=rng.uniform(macro.mimic_feasible_lower[drivers],macro.mimic_feasible_upper[drivers])
                for source,target,multiplier,offset in couplings:q[target]=multiplier*q[source]+offset
                np.testing.assert_array_equal(q,macro._project_finger_mimics(q))
                pin.forwardKinematics(macro.model,macro.data,q);pin.updateFramePlacements(macro.model,macro.data)
                point=macro.data.oMf[int(cfg['hand_id'])].inverse().act(macro.data.oMf[solver.tip_ids[finger]].act(solver.tip_local_offsets[finger]))
                assert tree.query(point)[0] <= OMOMO_HAND_OBJECT_CONTACT_BAND_M/2+1e-10


def test_neutral_distant_finger_gets_contact_from_its_physical_reach_without_source_hand(robot):
    macro,configs,limit,clouds=robot;q=macro._project_finger_mimics(pin.neutral(macro.model))
    pin.forwardKinematics(macro.model,macro.data,q);pin.updateFramePlacements(macro.model,macro.data)
    cfg=configs['L']; hand=macro.data.oMf[int(cfg['hand_id'])]
    solver=cfg['solver'];neutral=hand.inverse().act(macro.data.oMf[solver.tip_ids['index']].act(solver.tip_local_offsets['index']))
    cloud=clouds['L']['index']['points_local'];center=hand.act(cloud[int(np.argmax(np.linalg.norm(cloud-neutral,axis=1)))])
    class Sphere:
        def omomo_signed_distance_world(self,points):return np.linalg.norm(points-center,axis=1)-0.004
    obj=dict(name='object',sdf=Sphere())
    neutral_world=hand.act(neutral)
    assert float(Sphere().omomo_signed_distance_world(neutral_world[None])[0]) > 0.03
    limit.set_objects=lambda objects:setattr(limit,'_objects',list(objects))
    sequence=[{side:dict(collision_objects=(obj,)) for side in configs} for _ in range(12)]
    _annotate_omomo_robot_surface_contacts(sequence,limit,macro,np.repeat(q[None],12,axis=0),configs)
    assert all('index' in frame['L']['contact_fingers'] for frame in sequence)
    assert len({frame['L']['surface_witness_sample_by_finger']['index'] for frame in sequence})==1


def test_surface_attraction_queries_the_fixed_witness_outside_collision_band(robot):
    macro,_,limit,_=robot
    class Plane:
        def omomo_signed_distance_world(self,points,need_gradient=False):
            distance=2.0*np.asarray(points)[:,0]+1.0
            return (distance,np.tile([2.0,0,0],(len(points),1))) if need_gradient else distance
    limit._objects=[dict(name='plane',sdf=Plane())]
    limit._surface_target_objects=np.zeros((1,len(limit.primitives)),dtype=bool)
    limit.set_surface_targets([dict(primitive_index=0,object_names=('plane',),sample_index=0,target_distance=0.0)])
    task=SDFObjectCollisionTask(limit,np.ones(len(limit.primitives)),aggregate_per_primitive=True,objective_mode='surface')
    configuration=macro.stage12_ik.configuration
    error=task.compute_error(configuration)
    assert np.isfinite(error).all() and abs(error[0])>0.02
    assert np.linalg.norm(task.compute_jacobian(configuration)[0])>0.0
