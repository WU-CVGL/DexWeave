import copy
import json
from types import SimpleNamespace
import numpy as np
import pinocchio as pin
import pytest
import main_pipeline as pipeline
from robot.robot_semantics import DEFAULT_G1_DEXTEROUS_URDF, load_robot_semantics
from motion.scene_reachability import SCENE_SCALING_POLICY, SOURCE_FINGERTIP_CONTACT_CONTRACT, SOURCE_INTERMIMIC_CONTACT_CONTRACT, arm_chain_reach_upper_bound, scene_reachability_report, validate_scene_scaling_decision


@pytest.fixture(scope='module')
def robot():
    urdf = DEFAULT_G1_DEXTEROUS_URDF; model = pin.buildModelFromUrdf(urdf, pin.JointModelFreeFlyer())
    return model, load_robot_semantics(urdf, model)

def exterior_targets(robot, frames=20):
    model, semantics = robot; data = model.createData(); pin.framesForwardKinematics(model, data, pin.neutral(model))
    torso = data.oMf[model.getFrameId(semantics.require_frame('torso'))]
    target = {'torso_ref': torso.homogeneous.copy()}
    for side in ('l', 'r'):
        root = model.getJointId(semantics.require_joint_group(side + '_arm')[0]); wrist = np.eye(4)
        wrist[:3, 3] = data.oMi[root].translation + [arm_chain_reach_upper_bound(model, semantics, side) + .02, 0., 0.]
        target[side + '_wrist_ref'] = wrist
    return [copy.deepcopy(target) for _ in range(frames)]

def report(robot, targets, contacts):
    return scene_reachability_report(targets, *robot, contacts, source_contact_contract=SOURCE_FINGERTIP_CONTACT_CONTRACT, dt=.02, min_duration_s=4./30.)

def test_near_only_exterior_points_do_not_resize(robot):
    targets = exterior_targets(robot)
    result = report(robot, targets, {side: np.zeros(20, dtype=bool) for side in ('L', 'R')})
    assert not result['resize_required']
    assert result['sides']['l']['max_requested_distance_m'] > result['sides']['l']['reach_upper_bound_m']
    assert result['sides']['l']['interaction_frames'] == 0

def test_only_seven_contiguous_actual_contact_exterior_frames_trigger(robot):
    contacts = {'L': np.r_[np.zeros(3, bool), np.ones(7, bool), np.zeros(10, bool)], 'R': np.r_[np.zeros(3, bool), np.ones(6, bool), np.zeros(11, bool)]}
    result = report(robot, exterior_targets(robot), contacts)
    assert result['resize_required'] and result['min_frames'] == 7
    assert result['sides']['l']['intervals'] == [[3, 10]] and result['sides']['r']['intervals'] == []

@pytest.mark.parametrize('contact', (np.ones(20), {'alpha': np.ones(20)}))
def test_optimization_alpha_is_not_a_source_contact_contract(robot, contact):
    with pytest.raises(ValueError, match='boolean source contact'):
        report(robot, exterior_targets(robot), {'L': contact, 'R': contact})

def test_old_or_unspecified_source_contract_reports_are_rejected(robot):
    current = report(robot, exterior_targets(robot), {side: np.zeros(20, bool) for side in ('L', 'R')})
    meta = dict(scene_scaled_requested=True, scene_scaled_effective=False, scene_scaling_policy=SCENE_SCALING_POLICY, scene_reachability_report=json.dumps(current))
    assert not validate_scene_scaling_decision(meta, requested=True)
    for value in ({**current, 'contract': 'sustained_contact_outside_complete_urdf_arm_chain_at_torso_target_v2'}, {key: value for key, value in current.items() if key != 'source_contact_contract'}):
        with pytest.raises(ValueError, match='disagrees'):
            validate_scene_scaling_decision({**meta, 'scene_reachability_report': json.dumps(value)}, requested=True)

def test_reachable_fk_and_rigid_world_transform_stay_valid(robot, monkeypatch):
    model, semantics = robot; data = model.createData(); torso_id = model.getFrameId(semantics.require_frame('torso')); rng = np.random.default_rng(49); targets = []
    for _ in range(100):
        q = pin.neutral(model); q[7:] = rng.uniform(model.lowerPositionLimit[7:], model.upperPositionLimit[7:]); pin.framesForwardKinematics(model, data, q)
        target = {'torso_ref': data.oMf[torso_id].homogeneous.copy(), **{side + '_wrist_ref': data.oMf[model.getFrameId(semantics.require_frame(side + '_hand'))].homogeneous.copy() for side in ('l', 'r')}}
        targets.extend([target] * 7)
    contacts = {side: np.ones(len(targets), bool) for side in ('L', 'R')}; result = report(robot, targets, contacts)
    assert not result['resize_required']
    transform = pin.SE3(pin.exp3(np.array([.3, -.5, .4])), np.array([2., -1., .7])).homogeneous
    moved = [{key: transform @ value for key, value in target.items()} for target in targets]
    shifted = report(robot, moved, contacts)
    for side in ('l', 'r'): np.testing.assert_allclose(result['sides'][side]['max_requested_distance_m'], shifted['sides'][side]['max_requested_distance_m'], atol=1e-12)
    neutral = pin.neutral(model)
    for _ in range(5):
        seed = neutral.copy()
        for side in ('l', 'r'):
            for name in semantics.require_joint_group(side + '_arm'):
                joint = model.joints[model.getJointId(name)]; seed[joint.idx_q] = rng.uniform(model.lowerPositionLimit[joint.idx_q], model.upperPositionLimit[joint.idx_q])
        monkeypatch.setattr(pin, 'neutral', lambda model: seed.copy())
        assert report(robot, targets, contacts) == result

@pytest.mark.parametrize('dataset', ('humoto', 'grab', 'omomo'))
def test_preflight_reads_source_truth_without_optimization_modes(monkeypatch, dataset):
    full = {'source_dataset': dataset.upper(), 'pelvis_T': np.repeat(np.eye(4)[None], 9, axis=0), 'scene_object_names': ['object'], 'intermimic_contact_labels_52': np.zeros((9, 52), bool)}
    full['intermimic_contact_labels_52'][0, 17] = True
    full['intermimic_contact_labels_52'][1, 32] = True
    full['intermimic_contact_labels_52'][2, 36] = True
    full['intermimic_contact_labels_52'][3, 50] = True
    full['intermimic_contact_labels_52'][4, 0] = True
    monkeypatch.setattr(pipeline, 'retime_sequence_data', lambda data, **kw: (copy.deepcopy(data), np.arange(9, dtype=float)))
    monkeypatch.setattr(pipeline, '_resolve_scene_object_mesh_paths', lambda *args: ['mesh'])
    monkeypatch.setattr(pipeline.ReferenceTargetBuilder, 'dedicated_wrist_axis_map', lambda dataset: None)
    scaler = SimpleNamespace(model=object(), semantics=object(), generate_target_frame=lambda frame: {})
    constructor = lambda *args, **kwargs: scaler
    constructor.dedicated_wrist_axis_map = lambda dataset: None
    monkeypatch.setattr(pipeline, "ReferenceTargetBuilder", constructor)
    monkeypatch.setattr(pipeline, 'build_environment_pipeline_frame', lambda data, frame, **kw: frame)
    monkeypatch.setattr(pipeline, 'build_omomo_pipeline_frame', lambda data, frame, **kw: frame)
    def forbidden(*args, **kwargs): raise AssertionError('Optimization/proximity mode selection was called by preflight')
    monkeypatch.setattr(pipeline, 'infer_sequence_contact_side_mode_tracks', forbidden)
    monkeypatch.setattr(pipeline, '_build_object_metadata', lambda *args: {'source': 'original'})
    def attach(payload, targets, **kwargs):
        assert dataset != 'omomo' and payload == {'source': 'original'}
        for index, target in enumerate(targets):
            assert target['source_dataset'] == dataset.upper()
            for side in ('l', 'r'): target[side + '_contact_truth'] = np.array([float(index in (2, 3))])
    monkeypatch.setattr(pipeline, '_attach_multi_object_contact_payload', attach)
    captured = {}
    def capture(targets, model, semantics, contacts, **options): captured.update(contacts=contacts, options=options); return {'resize_required': False}
    monkeypatch.setattr(pipeline, 'scene_reachability_report', capture)
    pipeline._preflight_scene_scaling(full, full, urdf='robot', root='source', seq='sequence')
    expected = SOURCE_INTERMIMIC_CONTACT_CONTRACT if dataset == 'omomo' else SOURCE_FINGERTIP_CONTACT_CONTRACT
    assert captured['options']['source_contact_contract'] == expected
    for side, indices in (('L', [0, 1] if dataset == 'omomo' else [2, 3]), ('R', [2, 3])):
        np.testing.assert_array_equal(np.flatnonzero(captured['contacts'][side]), indices)

def test_source_contact_threshold_and_minimum_duration_match_existing_truth():
    assert np.isclose(pipeline.CONTACT_THRESHOLD_M, .03) and pipeline.contact_min_run(50.) == 5
    np.testing.assert_array_equal(pipeline._remove_short_runs(np.r_[np.ones(4, bool), np.zeros(2, bool), np.ones(5, bool)][:, None], min_run=5)[:, 0], np.r_[np.zeros(6, bool), np.ones(5, bool)])
