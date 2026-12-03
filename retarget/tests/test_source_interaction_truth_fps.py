from copy import deepcopy
from unittest.mock import patch

import numpy as np

from main_pipeline import _attach_multi_object_contact_payload


class SurfaceSDF:
    def __init__(self, *args, **kwargs):
        pass

    def update_pose(self, pose):
        pass

    def unsigned_surface_query_world(self, points, need_nearest):
        return np.zeros(len(points)), np.asarray(points), np.zeros_like(points)


def test_source_contact_minimum_duration_uses_actual_fps_without_changing_default(tmp_path):
    mesh = tmp_path / 'surface.obj'
    mesh.touch()
    count = 3
    poses = {finger: np.eye(4) for finger in ('thumb', 'index', 'middle', 'ring', 'pinky')}
    chain = {finger: {joint: np.eye(4) for joint in ('j1', 'j2', 'j3')} for finger in poses}
    targets = [{**{f'{side}_fingers_tips_true': poses for side in ('l', 'r')}, **{f'{side}_fingers_chain_true': chain for side in ('l', 'r')}, 'source_dataset': 'HUMOTO'} for _ in range(count)]
    payload = {'scene_object_names': np.asarray(['surface']), 'scene_object_mesh_paths': np.asarray([str(mesh)]), 'scene_object_pos': np.zeros((1, count, 3)), 'scene_object_quat': np.tile([0., 0., 0., 1.], (1, count, 1)), 'scene_object_scale': np.ones((1, count)), 'scene_object_demo_scale': np.ones((1, count)), 'scene_object_active': np.ones((1, count), dtype=bool), 'scene_object_auto_unit_scale': np.zeros(1, dtype=bool)}
    outputs = []
    with patch("geometry.humoto_object_sdf.HumotoMeshSDF", SurfaceSDF):
        for options in ({}, {'fps': 50.0}, {'fps': 30.0}):
            current_payload, current_targets = deepcopy(payload), deepcopy(targets)
            _attach_multi_object_contact_payload(current_payload, current_targets, **options)
            outputs.append(current_payload)
    for side in ('left', 'right'):
        np.testing.assert_array_equal(outputs[0][f'contact_truth_{side}'], outputs[1][f'contact_truth_{side}'])
        assert not np.any(outputs[1][f'contact_truth_{side}'])
        assert np.all(outputs[2][f'contact_truth_{side}'])
