import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from retargeting.upper_body_refinement import _target_collision_objects
from motion.scene_reconstruction import reconstruct_scene_with_group_similarity_scaling


class SharedSceneGeometryContractTest(unittest.TestCase):
    def test_complete_mesh_points_share_human_similarity_and_preserve_contacts(self):
        scale, anchor = 0.75, np.asarray([0.3, -0.2, 0.04])
        poses = np.broadcast_to(np.eye(4), (2, 3, 4, 4)).copy()
        poses[0, :, :3, :3] = Rotation.from_euler('z', [0.1, 0.2, 0.3]).as_matrix()
        poses[1, :, :3, :3] = Rotation.from_euler('y', [0.2, 0.3, 0.4]).as_matrix()
        poses[0, :, :3, 3] = [[0.2, -0.1, 0.4], [0.3, -0.2, 0.5], [0.4, -0.2, 0.6]]
        local = np.asarray([[0.03, 0.04, 0.05], [-0.02, 0.01, -0.04]])
        physical_scales = np.asarray([[1.1] * 3, [0.8] * 3])
        contact = np.einsum('tij,j->ti', poses[0, :, :3, :3], local[0]) * physical_scales[0, :, None] + poses[0, :, :3, 3]
        poses[1, :, :3, 3] = contact - np.einsum('tij,j->ti', poses[1, :, :3, :3], local[1]) * physical_scales[1, :, None]
        wrist = np.broadcast_to(np.eye(4), (3, 4, 4)).copy()
        wrist[:, :3, 3] = contact
        source = dict(pelvis_T=wrist, l_wrist_T=wrist, l_tips={'index': wrist}, scene_object_T=poses, scene_object_scale=physical_scales, obj_T=poses[1], obj_scale=physical_scales[1])
        result = reconstruct_scene_with_group_similarity_scaling(source, scene_scale=scale, scene_anchor=anchor)
        for n in range(2):
            transformed = np.einsum('tij,j->ti', result['scene_object_T'][n, :, :3, :3], local[n]) * result['scene_object_demo_scale'][n, :, None] + result['scene_object_T'][n, :, :3, 3]
            np.testing.assert_allclose(transformed, anchor + scale * (contact - anchor), atol=1e-12, rtol=0.)
            np.testing.assert_allclose(transformed, result['l_tips']['index'][:, :3, 3], atol=1e-12, rtol=0.)
        np.testing.assert_array_equal(result['scene_object_scale'], physical_scales)
        np.testing.assert_array_equal(result['scene_object_T'][..., :3, :3], poses[..., :3, :3])
        np.testing.assert_array_equal(source['scene_object_T'], poses)
        np.testing.assert_allclose(result['obj_demo_scale'], scale * physical_scales[1])

    def test_runtime_collision_uses_demo_geometry(self):
        poses = np.broadcast_to(np.eye(4), (2, 4, 4)).copy()
        targets = {'scene_object_poses': poses, 'scene_object_mesh_paths': ['box.obj', 'support.obj'], 'scene_object_names': ['box', 'support'], 'scene_object_scales': [1.0, 2.0], 'scene_object_demo_scales': [0.7, 1.4], 'scene_object_active': [True, True], 'scene_object_auto_unit_scale': [False, False]}
        collision = _target_collision_objects(targets)
        np.testing.assert_allclose([x['scale'] for x in collision], [0.7, 1.4])


if __name__ == '__main__':
    unittest.main()
