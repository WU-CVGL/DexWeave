"""Scene-side initialization must be invariant to the solver world frame."""
import copy
import numpy as np
from scipy.spatial.transform import Rotation
from main_pipeline import _apply_world_transform_to_targets


def test_source_and_retarget_pelvis_displacement_is_world_covariant():
    source = np.array([1.3, -.7, .65])
    pelvis = np.eye(4); pelvis[:3, 3] = source - [0., 0., .1]
    target = dict(pelvis_data=source.copy(), pelvis_gt=pelvis.copy(), pelvis_ref=pelvis.copy())
    transform = np.eye(4); transform[:3, :3] = Rotation.from_euler('zyx', [.8, .3, -.2]).as_matrix(); transform[:3, 3] = [2., -1., .4]
    transformed = copy.deepcopy(target)
    _apply_world_transform_to_targets([transformed], transform)
    np.testing.assert_allclose(transformed['pelvis_data'] - transformed['pelvis_ref'][:3, 3], transform[:3, :3] @ (source - pelvis[:3, 3]), rtol=0., atol=1e-14)
    np.testing.assert_allclose(transformed['pelvis_gt'], transform @ pelvis, rtol=0., atol=1e-14)
    _apply_world_transform_to_targets([transformed], np.linalg.inv(transform))
    for key in target: np.testing.assert_allclose(transformed[key], target[key], rtol=0., atol=1e-14)
    np.testing.assert_array_equal(target['pelvis_data'], source)
