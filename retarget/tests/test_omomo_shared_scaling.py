import json
import numpy as np
import pytest
from dataset_loader.omomo_loader import reconstruct_shared_scene_for_robot
from motion.scene_reconstruction import GROUP_SIMILARITY_SCALING_CONTRACT
from motion.scene_reachability import SCENE_SCALING_POLICY, REACHABILITY_CONTRACT, SOURCE_INTERMIMIC_CONTACT_CONTRACT, validate_scene_scaling_decision
from test_omomo_scene_reconstruction import OmomoSceneReconstructionTest


def test_omomo_all_points_and_articulated_object_parts_share_one_similarity():
    source = OmomoSceneReconstructionTest()._sequence()
    result = reconstruct_shared_scene_for_robot(source, target_robot_height_m=1.32)
    scale, anchor = result['scene_scale'], result['omomo_scene_scale_anchor']
    assert result['scene_reconstruction_contract'] == GROUP_SIMILARITY_SCALING_CONTRACT
    for key in ('pelvis_T','l_wrist_T','r_wrist_T','l_palm_T','r_palm_T','scene_object_T','obj_T','obj_bottom_T'):
        if key in source:
            np.testing.assert_allclose(result[key][..., :3, 3], anchor+scale*(source[key][..., :3, 3]-anchor), atol=1e-12)
            np.testing.assert_array_equal(result[key][..., :3, :3],source[key][..., :3, :3])
    np.testing.assert_allclose(result['intermimic_joints_52'], anchor+scale*(source['intermimic_joints_52']-anchor), atol=1e-12)
    np.testing.assert_array_equal(result['scene_object_scale'],source['scene_object_scale'])
    np.testing.assert_allclose(result['scene_object_demo_scale'],scale*source['scene_object_scale'])
    # Surface points must commute with a change of object mesh origin.
    offset = np.array([0.2,-0.1,0.3])
    before = source['scene_object_T'][..., :3,3] + np.einsum('...ij,j->...i',source['scene_object_T'][..., :3,:3],offset)*source['scene_object_scale'][...,None]
    after = result['scene_object_T'][..., :3,3] + np.einsum('...ij,j->...i',result['scene_object_T'][..., :3,:3],offset)*result['scene_object_demo_scale'][...,None]
    np.testing.assert_allclose(after,anchor+scale*(before-anchor),atol=1e-12)


@pytest.mark.parametrize('effective',[False,True])
def test_omomo_readers_accept_the_saved_actual_decision(effective):
    from utils.rerun_visualizer import _rerun_scene_scaled_contract
    metadata = dict(scene_scaled_requested=True,scene_scaled_effective=np.array(effective),scene_scaling_policy=SCENE_SCALING_POLICY,scene_reachability_report=json.dumps(dict(contract=REACHABILITY_CONTRACT,source_contact_contract=SOURCE_INTERMIMIC_CONTACT_CONTRACT,resize_required=effective)))
    assert validate_scene_scaling_decision(metadata,requested=True) is effective
    assert _rerun_scene_scaled_contract(metadata,dataset='OMOMO') is effective
