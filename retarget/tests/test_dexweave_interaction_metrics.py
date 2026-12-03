import numpy as np
import pytest

from retargeting.upper_body_refinement import source_hand_interaction_active, true_scene_hand_metric_target


def test_interaction_comes_from_source_contacts_not_tracking_mode():
    target = dict(l_contact_truth=np.asarray([0, 0, 0, 0, 1]), r_contact_truth=np.zeros(5), l_position_track_alpha=0., r_position_track_alpha=1.)
    assert source_hand_interaction_active(target, 'L')
    assert not source_hand_interaction_active(target, 'R')
    with pytest.raises(KeyError):
        source_hand_interaction_active({}, 'L')
    with pytest.raises(ValueError, match='binary'):
        source_hand_interaction_active({'l_contact_truth': np.full(5, np.nan)}, 'L')


def test_original_metric_targets_do_not_replace_source_points_with_scaled_points():
    target = {}
    for side in ('l', 'r'):
        target[f'{side}_fingers_tips_true'] = {finger: np.eye(4) for finger in ('thumb', 'index', 'middle', 'ring', 'pinky')}
        target[f'{side}_fingers_chain_true'] = {}
        target[f'{side}_position_track_alpha'] = 0.
        target[f'{side}_fingers_tips_scaled'] = {finger: np.eye(4) + 3. for finger in target[f'{side}_fingers_tips_true']}
    original = true_scene_hand_metric_target(target)
    assert original['l_position_track_alpha'] == 1.
    assert original['l_fingers_tips_true'] is target['l_fingers_tips_true']
    np.testing.assert_array_equal(original['l_fingers_tips_true']['thumb'], np.eye(4))
    assert target['l_position_track_alpha'] == 0.
