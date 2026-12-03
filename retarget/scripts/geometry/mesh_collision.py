


"""Shared MuJoCo self-collision pair selection and robot link grouping."""

import mujoco
import numpy as np

from robot.robot_semantics import dexterous_finger_identity


def _link_group(name: str) -> str:
    """Map a link name to one physical link assembly."""
    n = name.lower()
    # Fingers before generic base handling, e.g. left_thumb_1.
    if dexterous_finger_identity(n) is not None or any(k in n for k in ['thumb', 'index', 'middle', 'ring', 'pinky', 'little']):
        return 'finger'

    if 'pelvis' in n or 'pelvis_contour' in n or n == 'base_link' or n.endswith('/base_link') or 'imu_in_pelvis' in n:
        return 'pelvis'

    if 'head' in n:
        return 'head'

    if any(k in n for k in ['torso', 'waist', 'logo', 'd435', 'mid360', 'imu_in_torso']):
        return 'torso'

    if ('left' in n or n.startswith('l_')) and any(k in n for k in ['hip', 'thigh']):
        return 'l_hip'
    if ('left' in n or n.startswith('l_')) and 'knee' in n:
        return 'l_knee'
    if ('left' in n or n.startswith('l_')) and any(k in n for k in ['ankle', 'foot']):
        return 'l_foot'

    if ('right' in n or n.startswith('r_')) and any(k in n for k in ['hip', 'thigh']):
        return 'r_hip'
    if ('right' in n or n.startswith('r_')) and 'knee' in n:
        return 'r_knee'
    if ('right' in n or n.startswith('r_')) and any(k in n for k in ['ankle', 'foot']):
        return 'r_foot'

    if ('left' in n or n.startswith('l_')) and 'shoulder' in n:
        return 'l_shoulder'
    if ('left' in n or n.startswith('l_')) and 'elbow' in n:
        return 'l_elbow'
    if ('left' in n or n.startswith('l_')) and any(k in n for k in ['wrist', 'hand']):
        return 'l_hand'

    if ('right' in n or n.startswith('r_')) and 'shoulder' in n:
        return 'r_shoulder'
    if ('right' in n or n.startswith('r_')) and 'elbow' in n:
        return 'r_elbow'
    if ('right' in n or n.startswith('r_')) and any(k in n for k in ['wrist', 'hand']):
        return 'r_hand'
    return n


_ADJACENT_MECHANICAL_GROUPS = frozenset(
    frozenset(pair)
    for pair in (
        ('pelvis', 'torso'),
        ('torso', 'head'),
        ('pelvis', 'l_hip'), ('pelvis', 'r_hip'),
        ('l_hip', 'l_knee'), ('r_hip', 'r_knee'),
        ('l_knee', 'l_foot'), ('r_knee', 'r_foot'),
        ('l_shoulder', 'l_elbow'), ('r_shoulder', 'r_elbow'),
        ('l_elbow', 'l_hand'), ('r_elbow', 'r_hand'),
    )
)


def mujoco_emittable_self_collision_pairs(model, geom_ids) -> frozenset[tuple[int, int]]:
    """Return geom pairs admitted by MuJoCo's own collision-selection rules."""
    selected = tuple(sorted({int(geom_id) for geom_id in geom_ids}))
    if any(geom_id < 0 or geom_id >= int(model.ngeom) for geom_id in selected):
        raise ValueError("Self-collision geom id is outside the MuJoCo model")
    selected_set = set(selected)
    explicit_pairs = {
        tuple(sorted((int(model.pair_geom1[pair_id]), int(model.pair_geom2[pair_id]))))
        for pair_id in range(int(model.npair))
        if int(model.pair_geom1[pair_id]) in selected_set and int(model.pair_geom2[pair_id]) in selected_set
    }
    excluded_signatures = {int(signature) for signature in np.asarray(model.exclude_signature, dtype=int).reshape(-1)}
    filter_parent = not bool(int(model.opt.disableflags) & int(mujoco.mjtDisableBit.mjDSBL_FILTERPARENT))
    pairs = set(explicit_pairs)
    for slot, geom_a in enumerate(selected):
        body_a = int(model.body_weldid[int(model.geom_bodyid[geom_a])])
        for geom_b in selected[slot + 1:]:
            pair = (geom_a, geom_b)
            if pair in explicit_pairs or int(mujoco.mj_maxContact(model, geom_a, geom_b, -1)) <= 0:
                continue
            body_b = int(model.body_weldid[int(model.geom_bodyid[geom_b])])
            if body_a == body_b or (int(model.body_dofnum[body_a]) == 0 and int(model.body_dofnum[body_b]) == 0):
                continue
            parent_a = int(model.body_weldid[int(model.body_parentid[body_a])])
            parent_b = int(model.body_weldid[int(model.body_parentid[body_b])])
            if filter_parent and (parent_a == body_b or parent_b == body_a):
                continue
            if not ((int(model.geom_contype[geom_a]) & int(model.geom_conaffinity[geom_b])) or (int(model.geom_contype[geom_b]) & int(model.geom_conaffinity[geom_a]))):
                continue
            if (min(body_a, body_b) << 16) + max(body_a, body_b) in excluded_signatures:
                continue
            pairs.add(pair)
    return frozenset(pairs)


def mujoco_self_collision_pairs(model, geom_ids) -> frozenset[tuple[int, int]]:
    """Return non-structural robot self-collision pairs from MuJoCo geometry."""
    selected = tuple(sorted({int(geom_id) for geom_id in geom_ids}))
    if any(geom_id < 0 or geom_id >= int(model.ngeom) for geom_id in selected):
        raise ValueError("Self-collision geom id is outside the MuJoCo model")
    body_cluster = np.full((int(model.nbody),), -1, dtype=int)
    cluster_parent: dict[int, int] = {}
    body_cluster[0] = 0
    for body_id in range(1, int(model.nbody)):
        parent_body = int(model.body_parentid[body_id])
        parent_cluster = int(body_cluster[parent_body])
        if parent_cluster < 0:
            raise ValueError(f"MuJoCo body topology is not parent-before-child at body {body_id}")
        if int(model.body_jntnum[body_id]) == 0:
            body_cluster[body_id] = parent_cluster
        else:
            body_cluster[body_id] = body_id
            cluster_parent[body_id] = parent_cluster
    cluster_names = {cluster: mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, cluster) or "" for cluster in set(int(value) for value in body_cluster if int(value) > 0)}
    cluster_finger = {cluster: dexterous_finger_identity(name) for cluster, name in cluster_names.items()}
    cluster_group = {cluster: _link_group(name) for cluster, name in cluster_names.items()}
    pairs = set()
    for slot, geom_a in enumerate(selected):
        cluster_a = int(body_cluster[int(model.geom_bodyid[geom_a])])
        for geom_b in selected[slot + 1:]:
            cluster_b = int(body_cluster[int(model.geom_bodyid[geom_b])])
            finger_a, finger_b = cluster_finger.get(cluster_a), cluster_finger.get(cluster_b)
            group_a, group_b = cluster_group.get(cluster_a), cluster_group.get(cluster_b)
            same_hand_fingers = finger_a is not None and finger_b is not None and finger_a[0] == finger_b[0]
            adjacent_mechanical_groups = finger_a is None and finger_b is None and (group_a == group_b or frozenset((group_a, group_b)) in _ADJACENT_MECHANICAL_GROUPS)
            if cluster_a == cluster_b or cluster_parent.get(cluster_a) == cluster_b or cluster_parent.get(cluster_b) == cluster_a or same_hand_fingers or adjacent_mechanical_groups:
                continue
            pairs.add((geom_a, geom_b))
    return frozenset(pairs)
