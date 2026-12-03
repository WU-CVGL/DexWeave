import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mink
import mujoco
import numpy as np
import trimesh

from robot.robot_semantics import DEFAULT_G1_DEXTEROUS_URDF
from retargeting.upper_body_refinement import FINAL_ARM_WRIST_OBJECT_MARGIN, HAND_OBJECT_MARGIN, _build_final_object_collision_limits, _fixed_descendant_body_names, _target_collision_objects
from retargeting.body_retargeting import BodyRetargeter
from geometry.hand_object_clearance import HandObjectClearanceSDF
from solvers.mujoco_mink_ik_solver import MujocoGeomObjectCollisionLimit, MujocoGeomObjectCollisionTask, OBJECT_SDF_QUERY_DISTANCE_M, PrimitiveCollisionShape, SDFObjectCollisionLimit, SDFObjectCollisionTask


class Stage1BodyObjectContactTest(unittest.TestCase):
    def test_hand_surface_loading_follows_the_semantic_subtrees(self):
        urdf = Path(DEFAULT_G1_DEXTEROUS_URDF)
        macro = BodyRetargeter(str(urdf))
        clearance = HandObjectClearanceSDF(str(urdf), macro.model, None, samples_per_link=16, vertex_samples_per_link=0)
        loaded = {entry.link_name for side in ("L", "R") for entry in clearance._samples_by_side[side]}

        self.assertTrue({"L_hand_base_link", "L_thumb_distal", "L_pinky_intermediate", "R_hand_base_link", "R_thumb_distal"}.issubset(loaded))

    def test_macro_localizes_full_contact_truth_but_counts_only_its_body_groups(self):
        class RecordingLimit:
            primitives = (SimpleNamespace(group="pelvis"), SimpleNamespace(group="l_hand"))
            _objects = ()
            preserve_open_mesh_side = False

            def set_objects(self, objects):
                self.objects = tuple(objects)
                self._objects = tuple({"sdf": SimpleNamespace(query_workers=-1)} for _ in self.objects)

            def set_localized_group_object_contacts(self, pairs, configuration, frame_token):
                self.pairs = tuple(pairs)
                self.configuration = configuration
                self.frame_token = int(frame_token)

        collision_limit = RecordingLimit()
        proxy_limit = RecordingLimit()
        solver = object.__new__(BodyRetargeter)
        solver.stage1_object_collision_limit = collision_limit
        solver.stage1_object_collision_proxy_limit = proxy_limit
        solver.stage1_exact_object_collision_limit = None
        solver.use_omomo_material_sdf = False
        solver.collision_primitives = (SimpleNamespace(group="pelvis"), SimpleNamespace(group="l_hand"))
        solver.stage1_collision_primitives = (SimpleNamespace(group="pelvis"),)
        solver.stage1_object_collision_primitives = solver.collision_primitives
        solver._configured_stage1_object_collision_limits = lambda: (collision_limit, proxy_limit)
        configuration = object()
        count = solver._configure_stage1_object_collision({
            "source_dataset": "HUMOTO",
            "scene_object_poses": np.eye(4, dtype=float)[None],
            "scene_object_mesh_paths": np.asarray(["chair.obj"], dtype=object),
            "scene_object_names": np.asarray(["chair"], dtype=object),
            "scene_object_scales": np.asarray([1.0], dtype=float),
            "scene_object_demo_scales": np.asarray([1.0], dtype=float),
            "scene_object_active": np.asarray([True], dtype=bool),
            "body_object_contact_frame_index": 12,
            "body_object_contact_pairs": (
                {"group": "pelvis", "object_name": "chair", "alpha": 1.0},
                {"group": "l_hand", "object_name": "chair", "alpha": 0.7},
            ),
        }, configuration)

        self.assertEqual(count, 1)
        self.assertEqual(solver._stage1_object_contact_groups, ("pelvis",))
        self.assertIs(collision_limit.configuration, configuration)
        self.assertEqual(collision_limit.frame_token, 12)
        self.assertEqual({(pair["group"], pair["object_name"]): pair["alpha"] for pair in collision_limit.pairs}, {("pelvis", "chair"): 1.0, ("l_hand", "chair"): 0.7})
        self.assertTrue(collision_limit.use_surface_component_bounds_broadphase)
        self.assertFalse(proxy_limit.use_surface_component_bounds_broadphase)
        self.assertEqual(tuple(obj["sdf"].query_workers for limit in (collision_limit, proxy_limit) for obj in limit._objects), (8, 8))

    def test_humoto_macro_exact_boundary_owns_every_robot_collision_group(self):
        urdf = Path(DEFAULT_G1_DEXTEROUS_URDF)
        macro = BodyRetargeter(str(urdf), use_body_object_surface_mesh=True)
        expected_groups = {str(primitive.group) for primitive in macro.collision_primitives}

        self.assertEqual({str(primitive.group) for primitive in macro.stage1_object_collision_primitives}, expected_groups)
        self.assertEqual(set(macro.stage1_exact_object_collision_limit.geom_groups.values()), expected_groups)
        self.assertTrue({"l_hand", "r_hand", "l_wrist", "r_wrist"}.issubset(expected_groups))

    def test_exact_urdf_object_limit_keeps_zero_boundary_through_penetration(self):
        model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="robot"><freejoint/><geom name="robot_collision" type="box" size="0.5 0.5 0.5" contype="1" conaffinity="1"/></body></worldbody></mujoco>')
        object_mesh = trimesh.creation.box(extents=np.ones(3, dtype=float))
        object_source = SimpleNamespace(model=model, _objects=[{"name": "box", "pose": np.eye(4, dtype=float), "scale": 1.0, "bounds": np.asarray(object_mesh.bounds, dtype=float), "is_watertight": True, "sdf": SimpleNamespace(mesh=object_mesh)}])
        limit = MujocoGeomObjectCollisionLimit(model, {int(model.geom("robot_collision").id): "torso"}, object_source)
        limit.sync_objects()
        limit.set_enabled_groups(("torso",))
        configuration = mink.Configuration(model)
        separated = np.asarray(model.qpos0, dtype=float).copy()
        separated[0] = 1.02
        configuration.update(separated)
        self.assertAlmostEqual(limit.minimum_margin(configuration), 0.02, places=8)
        self.assertEqual(limit.violating_group_object_pairs(configuration, 1e-6), ())
        penetrating = separated.copy()
        penetrating[0] = 0.9
        configuration.update(penetrating)
        self.assertAlmostEqual(limit.minimum_margin(configuration), -0.1, places=8)
        self.assertEqual(limit.violating_group_object_pairs(configuration, 1e-6), (("torso", 0),))
        self.assertEqual(limit.last_stats["geometry_mode"], "exact_urdf_collision_convex_vs_original_object_triangles")
        self.assertEqual(limit.last_stats["violation_count"], 1)
        jacobian = limit._distance_jacobian(configuration, 0)
        perturbed = penetrating.copy()
        velocity = np.zeros((model.nv,), dtype=float)
        velocity[0] = 1e-6
        mujoco.mj_integratePos(model, perturbed, velocity, 1.0)
        configuration.update(perturbed)
        finite_difference = (limit.margins(configuration)[0] + 0.1) / 1e-6
        self.assertAlmostEqual(jacobian[0], finite_difference, places=4)

    def test_exact_urdf_mesh_uses_the_mujoco_compiled_convex_without_rebuilding_it(self):
        model = mujoco.MjModel.from_xml_string('<mujoco><asset><mesh name="robot_mesh" vertex="-1 -1 -1 1 -1 -1 1 1 -1 -1 1 -1 -1 -1 1 1 -1 1 1 1 1 -1 1 1" face="0 2 1 0 3 2 4 5 6 4 6 7 0 1 5 0 5 4 1 2 6 1 6 5 2 3 7 2 7 6 3 0 4 3 4 7"/></asset><worldbody><body name="robot"><freejoint/><geom name="robot_collision" type="mesh" mesh="robot_mesh" contype="1" conaffinity="1"/></body></worldbody></mujoco>')
        object_mesh = trimesh.creation.box(extents=np.ones(3, dtype=float))
        object_source = SimpleNamespace(model=model, _objects=[{"name": "box", "pose": np.eye(4, dtype=float), "scale": 1.0, "bounds": np.asarray(object_mesh.bounds, dtype=float), "is_watertight": True, "sdf": SimpleNamespace(mesh=object_mesh)}])
        geom_id = int(model.geom("robot_collision").id)
        from geometry.material_geometry import mujoco_compiled_convex
        compiled = mujoco_compiled_convex(model, geom_id)
        with patch("geometry.material_geometry.mujoco_compiled_convex", return_value=compiled) as load_compiled:
            limit = MujocoGeomObjectCollisionLimit(model, {geom_id: "l_hand"}, object_source)
        load_compiled.assert_called_once_with(model, geom_id)
        self.assertIs(limit._robot_shapes[geom_id], compiled.shape)


    def test_exact_urdf_soft_task_keeps_zero_target_independent_of_contact_ownership(self):
        model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="robot"><freejoint/><geom name="robot_collision" type="box" size="0.5 0.5 0.5" contype="1" conaffinity="1"/></body></worldbody></mujoco>')
        object_mesh = trimesh.creation.box(extents=np.ones(3, dtype=float))
        object_source = SimpleNamespace(model=model, _objects=[{"name": "box", "pose": np.eye(4, dtype=float), "scale": 1.0, "bounds": np.asarray(object_mesh.bounds, dtype=float), "is_watertight": True, "sdf": SimpleNamespace(mesh=object_mesh)}])
        limit = MujocoGeomObjectCollisionLimit(model, {int(model.geom("robot_collision").id): "torso"}, object_source)
        limit.sync_objects()
        limit.set_enabled_groups(("torso",))
        configuration = mink.Configuration(model)
        q = np.asarray(model.qpos0, dtype=float).copy()
        q[0] = 1.002
        configuration.update(q)
        noncontact_task = MujocoGeomObjectCollisionTask(limit, penetration_tolerance=1.0e-4, transition_distance=1.0e-4)
        self.assertAlmostEqual(noncontact_task.compute_error(configuration)[0], 0.0, places=8)
        self.assertAlmostEqual(limit.minimum_margin(configuration), 0.002, places=8)
        contact_task = MujocoGeomObjectCollisionTask(limit, penetration_tolerance=1.0e-4, transition_distance=1.0e-4)
        self.assertAlmostEqual(contact_task.compute_error(configuration)[0], 0.0, places=8)
        self.assertAlmostEqual(limit.minimum_margin(configuration), 0.002, places=8)
        q[0] = 0.999
        configuration.update(q)
        self.assertAlmostEqual(contact_task.compute_error(configuration)[0], -0.0009, places=8)

    def test_exact_selected_margin_query_evaluates_only_selected_pair(self):
        model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="robot"><freejoint/><geom name="robot_collision_a" type="box" size="0.5 0.5 0.5" contype="1" conaffinity="1"/><geom name="robot_collision_b" type="box" size="0.5 0.5 0.5" contype="1" conaffinity="1"/></body></worldbody></mujoco>')
        object_mesh = trimesh.creation.box(extents=np.ones(3, dtype=float))
        object_source = SimpleNamespace(model=model, _objects=[{"name": "box", "pose": np.eye(4, dtype=float), "scale": 1.0, "bounds": np.asarray(object_mesh.bounds, dtype=float), "is_watertight": True, "sdf": SimpleNamespace(mesh=object_mesh)}])
        limit = MujocoGeomObjectCollisionLimit(model, {int(model.geom("robot_collision_a").id): "torso", int(model.geom("robot_collision_b").id): "torso"}, object_source)
        limit.sync_objects()
        limit.set_enabled_groups(("torso",))
        configuration = mink.Configuration(model)
        q = np.asarray(model.qpos0, dtype=float).copy()
        q[0] = 1.02
        configuration.update(q)
        with patch.object(limit, "_geom_object_distance", wraps=limit._geom_object_distance) as distance_query:
            margins = limit.nonlinear_feasibility_selected_margins(configuration, np.asarray((0,), dtype=int))
        self.assertEqual(distance_query.call_count, 1)
        self.assertEqual(margins.shape, (1,))
        q[0] = 0.9
        configuration.update(q)
        self.assertEqual(limit.violating_rows(configuration, 1e-6), (0, 1))
        limit.set_enabled_rows((1,))
        self.assertEqual(limit.violating_rows(configuration, 1e-6), (1,))
        self.assertIn("torso:robot:robot_collision_b:box", limit.row_label(1))
        self.assertEqual(limit.rows_for_keys((limit.row_key(1),)), (1,))
        self.assertEqual(len(limit.closest_rows_per_group_object(configuration)), 1)
        self.assertEqual(len(limit.closest_rows_per_body_object(configuration)), 1)

    def test_exact_oriented_aabb_broadphase_never_removes_a_pair_inside_the_detection_band(self):
        model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="robot"><freejoint/><geom name="robot_collision" type="box" size="0.8 0.03 0.03" contype="1" conaffinity="1"/></body></worldbody></mujoco>')
        object_mesh = trimesh.creation.box(extents=np.full((3,), 0.2, dtype=float))
        object_source = SimpleNamespace(model=model, _objects=[{"name": "box", "pose": np.eye(4, dtype=float), "scale": 1.0, "bounds": np.asarray(object_mesh.bounds, dtype=float), "is_watertight": True, "sdf": SimpleNamespace(mesh=object_mesh)}])
        limit = MujocoGeomObjectCollisionLimit(model, {int(model.geom("robot_collision").id): "torso"}, object_source)
        limit.sync_objects()
        limit.set_enabled_groups(("torso",))
        configuration = mink.Configuration(model)
        rng = np.random.default_rng(4)
        for _ in range(40):
            q = np.asarray(model.qpos0, dtype=float).copy()
            q[:3] = rng.uniform(-1.0, 1.0, size=3)
            angle = float(rng.uniform(-np.pi, np.pi))
            q[3:7] = np.asarray((np.cos(0.5 * angle), 0.0, 0.0, np.sin(0.5 * angle)), dtype=float)
            configuration.update(q)
            brute_distance = float(limit._geom_object_distance(configuration, 0, 0, limit._objects[0])[0])
            broadphase_kept = bool(limit._broadphase_rows(configuration, np.asarray((0,), dtype=int)).size)
            self.assertTrue(brute_distance >= limit.detection_distance or broadphase_kept)
            self.assertAlmostEqual(limit.margins(configuration)[0], min(brute_distance, limit.detection_distance), places=10)

    def test_exact_open_mesh_limit_reports_local_triangle_intersection_depth(self):
        class PlaneSDF:
            def __init__(self):
                self.mesh = trimesh.Trimesh(vertices=np.asarray(((-1.0, -1.0, 0.0), (1.0, -1.0, 0.0), (1.0, 1.0, 0.0), (-1.0, 1.0, 0.0))), faces=np.asarray(((0, 1, 2), (0, 2, 3))), process=False)

            def surface_query_world(self, points, *, need_nearest, feature_query_distance):
                del need_nearest, feature_query_distance
                points = np.asarray(points, dtype=float).reshape(-1, 3)
                nearest = points.copy()
                nearest[:, 2] = 0.0
                surface = np.abs(points[:, 2])
                signed = points[:, 2]
                normals = np.tile(np.asarray((0.0, 0.0, 1.0)), (points.shape[0], 1))
                return surface, signed, nearest, normals

        model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="robot" pos="0 0 0.1"><freejoint/><geom name="robot_collision" type="box" size="0.2 0.2 0.2" contype="1" conaffinity="1"/></body></worldbody></mujoco>')
        sdf = PlaneSDF()
        object_source = SimpleNamespace(model=model, _objects=[{"name": "plane", "pose": np.eye(4, dtype=float), "scale": 1.0, "bounds": np.asarray(sdf.mesh.bounds, dtype=float), "is_watertight": False, "sdf": sdf}])
        limit = MujocoGeomObjectCollisionLimit(model, {int(model.geom("robot_collision").id): "torso"}, object_source)
        limit.sync_objects()
        limit.set_enabled_groups(("torso",))
        configuration = mink.Configuration(model)
        configuration.update(np.asarray(model.qpos0, dtype=float))
        self.assertAlmostEqual(limit.minimum_margin(configuration), -0.1, places=8)
        jacobian = limit._distance_jacobian(configuration, 0)
        self.assertAlmostEqual(jacobian[2], 1.0, places=8)

    def test_exact_open_mesh_depth_does_not_extend_a_finite_triangle_into_a_halfspace(self):
        class PlaneSDF:
            def __init__(self):
                self.mesh = trimesh.Trimesh(vertices=np.asarray(((-1.0, -1.0, 0.0), (1.0, -1.0, 0.0), (1.0, 1.0, 0.0), (-1.0, 1.0, 0.0))), faces=np.asarray(((0, 1, 2), (0, 2, 3))), process=False)

            def surface_query_world(self, points, *, need_nearest, feature_query_distance):
                del need_nearest, feature_query_distance
                points = np.asarray(points, dtype=float).reshape(-1, 3)
                nearest = points.copy()
                nearest[:, 2] = 0.0
                return np.abs(points[:, 2]), points[:, 2], nearest, np.tile(np.asarray((0.0, 0.0, 1.0)), (points.shape[0], 1))

        model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="robot"><freejoint/><geom name="robot_collision" type="box" size="0.2 0.2 0.2" contype="1" conaffinity="1"/></body></worldbody></mujoco>')
        sdf = PlaneSDF()
        object_source = SimpleNamespace(model=model, _objects=[{"name": "plane", "pose": np.eye(4, dtype=float), "scale": 1.0, "bounds": np.asarray(sdf.mesh.bounds, dtype=float), "is_watertight": False, "sdf": sdf}])
        limit = MujocoGeomObjectCollisionLimit(model, {int(model.geom("robot_collision").id): "torso"}, object_source)
        limit.sync_objects()
        limit.set_enabled_groups(("torso",))
        configuration = mink.Configuration(model)
        q = np.asarray(model.qpos0, dtype=float).copy()
        q[2] = -0.1
        configuration.update(q)
        self.assertAlmostEqual(limit.minimum_margin(configuration), -0.1, places=8)
        self.assertAlmostEqual(limit._distance_jacobian(configuration, 0)[2], -1.0, places=8)

    def test_open_mesh_side_preservation_is_local_to_the_real_surface(self):
        class PlaneSDF:
            mesh = trimesh.Trimesh(vertices=np.asarray(((-1.0, -1.0, 0.0), (1.0, -1.0, 0.0), (1.0, 1.0, 0.0), (-1.0, 1.0, 0.0))), faces=np.asarray(((0, 1, 2), (0, 2, 3))), process=False)

            @staticmethod
            def surface_query_world(points, *, need_nearest, feature_query_distance):
                del need_nearest, feature_query_distance
                points = np.asarray(points, dtype=float).reshape(-1, 3)
                nearest = points.copy()
                nearest[:, 2] = 0.0
                normals = np.tile(np.asarray((0.0, 0.0, 1.0)), (points.shape[0], 1))
                return np.abs(points[:, 2]), points[:, 2], nearest, normals

        model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="robot"><freejoint/><geom type="sphere" size="0.01"/></body></worldbody></mujoco>')
        primitive = PrimitiveCollisionShape("robot_surface", "torso", int(model.body("robot").id), np.zeros(3), np.zeros(3), 0.0, sample_points_local=np.zeros((1, 3)))
        limit = SDFObjectCollisionLimit(model, (primitive,), minimum_distance=0.003, detection_distance=0.035, max_recovery_step=0.003, preserve_open_mesh_side=True)
        sdf = PlaneSDF()
        limit._objects = [{"name": "plane", "pose": np.eye(4), "scale": 1.0, "bounds": np.asarray(sdf.mesh.bounds, dtype=float), "is_watertight": False, "sdf": sdf}]
        limit._sample_allowed_distances = np.full((1, 1), limit.minimum_distance, dtype=float)
        limit._reset_open_mesh_side_reference(1)
        limit._open_mesh_side_valid[:] = True
        limit._open_mesh_side_normals[:] = np.asarray((0.0, 0.0, 1.0))
        configuration = mink.Configuration(model)
        q = np.asarray(model.qpos0, dtype=float).copy()
        q[2] = -0.02
        configuration.update(q)
        self.assertAlmostEqual(limit.clearances(configuration)[0, 0], 0.02, places=8)
        q[2] = -0.004
        configuration.update(q)
        self.assertAlmostEqual(limit.clearances(configuration)[0, 0], -0.004, places=8)

    def test_exact_task_leaves_open_mesh_penetration_to_the_oriented_surface_task(self):
        class PlaneSDF:
            def __init__(self):
                self.mesh = trimesh.Trimesh(vertices=np.asarray(((-2.0, -2.0, 0.0), (2.0, -2.0, 0.0), (2.0, 2.0, 0.0), (-2.0, 2.0, 0.0))), faces=np.asarray(((0, 1, 2), (0, 2, 3))), process=False)

            @staticmethod
            def surface_query_world(points, *, need_nearest=False, feature_query_distance=None):
                del need_nearest, feature_query_distance
                points = np.asarray(points, dtype=float).reshape(-1, 3)
                return np.abs(points[:, 2]), points[:, 2], None, None

        model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="robot" pos="0 0 0.4"><freejoint/><geom name="robot_collision" type="box" size="0.5 0.5 0.5" contype="1" conaffinity="1"/></body></worldbody></mujoco>')
        geom_id = int(model.geom("robot_collision").id)
        body_id = int(model.body("robot").id)
        vertices = np.asarray([(x, y, z) for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)], dtype=float)
        primitive = PrimitiveCollisionShape("robot_surface", "torso", body_id, np.zeros(3), np.zeros(3), 0.0, sample_points_local=vertices, source_geom_id=geom_id)
        surface = SDFObjectCollisionLimit(model, (primitive,), minimum_distance=0.003, detection_distance=0.035)
        sdf = PlaneSDF()
        surface._objects = [{"name": "plane", "pose": np.eye(4, dtype=float), "scale": 1.0, "bounds": np.asarray(sdf.mesh.bounds, dtype=float), "is_watertight": False, "sdf": sdf}]
        exact = MujocoGeomObjectCollisionLimit(model, {geom_id: "torso"}, surface, detection_distance=0.035)
        exact.sync_objects()
        task = MujocoGeomObjectCollisionTask(exact, penetration_tolerance=0.0, transition_distance=1.0e-4, surface_broadphase=surface)
        configuration = mink.Configuration(model)
        configuration.update(np.asarray(model.qpos0, dtype=float))
        rotation = np.asarray(configuration.data.geom_xmat[geom_id], dtype=float).reshape(3, 3)
        world_vertices = np.asarray(configuration.data.geom_xpos[geom_id], dtype=float) + np.einsum("ij,nj->ni", rotation, vertices)

        self.assertGreater(float(np.min(np.abs(world_vertices[:, 2]))), exact.detection_distance)
        np.testing.assert_allclose(task.compute_error(configuration), np.zeros((1,), dtype=float), atol=0.0, rtol=0.0)
        np.testing.assert_array_equal(exact._enabled_row_indices, np.zeros((0,), dtype=int))
        exact.set_enabled_groups(("torso",))
        self.assertLess(exact.minimum_margin(configuration), 0.0)

    def test_omomo_collision_geometry_uses_demo_scale(self):
        objects = _target_collision_objects({
            "source_dataset": "OMOMO",
            "scene_object_poses": np.eye(4, dtype=float)[None, ...],
            "scene_object_mesh_paths": np.asarray(["box.obj"], dtype=object),
            "scene_object_names": np.asarray(["box"], dtype=object),
            "scene_object_scales": np.asarray([0.35], dtype=float),
            "scene_object_demo_scales": np.asarray([0.238], dtype=float),
            "scene_object_active": np.asarray([True], dtype=bool),
            "scene_object_auto_unit_scale": np.asarray([False], dtype=bool),
        })

        self.assertEqual(len(objects), 1)
        self.assertAlmostEqual(objects[0]["scale"], 0.238)
        self.assertAlmostEqual(objects[0]["physical_scale"], 0.35)

    def test_final_excludes_hand_capsules_and_uses_urdf_hand_surface(self):
        model = mujoco.MjModel.from_xml_string(
            """
            <mujoco>
              <worldbody>
                <body name="robot">
                  <freejoint/>
                  <geom type="sphere" size="0.01"/>
                </body>
              </worldbody>
            </mujoco>
            """
        )
        body_id = int(model.body("robot").id)
        capsule = lambda name, group: PrimitiveCollisionShape(
            name,
            group,
            body_id,
            np.zeros(3, dtype=float),
            np.ones(3, dtype=float) * 0.01,
            0.01,
        )
        stage12_ik = SimpleNamespace(
            model=model,
            pin_v_to_mj_v=np.arange(6, dtype=int),
            _body_local_point=lambda _frame_id, point: (
                body_id,
                np.asarray(point, dtype=float),
            ),
        )
        macro = SimpleNamespace(
            stage12_ik=stage12_ik,
            semantics=SimpleNamespace(require_frame=lambda _key: "robot"),
            collision_primitives=(
                capsule("torso", "torso"),
                capsule("left_upper_arm", "l_upper_arm"),
                capsule("left_wrist_yaw_link:0", "l_hand"),
                capsule("left_index_tip:0", "l_hand"),
            ),
        )
        urdf_points = np.asarray(
            [[0.01, 0.02, 0.03], [0.04, 0.05, 0.06]],
            dtype=float,
        )
        clearance = SimpleNamespace(
            link_samples=lambda side: (
                (
                    SimpleNamespace(
                        frame_id=0,
                        link_name="left_index_tip",
                        points_local=urdf_points,
                    ),
                )
                if side == "L"
                else ()
            ),
            link_samples_by_name=lambda link_names, samples_per_link: tuple(
                SimpleNamespace(
                    frame_id=0,
                    link_name=str(link_name),
                    points_local=urdf_points,
                )
                for link_name in tuple(dict.fromkeys(link_names))
            ),
        )

        limits = _build_final_object_collision_limits(macro, clearance, use_omomo_signed_sdf=True, use_humoto_object_sdf=False)
        humoto_limits = _build_final_object_collision_limits(macro, clearance, use_omomo_signed_sdf=False, use_humoto_object_sdf=True)

        self.assertEqual(set(limits), {"arm_wrist_surface", "hand_surface"})
        self.assertEqual(limits["arm_wrist_surface"].minimum_distance, FINAL_ARM_WRIST_OBJECT_MARGIN)
        self.assertNotIn("arm_wrist_capsules", limits)
        self.assertEqual(
            tuple(
                primitive.name
                for primitive in humoto_limits["arm_wrist_capsules"].primitives
            ),
            ("left_upper_arm", "left_wrist_yaw_link:0"),
        )
        self.assertEqual(
            humoto_limits["arm_wrist_capsules"].minimum_distance,
            FINAL_ARM_WRIST_OBJECT_MARGIN,
        )
        self.assertEqual(humoto_limits["arm_wrist_capsules"].mesh_query_parallel_threshold, 512)
        self.assertEqual(humoto_limits["hand_surface"].mesh_query_parallel_threshold, 512)
        self.assertNotIn("arm_wrist_core", humoto_limits)
        self.assertNotIn("arm_wrist_core", limits)
        self.assertFalse(
            hasattr(humoto_limits["arm_wrist_capsules"], "preserve_omomo_surface_branch")
        )
        self.assertEqual(
            tuple(
                primitive.name
                for primitive in limits["arm_wrist_surface"].primitives
            ),
            (
                "arm_wrist_surface:l_upper_arm:robot",
                "arm_wrist_surface:l_hand:robot",
            ),
        )
        self.assertTrue(
            all(
                primitive.sample_points_local.shape == urdf_points.shape
                for primitive in limits["arm_wrist_surface"].primitives
            )
        )
        self.assertNotIn("arm_wrist_surface", humoto_limits)
        self.assertFalse(limits["arm_wrist_surface"].soft_feasibility_recovery)
        self.assertFalse(limits["arm_wrist_surface"].enforce_penetration_recovery)
        self.assertFalse(limits["arm_wrist_surface"].include_all_violated_samples)
        self.assertEqual(
            tuple(
                primitive.name
                for primitive in limits["hand_surface"].primitives
            ),
            ("hand_surface:L:left_index_tip",),
        )
        np.testing.assert_allclose(
            limits["hand_surface"].primitives[0].sample_points_local,
            urdf_points,
        )
        self.assertEqual(limits["hand_surface"].primitives[0].radius, 0.0)
        self.assertTrue(limits["hand_surface"].soft_feasibility_recovery)
        self.assertFalse(limits["hand_surface"].enforce_penetration_recovery)
        self.assertTrue(limits["hand_surface"].closest_sample_constraint_per_primitive)
        self.assertFalse(limits["hand_surface"].include_all_violated_samples)
        self.assertFalse(humoto_limits["hand_surface"].soft_feasibility_recovery)
        self.assertEqual(limits["hand_surface"].minimum_distance, HAND_OBJECT_MARGIN)
        self.assertEqual(limits["hand_surface"].detection_distance, OBJECT_SDF_QUERY_DISTANCE_M)
        self.assertEqual(
            humoto_limits["hand_surface"].minimum_distance,
            HAND_OBJECT_MARGIN,
        )
        hand_limit = humoto_limits["hand_surface"]
        hand_limit._objects = [{"name": "box"}]
        hand_limit._sample_allowed_distances = np.broadcast_to(hand_limit._base_sample_allowed_distances.reshape(1, -1), (1, hand_limit._sample_prim_idx.size)).copy()
        hand_limit._contact_samples = np.zeros_like(hand_limit._sample_allowed_distances, dtype=bool)
        hand_limit.set_contact_points(({"frame_name": "robot", "local_point": urdf_points[0], "object_names": ("box",), "alpha": 1.0},), target_distance=0.0)
        self.assertEqual(hand_limit._sample_allowed_distances[0, 0], 0.0)
        self.assertEqual(hand_limit._sample_allowed_distances[0, 1], HAND_OBJECT_MARGIN)

    def test_omomo_semantic_palm_tree_includes_only_fixed_descendants(self):
        model = mujoco.MjModel.from_xml_string("""
            <mujoco>
              <worldbody>
                <body name="synthetic_palm">
                  <geom type="sphere" size="0.01"/>
                  <body name="synthetic_palm_pad"><geom type="sphere" size="0.01"/></body>
                  <body name="left_index_link"><joint name="left_index_joint" type="hinge"/><geom type="sphere" size="0.01"/></body>
                </body>
              </worldbody>
            </mujoco>
        """)

        self.assertEqual(_fixed_descendant_body_names(model, "synthetic_palm"), ("synthetic_palm", "synthetic_palm_pad"))

    def test_urdf_hand_surface_uses_mesh_points_instead_of_capsule_samples(self):
        model = mujoco.MjModel.from_xml_string(
            """
            <mujoco>
              <worldbody>
                <body name="hand">
                  <freejoint/>
                  <geom type="sphere" size="0.01"/>
                </body>
              </worldbody>
            </mujoco>
            """
        )
        points = np.asarray(
            [[0.01, 0.02, 0.03], [0.04, 0.05, 0.06], [0.07, 0.08, 0.09]],
            dtype=float,
        )
        primitive = PrimitiveCollisionShape(
            "hand_surface:L:index_distal",
            "l_hand",
            int(model.body("hand").id),
            np.mean(points, axis=0),
            np.mean(points, axis=0),
            0.0,
            sample_points_local=points,
        )

        limit = SDFObjectCollisionLimit(model, (primitive,), sample_count=7)

        np.testing.assert_allclose(limit._sample_local_points, points)
        np.testing.assert_allclose(limit._sample_radii, 0.0)
        np.testing.assert_array_equal(
            limit._sample_prim_idx,
            np.zeros(points.shape[0], dtype=int),
        )

    def test_humoto_surface_query_reuses_the_exact_same_configuration(self):
        model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="robot"><freejoint/><geom type="sphere" size="0.01"/></body></worldbody></mujoco>')
        primitive = PrimitiveCollisionShape("body", "body", int(model.body("robot").id), np.zeros(3), np.zeros(3), 0.01)
        limit = SDFObjectCollisionLimit(model, (primitive,), sample_count=1)
        data = mujoco.MjData(model)
        calls = []

        def compute(_data):
            calls.append(np.asarray(_data.qpos, dtype=float).copy())
            return np.ones((0, limit.fixed_sample_count), dtype=float), np.zeros((limit.fixed_sample_count, 3), dtype=float), np.zeros((0, limit.fixed_sample_count, 3), dtype=float)

        limit._compute_sample_object_distances_and_normals = compute
        limit._sample_object_distances_and_normals(data)
        limit._sample_object_distances_and_normals(data)
        self.assertEqual(len(calls), 1)
        data.qpos[0] = 0.01
        limit._sample_object_distances_and_normals(data)
        self.assertEqual(len(calls), 2)
        limit.set_disabled_groups(())
        limit._sample_object_distances_and_normals(data)
        self.assertEqual(len(calls), 3)

    def test_aggregate_soft_task_uses_worst_urdf_sample_per_link(self):
        class Collision:
            model = SimpleNamespace(nv=1)
            primitives = (
                SimpleNamespace(group="l_hand", body_id=0),
                SimpleNamespace(group="l_hand", body_id=0),
            )
            _objects = ({},)
            _sample_prim_idx = np.asarray([0, 0, 0, 1, 1], dtype=int)
            _sample_allowed_distances = np.zeros((1, 5), dtype=float)
            _sample_body_ids = np.zeros(5, dtype=int)
            _blocked_v_indices = np.zeros(0, dtype=int)
            _last_allowed_distances = np.zeros(2, dtype=float)

            def _sdf_distances_and_normals(self, _data):
                self._last_object_sample_distances = np.asarray(
                    [[-0.012, 0.002, -0.006, -0.002, 0.004]],
                    dtype=float,
                )
                self._last_object_sample_normals = np.ones(
                    (1, 5, 3),
                    dtype=float,
                )
                self._last_sample_points_world = np.zeros((5, 3), dtype=float)
                return (
                    np.asarray([-0.012, -0.002], dtype=float),
                    np.zeros((2, 3), dtype=float),
                    np.ones((2, 3), dtype=float),
                )

        task = SDFObjectCollisionTask(
            Collision(),
            np.asarray([40000.0, 40000.0], dtype=float),
            aggregate_per_primitive=True,
        )

        np.testing.assert_allclose(
            task.compute_error(SimpleNamespace(q=np.zeros(1), data=None)),
            np.asarray([-0.012, -0.002], dtype=float),
        )
        self.assertEqual(task.cost.shape, (2,))

    @staticmethod
    def _sliding_hand_configuration():
        model = mujoco.MjModel.from_xml_string("""
            <mujoco><worldbody><body name="hand">
                <joint type="slide" axis="1 0 0"/><geom type="sphere" size=".01"/>
            </body></worldbody></mujoco>
        """)
        return mink.Configuration(model)

    def test_surface_target_keeps_the_declared_material_surface_witness(self):
        configuration = self._sliding_hand_configuration()

        class Collision:
            model = configuration.model
            primitives = (SimpleNamespace(group="l_hand", body_id=model.body("hand").id),)
            _objects = ({"name": "box", "sdf": SimpleNamespace(material_signed_distance_available=True)},)
            _sample_prim_idx = np.asarray([0, 0, 0], dtype=int)
            _sample_allowed_distances = np.zeros((1, 3), dtype=float)
            _sample_body_ids = np.full(3, model.body("hand").id, dtype=int)
            _blocked_v_indices = np.zeros(0, dtype=int)
            _last_allowed_distances = np.zeros(1, dtype=float)
            _last_sample_object_indices = np.zeros(1, dtype=int)
            _surface_target_objects = np.asarray([[True]], dtype=bool)
            _surface_target_distances = np.zeros(1, dtype=float)
            _surface_target_sample_indices = np.asarray([1], dtype=int)
            use_omomo_signed_sdf = False

            def __init__(self):
                self.distances = np.asarray([[-0.012, 0.002, -0.006]], dtype=float)
                self._objects = ({"name":"box","sdf":SimpleNamespace(omomo_signed_distance_world=lambda points, need_gradient: (self.distances[0,np.asarray(points)[:,0].astype(int)],np.ones((len(points),3))))},)

            def _sample_points_world(self, _data):
                return np.column_stack((np.arange(3),np.zeros((3,2))))

            def _sdf_distances_and_normals(self, _data):
                self._last_object_sample_distances = self.distances.copy()
                self._last_object_sample_normals = np.ones(
                    (1, 3, 3),
                    dtype=float,
                )
                self._last_sample_points_world = np.zeros((3, 3), dtype=float)
                return (
                    np.asarray([-0.012], dtype=float),
                    np.zeros((1, 3), dtype=float),
                    np.ones((1, 3), dtype=float),
                )

        clearance_task = SDFObjectCollisionTask(
            Collision(),
            np.asarray([40000.0], dtype=float),
            aggregate_per_primitive=True,
            objective_mode="clearance",
        )
        surface_collision = Collision()
        task = SDFObjectCollisionTask(
            surface_collision,
            np.asarray([40000.0], dtype=float),
            aggregate_per_primitive=True,
            objective_mode="surface",
        )
        np.testing.assert_allclose(
            clearance_task.compute_error(configuration),
            np.asarray([-0.012], dtype=float),
        )
        np.testing.assert_allclose(
            task.compute_error(configuration),
            np.asarray([0.002], dtype=float),
        )
        self.assertGreater(float(np.linalg.norm(task.compute_jacobian(configuration))), 0.0)
        blocked_task = SDFObjectCollisionTask(Collision(), np.asarray([40000.0], dtype=float), aggregate_per_primitive=True, objective_mode="surface", row_blocked_v_indices={0: (0,)})
        self.assertEqual(float(np.linalg.norm(blocked_task.compute_jacobian(configuration))), 0.0)
        surface_collision.distances = np.asarray([[0.0005, 0.008, -0.0002]], dtype=float)
        configuration.update(np.ones(1))
        np.testing.assert_allclose(task.compute_error(configuration), np.asarray([0.008], dtype=float))

    def test_fixed_group_normalization_uses_sample_count_scaled_primitive_weights(self):
        configuration = self._sliding_hand_configuration()

        class Collision:
            model = configuration.model
            use_omomo_signed_sdf = False
            primitives = (
                SimpleNamespace(group="l_hand"),
                SimpleNamespace(group="l_hand"),
            )
            _objects = ({"sdf": SimpleNamespace(material_signed_distance_available=True)},)
            _sample_prim_idx = np.asarray([0, 0, 0, 1, 1], dtype=int)
            _sample_allowed_distances = np.zeros((1, 5), dtype=float)
            _sample_body_ids = np.full(5, model.body("hand").id, dtype=int)
            _blocked_v_indices = np.zeros(0, dtype=int)

            @staticmethod
            def _sample_object_distances_and_normals(_data):
                return (
                    np.asarray([[-0.01, 0.01, 0.01, -0.02, 0.01]], dtype=float),
                    np.zeros((5, 3), dtype=float),
                    np.ones((1, 5, 3), dtype=float),
                )

        task = SDFObjectCollisionTask(Collision(), np.asarray([15.0, 10.0]), normalize_groups=True)
        error = task.compute_error(configuration)
        normalized_weights = 0.5 * np.square(np.asarray(task.cost, dtype=float))
        self.assertAlmostEqual(float(np.sum(normalized_weights)), 15.0)
        np.testing.assert_allclose(normalized_weights[[0, 3]], np.asarray([3., 3.]))
        jacobian = task.compute_jacobian(configuration)
        self.assertEqual(jacobian.shape, (5, 1))
        np.testing.assert_array_equal(jacobian[:, 0], [1., 0., 0., 1., 0.])
        weighted_error = task.cost * (-error)
        weighted_jacobian = task.cost[:, None] * jacobian
        objective = task.compute_qp_objective(configuration)
        np.testing.assert_allclose(objective.H, weighted_jacobian.T @ weighted_jacobian, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(objective.c, -weighted_error @ weighted_jacobian, atol=1e-12, rtol=1e-12)

    def setUp(self):
        model = mujoco.MjModel.from_xml_string(
            """
            <mujoco>
              <worldbody>
                <body name="robot">
                  <freejoint/>
                  <geom type="sphere" size="0.05"/>
                </body>
              </worldbody>
            </mujoco>
            """
        )
        body_id = int(model.body("robot").id)
        primitives = (
            PrimitiveCollisionShape(
                "torso",
                "torso",
                body_id,
                np.asarray([0.0, 0.0, 0.0]),
                np.asarray([0.0, 0.0, 0.1]),
                0.05,
            ),
            PrimitiveCollisionShape(
                "pelvis",
                "pelvis",
                body_id,
                np.asarray([0.0, 0.0, -0.1]),
                np.asarray([0.0, 0.0, 0.0]),
                0.05,
            ),
        )
        self.limit = SDFObjectCollisionLimit(
            model,
            primitives,
            sample_count=3,
        )
        self.limit._objects = [
            {"name": "box"},
            {"name": "chair"},
        ]
        self.limit._sample_allowed_distances = np.broadcast_to(
            self.limit._base_sample_allowed_distances.reshape(1, -1),
            (2, self.limit._sample_prim_idx.size),
        ).copy()
        self.limit._zero_clearance_object_samples = np.zeros(
            (2, self.limit._sample_prim_idx.size),
            dtype=bool,
        )
        self.limit._contact_samples = np.zeros(
            (2, self.limit._sample_prim_idx.size),
            dtype=bool,
        )
        self.limit._contact_localization_samples = np.zeros(
            (2, self.limit._sample_prim_idx.size),
            dtype=bool,
        )
        self.data = mujoco.MjData(model)
        mujoco.mj_forward(model, self.data)
        self.configuration = SimpleNamespace(data=self.data)
        localization_distances = np.full((2, self.limit._sample_prim_idx.size), np.inf, dtype=float)
        torso_samples = np.flatnonzero(self.limit._sample_prim_idx == 0)
        pelvis_samples = np.flatnonzero(self.limit._sample_prim_idx == 1)
        localization_distances[0, torso_samples] = np.asarray([0.0, 0.01, 0.02])
        localization_distances[0, pelvis_samples] = np.asarray([0.03, 0.04, 0.05])
        localization_distances[1] = 0.1
        self.localization_distances = localization_distances
        self.localization_query_count = 0
        def query_distances(_data):
            self.localization_query_count += 1
            return self.localization_distances.copy(), np.zeros((self.limit._sample_prim_idx.size, 3), dtype=float), np.zeros((2, self.limit._sample_prim_idx.size, 3), dtype=float)
        self.limit._sample_object_distances_and_normals = query_distances

    def test_only_the_local_source_contact_patch_uses_zero_clearance(self):
        self.limit.set_localized_group_object_contacts(
            (
                {
                    "group": "torso",
                    "object_name": "box",
                },
            ),
            self.configuration,
            0,
        )

        torso_samples = self.limit._sample_prim_idx == 0
        pelvis_samples = self.limit._sample_prim_idx == 1
        contact_samples = self.limit._zero_clearance_object_samples[0, torso_samples]
        self.assertEqual(int(np.count_nonzero(contact_samples)), 1)
        self.assertFalse(
            np.any(
                self.limit._zero_clearance_object_samples[
                    0,
                    pelvis_samples,
                ]
            )
        )
        self.assertFalse(
            np.any(self.limit._zero_clearance_object_samples[1])
        )
        np.testing.assert_allclose(self.limit._sample_allowed_distances[0, torso_samples][contact_samples], 0.0, atol=0.0, rtol=0.0)
        np.testing.assert_allclose(self.limit._sample_allowed_distances[0, torso_samples][~contact_samples], self.limit.minimum_distance, atol=0.0, rtol=0.0)
        np.testing.assert_allclose(
            self.limit._sample_allowed_distances[0, pelvis_samples],
            self.limit.minimum_distance,
            atol=0.0,
            rtol=0.0,
        )
        np.testing.assert_allclose(
            self.limit._sample_allowed_distances[1],
            self.limit.minimum_distance,
            atol=0.0,
            rtol=0.0,
        )

    def test_positive_contact_weight_still_sets_zero_clearance(self):
        self.limit.set_localized_group_object_contacts(
            (
                {
                    "group": "torso",
                    "object_name": "box",
                    "alpha": 0.4,
                },
            ),
            self.configuration,
            0,
        )

        torso_samples = self.limit._sample_prim_idx == 0
        contact_samples = self.limit._zero_clearance_object_samples[0, torso_samples]
        np.testing.assert_allclose(self.limit._sample_allowed_distances[0, torso_samples][contact_samples], 0.0, atol=0.0, rtol=0.0)
        np.testing.assert_allclose(self.limit._sample_allowed_distances[0, torso_samples][~contact_samples], self.limit.minimum_distance, atol=0.0, rtol=0.0)

    def test_point_contacts_can_be_composed_with_localized_full_body_contacts(self):
        self.limit.set_localized_group_object_contacts(({"group": "torso", "object_name": "box"},), self.configuration, 0)
        pelvis_samples = self.limit._sample_prim_idx == 1
        cache_qpos = np.asarray([1.0], dtype=float)
        cache_payload = object()
        self.limit._sample_query_cache_qpos = cache_qpos
        self.limit._sample_query_cache = cache_payload
        self.limit.set_contact_points(({"frame_name": "robot", "local_point": self.limit._sample_local_points[np.flatnonzero(pelvis_samples)[0]], "object_names": ("chair",), "alpha": 1.0},), target_distance=0.0, reset=False)

        torso_samples = self.limit._sample_prim_idx == 0
        contact_samples = self.limit._zero_clearance_object_samples[0, torso_samples]
        self.assertIs(self.limit._sample_query_cache_qpos, cache_qpos)
        self.assertIs(self.limit._sample_query_cache, cache_payload)
        self.assertTrue(np.any(self.limit._contact_samples[1, pelvis_samples]))
        np.testing.assert_allclose(self.limit._sample_allowed_distances[0, torso_samples][contact_samples], 0.0, atol=0.0, rtol=0.0)
        np.testing.assert_allclose(self.limit._sample_allowed_distances[0, torso_samples][~contact_samples], self.limit.minimum_distance, atol=0.0, rtol=0.0)
        np.testing.assert_allclose(self.limit._sample_allowed_distances[0, pelvis_samples], self.limit.minimum_distance, atol=0.0, rtol=0.0)

    def test_contact_patch_is_kept_across_frames_and_relocalized_on_same_frame_refinement(self):
        pair = ({"group": "torso", "object_name": "box"},)
        torso_samples = np.flatnonzero(self.limit._sample_prim_idx == 0)
        self.limit.set_localized_group_object_contacts(pair, self.configuration, 0)
        first_patch = np.flatnonzero(self.limit._zero_clearance_object_samples[0])
        np.testing.assert_array_equal(first_patch, torso_samples[:1])
        self.assertEqual(self.localization_query_count, 1)

        self.localization_distances[0, torso_samples] = np.asarray([0.02, 0.02, 0.0])
        self.limit.set_localized_group_object_contacts(pair, self.configuration, 1)
        np.testing.assert_array_equal(np.flatnonzero(self.limit._zero_clearance_object_samples[0]), first_patch)
        self.assertEqual(self.localization_query_count, 1)

        self.limit.set_localized_group_object_contacts(pair, self.configuration, 1)
        np.testing.assert_array_equal(np.flatnonzero(self.limit._zero_clearance_object_samples[0]), torso_samples[-1:])
        self.assertEqual(self.localization_query_count, 2)

        self.limit.set_localized_group_object_contacts((), self.configuration, 2)
        self.localization_distances[0, torso_samples] = np.asarray([0.0, 0.02, 0.02])
        self.limit.set_localized_group_object_contacts(pair, self.configuration, 3)
        np.testing.assert_array_equal(np.flatnonzero(self.limit._zero_clearance_object_samples[0]), torso_samples[:1])
        self.assertEqual(self.localization_query_count, 3)

    def test_contact_patch_release_waits_until_the_same_patch_reaches_default_clearance(self):
        self.limit.retain_contact_patch_until_clearance = True
        pair = ({"group": "torso", "object_name": "box"},)
        torso_samples = np.flatnonzero(self.limit._sample_prim_idx == 0)
        self.limit.set_localized_group_object_contacts(pair, self.configuration, 0)
        first_patch = np.flatnonzero(self.limit._zero_clearance_object_samples[0])
        np.testing.assert_array_equal(first_patch, torso_samples[:1])

        self.localization_distances[0, torso_samples] = np.asarray([0.002, 0.02, 0.02])
        self.limit.set_localized_group_object_contacts((), self.configuration, 1)
        np.testing.assert_array_equal(np.flatnonzero(self.limit._zero_clearance_object_samples[0]), first_patch)
        self.assertEqual(self.limit._localized_contact_releasing_pairs, {("torso", "box")})

        self.localization_distances[0, torso_samples] = np.asarray([0.007, 0.02, 0.02])
        self.limit.set_localized_group_object_contacts((), self.configuration, 2)
        self.assertFalse(np.any(self.limit._zero_clearance_object_samples[0]))
        np.testing.assert_allclose(self.limit._sample_allowed_distances[0, torso_samples], self.limit.minimum_distance, atol=0.0, rtol=0.0)
        self.assertEqual(self.limit._localized_contact_releasing_pairs, set())

    def test_surface_bounding_sphere_broadphase_keeps_near_and_prunes_far_open_meshes(self):
        class Surface:
            def __init__(self, distance):
                self.distance = float(distance)

            def unsigned_surface_query_world(self, points, *, need_nearest=False, feature_query_distance=None):
                count = np.asarray(points, dtype=float).reshape(-1, 3).shape[0]
                return np.full((count,), self.distance, dtype=float), None, None

            @staticmethod
            def surface_query_world(*_args, **_kwargs):
                raise AssertionError("broad phase performed signed containment")

        data = mujoco.MjData(self.limit.model)
        mujoco.mj_forward(self.limit.model, data)
        candidates = np.arange(self.limit._sample_prim_idx.size, dtype=int)
        near = self.limit._surface_sdf_candidate_samples(data, 0, {"sdf": Surface(0.01), "scale": 1.0, "is_watertight": False}, candidates)
        far = self.limit._surface_sdf_candidate_samples(data, 0, {"sdf": Surface(1.0), "scale": 1.0, "is_watertight": False}, candidates)
        np.testing.assert_array_equal(near, candidates)
        self.assertEqual(far.size, 0)

    def test_surface_bounding_sphere_broadphase_never_prunes_a_watertight_aabb_interior(self):
        class Surface:
            @staticmethod
            def unsigned_surface_query_world(points, *, need_nearest=False, feature_query_distance=None):
                count = np.asarray(points, dtype=float).reshape(-1, 3).shape[0]
                return np.ones((count,), dtype=float), None, None

            @staticmethod
            def surface_query_world(*_args, **_kwargs):
                raise AssertionError("broad phase performed signed containment")

        data = mujoco.MjData(self.limit.model)
        mujoco.mj_forward(self.limit.model, data)
        candidates = np.arange(self.limit._sample_prim_idx.size, dtype=int)
        kept = self.limit._surface_sdf_candidate_samples(data, 0, {"sdf": Surface(), "scale": 1.0, "is_watertight": True, "bounds": np.asarray([[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]], dtype=float)}, candidates)
        np.testing.assert_array_equal(kept, candidates)

    def test_surface_component_bounds_keep_only_primitives_near_a_real_component(self):
        class Surface:
            @staticmethod
            def unsigned_surface_query_world(points, *, need_nearest=False, feature_query_distance=None):
                return np.ones((np.asarray(points, dtype=float).reshape(-1, 3).shape[0],), dtype=float), None, None

            @staticmethod
            def surface_component_bounds_obj():
                return np.asarray([[[-0.01, -0.01, -0.01], [0.01, 0.01, 0.01]]], dtype=float)

            @staticmethod
            def _to_obj(points):
                return np.asarray(points, dtype=float)

        self.limit.use_surface_component_bounds_broadphase = True
        self.limit._sample_group_local_centers = np.asarray(((0.0, 0.0, 0.0), (10.0, 0.0, 0.0)), dtype=float)
        self.limit._sample_group_bounding_radii = np.zeros((2,), dtype=float)
        candidates = np.arange(self.limit._sample_prim_idx.size, dtype=int)
        kept = self.limit._surface_sdf_candidate_samples(self.data, 0, {"sdf": Surface(), "scale": 1.0, "is_watertight": True}, candidates)
        np.testing.assert_array_equal(kept, candidates[self.limit._sample_prim_idx == 0])

    def test_active_set_keeps_distinct_primitives_in_the_same_group(self):
        primitives = tuple(
            PrimitiveCollisionShape(
                primitive.name,
                "shared_hand",
                primitive.body_id,
                primitive.local_a,
                primitive.local_b,
                primitive.radius,
            )
            for primitive in self.limit.primitives
        )
        limit = SDFObjectCollisionLimit(
            self.limit.model,
            primitives,
            sample_count=1,
            use_omomo_signed_sdf=True,
        )
        limit._objects = [{"name": "box"}]
        limit._sample_allowed_distances = np.broadcast_to(
            limit._base_sample_allowed_distances.reshape(1, -1),
            (1, limit._sample_prim_idx.size),
        ).copy()
        limit._last_object_sample_distances = (
            limit._sample_allowed_distances - 0.001
        )
        selected = limit._active_constraint_sample_pairs()
        selected_primitives = {
            int(limit._sample_prim_idx[sample_idx])
            for _, sample_idx, _ in selected
        }

        self.assertEqual(selected_primitives, {0, 1})

    def test_penetrated_hard_recovery_keeps_its_qp_constraint(self):
        self.limit.soft_feasibility_recovery = True
        self.limit.enforce_penetration_recovery = True
        self.limit._last_object_sample_distances = np.nextafter(self.limit._sample_allowed_distances, -np.inf)

        self.assertTrue(self.limit._active_constraint_sample_pairs())

    def test_penetrated_soft_surface_does_not_become_a_hard_qp_constraint(self):
        self.limit.soft_feasibility_recovery = True
        self.limit.enforce_penetration_recovery = False
        self.limit._last_object_sample_distances = np.nextafter(self.limit._sample_allowed_distances, -np.inf)

        self.assertFalse(self.limit._active_constraint_sample_pairs())

    def test_closest_sample_active_set_also_keeps_every_violated_sample(self):
        self.limit.closest_sample_constraint_per_primitive = True
        torso_samples = np.flatnonzero(self.limit._sample_prim_idx == 0)
        distances = np.full_like(self.limit._sample_allowed_distances, np.inf)
        distances[0, torso_samples] = self.limit._sample_allowed_distances[0, torso_samples] + np.asarray([-0.002, -0.001, 0.010])
        self.limit._last_object_sample_distances = distances
        selected = self.limit._active_constraint_sample_pairs()
        self.assertEqual({sample_idx for _, sample_idx, _ in selected}, {int(torso_samples[0])})

        self.limit.include_all_violated_samples = True
        selected = self.limit._active_constraint_sample_pairs()
        self.assertEqual({sample_idx for _, sample_idx, _ in selected}, set(torso_samples[:2].tolist()))

        distances[0, torso_samples] = self.limit._sample_allowed_distances[0, torso_samples] + np.asarray([0.002, 0.001, 0.010])
        self.limit._last_object_sample_distances = distances
        selected = self.limit._active_constraint_sample_pairs()
        self.assertEqual({sample_idx for _, sample_idx, _ in selected}, {int(torso_samples[1])})

    def test_nonlinear_feasibility_uses_the_configured_clearance_margin(self):
        self.limit.use_omomo_signed_sdf = True
        torso_samples = self.limit._sample_prim_idx == 0
        pelvis_samples = self.limit._sample_prim_idx == 1
        self.limit._sample_allowed_distances[0, torso_samples] = 0.003
        self.limit._sample_allowed_distances[0, pelvis_samples] = 0.001
        distances = np.full_like(
            self.limit._sample_allowed_distances,
            np.inf,
        )
        distances[0, torso_samples] = 0.002
        distances[0, pelvis_samples] = 0.0015
        self.limit._sample_object_distances_and_normals = lambda _data: (
            distances,
            np.zeros((self.limit._sample_prim_idx.size, 3), dtype=float),
            np.zeros(
                (2, self.limit._sample_prim_idx.size, 3),
                dtype=float,
            ),
        )

        margins = self.limit.nonlinear_feasibility_margins(
            SimpleNamespace(data=None)
        )

        np.testing.assert_allclose(
            margins,
            np.asarray([-0.001, 0.0005]),
            atol=0.0,
            rtol=0.0,
        )

    def test_unknown_contact_object_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown scene object"):
            self.limit.set_localized_group_object_contacts(
                (
                    {
                        "group": "torso",
                        "object_name": "missing",
                    },
                ),
                self.configuration,
                0,
            )
if __name__ == "__main__":
    unittest.main()
