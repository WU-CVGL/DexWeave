import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import trimesh
import mujoco
import mink

from geometry.humoto_object_sdf import ApproxMeshSDF
from solvers.mujoco_mink_ik_solver import PrimitiveCollisionShape, SDFObjectCollisionLimit, SDFObjectCollisionTask, ObjectCollisionEnvelopeTask


class OmomoMaterialSDFTest(unittest.TestCase):
    def test_independent_finger_clearance_retains_its_own_penalty(self):
        with tempfile.TemporaryDirectory() as directory:
            sdf = self._make_sdf(directory)
            model = mujoco.MjModel.from_xml_string("<mujoco><worldbody><body name='first'><freejoint name='first_joint'/><geom type='sphere' size='0.01'/></body><body name='second'><freejoint name='second_joint'/><geom type='sphere' size='0.01'/></body></worldbody></mujoco>")
            primitives = []
            for name, x in [('first', 0.48), ('second', 0.49)]:
                points = np.tile([0.6, 0.137, 0.117], (50, 1)); points[0, 0] = x
                primitives.append(PrimitiveCollisionShape(name, 'l_hand', int(model.body(name).id), np.zeros(3), np.zeros(3), 0.0, sample_points_local=points))
            limit = SDFObjectCollisionLimit(model, tuple(primitives), use_omomo_signed_sdf=True, minimum_distance=0.003)
            with patch("geometry.humoto_object_sdf.OMOMO_MATERIAL_SDF_RESOLUTION", 64):
                limit.set_objects((dict(pose=np.eye(4), mesh_path=sdf.mesh_path, name='box', scale=1.0, auto_unit_scale=False, sdf=sdf),))
            sampled = SDFObjectCollisionTask(limit, np.ones(2), penalize_surface_crossing=True)
            task = ObjectCollisionEnvelopeTask(sampled, limit)
            configuration = mink.Configuration(model)
            before = 0.5 * float(np.sum(task.compute_error(configuration)**2))
            q = configuration.q.copy(); q[int(model.jnt_qposadr[model.joint('second_joint').id])] += 0.005; configuration.update(q)
            after = 0.5 * float(np.sum(task.compute_error(configuration)**2))
            self.assertLess(after, before)
            np.testing.assert_allclose([before, after], [(2*0.02+0.003)**2 + (2*0.01+0.003)**2, (2*0.02+0.003)**2 + (2*0.005+0.003)**2], atol=1e-8, rtol=0.0)

    def test_material_envelope_preserves_clearance_before_contact(self):
        with tempfile.TemporaryDirectory() as directory:
            sdf = self._make_sdf(directory)
            model = mujoco.MjModel.from_xml_string("<mujoco><worldbody><body name='robot'><freejoint/><geom type='sphere' size='0.01'/></body></worldbody></mujoco>")
            primitive = PrimitiveCollisionShape('surface', 'l_hand', int(model.body('robot').id), np.zeros(3), np.zeros(3), 0.0, sample_points_local=np.array([[0.519, 0.137, 0.117]]))
            limit = SDFObjectCollisionLimit(model, (primitive,), use_omomo_signed_sdf=True, minimum_distance=0.003)
            with patch("geometry.humoto_object_sdf.OMOMO_MATERIAL_SDF_RESOLUTION", 64):
                limit.set_objects((dict(pose=np.eye(4), mesh_path=sdf.mesh_path, name='box', scale=1.0, auto_unit_scale=False, sdf=sdf),))
            sampled = SDFObjectCollisionTask(limit, np.ones(1), penalize_surface_crossing=True)
            envelope = ObjectCollisionEnvelopeTask(sampled, limit)
            configuration = mink.Configuration(model)
            jacobian, margins, groups, _ = envelope.linearized_clearance_envelope(configuration)
            # A 10 mm approach from 19 mm separation stays outside the 3 mm clearance target.
            step = np.zeros(model.nv); step[0] = -0.01
            self.assertGreater(float(margins[1]), 0.0)
            self.assertGreaterEqual(float(np.min(margins + jacobian @ step)), -1e-12)
            np.testing.assert_allclose(margins[1], np.sqrt(2.0)*(0.019-0.003), atol=1e-7)
            np.testing.assert_allclose(jacobian[1, :3], [np.sqrt(2.0), 0.0, 0.0], atol=1e-7)

    def _make_sdf(self, directory: str, *, internal_shell: bool = False, centroid_extents: bool = False) -> ApproxMeshSDF:
        mesh_dir = Path(directory) / "captured_objects"
        mesh_dir.mkdir()
        mesh_path = mesh_dir / "box.obj"
        outer = trimesh.creation.box(extents=np.ones(3, dtype=float))
        mesh = (
            trimesh.util.concatenate(
                (
                    outer,
                    trimesh.creation.box(extents=np.full(3, 0.5, dtype=float)),
                )
            )
            if internal_shell
            else outer
        )
        mesh.export(mesh_path)
        sdf_dir = Path(directory) / "rest_object_sdf_256_npy_files"
        sdf_dir.mkdir()
        axis = np.linspace(-0.8, 0.8, 64, dtype=np.float64)
        gx, gy, gz = np.meshgrid(axis, axis, axis, indexing="ij")
        points = np.stack((gx, gy, gz), axis=-1)
        box_coordinates = np.abs(points) - 0.5
        object_sdf = (
            np.linalg.norm(np.maximum(box_coordinates, 0.0), axis=-1)
            + np.minimum(np.max(box_coordinates, axis=-1), 0.0)
        ).astype(np.float32)
        official_sdf = object_sdf / 0.8
        np.save(sdf_dir / "box.obj.npy", official_sdf)
        metadata = ({"centroid": [0.0, 0.0, 0.0], "extents": [1.0, 1.6, 1.2], "grid_dim": 64} if centroid_extents else {"coord_center": [0.0, 0.0, 0.0], "coord_min": -0.8, "coord_max": 0.8})
        (sdf_dir / "box.obj.json").write_text(json.dumps(metadata))
        sdf = ApproxMeshSDF(str(mesh_path), auto_unit_scale=False)
        with patch("geometry.humoto_object_sdf.OMOMO_MATERIAL_SDF_RESOLUTION", 64):
            report = sdf.prepare_omomo_signed_sdf()
        sdf._test_material_sdf_spacing = float(report["spacing_object"][0])
        sdf._test_material_sdf_report = report
        sdf.update_pose(np.eye(4, dtype=float))
        return sdf

    def test_centroid_extents_metadata_uses_the_official_cube_and_distance_scale(self):
        with tempfile.TemporaryDirectory() as directory:
            sdf = self._make_sdf(directory, centroid_extents=True)
            distance = float(sdf.omomo_signed_distance_world(np.asarray([0.6, 0.0, 0.0]))[0])
        self.assertEqual(sdf._test_material_sdf_report["metadata_schema"], "centroid_extents")
        self.assertAlmostEqual(float(sdf._test_material_sdf_report["distance_scale_object"]), 0.8, delta=1e-12)
        np.testing.assert_allclose(sdf._omomo_sdf_grid_min, np.full(3, -0.8), atol=1e-12, rtol=0.0)
        np.testing.assert_allclose(sdf._omomo_sdf_grid_max, np.full(3, 0.8), atol=1e-12, rtol=0.0)
        self.assertAlmostEqual(distance, 0.1, delta=float(sdf._test_material_sdf_spacing) + 1e-8)

    def test_internal_triangle_shell_does_not_create_an_extra_material_boundary(self):
        with tempfile.TemporaryDirectory() as directory:
            sdf = self._make_sdf(directory, internal_shell=True)
            distances = sdf.omomo_signed_distance_world(
                np.asarray([[0.0, 0.0, 0.0], [0.45, 0.0, 0.0], [0.60, 0.0, 0.0]])
            )
        self.assertLess(float(distances[0]), 0.0)
        self.assertLess(float(distances[1]), 0.0)
        self.assertGreater(float(distances[2]), 0.0)

    def test_gradient_matches_the_distance_directional_derivative(self):
        with tempfile.TemporaryDirectory() as directory:
            sdf = self._make_sdf(directory)
            point = np.asarray([0.437, 0.123, -0.217], dtype=float)
            direction = np.asarray([0.3, -0.4, 0.5], dtype=float)
            direction /= np.linalg.norm(direction)
            step = 1e-5
            _, gradient = sdf.omomo_signed_distance_world(point, need_gradient=True)
            upper = float(sdf.omomo_signed_distance_world(point + step * direction)[0])
            lower = float(sdf.omomo_signed_distance_world(point - step * direction)[0])
        self.assertAlmostEqual(float(gradient[0] @ direction), (upper - lower) / (2.0 * step), delta=1e-6)

    def test_interpolated_corner_gradient_matches_world_finite_differences(self):
        with tempfile.TemporaryDirectory() as directory:
            sdf = self._make_sdf(directory)
            angle = 0.37
            rotation = np.array([[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]])
            pose = np.eye(4); pose[:3, :3] = 1.6 * rotation; pose[:3, 3] = [0.2, -0.1, 0.3]
            sdf.update_pose(pose)
            points = np.array([[0.491, 0.493, 0.1], [0.551, 0.565, 0.12]]) @ pose[:3, :3].T + pose[:3, 3]
            values, gradient = sdf.omomo_signed_distance_world(points, need_gradient=True)
            h = 1e-6
            numerical = np.column_stack([(sdf.omomo_signed_distance_world(points + h*np.eye(3)[axis]) - sdf.omomo_signed_distance_world(points - h*np.eye(3)[axis]))/(2*h) for axis in range(3)])
            self.assertGreater(np.max(np.abs(np.linalg.norm(numerical, axis=1) - 1.0)), 0.05)
            np.testing.assert_allclose(gradient, numerical, atol=1e-8, rtol=1e-7)
            np.testing.assert_array_equal(values, sdf.omomo_signed_distance_world(points))

    def test_collision_gradient_reuses_the_material_sdf_normal(self):
        with tempfile.TemporaryDirectory() as directory:
            sdf = self._make_sdf(directory)
            point = np.asarray([0.437, 0.123, -0.217], dtype=float)
            gradient = sdf.omomo_collision_gradient_world(point)[0]
            _, direct = sdf.omomo_signed_distance_world(point, need_gradient=True)
        np.testing.assert_allclose(gradient, direct[0], atol=1e-12, rtol=1e-12)

    def test_material_zero_surface_matches_the_expected_box(self):
        with tempfile.TemporaryDirectory() as directory:
            sdf = self._make_sdf(directory)
            spacing = float(sdf._test_material_sdf_spacing)
            distances = sdf.omomo_signed_distance_world(
                np.asarray([[0.5, 0.0, 0.0], [0.5 + 2.0 * spacing, 0.0, 0.0]])
            )
        self.assertLessEqual(float(distances[0]), 1e-12)
        self.assertGreater(float(distances[1]), 0.0)

    def test_material_sdf_distance_is_reported_in_object_units(self):
        with tempfile.TemporaryDirectory() as directory:
            sdf = self._make_sdf(directory)
            spacing = float(sdf._test_material_sdf_spacing)
            distance = float(sdf.omomo_signed_distance_world(np.asarray([0.6, 0.0, 0.0]))[0])
        self.assertGreaterEqual(distance, 0.1 - spacing - 1e-8)
        self.assertLessEqual(distance, 0.1 + 1e-8)

    def test_material_sdf_pose_cache_updates_scale_rotation_and_translation(self):
        with tempfile.TemporaryDirectory() as directory:
            sdf = self._make_sdf(directory)
            rotation = np.asarray([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=float)
            pose = np.eye(4, dtype=float)
            pose[:3, :3] = 2.0 * rotation
            pose[:3, 3] = np.asarray([1.0, 2.0, 3.0])
            sdf.update_pose(pose)
            point_world = pose[:3, :3] @ np.asarray([0.6, 0.0, 0.0]) + pose[:3, 3]
            distance, gradient = sdf.omomo_signed_distance_world(point_world, need_gradient=True)
        self.assertAlmostEqual(float(distance[0]), 0.2, delta=2.0 * float(sdf._test_material_sdf_spacing) + 1e-8)
        np.testing.assert_allclose(gradient[0] / np.linalg.norm(gradient[0]), rotation[:, 0], atol=1e-12, rtol=0.0)

    def test_outside_grid_query_extends_the_material_grid_border_distance(self):
        with tempfile.TemporaryDirectory() as directory:
            sdf = self._make_sdf(directory)
            point = np.asarray([0.90, 0.20, 0.0], dtype=float)
            distance, gradient = sdf.omomo_signed_distance_world(point, need_gradient=True)
            border_distance = sdf.omomo_signed_distance_world(np.asarray([0.80, 0.20, 0.0]))
            collision_gradient = sdf.omomo_collision_gradient_world(point)
        self.assertAlmostEqual(float(distance[0]), float(border_distance[0]) + 0.10, delta=1e-12)
        np.testing.assert_allclose(gradient[0], np.asarray([1.0, 0.0, 0.0]), atol=1e-12, rtol=0.0)
        np.testing.assert_allclose(collision_gradient[0], gradient[0], atol=1e-12, rtol=0.0)

    def test_grid_exit_uses_material_border_independent_of_mesh_bounds(self):
        with tempfile.TemporaryDirectory() as directory:
            sdf = self._make_sdf(directory)
            sdf._omomo_sdf_grid = np.asarray(sdf._omomo_sdf_grid, dtype=np.float64).copy()
            sdf._omomo_sdf_grid_min = np.asarray(sdf._omomo_sdf_grid_min, dtype=np.float64).copy()
            sdf._omomo_sdf_grid_max = np.asarray(sdf._omomo_sdf_grid_max, dtype=np.float64).copy()
            sdf._omomo_sdf_grid_min[0] = -0.49
            sdf._omomo_sdf_grid_max[0] = -0.49 + sdf._omomo_sdf_grid_spacing[0] * (sdf._omomo_sdf_dims[0] - 1)
            sdf._omomo_sdf_grid[0, :, :] = -0.02
            inside = float(sdf.omomo_signed_distance_world(np.asarray([-0.49 + 1e-9, 0.60, 0.0]))[0])
            outside = float(sdf.omomo_signed_distance_world(np.asarray([-0.49 - 1e-9, 0.60, 0.0]))[0])
        self.assertAlmostEqual(inside, outside, delta=1e-7)

    def test_outside_grid_collision_direction_matches_the_domain_extension(self):
        with tempfile.TemporaryDirectory() as directory:
            sdf = self._make_sdf(directory)
            material_axis = np.linspace(-1.0, 1.0, int(sdf._omomo_sdf_dims[1]), dtype=np.float64)
            sdf._omomo_sdf_grid = np.broadcast_to(material_axis.reshape(1, -1, 1), tuple(sdf._omomo_sdf_dims)).copy()
            gradient = sdf.omomo_collision_gradient_world(np.asarray([-0.90, 0.20, 0.0]))
        expected = np.asarray([-1.0, 1.0, 0.0], dtype=float)
        np.testing.assert_allclose(gradient[0], expected, atol=1e-12, rtol=0.0)

    def test_outside_grid_broadphase_skips_exact_surface_only_when_safely_inactive(self):
        with tempfile.TemporaryDirectory() as directory:
            sdf = self._make_sdf(directory)
            point = np.asarray([0.90, 0.20, 0.0], dtype=float)
            conservative = float(sdf.omomo_signed_distance_world(point, distance_upper_bound_world=0.2)[0])
            exact_count = int(sdf._omomo_sdf_last_exact_count)
            exact = float(sdf.omomo_signed_distance_world(point)[0])
        self.assertEqual(exact_count, 0)
        self.assertLessEqual(conservative, exact)
        self.assertGreater(conservative, 0.2)

    def test_undefined_medial_axis_gradient_is_ignored_only_outside_the_active_band(self):
        with tempfile.TemporaryDirectory() as directory:
            sdf = self._make_sdf(directory)
            axis = np.linspace(-0.8, 0.8, int(sdf._omomo_sdf_dims[2]), dtype=np.float64)
            distance_object = 0.3 + np.abs(axis)
            sdf._omomo_sdf_grid = np.broadcast_to(
                (distance_object / float(sdf._omomo_sdf_distance_scale_object)).reshape(1, 1, -1),
                tuple(sdf._omomo_sdf_dims),
            ).copy()
            distance, gradient = sdf.omomo_signed_distance_world(
                np.zeros(3, dtype=float),
                need_gradient=True,
                distance_upper_bound_world=0.2,
            )
            with self.assertRaisesRegex(FloatingPointError, "undefined gradient"):
                sdf.omomo_signed_distance_world(
                    np.zeros(3, dtype=float),
                    need_gradient=True,
                    distance_upper_bound_world=0.4,
                )
        self.assertGreater(float(distance[0]), 0.2)
        np.testing.assert_array_equal(gradient[0], np.zeros(3, dtype=float))

    def test_query_band_preserves_near_residuals_and_limits_active_constraints(self):
        with tempfile.TemporaryDirectory() as directory:
            sdf = self._make_sdf(directory)
            model = mujoco.MjModel.from_xml_string("<mujoco><worldbody><body name='robot'><freejoint/><geom type='sphere' size='0.01'/></body></worldbody></mujoco>")
            primitives = tuple(PrimitiveCollisionShape(name, "body", int(model.body("robot").id), np.zeros(3), np.zeros(3), 0.0, sample_points_local=np.array([[x, 0.137, 0.117]])) for name, x in [("near", 0.519), ("far", 0.525), ("penetrating", 0.49)])
            configuration = mink.Configuration(model)
            results = []
            for band in (0.035, 0.020):
                limit = SDFObjectCollisionLimit(model, primitives, use_omomo_signed_sdf=True, minimum_distance=0.003, detection_distance=band)
                with patch("geometry.humoto_object_sdf.OMOMO_MATERIAL_SDF_RESOLUTION", 64):
                    limit.set_objects((dict(pose=np.eye(4), mesh_path=sdf.mesh_path, name="box", scale=1.0, auto_unit_scale=False, sdf=sdf),))
                task = SDFObjectCollisionTask(limit, np.full(3, 1.0/0.035**2))
                results.append((limit.clearances(configuration), task.compute_error(configuration), task.compute_jacobian(configuration), limit.compute_qp_inequalities(configuration, .02)))
            self.assertTrue(np.isfinite(results[0][0][0, 1]))
            self.assertEqual(results[0][3].G.shape[0], 3)
            self.assertEqual(results[1][3].G.shape[0], 2)
            for i in (1, 2): np.testing.assert_array_equal(results[0][i], results[1][i])
            np.testing.assert_array_equal(results[0][0][0, [0, 2]], results[1][0][0, [0, 2]])

    def test_material_sdf_nonunit_slope_cannot_hide_a_penetrating_capsule(self):
        with tempfile.TemporaryDirectory() as directory:
            sdf = self._make_sdf(directory)
            axis = np.linspace(-.8, .8, int(sdf._omomo_sdf_dims[0]))
            sdf._omomo_sdf_grid = np.broadcast_to((1.3 * axis / sdf._omomo_sdf_distance_scale_object)[:, None, None], tuple(sdf._omomo_sdf_dims)).copy()
            model = mujoco.MjModel.from_xml_string("<mujoco><worldbody><body name='robot'><freejoint/><geom type='sphere' size='0.01'/></body></worldbody></mujoco>")
            primitive = PrimitiveCollisionShape('capsule', 'body', int(model.body('robot').id), np.array([.04, 0, 0]), np.array([.26, 0, 0]), .06)
            limit = SDFObjectCollisionLimit(model, (primitive,), sample_count=3, use_omomo_signed_sdf=True, minimum_distance=.003, detection_distance=.020)
            with patch("geometry.humoto_object_sdf.OMOMO_MATERIAL_SDF_RESOLUTION", 64):
                limit.set_objects((dict(pose=np.eye(4), mesh_path=sdf.mesh_path, name='box', scale=1.0, auto_unit_scale=False, sdf=sdf),))
            configuration = mink.Configuration(model)
            np.testing.assert_allclose(np.min(limit.clearances(configuration)), -.008, atol=1e-12, rtol=0)
            np.testing.assert_allclose(limit.minimum_margin(configuration), -.011, atol=1e-12, rtol=0)
            np.testing.assert_allclose(limit.nonlinear_feasibility_margins(configuration), [-.011], atol=1e-12, rtol=0)
            np.testing.assert_allclose(limit.nonlinear_feasibility_selected_margins(configuration, np.array([0])), [-.011], atol=1e-12, rtol=0)
            limit.set_localized_group_object_contacts((dict(group='body', object_name='box'),), configuration, 0)
            np.testing.assert_allclose(limit._sample_allowed_distances, [[0.0, .003, .003]], atol=0, rtol=0)
            np.testing.assert_allclose(limit.minimum_margin(configuration), -.008, atol=1e-12, rtol=0)
            np.testing.assert_allclose(limit.nonlinear_feasibility_selected_margins(configuration, np.array([0])), [-.008], atol=1e-12, rtol=0)

    def test_collision_limit_preserves_inactive_material_scalars_with_zero_gradient(self):
        with tempfile.TemporaryDirectory() as directory:
            sdf = self._make_sdf(directory)
            model = mujoco.MjModel.from_xml_string("<mujoco><worldbody><body name='robot'><freejoint/><geom type='sphere' size='0.01'/></body></worldbody></mujoco>")
            primitive = PrimitiveCollisionShape("surface", "body", int(model.body("robot").id), np.zeros(3), np.zeros(3), 0.0, sample_points_local=np.array([[-0.7, 0.0, 0.0], [0.7, 0.0, 0.0]]))
            axis = np.linspace(-0.8, 0.8, int(sdf._omomo_sdf_dims[2]))
            sdf._omomo_sdf_grid = np.broadcast_to(((0.3 + np.abs(axis)) / sdf._omomo_sdf_distance_scale_object).reshape(1, 1, -1), tuple(sdf._omomo_sdf_dims)).copy()
            configuration = mink.Configuration(model)
            for detection_distance in (0.035, 0.4):
                limit = SDFObjectCollisionLimit(model, (primitive,), use_omomo_signed_sdf=True, minimum_distance=0.003, detection_distance=detection_distance)
                with patch("geometry.humoto_object_sdf.OMOMO_MATERIAL_SDF_RESOLUTION", 64):
                    limit.set_objects((dict(pose=np.eye(4), mesh_path=sdf.mesh_path, name="box", scale=1.0, auto_unit_scale=False, sdf=sdf),))
                if detection_distance == 0.4:
                    with self.assertRaisesRegex(FloatingPointError, "undefined gradient"):
                        limit.clearances(configuration)
                    continue
                clearance = limit.clearances(configuration)
                np.testing.assert_allclose(clearance[0], sdf.omomo_signed_distance_world(primitive.sample_points_local), atol=0.0, rtol=0.0)
                self.assertTrue(np.all(clearance > detection_distance))
                task = SDFObjectCollisionTask(limit, np.ones(1))
                np.testing.assert_array_equal(task.compute_error(configuration), np.zeros_like(task.compute_error(configuration)))
                np.testing.assert_array_equal(task.compute_jacobian(configuration), np.zeros_like(task.compute_jacobian(configuration)))
                self.assertGreater(limit.minimum_margin(configuration), detection_distance)

    def test_collision_task_preserves_material_distance_derivatives_and_geometry_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            sdf = self._make_sdf(directory)
            model = mujoco.MjModel.from_xml_string("<mujoco><worldbody><body name='robot'><freejoint/><geom type='sphere' size='0.01'/></body></worldbody></mujoco>")
            primitive = PrimitiveCollisionShape("surface", "body", int(model.body("robot").id), np.zeros(3), np.zeros(3), 0.0)
            limit = SDFObjectCollisionLimit(model, (primitive,), use_omomo_signed_sdf=True, minimum_distance=0.03)
            with patch("geometry.humoto_object_sdf.OMOMO_MATERIAL_SDF_RESOLUTION", 64):
                limit.set_objects((dict(pose=np.eye(4), mesh_path=sdf.mesh_path, name="box", scale=1.0, auto_unit_scale=False, sdf=sdf),))
            configuration = mink.Configuration(model)
            q = configuration.q.copy(); q[:3] = [0.493, 0.497, 0.137]; configuration.update(q)
            task = SDFObjectCollisionTask(limit, np.ones(1))
            task.compute_error(configuration)
            cached = limit._last_object_sample_normals.copy()
            analytic = task.compute_jacobian(configuration).copy()[:, :3]
            np.testing.assert_array_equal(limit._last_object_sample_normals, cached)
            columns = []
            for axis in range(3):
                delta = np.zeros(model.nq); delta[axis] = 1e-6
                configuration.update(q + delta); upper = task.compute_error(configuration).copy()
                configuration.update(q - delta); lower = task.compute_error(configuration).copy()
                columns.append((upper - lower) / 2e-6)
            np.testing.assert_allclose(analytic, np.column_stack(columns), atol=1e-7, rtol=0.0)

    def test_material_penetration_peak_is_not_diluted_by_other_hand_samples(self):
        with tempfile.TemporaryDirectory() as directory:
            sdf = self._make_sdf(directory)
            model = mujoco.MjModel.from_xml_string("<mujoco><worldbody><body name='robot'><freejoint/><geom type='sphere' size='0.01'/></body></worldbody></mujoco>")
            errors = []
            for count in (50, 100):
                points = np.tile([0.6, 0.137, 0.117], (count, 1)); points[0, 0] = 0.48
                primitive = PrimitiveCollisionShape("hand_surface", "l_hand", int(model.body("robot").id), np.zeros(3), np.zeros(3), 0.0, sample_points_local=points)
                limit = SDFObjectCollisionLimit(model, (primitive,), use_omomo_signed_sdf=True, minimum_distance=0.003)
                with patch("geometry.humoto_object_sdf.OMOMO_MATERIAL_SDF_RESOLUTION", 64):
                    limit.set_objects((dict(pose=np.eye(4), mesh_path=sdf.mesh_path, name="box", scale=1.0, auto_unit_scale=False, sdf=sdf),))
                configuration = mink.Configuration(model)
                sampled = SDFObjectCollisionTask(limit, np.ones(1), normalize_groups=True, penalize_surface_crossing=True)
                envelope = ObjectCollisionEnvelopeTask(sampled, limit)
                errors.append(envelope.compute_error(configuration).copy())
                np.testing.assert_allclose(errors[-1], [-np.sqrt(2.0) * (2*0.02+0.003)], atol=1e-7)
                analytic = envelope.compute_jacobian(configuration)[0, :3].copy(); q = configuration.q.copy(); columns = []
                for axis in range(3):
                    delta = np.zeros(model.nq); delta[axis] = 1e-6
                    configuration.update(q + delta); upper = envelope.compute_error(configuration)[0]
                    configuration.update(q - delta); lower = envelope.compute_error(configuration)[0]
                    columns.append((upper - lower) / 2e-6)
                np.testing.assert_allclose(analytic, columns, atol=1e-7)
            np.testing.assert_allclose(errors[0], errors[1], atol=1e-12)

    def test_material_broadphase_uses_the_sdf_domain_instead_of_mesh_bounds(self):
        with tempfile.TemporaryDirectory() as directory:
            sdf = self._make_sdf(directory)
            model = mujoco.MjModel.from_xml_string(
                "<mujoco><worldbody><body name='robot'><freejoint/><geom type='sphere' size='0.01'/></body></worldbody></mujoco>"
            )
            primitive = PrimitiveCollisionShape(
                "body",
                "body",
                int(model.body("robot").id),
                np.zeros(3, dtype=float),
                np.zeros(3, dtype=float),
                0.01,
            )
            limit = SDFObjectCollisionLimit(
                model,
                (primitive,),
                use_omomo_signed_sdf=True,
            )
            pose = np.eye(4, dtype=float)
            pose[:3, 3] = np.asarray([1.0, 2.0, 3.0])
            with patch("geometry.humoto_object_sdf.OMOMO_MATERIAL_SDF_RESOLUTION", 64):
                limit.set_objects(
                    (
                        {
                            "pose": pose,
                            "mesh_path": sdf.mesh_path,
                            "name": "box",
                            "scale": 2.0,
                            "auto_unit_scale": False,
                            "sdf": sdf,
                        },
                    )
                )
        np.testing.assert_allclose(
            limit._objects[0]["bounds"],
            np.asarray([[-0.6, 0.4, 1.4], [2.6, 3.6, 4.6]]),
            atol=1e-12,
            rtol=0.0,
        )


if __name__ == "__main__":
    unittest.main()
