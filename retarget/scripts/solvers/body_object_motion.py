"""Continue the previous emitted frame's convex--triangle separating features."""
import mujoco
import numpy as np
from mink.limits.limit import Constraint, Limit
from geometry._collision_batch import contact_arrays, point_jacobians
from solvers.mujoco_mink_ik_solver import COLLISION_FEASIBILITY_COMPARISON_EPSILON_M


class BodyObjectMotionLimit(Limit):
    """One output frame retains its contact sides across all inner IK iterations."""
    allow_initial_infeasibility = True
    nonlinear_feasibility_velocity_indices_configuration_independent = True

    def __init__(self, geometry, configuration):
        self.geometry, self.model = geometry, geometry.model
        self.nonlinear_feasibility_tolerance = float(geometry.nonlinear_feasibility_tolerance or 0.)
        self.vertices = {geom: shape.points() for geom, shape in geometry._robot_shapes.items() if self.model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH}
        self.reference_positions = configuration.data.geom_xpos.copy()
        self.reference_rotations = configuration.data.geom_xmat.reshape(-1, 3, 3).copy()
        self.features = []
        distances = geometry.margins(configuration)
        # Only a separated pair has an established side; exact geometry owns recovery from overlap.
        for row in geometry._enabled_row_indices[(distances[geometry._enabled_row_indices] < geometry.detection_distance) & (distances[geometry._enabled_row_indices] >= -(float(geometry.distance_tolerance) + COLLISION_FEASIBILITY_COMPARISON_EPSILON_M))]:
            geom, obj_id = geometry.pair_keys[row]; obj = geometry._objects[obj_id]
            geometry._compute_geom_object_distance(configuration, geom, obj_id, obj)
            faces, _, _, raw_normals = contact_arrays(geometry._collision_result)
            pose = obj['pose']; rotation = configuration.data.geom_xmat[geom].reshape(3, 3)
            planes = (-raw_normals / np.linalg.norm(raw_normals, axis=1)[:, None]) @ pose[:3, :3]
            triangles = obj['exact_geometry']['vertices'][obj['exact_geometry']['faces'][faces]]
            edges = np.roll(triangles, -1, axis=1) - triangles
            normals = np.cross(edges[:, 0], edges[:, 1]); lengths = np.linalg.norm(normals, axis=1)
            valid = lengths > 0.; triangles, edges, normals, planes = triangles[valid], edges[valid], normals[valid] / lengths[valid, None], planes[valid]
            edge_normals = np.cross(edges, normals[:, None, :]); edge_normals /= np.linalg.norm(edge_normals, axis=2)[:, :, None]
            # Retain the established convex/triangle witness plane, with finite material edges.
            axes = np.concatenate((planes[:, None, :], edge_normals), axis=1)
            bounds = np.concatenate((np.max(np.einsum('nvi,ni->nv', triangles, planes), axis=1)[:, None], np.einsum('nvi,nvi->nv', triangles, edge_normals)), axis=1)
            world_axes = axes @ pose[:3, :3].T
            support = (self._support_points(int(geom), (world_axes @ rotation).reshape(-1, 3)) @ rotation.T + configuration.data.geom_xpos[geom]).reshape(-1, 4, 3)
            margins = np.einsum('nki,nki->nk', support - pose[:3, 3], world_axes) - bounds
            separated = margins >= -float(geometry.distance_tolerance)
            for axis, bound, allowed in zip(axes, bounds, separated):
                if np.any(allowed): self.features.append((geom, str(obj['name']), axis, bound / float(obj['scale']), allowed))
        self._cache_q = None
        self.set_objects(geometry._objects)

    def set_objects(self, objects):
        by_name = {str(obj['name']):obj for obj in objects}
        features = [(g,n,v,h,a) for g,n,v,h,a in self.features if n in by_name]
        self.geom_ids = np.asarray([f[0] for f in features], dtype=int)
        self.body_ids = self.model.geom_bodyid[self.geom_ids]
        self.normals = np.asarray([v @ by_name[n]['pose'][:3,:3].T for g,n,v,h,a in features]).reshape(-1,4,3)
        self.offsets = np.asarray([h * float(by_name[n]['scale']) + (v @ by_name[n]['pose'][:3,:3].T) @ by_name[n]['pose'][:3,3] for g,n,v,h,a in features]).reshape(-1,4)
        self.allowed_axes = np.asarray([a for g,n,v,h,a in features], dtype=bool).reshape(-1,4)
        self._geom_rows = tuple((int(geom), np.flatnonzero(self.geom_ids == geom)) for geom in np.unique(self.geom_ids))
        for geom, rows in self._geom_rows:
            rotation = self.reference_rotations[geom]
            points = (self._support_points(int(geom), (self.normals[rows] @ rotation).reshape(-1,3)) @ rotation.T + self.reference_positions[geom]).reshape(-1,4,3)
            self.allowed_axes[rows] |= np.einsum('nki,nki->nk', points, self.normals[rows]) - self.offsets[rows] >= -float(self.geometry.distance_tolerance)
        # Keep only frame-boundary separation certificates; inner IK iterations cannot introduce a corner-cutting axis.
        self.dependencies = tuple(self.geometry._geom_velocity_indices[int(g)] for g in self.geom_ids)
        self._support_axes = tuple((geom, rows, *np.unique(self.normals[rows][self.allowed_axes[rows]], axis=0, return_inverse=True), np.flatnonzero(self.allowed_axes[rows].reshape(-1))) for geom, rows in self._geom_rows)
        self._cache_q = None

    def _update(self, configuration):
        if self._cache_q is not None and np.array_equal(self._cache_q, configuration.q): return
        self._margins, self._points, self._active_normals = np.zeros(len(self.geom_ids)), np.zeros((len(self.geom_ids),3)), np.zeros((len(self.geom_ids),3))
        for geom, rows, axes, inverse, allowed in self._support_axes:
            rotation = configuration.data.geom_xmat[geom].reshape(3,3)
            local_normals = axes @ rotation
            points = np.zeros((len(rows) * 4, 3))
            points[allowed] = (self._support_points(geom, local_normals) @ rotation.T + configuration.data.geom_xpos[geom])[inverse]
            points = points.reshape(-1, 4, 3)
            margins = np.einsum('nki,nki->nk', points, self.normals[rows]) - self.offsets[rows]
            margins = np.where(self.allowed_axes[rows], margins, -np.inf)
            active = np.argmax(margins, axis=1); slots = np.arange(len(rows))
            self._points[rows], self._active_normals[rows], self._margins[rows] = points[slots,active], self.normals[rows,active], margins[slots,active]
        self._cache_q = configuration.q.copy(); self._jacobian = None

    def _support_points(self, geom, normals):
        kind, size = int(self.model.geom_type[geom]), self.model.geom_size[geom]
        if kind == mujoco.mjtGeom.mjGEOM_MESH: return self.vertices[geom][np.argmin(self.vertices[geom] @ normals.T, axis=0)]
        if kind == mujoco.mjtGeom.mjGEOM_BOX: return -np.sign(normals)*size
        if kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID: return -normals*size**2/np.linalg.norm(normals*size, axis=1)[:,None]
        if kind in (mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_CAPSULE):
            points = -size[0]*normals
            if kind == mujoco.mjtGeom.mjGEOM_CAPSULE: points[:,2] -= size[1]*np.sign(normals[:,2])
            return points
        if kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
            radius = np.linalg.norm(normals[:,:2], axis=1)[:,None]
            xy = np.divide(-size[0]*normals[:,:2], radius, out=np.zeros_like(normals[:,:2]), where=radius>0.)
            return np.column_stack((xy, -size[1]*np.sign(normals[:,2])))
        raise ValueError(f'Unsupported compiled body collision type {kind}')

    def margins(self, configuration):
        self._update(configuration); return self._margins.copy()

    def minimum_margin(self, configuration):
        return float(np.min(self.margins(configuration), initial=np.inf))

    def margin_jacobian(self, configuration):
        self._update(configuration)
        if self._jacobian is None:
            jacobian = point_jacobians(self.model, configuration.data, self._points, np.asarray(self.body_ids, dtype=np.int64)) if len(self.body_ids) else np.zeros((0,3,self.model.nv))
            self._jacobian = np.einsum('ni,nij->nj', self._active_normals, jacobian)
        return self._jacobian.copy()

    def linearized_feasibility_margins(self, configuration):
        return self.margins(configuration), self.margin_jacobian(configuration), np.arange(len(self.geom_ids))

    def nonlinear_feasibility_velocity_indices(self, configuration):
        return self.dependencies

    def compute_qp_inequalities(self, configuration, dt):
        margins, jacobian = self.margins(configuration), self.margin_jacobian(configuration)
        bounds = self.geometry.gain * (margins + float(self.geometry.nonlinear_feasibility_tolerance or 0.))
        return Constraint(G=-jacobian, h=bounds) if len(margins) else Constraint()
