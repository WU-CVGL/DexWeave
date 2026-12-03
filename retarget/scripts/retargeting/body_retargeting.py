from solvers.body_object_motion import BodyObjectMotionLimit
from solvers.nonlinear_feasible_step import ArmBendDomainLimit, NonlinearFeasibleStep
import copy
from mink.tasks.task import Objective, Task as MinkTask
import mujoco
import numpy as np
import pinocchio as pin
from scipy.optimize import minimize
from pathlib import Path
from scipy.spatial.transform import Rotation as SciRot
import xml.etree.ElementTree as ET

from geometry.foot_geometry import G1_OFFICIAL_TOE_POINT_LOCAL_M, infer_robot_foot_geometries
from motion.foot_state_utils import (
    FOOT_STATIONARY_XY_COMPARISON_EPSILON_M,
    FOOT_STATIONARY_XY_NUMERICAL_TOLERANCE_M,
    FOOT_SUPPORT_CORRECTION_SPEED_MPS,
    foot_xy_lock_requested,
    transport_contact_points_from_episode_anchor,
)
from geometry.mesh_collision import mujoco_emittable_self_collision_pairs, _link_group, mujoco_self_collision_pairs
from solvers.material_soft import AcceptedStateMaterialSoftTask, has_material_surface_pairs
from solvers.mujoco_mink_ik_solver import (
    COLLISION_FEASIBILITY_COMPARISON_EPSILON_M,
    MujocoGeomGroundCollisionLimit,
    MujocoGeomObjectCollisionLimit,
    MujocoGeomObjectCollisionTask,
    MujocoGeomSelfCollisionLimit,
    MujocoGeomSelfCollisionTask,
    OMOMO_MATERIAL_SDF_NUMERICAL_TOLERANCE_M,
    OBJECT_SDF_QUERY_DISTANCE_M,
    MujocoMinkStage12Solver,
    MinkIKResult,
    PrimitiveCollisionShape,
    PrimitiveGroundCollisionLimit,
    PrimitiveGroundCollisionTask,
    PrimitiveSelfCollisionLimit,
    PrimitiveSelfCollisionTask,
    SDFObjectCollisionLimit,
    SDFObjectCollisionTask,
)
from solvers.mimic_constraints import mimic_feasible_position_bounds, ordered_mimic_couplings
from robot.robot_semantics import dexterous_finger_identity, load_inspire_mimic_rules, load_robot_semantics
from solvers.task_ik_solver import (
    FrameAxisTask,
    FrameBendBranchTask,
    FrameBendDirectionTask,
    FrameHeightTask,
    FramePointTask,
    FramePositionTask,
    FrameRelativeAxisTask,
    FrameRelativePointTask,
    JointPostureTask,
)

# Query range controls geometry work; this scale preserves the existing soft objective.
STAGE1_OBJECT_COLLISION_DISTANCE_SCALE_M = 0.035

class _ArmJointMarginTask(MinkTask):
    """Posture comfort with reciprocal coordinates only at orientation singularities."""

    def __init__(self, backend, q_indices, neutral, weights, lower, upper):
        self.nv = backend.model.nv
        pin_velocity = {joint.idx_q: joint.idx_v for joint in backend.pin_model.joints if joint.nq == 1}
        self.v_indices = backend.pin_v_to_mj_v[np.asarray([pin_velocity[int(q)] for q in q_indices], dtype=int)]
        velocity_to_position = {int(backend.model.jnt_dofadr[j]): int(backend.model.jnt_qposadr[j]) for j in range(backend.model.njnt) if int(backend.model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_HINGE)}
        self.q_indices = np.asarray([velocity_to_position[int(v)] for v in self.v_indices], dtype=int)
        self.lower, self.upper = np.asarray(lower, dtype=float).copy(), np.asarray(upper, dtype=float).copy()
        chart = (self.lower > backend.pin_model.lowerPositionLimit[q_indices]) | (self.upper < backend.pin_model.upperPositionLimit[q_indices])
        self.chart = np.r_[chart, chart]
        self.resolution = (self.upper-self.lower)*np.sqrt(np.finfo(float).eps)
        self.neutral_margins = np.r_[neutral-self.lower, self.upper-neutral]
        self.scale = np.r_[self.resolution,self.resolution]
        self.reference = self._coordinate(self.neutral_margins)
        derivative = self._coordinate_derivative(self.neutral_margins)
        costs = np.sqrt(2.0*np.asarray(weights)/(derivative[:len(q_indices)]**2+derivative[len(q_indices):]**2))
        super().__init__(cost=np.r_[costs,costs], gain=1.0, lm_damping=0.0)

    def _inverse_margin(self, margins):
        radius = np.hypot(margins, self.scale)
        return np.where(margins >= 0.0, 2.0/np.where(margins >= 0.0, margins+radius, 1.0), 2.0*(radius-margins)/(self.scale*self.scale))

    def _coordinate(self, margins):
        return np.where(self.chart, self._inverse_margin(margins), margins)

    def _coordinate_derivative(self, margins):
        return np.where(self.chart, -self._inverse_margin(margins)/np.hypot(margins,self.scale), 1.0)

    def compute_error(self, configuration):
        values = configuration.q[self.q_indices]
        return self._coordinate(np.r_[values-self.lower,self.upper-values])-self.reference

    def compute_jacobian(self, configuration):
        values = configuration.q[self.q_indices]
        margins = np.r_[values-self.lower,self.upper-values]
        derivative = self._coordinate_derivative(margins)
        jacobian = np.zeros((2*len(values),self.nv))
        jacobian[np.arange(len(values)),self.v_indices] = derivative[:len(values)]
        jacobian[np.arange(len(values))+len(values),self.v_indices] = -derivative[len(values):]
        return jacobian

class _ContactAwareArmPositionTask(MinkTask):
    """A scaled free arm follows its body; contact positions stay in the scene."""
    def __init__(self, backend, hand_id, torso_id, scaled_local, true_world, alpha, weight):
        super().__init__(cost=np.full(3, np.sqrt(2.0*weight)), gain=1.0, lm_damping=1.0)
        self.hand_point = backend._body_local_point(hand_id, None)
        body, local = backend._body_local_point(torso_id, scaled_local)
        self.body_point = (body, local)
        self.true_world, self.alpha = np.asarray(true_world), float(alpha)

    def _point(self, configuration, spec):
        body, local = spec
        position = configuration.data.xpos[body] + configuration.data.xmat[body].reshape(3,3) @ local
        linear, angular = np.zeros((3,configuration.model.nv)), np.zeros((3,configuration.model.nv))
        mujoco.mj_jac(configuration.model,configuration.data,linear,angular,position,body)
        return position, linear

    def compute_error(self, configuration):
        hand, _ = self._point(configuration,self.hand_point); attached, _ = self._point(configuration,self.body_point)
        return hand-(1.0-self.alpha)*attached-self.alpha*self.true_world

    def compute_jacobian(self, configuration):
        _, hand = self._point(configuration,self.hand_point); _, attached = self._point(configuration,self.body_point)
        return hand-(1.0-self.alpha)*attached


class _MacroArmConfigurationProblem:
    def __init__(self, backend, q_seed, descriptors, options):
        self.b = backend
        self.q_pin = np.asarray(q_seed, dtype=float).copy()
        self.q0 = backend.pin_to_mj_q(self.q_pin)
        self.active = backend.pin_v_to_mj_v[np.asarray(options['active_v_indices'], dtype=int)]
        if len(self.active) != 14 or np.any(self.active < 6): raise ValueError('Macro arm solve requires exactly the fourteen arm velocities')
        self.lo, self.hi = backend._pin_bounds_to_mj(options['q_lower'], options['q_upper'])
        soft = tuple(descriptors)
        self.tasks = backend._convert_tasks(soft, self.q0)
        self.equalities = tuple(options.get('equality_constraints', ()))
        self.bend_domain = options['arm_bend_domain']
        self.orientation_domains = self.bend_domain.domains
        self.limits = tuple(options.get('feasibility_limits', ()))
        if any(isinstance(limit, SDFObjectCollisionLimit) and not limit.use_omomo_signed_sdf for limit in self.limits): raise ValueError('Macro hard SDF constraints require signed material distances')
        self.material = tuple(task for task in soft if getattr(task, 'is_accepted_state_material_soft_task', False))
        for task in self.material:
            task.partition_legacy_tasks(tuple(other for other in soft if other is not task and getattr(other, 'collision', None) is task.provider))
            task.begin_solve(self.active)
        vq = {int(backend.model.jnt_dofadr[j]): int(backend.model.jnt_qposadr[j]) for j in range(backend.model.njnt) if int(backend.model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_HINGE)}
        self.active_q = np.asarray([vq[v] for v in self.active], dtype=int)
        self.bounds = [(self.lo[j]-self.q0[j], self.hi[j]-self.q0[j]) for j in self.active_q]
        self.update(np.zeros(len(self.active)))
        owned_limits, owned_rows = [], []
        for limit in self.limits:
            margins = limit.pair_margins(backend.configuration) if isinstance(limit, MujocoGeomSelfCollisionLimit) else limit.margins(backend.configuration)
            if isinstance(limit, (PrimitiveGroundCollisionLimit, MujocoGeomGroundCollisionLimit)):
                velocity_rows = limit._sample_velocity_indices
            elif isinstance(limit, MujocoGeomSelfCollisionLimit):
                velocity_rows = limit._pair_velocity_indices
            elif isinstance(limit, MujocoGeomObjectCollisionLimit):
                velocity_rows = limit._pair_velocity_indices
            elif isinstance(limit, SDFObjectCollisionLimit):
                velocity_rows = limit.nonlinear_feasibility_velocity_indices(backend.configuration)
            else:
                raise TypeError(f"No arm collision ownership contract for {type(limit).__name__}")
            if len(velocity_rows) != len(margins):
                raise ValueError("Arm collision ownership and distance rows disagree")
            active_key = tuple(int(v) for v in self.active)
            cached = getattr(limit, '_macro_arm_owned_rows', None)
            if cached is None or cached[0] != active_key or cached[1] is not velocity_rows:
                active_set = frozenset(active_key)
                selected = np.fromiter((row for row, velocities in enumerate(velocity_rows) if any(int(v) in active_set for v in velocities)), dtype=int)
                limit._macro_arm_owned_rows = (active_key, velocity_rows, selected)
            else:
                selected = cached[2]
            if selected.size:
                owned_limits.append(limit); owned_rows.append(selected)
        self.limits, self.limit_rows = tuple(owned_limits), tuple(owned_rows)
        self.refresh_material_state()
        self.constant_costs = {id(task): .5 * float(np.sum((np.asarray(task.cost) * task.compute_error(backend.configuration)) ** 2)) for task in options.get("constant_tasks", ())}

    def refresh_material_state(self):
        for task in self.material: task.refresh_accepted_state(self.b.configuration)
        self._objective_x = None

    def update(self, x):
        x = np.asarray(x, dtype=float)
        tangent = np.zeros(self.b.model.nv); tangent[self.active] = x
        q = self.q0.copy(); mujoco.mj_integratePos(self.b.model, q, tangent, 1.)
        self.b.configuration.update(q)
        return q

    def objective(self, x):
        self.update(x)
        if self._objective_x is not None and np.array_equal(x, self._objective_x): return self._objective_cache[0], self._objective_cache[1].copy()
        cost = 0.; gradient = np.zeros(self.b.model.nv)
        for task in self.tasks:
            if id(task) in self.constant_costs:
                cost += self.constant_costs[id(task)]; continue
            error = np.asarray(task.compute_error(self.b.configuration), dtype=float)
            jacobian = np.asarray(task.compute_jacobian(self.b.configuration), dtype=float)
            weight = np.asarray(task.cost, dtype=float)
            cost += .5*float(np.sum((weight*error)**2))
            gradient += np.einsum('ij,i->j', jacobian, weight*weight*error)
        parameter_gradient = gradient[self.active]
        if not np.isfinite(cost) or not np.all(np.isfinite(parameter_gradient)): raise FloatingPointError('Nonfinite Macro objective or derivative')
        self._objective_x, self._objective_cache = np.asarray(x).copy(), (cost, parameter_gradient.copy())
        return cost, parameter_gradient

    def objective_curvature(self, x):
        self.update(x)
        curvature = np.zeros((len(self.active), len(self.active)))
        for task in self.tasks:
            if id(task) in self.constant_costs: continue
            jacobian = np.ascontiguousarray(task.compute_jacobian(self.b.configuration)[:, self.active])
            weighted = np.asarray(task.cost).reshape(-1, 1) * jacobian
            curvature += np.einsum('ij,ik->jk', weighted, weighted)
        return curvature

    def equality(self, x):
        self.update(x)
        return np.concatenate([task.compute_error(self.b.configuration) for task in self.equalities])

    def equality_jacobian(self, x):
        self.update(x)
        return np.ascontiguousarray(np.vstack([task.compute_jacobian(self.b.configuration) for task in self.equalities])[:, self.active])

    def orientation_values(self, x):
        self.update(x)
        margins, jacobian = self.bend_domain.values(self.b.configuration)
        return margins, jacobian[:, self.active]

    def orientation_margins(self, x):
        return self.orientation_values(x)[0]

    def orientation_jacobian(self, x):
        return self.orientation_values(x)[1]

    def margins(self, x):
        self.update(x)
        return np.concatenate([(limit.pair_margins(self.b.configuration) if isinstance(limit, MujocoGeomSelfCollisionLimit) else np.minimum(limit.margins(self.b.configuration), limit.detection_distance) if isinstance(limit, SDFObjectCollisionLimit) else limit.margins(self.b.configuration))[selected] for limit, selected in zip(self.limits, self.limit_rows)])

    def margin_jacobian(self, x):
        self.update(x); rows = []
        for limit, selected in zip(self.limits, self.limit_rows):
            rows.append(limit.pair_margin_jacobian(self.b.configuration, selected) if isinstance(limit, MujocoGeomSelfCollisionLimit) else limit.margin_jacobian(self.b.configuration)[selected])
        return np.ascontiguousarray(np.vstack(rows)[:, self.active])

def _solve_macro_arm_configuration(backend, q_seed, descriptors, **options):
    problem = _MacroArmConfigurationProblem(backend, q_seed, descriptors, options)
    constraints = []
    if problem.equalities: constraints.append(dict(type='eq', fun=problem.equality, jac=problem.equality_jacobian))
    if problem.orientation_domains: constraints.append(dict(type='ineq', fun=problem.orientation_margins, jac=problem.orientation_jacobian))
    if problem.limits: constraints.append(dict(type='ineq', fun=lambda x: problem.margins(x) + STAGE1_HARD_COLLISION_NUMERICAL_TOLERANCE_M, jac=problem.margin_jacobian))
    history = []; previous_cost = problem.objective(np.zeros(len(problem.active)))[0]
    def accepted_iteration(x):
        nonlocal previous_cost
        cost = problem.objective(x)[0]
        margins = problem.margins(x) if problem.limits else np.asarray([np.inf])
        equality = problem.equality(x) if problem.equalities else np.zeros(1)
        history.append(dict(decrease=previous_cost-cost, cost=cost, min_margin_m=float(np.min(margins)), equality_error=float(np.max(abs(equality)))))
        previous_cost = cost
        orientation_margin = np.min(problem.orientation_margins(x)) if problem.orientation_domains else np.inf
        if np.min(margins) >= -(STAGE1_HARD_COLLISION_NUMERICAL_TOLERANCE_M + COLLISION_FEASIBILITY_COMPARISON_EPSILON_M) and orientation_margin >= -1e-10 and np.max(abs(equality)) <= 1e-8:
            if problem.material: problem.refresh_material_state()
    zero = np.zeros(len(problem.active))
    objective_scale = max(1.0, problem.objective(zero)[0])
    metric = (problem.objective_curvature(zero) + float(options['damping']) * np.eye(len(zero))) / objective_scale
    transform = np.linalg.solve(np.linalg.cholesky(metric).T, np.eye(len(zero)))
    def original_coordinates(value): return transform @ value
    def transformed_jacobian(value, entry):
        jacobian = entry['jac'](original_coordinates(value))
        nonzero = np.any(jacobian != 0., axis=1)
        transformed = np.zeros((len(jacobian), len(zero)))
        transformed[nonzero] = np.einsum('ij,jk->ik', jacobian[nonzero], transform)
        return transformed
    transformed_constraints = [dict(type=entry['type'], fun=lambda value, entry=entry: entry['fun'](original_coordinates(value)), jac=lambda value, entry=entry: transformed_jacobian(value, entry)) for entry in constraints]
    lower = np.asarray([-np.inf if lo is None else lo for lo, hi in problem.bounds]); upper = np.asarray([np.inf if hi is None else hi for lo, hi in problem.bounds])
    finite_lower, finite_upper = np.isfinite(lower), np.isfinite(upper)
    bound_matrix = np.vstack((transform[finite_lower], -transform[finite_upper])); bound_offset = np.r_[lower[finite_lower], -upper[finite_upper]]
    transformed_constraints.append(dict(type='ineq', fun=lambda value: bound_matrix @ value - bound_offset, jac=lambda value: bound_matrix))
    def normalized_objective(value):
        cost, gradient = problem.objective(original_coordinates(value))
        return cost / objective_scale, np.einsum('i,ij->j', gradient, transform) / objective_scale
    fit = minimize(normalized_objective, zero, jac=True, method='SLSQP', constraints=transformed_constraints, callback=lambda value: accepted_iteration(original_coordinates(value)), options=dict(maxiter=200, ftol=1e-10))
    fit.x = original_coordinates(fit.x)
    q = problem.update(fit.x)
    if not np.all(np.isfinite(q)): raise FloatingPointError('Nonfinite Macro arm configuration')
    bound_projection = float(np.max(np.maximum(np.maximum(problem.lo[problem.active_q] - q[problem.active_q], q[problem.active_q] - problem.hi[problem.active_q]), 0.0)))
    q[problem.active_q] = np.clip(q[problem.active_q], problem.lo[problem.active_q], problem.hi[problem.active_q])
    # Rebase at the exact joint-feasible state so every final query and output uses this same configuration.
    problem.q0 = q.copy(); problem._objective_x = None; fit.x = np.zeros(len(problem.active))
    equality_error = float(np.max(abs(problem.equality(fit.x)))) if problem.equalities else 0.
    margin = float(np.min(problem.margins(fit.x))) if problem.limits else np.inf
    orientation_margin = float(np.min(problem.orientation_margins(fit.x))) if problem.orientation_domains else np.inf
    cost = problem.objective(fit.x)[0]
    owned_q = np.asarray(options['arm_q_indices'], dtype=int)
    out = problem.q_pin.copy(); out[owned_q] = backend.mj_to_pin_q(q, problem.q_pin)[owned_q]
    return MinkIKResult(out, bool(fit.success and equality_error <= 1e-8 and orientation_margin >= -1e-10 and margin >= -(STAGE1_HARD_COLLISION_NUMERICAL_TOLERANCE_M + COLLISION_FEASIBILITY_COMPARISON_EPSILON_M)), cost, int(fit.nfev), int(fit.nit), f'SLSQP arm configuration: {fit.message}; eq={equality_error:.9g}; margin={margin:.9g}; orientation_margin={orientation_margin:.9g}; objective_scale={objective_scale:.9g}; bound_projection_rad={bound_projection:.9g}', history)

class _MacroClearanceMotionTask(MinkTask):
    """Choose a small task-space recovery motion without opposing collision clearance."""

    def __init__(self, tasks, free_v_indices=()):
        super().__init__(cost=1.0, gain=1.0, lm_damping=0.0)
        self.tasks = tuple(tasks)
        self.free_v_indices = np.asarray(free_v_indices, dtype=int)

    def compute_error(self, configuration):
        return np.zeros(1, dtype=float)

    def compute_jacobian(self, configuration):
        return np.zeros((1, configuration.model.nv), dtype=float)

    def compute_qp_objective(self, configuration):
        jacobian = np.vstack([np.asarray(task.cost, dtype=float).reshape(-1, 1) * task.compute_jacobian(configuration) for task in self.tasks])
        jacobian[:, self.free_v_indices] = 0.0
        return Objective(jacobian.T @ jacobian, np.zeros(configuration.model.nv, dtype=float))


OMNIRETARGET_G1_OFFICIAL_TOE_POINT_LOCAL_M = G1_OFFICIAL_TOE_POINT_LOCAL_M
STAGE1_HARD_COLLISION_NUMERICAL_TOLERANCE_M = 1e-5
STAGE1_BODY_OBJECT_OUTPUT_PENETRATION_LIMIT_M = 0.020
BODY_CLEARANCE_CORRECTION_RESPONSE_S = 0.1
G1_BODY_COLLISION_CAPSULES = (
    ("g1:pelvis_contour", "pelvis", "pelvis_contour_link", (0.00043563, -0.01598640, -0.08055752), (0.00043563, 0.01598640, -0.08055752), 0.077871783254),
    ("g1:left_hip_pitch", "l_thigh", "left_hip_pitch_link", (0.00492130, 0.05825628, -0.03732324), (0.00424710, 0.03604524, -0.01131959), 0.060463929956),
    ("g1:left_hip_roll", "l_thigh", "left_hip_roll_link", (0.02847556, -0.00079034, -0.10393123), (0.06234122, 0.00065151, -0.00738816), 0.061653833382),
    ("g1:left_hip_yaw", "l_thigh", "left_hip_yaw_link", (0.00062789, 0.00066949, -0.03521234), (-0.07141510, -0.00767148, -0.18250424), 0.066312842743),
    ("g1:left_knee", "l_shank", "left_knee_link", (0.00882115, -0.01181598, -0.26863808), (0.01389355, 0.00607257, 0.00643214), 0.059243099822),
    ("g1:left_ankle_pitch", "l_shank", "left_ankle_pitch_link", (0.00203477, 0.00023663, -0.00074201), (-0.01149005, 0.00011840, -0.01744881), 0.019438469384),
    ("g1:right_hip_pitch", "r_thigh", "right_hip_pitch_link", (0.00492130, -0.05825628, -0.03732324), (0.00424710, -0.03604524, -0.01131959), 0.060463929956),
    ("g1:right_hip_roll", "r_thigh", "right_hip_roll_link", (0.02847556, 0.00079034, -0.10393123), (0.06234122, -0.00065151, -0.00738816), 0.061653833382),
    ("g1:right_hip_yaw", "r_thigh", "right_hip_yaw_link", (0.00062789, -0.00066949, -0.03521234), (-0.07141510, 0.00767148, -0.18250424), 0.066312842743),
    ("g1:right_knee", "r_shank", "right_knee_link", (0.00882115, 0.01181598, -0.26863808), (0.01389355, -0.00607257, 0.00643214), 0.059243099822),
    ("g1:right_ankle_pitch", "r_shank", "right_ankle_pitch_link", (0.00203477, -0.00023663, -0.00074201), (-0.01149005, -0.00011840, -0.01744881), 0.019438469384),
    ("g1:torso_lower", "torso", "torso_link", (0.00598206, -0.03789531, 0.05978494), (0.00598206, 0.03789531, 0.05978494), 0.082665706056),
    ("g1:torso_middle", "torso", "torso_link", (0.00582875, -0.03654002, 0.14905656), (0.00582875, 0.03654002, 0.14905656), 0.090684469424),
    ("g1:torso_upper", "torso", "torso_link", (0.00236805, -0.04042903, 0.23119581), (0.00236805, 0.04042903, 0.23119581), 0.087240428684),
    ("g1:head", "head", "head_link", (-0.00074347, -0.00014182, 0.35609207), (-0.00074347, -0.00014182, 0.48388250), 0.084998565373),
    ("g1:left_shoulder_pitch", "l_upper_arm", "left_shoulder_pitch_link", (0.0, 0.04, -0.01), (0.0, 0.04, -0.01), 0.039051248380),
    ("g1:left_shoulder_roll", "l_upper_arm", "left_shoulder_roll_link", (-0.004, 0.006, -0.053), (-0.004, 0.006, -0.053), 0.033541019662),
    ("g1:left_shoulder_yaw", "l_upper_arm", "left_shoulder_yaw_link", (0.00779996, -0.00223541, -0.09113125), (0.00779996, -0.00223541, 0.01661476), 0.049224348330),
    ("g1:left_elbow", "l_forearm", "left_elbow_link", (-0.01000000, 0.00270000, -0.00910000), (0.06000000, 0.00270000, -0.00910000), 0.048771756723),
    ("g1:right_shoulder_pitch", "r_upper_arm", "right_shoulder_pitch_link", (0.0, -0.04, -0.01), (0.0, -0.04, -0.01), 0.039051248380),
    ("g1:right_shoulder_roll", "r_upper_arm", "right_shoulder_roll_link", (-0.004, -0.006, -0.053), (-0.004, -0.006, -0.053), 0.033541019662),
    ("g1:right_shoulder_yaw", "r_upper_arm", "right_shoulder_yaw_link", (0.00779996, 0.00223541, -0.09113125), (0.00779996, 0.00223541, 0.01661476), 0.049224348330),
    ("g1:right_elbow", "r_forearm", "right_elbow_link", (-0.01000000, -0.00270000, -0.00910000), (0.06000000, -0.00270000, -0.00910000), 0.048771756723),
)

STAGE1_SELF_COLLISION_BASE_ADJACENT_GROUPS = (
    ("pelvis", "torso"), ("torso", "head"), ("pelvis", "l_thigh"), ("l_thigh", "l_shank"), ("l_shank", "l_foot"), ("pelvis", "r_thigh"), ("r_thigh", "r_shank"), ("r_shank", "r_foot"), ("l_upper_arm", "l_forearm"), ("l_forearm", "l_wrist"), ("l_wrist", "l_hand"), ("r_upper_arm", "r_forearm"), ("r_forearm", "r_wrist"), ("r_wrist", "r_hand"),
)


def stage1_self_collision_adjacent_groups(mode: str) -> tuple[tuple[str, str], ...]:
    if str(mode) != "standard":
        raise ValueError(f"Unsupported Stage1 self-collision mode: {mode!r}")
    return STAGE1_SELF_COLLISION_BASE_ADJACENT_GROUPS


def mujoco_collision_group(model: mujoco.MjModel, geom_id: int) -> str:
    body_id = int(model.geom_bodyid[int(geom_id)])
    body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id) or ""
    mesh_id = int(model.geom_dataid[int(geom_id)]) if int(model.geom_type[int(geom_id)]) == int(mujoco.mjtGeom.mjGEOM_MESH) else -1
    mesh_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, mesh_id) if mesh_id >= 0 else None
    geometry_name = str(mesh_name or body_name).strip().lower()
    ancestor_names = []
    ancestor_id = body_id
    while ancestor_id > 0:
        ancestor_names.append(str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, ancestor_id) or "").strip().lower())
        ancestor_id = int(model.body_parentid[ancestor_id])
    left_side = geometry_name.startswith(("l_", "left_")) or any(name.startswith(("l_", "left_")) for name in ancestor_names)
    right_side = geometry_name.startswith(("r_", "right_")) or any(name.startswith(("r_", "right_")) for name in ancestor_names)
    if "wrist" in geometry_name:
        if not (left_side or right_side):
            raise ValueError(f"Wrist collision geometry has no side: {geometry_name!r}")
        return "l_wrist" if left_side else "r_wrist"
    if "hand_base" in geometry_name or dexterous_finger_identity(geometry_name) is not None:
        if not (left_side or right_side):
            raise ValueError(f"Hand collision geometry has no side: {geometry_name!r}")
        return "l_hand" if left_side else "r_hand"
    raw_group = str(_link_group(geometry_name))
    return {"l_hip": "l_thigh", "r_hip": "r_thigh", "l_knee": "l_shank", "r_knee": "r_shank", "l_shoulder": "l_upper_arm", "r_shoulder": "r_upper_arm", "l_elbow": "l_forearm", "r_elbow": "r_forearm"}.get(raw_group, raw_group)
BODY_OBJECT_SURFACE_SAMPLE_SPACING_M = 0.00125
BODY_OBJECT_SURFACE_SAMPLES_PER_CONVEX = 64
BODY_OBJECT_CLEARANCE_PRIORITY = 1.0
BODY_OBJECT_EXACT_SOFT_DISTANCE_SCALE_M = 1.0e-4
BODY_OBJECT_EXACT_SOFT_PENETRATION_TOLERANCE_M = 0.0
BODY_OBJECT_EXACT_SOFT_TRANSITION_M = 1.0e-4
HUMOTO_MACRO_SDF_QUERY_WORKERS = 8


def _wrap_to_pi(angle: float) -> float:
    return float(np.arctan2(np.sin(float(angle)), np.cos(float(angle))))


def _yaw_from_rotation(rotation: np.ndarray) -> float:
    matrix = np.asarray(rotation, dtype=float).reshape(3, 3)
    return float(np.arctan2(matrix[1, 0], matrix[0, 0]))


def _project_so3(R: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(np.asarray(R, dtype=float))
    out = U @ Vt
    if np.linalg.det(out) < 0.0:
        U[:, -1] *= -1.0
        out = U @ Vt
    return out


def _leg_bend_direction_and_observability(hip: np.ndarray, knee: np.ndarray, foot: np.ndarray) -> tuple[np.ndarray, float]:
    upper = np.asarray(knee, dtype=float).reshape(3) - np.asarray(hip, dtype=float).reshape(3)
    lower = np.asarray(foot, dtype=float).reshape(3) - np.asarray(knee, dtype=float).reshape(3)
    chord = np.asarray(foot, dtype=float).reshape(3) - np.asarray(hip, dtype=float).reshape(3)
    upper_norm, lower_norm, chord_norm = float(np.linalg.norm(upper)), float(np.linalg.norm(lower)), float(np.linalg.norm(chord))
    if min(upper_norm, lower_norm, chord_norm) <= 1e-9:
        return np.zeros((3,), dtype=float), 0.0
    chord_direction = chord / chord_norm
    radial = upper - float(np.dot(upper, chord_direction)) * chord_direction
    radial_norm = float(np.linalg.norm(radial))
    observability = float(np.clip(np.linalg.norm(np.cross(upper, lower)) / (upper_norm * lower_norm), 0.0, 1.0))
    return (np.zeros((3,), dtype=float), 0.0) if radial_norm <= 1e-9 else (radial / radial_norm, observability)


def _select_wrist_position_target(targets: dict, side: str) -> np.ndarray:
    side_key = str(side).strip().lower()
    if side_key not in {"l", "r"}:
        raise ValueError(f"Unsupported wrist side {side!r}")
    mode_key = f"{side_key}_position_track_mode"
    alpha_key = f"{side_key}_position_track_alpha"
    if mode_key not in targets or alpha_key not in targets:
        raise ValueError(f"Macro requires {mode_key} and {alpha_key}")
    mode = str(np.asarray(targets[mode_key], dtype=object).reshape(-1)[0]).strip().lower()
    if mode not in {"true", "scaled"}:
        raise ValueError(f"{mode_key} must be 'true' or 'scaled', got {mode!r}")
    alpha = float(np.asarray(targets[alpha_key], dtype=float).reshape(-1)[0])
    if not np.isfinite(alpha) or alpha < 0.0 or alpha > 1.0:
        raise ValueError(f"{alpha_key} must be finite and within [0, 1], got {alpha!r}")
    true_pose = np.asarray(targets.get(f"{side_key}_wrist_ref", None), dtype=float)
    if true_pose.shape != (4, 4) or not np.all(np.isfinite(true_pose)):
        raise ValueError(f"Macro requires a finite {side_key}_wrist_ref pose")
    if alpha >= 1.0 - 1e-9:
        return true_pose.copy()
    scaled_pose = np.asarray(targets.get(f"{side_key}_wrist_scaled_ref", None), dtype=float)
    if scaled_pose.shape != (4, 4) or not np.all(np.isfinite(scaled_pose)):
        raise ValueError(f"{mode_key}={mode!r} with alpha={alpha:.6f} requires a finite {side_key}_wrist_scaled_ref pose")
    if alpha <= 1e-9:
        return scaled_pose.copy()
    relative_rotation = SciRot.from_matrix(_project_so3(scaled_pose[:3, :3]).T @ _project_so3(true_pose[:3, :3]))
    blended_pose = np.eye(4, dtype=float)
    blended_pose[:3, :3] = _project_so3(scaled_pose[:3, :3]) @ SciRot.from_rotvec(alpha * relative_rotation.as_rotvec()).as_matrix()
    blended_pose[:3, 3] = (1.0 - alpha) * scaled_pose[:3, 3] + alpha * true_pose[:3, 3]
    return blended_pose


def _transport_root_rotation(
    previous_pelvis_target_R: np.ndarray,
    current_pelvis_target_R: np.ndarray,
    previous_root_R: np.ndarray,
) -> np.ndarray:
    """Advance the solved root by the dataset pelvis rotation increment."""
    previous_target = _project_so3(previous_pelvis_target_R)
    current_target = _project_so3(current_pelvis_target_R)
    previous_root = _project_so3(previous_root_R)
    previous_correction = previous_target.T @ previous_root
    return _project_so3(current_target @ previous_correction)


def _transport_root_translation(previous_pelvis_target: np.ndarray, current_pelvis_target: np.ndarray, previous_root: np.ndarray) -> np.ndarray:
    """Advance the solved root by the dataset pelvis translation increment."""
    return np.asarray(previous_root, dtype=float).reshape(3) + np.asarray(current_pelvis_target, dtype=float).reshape(3) - np.asarray(previous_pelvis_target, dtype=float).reshape(3)


def _zxy_angles(rotation: np.ndarray) -> np.ndarray:
    """Extract the nonsingular G1 waist angles from Rz(yaw) Rx(roll) Ry(pitch)."""
    R = _project_so3(np.asarray(rotation, dtype=float).reshape(3, 3))
    roll = float(np.arcsin(np.clip(R[2, 1], -1.0, 1.0)))
    if abs(float(np.cos(roll))) <= 1e-8:
        raise ValueError("G1 waist correction reached the singular Z-X-Y roll configuration")
    return np.asarray([np.arctan2(-R[0, 1], R[1, 1]), roll, np.arctan2(-R[2, 0], R[2, 2])], dtype=float)


def _transport_torso_waist_correction(current_target_rotation: np.ndarray, previous_target_rotation: np.ndarray, previous_waist: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Transport the previous reachable torso correction to the current target in SO(3)."""
    previous_actual_rotation = SciRot.from_euler("ZXY", np.asarray(previous_waist, dtype=float).reshape(3)).as_matrix()
    correction = _project_so3(np.asarray(previous_target_rotation, dtype=float).reshape(3, 3)).T @ previous_actual_rotation
    transported_rotation = _project_so3(np.asarray(current_target_rotation, dtype=float).reshape(3, 3)) @ correction
    return np.clip(_zxy_angles(transported_rotation), np.asarray(lower, dtype=float).reshape(3), np.asarray(upper, dtype=float).reshape(3))


def _equality_projection_active_pin_velocity_indices(mj_v_to_pin_v: np.ndarray, constraints) -> np.ndarray:
    mapping = np.asarray(mj_v_to_pin_v, dtype=int).reshape(-1)
    constraint_tuple = tuple(constraints)
    if not constraint_tuple:
        raise ValueError("Equality projection requires at least one constraint")
    declared_indices = tuple(getattr(constraint, "configuration_velocity_indices", None) for constraint in constraint_tuple)
    if any(indices is None for indices in declared_indices):
        raise ValueError("Equality projection constraints must declare their kinematic velocity indices")
    mj_indices = tuple(np.asarray(indices, dtype=int).reshape(-1) for indices in declared_indices)
    if any(indices.size == 0 for indices in mj_indices):
        raise ValueError("Equality projection constraints must depend on at least one velocity")
    active_mj_v = np.unique(np.concatenate(mj_indices))
    if np.any((active_mj_v < 0) | (active_mj_v >= mapping.size)):
        raise IndexError("Equality projection constraint contains an invalid MuJoCo velocity index")
    active_pin_v = mapping[active_mj_v]
    if np.any(active_pin_v < 0):
        raise ValueError("Equality projection constraint velocity is not mapped to Pinocchio")
    return np.unique(active_pin_v)


def _pitch_from_R(R: np.ndarray) -> float:
    # Z-up, intrinsic XYZ; pitch about Y
    return float(np.arctan2(-R[2, 0], np.sqrt(max(1e-12, R[0,0]*R[0,0] + R[1,0]*R[1,0]))))


def _foot_detail_ownership_scale(pelvis_ground_geometry_w: float, lift_alpha: float) -> float:
    return float(1.0 - np.clip(pelvis_ground_geometry_w, 0.0, 1.0) * (1.0 - np.clip(lift_alpha, 0.0, 1.0)))


def _require_support_aware_foot_optimization(targets: dict) -> None:
    contract = str(targets.get("foot_optimization_contract", "")).strip().lower()
    if contract != "support_aware":
        raise ValueError(f"foot_optimization_contract must be 'support_aware', got {contract!r}")


def _hard_foot_xy_lock_requested(targets: dict, side: str) -> bool:
    return bool(foot_xy_lock_requested(targets, side))


def _rpy_to_matrix(rpy: np.ndarray) -> np.ndarray:
    rr, rp, ry = np.asarray(rpy, dtype=float).reshape(3)
    cr, sr = np.cos(rr), np.sin(rr)
    cp, sp = np.cos(rp), np.sin(rp)
    cy, sy = np.cos(ry), np.sin(ry)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=float)
    Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=float)
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    return Rz @ Ry @ Rx


def _origin_transform(origin_tag) -> np.ndarray:
    T = np.eye(4, dtype=float)
    if origin_tag is None:
        return T
    xyz = origin_tag.get("xyz", "").split()
    if len(xyz) == 3:
        T[:3, 3] = np.asarray([float(v) for v in xyz], dtype=float)
    rpy = origin_tag.get("rpy", "").split()
    if len(rpy) == 3:
        T[:3, :3] = _rpy_to_matrix(np.asarray([float(v) for v in rpy], dtype=float))
    return T


def _build_canonical_hand_frame(p_hand, p_index, p_middle, p_pinky, side=None, p_thumb=None, p_ring=None):
    p_h = np.asarray(p_hand, dtype=float).reshape(3)
    p_i = np.asarray(p_index, dtype=float).reshape(3)
    p_m = np.asarray(p_middle, dtype=float).reshape(3)
    p_p = np.asarray(p_pinky, dtype=float).reshape(3)
    knuckles = [p_i, p_m, p_p]
    if p_ring is not None:
        knuckles.append(np.asarray(p_ring, dtype=float).reshape(3))

    d_fwd = np.mean(np.stack(knuckles, axis=0), axis=0) - p_h
    n_fwd = float(np.linalg.norm(d_fwd))
    if n_fwd < 1e-9:
        return None
    d_fwd /= n_fwd

    d_lat = p_i - p_p
    if p_thumb is not None:
        thumb_vec = np.asarray(p_thumb, dtype=float).reshape(3) - p_h
        if float(np.dot(thumb_vec, d_lat)) < 0.0:
            d_lat = -d_lat
    if side is not None and str(side).lower().startswith("r"):
        d_lat = -d_lat
    d_lat = d_lat - float(np.dot(d_lat, d_fwd)) * d_fwd
    n_lat = float(np.linalg.norm(d_lat))
    if n_lat < 1e-9:
        return None
    d_lat /= n_lat

    d_normal = np.cross(d_fwd, d_lat)
    d_normal /= max(float(np.linalg.norm(d_normal)), 1e-9)
    return d_fwd, d_lat, d_normal


class BodyRetargeter:
    """Direct-data Stage-1 whole-body solver.

    Stage1 tracks pelvis, torso, feet, knees, wrist position, and all three hand
    orientation axes while keeping finger joints locked. For LAFAN1 it solves
    only the Macro configuration and retains the mode-aware full collision
    geometry consumed later by the dedicated Final clearance stage.
    """

    def __init__(self, urdf_path: str,
                 knee_flex_weight: float = 420.0,
                 toe_down_thr_deg: float = 12.0,
                 use_omomo_material_sdf: bool = False,
                 use_body_object_surface_mesh: bool = False,
                 include_macro_arm_wrist_clearance: bool = False,
                 include_full_ground_collision: bool = False):
        self.use_omomo_material_sdf = bool(use_omomo_material_sdf)
        self.use_body_object_surface_mesh = bool(use_body_object_surface_mesh or self.use_omomo_material_sdf)
        self.include_macro_arm_wrist_clearance = bool(include_macro_arm_wrist_clearance)
        self.include_full_ground_collision = bool(include_full_ground_collision or include_macro_arm_wrist_clearance)
        self.urdf_path = str(Path(urdf_path).resolve())
        self.model = pin.buildModelFromUrdf(urdf_path, pin.JointModelFreeFlyer())
        self.data = self.model.createData()
        self.semantics = load_robot_semantics(urdf_path, model=self.model)
        self.foot_geometries = infer_robot_foot_geometries(
            urdf_path,
            model=self.model,
            semantics=self.semantics,
        )

        self.q_lower = self.model.lowerPositionLimit.copy()
        self.q_upper = self.model.upperPositionLimit.copy()
        self.q_lower[:7] = -np.inf
        self.q_upper[:7] = np.inf
        self.q_to_v = np.full((self.model.nq,), -1, dtype=int)
        self.v_to_q = np.full((self.model.nv,), -1, dtype=int)
        for jid in range(self.model.njoints):
            joint = self.model.joints[jid]
            for local_i in range(min(int(joint.nq), int(joint.nv))):
                q_idx = int(joint.idx_q + local_i)
                v_idx = int(joint.idx_v + local_i)
                if 0 <= q_idx < self.model.nq and 0 <= v_idx < self.model.nv:
                    self.q_to_v[q_idx] = v_idx
                    self.v_to_q[v_idx] = q_idx
        self.stage12_ik = MujocoMinkStage12Solver(self.model, urdf_path)
        self._finger_mimic_couplings = self._build_finger_mimic_couplings()
        self.mimic_feasible_lower, self.mimic_feasible_upper = mimic_feasible_position_bounds(self.q_lower, self.q_upper, self._finger_mimic_couplings)
        mimic_targets = {int(target_q) for _, target_q, _, _ in self._finger_mimic_couplings}
        self._finger_mimic_root_sources = tuple(sorted({int(source_q) for source_q, _, _, _ in self._finger_mimic_couplings if int(source_q) not in mimic_targets}))
        self.collision_primitives = tuple(self._build_collision_primitives(urdf_path))
        macro_ground_excluded_groups = {"l_hand", "r_hand"} if self.include_macro_arm_wrist_clearance else self._stage1_non_body_collision_groups()
        self.stage1_collision_primitives = tuple(primitive for primitive in self.collision_primitives if str(primitive.group) not in macro_ground_excluded_groups)
        self.stage1_ground_collision_primitives = tuple(primitive for primitive in self.collision_primitives if str(primitive.group) not in macro_ground_excluded_groups)
        self.stage1_self_collision_primitives = self.stage1_collision_primitives
        self.stage1_self_collision_limit = self._build_stage1_self_collision_limit(self.stage1_self_collision_primitives, all_mujoco_contacts=self.include_macro_arm_wrist_clearance)
        self.stage1_exact_self_collision_limit = self._build_exact_body_self_collision_limit(self.stage1_self_collision_limit)
        self.stage1_ground_collision_limit = self._build_stage1_ground_collision_limit()
        self.stage1_arm_collision_groups = frozenset(self._stage1_non_body_collision_groups() - {"l_hand", "r_hand"})
        arm_primitives = tuple(primitive for primitive in self.collision_primitives if primitive.group in self.stage1_arm_collision_groups)
        non_hand_primitives = tuple(primitive for primitive in self.collision_primitives if primitive.group not in {"l_hand", "r_hand"})
        self.stage1_arm_self_collision_limit = self._build_stage1_self_collision_limit(non_hand_primitives, moving_groups=self.stage1_arm_collision_groups)
        self.stage1_arm_ground_collision_limit = PrimitiveGroundCollisionLimit(self.stage12_ik.model, arm_primitives, detection_distance=0.035, gain=0.85, max_recovery_step=0.0) if arm_primitives else None
        self.stage1_object_collision_limit = self._build_stage1_object_collision_limit()
        self.stage1_arm_object_collision_limit = self._new_stage1_object_collision_limit(arm_primitives) if self.use_omomo_material_sdf else None
        if self.stage1_arm_object_collision_limit is not None:
            self.stage1_arm_object_collision_limit._object_cache = self.stage1_object_collision_limit._object_cache
        self.stage1_exact_object_collision_limit = self._build_stage1_exact_object_collision_limit()
        self.stage1_body_object_boundary = self._build_stage1_exact_object_collision_limit(body_only=True)
        self._stage1_object_contact_groups: tuple[str, ...] = ()


        self.sole_center_local = {
            side: np.asarray(geom.sole_center, dtype=float).copy()
            for side, geom in self.foot_geometries.items()
        }
        self.toe_off = {
            side: np.asarray(geom.toe, dtype=float).copy()
            for side, geom in self.foot_geometries.items()
        }
        self.heel_off = {
            side: np.asarray(geom.heel, dtype=float).copy()
            for side, geom in self.foot_geometries.items()
        }
        self.sole_corners_local = {
            side: [np.asarray(c, dtype=float).copy() for c in geom.sole_corners]
            for side, geom in self.foot_geometries.items()
        }
        self.toe_down_thr = float(np.deg2rad(toe_down_thr_deg))
        self.knee_flex_weight = float(knee_flex_weight)
        self.stage1_wrist_position_weight = 240000.0

        def fid_sem(key: str) -> int:
            return self.model.getFrameId(self.semantics.require_frame(key))

        def fid_sem_optional(key: str):
            name = self.semantics.optional_frame(key)
            if name is None:
                return None
            fid_ = self.model.getFrameId(name)
            return None if fid_ == self.model.nframes else fid_

        self.ids = {
            'pelvis': fid_sem('pelvis'),
            'torso': fid_sem('torso'),
            'l_foot': fid_sem('l_foot'),
            'r_foot': fid_sem('r_foot'),
            'l_shoulder': fid_sem('l_shoulder'),
            'r_shoulder': fid_sem('r_shoulder'),
            'l_elbow': fid_sem('l_elbow'),
            'r_elbow': fid_sem('r_elbow'),
            'l_hand': fid_sem('l_hand'),
            'r_hand': fid_sem('r_hand'),
        }

        # Additional frames for collision geometry (hip/knee for thigh capsules,
        # wrist for forearm midpoints).
        self.ids['l_hip'] = fid_sem_optional('l_hip')
        self.ids['r_hip'] = fid_sem_optional('r_hip')
        self.ids['l_knee'] = fid_sem_optional('l_knee')
        self.ids['r_knee'] = fid_sem_optional('r_knee')
        self.ids['l_wrist'] = fid_sem_optional('l_wrist')
        self.ids['r_wrist'] = fid_sem_optional('r_wrist')

        self.ids['l_thumb_base'] = fid_sem_optional('l_thumb_base')
        self.ids['r_thumb_base'] = fid_sem_optional('r_thumb_base')
        self.ids['l_index_knuckle'] = fid_sem_optional('l_index_knuckle')
        self.ids['r_index_knuckle'] = fid_sem_optional('r_index_knuckle')
        self.ids['l_middle_knuckle'] = fid_sem_optional('l_middle_knuckle')
        self.ids['r_middle_knuckle'] = fid_sem_optional('r_middle_knuckle')
        self.ids['l_ring_knuckle'] = fid_sem_optional('l_ring_knuckle')
        self.ids['r_ring_knuckle'] = fid_sem_optional('r_ring_knuckle')
        self.ids['l_pinky_knuckle'] = fid_sem_optional('l_pinky_knuckle')
        self.ids['r_pinky_knuckle'] = fid_sem_optional('r_pinky_knuckle')
        self.stage1_support_plane_limits = {}
        for side_key in ('l', 'r'):
            support_primitives = []
            for corner_index, corner_local in enumerate(self.sole_corners_local[side_key]):
                body_id, body_local = self.stage12_ik._body_local_point(self.ids[f'{side_key}_foot'], np.asarray(corner_local, dtype=float))
                support_primitives.append(PrimitiveCollisionShape(f'{side_key}_sole_corner_{corner_index}', f'{side_key}_foot_support', int(body_id), np.asarray(body_local, dtype=float).copy(), np.asarray(body_local, dtype=float).copy(), 0.0))
            support_limit = PrimitiveGroundCollisionLimit(self.stage12_ik.model, tuple(support_primitives), detection_distance=0.035, gain=0.85, max_recovery_step=0.035, project_shared_free_root=False, margin_specific_backtracking=True)
            support_limit.allow_initial_infeasibility = True
            self.stage1_support_plane_limits[side_key] = support_limit
        q_neutral = pin.neutral(self.model)
        pin.forwardKinematics(self.model, self.data, q_neutral)
        pin.updateFramePlacements(self.model, self.data)
        self.qidx = {}
        for joint_key, key in [
            ('waist_yaw', 'waist_yaw'),
            ('waist_roll', 'waist_roll'),
            ('waist_pitch', 'waist_pitch'),
            ('l_hip_pitch', 'l_hip_pitch'),
            ('r_hip_pitch', 'r_hip_pitch'),
            ('l_hip_roll', 'l_hip_roll'),
            ('r_hip_roll', 'r_hip_roll'),
            ('l_hip_yaw', 'l_hip_yaw'),
            ('r_hip_yaw', 'r_hip_yaw'),
            ('l_ankle_pitch', 'l_ankle_pitch'),
            ('r_ankle_pitch', 'r_ankle_pitch'),
            ('l_ankle_roll', 'l_ankle_roll'),
            ('r_ankle_roll', 'r_ankle_roll'),
            ('l_knee', 'l_knee'),
            ('r_knee', 'r_knee'),
        ]:
            jname = self.semantics.optional_joint(joint_key)
            if jname is None:
                continue
            jid = self.model.getJointId(jname)
            if jid != 0:
                self.qidx[key] = self.model.joints[jid].idx_q
        self.waist_q_keys = [key for key in ('waist_yaw', 'waist_roll', 'waist_pitch') if key in self.qidx]

        def _joint_group_q_indices(group_key: str) -> list[int]:
            q_indices: list[int] = []
            for joint_name in self.semantics.optional_joint_group(group_key):
                if not self.model.existJointName(joint_name):
                    continue
                jid = self.model.getJointId(joint_name)
                if jid == 0:
                    continue
                joint = self.model.joints[jid]
                for dof_idx in range(joint.nq):
                    q_indices.append(int(joint.idx_q + dof_idx))
            return sorted(set(q_indices))

        self.arm_group_q_indices = {
            "l_shoulder": _joint_group_q_indices("l_arm_shoulder"),
            "l_elbow": _joint_group_q_indices("l_arm_elbow"),
            "l_wrist": _joint_group_q_indices("l_arm_wrist"),
            "r_shoulder": _joint_group_q_indices("r_arm_shoulder"),
            "r_elbow": _joint_group_q_indices("r_arm_elbow"),
            "r_wrist": _joint_group_q_indices("r_arm_wrist"),
        }

        def _fallback_arm_group_q_indices(side_prefix: str) -> dict[str, list[int]]:
            out = {"shoulder": [], "elbow": [], "wrist": []}
            finger_keywords = ['thumb', 'index', 'middle', 'ring', 'pinky', 'little']
            side_tokens = (('left', 'l_') if side_prefix == 'l' else ('right', 'r_'))
            for jid in range(1, self.model.njoints):
                jname = self.model.names[jid].lower()
                if any(fk in jname for fk in finger_keywords):
                    continue
                if not (side_tokens[0] in jname or jname.startswith(side_tokens[1])):
                    continue
                if any(token in jname for token in ('wrist', 'hand')):
                    bucket = 'wrist'
                elif any(token in jname for token in ('elbow', 'forearm', 'lower_arm')):
                    bucket = 'elbow'
                elif any(token in jname for token in ('shoulder', 'upper_arm')):
                    bucket = 'shoulder'
                else:
                    continue
                joint = self.model.joints[jid]
                for dof_idx in range(joint.nq):
                    out[bucket].append(int(joint.idx_q + dof_idx))
            for bucket, values in out.items():
                out[bucket] = sorted(set(values))
            return out

        for side_prefix in ('l', 'r'):
            fallback = _fallback_arm_group_q_indices(side_prefix)
            for bucket in ('shoulder', 'elbow', 'wrist'):
                key = f"{side_prefix}_{bucket}"
                if not self.arm_group_q_indices[key]:
                    self.arm_group_q_indices[key] = list(fallback[bucket])

        self.arm_q_indices_l = sorted(
            set(
                self.arm_group_q_indices["l_shoulder"]
                + self.arm_group_q_indices["l_elbow"]
                + self.arm_group_q_indices["l_wrist"]
            )
        )
        self.arm_q_indices_r = sorted(
            set(
                self.arm_group_q_indices["r_shoulder"]
                + self.arm_group_q_indices["r_elbow"]
                + self.arm_group_q_indices["r_wrist"]
            )
        )
        self.shoulder_q_indices_l = list(self.arm_group_q_indices["l_shoulder"])
        self.shoulder_q_indices_r = list(self.arm_group_q_indices["r_shoulder"])
        self.elbow_q_indices_l = list(self.arm_group_q_indices["l_elbow"])
        self.elbow_q_indices_r = list(self.arm_group_q_indices["r_elbow"])
        self.wrist_q_indices_l = list(self.arm_group_q_indices["l_wrist"])
        self.wrist_q_indices_r = list(self.arm_group_q_indices["r_wrist"])
        self.arm_comfort_lower, self.arm_comfort_upper = self.q_lower.copy(), self.q_upper.copy()
        neutral = pin.neutral(self.model)
        for side in ("l", "r"):
            angular = pin.computeFrameJacobian(self.model, self.data, neutral, self.ids[f"{side}_hand"], pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)[3:]
            for group in ("shoulder", "wrist"):
                indices = self.arm_group_q_indices[f"{side}_{group}"]
                if len(indices) != 3: raise ValueError("Arm orientation comfort requires a semantic three-axis joint group")
                first, middle, last = angular[:, self._qidx_to_vidx(indices)].T
                determinant = float(first @ np.cross(middle, last))
                derivative = float(first @ np.cross(middle, np.cross(middle, last)))
                if abs(determinant) <= 1e-9: raise ValueError("Neutral arm orientation must be nonsingular")
                upper = neutral[indices[1]] + np.mod(np.arctan2(-determinant, derivative), np.pi)
                self.arm_comfort_lower[indices[1]] = max(self.arm_comfort_lower[indices[1]], upper-np.pi)
                self.arm_comfort_upper[indices[1]] = min(self.arm_comfort_upper[indices[1]], upper)
        self.leg_q_indices_l = []
        self.leg_q_indices_r = []
        self.leg_twist_q_indices = []
        self.last_debug = {}
        for jid in range(1, self.model.njoints):
            jname = self.model.names[jid].lower()
            j = self.model.joints[jid]
            for k in range(j.nq):
                if any(lk in jname for lk in ['left_hip', 'left_knee', 'left_ankle']):
                    q_idx = j.idx_q + k
                    self.leg_q_indices_l.append(q_idx)
                    if any(tk in jname for tk in ['left_hip_yaw', 'left_hip_roll', 'left_ankle_roll']):
                        self.leg_twist_q_indices.append(q_idx)
                elif any(lk in jname for lk in ['right_hip', 'right_knee', 'right_ankle']):
                    q_idx = j.idx_q + k
                    self.leg_q_indices_r.append(q_idx)
                    if any(tk in jname for tk in ['right_hip_yaw', 'right_hip_roll', 'right_ankle_roll']):
                        self.leg_twist_q_indices.append(q_idx)
        self._prev_pelvis_target = None
        self._prev_elbow_targets = None
        self._prev_pelvis_ground_episode_w = 0.0
        self._ground_root_release_active = False
        self.reset_foot_xy_lock_state()
        self.arm_configuration_bend_axes = {side: self._arm_configuration_bend_axis(side) for side in ("l", "r")}
        pin.framesForwardKinematics(self.model, self.data, pin.neutral(self.model))
        self.arm_bend_domain = ArmBendDomainLimit(tuple((tuple(self.stage12_ik._body_local_point(self.ids[f'{side}_{part}'], None) for part in ('shoulder', 'elbow', 'wrist')), SciRot.from_quat(np.asarray(self.stage12_ik._frame_spec(self.ids[f'{side}_elbow'])[4])[[1, 2, 3, 0]]).as_matrix() @ self.arm_configuration_bend_axes[side]) for side in ('l', 'r')))

    def reset_foot_xy_lock_state(self) -> None:
        self._pelvis_ground_friction_active = False
        self._prev_foot_lift_alpha = {"l": None, "r": None}
        self._foot_xy_lock_bootstrapped = False
        self._foot_xy_lock_next_episode_id = {"l": 0, "r": 0}
        self._foot_target_correction_xy = {
            "l": np.zeros((2,), dtype=float),
            "r": np.zeros((2,), dtype=float),
        }
        self._foot_target_correction_active = {
            "l": False,
            "r": False,
        }
        self._foot_xy_lock_state = {
            side: {
                "active": False,
                "episode_id": -1,
                "point_mode": None,
                "anchor_points_world": None,
                "yaw_anchor_world": None,
                "yaw_anchor_target_pose": None,
                "anchor_target_pose": None,
                "anchor_target_point_world": None,
                "target_correction_xy": None,
            }
            for side in ("l", "r")
        }

    def _foot_xy_lock_local_offsets(
        self,
        side: str,
        point_mode: str,
    ) -> tuple[np.ndarray, ...]:
        side_key = str(side).lower()
        if side_key not in {"l", "r"}:
            raise ValueError(f"Unsupported stationary-foot side: {side!r}")
        if point_mode not in {"sole", "toe", "official_toe"}:
            raise ValueError(f"Unsupported stationary-foot point mode: {point_mode!r}")
        if point_mode == "official_toe":
            return (np.asarray(OMNIRETARGET_G1_OFFICIAL_TOE_POINT_LOCAL_M, dtype=float).copy(),)
        return (np.asarray(self.sole_center_local[side_key], dtype=float).copy(),)

    def _foot_xy_lock_target_pose(
        self,
        foot_pose: np.ndarray,
        contact_pose: np.ndarray,
    ) -> np.ndarray:
        target_pose = self._flat_foot_contact_ref(
            np.asarray(contact_pose, dtype=float),
            heading_fallback_R=np.asarray(foot_pose, dtype=float)[:3, :3],
        )
        target_pose[:3, 3] = np.asarray(contact_pose, dtype=float)[:3, 3]
        return target_pose

    def _foot_xy_lock_target_correction_xy(self, side: str, q_anchor: np.ndarray, point_mode: str, target_pose: np.ndarray, target_point_world: np.ndarray | None) -> np.ndarray:
        side_key = str(side).lower()
        q_eval = np.asarray(q_anchor, dtype=float).copy()
        reference_local = self._foot_xy_lock_local_offsets(side_key, point_mode)[0]
        actual_reference = self.stage12_ik.frame_points_world(q_eval, self.ids[f"{side_key}_foot"], (reference_local,))[0]
        target_pose_arr = np.asarray(target_pose, dtype=float).reshape(4, 4)
        target_reference = np.asarray(target_pose_arr[:3, 3], dtype=float) + np.asarray(target_pose_arr[:3, :3], dtype=float) @ (reference_local - np.asarray(self.sole_center_local[side_key], dtype=float))
        independent_target_point = None if target_point_world is None else np.asarray(target_point_world, dtype=float).reshape(3)
        if independent_target_point is not None and not np.all(np.isfinite(independent_target_point)):
            raise ValueError("Stationary-foot hard contact target must be finite")
        return np.asarray(actual_reference[:2], dtype=float) - np.asarray(independent_target_point[:2] if independent_target_point is not None else target_reference[:2], dtype=float)

    def _acquire_foot_xy_lock(
        self,
        side: str,
        q_anchor: np.ndarray,
        point_mode: str,
        target_pose: np.ndarray,
        target_point_world: np.ndarray | None = None,
    ) -> None:
        side_key = str(side).lower()
        q_eval = np.asarray(q_anchor, dtype=float).copy()
        anchor_points = self.stage12_ik.frame_points_world(
            q_eval,
            self.ids[f"{side_key}_foot"],
            self._foot_xy_lock_local_offsets(side_key, point_mode),
        )
        target_pose_arr = np.asarray(target_pose, dtype=float).reshape(4, 4)
        episode_id = int(self._foot_xy_lock_next_episode_id[side_key])
        self._foot_xy_lock_next_episode_id[side_key] = episode_id + 1
        independent_target_point = None if target_point_world is None else np.asarray(target_point_world, dtype=float).reshape(3)
        target_correction_xy = self._foot_xy_lock_target_correction_xy(side_key, q_eval, point_mode, target_pose_arr, independent_target_point)
        yaw_anchor_world = self.stage12_ik.frame_yaw_world(q_eval, self.ids[f"{side_key}_foot"]) if point_mode == "sole" else None
        self._foot_xy_lock_state[side_key] = {
            "active": True,
            "episode_id": episode_id,
            "point_mode": str(point_mode),
            "anchor_points_world": np.asarray(
                anchor_points,
                dtype=float,
            ).copy(),
            "yaw_anchor_world": None if yaw_anchor_world is None else float(yaw_anchor_world),
            "yaw_anchor_target_pose": target_pose_arr.copy() if point_mode == "sole" else None,
            "anchor_target_pose": target_pose_arr.copy(),
            "anchor_target_point_world": None if independent_target_point is None else independent_target_point.copy(),
            "target_correction_xy": target_correction_xy,
        }

    def _set_foot_xy_lock_constraint_mode(self, side: str, point_mode: str, q_anchor: np.ndarray, target_pose: np.ndarray) -> None:
        side_key = str(side).lower()
        if side_key not in {"l", "r"}:
            raise ValueError(f"Unsupported stationary-foot side: {side!r}")
        if point_mode not in {"sole", "toe", "official_toe"}:
            raise ValueError(f"Unsupported stationary-foot point mode: {point_mode!r}")
        if not bool(self._foot_xy_lock_state[side_key]["active"]):
            raise RuntimeError(f"Cannot change an inactive stationary-foot lock: side={side_key}")
        state = self._foot_xy_lock_state[side_key]
        if str(state["point_mode"]) == point_mode:
            return
        state["point_mode"] = str(point_mode)
        if point_mode == "sole":
            q_eval = np.asarray(q_anchor, dtype=float).copy()
            target_pose_arr = np.asarray(target_pose, dtype=float).reshape(4, 4)
            state["yaw_anchor_world"] = float(self.stage12_ik.frame_yaw_world(q_eval, self.ids[f"{side_key}_foot"]))
            state["yaw_anchor_target_pose"] = target_pose_arr.copy()
        else:
            state["yaw_anchor_world"] = None
            state["yaw_anchor_target_pose"] = None

    def _release_foot_xy_lock(self, side: str) -> None:
        side_key = str(side).lower()
        self._foot_xy_lock_state[side_key] = {
            "active": False,
            "episode_id": -1,
            "point_mode": None,
            "anchor_points_world": None,
            "yaw_anchor_world": None,
            "yaw_anchor_target_pose": None,
            "anchor_target_pose": None,
            "anchor_target_point_world": None,
            "target_correction_xy": None,
        }


    @staticmethod
    def _stage1_non_body_collision_groups() -> set[str]:
        return {"l_upper_arm", "l_forearm", "l_wrist", "l_hand", "r_upper_arm", "r_forearm", "r_wrist", "r_hand"}

    def _build_finger_mimic_couplings(self) -> tuple[tuple[int, int, float, float], ...]:
        finger_joint_names = set(self.semantics.require_joint_group("fingers"))
        pin_couplings = []
        for target_name, source_name, multiplier, offset in load_inspire_mimic_rules(self.urdf_path):
            if target_name not in finger_joint_names:
                continue
            if source_name not in finger_joint_names:
                raise ValueError(f"Finger mimic joint {target_name!r} references a joint outside the semantic finger group: {source_name!r}")
            source_joint = self.model.joints[self.model.getJointId(source_name)]
            target_joint = self.model.joints[self.model.getJointId(target_name)]
            if int(source_joint.nq) != 1 or int(source_joint.nv) != 1 or int(target_joint.nq) != 1 or int(target_joint.nv) != 1:
                raise ValueError(f"Finger mimic coupling must connect scalar joints: {source_name!r} -> {target_name!r}")
            pin_couplings.append((int(source_joint.idx_q), int(target_joint.idx_q), multiplier, offset))
        ordered = ordered_mimic_couplings(self.model.nq, pin_couplings)
        for source_q, target_q, _, _ in ordered:
            source_v, target_v = int(self.q_to_v[source_q]), int(self.q_to_v[target_q])
            if source_v < 0 or target_v < 0:
                raise RuntimeError(f"Finger mimic coupling has no tangent coordinate: {(source_q, target_q)}")
        return ordered

    def _project_finger_mimics(self, q_raw: np.ndarray) -> np.ndarray:
        q = np.asarray(q_raw, dtype=float).copy()
        for source_q in self._finger_mimic_root_sources:
            q[source_q] = np.clip(q[source_q], self.mimic_feasible_lower[source_q], self.mimic_feasible_upper[source_q])
        for source_q, target_q, multiplier, offset in self._finger_mimic_couplings:
            q[target_q] = multiplier * q[source_q] + offset
        if np.any(q < self.q_lower) or np.any(q > self.q_upper):
            raise ValueError("Finger mimic manifold violates a robot joint position bound")
        return q

    def _require_finger_mimics(self, q_raw: np.ndarray, *, owner: str) -> np.ndarray:
        q = np.asarray(q_raw, dtype=float).copy()
        projected = self._project_finger_mimics(q)
        if not np.array_equal(projected, q):
            changed = np.flatnonzero(projected != q)
            raise RuntimeError(f"{owner} is outside the exact finger mimic manifold: q_indices={changed.tolist()}")
        return q

    @staticmethod
    def _primitive_from_link_capsule(
        *,
        name: str,
        group: str,
        body_id: int,
        T_body_link: np.ndarray,
        local_a: tuple[float, float, float],
        local_b: tuple[float, float, float],
        radius: float,
    ) -> PrimitiveCollisionShape | None:
        if float(radius) <= 0.0:
            return None
        transform = np.asarray(T_body_link, dtype=float).reshape(4, 4)
        body_a = (transform @ np.append(np.asarray(local_a, dtype=float).reshape(3), 1.0))[:3]
        body_b = (transform @ np.append(np.asarray(local_b, dtype=float).reshape(3), 1.0))[:3]
        return PrimitiveCollisionShape(
            str(name),
            str(group),
            int(body_id),
            body_a,
            body_b,
            float(radius),
        )

    def _build_dexterous_hand_collision_primitives(self) -> list[PrimitiveCollisionShape]:
        model = self.stage12_ik.model
        primitives: list[PrimitiveCollisionShape] = []
        for geom_id in range(int(model.ngeom)):
            if int(model.geom_contype[geom_id]) == 0 and int(model.geom_conaffinity[geom_id]) == 0:
                continue
            group = mujoco_collision_group(model, geom_id)
            if group not in {"l_hand", "r_hand"}:
                continue
            if int(model.geom_type[geom_id]) != int(mujoco.mjtGeom.mjGEOM_MESH):
                raise ValueError(f"Dexterous hand collision geometry must be a MuJoCo mesh: geom_id={geom_id}")
            mesh_id = int(model.geom_dataid[geom_id])
            vertex_start = int(model.mesh_vertadr[mesh_id])
            vertex_count = int(model.mesh_vertnum[mesh_id])
            vertices = np.asarray(model.mesh_vert[vertex_start:vertex_start + vertex_count], dtype=float).reshape(-1, 3)
            if vertices.shape[0] < 3 or not np.all(np.isfinite(vertices)):
                raise ValueError(f"Dexterous hand collision mesh is invalid: mesh_id={mesh_id}")
            quat_wxyz = np.asarray(model.geom_quat[geom_id], dtype=float)
            rotation = SciRot.from_quat(quat_wxyz[[1, 2, 3, 0]]).as_matrix()
            vertices_body = np.einsum("ij,kj->ki", rotation, vertices) + np.asarray(model.geom_pos[geom_id], dtype=float)
            center = np.mean(vertices_body, axis=0)
            centered = vertices_body - center
            eigenvalues, eigenvectors = np.linalg.eigh(np.einsum("ni,nj->ij", centered, centered))
            axis = eigenvectors[:, int(np.argmax(eigenvalues))]
            projections = np.einsum("ni,i->n", centered, axis)
            radial = centered - projections[:, None] * axis[None, :]
            radius = float(np.max(np.linalg.norm(radial, axis=1)))
            if not np.isfinite(radius) or radius <= 0.0:
                raise ValueError(f"Dexterous hand collision mesh has degenerate capsule geometry: mesh_id={mesh_id}")
            mesh_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, mesh_id) or f"mesh_{mesh_id}"
            primitives.append(PrimitiveCollisionShape(f"{mesh_name}:{geom_id}", group, int(model.geom_bodyid[geom_id]), center + float(np.min(projections)) * axis, center + float(np.max(projections)) * axis, radius, source_geom_id=int(geom_id)))
        if {primitive.group for primitive in primitives} != {"l_hand", "r_hand"}:
            raise ValueError("Dexterous hand collision geometry must resolve both l_hand and r_hand groups")
        return primitives

    def _build_wrist_collision_primitives(self, resolve_body) -> list[PrimitiveCollisionShape]:
        specs = (
            ("left_wrist_roll_link:0", "l_wrist", "left_wrist_roll_link", (0.0014341768378, -0.000247133895754, 0.0), (0.03797932668454, -0.000247133895754, 0.0), 0.030247134225204),
            ("left_wrist_pitch_link:0", "l_wrist", "left_wrist_pitch_link", (-9.339302778244019e-06, 0.0, 0.0), (0.04600934125483036, 0.0, 0.0), 0.034086963027),
            ("left_wrist_yaw_link:0", "l_wrist", "left_wrist_yaw_link", (0.0000198553448, 0.0, -0.000247096642853), (0.0354982280198, 0.0, -0.000247096642853), 0.030247096972442),
            ("right_wrist_roll_link:0", "r_wrist", "right_wrist_roll_link", (0.0014341768378, 0.000247133895754, 0.0), (0.03797932668454, 0.000247133895754, 0.0), 0.030247134225204),
            ("right_wrist_pitch_link:0", "r_wrist", "right_wrist_pitch_link", (-9.34116542339325e-06, 0.0, 0.0), (0.04600934125483036, 0.0, 0.0), 0.034086963027),
            ("right_wrist_yaw_link:0", "r_wrist", "right_wrist_yaw_link", (0.0000198553448, 0.0, -0.000247096642853), (0.0354982280198, 0.0, -0.000247096642853), 0.030247096972442),
        )
        primitives: list[PrimitiveCollisionShape] = []
        for name, group, link_name, local_a, local_b, radius in specs:
            body_res = resolve_body(link_name)
            if body_res is None:
                raise ValueError(f"Wrist collision primitive link not found: {link_name}")
            body_id, _ = body_res
            primitives.append(
                PrimitiveCollisionShape(
                    str(name),
                    str(group),
                    int(body_id),
                    np.asarray(local_a, dtype=float).reshape(3),
                    np.asarray(local_b, dtype=float).reshape(3),
                    float(radius),
                )
            )
        return primitives

    def _build_g1_body_collision_primitives(self, resolve_body) -> list[PrimitiveCollisionShape]:
        primitives: list[PrimitiveCollisionShape] = []
        capsule_specs = list(G1_BODY_COLLISION_CAPSULES)
        foot_specs = (
            ("foot_1", (0.05, -0.026, -0.025), (0.10, -0.026, -0.025), 0.01),
            ("foot_2", (-0.044, -0.018, -0.025), (0.123, -0.018, -0.025), 0.008),
            ("foot_3", (-0.052, -0.010, -0.025), (0.130, -0.010, -0.025), 0.01),
            ("foot_4", (-0.054, 0.000, -0.025), (0.132, 0.000, -0.025), 0.01),
            ("foot_5", (-0.052, 0.010, -0.025), (0.130, 0.010, -0.025), 0.01),
            ("foot_6", (-0.044, 0.018, -0.025), (0.123, 0.018, -0.025), 0.008),
            ("foot_7", (0.05, 0.026, -0.025), (0.10, 0.026, -0.025), 0.01),
        )
        for side, group, link_name in (
            ("left", "l_foot", "left_ankle_roll_link"),
            ("right", "r_foot", "right_ankle_roll_link"),
        ):
            for label, local_a, local_b, radius in foot_specs:
                capsule_specs.append((f"g1:{side}_{label}", group, link_name, local_a, local_b, radius))

        for name, group, link_name, local_a, local_b, radius in capsule_specs:
            body_res = resolve_body(link_name)
            if body_res is None:
                raise ValueError(f"G1 collision primitive link not found: {link_name}")
            body_id, T_body_link = body_res
            prim = self._primitive_from_link_capsule(
                name=name,
                group=group,
                body_id=int(body_id),
                T_body_link=np.asarray(T_body_link, dtype=float),
                local_a=local_a,
                local_b=local_b,
                radius=radius,
            )
            if prim is not None:
                primitives.append(prim)
        return primitives

    def _urdf_body_resolver(self, root: ET.Element):
        fixed_children: dict[str, tuple[str, np.ndarray]] = {}
        for joint in root.findall("joint"):
            if str(joint.get("type", "")).lower() != "fixed":
                continue
            parent_tag = joint.find("parent")
            child_tag = joint.find("child")
            if parent_tag is None or child_tag is None:
                continue
            parent = parent_tag.get("link", "")
            child = child_tag.get("link", "")
            if parent and child:
                fixed_children[str(child)] = (str(parent), _origin_transform(joint.find("origin")))

        body_cache: dict[str, tuple[int, np.ndarray] | None] = {}

        def _resolve_body(link_name: str) -> tuple[int, np.ndarray] | None:
            if link_name in body_cache:
                return body_cache[link_name]
            try:
                body_id = int(self.stage12_ik.model.body(link_name).id)
                body_cache[link_name] = (body_id, np.eye(4, dtype=float))
                return body_cache[link_name]
            except KeyError:
                pass
            parent_info = fixed_children.get(str(link_name), None)
            if parent_info is None:
                body_cache[link_name] = None
                return None
            parent_name, T_parent_child = parent_info
            parent_res = _resolve_body(parent_name)
            if parent_res is None:
                body_cache[link_name] = None
                return None
            parent_body_id, T_body_parent = parent_res
            body_cache[link_name] = (int(parent_body_id), np.asarray(T_body_parent, dtype=float) @ np.asarray(T_parent_child, dtype=float))
            return body_cache[link_name]
        return _resolve_body

    def _build_collision_primitives(self, urdf_path: str) -> tuple[PrimitiveCollisionShape, ...]:
        urdf = Path(urdf_path).resolve()
        root = ET.parse(urdf).getroot()
        _resolve_body = self._urdf_body_resolver(root)
        primitives = self._build_g1_body_collision_primitives(_resolve_body)
        primitives.extend(self._build_dexterous_hand_collision_primitives())
        primitives.extend(self._build_wrist_collision_primitives(_resolve_body))
        return tuple(primitives)

    def _build_stage1_self_collision_limit(
        self,
        primitives: tuple[PrimitiveCollisionShape, ...],
        *,
        all_mujoco_contacts: bool = False,
        moving_groups: frozenset[str] | None = None,
    ) -> PrimitiveSelfCollisionLimit | None:
        primitives = tuple(primitives or ())
        if len(primitives) < 2:
            return None
        selected_groups = {str(primitive.group) for primitive in primitives}
        geom_groups = {geom_id: mujoco_collision_group(self.stage12_ik.model, geom_id) for geom_id in range(self.stage12_ik.model.ngeom) if (self.stage12_ik.model.geom_contype[geom_id] or self.stage12_ik.model.geom_conaffinity[geom_id]) and mujoco_collision_group(self.stage12_ik.model, geom_id) in selected_groups}
        arm_groups = {"l_upper_arm", "l_forearm", "l_wrist", "r_upper_arm", "r_forearm", "r_wrist"}
        body_geoms = tuple(geom_id for geom_id, group in geom_groups.items() if group not in arm_groups)
        adjacent_body_groups = {tuple(sorted(pair)) for pair in STAGE1_SELF_COLLISION_BASE_ADJACENT_GROUPS}
        body_pairs = mujoco_emittable_self_collision_pairs(self.stage12_ik.model, body_geoms) if all_mujoco_contacts else frozenset((left, right) for index, left in enumerate(body_geoms) for right in body_geoms[index + 1:] if geom_groups[left] != geom_groups[right] and tuple(sorted((geom_groups[left], geom_groups[right]))) not in adjacent_body_groups)
        arm_pairs = frozenset((left, right) for left, right in mujoco_self_collision_pairs(self.stage12_ik.model, geom_groups) if geom_groups[left] in arm_groups or geom_groups[right] in arm_groups)
        eligible_geom_pairs = mujoco_emittable_self_collision_pairs(self.stage12_ik.model, geom_groups) if all_mujoco_contacts else body_pairs | arm_pairs
        if moving_groups is not None:
            eligible_geom_pairs = frozenset((left, right) for left, right in eligible_geom_pairs if geom_groups[left] != geom_groups[right] and (geom_groups[left] in moving_groups or geom_groups[right] in moving_groups))
        allowed_group_pairs = {tuple(sorted((geom_groups[left], geom_groups[right]))) for left, right in eligible_geom_pairs}
        limit = PrimitiveSelfCollisionLimit(
            self.stage12_ik.model,
            primitives,
            adjacent_groups=(),
            allowed_group_pairs=allowed_group_pairs,
            allowed_body_pairs=((int(self.stage12_ik.model.geom_bodyid[a]), int(self.stage12_ik.model.geom_bodyid[b])) for a, b in eligible_geom_pairs),
            minimum_distance=0.005,
            detection_distance=0.035,
            gain=0.85,
            max_recovery_step=0.0025,
            allow_same_group_pairs=moving_groups is None,
        )
        limit.allow_initial_infeasibility = True
        limit.exact_geom_pairs = eligible_geom_pairs
        return limit if limit.pair_indices else None

    def _copy_body_self_collision_broadphase(self, source_limit: PrimitiveSelfCollisionLimit | None) -> PrimitiveSelfCollisionLimit | None:
        if source_limit is None:
            return None
        source_pairs = {tuple(pair): float(source_limit._allowed_pair_distances[pair_slot]) for pair_slot, pair in enumerate(source_limit.pair_indices)}
        if not source_pairs:
            return None
        allowed_group_pairs = {tuple(sorted((str(source_limit.primitives[int(pair[0])].group), str(source_limit.primitives[int(pair[1])].group)))) for pair in source_pairs}
        limit = PrimitiveSelfCollisionLimit(self.stage12_ik.model, source_limit.primitives, adjacent_groups=source_limit.adjacent_groups, allowed_group_pairs=allowed_group_pairs, allowed_body_pairs=source_limit.allowed_body_pairs, minimum_distance=source_limit.minimum_distance, detection_distance=source_limit.detection_distance, gain=source_limit.gain, bound_relaxation=source_limit.bound_relaxation, max_recovery_step=source_limit.max_recovery_step, margin_specific_backtracking=True, allow_same_group_pairs=source_limit.allow_same_group_pairs)
        for pair_slot, pair in enumerate(limit.pair_indices):
            pair_key = tuple(pair)
            if pair_key not in source_pairs:
                raise RuntimeError(f"Stage1 collision subset introduced a pair absent from its source limit: {pair_key}")
            limit._allowed_pair_distances[pair_slot] = float(source_pairs[pair_key])
        limit.allow_initial_infeasibility = True
        limit.exact_geom_pairs = source_limit.exact_geom_pairs
        return limit

    def _build_exact_body_self_collision_limit(self, source_limit: PrimitiveSelfCollisionLimit | None) -> MujocoGeomSelfCollisionLimit | None:
        broadphase = self._copy_body_self_collision_broadphase(source_limit)
        if broadphase is None:
            return None
        selected_groups = {str(broadphase.primitives[int(index)].group) for pair in broadphase.pair_indices for index in pair}
        geom_groups = {}
        for geom_id in range(int(self.stage12_ik.model.ngeom)):
            if int(self.stage12_ik.model.geom_contype[geom_id]) == 0 and int(self.stage12_ik.model.geom_conaffinity[geom_id]) == 0:
                continue
            group = mujoco_collision_group(self.stage12_ik.model, geom_id)
            if group in selected_groups:
                geom_groups[int(geom_id)] = group
        eligible_geom_pairs = broadphase.exact_geom_pairs
        limit = MujocoGeomSelfCollisionLimit(self.stage12_ik.model, geom_groups, broadphase=broadphase, minimum_distance=0.0, detection_distance=broadphase.detection_distance, gain=broadphase.gain, bound_relaxation=broadphase.bound_relaxation,  eligible_geom_pairs=eligible_geom_pairs, margin_specific_backtracking=True, constrain_all_near_pairs=True)
        limit.allow_initial_infeasibility = True
        return limit if limit.geom_id_pairs else None

    def _new_stage1_object_collision_limit(self, primitives: tuple[PrimitiveCollisionShape, ...]) -> SDFObjectCollisionLimit | None:
        if not primitives:
            return None
        limit = SDFObjectCollisionLimit(
            self.stage12_ik.model,
            primitives,
            ignored_groups=(),
            minimum_distance=0.003,
            detection_distance=OBJECT_SDF_QUERY_DISTANCE_M,
            gain=0.85,
            sample_count=7,
            max_recovery_step=0.003,
            use_signed_distance_for_open_meshes=False,
            preserve_open_mesh_side=not self.use_omomo_material_sdf,
            use_omomo_signed_sdf=self.use_omomo_material_sdf,
            use_surface_sdf_broadphase=not self.use_omomo_material_sdf,
            contact_target_is_clearance=self.use_omomo_material_sdf,
            retain_contact_patch_until_clearance=not self.use_omomo_material_sdf,
            nonlinear_feasibility_tolerance=OMOMO_MATERIAL_SDF_NUMERICAL_TOLERANCE_M if self.use_omomo_material_sdf else None,
        )
        limit.allow_initial_infeasibility = True
        limit.use_first_verified_feasible_backtracking = not self.use_omomo_material_sdf
        return limit

    def _configured_stage1_object_collision_limits(self) -> tuple[SDFObjectCollisionLimit, ...]:
        return tuple(limit for limit in (self.stage1_object_collision_limit, self.stage1_object_collision_proxy_limit, self.stage1_arm_object_collision_limit) if limit is not None)

    def _build_stage1_object_collision_limit(self) -> SDFObjectCollisionLimit | None:
        capsule_primitives = tuple(self.stage1_collision_primitives if self.use_omomo_material_sdf else self.collision_primitives)
        self.stage1_object_collision_proxy_limit = None
        primitives = capsule_primitives
        if self.use_body_object_surface_mesh:
            primitives = self._build_mujoco_body_object_surface_primitives()
            capsule_groups = {str(primitive.group) for primitive in capsule_primitives}
            surface_groups = {str(primitive.group) for primitive in primitives}
            if surface_groups != capsule_groups:
                raise ValueError(f"Body-object STL groups must match Macro body groups: capsule={sorted(capsule_groups)}, surface={sorted(surface_groups)}")
            self.stage1_object_collision_proxy_limit = self._new_stage1_object_collision_limit(capsule_primitives)
        self.stage1_object_collision_primitives = primitives
        limit = self._new_stage1_object_collision_limit(primitives)
        if limit is not None and self.stage1_object_collision_proxy_limit is not None:
            self.stage1_object_collision_proxy_limit._object_cache = limit._object_cache
        return limit

    def _build_stage1_exact_object_collision_limit(self, *, body_only: bool = False) -> MujocoGeomObjectCollisionLimit | None:
        if self.use_omomo_material_sdf or self.stage1_object_collision_limit is None:
            return None
        selected_groups = {str(primitive.group) for primitive in (self.stage1_collision_primitives if body_only else self.stage1_object_collision_primitives)}
        geom_groups = {int(geom_id): group for geom_id in range(int(self.stage12_ik.model.ngeom)) if (int(self.stage12_ik.model.geom_contype[geom_id]) != 0 or int(self.stage12_ik.model.geom_conaffinity[geom_id]) != 0) and (group := mujoco_collision_group(self.stage12_ik.model, geom_id)) in selected_groups}
        limit = MujocoGeomObjectCollisionLimit(self.stage12_ik.model, geom_groups, self.stage1_object_collision_limit, detection_distance=0.020, gain=0.85, max_recovery_step=0.0, margin_specific_backtracking=body_only, nonlinear_feasibility_tolerance=STAGE1_BODY_OBJECT_OUTPUT_PENETRATION_LIMIT_M - STAGE1_HARD_COLLISION_NUMERICAL_TOLERANCE_M if body_only else STAGE1_HARD_COLLISION_NUMERICAL_TOLERANCE_M)
        limit.material_smoothmax_temperature = float(BODY_OBJECT_SURFACE_SAMPLE_SPACING_M)
        return limit if limit.geom_groups else None

    @staticmethod
    def _farthest_point_subset(points: np.ndarray, count: int) -> np.ndarray:
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        if points.shape[0] <= int(count):
            return points.copy()
        chosen = np.empty((int(count),), dtype=np.int64)
        center = np.mean(points, axis=0)
        chosen[0] = int(np.argmax(np.sum((points - center) ** 2, axis=1)))
        minimum_squared_distance = np.sum((points - points[chosen[0]]) ** 2, axis=1)
        for sample_idx in range(1, int(count)):
            chosen[sample_idx] = int(np.argmax(minimum_squared_distance))
            minimum_squared_distance = np.minimum(minimum_squared_distance, np.sum((points - points[chosen[sample_idx]]) ** 2, axis=1))
        return points[chosen]


    def _build_mujoco_body_object_surface_primitives(self) -> tuple[PrimitiveCollisionShape, ...]:
        selected_groups = {str(primitive.group) for primitive in (self.stage1_collision_primitives if self.use_omomo_material_sdf else self.collision_primitives)}
        sphere_directions = np.asarray([(x, y, z) for x in (-1.0, 0.0, 1.0) for y in (-1.0, 0.0, 1.0) for z in (-1.0, 0.0, 1.0) if (x, y, z) != (0.0, 0.0, 0.0)], dtype=float)
        sphere_directions /= np.linalg.norm(sphere_directions, axis=1, keepdims=True)
        primitives = []
        for geom_id in range(int(self.stage12_ik.model.ngeom)):
            if int(self.stage12_ik.model.geom_contype[geom_id]) == 0 and int(self.stage12_ik.model.geom_conaffinity[geom_id]) == 0:
                continue
            group = mujoco_collision_group(self.stage12_ik.model, geom_id)
            if group not in selected_groups:
                continue
            geom_type = int(self.stage12_ik.model.geom_type[geom_id])
            if geom_type == int(mujoco.mjtGeom.mjGEOM_MESH):
                mesh_id = int(self.stage12_ik.model.geom_dataid[geom_id])
                vertex_start, vertex_count = int(self.stage12_ik.model.mesh_vertadr[mesh_id]), int(self.stage12_ik.model.mesh_vertnum[mesh_id])
                candidates = np.asarray(self.stage12_ik.model.mesh_vert[vertex_start:vertex_start + vertex_count], dtype=float)
            elif geom_type == int(mujoco.mjtGeom.mjGEOM_SPHERE):
                candidates = float(self.stage12_ik.model.geom_size[geom_id, 0]) * sphere_directions
            elif geom_type == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
                radius, half_height = (float(value) for value in self.stage12_ik.model.geom_size[geom_id, :2])
                ring_count = max(3, int(np.ceil(BODY_OBJECT_SURFACE_SAMPLES_PER_CONVEX / 3)))
                angles = 2.0 * np.pi * np.arange(ring_count, dtype=float) / float(ring_count)
                rings = [np.column_stack((radius * np.cos(angles), radius * np.sin(angles), np.full((ring_count,), z, dtype=float))) for z in (-half_height, 0.0, half_height)]
                candidates = np.vstack(rings + [np.asarray(((0.0, 0.0, -half_height), (0.0, 0.0, half_height)), dtype=float)])
            else:
                geom_name = mujoco.mj_id2name(self.stage12_ik.model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or f"geom_{geom_id}"
                raise ValueError(f"Body-object URDF surface sampling does not support MuJoCo geom {geom_name!r} of type {geom_type}")
            samples_geom = self._farthest_point_subset(candidates, BODY_OBJECT_SURFACE_SAMPLES_PER_CONVEX)
            geom_quat_wxyz = np.asarray(self.stage12_ik.model.geom_quat[geom_id], dtype=float)
            geom_rotation = SciRot.from_quat(geom_quat_wxyz[[1, 2, 3, 0]]).as_matrix()
            samples_body = np.asarray(self.stage12_ik.model.geom_pos[geom_id], dtype=float) + np.einsum("ij,nj->ni", geom_rotation, samples_geom)
            representative = np.mean(samples_body, axis=0)
            geom_name = mujoco.mj_id2name(self.stage12_ik.model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or f"geom_{geom_id}"
            primitives.append(PrimitiveCollisionShape(f"body_surface:{group}:{geom_name}", group, int(self.stage12_ik.model.geom_bodyid[geom_id]), representative.copy(), representative.copy(), 0.0, sample_points_local=samples_body, source_geom_id=int(geom_id)))
        return tuple(primitives)

    def _build_stage1_ground_collision_limit(self) -> PrimitiveGroundCollisionLimit | MujocoGeomGroundCollisionLimit | None:
        ground_groups = {str(primitive.group) for primitive in self.stage1_ground_collision_primitives} if self.include_full_ground_collision else {
            "pelvis",
            "l_thigh",
            "r_thigh",
            "l_shank",
            "r_shank",
            "l_foot",
            "r_foot",
        }
        primitives = tuple(
            primitive
            for primitive in self.stage1_ground_collision_primitives
            if str(primitive.group) in ground_groups
        )
        if not primitives:
            return None
        broadphase = PrimitiveGroundCollisionLimit(self.stage12_ik.model, primitives, detection_distance=0.035, gain=0.85, max_recovery_step=0.0, project_shared_free_root=True, margin_specific_backtracking=True)
        geom_groups = {int(geom_id): group for geom_id in range(int(self.stage12_ik.model.ngeom)) if (int(self.stage12_ik.model.geom_contype[geom_id]) != 0 or int(self.stage12_ik.model.geom_conaffinity[geom_id]) != 0) and (group := mujoco_collision_group(self.stage12_ik.model, geom_id)) in ground_groups}
        limit = MujocoGeomGroundCollisionLimit(self.stage12_ik.model, geom_groups, broadphase=broadphase, detection_distance=broadphase.detection_distance, gain=broadphase.gain, max_recovery_step=broadphase.max_recovery_step, project_shared_free_root=True, margin_specific_backtracking=True)
        limit.allow_initial_infeasibility = True
        return limit

    def _configure_stage1_object_collision(self, targets: dict, configuration, q_previous: np.ndarray | None = None) -> int:
        if self.stage1_object_collision_limit is None:
            return 0
        source_dataset = str(targets.get("source_dataset", "")).strip().upper()
        if self.use_omomo_material_sdf and source_dataset != "OMOMO":
            raise ValueError("OMOMO material-SDF Macro received a non-OMOMO target")

        def _text(value) -> str:
            try:
                arr = np.asarray(value, dtype=object).reshape(-1)
                if arr.size == 0 or arr[0] is None:
                    return ""
                return str(arr[0]).strip()
            except Exception:
                return str(value or "").strip()

        objects = []
        scene_poses = targets.get("scene_object_poses", None)
        scene_mesh_paths = targets.get("scene_object_mesh_paths", None)
        scene_names = targets.get("scene_object_names", None)
        scene_scales = targets.get("scene_object_scales", None)
        scene_demo_scales = targets.get("scene_object_demo_scales", None)
        scene_active = targets.get("scene_object_active", None)
        scene_auto_unit_scale = targets.get("scene_object_auto_unit_scale", None)
        if scene_poses is not None and scene_mesh_paths is not None:
            poses_arr = np.asarray(scene_poses, dtype=float)
            paths_arr = np.asarray(scene_mesh_paths, dtype=object).reshape(-1)
            names_arr = np.asarray(scene_names if scene_names is not None else [], dtype=object).reshape(-1)
            scales_arr = np.asarray(
                scene_scales if scene_scales is not None else [],
                dtype=float,
            ).reshape(-1)
            demo_scales_arr = np.asarray(
                scene_demo_scales if scene_demo_scales is not None else [],
                dtype=float,
            ).reshape(-1)
            active_arr = np.asarray(
                scene_active if scene_active is not None else [],
                dtype=bool,
            ).reshape(-1)
            auto_unit_arr = np.asarray(
                scene_auto_unit_scale if scene_auto_unit_scale is not None else [],
                dtype=bool,
            ).reshape(-1)
            if poses_arr.ndim == 3 and poses_arr.shape[-2:] == (4, 4):
                count = min(int(poses_arr.shape[0]), int(paths_arr.shape[0]))
                collision_enabled = np.asarray(targets.get("scene_object_collision_enabled", np.ones(count, dtype=bool)))
                if collision_enabled.dtype.kind != "b" or collision_enabled.shape != (count,):
                    raise ValueError("scene_object_collision_enabled must be a boolean per-object mask")
                for obj_idx in range(count):
                    if not collision_enabled[obj_idx] or (obj_idx < active_arr.shape[0] and not bool(active_arr[obj_idx])):
                        continue
                    mesh_path = _text(paths_arr[obj_idx])
                    pose = np.asarray(poses_arr[obj_idx], dtype=float)
                    if not mesh_path or pose.shape != (4, 4) or not np.all(np.isfinite(pose)):
                        continue
                    name = _text(names_arr[obj_idx]) if obj_idx < names_arr.shape[0] else f"scene_object_{obj_idx}"
                    if obj_idx >= demo_scales_arr.shape[0]:
                        raise ValueError(f"Scene object {obj_idx} is missing its demo scale")
                    physical_scale = float(scales_arr[obj_idx]) if obj_idx < scales_arr.shape[0] else 1.0
                    collision_scale = float(demo_scales_arr[obj_idx])
                    objects.append({
                        "pose": pose,
                        "mesh_path": mesh_path,
                        "name": name or f"scene_object_{obj_idx}",
                        "scale": collision_scale,
                        "physical_scale": physical_scale,
                        "auto_unit_scale": (
                            bool(auto_unit_arr[obj_idx])
                            if obj_idx < auto_unit_arr.shape[0]
                            else True
                        ),
                    })

        obj_pose = targets.get("obj_pose", None)
        object_mesh_path = _text(targets.get("object_mesh_path", None))
        object_name = _text(targets.get("object_name", None)) or "primary_object"
        existing_names = {str(obj.get("name", "")).strip() for obj in objects}
        disabled_object_names = {str(name).strip() for name, enabled in zip(targets.get("scene_object_names", ()), targets.get("scene_object_collision_enabled", ())) if not enabled}
        if object_mesh_path and object_name not in existing_names and object_name not in disabled_object_names:
            pose = np.asarray(obj_pose, dtype=float) if obj_pose is not None else None
            if pose is not None and pose.shape == (4, 4) and np.all(np.isfinite(pose)):
                physical_scale = float(targets.get("object_mesh_scale", 1.0))
                if "object_demo_mesh_scale" not in targets:
                    raise ValueError("Reference object is missing its demo scale")
                objects.append({
                    "pose": pose,
                    "mesh_path": object_mesh_path,
                    "name": object_name,
                    "scale": float(targets["object_demo_mesh_scale"]),
                    "physical_scale": physical_scale,
                    "auto_unit_scale": bool(targets.get("object_mesh_auto_unit_scale", True)),
                })

        body_object_contact_pairs_raw = targets.get(
            "body_object_contact_pairs",
            (),
        )
        body_object_contact_pairs = (
            ()
            if body_object_contact_pairs_raw is None
            else tuple(body_object_contact_pairs_raw)
        )
        valid_body_groups = {str(primitive.group) for primitive in self.collision_primitives}
        localized_pairs = []
        seen_pair_keys = set()
        for spec in body_object_contact_pairs:
            group = str(spec.get("group", "")).strip()
            if group and group not in valid_body_groups:
                raise ValueError(f"Unknown full-body object contact group: {group!r}")
            object_name_value = str(spec.get("object_name", "")).strip()
            if object_name_value in disabled_object_names:
                continue
            alpha = float(np.clip(spec.get("alpha", 1.0), 0.0, 1.0))
            if not group or not object_name_value or alpha <= 0.0:
                continue
            pair_key = (group, object_name_value)
            if pair_key in seen_pair_keys:
                raise ValueError(f"Duplicate full-body object contact pair: {pair_key}")
            seen_pair_keys.add(pair_key)
            localized_pair = {"group": group, "object_name": object_name_value, "alpha": alpha}
            for reference_key in ("side_reference_point", "side_reference_normal"):
                if spec.get(reference_key, None) is not None:
                    localized_pair[reference_key] = np.asarray(spec[reference_key], dtype=float).reshape(3).copy()
            localized_pairs.append(localized_pair)
        body_object_contact_pairs = tuple(localized_pairs)
        object_owned_groups = {str(primitive.group) for primitive in self.stage1_collision_primitives}
        self._stage1_object_contact_groups = tuple(sorted({str(spec["group"]) for spec in body_object_contact_pairs if str(spec["group"]) in object_owned_groups}))
        contact_frame_index = int(targets.get("body_object_contact_frame_index", -1))
        if contact_frame_index < 0:
            raise ValueError("Full-body object contact localization requires a non-negative frame index")
        object_limits = self._configured_stage1_object_collision_limits()
        exact_limit = self.stage1_exact_object_collision_limit
        for object_limit in object_limits:
            object_limit.use_humoto_object_sdf = source_dataset == "HUMOTO"
            object_limit.use_surface_component_bounds_broadphase = bool(source_dataset == "HUMOTO" and object_limit is self.stage1_object_collision_limit)
            previous_objects = tuple({"name": str(obj.get("name", "")), "mesh_path": str(obj.get("mesh_path", "")), "pose": np.asarray(obj["pose"], dtype=float).copy(), "scale": float(obj.get("scale", 1.0))} for obj in object_limit._objects)
            previous_sample_points = None
            if object_limit.preserve_open_mesh_side and previous_objects:
                current_configuration = np.asarray(configuration.q, dtype=float).copy()
                if q_previous is not None:
                    configuration.update(self.stage12_ik.pin_to_mj_q(np.asarray(q_previous, dtype=float)))
                previous_sample_points = object_limit._sample_points_world(configuration.data).copy()
                configuration.update(current_configuration)
            object_limit.set_objects(objects)
            if source_dataset == "HUMOTO":
                for obj in object_limit._objects:
                    obj["sdf"].query_workers = HUMOTO_MACRO_SDF_QUERY_WORKERS
            owned_groups = {str(primitive.group) for primitive in object_limit.primitives}
            object_limit.set_localized_group_object_contacts(tuple(spec for spec in body_object_contact_pairs if str(spec["group"]) in owned_groups), configuration, contact_frame_index)
            if object_limit.preserve_open_mesh_side:
                if previous_sample_points is None and object_limit._objects:
                    previous_sample_points = object_limit._sample_points_world(configuration.data).copy()
                    previous_objects = tuple({"name": str(obj.get("name", "")), "mesh_path": str(obj.get("mesh_path", "")), "pose": np.asarray(obj["pose"], dtype=float).copy(), "scale": float(obj.get("scale", 1.0))} for obj in object_limit._objects)
                object_limit.set_open_mesh_side_reference(previous_sample_points, previous_objects, contact_references=body_object_contact_pairs, orient_by_group=True)
        if exact_limit is not None:
            exact_limit.sync_objects()
            exact_limit.set_enabled_groups(exact_limit.groups if exact_limit._objects else ())
        return sum(str(spec["group"]) in object_owned_groups for spec in body_object_contact_pairs)

    def _select_stage1_object_collision_geometry(self, q_seed: np.ndarray) -> tuple[str, ...]:
        surface_limit = self.stage1_object_collision_limit
        proxy_limit = self.stage1_object_collision_proxy_limit
        broadphase_limit = proxy_limit if proxy_limit is not None else surface_limit
        if surface_limit is None or broadphase_limit is None:
            if self.stage1_exact_object_collision_limit is not None:
                self.stage1_exact_object_collision_limit.set_enabled_groups(())
            return ()
        broadphase_limit.set_disabled_groups(())
        self.stage12_ik.configuration.update(self.stage12_ik.pin_to_mj_q(np.asarray(q_seed, dtype=float)))
        proxy_clearances = broadphase_limit.clearances(self.stage12_ik.configuration)
        finite_samples = np.any(np.isfinite(proxy_clearances), axis=0) if proxy_clearances.size else np.zeros((broadphase_limit.fixed_sample_count,), dtype=bool)
        primitive_indices = np.unique(broadphase_limit._sample_prim_idx[finite_samples])
        near_groups = ({str(broadphase_limit.primitives[int(index)].group) for index in primitive_indices.tolist()} | set(self._stage1_object_contact_groups)) & {str(primitive.group) for primitive in self.stage1_collision_primitives}
        surface_groups = {str(primitive.group) for primitive in surface_limit.primitives}
        if proxy_limit is not None:
            surface_limit.set_disabled_groups(surface_groups - near_groups)
            proxy_limit.set_disabled_groups(near_groups)
        else:
            surface_limit.set_disabled_groups(())
        if self.stage1_exact_object_collision_limit is not None:
            self.stage1_exact_object_collision_limit.set_enabled_groups(self.stage1_exact_object_collision_limit.groups if self.stage1_exact_object_collision_limit._objects else ())
        return tuple(sorted(near_groups))

    def _qidx_to_vidx(self, q_indices) -> np.ndarray:
        q_indices = np.asarray(q_indices, dtype=int).reshape(-1)
        if q_indices.size == 0:
            return np.zeros((0,), dtype=int)
        v_indices = self.q_to_v[q_indices]
        if np.any(v_indices < 0):
            bad = q_indices[v_indices < 0].tolist()
            raise ValueError(f"Cannot map q indices to Jacobian velocity columns: {bad}")
        return np.asarray(v_indices, dtype=int)


    def _flat_foot_contact_ref(self, foot_ref: np.ndarray, heading_fallback_R: np.ndarray | None = None) -> np.ndarray:
        foot_ref = np.asarray(foot_ref, dtype=float)
        out = np.array(foot_ref, dtype=float, copy=True)
        fwd = np.asarray(out[:3, 0], dtype=float).copy()
        fwd[2] = 0.0
        nf = float(np.linalg.norm(fwd))
        if nf < 1e-9 and heading_fallback_R is not None:
            fwd = np.asarray(heading_fallback_R[:3, 0], dtype=float).copy()
            fwd[2] = 0.0
            nf = float(np.linalg.norm(fwd))
        if nf < 1e-9:
            fwd = np.array([1.0, 0.0, 0.0], dtype=float)
        else:
            fwd /= nf
        lat = np.array([-fwd[1], fwd[0], 0.0], dtype=float)
        out[:3, :3] = np.column_stack([fwd, lat, np.array([0.0, 0.0, 1.0], dtype=float)])
        return out

    def _arm_configuration_bend_axis(self, side: str) -> np.ndarray:
        elbow = int(self.ids[f"{side}_elbow"])
        frame = self.model.frames[elbow]
        velocities = self._qidx_to_vidx(self.elbow_q_indices_l if side == "l" else self.elbow_q_indices_r)
        if len(velocities) != 1:
            raise ValueError("Mechanical elbow orientation requires a semantic one-axis elbow joint")
        neutral = pin.neutral(self.model)
        axis = np.asarray(frame.placement.rotation, dtype=float).T @ np.asarray(pin.computeJointJacobian(self.model, self.data, neutral, frame.parentJoint), dtype=float)[3:, int(velocities[0])]
        pin.forwardKinematics(self.model, self.data, neutral)
        pin.updateFramePlacements(self.model, self.data)
        shoulder, elbow_point, hand = (np.asarray(self.data.oMf[self.ids[f"{side}_{part}"]].translation, dtype=float) for part in ("shoulder", "elbow", "hand"))
        sign = float(np.dot(np.asarray(self.data.oMf[elbow].rotation, dtype=float) @ axis, np.cross(hand-shoulder, elbow_point-shoulder)))
        if abs(sign) <= 1e-9 or np.linalg.norm(axis) <= 1e-9:
            raise ValueError("Robot neutral geometry does not determine an elbow-plane orientation")
        return np.copysign(1.0, sign) * axis / np.linalg.norm(axis)

    def _solve_frame_direct_data(self, q_init: np.ndarray, targets: dict, q_history=None, *, prepare_data_pose: bool = True):
        """Solve one frame from target data without locomotion-specific guards."""
        q_seed_raw = np.asarray(q_init, dtype=float).copy()
        quality_violations = []
        wrist_axis_weights = (2100.0, 1700.0, 900.0)
        q_prev = None
        if q_history is not None and len(q_history) >= 1:
            q_prev = self._require_finger_mimics(np.asarray(q_history[-1], dtype=float), owner="Stage1 previous output")
            q_seed = self._require_finger_mimics(q_seed_raw, owner="Stage1 recurrent seed")
        else:
            q_seed = self._project_finger_mimics(q_seed_raw)
        q_input = np.asarray(q_seed, dtype=float).copy()

        def _pose(*keys):
            for key in keys:
                value = targets.get(key, None)
                if value is None:
                    continue
                arr = np.asarray(value, dtype=float)
                if arr.shape == (4, 4) and np.all(np.isfinite(arr)):
                    return arr
            return None

        def _point(key):
            value = targets.get(key, None)
            if value is None:
                return None
            arr = np.asarray(value, dtype=float)
            if arr.shape == (3,) and np.all(np.isfinite(arr)):
                return arr
            return None

        def _scalar(key: str, default: float = 0.0) -> float:
            value = targets.get(key, default)
            try:
                out = float(np.asarray(value, dtype=float).reshape(-1)[0])
            except Exception:
                out = float(default)
            return out if np.isfinite(out) else float(default)

        def _support_floor_z(side_key: str) -> float:
            state = dict(targets.get(f"{side_key}_foot_state", {}))
            value = state.get("support_floor_z", targets.get("foot_floor_z", np.nan))
            try:
                out = float(np.asarray(value, dtype=float).reshape(-1)[0])
            except Exception:
                out = np.nan
            if np.isfinite(out):
                return out
            return _scalar("foot_floor_z", np.nan)

        pelvis_pose = _pose("pelvis_gt", "pelvis_ref")
        torso_pose = _pose("torso_ref", "torso_gt", "pelvis_gt", "pelvis_ref")
        l_foot_pose = _pose("l_foot_gt", "l_foot_ref")
        r_foot_pose = _pose("r_foot_gt", "r_foot_ref")
        l_foot_contact_pose = _pose("l_foot_contact_gt", "l_foot_contact_ref", "l_foot_gt", "l_foot_ref")
        r_foot_contact_pose = _pose("r_foot_contact_gt", "r_foot_contact_ref", "r_foot_gt", "r_foot_ref")
        if pelvis_pose is None or l_foot_pose is None or r_foot_pose is None or l_foot_contact_pose is None or r_foot_contact_pose is None:
            missing = [
                name for name, value in (
                    ("pelvis", pelvis_pose),
                    ("l_foot", l_foot_pose),
                    ("r_foot", r_foot_pose),
                    ("l_foot_contact", l_foot_contact_pose),
                    ("r_foot_contact", r_foot_contact_pose),
                )
                if value is None
            ]
            raise ValueError(f"Stage12 direct-data target is missing required pose(s): {missing}")
        source_pelvis_pose = np.asarray(pelvis_pose, dtype=float).copy()
        frame_dt = float(_scalar("frame_dt", 1.0 / 50.0))
        if not np.isfinite(frame_dt) or frame_dt <= 0.0:
            raise ValueError("frame_dt must be finite and positive")
        source_dataset = str(targets.get("source_dataset", "")).strip().upper()
        _require_support_aware_foot_optimization(targets)
        self.stage12_ik.use_world_position_tasks = source_dataset in {"HUMOTO", "GRAB", "OMOMO"}
        foot_lock_requested = {side_key: _hard_foot_xy_lock_requested(targets, side_key) for side_key in ("l", "r")}
        foot_lock_point_mode = {}
        for side_key in ("l", "r"):
            previous_lift_alpha = self._prev_foot_lift_alpha.get(
                side_key,
                None,
            )
            toe_contact_active = bool(
                _scalar(f"{side_key}_toe_pivot_w", 0.0) > 1e-9
                or (
                    previous_lift_alpha is not None
                    and float(previous_lift_alpha) > 1e-9
                )
            )
            foot_lock_point_mode[side_key] = "official_toe" if source_dataset in {"LAFAN1", "HUMOTO", "GRAB", "OMOMO"} else "toe" if toe_contact_active else "sole"

        pelvis_ground_support_w = float(np.clip(
            _scalar("pelvis_ground_support_w", 0.0),
            0.0,
            1.0,
        ))
        pelvis_ground_episode_w = float(np.clip(
            _scalar("pelvis_ground_episode_w", 0.0),
            0.0,
            1.0,
        ))
        pelvis_low_posture_w = float(np.clip(_scalar("pelvis_low_posture_w", 0.0), 0.0, 1.0))
        if "pelvis_ground_geometry_w" not in targets:
            raise ValueError("Stage12 direct-data target is missing pelvis_ground_geometry_w")
        pelvis_ground_geometry_w = float(np.clip(_scalar("pelvis_ground_geometry_w", np.nan), 0.0, 1.0))
        if not np.isfinite(pelvis_ground_geometry_w):
            raise ValueError("pelvis_ground_geometry_w must be finite")
        ground_episode_active = bool(pelvis_ground_episode_w > 0.5)
        anatomical_ground_leg_active = bool(source_dataset in {"HUMOTO", "LAFAN1", "OMOMO"} and ground_episode_active)
        previous_ground_episode_w = float(
            getattr(self, "_prev_pelvis_ground_episode_w", 0.0)
        )
        ground_release_active = bool(getattr(self, "_ground_root_release_active", False))
        if previous_ground_episode_w > 0.5 and not ground_episode_active:
            ground_release_active = True
        elif ground_episode_active:
            ground_release_active = False
        ground_temporal_active = bool(ground_episode_active or ground_release_active)
        root_temporal_active = bool(ground_temporal_active)
        pelvis_ground_friction_requested = bool(ground_episode_active and pelvis_ground_support_w > 0.5)
        if not pelvis_ground_friction_requested:
            self._pelvis_ground_friction_active = False
        pelvis_ground_friction_applied = bool(self._pelvis_ground_friction_active)

        prev_pelvis_target = getattr(self, "_prev_pelvis_target", None)
        root_rotation_temporal_target = None
        torso_temporal_target = None
        previous_torso_target = getattr(self, "_prev_torso_target", None)
        if q_prev is not None and previous_torso_target is not None and torso_pose is not None:
            pin.framesForwardKinematics(self.model, self.data, q_prev)
            previous_torso = self.data.oMf[self.ids["torso"]].homogeneous.copy()
            torso_temporal_target = torso_pose @ np.linalg.inv(previous_torso_target) @ previous_torso
        root_seed_R = _project_so3(pelvis_pose[:3, :3])
        if q_prev is not None and prev_pelvis_target is not None:
            root_rotation_temporal_target = _transport_root_rotation(
                np.asarray(prev_pelvis_target[:3, :3], dtype=float),
                np.asarray(pelvis_pose[:3, :3], dtype=float),
                SciRot.from_quat(q_prev[3:7]).as_matrix(),
            )
            root_seed_R = root_rotation_temporal_target
        l_wrist = _select_wrist_position_target(targets, "l")
        r_wrist = _select_wrist_position_target(targets, "r")
        l_wrist_torso = _pose("l_wrist_torso_ref")
        r_wrist_torso = _pose("r_wrist_torso_ref")
        if (l_wrist_torso is None) != (r_wrist_torso is None):
            raise ValueError("Torso-relative wrist tracking requires both left and right targets")
        torso_relative_arm_tracking = source_dataset == "LAFAN1"
        solve_body = self._solve_macro_body
        elbow_correction_targets = {}
        previous_elbow_targets = self._prev_elbow_targets
        if not torso_relative_arm_tracking and q_prev is not None and previous_elbow_targets is not None and previous_torso_target is not None:
            pin.framesForwardKinematics(self.model, self.data, q_prev)
            correction_rotation = torso_pose[:3, :3] @ previous_torso_target[:3, :3].T
            elbow_correction_targets = {side: _point(f"{side}_elbow_pos") + correction_rotation @ (self.data.oMf[self.ids[f"{side}_elbow"]].translation - previous_elbow_targets[side]) for side in ("l", "r")}

        if torso_relative_arm_tracking and q_prev is not None and previous_elbow_targets is not None:
            pin.framesForwardKinematics(self.model, self.data, q_prev)
            previous_actual_torso = self.data.oMf[self.ids["torso"]]
            elbow_correction_targets = {side: _point(f"{side}_elbow_rel_pos_ref") + previous_actual_torso.rotation.T @ (self.data.oMf[self.ids[f"{side}_elbow"]].translation - previous_actual_torso.translation) - previous_elbow_targets[side] for side in ("l", "r")}

        foot_lock_count = sum(bool(foot_lock_requested[side_key]) for side_key in ("l", "r")) if bool(self._foot_xy_lock_bootstrapped) else 0
        if q_prev is not None and prev_pelvis_target is not None:
            if foot_lock_count == 0:
                q_seed[:3] = _transport_root_translation(np.asarray(prev_pelvis_target[:3, 3], dtype=float), np.asarray(pelvis_pose[:3, 3], dtype=float), np.asarray(q_prev[:3], dtype=float))
                q_seed[3:7] = SciRot.from_matrix(root_seed_R).as_quat()
        elif foot_lock_count == 0 and prepare_data_pose:
            q_seed[:3] = np.asarray(pelvis_pose[:3, 3], dtype=float)
            q_seed[3:7] = SciRot.from_matrix(_project_so3(pelvis_pose[:3, :3])).as_quat()
        q_seed = np.asarray(q_seed, dtype=float).copy()

        finger_q = sorted({int(self.model.joints[self.model.getJointId(joint_name)].idx_q + local_i) for joint_name in self.semantics.require_joint_group("fingers") for local_i in range(int(self.model.joints[self.model.getJointId(joint_name)].nq))})
        finger_v = set(int(self.q_to_v[q_idx]) for q_idx in finger_q if 0 <= int(self.q_to_v[q_idx]) < self.model.nv)
        active_v = np.asarray([v for v in range(self.model.nv) if v not in finger_v], dtype=int)
        q_lower = np.asarray(self.q_lower, dtype=float).copy()
        q_upper = np.asarray(self.q_upper, dtype=float).copy()
        for q_idx in finger_q:
            q_lower[q_idx] = q_seed[q_idx]
            q_upper[q_idx] = q_seed[q_idx]
        if prev_pelvis_target is None:
            pelvis_target_delta = np.zeros(3, dtype=float)
        else:
            pelvis_target_delta = (
                np.asarray(pelvis_pose[:3, 3], dtype=float)
                - np.asarray(prev_pelvis_target[:3, 3], dtype=float)
            )
        pelvis_target_step_xy = float(np.linalg.norm(pelvis_target_delta[:2]))
        pelvis_target_step_z = abs(float(pelvis_target_delta[2]))
        root_xy_cap = max(0.018, pelvis_target_step_xy + 0.018)
        l_state_for_root = dict(targets.get("l_foot_state", {}))
        r_state_for_root = dict(targets.get("r_foot_state", {}))
        def _root_contact_strength(state: dict) -> float:
            return float(np.clip(max(float(state.get("contact_w", 0.0)), float(state.get("support_w", 0.0)), float(state.get("stance_w", 0.0)), float(state.get("landing_w", 0.0))), 0.0, 1.0))
        l_floor_for_root = _support_floor_z("l")
        r_floor_for_root = _support_floor_z("r")
        mixed_support_extra_down = 0.0
        if np.isfinite(l_floor_for_root) and np.isfinite(r_floor_for_root):
            support_span_z = abs(float(l_floor_for_root) - float(r_floor_for_root))
            double_contact_w = min(_root_contact_strength(l_state_for_root), _root_contact_strength(r_state_for_root))
            mixed_support_w = float(np.clip((support_span_z - 0.040) / 0.160, 0.0, 1.0)) * double_contact_w
            mixed_support_extra_down = 0.45 * support_span_z * mixed_support_w
        root_z_down_cap = max(0.130, pelvis_target_step_z + 0.130) + mixed_support_extra_down
        root_z_up_cap = max(0.040, pelvis_target_step_z + 0.040)
        q_lower[:2] = np.maximum(q_lower[:2], q_seed[:2] - root_xy_cap)
        q_upper[:2] = np.minimum(q_upper[:2], q_seed[:2] + root_xy_cap)
        q_lower[2] = max(float(q_lower[2]), float(q_seed[2] - root_z_down_cap))
        q_upper[2] = min(float(q_upper[2]), float(q_seed[2] + root_z_up_cap))
        root_temporal_prediction = None
        root_correction_step = None
        if q_prev is not None:
            if root_temporal_active:
                predicted_root = np.asarray(q_prev[:3], dtype=float) + pelvis_target_delta
                root_correction_step = np.asarray([FOOT_SUPPORT_CORRECTION_SPEED_MPS * frame_dt, FOOT_SUPPORT_CORRECTION_SPEED_MPS * frame_dt, 0.006], dtype=float) if pelvis_ground_friction_applied else np.full(3, 0.006, dtype=float)
                root_temporal_prediction = np.asarray(predicted_root, dtype=float)
                temporal_lower = predicted_root - root_correction_step
                temporal_upper = predicted_root + root_correction_step
                # An exact world-frame support equality must retain the previous feasible root inside the prediction trust region.
                if foot_lock_count > 0:
                    temporal_lower = np.minimum(temporal_lower, np.asarray(q_prev[:3], dtype=float))
                    temporal_upper = np.maximum(temporal_upper, np.asarray(q_prev[:3], dtype=float))
                q_lower[:3] = np.maximum(q_lower[:3], temporal_lower)
                q_upper[:3] = np.minimum(q_upper[:3], temporal_upper)
            else:
                root_step_cap = np.abs(pelvis_target_delta) + 0.018
                q_lower[:3] = np.maximum(q_lower[:3], q_prev[:3] - root_step_cap)
                q_upper[:3] = np.minimum(q_upper[:3], q_prev[:3] + root_step_cap)
        arm_q_l = set(int(i) for i in self.arm_q_indices_l)
        arm_q_r = set(int(i) for i in self.arm_q_indices_r)
        arm_q = arm_q_l | arm_q_r
        leg_q = set(int(i) for i in self.leg_q_indices_l) | set(int(i) for i in self.leg_q_indices_r)
        leg_twist_q = set(int(i) for i in self.leg_twist_q_indices)
        ankle_pitch_q = {
            int(self.qidx[key])
            for key in ("l_ankle_pitch", "r_ankle_pitch")
            if key in self.qidx
        }
        waist_q = set(int(self.qidx[key]) for key in self.waist_q_keys)
        shoulder_q = set(int(i) for i in (self.shoulder_q_indices_l + self.shoulder_q_indices_r))
        elbow_q = set(int(i) for i in (self.elbow_q_indices_l + self.elbow_q_indices_r))
        wrist_q = set(int(i) for i in (self.wrist_q_indices_l + self.wrist_q_indices_r))
        foot_lift_alpha_cache: dict[str, float] = {}
        foot_target_correction_cache: dict[str, np.ndarray] = {}
        def _foot_lift_alpha(side_key: str, foot_pose: np.ndarray, contact_pose: np.ndarray) -> float:
            if side_key in foot_lift_alpha_cache:
                return foot_lift_alpha_cache[side_key]
            if anatomical_ground_leg_active:
                foot_lift_alpha_cache[side_key] = 1.0
                return 1.0
            sole_local = np.asarray(self.sole_center_local[side_key], dtype=float)
            foot_sole = np.asarray(foot_pose[:3, 3], dtype=float) + np.asarray(foot_pose[:3, :3], dtype=float) @ sole_local
            contact_sole = np.asarray(contact_pose[:3, 3], dtype=float)
            lift_delta = foot_sole - contact_sole
            state = dict(targets.get(f"{side_key}_foot_state", {}))
            contact_w = float(np.clip(state.get("contact_w", 0.0), 0.0, 1.0))
            data_alpha = float(np.clip((max(abs(float(lift_delta[2])), float(np.linalg.norm(lift_delta[:2]))) - 0.006) / 0.055, 0.0, 1.0))
            toe_pivot_alpha = float(np.clip(
                _scalar(f"{side_key}_toe_pivot_w", 0.0),
                0.0,
                1.0,
            ))
            stance_w = float(np.clip(state.get("stance_w", state.get("support_w", contact_w)), 0.0, 1.0))
            support_w = float(np.clip(state.get("support_w", stance_w), 0.0, 1.0))
            settle_w = float(np.clip(state.get("settle_w", 0.0), 0.0, 1.0))
            landing_w = float(np.clip(state.get("landing_w", 0.0), 0.0, 1.0))
            landing_pose_w = float(np.clip(state.get("landing_pose_w", landing_w), 0.0, 1.0))
            motion_release = float(np.clip(max(
                float(state.get("motion_w", 0.0)),
                float(state.get("swing_w", 0.0)),
                float(state.get("liftoff_w", 0.0)),
            ), 0.0, 1.0))
            stable_contact = contact_w * max(stance_w, support_w, settle_w)
            stable_contact = float(np.clip((stable_contact - 0.72) / 0.18, 0.0, 1.0))
            stable_contact = stable_contact * stable_contact * (3.0 - 2.0 * stable_contact)
            landing_contact = max(landing_w, landing_pose_w * (1.0 - float(state.get("liftoff_w", 0.0))))
            support_contact = max(stance_w, support_w, settle_w) * (1.0 - motion_release)
            contact_pose_w = float(np.clip(max(stable_contact, landing_contact, support_contact), 0.0, 1.0))
            contact_pose_w *= 1.0 - toe_pivot_alpha
            support_locked = bool(
                foot_lock_requested[side_key]
                and toe_pivot_alpha <= 1e-9
            )
            desired_alpha = (
                0.0
                if support_locked
                else float(np.clip(max(
                    toe_pivot_alpha,
                    data_alpha * (1.0 - contact_pose_w),
                ), 0.0, 1.0))
            )
            alpha = desired_alpha
            previous_alpha = self._prev_foot_lift_alpha.get(side_key, None)
            if previous_alpha is not None:
                foot_radius = max(
                    float(np.linalg.norm(
                        np.asarray(self.heel_off[side_key], dtype=float)
                        - sole_local
                    )),
                    float(np.linalg.norm(
                        np.asarray(self.toe_off[side_key], dtype=float)
                        - sole_local
                    )),
                    1e-6,
                )

                def _rotation_distance(R_from, R_to):
                    relative = _project_so3(
                        np.asarray(R_from, dtype=float).T
                        @ np.asarray(R_to, dtype=float)
                    )
                    return float(np.linalg.norm(
                        SciRot.from_matrix(relative).as_rotvec()
                    ))

                ownership_rotation_gap = _rotation_distance(
                    contact_pose[:3, :3],
                    foot_pose[:3, :3],
                )
                ownership_point_gap = max(
                    float(np.linalg.norm(lift_delta)),
                    foot_radius * ownership_rotation_gap,
                )
                frame_dt = float(_scalar("frame_dt", 1.0 / 50.0))
                if not np.isfinite(frame_dt) or frame_dt <= 0.0:
                    raise ValueError("frame_dt must be finite and positive")
                # Candidate foot poses already contain the dataset motion.
                # Bound only the extra motion caused by transferring target
                # ownership between the support anchor and the swing pose.
                ownership_step_budget = (
                    FOOT_SUPPORT_CORRECTION_SPEED_MPS * frame_dt
                )
                if ownership_point_gap > 1e-9:
                    max_alpha_step = float(np.clip(
                        ownership_step_budget / ownership_point_gap,
                        0.0,
                        1.0,
                    ))
                    alpha = float(
                        float(previous_alpha)
                        + np.clip(
                            desired_alpha - float(previous_alpha),
                            -max_alpha_step,
                            max_alpha_step,
                        )
                    )
            foot_lift_alpha_cache[side_key] = alpha
            return alpha

        def _foot_lift_alpha_for_side(side_key: str) -> float:
            if side_key == "l":
                return _foot_lift_alpha("l", l_foot_pose, l_foot_contact_pose)
            else:
                return _foot_lift_alpha("r", r_foot_pose, r_foot_contact_pose)

        def _max_step_for_velocity(v_idx: int, fine: bool) -> float:
            v_idx = int(v_idx)
            step = 0.24 if fine else 0.36
            if v_idx < 3:
                step = 0.16 if fine else 0.26
            elif v_idx < 6:
                step = 0.18 if fine else 0.28
            else:
                q_idx = int(self.v_to_q[v_idx]) if v_idx < self.v_to_q.size else -1
                if q_idx in arm_q:
                    step = 0.28 if fine else 0.42
                elif q_idx in leg_q:
                    step = 0.24 if fine else 0.36
                elif q_idx in waist_q:
                    step = 0.20 if fine else 0.30
            if fine:
                if 3 <= v_idx < 6:
                    step = min(step, 0.06)
                else:
                    q_idx = int(self.v_to_q[v_idx]) if v_idx < self.v_to_q.size else -1
                    if 0 <= q_idx < q_lower.size:
                        span = float(q_upper[q_idx] - q_lower[q_idx])
                        if np.isfinite(span) and span > 0.0:
                            step = min(step, 0.10 * span)
            return float(step)

        def _max_step_for_indices(v_indices, fine: bool) -> np.ndarray:
            return np.asarray([_max_step_for_velocity(v_idx, fine) for v_idx in np.asarray(v_indices, dtype=int)], dtype=float)

        def _max_step(fine: bool):
            return _max_step_for_indices(active_v, fine)

        def _append_axis_tasks(tasks, frame_id: int, R_target: np.ndarray, xyz_weight: float, z_weight: float | None = None):
            R_target = _project_so3(np.asarray(R_target, dtype=float))
            z_w = float(xyz_weight if z_weight is None else z_weight)
            tasks.append(FrameAxisTask(frame_id, np.asarray([1.0, 0.0, 0.0], dtype=float), R_target[:, 0], float(xyz_weight)))
            tasks.append(FrameAxisTask(frame_id, np.asarray([0.0, 1.0, 0.0], dtype=float), R_target[:, 1], float(xyz_weight)))
            tasks.append(FrameAxisTask(frame_id, np.asarray([0.0, 0.0, 1.0], dtype=float), R_target[:, 2], z_w))

        def _slerp_rotation_local(R_a: np.ndarray, R_b: np.ndarray, alpha: float) -> np.ndarray:
            alpha = float(np.clip(alpha, 0.0, 1.0))
            R_a = _project_so3(np.asarray(R_a, dtype=float))
            R_b = _project_so3(np.asarray(R_b, dtype=float))
            if alpha <= 1e-9:
                return R_a
            if alpha >= 1.0 - 1e-9:
                return R_b
            try:
                rot_a = SciRot.from_matrix(R_a)
                rel = rot_a.inv() * SciRot.from_matrix(R_b)
                return _project_so3((rot_a * SciRot.from_rotvec(alpha * rel.as_rotvec())).as_matrix())
            except Exception:
                return R_b

        def _swing_clearance_rotation(foot_R: np.ndarray, contact_R: np.ndarray) -> np.ndarray:
            foot_R = _project_so3(np.asarray(foot_R, dtype=float))
            pitch = _pitch_from_R(foot_R)
            if pitch <= self.toe_down_thr:
                return foot_R
            pose = np.eye(4, dtype=float)
            pose[:3, :3] = foot_R
            flat_R = _project_so3(
                self._flat_foot_contact_ref(pose, heading_fallback_R=contact_R)[:3, :3]
            )
            keep_alpha = float(np.sqrt(max(self.toe_down_thr, 1e-9) / max(pitch, 1e-9)))
            return _slerp_rotation_local(flat_R, foot_R, keep_alpha)

        def _foot_point_targets(side_key: str, foot_pose: np.ndarray, contact_pose: np.ndarray):
            sole_local = np.asarray(self.sole_center_local[side_key], dtype=float)
            heel_local = np.asarray(self.heel_off[side_key], dtype=float)
            toe_local = np.asarray(self.toe_off[side_key], dtype=float)
            contact_flat_pose = self._flat_foot_contact_ref(contact_pose, heading_fallback_R=foot_pose[:3, :3])
            contact_R = _project_so3(np.asarray(contact_flat_pose[:3, :3], dtype=float))
            foot_R_raw = _project_so3(np.asarray(foot_pose[:3, :3], dtype=float))
            foot_R = _swing_clearance_rotation(foot_R_raw, contact_R)
            contact_sole = np.asarray(contact_pose[:3, 3], dtype=float)
            foot_origin = np.asarray(foot_pose[:3, 3], dtype=float)
            foot_sole = foot_origin + foot_R_raw @ sole_local
            floor_z = _scalar("foot_floor_z", np.nan)
            if np.isfinite(floor_z):
                elevated_surface_w = float(np.clip((float(contact_sole[2]) - floor_z - 0.08) / 0.08, 0.0, 1.0))
                if elevated_surface_w > 1e-9:
                    lift_cap = 0.12
                    z_over_contact = float(foot_sole[2] - contact_sole[2])
                    if z_over_contact > lift_cap:
                        capped_z = float(contact_sole[2] + lift_cap)
                        foot_sole[2] = (1.0 - elevated_surface_w) * float(foot_sole[2]) + elevated_surface_w * capped_z
            foot_origin = foot_sole - foot_R @ sole_local
            alpha = _foot_lift_alpha(side_key, foot_pose, contact_pose)

            def _blend(local):
                contact_target = contact_sole + contact_R @ (np.asarray(local, dtype=float) - sole_local)
                foot_target = foot_origin + foot_R @ np.asarray(local, dtype=float)
                return (1.0 - alpha) * contact_target + alpha * foot_target

            sole_target = _blend(sole_local)
            if anatomical_ground_leg_active:
                R_target = foot_R_raw
                heel_target = sole_target + R_target @ (heel_local - sole_local)
                toe_target = sole_target + R_target @ (toe_local - sole_local)
            else:
                R_target = _slerp_rotation_local(contact_R, foot_R, alpha)
                heel_target = _blend(heel_local)
                toe_target = _blend(toe_local)
            ground_w = 0.0
            support_track_w = 0.0
            state = dict(targets.get(f"{side_key}_foot_state", {}))
            support_locked = bool(foot_lock_requested[side_key])
            floor_z = _support_floor_z(side_key)
            world_floor_z = _scalar("foot_floor_z", floor_z)
            if np.isfinite(float(floor_z)):
                contact_w = float(state.get("contact_w", 0.0))
                stance_w = float(state.get("stance_w", state.get("support_w", contact_w)))
                motion_release = float(np.clip(max(
                    float(state.get("motion_w", 0.0)),
                    float(state.get("swing_w", 0.0)),
                    float(state.get("liftoff_w", 0.0)),
                ), 0.0, 1.0))
                support_hold = (1.0 - motion_release) * float(np.clip(max(
                    stance_w,
                    float(state.get("support_w", 0.0)),
                    float(state.get("settle_w", 0.0)),
                    float(state.get("landing_w", 0.0)),
                ), 0.0, 1.0))
                contact_ground_w = contact_w * (1.0 - motion_release) * (1.0 - alpha)
                ground_w = float(np.clip(max(support_hold, contact_ground_w), 0.0, 1.0))
                contact_support_w = contact_w * (1.0 - motion_release)
                support_track_w = float(np.clip(max(support_hold, contact_support_w) * (1.0 - alpha), 0.0, 1.0))
                corner_z = [
                    float((sole_target + R_target @ (np.asarray(c, dtype=float) - sole_local))[2])
                    for c in self.sole_corners_local[side_key]
                ]
                min_corner_z = float(np.min(corner_z))
                floor_delta = float(floor_z) - min_corner_z
                if floor_delta > 0.0:
                    z_shift = ground_w * floor_delta
                    if np.isfinite(float(world_floor_z)):
                        world_floor_delta = float(world_floor_z) - min_corner_z
                        if world_floor_delta > 0.0:
                            z_shift = max(z_shift, world_floor_delta)
                else:
                    z_shift = ground_w * floor_delta
                z_shift_vec = np.asarray([0.0, 0.0, z_shift], dtype=float)
                if not anatomical_ground_leg_active:
                    sole_target = sole_target + z_shift_vec
                    heel_target = heel_target + z_shift_vec
                    toe_target = toe_target + z_shift_vec

            if side_key not in foot_target_correction_cache:
                lock_state = self._foot_xy_lock_state[side_key]
                if (source_dataset == "LAFAN1" or anatomical_ground_leg_active) and (support_locked or bool(lock_state["active"])):
                    actual_sole = self.stage12_ik.frame_points_world(q_input, self.ids[f"{side_key}_foot"], (sole_local,))[0]
                    correction_xy = np.asarray(actual_sole[:2], dtype=float) - np.asarray(sole_target[:2], dtype=float)
                elif source_dataset == "LAFAN1" and bool(self._foot_target_correction_active[side_key]):
                    previous_correction = np.asarray(self._foot_target_correction_xy[side_key], dtype=float).reshape(2)
                    correction_norm = float(np.linalg.norm(previous_correction))
                    correction_step = FOOT_SUPPORT_CORRECTION_SPEED_MPS * frame_dt
                    correction_xy = np.zeros((2,), dtype=float) if correction_norm <= correction_step else previous_correction * ((correction_norm - correction_step) / correction_norm)
                elif bool(lock_state["active"]):
                    correction_xy = np.asarray(lock_state["target_correction_xy"], dtype=float).reshape(2)
                elif bool(self._foot_target_correction_active[side_key]):
                    previous_correction = np.asarray(self._foot_target_correction_xy[side_key], dtype=float).reshape(2)
                    correction_norm = float(np.linalg.norm(previous_correction))
                    correction_step = FOOT_SUPPORT_CORRECTION_SPEED_MPS * frame_dt
                    correction_xy = np.zeros((2,), dtype=float) if correction_norm <= correction_step else previous_correction * ((correction_norm - correction_step) / correction_norm)
                else:
                    correction_xy = np.zeros((2,), dtype=float)
                foot_target_correction_cache[side_key] = np.asarray(
                    correction_xy,
                    dtype=float,
                ).copy()

            correction_xy = foot_target_correction_cache[side_key]
            applied_correction_xy = np.zeros((2,), dtype=float) if (source_dataset == "LAFAN1" or anatomical_ground_leg_active) and support_locked else correction_xy
            # Independent anatomical foot poses retain the actual position for
            # release; the hard contact keeps its own immutable episode anchor.
            sole_target[:2] += applied_correction_xy
            heel_target[:2] += applied_correction_xy
            toe_target[:2] += applied_correction_xy
            corner_targets = [
                sole_target + R_target @ (np.asarray(c, dtype=float) - sole_local)
                for c in self.sole_corners_local[side_key]
            ]
            origin_target = sole_target - R_target @ sole_local
            result = {
                "sole": sole_target,
                "heel": heel_target,
                "toe": toe_target,
                "origin": origin_target,
                "corner_targets": corner_targets,
                "ground_w": ground_w,
                "support_track_w": support_track_w,
                "support_locked": support_locked,
                "R": R_target,
                "lift_alpha": alpha,
                "target_correction_xy": np.asarray(
                    correction_xy,
                    dtype=float,
                ).copy(),
            }
            return result

        foot_point_targets_by_side = {
            side_key: _foot_point_targets(side_key, foot_pose, contact_pose)
            for side_key, foot_pose, contact_pose in (("l", l_foot_pose, l_foot_contact_pose), ("r", r_foot_pose, r_foot_contact_pose))
        }
        support_plane_limits = []
        support_plane_active = {}
        world_floor_z = _scalar("foot_floor_z", np.nan)
        for side_key in ("l", "r"):
            state = dict(targets.get(f"{side_key}_foot_state", {}))
            support_floor_z = _support_floor_z(side_key)
            active = bool(np.isfinite(world_floor_z) and np.isfinite(support_floor_z) and support_floor_z > world_floor_z + 1e-6 and (state.get("sole_active", False) or float(state.get("support_w", 0.0)) > float(state.get("contact_w", 0.0))))
            support_plane_active[side_key] = active
            support_limit = self.stage1_support_plane_limits[side_key]
            support_limit.set_floor_z(support_floor_z if active else None)
            if active:
                support_plane_limits.append(support_limit)
        foot_lock_target_pose = {"l": self._foot_xy_lock_target_pose(l_foot_pose, l_foot_contact_pose), "r": self._foot_xy_lock_target_pose(r_foot_pose, r_foot_contact_pose)}
        foot_lock_target_point = {side_key: _point(f"{side_key}_foot_hard_contact_point") if source_dataset == "LAFAN1" else None for side_key in ("l", "r")}
        if source_dataset == "LAFAN1" and any(foot_lock_target_point[side_key] is None for side_key in ("l", "r")):
            raise ValueError("LAFAN1 hard foot contact requires finite left/right official-toe targets")

        knee_flex_targets: dict[str, tuple[int, float]] = {}
        knee_q_to_side: dict[int, str] = {}
        knee_branch_escape_alpha = {"l": 0.0, "r": 0.0}
        for side_key in ("l", "r"):
            q_idx = self.qidx.get(f"{side_key}_knee", None)
            flex_ref = targets.get(f"{side_key}_knee_flex_ref", None)
            if q_idx is None or flex_ref is None:
                continue
            try:
                flex_ref = float(flex_ref)
            except Exception:
                continue
            if not np.isfinite(flex_ref):
                continue
            q_idx = int(q_idx)
            flex_ref = float(np.clip(flex_ref, q_lower[q_idx], q_upper[q_idx]))
            knee_flex_targets[side_key] = (q_idx, flex_ref)
            knee_q_to_side[q_idx] = side_key
            if prepare_data_pose and q_prev is None and ground_episode_active:
                q_seed[q_idx] = flex_ref
            seed_err = abs(float(q_seed[q_idx]) - flex_ref)
            lift_alpha = _foot_lift_alpha_for_side(side_key)
            flex_alpha = float(np.clip((flex_ref - np.deg2rad(10.0)) / np.deg2rad(25.0), 0.0, 1.0))
            mismatch_alpha = float(np.clip((seed_err - np.deg2rad(8.0)) / np.deg2rad(40.0), 0.0, 1.0))
            knee_branch_escape_alpha[side_key] = lift_alpha * flex_alpha * mismatch_alpha

        if q_prev is not None:
            for q_idx in range(7, self.model.nq):
                if q_idx in finger_q:
                    continue
                if q_idx in arm_q:
                    continue
                if q_idx in leg_q:
                    if ground_episode_active or q_idx in leg_twist_q or q_idx in ankle_pitch_q:
                        delta_cap = np.deg2rad(10.0)
                    else:
                        knee_side = knee_q_to_side.get(q_idx, None)
                        side_alpha = 0.0 if knee_side is None else knee_branch_escape_alpha[knee_side]
                        unconstrained_delta_cap = np.deg2rad(34.0 + 36.0 * float(np.clip(side_alpha, 0.0, 1.0)))
                        delta_cap = (1.0 - pelvis_low_posture_w) * unconstrained_delta_cap + pelvis_low_posture_w * np.deg2rad(10.0)
                elif q_idx in waist_q:
                    delta_cap = np.deg2rad(26.0)
                else:
                    delta_cap = np.deg2rad(42.0)
                q_lower[q_idx] = max(float(q_lower[q_idx]), float(q_prev[q_idx] - delta_cap))
                q_upper[q_idx] = min(float(q_upper[q_idx]), float(q_prev[q_idx] + delta_cap))
            bad = q_lower > q_upper
            if np.any(bad):
                midpoint = 0.5 * (q_lower[bad] + q_upper[bad])
                q_lower[bad] = midpoint
                q_upper[bad] = midpoint
        finite_lower = np.isfinite(q_lower)
        finite_upper = np.isfinite(q_upper)
        q_seed[finite_lower] = np.maximum(q_seed[finite_lower], q_lower[finite_lower])
        q_seed[finite_upper] = np.minimum(q_seed[finite_upper], q_upper[finite_upper])

        if bool(self._foot_xy_lock_bootstrapped):
            for side_key in ("l", "r"):
                lock_state = self._foot_xy_lock_state[side_key]
                if not foot_lock_requested[side_key]:
                    if bool(lock_state["active"]):
                        self._release_foot_xy_lock(side_key)
                    continue
                if not bool(lock_state["active"]):
                    self._acquire_foot_xy_lock(side_key, q_input, foot_lock_point_mode[side_key], foot_lock_target_pose[side_key], foot_lock_target_point[side_key])
                elif str(lock_state["point_mode"]) != foot_lock_point_mode[side_key]:
                    self._set_foot_xy_lock_constraint_mode(side_key, foot_lock_point_mode[side_key], q_input, foot_lock_target_pose[side_key])

        def _build_current_foot_lock_constraints(side_key: str, q_reference: np.ndarray):
            lock_state = self._foot_xy_lock_state[side_key]
            anchor_points = np.asarray(lock_state["anchor_points_world"], dtype=float).reshape(-1, 3)
            if lock_state["anchor_target_point_world"] is None:
                desired_points = transport_contact_points_from_episode_anchor(anchor_points, np.asarray(lock_state["anchor_target_pose"], dtype=float), foot_lock_target_pose[side_key])
            else:
                desired_points = anchor_points.copy()
                desired_points[:, :2] = np.asarray(foot_lock_target_point[side_key], dtype=float)[:2] + np.asarray(lock_state["target_correction_xy"], dtype=float)
            desired_xy = np.asarray(desired_points[:, :2], dtype=float)
            lock_local_offsets = self._foot_xy_lock_local_offsets(side_key, str(lock_state["point_mode"]))
            previous_points = self.stage12_ik.frame_points_world(q_reference, self.ids[f"{side_key}_foot"], lock_local_offsets)
            previous_xy = np.asarray(previous_points[:, :2], dtype=float)
            desired_yaw = None
            if str(lock_state["point_mode"]) == "sole":
                yaw_anchor_target_pose = np.asarray(lock_state["yaw_anchor_target_pose"], dtype=float).reshape(4, 4)
                target_yaw_delta = _wrap_to_pi(_yaw_from_rotation(foot_lock_target_pose[side_key][:3, :3]) - _yaw_from_rotation(yaw_anchor_target_pose[:3, :3]))
                desired_yaw = _wrap_to_pi(float(lock_state["yaw_anchor_world"]) + target_yaw_delta)
                constraints = (self.stage12_ik.make_frame_planar_constraint(frame_id=self.ids[f"{side_key}_foot"], local_offset=lock_local_offsets[0], target_xy=desired_xy[0], target_yaw=desired_yaw),)
            else:
                constraints = tuple(self.stage12_ik.make_frame_point_xy_constraint(frame_id=self.ids[f"{side_key}_foot"], local_offset=local_offset, target_xy=target_xy) for local_offset, target_xy in zip(lock_local_offsets, desired_xy))
            return constraints, {"previous_xy": previous_xy, "desired_xy": desired_xy, "desired_yaw": desired_yaw, "target_motion_m": float(np.max(np.linalg.norm(desired_points - anchor_points, axis=1)))}

        foot_lock_constraints_by_side = {}
        foot_lock_frame_data = {}
        for side_key in ("l", "r"):
            if not bool(self._foot_xy_lock_state[side_key]["active"]):
                continue
            foot_lock_constraints_by_side[side_key], foot_lock_frame_data[side_key] = _build_current_foot_lock_constraints(side_key, q_input)
        foot_lock_constraints = tuple(constraint for side_constraints in foot_lock_constraints_by_side.values() for constraint in side_constraints)
        def _build_tasks():
            tasks = [
                FramePositionTask(self.ids["pelvis"], np.asarray(pelvis_pose[:3, 3], dtype=float), 82000.0),
            ]

            _append_axis_tasks(tasks, self.ids["pelvis"], pelvis_pose[:3, :3], 2400.0, z_weight=3200.0)
            if root_rotation_temporal_target is not None:
                _append_axis_tasks(tasks, self.ids["pelvis"], root_rotation_temporal_target, 1200.0, z_weight=1600.0)
            if torso_pose is not None:
                torso_axis_weight = self.stage1_wrist_position_weight if torso_relative_arm_tracking else 1050.0
                torso_z_axis_weight = self.stage1_wrist_position_weight if torso_relative_arm_tracking else 1450.0
                tasks.append(FramePositionTask(self.ids["torso"], np.asarray(torso_pose[:3, 3], dtype=float), 11000.0))
                _append_axis_tasks(tasks, self.ids["torso"], torso_pose[:3, :3], torso_axis_weight, z_weight=torso_z_axis_weight)
                if torso_temporal_target is not None:
                    # A proximal correction step has a physical response time, independent of inner IK iterations.
                    correction_rate_weight = BODY_CLEARANCE_CORRECTION_RESPONSE_S / frame_dt
                    tasks.append(FramePositionTask(self.ids["torso"], torso_temporal_target[:3, 3], 11000.0 * correction_rate_weight))
                    _append_axis_tasks(tasks, self.ids["torso"], torso_temporal_target[:3, :3], torso_axis_weight * correction_rate_weight, z_weight=torso_z_axis_weight * correction_rate_weight)

            foot_lift_debug = {}
            foot_target_debug = {}
            for side_key, foot_pose, contact_pose in (
                ("l", l_foot_pose, l_foot_contact_pose),
                ("r", r_foot_pose, r_foot_contact_pose),
            ):
                foot_fid = self.ids[f"{side_key}_foot"]
                targets_local = _foot_point_targets(side_key, foot_pose, contact_pose)
                foot_lift_debug[side_key] = float(targets_local["lift_alpha"])
                foot_detail_scale = _foot_detail_ownership_scale(pelvis_ground_geometry_w, float(targets_local["lift_alpha"]))
                support_point_scale = 1.0 + (
                    3.0
                    * float(targets_local["support_track_w"])
                    * (1.0 - pelvis_ground_support_w)
                )
                sole_weight = 115000.0 * support_point_scale
                lafan_hard_contact_xy_owner = bool(source_dataset == "LAFAN1" and foot_lock_requested[side_key] and self._foot_xy_lock_bootstrapped)
                if lafan_hard_contact_xy_owner:
                    tasks.append(FrameHeightTask(foot_fid, float(np.asarray(targets_local["sole"], dtype=float)[2]), sole_weight, local_offset=self.sole_center_local[side_key]))
                else:
                    tasks.append(FramePointTask(foot_fid, self.sole_center_local[side_key], targets_local["sole"], sole_weight))
                foot_detail_weight = 0.0 if lafan_hard_contact_xy_owner else 48000.0 * support_point_scale * foot_detail_scale * float(targets_local["support_track_w"])
                if foot_detail_weight > 1e-9:
                    for local_offset, target_world in (
                        (self.heel_off[side_key], targets_local["heel"]),
                        (self.toe_off[side_key], targets_local["toe"]),
                    ):
                        tasks.append(FramePointTask(foot_fid, local_offset, target_world, foot_detail_weight))
                corner_height_w = (
                    260000.0
                    * float(targets_local["ground_w"])
                    * foot_detail_scale
                )
                if corner_height_w > 1e-9:
                    for corner_local, corner_target in zip(self.sole_corners_local[side_key], targets_local["corner_targets"]):
                        tasks.append(FrameHeightTask(
                            foot_fid,
                            float(np.asarray(corner_target, dtype=float)[2]),
                            corner_height_w,
                            local_offset=np.asarray(corner_local, dtype=float),
                        ))
                foot_axis_scale = 1.0 if anatomical_ground_leg_active else foot_detail_scale
                target_pose = np.eye(4, dtype=float)
                target_pose[:3, :3] = np.asarray(
                    targets_local["R"],
                    dtype=float,
                )
                target_pose[:3, 3] = np.asarray(
                    targets_local["sole"],
                    dtype=float,
                )
                foot_target_debug[side_key] = {
                    "sole_pose": target_pose,
                    "heel_pos": np.asarray(
                        targets_local["heel"],
                        dtype=float,
                    ).copy(),
                    "toe_pos": np.asarray(
                        targets_local["toe"],
                        dtype=float,
                    ).copy(),
                    "detail_active": bool(foot_detail_weight > 1e-9),
                    "detail_weight": float(foot_detail_weight),
                    "orientation_active": bool(
                        foot_axis_scale > 1e-9
                    ),
                    "orientation_scale": float(foot_axis_scale),
                    "orientation_correction_step_deg": np.nan,
                    "origin_pos": np.asarray(targets_local["origin"], dtype=float).copy(),
                }
                if foot_axis_scale > 1e-9:
                    support_axis_scale = 1.0 + 1.5 * float(targets_local["support_track_w"])
                    tasks.append(FrameAxisTask(foot_fid, np.asarray([1.0, 0.0, 0.0], dtype=float), np.asarray(targets_local["R"][:, 0], dtype=float), 1800.0 * foot_axis_scale * support_axis_scale, antipodal_axis=np.asarray(targets_local["R"][:, 2], dtype=float)))
                    tasks.append(FrameAxisTask(foot_fid, np.asarray([0.0, 0.0, 1.0], dtype=float), np.asarray(targets_local["R"][:, 2], dtype=float), 2800.0 * foot_axis_scale * support_axis_scale, antipodal_axis=np.asarray(targets_local["R"][:, 0], dtype=float)))

            body_point_targets = (("l_shoulder_pos", "l_shoulder", 4200.0), ("r_shoulder_pos", "r_shoulder", 4200.0))
            for key, fid_name, weight in body_point_targets:
                if torso_relative_arm_tracking and fid_name in {"l_shoulder", "r_shoulder"}:
                    continue
                point = _point(key)
                fid = self.ids.get(fid_name, None)
                if point is None or fid is None:
                    continue
                tasks.append(FramePositionTask(int(fid), np.asarray(point, dtype=float), float(weight)))
            for side_key in ("l", "r"):
                elbow_id = int(self.ids[f"{side_key}_elbow"])
                if torso_relative_arm_tracking:
                    elbow_target_local = _point(f"{side_key}_elbow_rel_pos_ref")
                    if elbow_target_local is None:
                        raise ValueError(f"Torso-relative arm tracking requires {side_key}_elbow_rel_pos_ref")
                    # Offset robot shoulders/wrists make mechanical-axis phase inequivalent to this soft elbow target.
                    tasks.append(FrameRelativePointTask(elbow_id, self.ids["torso"], np.zeros(3, dtype=float), np.zeros(3, dtype=float), elbow_target_local, 1200.0))
                    if side_key in elbow_correction_targets: tasks.append(FrameRelativePointTask(elbow_id, self.ids["torso"], np.zeros(3), np.zeros(3), elbow_correction_targets[side_key], 1200.0 * BODY_CLEARANCE_CORRECTION_RESPONSE_S / frame_dt))
                else:
                    if source_dataset == "OMOMO":
                        tasks.append(FramePositionTask(elbow_id, _point(f"{side_key}_elbow_pos"), 1200.0))
                    else:
                        elbow_target_local = torso_pose[:3,:3].T @ (_point(f"{side_key}_elbow_pos")-torso_pose[:3,3])
                        tasks.append(FrameRelativePointTask(elbow_id, self.ids["torso"], np.zeros(3), np.zeros(3), elbow_target_local, 1200.0))
                    if side_key in elbow_correction_targets:
                        tasks.append(FramePositionTask(elbow_id, elbow_correction_targets[side_key], 1200.0 * BODY_CLEARANCE_CORRECTION_RESPONSE_S / frame_dt))

            for side_key in ("l", "r"):
                hip_target = _point(f"{side_key}_hip_pos")
                knee_target = _point(f"{side_key}_knee_pos")
                foot_target = np.asarray(foot_point_targets_by_side[side_key]["origin"], dtype=float)
                if hip_target is None or knee_target is None:
                    raise ValueError(f"Leg bend-plane tracking requires {side_key}_hip_pos and {side_key}_knee_pos")
                # Ground poses need both observed knee positions to preserve the leg arrangement.
                if pelvis_ground_geometry_w > 1e-9:
                    tasks.append(FramePositionTask(self.ids[f"{side_key}_knee"], knee_target, 115000.0 * pelvis_ground_geometry_w))
                bend_direction, bend_observability = _leg_bend_direction_and_observability(hip_target, knee_target, foot_target)
                leg_axis = foot_target - hip_target
                if bend_observability <= 1e-9:
                    continue
                leg_q_indices = self.leg_q_indices_l if side_key == "l" else self.leg_q_indices_r
                leg_v_indices = set(int(value) for value in self._qidx_to_vidx(leg_q_indices))
                blocked_v_indices = np.asarray([value for value in range(self.model.nv) if value not in leg_v_indices], dtype=int)
                if ground_episode_active:
                    branch_weight = self.knee_flex_weight * bend_observability * bend_observability
                    tasks.append(FrameBendBranchTask(self.ids[f"{side_key}_hip"], self.ids[f"{side_key}_knee"], self.ids[f"{side_key}_foot"], leg_axis, bend_direction, branch_weight, blocked_v_indices=blocked_v_indices))
                else:
                    tasks.append(FrameBendDirectionTask(self.ids[f"{side_key}_hip"], self.ids[f"{side_key}_knee"], self.ids[f"{side_key}_foot"], bend_direction, self.knee_flex_weight * bend_observability * bend_observability, blocked_v_indices=blocked_v_indices, antipodal_axis=foot_target - hip_target))
            if knee_flex_targets and not ground_episode_active:
                q_indices = []
                q_targets = []
                q_weights = []
                for side_key in ("l", "r"):
                    entry = knee_flex_targets.get(side_key, None)
                    if entry is None:
                        continue
                    q_idx, flex_ref = entry
                    q_indices.append(int(q_idx))
                    q_targets.append(float(flex_ref))
                    q_weights.append(float(self.knee_flex_weight))
                if q_indices:
                    tasks.append(JointPostureTask(np.asarray(q_indices, dtype=int), np.asarray(q_targets, dtype=float), np.asarray(q_weights, dtype=float), self.q_to_v))
            for side_key, hand_fid, wrist_pose in (
                ("l", self.ids["l_hand"], l_wrist),
                ("r", self.ids["r_hand"], r_wrist),
            ):
                if wrist_pose is not None:
                    if torso_relative_arm_tracking:
                        wrist_torso_pose = l_wrist_torso if side_key == "l" else r_wrist_torso
                        tasks.append(FrameRelativePointTask(hand_fid, self.ids["torso"], np.zeros(3, dtype=float), np.zeros(3, dtype=float), np.asarray(wrist_torso_pose[:3, 3], dtype=float), self.stage1_wrist_position_weight))
                        R = _project_so3(np.asarray(wrist_torso_pose[:3, :3], dtype=float))
                        tasks.append(FrameRelativeAxisTask(hand_fid, self.ids["torso"], np.asarray([1.0, 0.0, 0.0], dtype=float), R[:, 0], wrist_axis_weights[0]))
                        tasks.append(FrameRelativeAxisTask(hand_fid, self.ids["torso"], np.asarray([0.0, 1.0, 0.0], dtype=float), R[:, 1], wrist_axis_weights[1]))
                        tasks.append(FrameRelativeAxisTask(hand_fid, self.ids["torso"], np.asarray([0.0, 0.0, 1.0], dtype=float), R[:, 2], wrist_axis_weights[2]))
                    else:
                        if source_dataset in {"HUMOTO", "GRAB"}:
                            scaled_local = torso_pose[:3,:3].T @ (np.asarray(targets[f"{side_key}_wrist_scaled_ref"])[:3,3]-torso_pose[:3,3])
                            tasks.append(_ContactAwareArmPositionTask(self.stage12_ik, hand_fid, self.ids["torso"], scaled_local, np.asarray(targets[f"{side_key}_wrist_ref"])[:3,3], targets[f"{side_key}_position_track_alpha"], self.stage1_wrist_position_weight))
                        else:
                            tasks.append(FramePositionTask(hand_fid, np.asarray(wrist_pose[:3, 3], dtype=float), self.stage1_wrist_position_weight))
                        R = _project_so3(np.asarray(wrist_pose[:3, :3], dtype=float))
                        tasks.append(FrameAxisTask(hand_fid, np.asarray([1.0, 0.0, 0.0], dtype=float), R[:, 0], wrist_axis_weights[0]))
                        tasks.append(FrameAxisTask(hand_fid, np.asarray([0.0, 1.0, 0.0], dtype=float), R[:, 1], wrist_axis_weights[1]))
                        tasks.append(FrameAxisTask(hand_fid, np.asarray([0.0, 0.0, 1.0], dtype=float), R[:, 2], wrist_axis_weights[2]))

            arm_comfort_idx = np.asarray(sorted(arm_q), dtype=int)
            arm_comfort_target = pin.neutral(self.model)[arm_comfort_idx].copy()
            hard_lo, hard_hi = self.q_lower[arm_comfort_idx], self.q_upper[arm_comfort_idx]
            finite = np.isfinite(hard_lo) & np.isfinite(hard_hi) & (hard_hi > hard_lo)
            arm_comfort_target[finite] = np.where((arm_comfort_target[finite] >= hard_lo[finite]) & (arm_comfort_target[finite] <= hard_hi[finite]), arm_comfort_target[finite], 0.5 * (hard_lo[finite] + hard_hi[finite]))
            arm_comfort_weights = np.asarray([1.20 if int(q_idx) in wrist_q else 0.03 if int(q_idx) in elbow_q or int(q_idx) in shoulder_q else 0.025 for q_idx in arm_comfort_idx], dtype=float)
            arm_comfort_task = _ArmJointMarginTask(self.stage12_ik, arm_comfort_idx, arm_comfort_target, arm_comfort_weights, self.arm_comfort_lower[arm_comfort_idx], self.arm_comfort_upper[arm_comfort_idx])
            tasks.append(arm_comfort_task)
            if q_prev is not None:
                previous_margins = np.r_[q_prev[arm_comfort_idx]-arm_comfort_task.lower, arm_comfort_task.upper-q_prev[arm_comfort_idx]]
                derivative = arm_comfort_task.cost * arm_comfort_task._coordinate_derivative(previous_margins)
                curvature = derivative[:len(arm_comfort_idx)]**2 + derivative[len(arm_comfort_idx):]**2
                tasks.append(JointPostureTask(arm_comfort_idx, q_prev[arm_comfort_idx], .5*curvature*BODY_CLEARANCE_CORRECTION_RESPONSE_S/frame_dt, self.q_to_v, wrap=False))

            if q_prev is not None:
                posture_idx = np.asarray([idx for idx in range(7, self.model.nq) if idx not in finger_q and idx not in arm_q], dtype=int)
                if posture_idx.size:
                    posture_w = np.full((posture_idx.size,), 0.045, dtype=float)
                    for local_i, q_idx in enumerate(posture_idx):
                        q_idx = int(q_idx)
                        if q_idx in leg_twist_q:
                            posture_w[local_i] = 1.2
                        elif q_idx in leg_q:
                            posture_w[local_i] = 0.16
                        elif q_idx in waist_q:
                            posture_w[local_i] = 0.12
                        elif q_idx in wrist_q:
                            posture_w[local_i] = 0.58
                        elif q_idx in elbow_q:
                            posture_w[local_i] = 0.42
                        elif q_idx in shoulder_q:
                            posture_w[local_i] = 0.38
                        elif q_idx in arm_q:
                            posture_w[local_i] = 0.34
                    tasks.append(JointPostureTask(
                        posture_idx,
                        q_prev[posture_idx],
                        posture_w,
                        self.q_to_v,
                    ))
            else:
                neutral = pin.neutral(self.model)
                posture_idx = np.asarray([idx for idx in range(7, self.model.nq) if idx not in finger_q and idx not in arm_q], dtype=int)
                if posture_idx.size:
                    tasks.append(JointPostureTask(posture_idx, neutral[posture_idx], np.full(posture_idx.size, 0.018), self.q_to_v))
            self._direct_foot_lift_debug = foot_lift_debug
            self._direct_foot_target_debug = foot_target_debug
            return tasks

        def _arm_secondary_task(task):
            return isinstance(task, (FramePositionTask, FrameRelativePointTask)) and task.frame_id in (self.ids["l_elbow"], self.ids["r_elbow"])

        self.stage12_ik.configuration.update(self.stage12_ik.pin_to_mj_q(np.asarray(q_seed, dtype=float)))
        exact_side_reference_q = q_prev if q_prev is not None else None
        body_object_contact_count = self._configure_stage1_object_collision(targets, self.stage12_ik.configuration, q_previous=exact_side_reference_q)
        macro_object_groups = {str(primitive.group) for primitive in self.stage1_collision_primitives}
        body_object_boundary = self.stage1_body_object_boundary if source_dataset in {"HUMOTO", "GRAB"} else None
        body_object_motion = None
        if body_object_boundary is not None:
            if q_prev is not None and body_object_boundary._objects:
                self.stage12_ik.configuration.update(self.stage12_ik.pin_to_mj_q(q_prev))
                body_object_motion = BodyObjectMotionLimit(body_object_boundary, self.stage12_ik.configuration)
            body_object_boundary.sync_objects()
            if body_object_motion is not None: body_object_motion.set_objects(body_object_boundary._objects)
            body_object_boundary.set_enabled_groups(body_object_boundary.groups if body_object_boundary._objects else ())
        body_object_limits = (body_object_boundary,) if body_object_boundary is not None and body_object_boundary._objects else ()
        self.stage12_ik.humoto_material_soft_task = None
        if source_dataset == "HUMOTO" and self.stage1_exact_object_collision_limit is not None and has_material_surface_pairs(self.stage1_exact_object_collision_limit):
            self.stage12_ik.humoto_material_soft_task = AcceptedStateMaterialSoftTask(self.stage1_exact_object_collision_limit, material_distance_scale=float(self.stage1_object_collision_limit.minimum_distance), material_priority=float(BODY_OBJECT_CLEARANCE_PRIORITY))
        active_object_collision_limit = self.stage1_object_collision_limit
        coarse_object_collision_limit = self.stage1_object_collision_proxy_limit if self.stage1_object_collision_proxy_limit is not None else active_object_collision_limit
        if coarse_object_collision_limit is not None:
            coarse_object_collision_limit.set_disabled_groups(())
        active_object_surface_groups: tuple[str, ...] = ()
        fine_object_surface_groups: tuple[str, ...] = ()
        ground_floor_z = _scalar("foot_floor_z", np.nan)
        if self.stage1_ground_collision_limit is not None:
            self.stage1_ground_collision_limit.set_floor_z(ground_floor_z)
        active_self_collision_limit = self.stage1_self_collision_limit
        active_macro_self_collision_limit = self.stage1_exact_self_collision_limit
        coarse_object_collision_tasks = []
        fine_object_collision_tasks = []
        body_collision_tasks = []
        arm_collision_tasks = []
        arm_object_collision_limit = self.stage1_arm_object_collision_limit if self.use_omomo_material_sdf else coarse_object_collision_limit
        if not torso_relative_arm_tracking:
            if self.stage1_arm_self_collision_limit is not None:
                arm_collision_tasks.append(PrimitiveSelfCollisionTask(self.stage1_arm_self_collision_limit))
            if self.stage1_arm_ground_collision_limit is not None:
                self.stage1_arm_ground_collision_limit.set_floor_z(ground_floor_z)
                arm_collision_tasks.append(PrimitiveGroundCollisionTask(self.stage1_arm_ground_collision_limit))
            if arm_object_collision_limit is not None and arm_object_collision_limit._objects:
                arm_collision_tasks.append(SDFObjectCollisionTask(arm_object_collision_limit, np.asarray([1.0 / STAGE1_OBJECT_COLLISION_DISTANCE_SCALE_M ** 2 if primitive.group in self.stage1_arm_collision_groups else 0.0 for primitive in arm_object_collision_limit.primitives]), normalize_groups=True))

        if active_macro_self_collision_limit is not None:
            body_collision_tasks.append(MujocoGeomSelfCollisionTask(active_macro_self_collision_limit, distance_scale=float(active_macro_self_collision_limit.detection_distance), target_margin=float(active_self_collision_limit.minimum_distance), physical_clearance=True))
        if self.stage1_ground_collision_limit is not None:
            body_collision_tasks.append(PrimitiveGroundCollisionTask(self.stage1_ground_collision_limit))
        if coarse_object_collision_limit is not None and coarse_object_collision_limit._objects:
            coarse_distance_scale = STAGE1_OBJECT_COLLISION_DISTANCE_SCALE_M
            coarse_object_collision_tasks.append(SDFObjectCollisionTask(coarse_object_collision_limit, np.asarray([1.0 / (coarse_distance_scale * coarse_distance_scale) if primitive.group in macro_object_groups else 0.0 for primitive in coarse_object_collision_limit.primitives], dtype=float), normalize_groups=True))

        ground_collision_limits = []
        if (
            self.stage1_ground_collision_limit is not None
            and np.isfinite(ground_floor_z)
        ):
            ground_collision_limits.append(self.stage1_ground_collision_limit)
        body_motion_limits = [body_object_motion] if body_object_motion is not None and len(body_object_motion.geom_ids) else []
        coarse_body_collision_limits = list(ground_collision_limits) + list(support_plane_limits) + body_motion_limits
        fine_body_collision_limits = list(ground_collision_limits) + list(support_plane_limits) + body_motion_limits
        if active_macro_self_collision_limit is not None:
            coarse_body_collision_limits.append(active_macro_self_collision_limit)
            fine_body_collision_limits.append(active_macro_self_collision_limit)
        coarse_object_collision_limits = (coarse_object_collision_limit,) if self.use_omomo_material_sdf and coarse_object_collision_limit is not None and coarse_object_collision_limit._objects else body_object_limits
        coarse_feasibility_limits = coarse_body_collision_limits + list(coarse_object_collision_limits)
        fine_object_collision_limits = list(body_object_limits)
        fine_collision_limits = list(fine_body_collision_limits)
        fine_feasibility_limits = list(fine_body_collision_limits)
        object_hard_collision_active = bool(coarse_object_collision_limits)
        object_soft_collision_active = bool(coarse_object_collision_tasks)

        q_collision_seed = np.asarray(q_prev if q_prev is not None else q_seed, dtype=float).copy()
        lafan_contact_seed_deltas = [np.asarray(frame_data["desired_xy"], dtype=float) - np.asarray(frame_data["previous_xy"], dtype=float) for side_key, frame_data in foot_lock_frame_data.items() if self._foot_xy_lock_state[side_key]["anchor_target_point_world"] is not None]
        if lafan_contact_seed_deltas:
            q_collision_seed[:2] += np.mean(np.concatenate(lafan_contact_seed_deltas, axis=0), axis=0)
        if q_prev is not None:
            q_lower[:3] = np.minimum(q_lower[:3], q_collision_seed[:3])
            q_upper[:3] = np.maximum(q_upper[:3], q_collision_seed[:3])
        data_pose_seed_used = False
        data_pose_seed_root_z = np.nan
        data_pose_seed_ground_margin = np.nan
        ground_seed_lift_z = 0.0
        ground_seed_translation_z = 0.0
        ground_pose_entered = bool(
            ground_episode_active
            and previous_ground_episode_w <= 0.5
        )
        data_pose_seed_needed = bool(prepare_data_pose and (ground_pose_entered or (ground_collision_limits and q_prev is None)))
        if data_pose_seed_needed:
            # Find the data-aligned branch with its existing soft object clearance,
            # before imposing collision inequalities. Starting Phase-I from the neutral leg pose can
            # otherwise select a distant, collision-free folded branch even
            # when the data-aligned branch is already feasible.
            for data_pose_pass in range(2):
                if data_pose_pass > 0 and not foot_lock_constraints:
                    q_collision_seed[:7] = q_seed[:7]
                data_pose_coarse = solve_body(q_collision_seed, tuple(_build_tasks()) + tuple(coarse_object_collision_tasks) + tuple(arm_collision_tasks), active_v_indices=active_v, q_lower=q_lower, q_upper=q_upper, max_iters=22, damping=3e-1, max_step=_max_step(fine=False), ftol=1e-6, solver="daqp", equality_constraints=foot_lock_constraints, equality_tolerance=FOOT_STATIONARY_XY_NUMERICAL_TOLERANCE_M + FOOT_STATIONARY_XY_COMPARISON_EPSILON_M, reuse_converted_tasks=True)
                data_pose_fine = solve_body(data_pose_coarse.x, tuple(_build_tasks()) + tuple(coarse_object_collision_tasks) + tuple(arm_collision_tasks), active_v_indices=active_v, q_lower=q_lower, q_upper=q_upper, max_iters=22, damping=2.5e-1, max_step=_max_step(fine=True), ftol=1e-7, solver="daqp", equality_constraints=foot_lock_constraints, equality_tolerance=FOOT_STATIONARY_XY_NUMERICAL_TOLERANCE_M + FOOT_STATIONARY_XY_COMPARISON_EPSILON_M, reuse_converted_tasks=True)
                q_collision_seed = np.asarray(data_pose_fine.x, dtype=float).copy()
            if q_prev is None and body_object_limits:
                source_pelvis = _point("pelvis_data")
                if source_pelvis is None: raise ValueError("Initial body-object placement requires the source pelvis position")
                # Start scene clearance on the source side of surfaces before fitting robot leg length.
                q_collision_seed[:3] += source_pelvis - np.asarray(pelvis_pose[:3, 3], dtype=float)
                q_lower[:3], q_upper[:3] = np.minimum(q_lower[:3], q_collision_seed[:3]), np.maximum(q_upper[:3], q_collision_seed[:3])
            data_pose_seed_used = True
            data_pose_seed_root_z = float(q_collision_seed[2])
        if ground_collision_limits:
            self.stage12_ik.configuration.update(
                self.stage12_ik.pin_to_mj_q(q_collision_seed)
            )
            initial_ground_margin = self.stage1_ground_collision_limit.minimum_margin(
                self.stage12_ik.configuration
            )
            data_pose_seed_ground_margin = float(initial_ground_margin)
            ground_seed_translation_z = max(0.0, float(-initial_ground_margin))
            if abs(ground_seed_translation_z) > 0.0:
                q_collision_seed[2] += ground_seed_translation_z
                ground_seed_lift_z = max(0.0, ground_seed_translation_z)
                q_upper[2] = max(float(q_upper[2]), float(q_collision_seed[2]))
                q_lower[2] = min(float(q_lower[2]), float(q_collision_seed[2]))
                self.stage12_ik.configuration.update(self.stage12_ik.pin_to_mj_q(q_collision_seed))
                restored_ground_margin = self.stage1_ground_collision_limit.minimum_margin(self.stage12_ik.configuration)
                if not np.isfinite(restored_ground_margin) or restored_ground_margin < -COLLISION_FEASIBILITY_COMPARISON_EPSILON_M:
                    raise RuntimeError("Root-height ground initialization did not restore nonlinear ground feasibility")
        if foot_lock_constraints:
            self.stage12_ik.configuration.update(self.stage12_ik.pin_to_mj_q(q_collision_seed))
            foot_lock_seed_error = max(float(np.max(np.abs(np.asarray(constraint.compute_error(self.stage12_ik.configuration), dtype=float)))) for constraint in foot_lock_constraints)
            if foot_lock_seed_error > FOOT_STATIONARY_XY_NUMERICAL_TOLERANCE_M + FOOT_STATIONARY_XY_COMPARISON_EPSILON_M:
                support_projection_v = _equality_projection_active_pin_velocity_indices(self.stage12_ik.mj_v_to_pin_v, foot_lock_constraints)
                support_projection = solve_body(
                    q_collision_seed,
                    (),
                    active_v_indices=support_projection_v,
                    q_lower=q_lower,
                    q_upper=q_upper,
                    max_iters=44,
                    damping=5e-1,
                    max_step=_max_step_for_indices(support_projection_v, fine=True),
                    ftol=1e-10,
                    solver="daqp",
                    extra_limits=tuple(fine_body_collision_limits),
                    feasibility_limits=tuple(fine_body_collision_limits),
                    feasibility_tolerance=STAGE1_HARD_COLLISION_NUMERICAL_TOLERANCE_M,
                    equality_constraints=foot_lock_constraints,
                    equality_tolerance=FOOT_STATIONARY_XY_NUMERICAL_TOLERANCE_M + FOOT_STATIONARY_XY_COMPARISON_EPSILON_M,
                )
                if not np.all(np.isfinite(support_projection.x)):
                    raise RuntimeError(f"Stationary-foot and Macro-body feasibility initialization produced non-finite joints: {support_projection.message}")
                if not support_projection.success:
                    quality_violations.append({"kind": "stationary_foot_body_feasibility_initialization", "solver_message": str(support_projection.message)})
                q_collision_seed = np.asarray(support_projection.x, dtype=float).copy()
        if support_plane_limits:
            if active_macro_self_collision_limit is not None:
                active_macro_self_collision_limit.reset_physical_targets()
            self.stage12_ik.configuration.update(self.stage12_ik.pin_to_mj_q(q_collision_seed))
            support_plane_initial_margins = {side_key: float(self.stage1_support_plane_limits[side_key].minimum_margin(self.stage12_ik.configuration)) for side_key in ("l", "r") if support_plane_active[side_key]}
            violated_support_plane_limits = tuple(self.stage1_support_plane_limits[side_key] for side_key, margin in support_plane_initial_margins.items() if margin < -(STAGE1_HARD_COLLISION_NUMERICAL_TOLERANCE_M + COLLISION_FEASIBILITY_COMPARISON_EPSILON_M))
            if violated_support_plane_limits:
                support_plane_phase_one_hard_limits = tuple(limit for limit in fine_body_collision_limits if not any(limit is violated for violated in violated_support_plane_limits))
                support_plane_phase_one = solve_body(
                    q_collision_seed,
                    tuple(PrimitiveGroundCollisionTask(limit) for limit in violated_support_plane_limits),
                    active_v_indices=active_v,
                    q_lower=q_lower,
                    q_upper=q_upper,
                    max_iters=44,
                    damping=5e-1,
                    max_step=_max_step(fine=True),
                    ftol=1e-10,
                    solver="daqp",
                    extra_limits=support_plane_phase_one_hard_limits,
                    feasibility_limits=support_plane_phase_one_hard_limits,
                    termination_feasibility_limits=violated_support_plane_limits,
                    feasibility_tolerance=STAGE1_HARD_COLLISION_NUMERICAL_TOLERANCE_M,
                    equality_constraints=foot_lock_constraints,
                    equality_tolerance=FOOT_STATIONARY_XY_NUMERICAL_TOLERANCE_M + FOOT_STATIONARY_XY_COMPARISON_EPSILON_M,
                    reuse_converted_tasks=True,
                )
                if not np.all(np.isfinite(support_plane_phase_one.x)):
                    raise RuntimeError(f"Support-plane collision Phase-I produced non-finite joints: {support_plane_phase_one.message}")
                if not support_plane_phase_one.success:
                    quality_violations.append({"kind": "support_plane_collision_phase_one", "solver_message": str(support_plane_phase_one.message)})
                q_collision_seed = np.asarray(support_plane_phase_one.x, dtype=float).copy()
        if active_macro_self_collision_limit is not None:
            active_macro_self_collision_limit.reset_physical_targets()
            self.stage12_ik.configuration.update(self.stage12_ik.pin_to_mj_q(q_collision_seed))
            if active_macro_self_collision_limit.minimum_margin(self.stage12_ik.configuration) < -(STAGE1_HARD_COLLISION_NUMERICAL_TOLERANCE_M + COLLISION_FEASIBILITY_COMPARISON_EPSILON_M):
                collision_phase_one_hard_limits = tuple(limit for limit in fine_body_collision_limits if limit is not active_macro_self_collision_limit)
                collision_phase_one = solve_body(
                    q_collision_seed,
                    (MujocoGeomSelfCollisionTask(active_macro_self_collision_limit, distance_scale=float(active_macro_self_collision_limit.detection_distance), physical_clearance=True),),
                    active_v_indices=active_v,
                    q_lower=q_lower,
                    q_upper=q_upper,
                    max_iters=44,
                    damping=5e-1,
                    max_step=_max_step(fine=True),
                    ftol=1e-10,
                    solver="daqp",
                    extra_limits=collision_phase_one_hard_limits,
                    feasibility_limits=collision_phase_one_hard_limits,
                    termination_feasibility_limits=tuple(fine_body_collision_limits),
                    feasibility_tolerance=STAGE1_HARD_COLLISION_NUMERICAL_TOLERANCE_M,
                    equality_constraints=foot_lock_constraints,
                    equality_tolerance=FOOT_STATIONARY_XY_NUMERICAL_TOLERANCE_M + FOOT_STATIONARY_XY_COMPARISON_EPSILON_M,
                    reuse_converted_tasks=True,
                )
                if not np.all(np.isfinite(collision_phase_one.x)):
                    raise RuntimeError(f"Macro-body collision Phase-I produced non-finite joints: {collision_phase_one.message}")
                if not collision_phase_one.success:
                    quality_violations.append({"kind": "macro_body_collision_phase_one", "solver_message": str(collision_phase_one.message)})
                q_collision_seed = np.asarray(collision_phase_one.x, dtype=float).copy()
        object_recovery_report = {}
        coarse_collision_limits = list(coarse_body_collision_limits) + list(coarse_object_collision_limits)
        def _restore_stage1_object_feasibility(q_candidate: np.ndarray) -> tuple[np.ndarray, dict]:
            q_candidate = np.asarray(q_candidate, dtype=float).copy()
            if not fine_object_collision_limits:
                return q_candidate, {"active": False, "initial_min_margin_m": np.inf, "final_min_margin_m": np.inf, "solver_success": True, "solver_message": "not required"}
            self.stage12_ik.configuration.update(self.stage12_ik.pin_to_mj_q(q_candidate))
            initial_margins = np.asarray([limit.minimum_margin(self.stage12_ik.configuration) for limit in fine_object_collision_limits], dtype=float)
            initial_min_margin = float(np.min(initial_margins)) if initial_margins.size else np.inf
            if all(margin >= -(float(limit.nonlinear_feasibility_tolerance if limit.nonlinear_feasibility_tolerance is not None else STAGE1_HARD_COLLISION_NUMERICAL_TOLERANCE_M) + COLLISION_FEASIBILITY_COMPARISON_EPSILON_M) for limit, margin in zip(fine_object_collision_limits, initial_margins)):
                return q_candidate, {"active": False, "initial_min_margin_m": initial_min_margin, "final_min_margin_m": initial_min_margin, "solver_success": True, "solver_message": "already feasible"}
            collision_tasks = tuple(MujocoGeomObjectCollisionTask(limit, penetration_tolerance=0.0, transition_distance=BODY_OBJECT_EXACT_SOFT_TRANSITION_M, distance_scale=BODY_OBJECT_EXACT_SOFT_DISTANCE_SCALE_M) if limit is body_object_boundary else SDFObjectCollisionTask(limit, np.full((len(limit.primitives),), 1.0 / (STAGE1_OBJECT_COLLISION_DISTANCE_SCALE_M ** 2), dtype=float), normalize_groups=True) for limit in fine_object_collision_limits)
            if body_object_limits:
                collision_tasks += (_MacroClearanceMotionTask(self.stage12_ik._convert_tasks(_build_tasks(), self.stage12_ik.pin_to_mj_q(q_candidate)), free_v_indices=self.stage12_ik.pin_v_to_mj_v[:3] if q_prev is None else ()),)
            recovery_lower, recovery_upper = q_lower.copy(), q_upper.copy()
            if body_object_limits and q_prev is None:
                recovery_lower[:3], recovery_upper[:3] = -np.inf, np.inf
            recovery_solve_limits = tuple(limit for limit in fine_collision_limits if not any(limit is object_limit for object_limit in fine_object_collision_limits))
            recovery_strict_limits = tuple(limit for limit in fine_feasibility_limits if not any(limit is object_limit for object_limit in fine_object_collision_limits))
            phase_one = solve_body(
                q_candidate,
                collision_tasks,
                active_v_indices=active_v,
                q_lower=recovery_lower,
                q_upper=recovery_upper,
                max_iters=None if body_object_limits else 44,
                damping=5e-1,
                max_step=_max_step(fine=True),
                ftol=1e-10,
                solver="daqp",
                extra_limits=recovery_solve_limits,
                feasibility_limits=recovery_strict_limits,
                termination_feasibility_limits=tuple(fine_object_collision_limits),
                feasibility_tolerance=STAGE1_HARD_COLLISION_NUMERICAL_TOLERANCE_M,
                equality_constraints=foot_lock_constraints,
                equality_tolerance=FOOT_STATIONARY_XY_NUMERICAL_TOLERANCE_M + FOOT_STATIONARY_XY_COMPARISON_EPSILON_M,
                reuse_converted_tasks=True,
            )
            if not np.all(np.isfinite(phase_one.x)):
                raise RuntimeError(f"Stage1 object collision Phase-I produced non-finite joints: {phase_one.message}")
            q_restored = np.asarray(phase_one.x, dtype=float).copy()
            self.stage12_ik.configuration.update(self.stage12_ik.pin_to_mj_q(q_restored))
            final_margins = np.asarray([limit.minimum_margin(self.stage12_ik.configuration) for limit in fine_object_collision_limits], dtype=float)
            final_min_margin = float(np.min(final_margins)) if final_margins.size else np.inf
            if not phase_one.success: quality_violations.append({"kind": "macro_body_object_recovery", "initial_min_margin_m": initial_min_margin, "final_min_margin_m": final_min_margin, "solver_message": str(phase_one.message)})
            return q_restored, {"active": True, "initial_min_margin_m": initial_min_margin, "final_min_margin_m": final_min_margin, "solver_success": bool(phase_one.success), "solver_message": str(phase_one.message), "solver_iteration_count": int(phase_one.nit)}

        if body_object_limits:
            q_collision_seed, object_recovery_report["initial_feasibility_phase_one"] = _restore_stage1_object_feasibility(q_collision_seed)
            q_lower[:] = np.minimum(q_lower, q_collision_seed)
            q_upper[:] = np.maximum(q_upper, q_collision_seed)
        if body_object_limits:
            surface_groups = {str(primitive.group) for primitive in self.stage1_object_collision_limit.primitives}
            active_object_surface_groups = fine_object_surface_groups = tuple(sorted(surface_groups & macro_object_groups))
            self.stage1_object_collision_limit.set_disabled_groups(surface_groups - set(fine_object_surface_groups))
            if self.stage1_object_collision_proxy_limit is not None: self.stage1_object_collision_proxy_limit.set_disabled_groups(fine_object_surface_groups)
            self.stage1_exact_object_collision_limit.set_enabled_groups(fine_object_surface_groups)
            distance_scale = float(self.stage1_object_collision_limit.minimum_distance)
            fine_object_collision_tasks.append(SDFObjectCollisionTask(self.stage1_object_collision_limit, np.asarray([BODY_OBJECT_CLEARANCE_PRIORITY / (distance_scale * distance_scale) if primitive.group in macro_object_groups else 0.0 for primitive in self.stage1_object_collision_limit.primitives], dtype=float)))
            fine_object_collision_tasks.append(MujocoGeomObjectCollisionTask(body_object_boundary, penetration_tolerance=BODY_OBJECT_EXACT_SOFT_PENETRATION_TOLERANCE_M, transition_distance=BODY_OBJECT_EXACT_SOFT_TRANSITION_M, distance_scale=BODY_OBJECT_EXACT_SOFT_DISTANCE_SCALE_M))
        coarse_self_collision_margin = np.inf
        coarse = solve_body(
            q_collision_seed,
            tuple(_build_tasks()) + tuple(body_collision_tasks) + tuple(arm_collision_tasks) + tuple(fine_object_collision_tasks if body_object_limits else coarse_object_collision_tasks),
            active_v_indices=active_v,
            q_lower=q_lower,
            q_upper=q_upper,
            max_iters=22,
            damping=3e-1,
            max_step=_max_step(fine=False),
            ftol=1e-6,
            solver="daqp",
            extra_limits=tuple(coarse_collision_limits),
            feasibility_limits=tuple(coarse_feasibility_limits),
            feasibility_tolerance=STAGE1_HARD_COLLISION_NUMERICAL_TOLERANCE_M,
            equality_constraints=foot_lock_constraints,
            equality_tolerance=FOOT_STATIONARY_XY_NUMERICAL_TOLERANCE_M + FOOT_STATIONARY_XY_COMPARISON_EPSILON_M,
            reuse_converted_tasks=True,
            require_cost_decrease=not torso_relative_arm_tracking,
        )
        if not body_object_limits:
            active_object_surface_groups = self._select_stage1_object_collision_geometry(coarse.x)
            if coarse_object_collision_limit is not None and coarse_object_collision_limit._objects:
                if self.stage1_exact_object_collision_limit is not None:
                    if self.stage1_object_collision_limit is not None:
                        surface_groups = {str(primitive.group) for primitive in self.stage1_object_collision_limit.primitives}
                        fine_object_surface_groups = tuple(sorted(surface_groups & set(active_object_surface_groups)))
                        self.stage1_object_collision_limit.set_disabled_groups(surface_groups - set(fine_object_surface_groups))
                        if fine_object_surface_groups:
                            distance_scale = float(self.stage1_object_collision_limit.minimum_distance)
                            fine_object_collision_tasks.append(SDFObjectCollisionTask(self.stage1_object_collision_limit, np.asarray([BODY_OBJECT_CLEARANCE_PRIORITY / (distance_scale * distance_scale) if primitive.group in macro_object_groups else 0.0 for primitive in self.stage1_object_collision_limit.primitives], dtype=float)))
                            self.stage1_exact_object_collision_limit.set_enabled_groups(fine_object_surface_groups)
                            fine_object_collision_tasks.append(MujocoGeomObjectCollisionTask(self.stage1_exact_object_collision_limit, penetration_tolerance=BODY_OBJECT_EXACT_SOFT_PENETRATION_TOLERANCE_M, transition_distance=BODY_OBJECT_EXACT_SOFT_TRANSITION_M, distance_scale=BODY_OBJECT_EXACT_SOFT_DISTANCE_SCALE_M, surface_broadphase=self.stage1_object_collision_limit))
                elif self.stage1_object_collision_proxy_limit is None:
                    fine_object_collision_limits = [active_object_collision_limit]
                else:
                    fine_object_collision_limits = [self.stage1_object_collision_proxy_limit] + ([self.stage1_object_collision_limit] if active_object_surface_groups else [])
        fine_collision_limits = list(fine_body_collision_limits) + list(fine_object_collision_limits)
        fine_feasibility_limits = list(fine_body_collision_limits) + list(fine_object_collision_limits)
        object_hard_collision_active = bool(fine_object_collision_limits)
        object_soft_collision_active = bool(fine_object_collision_tasks)
        fine_seed, object_phase_one_report = _restore_stage1_object_feasibility(coarse.x)
        q_lower[:] = np.minimum(q_lower, fine_seed)
        q_upper[:] = np.maximum(q_upper, fine_seed)
        object_recovery_report["feasibility_phase_one"] = object_phase_one_report
        fine_seed_source = "material_sdf_phase_one" if bool(object_phase_one_report["active"]) else "coarse"
        if active_self_collision_limit is not None:
            self.stage12_ik.configuration.update(self.stage12_ik.pin_to_mj_q(fine_seed))
            coarse_self_collision_margin = active_self_collision_limit.minimum_margin(self.stage12_ik.configuration)
        fine_seed_self_collision_margin = float(coarse_self_collision_margin)
        solution = solve_body(
            fine_seed,
            tuple(_build_tasks()) + tuple(body_collision_tasks) + tuple(arm_collision_tasks) + tuple(fine_object_collision_tasks),
            active_v_indices=active_v,
            q_lower=q_lower,
            q_upper=q_upper,
            max_iters=30,
            damping=2.5e-1,
            max_step=_max_step(fine=True),
            ftol=1e-5,
            solver="daqp",
            extra_limits=tuple(fine_collision_limits),
            feasibility_limits=tuple(fine_feasibility_limits),
            feasibility_tolerance=STAGE1_HARD_COLLISION_NUMERICAL_TOLERANCE_M,
            equality_constraints=foot_lock_constraints,
            equality_tolerance=FOOT_STATIONARY_XY_NUMERICAL_TOLERANCE_M + FOOT_STATIONARY_XY_COMPARISON_EPSILON_M,
            reuse_converted_tasks=True,
            require_cost_decrease=not torso_relative_arm_tracking,
        )
        q_out = np.asarray(solution.x, dtype=float).copy()
        lafan_contact_closure_active = False
        lafan_contact_closure_xy = np.zeros((2,), dtype=float)
        lafan_contact_closure_residuals = []
        for side_key, frame_data in foot_lock_frame_data.items():
            if self._foot_xy_lock_state[side_key]["anchor_target_point_world"] is None:
                continue
            current_points = self.stage12_ik.frame_points_world(q_out, self.ids[f"{side_key}_foot"], self._foot_xy_lock_local_offsets(side_key, str(self._foot_xy_lock_state[side_key]["point_mode"])))
            lafan_contact_closure_residuals.append(np.asarray(frame_data["desired_xy"], dtype=float) - np.asarray(current_points[:, :2], dtype=float))
        if lafan_contact_closure_residuals:
            lafan_contact_closure_xy = np.mean(np.concatenate(lafan_contact_closure_residuals, axis=0), axis=0)
            q_out[:2] += lafan_contact_closure_xy
            lafan_contact_closure_active = True
        arm_solution = None
        arm_configuration_report = {"active": False}
        arm_owned_q = np.asarray(self.arm_q_indices_l + self.arm_q_indices_r, dtype=int)
        arm_descriptors = []
        for task in _build_tasks():
            if isinstance(task, (_ArmJointMarginTask, _ContactAwareArmPositionTask)) or _arm_secondary_task(task) or isinstance(task, (FramePositionTask, FrameAxisTask, FrameRelativePointTask, FrameRelativeAxisTask)) and task.frame_id in (self.ids["l_hand"], self.ids["r_hand"]):
                arm_descriptors.append(task)
            elif isinstance(task, JointPostureTask):
                selection = np.isin(task.q_indices, arm_owned_q)
                if np.any(selection):
                    arm_descriptors.append(JointPostureTask(np.asarray(task.q_indices)[selection], np.asarray(task.target)[selection], np.broadcast_to(task.weights, np.asarray(task.q_indices).shape)[selection], task.q_to_v, wrap=task.wrap))
        q_before_arm = q_out.copy()
        arm_solution = _solve_macro_arm_configuration(self.stage12_ik, q_before_arm, tuple(arm_descriptors) + tuple(body_collision_tasks if torso_relative_arm_tracking else arm_collision_tasks), arm_q_indices=arm_owned_q, active_v_indices=self._qidx_to_vidx(arm_owned_q), q_lower=self.q_lower, q_upper=self.q_upper, feasibility_limits=tuple(fine_feasibility_limits) if torso_relative_arm_tracking else (), damping=2.5e-1, arm_bend_domain=self.arm_bend_domain)
        q_out = np.asarray(arm_solution.x, dtype=float).copy()
        non_arm_q = np.setdiff1d(np.arange(self.model.nq), arm_owned_q)
        if not np.array_equal(q_out[non_arm_q], q_before_arm[non_arm_q]):
            raise RuntimeError("Macro arm solve modified a non-arm configuration")
        arm_configuration_report = {"active": True, "solver_success": bool(arm_solution.success), "solver_message": str(arm_solution.message), "solver_iterations": int(arm_solution.nit), "non_arm_max_change": 0.0, "q_before_arm_solve": q_before_arm, "q_after_arm_solve": q_out.copy()}
        if not arm_solution.success:
            quality_violations.append({"kind": "macro_arm_configuration", "solver_message": str(arm_solution.message)})
        fine_exact_validation_report = {"active": False, "min_margin_m": np.inf, "near_row_indices": (), "near_row_labels": (), "penetrating_row_indices": (), "penetrating_row_labels": ()}
        if body_object_limits:
            self.stage12_ik.configuration.update(self.stage12_ik.pin_to_mj_q(q_out))
            margins = body_object_boundary.margins(self.stage12_ik.configuration)
            near_rows = body_object_boundary._enabled_row_indices[margins[body_object_boundary._enabled_row_indices] < body_object_boundary.detection_distance]
            penetrating_rows = near_rows[margins[near_rows] < -(STAGE1_HARD_COLLISION_NUMERICAL_TOLERANCE_M + COLLISION_FEASIBILITY_COMPARISON_EPSILON_M)]
            fine_exact_validation_report = {"active": True, "min_margin_m": float(np.min(margins[body_object_boundary._enabled_row_indices])), "near_row_indices": tuple(int(row) for row in near_rows), "near_row_labels": tuple(body_object_boundary.row_label(int(row)) for row in near_rows), "penetrating_row_indices": tuple(int(row) for row in penetrating_rows), "penetrating_row_labels": tuple(body_object_boundary.row_label(int(row)) for row in penetrating_rows)}
            if penetrating_rows.size:
                quality_violations.append({"kind": "body_object_collision", "margin_m": fine_exact_validation_report["min_margin_m"], "pairs": fine_exact_validation_report["penetrating_row_labels"]})
            fine_exact_validation_report["output_penetration_limit_m"] = STAGE1_BODY_OBJECT_OUTPUT_PENETRATION_LIMIT_M
            if fine_exact_validation_report["min_margin_m"] < -(STAGE1_BODY_OBJECT_OUTPUT_PENETRATION_LIMIT_M + COLLISION_FEASIBILITY_COMPARISON_EPSILON_M):
                raise RuntimeError(f"Stage1 body-object output exceeds 20 mm penetration: margin_m={fine_exact_validation_report['min_margin_m']}, pairs={fine_exact_validation_report['penetrating_row_labels']}")
        self.stage12_ik.configuration.update(self.stage12_ik.pin_to_mj_q(q_out))
        self_collision_stats = {}
        ground_collision_stats = {}
        support_plane_stats = {}
        object_collision_stats = {}
        if (
            active_self_collision_limit is not None
            or self.stage1_ground_collision_limit is not None
            or self.stage1_object_collision_limit is not None
            or foot_lock_constraints
        ):
            self.stage12_ik.configuration.update(self.stage12_ik.pin_to_mj_q(q_out))
        foot_lock_stats = {
            side_key: {
                "requested": bool(foot_lock_requested[side_key]),
                "active": False,
                "episode_id": -1,
                "point_mode": None,
                "max_speed_mps": 0.0,
                "target_motion_m": 0.0,
                "target_relative_error_m": 0.0,
                "target_xy": np.full((2,), np.nan, dtype=float),
                "source_target_point_world": None if foot_lock_target_point[side_key] is None else np.asarray(foot_lock_target_point[side_key], dtype=float).copy(),
                "continuity_offset_xy": np.full((2,), np.nan, dtype=float),
                "support_ground_gap_m": np.nan,
            }
            for side_key in ("l", "r")
        }
        for side_key in foot_lock_constraints_by_side:
            lock_state = self._foot_xy_lock_state[side_key]
            current_points = self.stage12_ik.frame_points_world(
                q_out,
                self.ids[f"{side_key}_foot"],
                self._foot_xy_lock_local_offsets(
                    side_key,
                    str(lock_state["point_mode"]),
                ),
            )
            frame_data = foot_lock_frame_data[side_key]
            previous_xy = np.asarray(
                frame_data["previous_xy"],
                dtype=float,
            )
            desired_xy = np.asarray(
                frame_data["desired_xy"],
                dtype=float,
            )
            point_speed = (
                np.linalg.norm(current_points[:, :2] - previous_xy, axis=1)
                / frame_dt
            )
            target_relative_error = np.linalg.norm(
                current_points[:, :2] - desired_xy,
                axis=1,
            )
            max_speed = float(np.max(point_speed))
            max_target_relative_error = float(
                np.max(target_relative_error)
            )
            max_target_component_error = float(max(
                (
                    np.max(np.abs(np.asarray(
                        constraint.compute_error(
                            self.stage12_ik.configuration
                        ),
                        dtype=float,
                    )))
                    for constraint in foot_lock_constraints_by_side[
                        side_key
                    ]
                ),
                default=0.0,
            ))
            support_floor_z = _support_floor_z(side_key)
            support_ground_gap = (
                float(np.min(current_points[:, 2]) - support_floor_z)
                if np.isfinite(support_floor_z)
                else np.nan
            )
            foot_lock_stats[side_key] = {
                "requested": True,
                "active": True,
                "episode_id": int(
                    self._foot_xy_lock_state[side_key]["episode_id"]
                ),
                "point_mode": str(
                    self._foot_xy_lock_state[side_key]["point_mode"]
                ),
                "max_speed_mps": max_speed,
                "target_motion_m": float(frame_data["target_motion_m"]),
                "target_relative_error_m": max_target_relative_error,
                "target_xy": np.asarray(desired_xy[0], dtype=float).copy(),
                "source_target_point_world": None if foot_lock_target_point[side_key] is None else np.asarray(foot_lock_target_point[side_key], dtype=float).copy(),
                "continuity_offset_xy": np.asarray(lock_state["target_correction_xy"], dtype=float).copy(),
                "support_ground_gap_m": support_ground_gap,
            }
            if max_target_component_error > (
                FOOT_STATIONARY_XY_NUMERICAL_TOLERANCE_M
                + FOOT_STATIONARY_XY_COMPARISON_EPSILON_M
            ):
                quality_violations.append({
                    "kind": "stationary_foot_planar_equality",
                    "side": str(side_key),
                    "episode_id": int(self._foot_xy_lock_state[side_key]["episode_id"]),
                    "error_m": float(max_target_component_error),
                })
        quality_self_collision_limits = [active_macro_self_collision_limit] if active_macro_self_collision_limit is not None else []
        if quality_self_collision_limits:
            self_collision_reports = []
            for self_collision_limit in quality_self_collision_limits:
                self_collision_limit.compute_qp_inequalities(self.stage12_ik.configuration, self.stage12_ik.dt)
                self_collision_reports.append(dict(self_collision_limit.last_stats))
            finite_self_collision_reports = [report for report in self_collision_reports if np.isfinite(float(report.get("min_margin_m", np.nan)))]
            self_collision_stats = min(finite_self_collision_reports, key=lambda report: float(report["min_margin_m"])) if finite_self_collision_reports else self_collision_reports[0]
            min_self_margin = float(
                self_collision_stats.get("min_margin_m", np.nan)
            )
            if (
                np.isfinite(min_self_margin)
                and min_self_margin < -(
                    STAGE1_HARD_COLLISION_NUMERICAL_TOLERANCE_M
                    + COLLISION_FEASIBILITY_COMPARISON_EPSILON_M
                )
            ):
                quality_violations.append({
                    "kind": "self_collision",
                    "margin_m": float(min_self_margin),
                    "pair": self_collision_stats.get("closest_violation_pair", None),
                })
        if ground_collision_limits:
            self.stage1_ground_collision_limit.compute_qp_inequalities(
                self.stage12_ik.configuration,
                self.stage12_ik.dt,
            )
            ground_collision_stats = dict(
                self.stage1_ground_collision_limit.last_stats
            )
            min_ground_clearance = float(
                ground_collision_stats.get("min_clearance_m", np.nan)
            )
            if (
                np.isfinite(min_ground_clearance)
                and min_ground_clearance < -(
                    STAGE1_HARD_COLLISION_NUMERICAL_TOLERANCE_M
                    + COLLISION_FEASIBILITY_COMPARISON_EPSILON_M
                )
            ):
                quality_violations.append({
                    "kind": "body_ground_collision",
                    "clearance_m": float(min_ground_clearance),
                    "sample": ground_collision_stats.get("closest_sample", None),
                })
        pelvis_ground_clearance = np.nan
        pelvis_ground_friction_acquired = False
        if pelvis_ground_friction_requested:
            if self.stage1_ground_collision_limit is None:
                raise RuntimeError("Pelvis ground support requires Stage1 ground collision geometry")
            pelvis_ground_clearance = self.stage1_ground_collision_limit.minimum_group_clearance(self.stage12_ik.configuration, "pelvis")
            if not self._pelvis_ground_friction_active and pelvis_ground_clearance <= STAGE1_HARD_COLLISION_NUMERICAL_TOLERANCE_M + COLLISION_FEASIBILITY_COMPARISON_EPSILON_M:
                self._pelvis_ground_friction_active = True
                pelvis_ground_friction_acquired = True
        for side_key in ("l", "r"):
            support_limit = self.stage1_support_plane_limits[side_key]
            if not support_plane_active[side_key]:
                support_plane_stats[side_key] = {"active": False, "floor_z_m": float(_support_floor_z(side_key)), "min_clearance_m": np.nan}
                continue
            support_limit.compute_qp_inequalities(self.stage12_ik.configuration, self.stage12_ik.dt)
            side_stats = {"active": True, **dict(support_limit.last_stats)}
            support_plane_stats[side_key] = side_stats
            min_support_clearance = float(side_stats.get("min_clearance_m", np.nan))
            if np.isfinite(min_support_clearance) and min_support_clearance < -(STAGE1_HARD_COLLISION_NUMERICAL_TOLERANCE_M + COLLISION_FEASIBILITY_COMPARISON_EPSILON_M):
                quality_violations.append({"kind": "foot_support_plane_collision", "side": str(side_key), "clearance_m": min_support_clearance, "sample": side_stats.get("closest_sample", None)})
        object_margin = np.nan
        object_collision_proxy_stats = {}
        object_clearance_sample_stats = {}
        object_collision_reports = []
        report_limits = (("surface", self.stage1_object_collision_limit),) if self.stage1_object_collision_proxy_limit is None else (("capsule", self.stage1_object_collision_proxy_limit),) + ((("surface", self.stage1_object_collision_limit),) if active_object_surface_groups else ())
        for geometry_mode, object_limit in tuple((mode, limit) for mode, limit in report_limits if limit is not None):
            object_limit.compute_error(self.stage12_ik.configuration)
            stats = dict(object_limit.last_stats)
            margin = float(stats.get("min_constraint_margin_m", np.nan)) if self.use_omomo_material_sdf else np.nan
            object_collision_reports.append((geometry_mode, margin, stats))
            if geometry_mode == "capsule":
                object_collision_proxy_stats = stats
        if object_collision_reports:
            object_clearance_sample_stats = object_collision_reports[-1][2]
            object_collision_stats = object_clearance_sample_stats
            if self.use_omomo_material_sdf:
                finite_reports = tuple(report for report in object_collision_reports if np.isfinite(report[1]))
                if finite_reports:
                    _, object_margin, object_collision_stats = min(finite_reports, key=lambda report: report[1])
                if object_margin < -(OMOMO_MATERIAL_SDF_NUMERICAL_TOLERANCE_M + COLLISION_FEASIBILITY_COMPARISON_EPSILON_M):
                    quality_violations.append({
                        "kind": "body_object_material_sdf",
                        "margin_m": float(object_margin),
                        "closest_primitive": object_collision_stats.get("closest_primitive", None),
                    })
        object_exact_margin = float(fine_exact_validation_report["min_margin_m"]) if body_object_limits else np.nan
        def _wrist_capture_mm(q_eval):
            pin.forwardKinematics(self.model, self.data, q_eval)
            pin.updateFramePlacements(self.model, self.data)
            out = {}
            for side_key, hand_fid, wrist_pose in (
                ("l", self.ids["l_hand"], l_wrist),
                ("r", self.ids["r_hand"], r_wrist),
            ):
                p_hand = np.asarray(self.data.oMf[hand_fid].translation, dtype=float)
                val = 0.0
                if wrist_pose is not None:
                    val = max(val, 1000.0 * float(np.linalg.norm(p_hand - np.asarray(wrist_pose[:3, 3], dtype=float))))
                out[side_key] = float(val)
            return out

        def _wrist_orientation_capture_deg(q_eval):
            pin.forwardKinematics(self.model, self.data, q_eval)
            pin.updateFramePlacements(self.model, self.data)
            out = {}
            for side_key, hand_fid, wrist_pose in (
                ("l", self.ids["l_hand"], l_wrist),
                ("r", self.ids["r_hand"], r_wrist),
            ):
                val = 0.0
                if wrist_pose is not None:
                    R_actual = np.asarray(self.data.oMf[hand_fid].rotation, dtype=float)
                    R_target = _project_so3(np.asarray(wrist_pose[:3, :3], dtype=float))
                    axis_err = [
                        float(np.degrees(np.arccos(np.clip(float(np.dot(R_actual[:, i], R_target[:, i])), -1.0, 1.0))))
                        for i in range(3)
                    ]
                    val = max(axis_err)
                out[side_key] = float(val)
            return out

        def _torso_relative_arm_capture(q_eval):
            pin.forwardKinematics(self.model, self.data, q_eval)
            pin.updateFramePlacements(self.model, self.data)
            torso_actual = self.data.oMf[self.ids["torso"]]
            torso_actual_R = np.asarray(torso_actual.rotation, dtype=float)
            torso_actual_p = np.asarray(torso_actual.translation, dtype=float)
            torso_target_R = np.asarray(torso_pose[:3, :3], dtype=float)
            torso_target_p = np.asarray(torso_pose[:3, 3], dtype=float)
            wrist_position_mm = {}
            wrist_orientation_deg = {}
            for side_key, hand_fid, wrist_pose, wrist_torso_pose in (("l", self.ids["l_hand"], l_wrist, l_wrist_torso), ("r", self.ids["r_hand"], r_wrist, r_wrist_torso)):
                hand_actual = self.data.oMf[hand_fid]
                if wrist_pose is None:
                    wrist_position_mm[side_key] = np.nan
                    wrist_orientation_deg[side_key] = np.nan
                else:
                    actual_local_p = torso_actual_R.T @ (np.asarray(hand_actual.translation, dtype=float) - torso_actual_p)
                    target_local_p = np.asarray(wrist_torso_pose[:3, 3], dtype=float) if torso_relative_arm_tracking else torso_target_R.T @ (np.asarray(wrist_pose[:3, 3], dtype=float) - torso_target_p)
                    wrist_position_mm[side_key] = 1000.0 * float(np.linalg.norm(actual_local_p - target_local_p))
                    actual_local_R = torso_actual_R.T @ np.asarray(hand_actual.rotation, dtype=float)
                    target_local_R = _project_so3(np.asarray(wrist_torso_pose[:3, :3], dtype=float)) if torso_relative_arm_tracking else torso_target_R.T @ _project_so3(np.asarray(wrist_pose[:3, :3], dtype=float))
                    wrist_orientation_deg[side_key] = max(float(np.degrees(np.arccos(np.clip(float(np.dot(actual_local_R[:, axis_idx], target_local_R[:, axis_idx])), -1.0, 1.0)))) for axis_idx in range(3))
            return wrist_position_mm, wrist_orientation_deg

        wrist_capture = _wrist_capture_mm(q_out)
        wrist_orientation_capture = _wrist_orientation_capture_deg(q_out)
        wrist_torso_relative_capture, wrist_torso_relative_orientation_capture = _torso_relative_arm_capture(q_out)
        temporal_continuity = {"active": bool(q_prev is not None), "joint_max_step_deg": 0.0, "joint_max_step_name": None, "root_translation_step_mm": 0.0, "root_transport_correction_mm": 0.0, "root_step_deg": 0.0, "root_transport_correction_deg": 0.0}
        if q_prev is not None:
            joint_delta = (np.asarray(q_out[7:], dtype=float) - np.asarray(q_prev[7:], dtype=float) + np.pi) % (2.0 * np.pi) - np.pi
            if joint_delta.size:
                max_joint_local = int(np.argmax(np.abs(joint_delta)))
                max_joint_q_idx = max_joint_local + 7
                max_joint_name = next((str(self.model.names[joint_id]) if int(self.model.joints[joint_id].nq) == 1 else f"{self.model.names[joint_id]}[{max_joint_q_idx - int(self.model.joints[joint_id].idx_q)}]" for joint_id in range(1, self.model.njoints) if int(self.model.joints[joint_id].idx_q) <= max_joint_q_idx < int(self.model.joints[joint_id].idx_q + self.model.joints[joint_id].nq)), f"q[{max_joint_q_idx}]")
                temporal_continuity["joint_max_step_deg"] = float(np.degrees(abs(float(joint_delta[max_joint_local]))))
                temporal_continuity["joint_max_step_name"] = max_joint_name
            temporal_continuity["root_translation_step_mm"] = 1000.0 * float(np.linalg.norm(np.asarray(q_out[:3], dtype=float) - np.asarray(q_prev[:3], dtype=float)))
            temporal_continuity["root_transport_correction_mm"] = 1000.0 * float(np.linalg.norm(np.asarray(q_out[:3], dtype=float) - np.asarray(q_seed[:3], dtype=float)))
            temporal_continuity["root_step_deg"] = float(np.degrees(np.linalg.norm((SciRot.from_quat(q_prev[3:7]).inv() * SciRot.from_quat(q_out[3:7])).as_rotvec())))
            temporal_continuity["root_transport_correction_deg"] = float(np.degrees(np.linalg.norm((SciRot.from_matrix(root_seed_R).inv() * SciRot.from_quat(q_out[3:7])).as_rotvec())))
        self._prev_pelvis_target = np.asarray(source_pelvis_pose, dtype=float).copy()
        self._prev_torso_target = None if torso_pose is None else np.asarray(torso_pose, dtype=float).copy()
        self._prev_elbow_targets = {side: _point(f"{side}_elbow_rel_pos_ref" if torso_relative_arm_tracking else f"{side}_elbow_pos").copy() for side in ("l", "r")}
        self._prev_pelvis_ground_episode_w = float(pelvis_ground_episode_w)
        if ground_episode_active:
            self._ground_root_release_active = False
        elif ground_release_active and root_temporal_prediction is not None and root_correction_step is not None:
            root_correction = np.abs(np.asarray(q_out[:3], dtype=float) - root_temporal_prediction)
            self._ground_root_release_active = bool(np.any(root_correction >= 0.95 * np.asarray(root_correction_step, dtype=float)))
        else:
            self._ground_root_release_active = False
        for side_key in ("l", "r"):
            if side_key in foot_lift_alpha_cache:
                self._prev_foot_lift_alpha[side_key] = float(foot_lift_alpha_cache[side_key])
            if side_key in foot_target_correction_cache:
                used_correction = np.asarray(foot_target_correction_cache[side_key], dtype=float).reshape(2)
                correction_active = bool(foot_lock_requested[side_key] or np.linalg.norm(used_correction) > 1e-12)
                self._foot_target_correction_xy[side_key] = used_correction.copy() if correction_active else np.zeros((2,), dtype=float)
                self._foot_target_correction_active[side_key] = correction_active
        if not bool(self._foot_xy_lock_bootstrapped):
            self._foot_xy_lock_bootstrapped = True
            for side_key in ("l", "r"):
                if foot_lock_requested[side_key]:
                    self._acquire_foot_xy_lock(
                        side_key,
                        q_out,
                        foot_lock_point_mode[side_key],
                        foot_lock_target_pose[side_key],
                        foot_lock_target_point[side_key],
                    )
                    acquired_state = self._foot_xy_lock_state[side_key]
                    acquired_points = self.stage12_ik.frame_points_world(q_out, self.ids[f"{side_key}_foot"], self._foot_xy_lock_local_offsets(side_key, str(acquired_state["point_mode"])))
                    support_floor_z = _support_floor_z(side_key)
                    foot_lock_stats[side_key] = {
                        "requested": True,
                        "active": True,
                        "episode_id": int(acquired_state["episode_id"]),
                        "point_mode": str(acquired_state["point_mode"]),
                        "max_speed_mps": 0.0,
                        "target_motion_m": 0.0,
                        "target_relative_error_m": 0.0,
                        "target_xy": np.asarray(acquired_points[0, :2], dtype=float).copy(),
                        "source_target_point_world": None if foot_lock_target_point[side_key] is None else np.asarray(foot_lock_target_point[side_key], dtype=float).copy(),
                        "continuity_offset_xy": np.asarray(acquired_state["target_correction_xy"], dtype=float).copy(),
                        "support_ground_gap_m": (
                            float(
                                np.min(acquired_points[:, 2])
                                - support_floor_z
                            )
                            if np.isfinite(support_floor_z)
                            else np.nan
                        ),
                    }
        self.last_debug = {
            "data_driven_macro": {
                "active": True,
                "mode": "direct_data",
                "arm_secondary_task_mode": "world_elbow_position_soft" if source_dataset == "OMOMO" else "torso_relative_elbow_position_soft",
                "arm_configuration": arm_configuration_report,
                "arm_collision_geometry": "capsule_soft" if arm_collision_tasks else "legacy_material_sdf" if self.use_omomo_material_sdf else "final_owned",
                "wrist_capture_mm": dict(wrist_capture),
                "wrist_orientation_capture_deg": dict(wrist_orientation_capture),
                "arm_tracking_frame": "torso_relative" if torso_relative_arm_tracking else "world",
                "wrist_torso_relative_capture_mm": dict(wrist_torso_relative_capture),
                "wrist_torso_relative_orientation_capture_deg": dict(wrist_torso_relative_orientation_capture),
                "foot_lift_alpha": dict(getattr(self, "_direct_foot_lift_debug", {})),
                "foot_target": copy.deepcopy(
                    getattr(self, "_direct_foot_target_debug", {})
                ),
                "foot_target_correction_xy": {
                    side_key: np.asarray(
                        foot_target_correction_cache.get(side_key, np.zeros((2,), dtype=float)),
                        dtype=float,
                    ).copy()
                    for side_key in ("l", "r")
                },
                "foot_xy_lock": copy.deepcopy(foot_lock_stats),
                "active_self_collision_mode": "standard",
                "ground_collision_enforced": bool(
                    ground_collision_limits
                ),
                "body_object_contact_count": int(body_object_contact_count),
                "object_contact_releasing_pairs": tuple(sorted(getattr(self.stage1_object_collision_limit, "_localized_contact_releasing_pairs", set()))) if self.stage1_object_collision_limit is not None else (),
                "object_soft_clearance_active": bool(object_soft_collision_active),
                "object_hard_collision_active": bool(object_hard_collision_active),
                "object_hard_collision_owner": "humoto_body_urdf_surface" if body_object_limits else "omomo_material_sdf" if self.use_omomo_material_sdf and object_hard_collision_active else "none",
                "object_collision_geometry": "omomo_material_sdf" if self.use_omomo_material_sdf else "exact_urdf_collision_convex_vs_original_object_triangles",
                "object_collision_coarse_geometry": "urdf_surface_sdf_clearance_soft_plus_exact_urdf_zero_soft" if body_object_limits else "capsule_sdf_soft" if coarse_object_collision_tasks else "none",
                "object_collision_fine_geometry": "omomo_material_sdf" if self.use_omomo_material_sdf else "urdf_surface_sdf_clearance_soft_plus_exact_urdf_zero_soft" if self.stage1_exact_object_collision_limit is not None else "none",
                "object_surface_groups": tuple(fine_object_surface_groups),
                "object_surface_broadphase_groups": tuple(active_object_surface_groups),
                "object_collision_enforced_coarse": bool(coarse_object_collision_limits),
                "object_recovery": dict(object_recovery_report),
                "object_exact_validation": dict(fine_exact_validation_report),
                "object_material_soft": {},
                "pelvis_ground_support_w": float(pelvis_ground_support_w),
                "pelvis_ground_episode_w": float(pelvis_ground_episode_w),
                "pelvis_ground_geometry_w": float(pelvis_ground_geometry_w),
                "pelvis_ground_friction": {"requested": bool(pelvis_ground_friction_requested), "applied": bool(pelvis_ground_friction_applied), "active": bool(self._pelvis_ground_friction_active), "acquired": bool(pelvis_ground_friction_acquired), "clearance_m": float(pelvis_ground_clearance), "xy_step_cap_m": float(FOOT_SUPPORT_CORRECTION_SPEED_MPS * frame_dt) if pelvis_ground_friction_applied else 0.006},
                "ground_pose_entered": bool(ground_pose_entered),
                "data_pose_seed_used": bool(data_pose_seed_used),
                "data_pose_seed_root_z": float(data_pose_seed_root_z),
                "data_pose_seed_ground_margin": float(data_pose_seed_ground_margin),
                "ground_seed_lift_z": float(ground_seed_lift_z),
                "ground_seed_translation_z": float(ground_seed_translation_z),
                "fine_seed_source": str(fine_seed_source),
                "coarse_self_collision_margin_m": float(coarse_self_collision_margin),
                "fine_seed_self_collision_margin_m": float(fine_seed_self_collision_margin),
                "self_collision": self_collision_stats,
                "ground_collision": ground_collision_stats,
                "support_plane_collision": support_plane_stats,
                "object_collision": object_collision_stats,
                "object_collision_proxy": object_collision_proxy_stats,
                "object_clearance_samples": object_clearance_sample_stats,
                "object_material_sdf_margin_m": float(object_margin),
                "object_exact_urdf_margin_m": float(object_exact_margin),
                "quality_violations": tuple(quality_violations),
                "quality_valid": not bool(quality_violations),
                "solver_success": bool(solution.success and (arm_solution is None or arm_solution.success)),
                "solver_primary_success": bool(solution.success),
                "solver_message": str(solution.message) + ("; arm: " + str(arm_solution.message) if arm_solution is not None else ""),
                "lafan_contact_closure": {"active": bool(lafan_contact_closure_active), "root_xy_m": tuple(float(value) for value in lafan_contact_closure_xy)},
                "solver_cost": float(solution.cost),
                "solver_iteration_count": int(solution.nit),
                "solver_negative_decrease_count": int(sum(float(entry["decrease"]) < 0.0 for entry in solution.history)),
                "solver_min_decrease": float(min((float(entry["decrease"]) for entry in solution.history), default=0.0)),
                "body_object_motion": {"plane_count": 0 if body_object_motion is None else len(body_object_motion.geom_ids), "min_margin_m": np.inf if body_object_motion is None else body_object_motion.minimum_margin(self.stage12_ik.configuration)},
                "temporal_continuity": temporal_continuity,
            },
        }
        return q_out

    def _solve_macro_body(self, q_seed, tasks, **options):
        for key in ("extra_limits", "feasibility_limits"): options[key] = tuple(options.get(key, ())) + (self.arm_bend_domain,)
        retraction = NonlinearFeasibleStep(self.stage12_ik, options)
        result = self.stage12_ik.solve(q_seed, tasks, trial_configuration_retraction=retraction, **options)
        self._macro_retraction_stats.append(dict(retraction.stats))
        return result

    def solve_frame(self, q_init: np.ndarray, targets: dict, q_history=None, *, prepare_data_pose: bool = True):
        self._macro_retraction_stats = []
        q = self._solve_frame_direct_data(q_init, targets, q_history, prepare_data_pose=prepare_data_pose)
        self.last_debug['data_driven_macro']['nonlinear_step_retractions'] = self._macro_retraction_stats
        return q
