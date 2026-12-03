"""Second-order feasible SQP steps in the active joint and mimic tangent space."""
import mujoco
import numpy as np
import qpsolvers
import pinocchio as pin
from mink.limits.limit import Constraint, Limit
from solvers.mujoco_mink_ik_solver import solve_equality_reduced_qp, integrate_configuration, COLLISION_FEASIBILITY_COMPARISON_EPSILON_M, NONLINEAR_FEASIBILITY_PROJECTION_MAX_ITERS, _StepLimit, _apply_common_collision_recovery, _CollisionRecoveryInfeasible

class ArmBendDomainLimit(Limit):
    """The same signed physical elbow-bending domain for body and arm solves."""
    allow_initial_infeasibility = True
    nonlinear_feasibility_tolerance = 1e-10

    def __init__(self, domains):
        self.domains = tuple(domains)
        self._cache_q = None

    @staticmethod
    def _point_and_jacobian(configuration, body_id, local_point):
        position = configuration.data.xpos[body_id] + configuration.data.xmat[body_id].reshape(3, 3) @ local_point
        linear, angular = np.zeros((3, configuration.model.nv)), np.zeros((3, configuration.model.nv))
        mujoco.mj_jac(configuration.model, configuration.data, linear, angular, position, body_id)
        return position, linear

    def values(self, configuration):
        q = configuration.q
        if self._cache_q is not None and np.array_equal(q, self._cache_q): return tuple(value.copy() for value in self._cache_values)
        margins, jacobians = [], []
        for points, elbow_bend_axis in self.domains:
            (shoulder, js), (elbow, je), (forearm, jf) = (self._point_and_jacobian(configuration, body, local) for body, local in points)
            elbow_body = points[1][0]
            normal = np.asarray(configuration.data.xmat[elbow_body]).reshape(3, 3) @ elbow_bend_axis
            linear, angular = np.zeros((3, configuration.model.nv)), np.zeros((3, configuration.model.nv))
            mujoco.mj_jacBody(configuration.model, configuration.data, linear, angular, elbow_body)
            jn = -pin.skew(normal) @ angular
            upper, lower = elbow - shoulder, forearm - elbow
            ju, jl = je - js, jf - je
            upper2, lower2 = float(upper @ upper), float(lower @ lower)
            if min(upper2, lower2) <= 1e-18: raise ValueError('A signed elbow plane requires two nonzero physical arm links')
            norm = np.sqrt(upper2 * lower2)
            margin = float(normal @ np.cross(lower, upper)) / norm
            jacobian = (np.cross(lower, upper) @ jn + np.cross(upper, normal) @ jl + np.cross(normal, lower) @ ju) / norm - margin * (upper @ ju / upper2 + lower @ jl / lower2)
            margins.append(margin); jacobians.append(jacobian)
        values = np.asarray(margins), np.asarray(jacobians).reshape(len(margins), configuration.model.nv)
        self._cache_q, self._cache_values = q.copy(), tuple(value.copy() for value in values)
        return values

    def margins(self, configuration):
        return self.values(configuration)[0]

    def minimum_margin(self, configuration):
        return float(np.min(self.margins(configuration)))

    def margin_jacobian(self, configuration):
        return self.values(configuration)[1]

    def linearized_feasibility_margins(self, configuration):
        margins, jacobian = self.values(configuration)
        return margins, jacobian, np.arange(len(margins), dtype=int)

    def compute_qp_inequalities(self, configuration, dt):
        margins, jacobian = self.values(configuration)
        return Constraint(G=-jacobian, h=margins)


class NonlinearFeasibleStep:
    """Retract each SQP trial onto its current nonlinear feasible set."""
    def __init__(self, backend, options):
        self.b = backend
        self.active = backend.pin_v_to_mj_v[np.asarray(options['active_v_indices'], dtype=int)]
        self.limits = tuple(options.get('feasibility_limits', ()))
        self.limit_row_counts = None
        self.equalities = tuple(options.get('equality_constraints', ()))
        self.manifolds = tuple(options.get('configuration_manifolds', ()))
        tangent = np.eye(backend.model.nv)[:, self.active]
        for manifold in self.manifolds:
            manifold.validate_active_velocity_indices(self.active)
            tangent = np.column_stack([manifold.project_velocity(column) for column in tangent.T])
        self.tangent = tangent[:, np.any(tangent != 0., axis=0)]
        self.curvature = np.einsum("ij,ik->jk", self.tangent, self.tangent, optimize=False)
        lo, hi = backend._pin_bounds_to_mj(options.get('q_lower'), options.get('q_upper'))
        self.lo, self.hi = lo, hi
        self.active_q = backend.mj_v_to_q[self.active]; self.active_q = self.active_q[self.active_q >= 0]
        step = np.broadcast_to(np.asarray(options.get('max_step', .10), dtype=float), self.active.shape)
        self.bounds = _StepLimit(backend.model.nv, active_v=self.active, max_step=step, mj_v_to_q=backend.mj_v_to_q, q_lower=lo, q_upper=hi)
        self.stats = dict(trial_count=0, corrected_trials=0, correction_qps=0, max_correction_inf=0., unfinished_trials=0, failed_correction_qps=0, max_bound_violation=0.)

    def __call__(self, q_trial, required_margins, equality_tolerance):
        q = np.asarray(q_trial, dtype=float).copy()
        self.stats['trial_count'] += 1
        iterations = 0
        for _ in range(NONLINEAR_FEASIBILITY_PROJECTION_MAX_ITERS):
            self.b.configuration.update(q)
            if self.limit_row_counts is None:
                self.limit_row_counts = tuple(len(getattr(limit, 'nonlinear_feasibility_margins', limit.margins)(self.b.configuration)) for limit in self.limits)
            margin_blocks, offset = [], 0
            for limit, count in zip(self.limits, self.limit_row_counts):
                check = getattr(limit, 'nonlinear_feasibility_selected_margins_for_bounds', None)
                margin_blocks.append(check(self.b.configuration, np.arange(count), required_margins[offset:offset+count]) if callable(check) else getattr(limit, 'nonlinear_feasibility_margins', limit.margins)(self.b.configuration))
                offset += count
            if offset != len(required_margins): raise ValueError('Collision boundary row count changed during nonlinear correction')
            margins = np.concatenate(margin_blocks) if margin_blocks else np.zeros(0)
            errors = np.concatenate([task.compute_error(self.b.configuration) for task in self.equalities]) if self.equalities else np.zeros(0)
            feasible = np.all(margins >= required_margins - COLLISION_FEASIBILITY_COMPARISON_EPSILON_M) and (not errors.size or np.max(np.abs(errors)) <= equality_tolerance + COLLISION_FEASIBILITY_COMPARISON_EPSILON_M)
            if feasible: break
            jacobians, residuals, recoveries, offset = [], [], [], 0
            for limit in self.limits:
                row_margins = np.asarray(getattr(limit, 'nonlinear_feasibility_margins', limit.margins)(self.b.configuration))
                row_required = required_margins[offset:offset+len(row_margins)]
                feature_margins, feature_jacobian, rows = limit.linearized_feasibility_margins(self.b.configuration)
                jacobians.append(feature_jacobian); residuals.append(feature_margins - row_required[rows]); recoveries.append(np.maximum(row_required-row_margins, 0.)[rows])
                offset += len(row_margins)
            jacobian = np.einsum("ij,jk->ik", np.vstack(jacobians), self.tangent, optimize=False) if jacobians else np.zeros((0, self.tangent.shape[1]))
            residual = np.concatenate(residuals) if residuals else np.zeros(0)
            owned = np.any(jacobian != 0., axis=1)
            bound = self.bounds.compute_qp_inequalities(self.b.configuration, self.b.dt)
            G = np.vstack((-jacobian[owned], np.einsum("ij,jk->ik", np.asarray(bound.G), self.tangent, optimize=False))); h = np.concatenate((residual[owned], np.asarray(bound.h)))
            A = np.einsum("ij,jk->ik", np.vstack([task.compute_jacobian(self.b.configuration) for task in self.equalities]), self.tangent, optimize=False) if self.equalities else None
            recovery = np.r_[np.concatenate(recoveries)[owned] if recoveries else np.zeros(0), np.zeros(len(bound.h))]
            try:
                problem = _apply_common_collision_recovery(qpsolvers.Problem(self.curvature, np.zeros(self.tangent.shape[1]), G, h+recovery, A, -errors if errors.size else None), recovery, ())
            except _CollisionRecoveryInfeasible:
                problem = None
            delta_active = None if problem is None else solve_equality_reduced_qp(problem, 'daqp', primal_tol=COLLISION_FEASIBILITY_COMPARISON_EPSILON_M)
            if delta_active is None:
                # A failed local correction rejects a trial; the caller checks its physical margins and backtracks.
                self.stats['failed_correction_qps'] += 1
                break
            if not np.all(np.isfinite(delta_active)): raise RuntimeError('Nonlinear feasibility correction QP produced a non-finite step')
            delta = np.einsum("ij,j->i", self.tangent, delta_active, optimize=False)
            q_next = integrate_configuration(self.b.model, q, delta, 1.)
            violation = float(np.max(np.maximum(self.lo[self.active_q]-q_next[self.active_q], q_next[self.active_q]-self.hi[self.active_q]), initial=0.))
            self.stats['max_bound_violation'] = max(self.stats['max_bound_violation'], violation)
            if violation > COLLISION_FEASIBILITY_COMPARISON_EPSILON_M + 4.*np.finfo(float).eps*max(1., float(np.max(np.abs(q_next)))):
                # A finite QP vector can still be infeasible; reject its correction before changing the bounded trial.
                self.stats['failed_correction_qps'] += 1
                break
            q = q_next
            q[self.active_q] = np.clip(q[self.active_q], self.lo[self.active_q], self.hi[self.active_q])
            for manifold in self.manifolds:
                q = manifold.project_configuration(q)
            iterations += 1
        if iterations:
            difference = np.zeros(self.b.model.nv); mujoco.mj_differentiatePos(self.b.model, difference, 1., q_trial, q)
            self.stats['corrected_trials'] += 1; self.stats['correction_qps'] += iterations
            self.stats['max_correction_inf'] = max(self.stats['max_correction_inf'], float(np.max(np.abs(difference))))
            self.stats['unfinished_trials'] += int(not feasible)
        self.b.configuration.update(q)
        return q
