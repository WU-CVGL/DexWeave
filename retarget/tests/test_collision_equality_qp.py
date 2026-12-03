"""A feasible contact envelope must remain solvable with arm or foot equalities."""
from pathlib import Path
import numpy as np
import qpsolvers
from solvers.mujoco_mink_ik_solver import solve_equality_reduced_qp

def test_contact_envelope_with_two_arm_equalities():
    fixture = np.load(Path(__file__).with_name('fixtures')/'contact_equalities.npz')
    P, q, G, h, A, b = (fixture[key] for key in ('P','q','G','h','A','b'))
    x = solve_equality_reduced_qp(qpsolvers.Problem(P,q,G,h,A,b),'daqp')
    assert x is not None
    assert np.max(G@x-h) < 1e-8
    assert np.max(abs(A@x-b)) < 1e-12
    assert .5*x@P@x+q@x < 155513.587

def test_redundant_equalities_retain_the_same_optimum():
    problem = qpsolvers.Problem(np.eye(2),np.zeros(2),-np.eye(2),np.zeros(2),np.array([[1.,1.],[2.,2.]]),np.array([1.,2.]))
    np.testing.assert_allclose(solve_equality_reduced_qp(problem,'daqp'),[.5,.5],atol=1e-12)
    problem.b[1] = 3.
    assert solve_equality_reduced_qp(problem,'daqp') is None

def test_fully_determined_equalities_still_check_collision_inequalities():
    problem = qpsolvers.Problem(np.eye(2),np.zeros(2),-np.eye(2),np.zeros(2),np.eye(2),np.ones(2))
    np.testing.assert_array_equal(solve_equality_reduced_qp(problem,'daqp'),[1.,1.])
    problem.b[0] = -1.
    assert solve_equality_reduced_qp(problem,'daqp') is None
