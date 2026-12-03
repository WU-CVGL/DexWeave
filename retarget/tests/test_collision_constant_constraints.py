"""Equality elimination must validate constant constraints before removing them."""
from pathlib import Path
import numpy as np
import qpsolvers
import pytest
from solvers.mujoco_mink_ik_solver import solve_equality_reduced_qp

def test_full_recovery_face_remains_solvable_after_equality_elimination():
    with np.load(Path(__file__).with_name('fixtures')/'constant_recovery_constraints.npz') as f: values = {k:f[k] for k in f.files}
    result = solve_equality_reduced_qp(qpsolvers.Problem(**values),'daqp')
    assert result is not None and np.isfinite(result).all()
    assert np.max(np.einsum('ij,j->i',values['G'],result)-values['h']) < 1e-9
    assert np.max(abs(np.einsum('ij,j->i',values['A'],result)-values['b'])) < 1e-9

@pytest.mark.parametrize('constant_bound,feasible', [(0.,True),(-1e-11,True),(-1e-7,False)])
def test_constant_constraint_is_checked_with_declared_feasibility_precision(constant_bound,feasible):
    problem = qpsolvers.Problem(np.eye(2),np.array([0.,-1.]),np.array([[1.,0.],[0.,1.],[0.,-1.]]),np.array([constant_bound,2.,0.]),np.array([[1.,0.]]),np.zeros(1))
    result = solve_equality_reduced_qp(problem,'daqp')
    if feasible: np.testing.assert_allclose(result,[0.,1.],atol=1e-12)
    else: assert result is None

def test_affine_equality_offset_is_applied_before_checking_constant_constraints():
    problem = qpsolvers.Problem(np.eye(2),np.array([0.,-1.]),np.array([[2.,0.],[0.,1.],[0.,-1.]]),np.array([.5-1e-11,2.,0.]),np.array([[1.,0.]]),np.array([.25]))
    np.testing.assert_allclose(solve_equality_reduced_qp(problem,'daqp'),[.25,1.],atol=1e-12)

def test_a_feasible_constant_constraint_can_be_the_only_inequality():
    problem = qpsolvers.Problem(np.eye(2),np.array([0.,-1.]),np.array([[1.,0.]]),np.zeros(1),np.array([[1.,0.]]),np.zeros(1))
    np.testing.assert_allclose(solve_equality_reduced_qp(problem,'daqp'),[0.,1.],atol=1e-12)

def test_small_surviving_direction_still_constrains_the_free_variable():
    problem = qpsolvers.Problem(np.eye(2),np.array([0.,-1.]),np.array([[1e8,1.],[0.,-1.]]),np.array([.5,0.]),np.array([[1.,0.]]),np.zeros(1))
    np.testing.assert_allclose(solve_equality_reduced_qp(problem,'daqp'),[0.,.5],atol=1e-12)
