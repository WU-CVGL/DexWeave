from types import SimpleNamespace
import numpy as np
import pytest
import solvers.material_soft as material


def contact(distance, *, valid_axis=True, face=0):
    return SimpleNamespace(b2=face, penetration_depth=distance, normal=np.array([0., 0., 1.]) if valid_axis else np.full(3, np.nan), getNearestPoint1=lambda: np.array([0., 0., -distance]) if valid_axis else np.full(3, np.nan))


def scene(monkeypatch, contacts):
    result = SimpleNamespace(getContacts=lambda: contacts, distance_lower_bound=-.001)
    monkeypatch.setattr(material.solver_module.hppfcl, 'CollisionResult', lambda: result)
    monkeypatch.setattr(material.solver_module.hppfcl, 'collide', lambda *args: 1)
    obj = {'exact_geometry': {'vertices': np.array([[-1., -1., 0.], [1., -1., 0.], [0., 1., 0.]]), 'faces': np.array([[0, 1, 2], [0, 1, 2]]), 'bvh': None}, 'exact_transform': material.solver_module.hppfcl.Transform3f()}
    return SimpleNamespace(shape=None), np.eye(3), np.zeros(3), obj


@pytest.mark.parametrize('margin', [0., .003])
def test_discovery_keeps_penetrations_and_excludes_separated_undefined_axes(monkeypatch, margin):
    args = scene(monkeypatch, [contact(-.001), contact(margin + 3e-13, valid_axis=False, face=1)])
    faces, _, normals, distances, *_ = material._discover_exact_faces_with_lower_bound(*args, security_margin=margin)
    np.testing.assert_array_equal(faces, [0])
    np.testing.assert_array_equal(distances, [-.001])
    np.testing.assert_array_equal(normals, [[0., 0., 1.]])


def test_single_face_refinement_excludes_separated_undefined_axis(monkeypatch):
    args = scene(monkeypatch, [contact(3e-13, valid_axis=False)])
    faces, _, _, _, dropped, _ = material._refine_unresolved_faces(*args, np.array([0]), 0.)
    assert not len(faces) and dropped == 1


@pytest.mark.parametrize('distance', [np.nan, np.inf])
def test_nonfinite_collision_distance_is_still_an_error(monkeypatch, distance):
    with pytest.raises(FloatingPointError, match='non-finite distance'):
        material._discover_exact_faces_with_lower_bound(*scene(monkeypatch, [contact(distance, valid_axis=False)]), security_margin=0.)


def test_penetrating_undefined_axis_is_still_an_error(monkeypatch):
    with pytest.raises(FloatingPointError, match='non-finite contact axis'):
        material._discover_exact_faces_with_lower_bound(*scene(monkeypatch, [contact(-.001, valid_axis=False)]), security_margin=0.)
