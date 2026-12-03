import gc
import weakref

import mujoco
import numpy as np

from geometry.material_geometry import CompiledRobotContactGeometry, _ROBOT_CONTACT_SHAPES


def robot(radius=.1):
    return mujoco.MjModel.from_xml_string(f'<mujoco><worldbody><body pos="0 0 0"><geom type="sphere" size="{radius}"/></body><body pos=".5 0 0"><geom type="sphere" size=".1"/></body><body pos="1 0 0"><geom type="sphere" size=".1"/></body></worldbody></mujoco>')


def test_same_model_reuses_shapes_and_keeps_query_state_independent():
    model = robot()
    macro = CompiledRobotContactGeometry(model, (0, 1), distance_tolerance=1e-5)
    final = CompiledRobotContactGeometry(model, (1, 2), distance_tolerance=1e-6)
    assert macro.shapes[1] is final.shapes[1]
    assert set(macro.shapes) == {0, 1} and set(final.shapes) == {1, 2}
    assert macro.request is not final.request and macro.result is not final.result
    assert macro.request.gjk_tolerance == 1e-5 and final.request.gjk_tolerance == 1e-6
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    distances, _, _ = macro.query_many(data, ((0, 1),), 1.)
    np.testing.assert_allclose(distances, [.3], atol=1e-15, rtol=0.)
    assert macro.query_count == 1 and final.query_count == 0


def test_different_robot_models_do_not_share_geometry():
    left, right = robot(.1), robot(.2)
    a = CompiledRobotContactGeometry(left, (0,), distance_tolerance=1e-5)
    b = CompiledRobotContactGeometry(right, (0,), distance_tolerance=1e-5)
    assert a.shapes[0] is not b.shapes[0]
    assert a.shapes[0].radius == .1 and b.shapes[0].radius == .2


def test_shape_cache_does_not_keep_model_alive():
    model = robot()
    geometry = CompiledRobotContactGeometry(model, (0,), distance_tolerance=1e-5)
    ref = weakref.ref(model)
    size = len(_ROBOT_CONTACT_SHAPES)
    del model
    gc.collect()
    assert ref() is None and len(_ROBOT_CONTACT_SHAPES) < size
    assert geometry.shapes[0].radius == .1


def test_compiled_mesh_shape_does_not_retain_its_source_model():
    model = mujoco.MjModel.from_xml_string('<mujoco><asset><mesh name="tetra" vertex="0 0 0 1 0 0 0 1 0 0 0 1"/></asset><worldbody><geom type="mesh" mesh="tetra"/></worldbody></mujoco>')
    a = CompiledRobotContactGeometry(model, (0,), distance_tolerance=1e-5)
    b = CompiledRobotContactGeometry(model, (0,), distance_tolerance=1e-5)
    assert a.shapes[0] is b.shapes[0]
    ref = weakref.ref(model)
    del model
    gc.collect()
    assert ref() is None
