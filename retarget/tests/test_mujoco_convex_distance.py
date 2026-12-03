"""Regression for native GJK reporting contact between separated convex meshes."""
import mujoco
import numpy as np
import pytest


@pytest.mark.parametrize('gap', (.003, 0., -.003))
def test_native_query_keeps_true_separation_contact_and_penetration(gap):
    model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom type="box" size=".01 .02 .03"/><geom type="box" size=".01 .02 .03" pos=".02 0 0"/></worldbody></mujoco>')
    data = mujoco.MjData(model); mujoco.mj_forward(model, data)
    data.geom_xpos[1, 0] += gap
    witness = np.zeros(6)
    distance = float(mujoco.mj_geomDistance(model, data, 0, 1, .035, witness))
    np.testing.assert_allclose(distance, gap, atol=1e-12, rtol=0.)
