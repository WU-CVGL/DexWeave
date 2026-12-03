from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as SciRot

from motion.source_motion import continuous_foot_heading_from_lateral_axis_rad


def test_rigid_lateral_axis_heading_is_invariant_to_foot_pitch() -> None:
    heading = np.linspace(np.deg2rad(150.0), np.deg2rad(230.0), 121)
    pitch = np.deg2rad(89.0) * np.sin(np.linspace(0.0, 2.0 * np.pi, heading.size))
    rotations = np.asarray([SciRot.from_euler("z", yaw).as_matrix() @ SciRot.from_euler("y", tilt).as_matrix() for yaw, tilt in zip(heading, pitch)], dtype=float)
    recovered = continuous_foot_heading_from_lateral_axis_rad(rotations, np.asarray([0.0, 1.0, 0.0], dtype=float))
    np.testing.assert_allclose(recovered, heading, atol=1e-12, rtol=0.0)
