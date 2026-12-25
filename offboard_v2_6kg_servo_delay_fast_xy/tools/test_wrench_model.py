"""Check the wrench model for a rigid coaxial pair that tilts as a unit."""

from pathlib import Path
import unittest

import numpy as np

from replay_allocator import CONTROLLER, load_allocator


class CoaxialWrenchModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / CONTROLLER
        cls.model_type = load_allocator(path, 'coaxial_wrench_model').HnuterWrenchModel

    def setUp(self):
        self.angles = np.radians([-32.0, -31.8, -39.8, 33.9])
        self.state = np.r_[self.angles, [0.0, 37.59, 35.65, 0.0, 3.83]]
        self.equal_split = np.r_[self.angles, [18.795, 18.795, 17.825, 17.825, 3.83]]

    def test_redistributing_thrust_along_an_axis_preserves_wrench(self):
        model = self.model_type(front_x_m=0.02, front_z_m=-0.03)
        np.testing.assert_allclose(
            model.wrench(self.state), model.wrench(self.equal_split), atol=1e-12,
        )
        jacobian = model.jacobian(self.state)
        np.testing.assert_array_equal(jacobian[:, 4], jacobian[:, 5])
        np.testing.assert_array_equal(jacobian[:, 6], jacobian[:, 7])
        self.assertLess(model.jacobian_error(self.state), 1e-7)

    def test_cog_geometry_refresh_matches_rotating_disk_positions(self):
        model = self.model_type()
        model.configure_geometry(
            arm_half_span_m=0.33, front_x_m=0.02, front_z_m=-0.03,
            tail_x_m=-0.72, reaction_torque_ratio_m=0.0,
        )
        origins = np.array([
            [0.02, 0.33, -0.03], [0.02, 0.33, -0.03],
            [0.02, -0.33, -0.03], [0.02, -0.33, -0.03],
            [-0.72, 0.0, 0.0],
        ])
        directions = model._rotor_directions(self.angles)
        offsets = np.array([0.045, -0.045, 0.045, -0.045, 0.0])
        centers = origins + offsets[:, None] * directions
        forces = directions * self.state[4:, None]
        expected = np.r_[forces.sum(axis=0), np.cross(centers, forces).sum(axis=0)]
        np.testing.assert_allclose(model.wrench(self.state), expected, atol=1e-12)

    def test_reaction_torque_retains_differential_effect_along_axis(self):
        ratio = 0.02
        model = self.model_type(reaction_torque_ratio_m=ratio)
        directions = model._rotor_directions(self.angles)
        redistributing = self.state[4:] - self.equal_split[4:]
        expected_torque = ratio * ((redistributing * model.spin_sign) @ directions)
        np.testing.assert_allclose(
            model.wrench(self.state) - model.wrench(self.equal_split),
            np.r_[np.zeros(3), expected_torque], atol=1e-12,
        )
        self.assertLess(model.jacobian_error(self.state), 1e-7)


if __name__ == '__main__':
    unittest.main()
