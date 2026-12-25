"""Offline checks of the published-command time base and actuator prediction."""

import math
from pathlib import Path
import time
from types import SimpleNamespace
import unittest

import numpy as np

from replay_allocator import CONTROLLER, load_allocator


class ServoCommandHistoryTest(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1] / CONTROLLER
        module = load_allocator(path, "servo_delay_allocator")
        self.now = 100.0
        module.time = SimpleNamespace(monotonic=lambda: self.now, perf_counter=time.perf_counter)
        config = module.DRCDAConfig(horizon_s=.1)
        config.servo_gain_positive[:] = config.servo_gain_negative[:] = 1.0
        config.servo_tau_positive_s[:] = config.servo_tau_negative_s[:] = [.06, 0., .06, 0.]
        config.servo_delay_positive_s[:] = config.servo_delay_negative_s[:] = [.005, 0., .005, 0.]
        self.allocator = module.DRCDAAllocator(module.HnuterWrenchModel(), config)
        self.allocator.track_published_servo_commands = True
        self.allocator.reset(thrust_state=[14., 14., 14., 14., 3.])

    def publish(self, left_angle):
        command = self.allocator.command.copy()
        command[0] = left_angle
        self.allocator.accept_published_command(command, self.now)

    def advance(self, seconds):
        self.now += seconds
        # Deliberately pass a control dt different from the monotonic elapsed time.
        self.allocator._advance_state(.02)

    def test_sample_cannot_affect_angle_before_its_publish_delay(self):
        self.publish(.03)
        self.advance(.003)
        self.assertAlmostEqual(self.allocator.state[0], 0.0)
        self.advance(.007)
        self.assertAlmostEqual(self.allocator.state[0], .03 * (1 - math.exp(-.005 / .06)))

    def test_retransmit_preserves_due_time_and_reversal_uses_separate_event(self):
        self.publish(.03)
        self.now += .003
        self.publish(.03)
        self.assertEqual(len(self.allocator._pending_servo_commands[0]), 1)
        self.now += .003
        self.publish(-.02)
        self.assertEqual(len(self.allocator._pending_servo_commands[0]), 2)
        self.advance(.009)
        at_reverse = .03 * (1 - math.exp(-.006 / .06))
        expected = -.02 + (at_reverse + .02) * math.exp(-.004 / .06)
        self.assertAlmostEqual(self.allocator.state[0], expected)

    def test_prediction_matches_publish_then_advance(self):
        command = self.allocator.command.copy()
        command[0] = .03
        predicted = self.allocator.predict_terminal(command)[0]
        self.publish(.03)
        self.advance(.04)
        self.advance(.06)
        self.assertAlmostEqual(predicted[0], self.allocator.state[0])

    def test_faster_reversal_supersedes_command_in_transit(self):
        allocator = self.allocator
        config = allocator.config
        config.horizon_s = .26
        config.servo_delay_positive_s[0] = .156
        config.servo_delay_negative_s[0] = .137
        config.servo_tau_negative_s[0] = .149
        self.publish(.03)
        self.advance(.005)

        candidate = allocator.command.copy()
        candidate[0] = -.02
        near, terminal = allocator._predict_horizons(
            candidate, config.servo_state_limit_rad, [.10, .26],
        )
        self.assertAlmostEqual(near[0][0], 0.0)
        expected = -.02 * (1 - math.exp(-(.26 - .137) / .149))
        self.assertAlmostEqual(terminal[0][0], expected)
        self.assertGreater(terminal[1][0, 0], 0.0)

        self.publish(-.02)
        self.assertEqual(len(allocator._pending_servo_commands[0]), 1)
        self.advance(.13)
        self.assertAlmostEqual(allocator.state[0], 0.0)
        self.advance(.13)
        self.assertAlmostEqual(allocator.state[0], expected)

    def test_solver_result_is_not_a_published_servo_command(self):
        result = self.allocator.allocate(np.array([0., 0., 58.86, 0., 0., .4]), .01)
        self.assertEqual(result.status, "solved")
        self.assertFalse(any(self.allocator._pending_servo_commands))
        # Simulate a different command after the handover blend and publish it.
        self.publish(.025)
        self.assertEqual(self.allocator._pending_servo_commands[0][0][1], .025)
        self.allocator.reset()
        self.assertFalse(any(self.allocator._pending_servo_commands))
        self.assertIsNone(self.allocator._servo_state_time_s)


if __name__ == "__main__":
    unittest.main()
