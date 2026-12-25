"""Run the actual V2 trim and handover methods without importing ROS."""
import ast
import json
import math
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'hnuter_external_direct_drcda_v2_hardware.py'
PROFILE = ROOT / 'tuning_6kg_xy15_low_gain_servo_delay_fast_xy.json'


def controller_methods():
    tree = ast.parse(SOURCE.read_text(encoding='utf-8'))
    cls = next(c for c in tree.body if isinstance(c, ast.ClassDef)
               and c.name == 'HnuterHardwareDRCDAV2Controller')
    names = {'_add_firmware_attitude_trim', '_apply_hardware_wrench_handover',
             'validate_hardware_config', '_verify_firmware_parameter_snapshot'}
    cls.bases = []
    cls.body = [f for f in cls.body if isinstance(f, ast.FunctionDef) and f.name in names]
    tree.body = [n for n in tree.body if isinstance(n, ast.Assign)
                 and getattr(n.targets[0], 'id', '') == 'HARDWARE_V2_DEFAULT_CONFIG'] + [cls]
    import os
    scope = dict(np=np, math=math, ANGLE_COUNT=4, json=json, os=os, Path=Path)
    exec(compile(tree, str(SOURCE), 'exec'), scope)
    return scope[cls.name]


V2 = controller_methods()


def aircraft():
    data = json.loads(PROFILE.read_text())
    V2.validate_hardware_config(data)
    obj = V2()
    for name in ('mass', 'cg_x', 'cg_y', 'cg_z', 'cg_3d', 'l2'):
        setattr(obj, name, data['HNTR_' + name.upper()])
    obj.gravity = 9.81
    obj.pitch_torque_bias = data['HNTR_PITCH_BIAS']
    obj.tail_thrust_positive_n = data['HNTR_TAIL_T_POS']
    obj.tail_thrust_negative_n = data['HNTR_TAIL_T_NEG']
    obj.R_ned_frd = np.eye(3)
    obj.direct_tau_limit = np.array(data['direct_tau_limit'])
    obj.direct_tau_limit[2] = data['direct_tau_yaw_limit']
    obj.tuning_path = PROFILE
    return obj


class TrimTest(unittest.TestCase):
    def test_level_and_roll(self):
        c = aircraft()
        self.assertEqual(c.direct_tau_limit[2], 3.)
        base = np.array([.1, .2, .3])
        np.testing.assert_allclose(c._add_firmware_attitude_trim(base),
                                   base + 58.86 * np.array([.01, -.047, 0]))
        c.R_ned_frd = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
        np.testing.assert_allclose(c._add_firmware_attitude_trim(base),
                                   base + 58.86 * np.array([-.005, 0, -.047]))

    def test_legacy_pitch(self):
        c = aircraft()
        c.cg_3d = False
        np.testing.assert_allclose(c._add_firmware_attitude_trim(np.zeros(3)),
                                   [0, -58.86 * .047, 0])

    def test_force_only(self):
        c = aircraft()
        c._hardware_control_active = True
        c._handover_wrench_initial = np.array([1., 2., 60., 2., 3., 1.])
        c.allocator_force_x_sign, c.allocator_force_y_sign = 1., -1.
        c._handover_force_bias_world = None
        c._record_event = lambda *args: None
        for z in [.4, -.2, 4.]:
            req = np.array([0., 0., 55., -.2, .3, z])
            np.testing.assert_allclose(c._apply_hardware_wrench_handover(req),
                                       [1., 2., 60., -.2, .3, min(z, 3.)])

    def test_profiles(self):
        for p in ROOT.glob('tuning_6kg*.json'):
            V2.validate_hardware_config(json.loads(p.read_text()))
        config = json.loads(PROFILE.read_text())
        del config['HNTR_CG_Y']
        with self.assertRaises(ValueError):
            V2.validate_hardware_config(config)

