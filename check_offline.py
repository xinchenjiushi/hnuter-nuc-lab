"""Read-only, offline controller checks."""
import hashlib
import json
from pathlib import Path
import sys
import unittest

root = Path(__file__).resolve().parent
fast = root / "offboard_v2_6kg_servo_delay_fast_xy"
for folder in [fast, root / "offboard_sysid_v1", root / "日志诊断", root / "DRCDA-Hardware-Direct"]:
    for source in folder.rglob("*.py"):
        compile(source.read_bytes(), str(source), "exec")
    for config in folder.glob("*.json"):
        json.loads(config.read_bytes())
historic = root / "history/20261222"
digest = hashlib.sha256(next(historic.glob("*.py")).read_bytes()).hexdigest()
if digest != "876f1dbac62157b5efc26e50ff97bf5af633fd003e6e6f8eaf155a59529a2431":
    sys.exit("December 22 controller hash mismatch")
sys.path.insert(0, str(root / "offboard_sysid_v1"))
from sysid_scene import validate_scene
validate_scene(json.loads((root / "offboard_sysid_v1/scene.json").read_bytes()))
suite = unittest.defaultTestLoader.discover(str(fast / "tools"))
if suite.countTestCases() < 12 or not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
    sys.exit(1)
