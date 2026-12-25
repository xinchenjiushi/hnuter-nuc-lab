"""Timed attitude references in the controller's ENU/FLU Euler convention."""
import math


def validate_scene(scene):
    if not isinstance(scene, dict) or scene.get("name") != "attitude_diagnostics_16":
        raise ValueError("Expected attitude_diagnostics_16")
    for key in ("transition_s", "settling_s", "settling_timeout_s", "recording_s",
                "max_speed_m_s", "max_body_rate_deg_s", "max_acceleration_m_s2",
                "max_position_error_m", "abort_position_error_m"):
        v = scene.get(key)
        if type(v) not in (float, int) or not math.isfinite(v) or v <= 0:
            raise ValueError(f"Invalid {key}")
    actions = scene.get("actions_deg")
    if not isinstance(actions, list) or len(actions) != 16 or any(
            not isinstance(pair, list) or len(pair) != 2 or any(type(v) not in (int, float)
            or not math.isfinite(v) for v in pair) for pair in actions):
        raise ValueError("Expected sixteen finite roll/pitch pairs")
    if actions[0] != [0, 0] or actions[-1] != [0, 0]:
        raise ValueError("First and last actions must be level")
    if scene["settling_timeout_s"] <= scene["settling_s"]:
        raise ValueError("Settling timeout must exceed the continuous steady window")
    if scene["abort_position_error_m"] < scene["max_position_error_m"]:
        raise ValueError("Abort position limit must cover the steady window")
    return scene


class Sequence:
    def __init__(self, scene, entry_deg, rate_limits, now):
        self.scene = validate_scene(scene)
        self.rates = tuple(rate_limits)
        if len(self.rates) != 2 or not all(math.isfinite(r) and r > 0 for r in self.rates):
            raise ValueError("Invalid attitude rate limits")
        self.index = 0
        self.begin_action(entry_deg, now)

    def begin_action(self, entry, now):
        self.entry = tuple(entry)
        self.target = self.scene["actions_deg"][self.index]
        self.ramp = max(self.scene["transition_s"], *(1.5 * abs(b-a)/r for
                        a,b,r in zip(self.entry, self.target, self.rates)))
        self.phase = "TRANSITION"
        self.ramp_elapsed = 0.
        self.action_since = self.phase_since = now
        self.settle_since = self.steady_since = None

    @property
    def action_id(self):
        return f"S{self.index:02d}"

    def step(self, now, settled, dt):
        if self.phase in ("DONE", "ABORTED"):
            return tuple(self.target)
        if self.phase == "TRANSITION":
            self.ramp_elapsed += dt
            u = min(1., self.ramp_elapsed / self.ramp)
            if u < 1.:
                return tuple(a+(b-a)*u*u*(3.-2.*u) for a,b in zip(self.entry,self.target))
            self.phase = "SETTLING"
            self.settle_since = self.phase_since = now
        if self.phase == "RECORDING":
            if not settled:
                self.phase = "SETTLING"
                self.phase_since = now
                self.steady_since = None
            elif now-self.phase_since >= self.scene["recording_s"]:
                if self.index == len(self.scene["actions_deg"])-1:
                    self.phase = "DONE"
                else:
                    previous = tuple(self.target)
                    self.index += 1
                    self.begin_action(previous, now)
                    return previous
        if self.phase == "SETTLING":
            if now-self.settle_since >= self.scene["settling_timeout_s"]:
                self.phase = "ABORTED"
            elif not settled:
                self.steady_since = None
            elif self.steady_since is None:
                self.steady_since = now
            elif now-self.steady_since >= self.scene["settling_s"]:
                self.phase = "RECORDING"
                self.phase_since = now
        return tuple(self.target)
