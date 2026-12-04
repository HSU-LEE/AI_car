"""How far the car has driven, frame by frame: for junction and stop-point decisions that count distance, not frames.

Distance comes from the motor command (cm/s per unit of command), pulled toward the speed measured on a line when there
is one (EndRuler). Steering and turns do not use this.
"""

CM_PER_CMD = 25.0       # cm/s at motor command 1.0 (lane_follow.MOTOR_CM_PER_CMD gives the drive's).
MEASURED_WEIGHT = 0.5   # How much a speed measured on a line counts against the one from the command.
MIN_MEASURED = 3.0      # cm/s: a measured speed below this, while driving, is a bad reading.
MAX_DT = 0.1            # s: a longer frame gap (a stop for the figure, a stall) is not driving.
SCALE_RANGE = (0.5, 1.5)    # The learned correction (lines on the floor coming closer) stays within this.
SCALE_RATE = 0.15       # How fast it follows each frame's reading.


class Odometer:
    def __init__(self, cm_per_cmd=CM_PER_CMD):
        self.cm_per_cmd = cm_per_cmd
        self.s = 0.0            # Distance driven since the start, in cm (reversing takes it back).
        self.ds = 0.0           # This frame's part of it.
        self.speed = 0.0        # cm/s used this frame.
        self.t = None
        self.scale = 1.0        # Learned: real distance per counted distance, from tracked lines coming closer (correct()).

    def update(self, now, cmd, measured=None):
        """Advance to `now`. cmd: the motor command that has been moving the car since the last frame (the one sent then).
        measured: a speed read on a line (cm/s), or None."""
        dt = 0.0 if self.t is None else min(max(now - self.t, 0.0), MAX_DT)
        speed = cmd * self.cm_per_cmd * self.scale
        if measured is not None and measured >= MIN_MEASURED and cmd > 0:
            speed = (1 - MEASURED_WEIGHT) * speed + MEASURED_WEIGHT * measured
        self.speed = speed
        self.ds = speed * dt
        self.s += self.ds
        self.t = now
        return self.s

    def correct(self, ratio):
        """ratio: how far lines on the floor came closer per cm counted (JunctionTracker.ratio). The motor's real speed
        differs from cm_per_cmd (battery, floor): the scale follows it, so later distances are right."""
        if ratio is None or ratio <= 0:
            return
        new = self.scale * (ratio ** SCALE_RATE)
        self.scale = min(max(new, SCALE_RANGE[0]), SCALE_RANGE[1])
