"""How far the car has driven, frame by frame: for junction and stop-point decisions that count distance, not frames.

Distance comes from the motor command (cm/s per unit of command), pulled toward the speed measured on a line when there
is one (EndRuler). Steering and turns do not use this.
"""

CM_PER_CMD = 25.0       # cm/s at motor command 1.0 (lane_follow.MOTOR_CM_PER_CMD gives the drive's).
MEASURED_WEIGHT = 0.5   # How much a speed measured on a line counts against the one from the command.
MEASURED_RANGE = (0.5, 1.6)     # A measured speed outside this share of the commanded one is a misread (a jump to the
                                # other line's end), not blended in.
MIN_MEASURED = 3.0      # cm/s: a measured speed below this, while driving, is a bad reading.
MAX_DT = 0.5            # s: a longer frame gap is not driving (the motor watchdog stops the car after 0.5 s). A stop for
                        # the figure passes command 0, so it counts nothing anyway.
SLIDE_SEC = 0.18        # After the motor stops the car slides on about this long at its speed (lane_follow.STOP_SLIDE_SEC):
                        # counted as a slowing over twice that time, so tracked shapes stay where they are after a stop.
SCALE_RANGE = (0.5, 1.5)    # The learned correction (lines on the floor coming closer) stays within this.
SCALE_RATE = 0.1        # How far it moves toward each frame's reading (an average over about 10 frames).


class Odometer:
    def __init__(self, cm_per_cmd=CM_PER_CMD, slide_sec=SLIDE_SEC):
        self.cm_per_cmd, self.slide_sec = cm_per_cmd, slide_sec     # (lane_follow passes its own: one setting for both)
        self.s = 0.0            # Distance driven since the start, in cm (reversing takes it back).
        self.ds = 0.0           # This frame's part of it.
        self.speed = 0.0        # cm/s used this frame.
        self.t = None
        self.coast_v, self.coast_left = 0.0, 0.0     # The slide after a stop: the speed it started at, and time left.
        self.scale = 1.0        # Learned: real cm per raw cm, from tracked lines coming closer (correct()).
        self.raw = 0.0          # Distance by the motor command alone (cm_per_cmd, no scale or measured speed): what the
                                # trackers measure the real scale against.

    def update(self, now, cmd, measured=None):
        """Advance to `now`. cmd: the motor command that has been moving the car since the last frame (the one sent then).
        measured: a speed read on a line (cm/s), or None."""
        dt = 0.0 if self.t is None else min(max(now - self.t, 0.0), MAX_DT)
        self.raw += cmd * self.cm_per_cmd * dt
        speed = cmd * self.cm_per_cmd * self.scale
        if measured is not None and measured >= MIN_MEASURED and cmd > 0 \
                and MEASURED_RANGE[0] * speed <= measured <= MEASURED_RANGE[1] * speed:     # (a spike is not blended in)
            speed = (1 - MEASURED_WEIGHT) * speed + MEASURED_WEIGHT * measured
        if cmd == 0 and self.speed > 0 and self.coast_left <= 0:      # Just stopped: the slide begins.
            self.coast_v, self.coast_left = self.speed, 2 * self.slide_sec
        slide = 0.0
        if cmd == 0 and self.coast_left > 0:       # Slowing evenly to 0 over 2 x SLIDE_SEC: speed x SLIDE_SEC in all.
            total = 2 * self.slide_sec
            used = min(dt, self.coast_left)
            v0 = self.coast_v * self.coast_left / total
            v1 = self.coast_v * (self.coast_left - used) / total
            slide = (v0 + v1) / 2 * used
            self.coast_left -= used
            self.raw += slide / max(self.scale, 1e-6)     # The slide is real driving: in raw too, so the scale stays unbiased.
        elif cmd != 0:
            self.coast_left = 0.0
        self.speed = speed
        self.ds = speed * dt + slide
        self.s += self.ds
        self.t = now
        return self.s

    def correct(self, ratio):
        """ratio: real cm per raw cm, read from lines on the floor coming closer (JunctionTracker.ratio). The motor's
        real speed differs from cm_per_cmd (battery, floor): the scale moves toward it. The ratio is measured against the
        raw distance, which the scale does not change, so it settles on the real value and stays (no correction of a
        correction). None while the car stands (nothing to read)."""
        if ratio is None or ratio <= 0:
            return
        target = min(max(ratio, SCALE_RANGE[0]), SCALE_RANGE[1])
        self.scale += SCALE_RATE * (target - self.scale)
