"""Tune the servo center.

Adjust with the keys until the wheels point straight, then press s.
The value is saved in calib.json and car.py loads it on the next run.

  z / c   0.1 degree left / right
  a / d   0.5 degree left / right
  A / D   2 degrees left / right
  r       Reset the trim to 0
  s       Save and quit
  q       Quit without saving
In the terminal a key counts once Enter is pressed (several keys on one line work too; Enter alone is Enter).
"""
import sys

from car import CALIB_FILE, STEER_INVERT, Car, load_calib, load_trim, steer_terms, stop_on_signals
from safe_io import write_json
from web_view import english_keys

MAX_TRIM = 20


def getkeys():
    """The keys of one line typed in the terminal (they count once Enter is pressed). "" when the terminal is gone."""
    line = sys.stdin.readline()
    if line == "":
        return ""
    return english_keys("".join(line.split())) or "\n"     # (Korean-layout keys too: ㅁ is a)


def main():
    print(__doc__)
    stop_on_signals()       # aicar stop, or the ssh session dropping, ends this like Ctrl+C.
    car = Car()
    trim = load_trim()
    # In steering terms (negative = left), as the keys say. The trim itself is added to the servo angle as it is, and
    # with STEER_INVERT the servo turns the other way: so the key's step is turned round there.
    sign = -1 if STEER_INVERT else 1
    steps = {k: sign * v for k, v in {"z": -0.1, "c": 0.1, "a": -0.5, "d": 0.5, "A": -2, "D": 2}.items()}
    try:
        while True:
            car.servo.angle = trim
            trim = round(trim, 1)
            print(f"\rtrim = {steer_terms(trim):+.1f}° (negative = left)   key, then Enter: ", end="", flush=True)
            keys = getkeys()
            if keys == "":
                keys = "q"      # The terminal is gone (ssh dropped): quit without saving.
            done = False
            for key in keys:
                trim, done = apply_key(key, trim, steps, car)
                if done:
                    break
            if done:
                break
    except KeyboardInterrupt:
        print("\nQuit without saving")
    finally:
        car.close()


def apply_key(key, trim, steps, car):
    """One key of tune_center: (the trim, whether to stop)."""
    if key in steps:
        return max(-MAX_TRIM, min(MAX_TRIM, trim + steps[key])), False
    if key == "r":
        return 0.0, False
    if key == "s":
        # A new center makes the learned running bias stale, so clear it.
        data = load_calib()     # Keep other saved values.
        data.update(steer_trim=trim, steer_bias=0.0)
        write_json(CALIB_FILE, data)
        car.trim, car.bias = trim, 0.0
        print(f"\nSaved: {CALIB_FILE} (trim {steer_terms(trim):+.1f}, negative = left)")
        return trim, True
    if key in ("q", "\x03"):
        print("\nQuit without saving")
        return trim, True
    return trim, False


if __name__ == "__main__":
    main()
