"""Tune the servo center.

Adjust with the keys until the wheels point straight, then press s.
The value is saved in calib.json and car.py loads it on the next run.

  z / c   0.1 degree left / right
  a / d   0.5 degree left / right
  A / D   2 degrees left / right
  r       Reset the trim to 0
  s       Save and quit
  q       Quit without saving
"""
import sys
import termios
import tty

from car import CALIB_FILE, STEER_INVERT, Car, load_calib, load_trim, steer_terms, stop_on_signals
from safe_io import write_json

MAX_TRIM = 20


def getkey():
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        return sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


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
            print(f"\rtrim = {steer_terms(trim):+.1f}° (negative = left)   ", end="", flush=True)
            key = getkey()
            if key in steps:
                trim = max(-MAX_TRIM, min(MAX_TRIM, trim + steps[key]))
            elif key == "r":
                trim = 0.0
            elif key == "s":
                # A new center makes the learned running bias stale, so clear it.
                data = load_calib()     # Keep other saved values.
                data.update(steer_trim=trim, steer_bias=0.0)
                write_json(CALIB_FILE, data)
                car.trim, car.bias = trim, 0.0
                print(f"\nSaved: {CALIB_FILE} (trim {steer_terms(trim):+.1f}, negative = left)")
                break
            elif key in ("q", "\x03", ""):     # "" = the terminal is gone (ssh dropped).
                print("\nQuit without saving")
                break
    except KeyboardInterrupt:
        print("\nQuit without saving")
    finally:
        car.close()


if __name__ == "__main__":
    main()
