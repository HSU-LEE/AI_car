"""Keyboard drive.

  w / s     Speed +0.1 / -0.1 (negative = reverse)
  a / d     Steer 5 degrees left / right
  space     Stop (speed 0)
  c         Center the steering
  q         Quit

Moving with no key for IDLE_STOP_SEC (3 s) stops the car: a Wi-Fi link that dies without closing leaves the Pi
waiting for keys that never come. Press w (or s) again to go on.

Steering uses car.py STEER_LIMIT and the center trim in calib.json.
"""
import argparse
import os
import select
import sys
import termios
import time
import tty

from car import STEER_LIMIT, Car, stop_on_signals

IDLE_STOP_SEC = 3.0     # Moving with no key for this long: stop (see the notes above).



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-speed", type=float, default=0.6, help="maximum speed (0 to 1)")
    args = ap.parse_args()
    if not 0.0 <= args.max_speed <= 1.0:        # (NaN fails this too: it would read as full power)
        ap.error("--max-speed must be 0 to 1")

    print(__doc__)
    stop_on_signals()       # aicar stop, or the ssh session dropping, stops the car like Ctrl+C.
    car = Car()
    car.center()
    speed, angle = 0.0, 0.0
    last_key = time.monotonic()
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    tty.setcbreak(fd)
    try:
        while True:
            print(f"\rspeed {speed:+.1f}  steer {angle:+3.0f} deg   ", end="", flush=True)
            if not select.select([fd], [], [], 0.1)[0]:
                if speed != 0.0 and time.monotonic() - last_key > IDLE_STOP_SEC:
                    speed = 0.0
                    car.drive(0.0)
                    print(f"\n  no key for {IDLE_STOP_SEC:g} s: stopped (w / s to go on)")
                continue
            data = os.read(fd, 1)       # One byte from the terminal itself: Python's own buffer would hold a second key back.
            if not data:        # The terminal is gone (ssh dropped): nobody can steer or stop it any more.
                break
            key = data.decode(errors="ignore")
            last_key = time.monotonic()
            if key == "w":
                speed = min(args.max_speed, round(speed + 0.1, 1))
            elif key == "s":
                speed = max(-args.max_speed, round(speed - 0.1, 1))
            elif key == "a":
                angle = max(-STEER_LIMIT, angle - 5)
            elif key == "d":
                angle = min(STEER_LIMIT, angle + 5)
            elif key == "c":
                angle = 0.0
            elif key == " ":
                speed = 0.0
            elif key == "q":
                break
            car.steer(angle)
            car.drive(speed)
    except KeyboardInterrupt:
        pass
    finally:
        car.close()     # First: a terminal already gone (ssh dropped) makes the next line fail.
        try:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)
        except (OSError, termios.error):    # (termios.error is not an OSError: the terminal is gone)
            pass
        print("\nStopped")


if __name__ == "__main__":
    main()
