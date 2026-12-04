"""Start button on GPIO21 (pin 40, the other side to GND pin 39).

A short press starts the drive, pauses it, or resumes it. Holding it for hold_sec puts the car back to waiting for a start.
A fresh start first turns the front wheels left, right and back to center (the steering check). A short press during it
does nothing (an extra tap must not cancel the start); holding the button 1 s cancels it.
With press_stop, a press while driving stops the motor the moment it goes down. The Pi's green LED shows the state:
off waiting, blinking for the check, on while the course runs, two blinks every 2 s paused, and a count while held.
Settings live in button.json next to this file on the Pi, so they hold without the Mac. aicar push leaves *.json alone.

  python start_button.py show                  current settings
  python start_button.py on | off              use the button for aicar go, or start at once as before
  python start_button.py hold restart | keep   after a long hold: start again from step 1, or carry on from where it stopped
  python start_button.py hold-sec 3            seconds for a long hold (1 to 10)
  python start_button.py test [seconds]        print presses and the state they lead to, without the motor
  python start_button.py sweep on | off        before a fresh start, turn the front wheels slowly left, right, and back to center
  python start_button.py sweep-speed slow | normal | fast    how long that takes (3, 1.8, 1.2 s, after a 0.5 s pause)
  python start_button.py sweep-test            run the steering check once now (servo only, the motor stays off)
  python start_button.py led on | off          show the button states on the Pi's green LED (needs: aicar led setup)
  python start_button.py press-stop on | off   while driving, pressing stops the car at once (off: when let go)
  python start_button.py led-test              show every LED pattern once, with its name
"""
import math
import sys
import threading
import time
from pathlib import Path

from safe_io import read_json, write_json

PIN = 21
BOUNCE_SEC = 0.03           # A change shorter than this is contact bounce, not a press.
POLL_SEC = 0.005
SETTINGS_FILE = Path(__file__).with_name("button.json")
DEFAULTS = {"enabled": True, "hold": "restart", "hold_sec": 3.0, "sweep": True, "sweep_speed": "normal", "led": True, "press_stop": True}
HOLD_MIN, HOLD_MAX = 1.0, 10.0

SWEEP_DEG = 20.0            # How far the steering check turns each way. Under the steering limit, so the servo never hits its end.
SWEEP_SETTLE = 0.3          # Seconds at center at the end, for the servo to settle before driving.
SWEEP_RETURN = 2.0          # The last part, right back to center, takes this many times as long as center to left.
SWEEP_SEC = {"slow": 3.0, "normal": 1.8, "fast": 1.2}      # The moving check, settle included (SWEEP_DELAY comes before it).
SWEEP_DELAY = 0.5           # Seconds the wheels stay at center after the press, before the check moves them (hand off the car).

WAIT, RUN, PAUSE = "WAIT", "RUN", "PAUSE"
NAMES = {WAIT: "waiting for the start button", RUN: "driving", PAUSE: "paused"}


def clean_settings(raw):
    """Settings with every value checked. A missing or bad value takes its default."""
    s = dict(DEFAULTS)
    if not isinstance(raw, dict):
        return s
    if isinstance(raw.get("enabled"), bool):
        s["enabled"] = raw["enabled"]
    if raw.get("hold") in ("restart", "keep"):
        s["hold"] = raw["hold"]
    sec = raw.get("hold_sec")
    if isinstance(sec, (int, float)) and not isinstance(sec, bool) and HOLD_MIN <= sec <= HOLD_MAX:
        s["hold_sec"] = float(sec)
    if isinstance(raw.get("sweep"), bool):
        s["sweep"] = raw["sweep"]
    if raw.get("sweep_speed") in SWEEP_SEC:
        s["sweep_speed"] = raw["sweep_speed"]
    for key in ("led", "press_stop"):
        if isinstance(raw.get(key), bool):
            s[key] = raw[key]
    return s


def load_settings(path=SETTINGS_FILE):
    try:
        return clean_settings(read_json(path))
    except (OSError, ValueError):
        return dict(DEFAULTS)


def save_settings(settings, path=SETTINGS_FILE):
    s = clean_settings(settings)
    write_json(path, s)     # Whole or not at all, even if the battery is pulled while saving.
    return s


def describe(s):
    if not s["enabled"]:
        return "button OFF (aicar go starts driving at once)"
    after = "start again from step 1" if s["hold"] == "restart" else "carry on from where it stopped"
    sweep = (f"steering check before a fresh start: ON ({s['sweep_speed']}, {SWEEP_DELAY + SWEEP_SEC[s['sweep_speed']]:g} s)"
             if s["sweep"] else "steering check before a fresh start: OFF")
    led = "green LED: ON (on while driving)" if s["led"] else "green LED: OFF"
    stop = "pressing while driving stops at once" if s["press_stop"] else "pressing while driving stops when let go"
    return f"button ON: tap = start / pause / resume, hold {s['hold_sec']:g} s = wait for start ({after})\n{sweep}\n{led}, {stop}"


class Sweep:
    """The steering check: center -> left -> right (a sine), then slower from right back to center (eased to a stop),
    then a short rest at center.

    angle(now) gives the steering angle (negative = left), or None once the check is over. Time is passed in."""

    def __init__(self, start, speed="normal", deg=SWEEP_DEG, delay=None):
        self.delay = SWEEP_DELAY if delay is None else delay
        self.start, self.deg = start + self.delay, deg      # The movement starts after the delay (center meanwhile).
        self.sweep = SWEEP_SEC.get(speed, SWEEP_SEC["normal"])
        self.total = self.delay + self.sweep        # From the press to driving.
        quarter = (self.sweep - SWEEP_SETTLE) / (3 + SWEEP_RETURN)     # Center to left.
        self.period = 4 * quarter
        self.left_at, self.right_at = quarter, 3 * quarter
        self.center_at = self.right_at + SWEEP_RETURN * quarter

    def angle(self, now):
        t = max(0.0, now - self.start)      # Before the start (the delay) this is 0: the wheels at center.
        if t >= self.sweep:
            return None
        if t >= self.center_at:
            return 0.0
        if t >= self.right_at:      # Right to center: a half cosine, so it slows down into center.
            u = (t - self.right_at) / (self.center_at - self.right_at)
            return self.deg * (1 + math.cos(math.pi * u)) / 2
        return -self.deg * math.sin(2 * math.pi * t / self.period)


class Presses:
    """Raw button levels in, "tap" and "hold" events out. Time is passed in, so it runs the same without the button.

    A tap is a press released before hold_sec. A hold fires the moment hold_sec is reached, while still held,
    and its release is not a tap. A button already held when this starts counts only after it is released once.
    Also "down" the moment it is pressed, and "count1", "count2" ... at each whole second it is held before the hold."""

    def __init__(self, hold_sec=DEFAULTS["hold_sec"], bounce=BOUNCE_SEC):
        self.hold_sec, self.bounce = hold_sec, bounce
        self.level = None           # Debounced level: True pressed.
        self.raw = None
        self.raw_since = 0.0
        self.down_at = None
        self.held = False
        self.counted = 0            # Whole seconds of this press already reported.
        self.ready = False          # False until the button is seen released.

    def feed(self, pressed, now):
        events = []
        if pressed != self.raw:
            self.raw, self.raw_since = pressed, now
        if self.level is None:
            self.level = pressed
            self.ready = not pressed
            return events
        if self.raw != self.level and now - self.raw_since >= self.bounce:
            self.level = self.raw
            if not self.ready:
                self.ready = not self.level
            elif self.level:
                self.down_at, self.held, self.counted = self.raw_since, False, 0
                events.append("down")
            elif self.down_at is not None:
                if not self.held:
                    events.append("tap")
                self.down_at, self.held = None, False
        if self.ready and self.level and self.down_at is not None and not self.held:
            held_for = now - self.down_at
            if held_for >= self.hold_sec:
                self.held = True
                events.append("hold")
            else:
                while self.counted + 1 <= held_for and self.counted + 1 < self.hold_sec:
                    self.counted += 1
                    events.append(f"count{self.counted}")
        return events


class StartControl:
    """WAIT -> tap -> RUN -> tap -> PAUSE -> tap -> RUN. A hold in RUN or PAUSE goes back to WAIT.

    handle() returns what the drive has to do: "start" (fresh course), "resume", "pause", "wait", or None.
    press_stop: pressing while driving pauses at once (on "down"); releasing that same press then does nothing more."""

    def __init__(self, hold="restart", press_stop=False):
        self.hold, self.press_stop = hold, press_stop
        self.state = WAIT
        self.fresh = True           # The next start runs the course from the first step.
        self.swallow = False        # The release of a press that already acted is not a tap.

    def handle(self, event):
        if event == "down":
            if self.press_stop and self.state == RUN:
                self.state, self.swallow = PAUSE, True
                return "pause"
            return None
        if event == "tap" and self.swallow:
            self.swallow = False
            return None
        if event == "hold":
            self.swallow = False
        if event == "tap":
            if self.state == WAIT:
                self.state = RUN
                if self.fresh:
                    self.fresh = False
                    return "start"
                return "resume"
            if self.state == RUN:
                self.state = PAUSE
                return "pause"
            if self.state == PAUSE:
                self.state = RUN
                return "resume"
        elif event == "hold" and self.state in (RUN, PAUSE):
            self.state = WAIT
            self.fresh = self.hold == "restart"
            return "wait"
        return None

    def cancel(self, swallow=False):
        """A press during the steering check: back to waiting, and the next start is still a fresh one.
        swallow: the press is still down, so its release must not start the car again."""
        self.state, self.fresh, self.swallow = WAIT, True, swallow

    def finished(self):
        """The course ran to its end: wait for a start, which runs it again from the first step."""
        self.state, self.fresh = WAIT, True


LED_SAVED = Path("/tmp/aicar-led-trigger")    # The LED's own trigger, kept for aicar stop (stop_all.sh) after a killed drive.
LED_DEFAULT = "mmc0"            # A Pi 4's green LED out of the box: SD card activity.
LED_NAMES = ("ACT", "led0")      # The green LED on a Pi 4: ACT on current Raspberry Pi OS, led0 on older ones.
LED_DIR = Path("/sys/class/leds")
SWEEP = "SWEEP"                  # Not a StartControl state: the steering check, shown on the LED.

# Steady patterns per state, repeated: (on, seconds) pairs. RUN is on all the time, WAIT off.
LED_STATE = {
    WAIT: [(0, 1.0)],
    RUN: [(1, 1.0)],
    SWEEP: [(1, 0.15), (0, 0.15)],
    PAUSE: [(1, 0.12), (0, 0.12), (1, 0.12), (0, 1.64)],        # Two short blinks every 2 s.
}
# One-time patterns for a press, shown over the state pattern, which follows when they end.
LED_FLASH = {
    "count1": [(1, 0.12), (0, 0.1)],
    "count2": [(1, 0.12), (0, 0.12), (1, 0.12), (0, 0.1)],
    "hold": [(1, 0.05), (0, 0.05)] * 6,                         # Held long enough: let go.
    "nothing": [(1, 0.6), (0, 0.2)],                            # A hold or press that changes nothing, or a cancelled start.
    "resume": [(0, 0.15), (1, 0.15), (0, 0.15)],
    "pause": [(0, 0.1)],
}


class StatusLed:
    """The Pi's green LED as the start button's display. A thread draws the pattern, so the drive loop never waits on it.

    Needs write access to the LED (aicar led setup). Without it, nothing is shown and the drive goes on (ok is False).
    close() gives the LED back to what it did before (normally SD card activity)."""

    def __init__(self, base=LED_DIR, names=LED_NAMES, clock=time.monotonic, saved=LED_SAVED):
        self.clock, self.saved = clock, saved
        self.dir = next((base / n for n in names if (base / n).exists()), None)
        self.ok, self.error, self.old_trigger = False, None, None
        self.state, self.flash, self.flash_t, self.held = WAIT, None, 0.0, False
        self.lock = threading.Lock()
        self._stop = threading.Event()
        self._level = None
        if self.dir is None:
            self.error = "no LED found under /sys/class/leds"
            return
        try:
            text = (self.dir / "trigger").read_text()
            current = text[text.index("[") + 1:text.index("]")] if "[" in text else None
            if current in (None, "none"):       # Left so by a drive that was killed: not the LED's own setting.
                try:
                    current = Path(saved).read_text().strip() or LED_DEFAULT
                except OSError:
                    current = LED_DEFAULT
            self.old_trigger = current
            try:
                Path(saved).write_text(current + "\n")
            except OSError:
                pass
            (self.dir / "trigger").write_text("none")
            self._write(0)
            self.ok = True
        except (OSError, ValueError) as e:
            self.error = f"{type(e).__name__}: {e}"
            if self.old_trigger:
                try:
                    (self.dir / "trigger").write_text(self.old_trigger)
                except OSError:
                    pass
            return
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _write(self, on):
        if on != self._level:
            (self.dir / "brightness").write_text("1" if on else "0")
            self._level = on

    def set_state(self, state):
        with self.lock:
            self.state = state

    def hold(self, down):
        """While the button is held the LED is off (the counts flash over it), so the press shows at once."""
        with self.lock:
            self.held = down

    def show(self, name):
        with self.lock:
            self.flash, self.flash_t = LED_FLASH[name], self.clock()

    def level(self, now):
        """On or off at this moment. Used by the thread, and by the tests with their own clock."""
        with self.lock:
            if self.flash is not None:
                t = now - self.flash_t
                for on, sec in self.flash:
                    if t < sec:
                        return on
                    t -= sec
                self.flash = None
            if self.held:
                return 0
            pattern = LED_STATE[self.state]
        t = now % sum(sec for _, sec in pattern)
        for on, sec in pattern:
            if t < sec:
                return on
            t -= sec
        return pattern[-1][0]

    def _run(self):
        while not self._stop.wait(0.01):
            try:
                self._write(self.level(self.clock()))
            except OSError as e:
                self.error, self.ok = f"{type(e).__name__}: {e}", False
                return

    def close(self):
        self._stop.set()
        if getattr(self, "thread", None):
            self.thread.join(timeout=1)
        if self.dir is not None and self.old_trigger:
            try:
                (self.dir / "trigger").write_text(self.old_trigger)
            except OSError:
                pass


def led_feedback(led, event, act, state):
    """Show a button event on the LED. act is what StartControl.handle() returned for it (None: nothing changed)."""
    if led is None:
        return
    if event == "down":
        led.hold(True)
        if act == "pause":
            led.set_state(state)
        return
    if event.startswith("count"):
        if event in LED_FLASH:
            led.show(event)
        return
    led.hold(False)
    if event == "hold":
        led.show("hold" if act == "wait" else "nothing")
    elif act == "resume":
        led.show("resume")
    elif act == "pause":
        led.show("pause")
    led.set_state(state)


class ButtonReader:
    """Reads GPIO21 in a background thread and queues tap and hold events. take() returns those seen since the last call."""

    def __init__(self, hold_sec=DEFAULTS["hold_sec"], pin=PIN):
        from gpiozero import Button
        self.button = Button(pin, pull_up=True, bounce_time=None)
        self.presses = Presses(hold_sec)
        self.events = []
        self.lock = threading.Lock()
        self.error = None
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        fails = 0
        while not self._stop.is_set():
            try:
                pressed = self.button.is_pressed
                fails = 0
            except Exception as e:      # Kept failing (20 reads, 0.1 s): stop reading and say so once.
                fails += 1
                if fails >= 20:
                    self.error = e
                    print(f"\n[error] start button stopped working: {type(e).__name__}: {e}. "
                          f"Ctrl+C or aicar stop still stops the car.", flush=True)
                    return
                time.sleep(POLL_SEC)
                continue
            ev = self.presses.feed(pressed, time.monotonic())
            if ev:
                with self.lock:
                    self.events.extend(ev)
            time.sleep(POLL_SEC)

    def pressed(self):
        return bool(self.presses.level)

    def take(self):
        with self.lock:
            ev, self.events = self.events, []
        return ev

    def close(self):
        self._stop.set()
        self.thread.join(timeout=1)
        self.button.close()


def test(seconds=30):
    s = load_settings()
    print(describe(s))
    print(f"Press the button for {seconds:g} s. The motor does not move.")
    reader = ButtonReader(s["hold_sec"])
    ctl = StartControl(s["hold"], s["press_stop"])
    print(f"state: {NAMES[ctl.state]}", flush=True)
    end = time.monotonic() + seconds
    try:
        while time.monotonic() < end:
            for ev in reader.take():
                act = ctl.handle(ev)
                print(f"{ev:6s} -> {act or '-':6s}  state: {NAMES[ctl.state]}", flush=True)
            time.sleep(0.02)
    except KeyboardInterrupt:
        pass
    finally:
        reader.close()
    print("test done")


def sweep_test(s):
    """The steering check once, servo only. The motor gets no command but stop."""
    from car import Car
    car = Car()
    sw = Sweep(time.monotonic(), s["sweep_speed"])
    print(f"Steering check: left, right, center ({sw.total:g} s). The motor stays off.", flush=True)
    try:
        car.stop()
        while True:
            a = sw.angle(time.monotonic())
            if a is None:
                break
            car.steer(a)
            time.sleep(0.02)
        print("done: wheels at center")
    except KeyboardInterrupt:
        print("stopped")
    finally:
        car.close()     # Motor stopped, wheels centered.


def led_test():
    """Every pattern once, named, so it can be checked by eye. The motor and servo are not touched."""
    led = StatusLed()
    if not led.ok:
        raise SystemExit(f"Cannot drive the green LED ({led.error}). Run on the Mac: aicar led setup")
    shows = [("waiting: off", WAIT, None, 2.0), ("steering check: blinking", SWEEP, None, 2.0), ("driving: on", RUN, None, 2.0),
             ("paused: two blinks every 2 s", PAUSE, None, 4.0), ("held 1 s: one blink", WAIT, "count1", 1.0),
             ("held 2 s: two blinks", WAIT, "count2", 1.0), ("held 3 s: flutter, let go", WAIT, "hold", 1.0),
             ("nothing changed / cancelled: one long", WAIT, "nothing", 1.2), ("resume: off-on-off, then on", RUN, "resume", 1.5)]
    try:
        for name, state, flash, sec in shows:
            print(name, flush=True)
            led.set_state(state)
            if flash:
                led.show(flash)
            time.sleep(sec)
        print("done: the LED goes back to SD card activity")
    except KeyboardInterrupt:
        print("stopped")
    finally:
        led.close()


def main(argv):
    s = load_settings()
    cmd = argv[0] if argv else "show"
    if cmd == "show":
        pass
    elif cmd in ("on", "off"):
        s["enabled"] = cmd == "on"
        s = save_settings(s)
    elif cmd == "hold" and len(argv) == 2 and argv[1] in ("restart", "keep"):
        s["hold"] = argv[1]
        s = save_settings(s)
    elif cmd == "hold-sec" and len(argv) == 2:
        try:
            sec = float(argv[1])
        except ValueError:
            sec = None
        if sec is None or not HOLD_MIN <= sec <= HOLD_MAX:
            raise SystemExit(f"hold-sec must be a number from {HOLD_MIN:g} to {HOLD_MAX:g}")
        s["hold_sec"] = sec
        s = save_settings(s)
    elif cmd == "test":
        try:
            sec = float(argv[1]) if len(argv) > 1 else 30.0
        except ValueError:
            sec = -1.0
        if not 0 < sec <= 3600:
            raise SystemExit("test seconds must be a number from 1 to 3600")
        test(sec)
        return
    elif cmd == "sweep" and len(argv) == 2 and argv[1] in ("on", "off"):
        s["sweep"] = argv[1] == "on"
        s = save_settings(s)
    elif cmd == "sweep-speed" and len(argv) == 2 and argv[1] in SWEEP_SEC:
        s["sweep_speed"] = argv[1]
        s = save_settings(s)
    elif cmd == "sweep-test":
        sweep_test(s)
        return
    elif cmd in ("led", "press-stop") and len(argv) == 2 and argv[1] in ("on", "off"):
        s["led" if cmd == "led" else "press_stop"] = argv[1] == "on"
        s = save_settings(s)
    elif cmd == "led-test":
        led_test()
        return
    else:
        raise SystemExit("usage: start_button.py [show | on | off | hold restart|keep | hold-sec N | test [seconds] | "
                         "sweep on|off | sweep-speed slow|normal|fast | sweep-test | led on|off | press-stop on|off | led-test]")
    print(describe(s))


if __name__ == "__main__":
    main(sys.argv[1:])
