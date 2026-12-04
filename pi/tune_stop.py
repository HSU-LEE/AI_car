"""Register stop points by the shape of the lines (aicar stoppoint). Normally started through tune_landmark.py stop.

  python tune_landmark.py stop          new (the saved one stays until Enter)
  python tune_landmark.py stop --add    add to the saved points

Stand the car exactly where it should stop. The page and the terminal list the line shapes in view, numbered, nearest
first: a lane line's end, a line across, a corner, with how far each is from the car front. Press its number to make it
stop point A (the next free letter). go_to("A") then drives until that shape is that far again. The other shapes in view
are kept with it, so a like shape elsewhere is not taken for it.

    1-9             use that shape for the point being registered
    n               next stop point (B, C, ...)
    u               undo the last point
    Enter           save and quit           q           quit without saving   (on the page: press twice)

Then push the car by hand: the page shows how far each registered point still is, and STOP HERE at its place.
A shape marked (!) is seen standing still but not as driving sees it (the reflection test drops it, when that runs: white
lines): pick another if you can.
In the terminal a key counts once Enter is pressed (several keys on one line work too; Enter alone is Enter).
"""
import statistics
import sys
import termios
import time

import cv2

import junction
import landmarks
import lane_follow as lf
from web_view import terminal_lines

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
VIEW_FRAMES = 5         # Frames a pick is measured over (median distance), with the car standing still.
MATCH_CM = 3.0          # A shape in a later frame is the picked one when of the same kind within this distance.


def next_name(model, after=None):
    names = set(model.names())
    return next((c for c in LETTERS if c not in names and (after is None or c > after)), None)


def shapes(det, frame):
    """The shapes in view this frame, nearest first: [(kind, z cm from the car front, degrees or None)]."""
    me = sys.modules["lane_follow"]
    return junction.listing(junction.stop_features(det, me))


def measure(cam, det, pick):
    """The picked shape measured over a few frames: (kind, median z, deg), the other shapes seen, and the junction type."""
    kind, z0, deg = pick
    zs, others, kinds = [], [], set()
    for _ in range(VIEW_FRAMES):
        frame = cam.capture_array()
        det.now = time.monotonic()
        det(frame, draw=False)
        now = shapes(det, frame)
        same = [z for k, z, _ in now if k == kind and abs(z - z0) <= MATCH_CM]
        if same:
            zs.append(min(same, key=lambda z: abs(z - z0)))
        others = now
        kinds |= {k for k, _, _ in now}
    if len(zs) < VIEW_FRAMES // 2 + 1:
        return None, None, None
    z = float(statistics.median(zs))
    jtype = junction.classify(kinds - {"corner_L", "corner_R"}, None) if kinds & {"end_L", "end_R"} else None
    return (kind, z, deg), others, jtype


def main(add=False):
    saved = landmarks.StopModel.load() if add else None
    if isinstance(saved, landmarks.OldStops):
        print("\n  The saved stops.json is from the old picture-based registration: starting new.")
        saved = None
    model = saved or landmarks.StopModel()
    name = next_name(model)
    if name is None:
        sys.exit("  All 26 stop points (A-Z) are registered.")
    added = []
    print(f"\n  {'Adding to the saved' if saved else 'New'} stop points{f' ({len(model.points)} saved)' if saved else ''}.")
    print(__doc__.split("\n\n", 2)[2])
    if lf.CAMERA_LOCK is None:
        print("  [warning] Exposure is not locked. Run aicar calibrate first for steadier results.\n")
    # Standing still and picking by eye: the reflection edge test is off here. Close before a junction it reads the short
    # stubs of the lane lines and the corners of the crossing road as soft reflections and drops them (driving keeps it on).
    drive_sharp = lf.REFLECT_SHARP
    lf.REFLECT_SHARP = None
    cam = lf.open_camera()
    stream = lf.Stream(8000, "AICAR stop points", "1-9 use that shape · n next point · u undo · Enter twice save · q twice quit",
                       confirm="\nq")
    det = lf.LaneDetector()
    drive_det = lf.LaneDetector()       # As driving sees it (reflection test on): a shape only the still view finds is marked.
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    # (The terminal stays in its line mode: a key counts once Enter is pressed.)
    note, listed = None, []
    try:
        while True:
            frame = cam.capture_array()
            det.now = drive_det.now = time.monotonic()      # lane_end's hold times run on it.
            _, _, view = det(frame, draw=True)
            listed = shapes(det, frame)[:9]
            unseen = set()
            if lf.reflect_on():     # (With the reflection filter off, as for black tape, driving sees the same.)
                lf.REFLECT_SHARP = drive_sharp
                try:
                    drive_det(frame, draw=False)
                    driving = shapes(drive_det, frame)
                finally:
                    lf.REFLECT_SHARP = None
                unseen = {k for k, (kind, z, _) in enumerate(listed)
                          if not any(kd == kind and abs(zd - z) <= MATCH_CM for kd, zd, _ in driving)}
            for k, (kind, z, deg) in enumerate(listed):
                y = int(min(lf.screen_y(z), lf.FRAME_H - 4))
                lf.chip(view, f"{k + 1} {landmarks.StopModel.describe(kind, z, deg)}{' (!)' if k in unseen else ''}",
                        8 + 210 * (k % 3), max(y - 20, 0), lf.C_AT, 0.42)
                lf.dashed_hline(view, y, lf.C_AT, dash=6, gap=6)
            seen = []
            for nm in model.names():        # Each registered point: the same kind nearest its place, and how far to go.
                p = model.points[nm]
                like = [z for k, z, d in listed if k == p["kind"]]
                if like:
                    z = min(like, key=lambda z: abs(z - p["z"]))
                    left = z - p["z"]
                    seen.append(f"{nm} {'STOP HERE' if left <= 0 else f'{left:.1f}cm to go'}")
            side = lf.Canvas(frame.shape[:2], fill=0)
            text = [f"{nm}: {landmarks.StopModel.describe(p['kind'], p['z'], p.get('deg'))}" + (f" ({p['type']})" if p.get("type") else "")
                    for nm, p in sorted(model.points.items())]
            text += ["", f"registering {name}: press the number of a shape",
                     "push the car by hand: how far each point still is"] + seen
            for k, line in enumerate(text[-12:]):
                side.putText(line, (10, 30 + 26 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            stream.update(lf.Canvas.hstack([view, side]))
            shown = "  ".join(f"{k + 1}) {landmarks.StopModel.describe(kind, z, deg)}{' (!)' if k in unseen else ''}"
                              for k, (kind, z, deg) in enumerate(listed)) or "no shape in view"
            print(f"\r  [{name}] {shown}   {' | '.join(seen)}      ", end="", flush=True)
            if note:
                print(f"\n  {note}")
                note = None
            keys = stream.read_keys(terminal=False) + terminal_lines(sys.stdin.fileno())
            for key in keys.lower():
                if key.isdigit() and key != "0":
                    k = int(key) - 1
                    if k >= len(listed):
                        note = f"No shape {key} in view"
                        continue
                    feature, others, jtype = measure(cam, det, listed[k])
                    if feature is None:
                        note = "That shape did not stay in view: keep the car still and try again"
                        continue
                    note = "Registered " + model.add(name, feature, others, jtype)
                    if k in unseen:
                        note += ("  (!) driving does not see this shape here now (the reflection test drops it): it may be"
                                 " missed on the way; a shape without (!) is safer")
                    added.append(name)
                    nxt = next_name(model)
                    if nxt:
                        name = nxt
                elif key == "n":
                    nxt = next_name(model, name)
                    if nxt is None:
                        note = "All 26 stop points (A-Z) are registered"
                        continue
                    name, note = nxt, f"Next stop point: {nxt}"
                elif key == "u":
                    if added:
                        gone = added.pop()
                        model.undo(gone)
                        name, note = gone, f"Point {gone} undone"
                elif key in ("\n", "\r"):
                    if not model.points:
                        note = "Nothing registered yet, nothing to save"
                        continue
                    model.save()
                    print(f"\n\n  Saved {len(model.points)} stop point(s) in {landmarks.STOP_FILE.name}: {', '.join(model.names())}."
                          " In course.py: go_to(\"A\") (STOP_POINTS_ON = True).")
                    return
                elif key == "q":
                    print("\n\n  Quit without saving.")
                    return
    except KeyboardInterrupt:
        print("\n\n  Quit without saving.")
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
        cam.stop()


if __name__ == "__main__":
    main("--add" in sys.argv[1:])
