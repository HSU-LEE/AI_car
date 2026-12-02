"""Where the time of one drive frame goes, measured on the Pi: camera, each part of detection, the person check, and the
browser view (drawing it and packing it for the page). The motor and servo are not touched.

  python frame_timing.py [frames] [--course follow|go] [--threads N]       (aicar timing)

The course is a lane follow (or go(): a junction ahead), not course.py's, so every part a drive uses is in the numbers.
Runs the frames twice: as when nobody watches the page, and as when someone does (every frame drawn).
Per part: median, 95th percentile and worst, in ms. Frames over 50 ms (late steering) and over 500 ms (the motor
watchdog stops the car) are counted, and how old a frame already was when the loop got it.
"""
import argparse
import contextlib
import io
import statistics
import time

# Parts timed inside Driver.tick: (class name, method name, label). Wrapped from here only, the drive code is not changed.
PARTS = [
    ("LaneDetector", "line_mask", "line mask"),
    ("LaneDetector", "sign_area", "floor signs"),
    ("LaneDetector", "drop_reflections", "reflections"),
    ("LaneDetector", "find_registered_crosswalk", "crosswalk (registered)"),
    ("LaneDetector", "find_stripes", "crosswalk stripes"),
    ("LaneDetector", "find_lines", "band lines"),
    ("LaneDetector", "sharp_bend", "sharp bends"),
    ("LaneDetector", "lane_end", "lane end"),
    ("LaneDetector", "find_gap", "gap"),
    ("LaneTracker", "update", "lane tracker"),
    ("junction", "features", "junction shapes (v2)"),
    ("junction", "ridge_rows", "  line across rows"),
    ("junction", "starts_again", "  side road check"),
    ("Driver", "find_stop", "stop points"),
    ("LanePairs", "__call__", "lane pairs"),
    ("PersonWatch", "update", "person"),
    ("TrafficLight", "__call__", "traffic light"),
]


class Clock:
    """Adds up the time spent in wrapped methods, per frame. A method that calls itself is counted once."""

    def __init__(self):
        self.now, self.depth = {}, {}

    def wrap(self, cls, name, label):
        raw = vars(cls).get(name)
        static = isinstance(raw, staticmethod)
        fn = getattr(cls, name)

        def timed(*a, **k):
            if self.depth.get(label):
                return fn(*a, **k)
            self.depth[label] = 1
            t = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                self.now[label] = self.now.get(label, 0.0) + time.perf_counter() - t
                self.depth[label] = 0
        setattr(cls, name, staticmethod(timed) if static else timed)
        return raw

    def take(self):
        out, self.now = self.now, {}
        return out


def course_for(lf, cs, kind):
    if kind == "go":
        return cs._flat([cs.go(), cs.stop(1), cs.finish()])
    return cs._flat([cs.follow(600, until=None), cs.finish()])


def percentile(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def measure(n=120, kind="follow", threads=None):
    with contextlib.redirect_stdout(io.StringIO()):
        import lane_follow as lf
        import course as cs
        import lane_pairs
        import lane_track
        import person
        import cv2
        if threads is not None:
            cv2.setNumThreads(threads)
        cam = lf.open_camera()
        if lf.LATEST_FRAME:
            cam = lf.LatestFrames(cam)       # As the drive takes its pictures.
        detector = lf.load_person()
    import junction
    holders = {"LaneDetector": lf.LaneDetector, "LaneTracker": lane_track.LaneTracker, "LanePairs": lane_pairs.LanePairs,
               "PersonWatch": person.PersonWatch, "TrafficLight": lf.TrafficLight, "junction": junction, "Driver": lf.Driver}
    clock = Clock()
    saved = [(holders[c], m, clock.wrap(holders[c], m, label)) for c, m, label in PARTS if hasattr(holders[c], m)]
    try:
        for watched in (False, True):
            driver = lf.Driver(course_for(lf, cs, kind), 1, None, None, detector, person_thread=lf.PERSON_THREAD)
            rows, ages = [], []
            for k in range(n + 10):
                t0 = time.perf_counter()
                frame = cam.capture_array()
                t1 = time.perf_counter()
                with contextlib.redirect_stdout(io.StringIO()):
                    _, _, dbg = driver.tick(frame, time.monotonic(), watched)
                t2 = time.perf_counter()
                if watched:
                    driver.view(dbg, time.monotonic(), None, web=True).payload()
                t3 = time.perf_counter()
                parts = clock.take()
                try:
                    if isinstance(cam, lf.LatestFrames):
                        raise RuntimeError("the frame thread owns the camera")     # Asking it would take a frame from that thread.
                    stamp = cam.capture_metadata().get("SensorTimestamp")
                    if stamp:
                        ages.append(time.clock_gettime_ns(time.CLOCK_BOOTTIME) / 1e6 - stamp / 1e6)
                except Exception:
                    pass
                if k >= 10:     # The first frames warm up (camera, models).
                    rows.append({"camera wait": t1 - t0, "detect+steer": t2 - t1, "view": t3 - t2, "frame": t3 - t0, **parts})
            report(rows, ages, "page open " if watched else "page closed", kind)
    finally:
        for cls, m, fn in saved:
            setattr(cls, m, fn)
        cam.stop()
    print("camera wait is the time the camera needs for the next picture: it bounds the fps whatever the code does.")


def report(rows, ages, title, kind):
    ms = lambda v: 1000 * v
    frame = [r["frame"] for r in rows]
    med = statistics.median(frame)
    print(f"\n== {title} ({kind}, {len(rows)} frames): {ms(med):.1f} ms/frame median (about {1 / med:.1f} fps), "
          f"p95 {ms(percentile(frame, 0.95)):.1f} ms, worst {ms(max(frame)):.1f} ms; "
          f"over 50 ms: {sum(f > 0.05 for f in frame)}, over 500 ms: {sum(f > 0.5 for f in frame)}", flush=True)
    labels = ["camera wait", "detect+steer", "view"] + [p[2] for p in PARTS]
    for label in labels:
        vals = [r.get(label, 0.0) for r in rows]
        if not any(vals):
            continue
        print(f"  {label:24s} median {ms(statistics.median(vals)):5.1f}   p95 {ms(percentile(vals, 0.95)):5.1f}   "
              f"worst {ms(max(vals)):5.1f}", flush=True)
    if ages:
        print(f"  {'frame age at capture':24s} median {statistics.median(ages):5.1f}   p95 {percentile(ages, 0.95):5.1f} ms", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("frames", nargs="?", type=int, default=120)
    ap.add_argument("--course", choices=("follow", "go"), default="follow")
    ap.add_argument("--threads", type=int, default=None, help="cv2.setNumThreads for this run")
    a = ap.parse_args()
    measure(a.frames, a.course, a.threads)
