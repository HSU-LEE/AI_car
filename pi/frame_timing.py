"""Where the time of one drive frame goes, measured on the Pi: camera, detection and steering (Driver.tick), and the
browser view (drawing it and packing it for the page). The motor and servo are not touched.

  python frame_timing.py [frames]       (aicar timing)

Runs the frames twice: as when nobody watches the page, and as when someone does (every frame drawn).
"""
import contextlib
import io
import statistics
import sys
import time


def measure(n=120):
    with contextlib.redirect_stdout(io.StringIO()):
        import lane_follow as lf
        cam = lf.open_camera()
        person = lf.load_person()
    try:
        for watched in (False, True):
            driver = lf.Driver(lf.COURSE, 1, None, None, person)
            cap, tick, view = [], [], []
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
                if k >= 10:     # The first frames warm up (camera, models).
                    cap.append(t1 - t0)
                    tick.append(t2 - t1)
                    view.append(t3 - t2)
            ms = lambda xs: 1000 * statistics.median(xs)
            total = ms([a + b + c for a, b, c in zip(cap, tick, view)])
            print(f"{'page open ' if watched else 'page closed'}: camera wait {ms(cap):5.1f} ms   detect+steer {ms(tick):5.1f} ms"
                  f"   view {ms(view):5.1f} ms   = {total:5.1f} ms/frame (about {1000 / total:4.1f} fps)", flush=True)
    finally:
        cam.stop()
    print("camera wait is the time the camera needs for the next picture: it bounds the fps whatever the code does.")


if __name__ == "__main__":
    measure(int(sys.argv[1]) if len(sys.argv) > 1 else 120)
