"""Traffic light and crosswalk registered on the day, from boxes dragged on the web page (aicar light / aicar crosswalk).

Light: each registration is one lit lamp (red or green). Its color range, size and place in the view are kept.
       Once registered, wait_green looks only for lamps like these, near where they were (traffic light: TrafficLight).
Crosswalk: each registration is the crosswalk's stripes seen from one place. Their size and shape, in lane widths,
       are kept. _to_crosswalk() and _pass_crosswalk() use them. The older crosswalk test is not changed.

Files sit beside lane_follow.py (light.json, crosswalk.json), and a recording keeps a copy.
"""
from pathlib import Path

import cv2
import numpy as np

from safe_io import read_json, write_json

LIGHT_FILE = Path(__file__).with_name("light.json")
XWALK_FILE = Path(__file__).with_name("crosswalk.json")

LIGHT_RED_HUE_MAX = 34      # Registering a lamp: hues up to this (OpenCV 0-180) are "red", so orange-red and yellow lamps join red (stop).
LIGHT_HUE_PAD = 5       # Hue margin around what was registered.
LIGHT_S_PAD, LIGHT_V_PAD = 30, 40   # Saturation / value margin below what was registered (a lamp looks a little dimmer from farther away).
LIGHT_AREA_RANGE = (0.2, 5.0)       # A lamp this many times smaller / larger than registered still counts (nearer or farther).
LIGHT_REACH = (0.22, 0.18)          # How far from the registered place (share of frame width, height) the lamp may be: the car stops a little differently.

XWALK_SIZE_RANGE = (0.6, 1.7)       # A stripe this many times smaller / larger (in lane widths) than registered still matches.
XWALK_FILL_PAD = 0.15               # How much less filled than registered a stripe may be.
XWALK_COUNT_SHARE = 0.6             # This share of the registered stripe count must be seen (at least 2).
XWALK_SHARP_SHARE = 0.8             # Stripes must be at least this share as crisp as registered (a ceiling-light reflection is soft).
XWALK_PITCH_RANGE = (0.6, 1.7)      # Stripe to next stripe (center to center, lane widths): this many times the registered spacing.
XWALK_ROW = 0.6                     # Stripes of one crosswalk sit side by side: centers within this share of a stripe height of each other.


def red_hue(h):
    """Hue as distance around red: red sits at both ends of OpenCV's 0-180, so 175 becomes -5."""
    h = np.asarray(h, np.int16)
    return np.where(h > 90, h - 180, h)


class LightModel:
    """Registered lamps. samples: [{"color", "h": [lo, hi], "s_min", "v_min", "area", "box": [x0, y0, x1, y1] (0-1)}]."""

    def __init__(self, samples=None):
        self.samples = list(samples or [])

    @classmethod
    def load(cls, path=LIGHT_FILE):
        try:
            data = read_json(path)
            return cls(data.get("samples", [])) if data.get("samples") else None
        except (OSError, ValueError, AttributeError, KeyError, TypeError, IndexError):
            if Path(path).exists():     # (Not registered at all is no news.)
                print(f"[warning] {Path(path).name} does not read as a registration (damaged or of another kind): not used")
            return None

    def save(self, path=LIGHT_FILE):
        write_json(path, {"samples": self.samples})

    def colors(self):
        return {s["color"] for s in self.samples}

    def near(self, fx, fy, margin):
        """Whether a point (fractions of the frame) lies within margin of a lamp box dragged at registration. True when
        no sample has a box (nothing to go by)."""
        boxes = [s["box"] for s in self.samples if isinstance(s.get("box"), (list, tuple)) and len(s["box"]) == 4]
        return not boxes or any(b[0] - margin <= fx <= b[2] + margin and b[1] - margin <= fy <= b[3] + margin
                                for b in boxes)

    @staticmethod
    def sample(frame, box):
        """A lamp from the box (fractions of the frame) dragged around a lit lamp, or (None, reason)."""
        H, W = frame.shape[:2]
        x0, y0, x1, y1 = int(box[0] * W), int(box[1] * H), int(box[2] * W), int(box[3] * H)
        if x1 - x0 < 3 or y1 - y0 < 3:
            return None, "the box is too small"
        hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
        hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        lit = (sat >= 60) & (val >= 120)
        red = lit & ((hue <= LIGHT_RED_HUE_MAX) | (hue > 168))     # Red, orange-red and yellow lamps all count as "red" (stop).
        green = lit & (hue >= 35) & (hue <= 100)
        if max(red.sum(), green.sum()) < 6:
            return None, "no lit red/yellow or green lamp in the box (is the lamp on?)"
        color, mask = ("red", red) if red.sum() >= green.sum() else ("green", green)
        n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        area = int(st[1:, 4].max()) if n > 1 else int(mask.sum())
        keep = lab == (1 + int(np.argmax(st[1:, 4]))) if n > 1 else mask     # The lamp itself: its biggest blob of that color.
        h = red_hue(hue[keep]) if color == "red" else hue[keep].astype(np.int16)
        s, v = sat[keep], val[keep]
        lo, hi = int(np.percentile(h, 5)) - LIGHT_HUE_PAD, int(np.percentile(h, 95)) + LIGHT_HUE_PAD
        lo, hi = (max(lo, -15), min(hi, LIGHT_RED_HUE_MAX)) if color == "red" else (max(lo, 38), min(hi, 100))
        return {"color": color,
                "h": [lo, hi],
                "s_min": int(max(40, np.percentile(s, 10) - LIGHT_S_PAD)),
                "v_min": int(max(60, np.percentile(v, 10) - LIGHT_V_PAD)),
                "area": area, "box": [round(float(b), 4) for b in box]}, f"{color} lamp ({area} px)"

    def color_mask(self, color, hue, sat, val):
        """Pixels that look like a registered lamp of this color, or None if none of this color was registered."""
        out = None
        for s in self.samples:
            if s["color"] != color:
                continue
            h = red_hue(hue) if color == "red" else hue.astype(np.int16)
            m = (h >= s["h"][0]) & (h <= s["h"][1]) & (sat >= s["s_min"]) & (val >= s["v_min"])
            out = m if out is None else (out | m)
        return out

    def fits(self, color, x, y, w, h, area, frame_w, frame_h, check_area=True):
        """Whether a lamp candidate (frame px) is the size of a registered one and near where it was."""
        for s in self.samples:
            if color is not None and s["color"] != color:
                continue
            if check_area and not LIGHT_AREA_RANGE[0] * s["area"] <= area <= LIGHT_AREA_RANGE[1] * s["area"]:
                continue
            bx0, by0, bx1, by1 = s["box"]
            cx, cy = (x + w / 2) / frame_w, (y + h / 2) / frame_h
            if (bx0 - LIGHT_REACH[0] <= cx <= bx1 + LIGHT_REACH[0]) and (by0 - LIGHT_REACH[1] <= cy <= by1 + LIGHT_REACH[1]):
                return True
        return False


class CrosswalkModel:
    """Registered crosswalk stripes. views: [{"stripes": [[w, h, fill, sharp, cx], ...]}].

    w, h: size in lane widths at the stripe's height. fill: share of its box it fills. sharp: edge steepness.
    cx: center across the frame in lane widths, for the spacing between stripes. (Older files have the first three only.)
    """

    def __init__(self, views=None):
        self.views = list(views or [])
        self.fit()

    def fit(self):
        rows = [s for v in self.views for s in v["stripes"]]
        if not rows:
            self.w = self.h = self.fill = None
            self.count = 0
            return
        arr = np.array([r[:3] for r in rows], float)
        self.w = (float(arr[:, 0].min()) * XWALK_SIZE_RANGE[0], float(arr[:, 0].max()) * XWALK_SIZE_RANGE[1])
        self.h = (float(arr[:, 1].min()) * XWALK_SIZE_RANGE[0], float(arr[:, 1].max()) * XWALK_SIZE_RANGE[1])
        self.fill = max(0.2, float(arr[:, 2].min()) - XWALK_FILL_PAD)
        self.count = max(2, int(round(XWALK_COUNT_SHARE * min(len(v["stripes"]) for v in self.views))))
        sharp = [r[3] for r in rows if len(r) > 3]
        self.sharp = min(sharp) * XWALK_SHARP_SHARE if sharp else None
        pitches = []
        for v in self.views:
            cxs = sorted(r[4] for r in v["stripes"] if len(r) > 4)
            pitches += [b - a for a, b in zip(cxs, cxs[1:])]
        self.pitch = (min(pitches) * XWALK_PITCH_RANGE[0], max(pitches) * XWALK_PITCH_RANGE[1]) if pitches else None

    @classmethod
    def load(cls, path=XWALK_FILE):
        try:
            data = read_json(path)
            return cls(data.get("views", [])) if data.get("views") else None
        except (OSError, ValueError, AttributeError, KeyError, TypeError, IndexError):
            if Path(path).exists():     # (Not registered at all is no news.)
                print(f"[warning] {Path(path).name} does not read as a registration (damaged or of another kind): not used")
            return None

    def save(self, path=XWALK_FILE):
        write_json(path, {"views": self.views})

    def like(self, w, h, fill):
        """Whether one blob (sizes in lane widths) looks like a registered stripe."""
        return (self.w is not None and self.w[0] <= w <= self.w[1] and self.h[0] <= h <= self.h[1] and fill >= self.fill)

    def row(self, stripes):
        """The largest set of stripes lying side by side like the registered ones.

        stripes: [(id, cx, cy, h)] with cx in lane widths (spacing) and cy, h in px. A stripe joins the row when it sits at the
        height of the others and the spacing to its neighbor is like the registered spacing.
        """
        best = []
        for _, _, cy0, h0 in stripes:
            same = sorted((s for s in stripes if abs(s[2] - cy0) <= XWALK_ROW * max(h0, s[3])), key=lambda s: s[1])
            run = same[:1]
            for s in same[1:]:
                if self.pitch is None or self.pitch[0] <= s[1] - run[-1][1] <= self.pitch[1]:
                    run.append(s)
                elif len(run) > len(best):
                    best, run = run, [s]
                else:
                    run = [s]
            if len(run) > len(best):
                best = run
        return [s[0] for s in best]


# --- Lane lines (aicar line) ---

LINE_FILE = Path(__file__).with_name("line.json")
LINE_SHARP_SHARE = 0.85     # Reflections are cut below this share of the softest registered line.
LINE_SHARP_RANGE = (0.2, 0.45)


class LineModel:
    """Registered lane lines. samples: [{"sharp", "width", "contrast"}]: edge steepness, width in lane widths, brightness over the floor.

    Used with the other filters, not instead of them: it sets the reflection cut (lane_follow REFLECT_SHARP) to this venue's paint.
    """

    def __init__(self, samples=None):
        self.samples = list(samples or [])

    @classmethod
    def load(cls, path=LINE_FILE):
        try:
            data = read_json(path)
            return cls(data.get("samples", [])) if data.get("samples") else None
        except (OSError, ValueError, AttributeError, KeyError, TypeError, IndexError):
            if Path(path).exists():     # (Not registered at all is no news.)
                print(f"[warning] {Path(path).name} does not read as a registration (damaged or of another kind): not used")
            return None

    def save(self, path=LINE_FILE):
        write_json(path, {"samples": self.samples})

    @property
    def sharp(self):
        """The softest registered line: paint is at least this crisp here."""
        return min(s["sharp"] for s in self.samples) if self.samples else None

    def reflect_cut(self):
        """Edge steepness under which a blob is a reflection, for this venue's paint."""
        return float(np.clip(self.sharp * LINE_SHARP_SHARE, *LINE_SHARP_RANGE)) if self.samples else None


# --- Stop points (aicar stoppoint) ---

STOP_FILE = Path(__file__).with_name("stops.json")
STOP_VERSION = 2            # Stop points by line shape. Version 1 (no "version") kept pictures of the line mask.
STOP_KINDS = {"end_L": "left line end", "end_R": "right line end", "cross": "line across",
              "corner_L": "left corner", "corner_R": "right corner"}
STOP_CONTEXT_CM = 60.0      # Other shapes this close (cm, either way) to the chosen one are kept with it, to tell like ones apart.


class OldStops:
    """A stops.json from before stop points were shapes (pictures of the line mask). Nothing in it can be used."""
    old = True
    points = {}

    def names(self):
        return []


class StopModel:
    """Stop points by the shape of the lines (aicar stoppoint), for go_to("A").

    Each point is one line shape picked from what the car saw where it should stop: its kind (a lane line end, a line
    across, a corner), its distance from the car front then, and the other shapes seen with it (their distance from it),
    which tell it apart from a like shape elsewhere. Nothing depends on the light or on a box drawn by hand.
    """
    old = False

    def __init__(self):
        self.points = {}        # name -> {"kind", "deg", "z", "context": [{"kind", "dz"}], "type"}

    def names(self):
        return sorted(self.points)

    @staticmethod
    def describe(kind, z, deg=None):
        what = STOP_KINDS.get(kind, kind)
        if kind.startswith("corner") and deg is not None:
            what += f" {deg:.0f} deg"
        return f"{what} {z:.1f} cm"

    def add(self, name, feature, others=(), jtype=None):
        """Save shape `feature` (kind, z, deg) as stop point `name`, with the other shapes seen at the same time."""
        kind, z, deg = feature
        context = [{"kind": k, "dz": round(float(oz - z), 1)} for k, oz, _ in others
                   if (k, oz) != (kind, z) and abs(oz - z) <= STOP_CONTEXT_CM]
        self.points[name] = {"kind": kind, "z": round(float(z), 1), "deg": None if deg is None else round(float(deg), 1),
                             "context": context, "type": jtype}
        return f"{name}: {self.describe(kind, z, deg)}" + (f" ({len(context)} more shape(s) kept with it)" if context else "")

    def undo(self, name):
        self.points.pop(name, None)

    def save(self, path=STOP_FILE):
        write_json(path, {"version": STOP_VERSION, "points": self.points})

    @classmethod
    def load(cls, path=STOP_FILE):
        """The saved points, OldStops for a file of the picture kind, or None if nothing usable is saved."""
        try:
            data = read_json(path)
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict) or not isinstance(data.get("points"), dict) or not data["points"]:
            return None
        if data.get("version") != STOP_VERSION:
            return OldStops()
        model = cls()
        for name, p in data["points"].items():
            if isinstance(p, dict) and p.get("kind") in STOP_KINDS and isinstance(p.get("z"), (int, float)):
                model.points[name] = {"kind": p["kind"], "z": float(p["z"]), "deg": p.get("deg"),
                                      "context": [c for c in p.get("context", []) if isinstance(c, dict) and "kind" in c and "dz" in c],
                                      "type": p.get("type")}
        return model if model.points else None
