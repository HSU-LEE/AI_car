"""Junctions from the shape of the lines, in floor cm, tracked over the distance the car drives (JUNCTION_ENGINE "v2").

1. features(): each frame, what the line mask shows, as distances from the car front:
   - "cross": a line across the lane, found row by row between the two lane lines (not in 36 px bands, so a tape on a
     band boundary is not lost), as thick as tape there, with whether the lane lines go on past it on each side.
     It is read from the gray picture, not the line mask: a far tape is two or three faint rows that the mask's threshold
     (set by the bright near lines) drops. A row brighter than the rows just above and below it, across most of the lane,
     is the tape; a curve's line crosses the lane slantwise and lights only a few columns of any row.
   - "end_L" / "end_R": where the left / right lane line ends (LaneDetector.lane_end, both sides), and whether the same
     line starts again a road's width past it (a side road crosses it there).
2. JunctionTracker: each feature is followed by kind. Its distance is predicted by the distance driven (odometry) and has
   to agree with each new reading. Paint on the floor comes closer exactly as fast as the car drives; a reflection or the
   far side of a curve does not. A track is confirmed after 3 sightings over at least 3 cm of driving, so the result is the
   same at 15 and at 30 fps. Out of view it is carried on by the distance driven.
3. Tracks within a few cm of one junction are grouped. The junction's near distance is its nearer lane end (or the line
   across minus the crossing road's width), and its type comes from which lines end and which go on:
   T, plus, L_left, L_right, side_left, side_right.
   A junction needs a lane end AND either a line across or a line that starts again past the end. A line across alone is
   the far side of a curve; a lone end is a line leaving the view in a curve.
4. JunctionWatch: for until="junction", the nearest junction not used yet. One that an earlier action ended on, or that
   nth= passed, is used: it can never end a later action again, even if it is lost and seen again (go(); go()).
"""
import cv2
import numpy as np

RIDGE_MIN = 10          # Gray levels a line-across row must be above the rows on both sides of it (mean across the lane),
RIDGE_COVER = 0.6       # with this share of the lane's columns above the halfway level.
RIDGE_GAP = 3           # Rows away from it, on each side, that it is compared with (past the tape's blur).
CROSS_MARGIN = 0.12     # The lane lines' own width, left out on each side (share of the lane width).
TAPE_CM = 1.3           # Tape width: a line across must be about this thick on the floor.
THICK_MIN, THICK_MAX = 0.35, 2.5    # Allowed thickness, times what TAPE_CM gives at that height (plus a few rows for blur).
CONT_ROWS = 14          # Rows above a line across looked at for the lane lines going on past it.
CONT_SHARE = 0.5        # Share of those rows with paint where the line would be: it goes on.
MATCH_CM, MATCH_SHARE = 3.0, 0.15   # A reading belongs to a track within max(MATCH_CM, MATCH_SHARE * distance).
AGREE_CM = 1.5          # Since its first sighting a track must have come closer by the distance driven, within AGREE_CM
AGREE_SHARE = 0.08      # + AGREE_SHARE of that distance (perspective and odometry errors). A still reflection does not.
AGREE_RATIO = (0.4, 1.6)    # Or, over AGREE_MIN_CM driving and more, came closer by this share of it: the odometer's scale
AGREE_MIN_CM = 3.0          # is only a guess (motor command), so a real line coming closer even at 0.4 of it still counts.
AGREE_MIN_SHARE = 0.4       # A near-agreement vote too needs at least this share of the distance: a still reflection
                            # (about 0, a little with noise) does not pass.
RATIO_MIN_CM = 5.0      # Tracks followed over this much driving tell the odometer how far the car really went (ratio),
RATIO_WINDOW_CM = 15.0  # from their sightings over the last this much driving.
CONFIRM_HITS = 2        # Sightings before a track counts (was 3: too few frames at a rounded corner on a shiny mat),
CONFIRM_CM = 3.0        # over at least this much driving,
LOSE_CM = 4.0           # and a track not seen for this much driving while it should be in view is dropped (not confirmed yet).
GONE_CM = -40.0         # A track this far behind the car front is forgotten.
GROUP_CM = 8.0          # Lane ends this close to each other are one junction.
NEAR_FIT_BANDS = 3      # lane_spans: the nearest bands a lane line's straight course is taken from.
CROSS_GAP = (2.0, 45.0) # A line across this far (cm) past a junction's lane ends is its far side: the crossing road is not
                        # the same width everywhere (10 to 30 cm measured on the track), so any width in this range counts.
ROAD_CM = 20.0          # The crossing road's width: a line across is its far edge, this far past the near one.
EVENT_NEAR_CM = 17.0    # Without cm= and at=: a junction counts when its near edge is this close (where v1's band test
                        # counted it with the old camera view).
EVENT_LEAD_CM = 25.0    # With cm=: it counts this much before the target, so the ruler measures the last part.
BEHIND_CM = -15.0       # A junction whose near edge is past the car front by more than this is behind it.
RESUME_TO = 12.0        # The line starting again past a side road is looked for this far past the widest road too.
RESUME_RUN_CM = 5       # A line starting again past a side road of any width: paint where it would run, this many cm in a row,
RESUME_EMPTY_CM = 10.0  # after at least this much road with no paint there (roads are 10 cm and wider; a dashed line's gaps
RESUME_NOISE = 0.3      # (was 0.2: reflections on a shiny mat) and tape breaks are shorter). That stretch may have this share of noise.
RESUME_EMPTY_FROM = 4.0 # The empty stretch is looked at from this far past the end (a lane end read a little short).
BREAK_TO_CM = 9.0       # The break check looks at paint from RESUME_EMPTY_FROM to this far past the end.
BEND_REAL_DEG = 70.0    # A lane end where its line turns off this sharply (a side road or an L corner) is a junction by itself.
BEND_END_CM = 4.0       # A gap or lane end of the same side this close to a sharp turn of its line is that turn (bend_end).
GAP_PAST_CM = 1.5       # A gap feature takes back a tracked lane end at most this far past the break's near side.
BREAK_HITS = 2          # Paint seen this many times (cm) in that stretch: the line goes on there, a break in the tape.
RESUME_SIGHTINGS = 2    # (was 3) A track's line counts as starting again once seen so in this many frames (not one stray one).
ANGLE_CM = 15.0         # The two lines' ends of one junction, approached at an angle, can lie this far apart.
CONFIRMED_DROP = -5     # A confirmed track is dropped once its agreement votes (one per cm) fall below this: a point that
                        # stays at one distance from the car (the end of a line in a curve) is not on the floor.


class Feature:
    __slots__ = ("kind", "z", "x", "cont", "resume", "deg")

    def __init__(self, kind, z, x=0.0, cont=(False, False), resume=False, deg=None):
        self.kind, self.z, self.x, self.cont, self.resume, self.deg = kind, z, x, cont, resume, deg


def lane_spans(det, ys):
    """Left and right lane x at every height in ys (see _band_spans). A line seen in the nearest bands (NEAR_FIT_BANDS, at
    least two of them) is extended as the straight line through those instead: a band that a line only partly fills (where
    it ends, or starts again) puts its point off the line, and far away that misses the line by 10 px and more."""
    spans = _band_spans(det, ys)
    if spans is None:
        return None
    out = []
    for k, xs in enumerate((det.left, det.right)):
        pts = [(det.band_y[i], xs[i]) for i in range(min(NEAR_FIT_BANDS, len(xs))) if xs[i] is not None]
        if len(pts) >= NEAR_FIT_BANDS:      # (All of them: two points 36 px apart would swing far off at the top.)
            a, b = np.polyfit([p[0] for p in pts], [p[1] for p in pts], 1)
            out.append(a * np.asarray(ys, float) + b)
        else:
            out.append(spans[k])
    return out


def _band_spans(det, ys):
    """Left and right lane x at every height in ys, as LaneDetector.lane_span gives them (between bands: interpolated;
    beyond: straight on from the nearest two). None when no lane line was found."""
    lefts, rights, yb = [], [], []
    for i in range(len(det.left)):
        left, right = det.left[i], det.right[i]
        if left is None and right is None:
            continue
        yb.append(det.band_y[i])
        lefts.append(left if left is not None else right - det.lane_width(i))
        rights.append(right if right is not None else left + det.lane_width(i))
    if not yb:
        return None
    order = np.argsort(yb)
    yb = np.array(yb, float)[order]
    out = []
    for xs in (np.array(lefts, float)[order], np.array(rights, float)[order]):
        if len(yb) == 1:
            out.append(np.full(len(ys), xs[0]))
            continue
        v = np.interp(ys, yb, xs)
        lo, hi = ys < yb[0], ys > yb[-1]
        v[lo] = xs[0] + (xs[1] - xs[0]) * (ys[lo] - yb[0]) / (yb[1] - yb[0])
        v[hi] = xs[-2] + (xs[-1] - xs[-2]) * (ys[hi] - yb[-2]) / (yb[-1] - yb[-2])
        out.append(v)
    return out


def features(det, lf):
    """This frame's junction features (see the module notes). lf: the lane_follow module (geometry and settings)."""
    out = []
    if det.mask is None:
        return out
    mask = det.mask > 0
    top = int(lf.FRAME_H * lf.ROI_TOP)
    rows_n, cols_n = mask.shape
    ys = top + np.arange(rows_n, dtype=float)
    spans = lane_spans(det, ys)
    model = spans is None
    if model:       # No lane line found (close before a junction only its stubs show): the lane as the camera model has it,
        cx = lf.FRAME_W * lf.CAMERA_X       # centred, for the line across. Lane ends need the lines themselves.
        w = lf.LANE_WIDTH_PX * (ys - lf.HORIZON_Y) / max(342 - lf.HORIZON_Y, 1.0)
        spans = [cx - w / 2, cx + w / 2]
    if spans is not None:
        xl, xr = spans
        width = xr - xl
        a = np.clip(np.round(xl + CROSS_MARGIN * width), 0, cols_n).astype(int)
        b = np.clip(np.round(xr - CROSS_MARGIN * width), 0, cols_n).astype(int)
        cs = det.frame_row_sums(mask)
        rows = ridge_rows(det, a, b, ys, lf)
        if len(rows):
            groups = np.split(rows, np.flatnonzero(np.diff(rows) > 2) + 1)
            for g in groups:
                r0, r1 = int(g[0]), int(g[-1])
                y = top + r1
                z_cam = lf.floor_cm(y)
                expect = TAPE_CM * (y - lf.HORIZON_Y) / max(z_cam, 1e-6)
                thick = r1 - r0 + 1
                if not THICK_MIN * expect <= thick <= THICK_MAX * expect + 3:
                    continue        # Too thin (noise) or too thick (a stripe, a sign, a reflection) for tape here.
                cont = []
                for x_line in (xl, xr):
                    above = range(max(r0 - CONT_ROWS, 0), max(r0 - 2, 0))
                    if not len(above):
                        cont.append(False)
                        continue
                    hits = 0
                    for rr in above:
                        xc = int(round(x_line[rr]))
                        lo, hi = max(xc - 6, 0), min(xc + 7, cols_n)
                        hits += hi > lo and cs[rr, hi] > cs[rr, lo]
                    cont.append(hits >= CONT_SHARE * len(above))
                out.append(Feature("cross", z_cam + lf.LANEEND_OFFSET_CM, float((xl[r1] + xr[r1]) / 2), tuple(cont)))
    det.lane_end()
    # Breaks lane_end walked over: a lane end tracked there (read before the break's far side showed) is not one.
    for y, side in getattr(det, "bridges_all", []):
        out.append(Feature("gap_L" if side == "left" else "gap_R", lf.floor_cm(y) + lf.LANEEND_OFFSET_CM))
    for y, side in getattr(det, "ends_all", []):
        resume = False
        z = lf.floor_cm(y) + lf.LANEEND_OFFSET_CM
        # Whether the line starts again past it: looked for at every lane end (also when a line across lies past it: that may be the next junction's), except
        # where a crosswalk lies past the end: lines stop at its stripes and go on beyond them.
        if not model and not crosswalk_past(det, lf, z):
            line = spans[0] if side == "left" else spans[1]
            resume = starts_again(det, lf, mask, line, y, top)
            if resume is None:      # A break in the tape (the line goes on a few cm later): not a lane end at all. Said as
                out.append(Feature("gap_L" if side == "left" else "gap_R", z))     # such: a lane end tracked there
                continue                                                           # from far off is taken back.
        out.append(Feature("end_L" if side == "left" else "end_R", z, resume=bool(resume)))
    bend_end(det, lf, out, spans if not model else None, mask, top)
    return out


def bend_end(det, lf, out, spans, mask, top):
    """A lane line that turns off sharply (sharp_bend, as at a side road's rounded corner) ends there: a lane end.

    lane_end walks up the line's straight course, so at a rounded corner it loses the line early or, on a shiny floor,
    walks over the corner on a reflection lying where the line would run (a "break in the tape", gap_*). The turn itself
    is read every frame, so it stands for the lane end there: any gap or end of that side near it is replaced by it
    (recording 20261204-184313: a side road read as a tape break all the way in)."""
    bend = getattr(det, "bend", None)
    if bend is None:
        return
    y, side = bend[0], bend[1]
    z = lf.floor_cm(y) + lf.LANEEND_OFFSET_CM
    s = "L" if side == "left" else "R"
    near = lambda f: abs(f.z - z) <= max(BEND_END_CM, MATCH_SHARE * abs(z))
    out[:] = [f for f in out if not (f.kind in ("gap_" + s, "end_" + s) and near(f))]
    resume = False
    if spans is not None and not crosswalk_past(det, lf, z):
        resume = bool(starts_again(det, lf, mask, spans[0] if side == "left" else spans[1], y, top))
    out.append(Feature("end_" + s, z, resume=resume, deg=float(bend[2])))


def ridge_rows(det, a, b, ys, lf):
    """Rows of the lane (ROI rows) standing out from the rows around them across most of the lane, as the line colour does
    (brighter for white tape, darker for black tape, LINE_COLOR): a line across."""
    roi = getattr(det, "roi", None)
    if roi is None:
        return np.array([], int)
    gray = det._roi_gray(roi)
    rows_n = gray.shape[0]
    # Mean of each row between its lane lines, from the integral picture (one fast pass in C): a row's sum between columns
    # a and b is four corners of it.
    ii = cv2.integral(gray)
    r = np.arange(rows_n)
    inside = np.maximum(b - a, 1)
    mean = (ii[r + 1, b] - ii[r, b] - ii[r + 1, a] + ii[r, a]).astype(np.float64) / inside
    dark = getattr(lf, "LINE_COLOR", "white") == "black"
    if dark:        # Black tape on a white floor: the line is darker than the floor, so the same test runs on 255 - gray.
        mean = 255.0 - mean
    g = RIDGE_GAP
    # Mean of the 3 rows starting at each row: the rows above a candidate (i-g-2..i-g) and below it (i+g..i+g+2).
    m3 = np.convolve(mean, np.ones(3) / 3, mode="valid")
    i = np.arange(g + 2, rows_n - g - 2)
    side = np.maximum(m3[i - g - 2], m3[i + g])
    ok = (mean[i] - side >= RIDGE_MIN) & (b[i] - a[i] >= 8) & (ys[i] > lf.HORIZON_Y + 2)
    out = []
    for k in np.flatnonzero(ok):       # Only rows brighter than their sides: is the brightness across most of the lane?
        r = int(i[k])
        seg = gray[r, a[r]:b[r]]
        if dark:
            seg = 255 - seg.astype(np.int16)
        if (seg > side[k] + (mean[r] - side[k]) / 2).mean() >= RIDGE_COVER:
            out.append(r)
    return np.array(out, int)


def crosswalk_past(det, lf, z_end):
    """Whether crosswalk stripes lie past a lane end at z_end (cm), within the side-road search."""
    y = getattr(det, "crosswalk_y", None)
    if y is None:
        return False
    z = lf.floor_cm(y) + lf.LANEEND_OFFSET_CM
    return z_end - 2.0 <= z <= z_end + CROSS_GAP[1] + RESUME_TO


def starts_again(det, lf, mask, line, y_end, top):
    """Whether the lane line that ends at y_end shows again a road's width farther on, where it would run (side road).
    None: it shows again sooner than any road (a break in the tape or a dashed line), so it does not end there at all."""
    z_end = lf.floor_cm(y_end)
    k = z_end * (y_end - lf.HORIZON_Y)       # floor_cm(y) = k / (y - HORIZON_Y)
    cs = det.frame_row_sums(mask)
    cols_n = mask.shape[1]
    # Every cm past the side road's narrowest width, as far as the view goes: the crossing road is 10 to 30 cm wide on
    # the track, so the line may start again anywhere there. It does when it shows for RESUME_RUN_CM in a row.
    # First the road itself: no paint where the line would run for RESUME_EMPTY_CM past its end. A dashed line or a
    # short break in the tape (a few cm) starts again sooner, so it is not a side road.
    def paint(z):
        r = int(round(lf.HORIZON_Y + k / z)) - top
        if not 0 <= r < mask.shape[0]:
            return None
        x = int(round(line[r]))
        lo, hi = max(x - 6, 0), min(x + 7, cols_n)
        return bool(hi > lo and cs[r, hi] > cs[r, lo])
    # (Up to BREAK_TO_CM only: a 10 cm road's far line, its end read a cm short, must not count as the line going on.)
    near = [paint(z) for z in np.arange(z_end + RESUME_EMPTY_FROM, z_end + BREAK_TO_CM, 1.0)]
    near = [v for v in near if v is not None]
    if len(near) >= 3 and sum(near) >= BREAK_HITS:
        return None         # Paint again within the stretch a road would need: a break in the tape, not an end.
    if not near or sum(near) > RESUME_NOISE * len(near):
        return False
    run = best = 0
    for z in np.arange(z_end + RESUME_EMPTY_CM, z_end + CROSS_GAP[1] + RESUME_TO, 1.0):
        v = paint(z)
        if v is None:
            break
        run = run + 1 if v else 0
        best = max(best, run)
    return best >= RESUME_RUN_CM


class Track:
    __slots__ = ("id", "kind", "z", "z0", "cont", "resume", "deg", "hits", "agree", "first_s", "seen_s", "confirmed", "hist",
                 "vote_s", "resume_hits")

    def __init__(self, tid, f, s):
        self.id, self.kind, self.z, self.z0, self.cont, self.deg = tid, f.kind, f.z, f.z, f.cont, f.deg
        self.resume_hits = 1 if f.resume else 0
        self.resume = self.resume_hits >= RESUME_SIGHTINGS
        self.hits, self.agree, self.first_s, self.seen_s, self.confirmed = 1, 0, s, s, False
        self.hist = []              # Recent sightings (raw distance by the motor command, z seen): the odometer's real scale.
        self.vote_s = s             # Where the last agreement vote was: one vote per cm driven, not per frame.

    @property
    def near(self):
        """The junction's near edge this track points to: a lane end is it; a line across is the far edge of the road."""
        return self.z - ROAD_CM if self.kind == "cross" else self.z


class Junction:
    def __init__(self, tracks):
        self.tracks = tracks
        self.ids = {t.id for t in tracks}
        self.id = min(self.ids)
        ends = [t for t in tracks if t.kind != "cross"]
        cross = [t for t in tracks if t.kind == "cross"]
        self.z_near = min(t.z for t in ends) if ends else min(t.near for t in cross)
        self.z_cross = min(t.z for t in cross) if cross else None
        self.resumes = {t.kind for t in ends if t.resume}
        self.type = classify({t.kind for t in tracks}, cross[0].cont if cross else None, self.resumes)
        # A lane end, with a line across or a line that starts again past it. Either alone is a curve, not a junction.
        # (Or a line that turns off sharply, about 90 degrees: a curve never does that, sharp_bend.)
        bent = any(t.deg is not None and t.deg >= BEND_REAL_DEG for t in ends)
        self.real = bool(ends) and (bool(cross) or bool(self.resumes) or bent)


def classify(kinds, cont, resumes=()):
    """Junction type from which lane lines end (end_L, end_R), whether they go on past the line across (cont), and which
    ended lines start again past a side road (resumes)."""
    left_end, right_end = "end_L" in kinds, "end_R" in kinds
    go_l, go_r = cont if cont is not None else (False, False)
    if left_end and right_end:
        return "plus" if (go_l or go_r or resumes) else "T"
    if right_end:
        return "side_right" if (go_l or "end_R" in resumes or "cross" not in kinds) else "L_right"
    if left_end:
        return "side_left" if (go_r or "end_L" in resumes or "cross" not in kinds) else "L_left"
    if "cross" in kinds:
        return "dead_end"
    return "unknown"


class JunctionTracker:
    def __init__(self, near_view=4.0, far_view=60.0, end_near=None):
        self.tracks, self.next_id, self.s = [], 1, None
        self.end_near = near_view if end_near is None else end_near     # Lane ends are read only from here (lane_end).
        self.ratio = None       # This frame: real cm per raw cm (the motor command's), from the tracks coming closer, or None.
        self.protect = set()    # Track ids never dropped by votes: the junction an action counted (it ends by them).
        self.raw = None
        self.near_view, self.far_view = near_view, far_view     # Distances (from the car front) the camera can read.

    def update(self, feats, s, raw=None):
        """raw: the distance by the motor command alone (Odometer.raw), for the real scale (ratio). None: s."""
        ds = 0.0 if self.s is None else s - self.s
        self.s = s
        raw = s if raw is None else raw
        moved = self.raw is not None and raw - self.raw > 1e-6
        self.raw = raw
        for t in self.tracks:
            t.z -= ds
        # Breaks in the tape: a lane end tracked at one (confirmed while its far side was out of view) is not one.
        gaps = [f for f in feats if f.kind.startswith("gap")]
        if gaps:
            # (Only at the break and short of it: a real lane end a little past the break, the one the walk found, stays.)
            self.tracks = [t for t in self.tracks if t.id in self.protect or not any(
                t.kind == "end" + g.kind[3:] and g.z - max(MATCH_CM, MATCH_SHARE * abs(g.z)) <= t.z <= g.z + GAP_PAST_CM
                for g in gaps)]
            feats = [f for f in feats if not f.kind.startswith("gap")]
        free = list(self.tracks)
        ratios = []
        for f in sorted(feats, key=lambda f: f.z):
            best = None
            for t in free:
                if t.kind != f.kind:
                    continue
                d = abs(t.z - f.z)
                if d <= max(MATCH_CM, MATCH_SHARE * abs(f.z)) and (best is None or d < best[0]):
                    best = (d, t)
            if best is None:
                self.tracks.append(Track(self.next_id, f, s))
                self.next_id += 1
                continue
            d, t = best
            free.remove(t)
            driven = s - t.first_s
            if driven >= 1.0 and s - t.vote_s >= 1.0:    # Has it come closer by as much as the car drove since it was first seen?
                came = t.z0 - f.z                       # (One vote per cm driven: slow driving gives no more votes.)
                # (It must have come closer by AGREE_MIN_SHARE of the distance at least: a still reflection, came ~0,
                # passes the absolute tolerance while little has been driven.)
                ok = ((abs(came - driven) <= AGREE_CM + AGREE_SHARE * driven and came >= AGREE_MIN_SHARE * driven)
                      or (driven >= AGREE_MIN_CM and AGREE_RATIO[0] * driven <= came <= AGREE_RATIO[1] * driven))
                t.agree += 1 if ok else -1
                t.vote_s = s
            if moved:
                t.hist = [h for h in t.hist if raw - h[0] <= RATIO_WINDOW_CM] + [(raw, f.z)]
                r_old, z_old = t.hist[0]
                if t.confirmed and raw - r_old >= RATIO_MIN_CM:
                    # Real cm per raw cm over the last stretch: the scale itself, not a correction of a correction, so
                    # following it settles (the raw distance does not depend on the scale learned).
                    ratios.append((z_old - f.z) / (raw - r_old))
            t.z, t.cont, t.hits, t.seen_s = f.z, f.cont, t.hits + 1, s
            if f.deg is not None:
                t.deg = f.deg
            t.resume_hits += 1 if f.resume else 0
            t.resume = t.resume_hits >= RESUME_SIGHTINGS     # (Then it stays: the far road goes out of view as the car nears.)
            if (not t.confirmed and t.hits >= CONFIRM_HITS and s - t.first_s >= CONFIRM_CM and t.agree >= 1):
                t.confirmed = True
        self.ratio = float(np.median(ratios)) if ratios else None
        keep = []
        for t in self.tracks:
            near = self.end_near if t.kind.startswith("end") else self.near_view
            in_view = near <= t.z <= self.far_view
            lost = t in free and in_view and s - t.seen_s > LOSE_CM
            if t.z < GONE_CM or (not t.confirmed and (lost or t.agree < -2)) or (t.agree < CONFIRMED_DROP and t.id not in self.protect):
                continue
            keep.append(t)
        self.tracks = keep

    def junctions(self, used=frozenset()):
        """Confirmed tracks grouped into junctions, nearest first (corners are stop-point shapes, not junction parts).
        used: track ids of junctions already used: a later line across or lane end never joins those."""
        tracks = [t for t in self.tracks if t.confirmed and not t.kind.startswith("corner")]
        crosses = sorted((t for t in tracks if t.kind == "cross"), key=lambda t: t.z)
        groups = []
        for t in sorted((t for t in tracks if t.kind != "cross"), key=lambda t: t.z):     # Lane ends first.
            g = groups[-1] if groups else None
            if g is not None and not any(o.id in used for o in g):
                first = min(o.z for o in g)
                other_side = all(o.kind != t.kind for o in g)
                resumed = any(o.resume for o in g) or t.resume
                # The same junction: ends close together; the other line's end of one approached at an angle; or the
                # outer line of an L, which ends right at the line across, a road's width past the inner one.
                at_line = any(0 <= c.z - t.z <= GROUP_CM and c.z - first >= CROSS_GAP[0] for c in crosses)
                # The two ends of one junction approached at an angle merge whatever they do past it (a +'s both start
                # again). An L's outer end at the line across does not join across a line that starts again: that is a
                # + or a side road, and the line across past it is the next junction's.
                # (Whether each end starts again is not compared here: the nearer end's line is seen starting again first,
                # so a + approached at an angle would be split in two for a while.)
                if (t.z - g[-1].z <= GROUP_CM or (other_side and t.z - first <= ANGLE_CM)
                        or (other_side and not resumed and at_line and t.z - first <= CROSS_GAP[1])):
                    g.append(t)
                    continue
            groups.append([t])
        for c in crosses:
            if c.id in used:        # A line across already counted with a junction is that one's: it joins no other.
                groups.append([c])
                continue
            # The group of lane ends this line across lies past by a road's width (any width in CROSS_GAP), the nearest
            # before it, still without a line across and not used: it is that junction's far side.
            # A group whose line starts again past it (a + or a side road) has no line across of its own: a line across
            # past it is the next junction's.
            fit = [g for g in groups if all(t.kind != "cross" for t in g) and not any(t.id in used for t in g)
                   and not any(t.resume for t in g) and CROSS_GAP[0] <= c.z - min(t.z for t in g) <= CROSS_GAP[1]]
            if fit:
                max(fit, key=lambda g: min(t.z for t in g)).append(c)
            else:
                groups.append([c])
        js = [Junction(g) for g in groups]
        return sorted(js, key=lambda j: j.z_near)


class JunctionWatch:
    """until="junction" with the tracker: which junction an action ends on, and which ones are used up."""

    def __init__(self, near_view=4.0, far_view=60.0, end_near=None):
        self.tracker = JunctionTracker(near_view, far_view, end_near)
        self.used_ids = set()
        self.ghosts = []        # Near distances of used junctions, carried on by odometry: one lost and seen again is still used.
        self.s = None
        self.fired = None       # The junction this action counted (for nth= and the end of the action).
        self.log = []           # (type, near cm, distance driven) of every junction counted: drive log.
        self.last_used = None   # The junction an action last ended on (its type for the drive log, its far side for cross()).

    def update(self, feats, s, raw=None):
        ds = 0.0 if self.s is None else s - self.s
        self.s = s
        self.ghosts = [z - ds for z in self.ghosts if z - ds > GONE_CM]
        self.tracker.update(feats, s, raw)

    def used(self, j):
        # (ANGLE_CM: the other end of one junction, approached at an angle and confirmed later, lies up to that far.)
        return bool(j.ids & self.used_ids) or any(abs(j.z_near - z) <= ANGLE_CM for z in self.ghosts)

    def candidate(self):
        for j in self.tracker.junctions(self.used_ids):
            if j.real and j.z_near >= BEHIND_CM and not self.used(j):
                return j
        return None

    def event(self, cm=None, at_z=None):
        """The junction the action should count now, or None. cm: the action's cm= (the ruler then takes over);
        at_z: the at= height as a distance (the line across must reach it)."""
        j = self.candidate()
        if j is None:
            return None
        if at_z is not None:
            near = j.z_cross if j.z_cross is not None else j.z_near + ROAD_CM
            ok = near <= at_z
        elif cm is not None:
            ok = j.z_near <= cm + EVENT_LEAD_CM
        else:
            ok = j.z_near <= EVENT_NEAR_CM
        if ok:
            if self.fired is None or self.fired.id != j.id:
                self.log.append((j.type, round(j.z_near, 1), round(self.s or 0.0, 1)))
            self.fired = j
            self.tracker.protect = set(j.ids)
            return j
        return None

    def near_now(self, j=None):
        """A junction's near edge now (cm from the car front; the counted one by default): from its tracks, carried on by
        the distance driven when they are out of view. None if there is none or its lane end was never seen."""
        j = self.fired if j is None else j
        if j is None:
            return None
        ends = [t for t in self.tracker.tracks if t.id in j.ids and t.kind != "cross"]
        return min(t.z for t in ends) if ends else None

    def use(self, j):
        if j is None:
            return
        self.used_ids |= j.ids
        near = self.near_now(j)
        self.ghosts.append(near if near is not None else j.z_near)
        self.last_used = j

    def far_side(self, j=None):
        """How far (cm) the car still has to drive for its front to be past the far side of a junction (the last used one
        by default): its near edge, plus the crossing road. None when unknown."""
        j = self.last_used if j is None else j
        near = self.near_now(j)
        if near is None:
            return None
        road = j.z_cross - j.z_near if j is not None and j.z_cross is not None and j.z_cross > j.z_near else ROAD_CM
        return near + road


# --- Stop points by line shape (go_to) ---
CORNER_DEG = 25.0       # A corner matches a registered one within this many degrees.
KEEP_NEAR_CM = 10.0     # A followed stop shape this close to its stop place is kept, whatever else comes into view.
PASSED_CM = 2.0         # A shape this far or more past its stop place is not picked for it (the car went by it).
CONTEXT_CM = 4.0        # A registered neighbour shape is there if one of its kind sits within this of where it should.


def stop_features(det, lf, feats=None):
    """The shapes a stop point can be: the junction features, and the sharp corner of a lane line (sharp_bend)."""
    out = list(features(det, lf) if feats is None else feats)
    bend = getattr(det, "bend", None)
    if bend is not None:
        y, side, deg = bend[0], bend[1], bend[2]
        out.append(Feature("corner_L" if side == "left" else "corner_R", lf.floor_cm(y) + lf.LANEEND_OFFSET_CM, deg=deg))
    return out


def listing(feats):
    """(kind, z, deg) of each shape in view, nearest first, merging near-duplicates of one kind (registration list)."""
    out = []
    for f in sorted(feats, key=lambda f: f.z):
        if f.kind.startswith("gap") or any(k == f.kind and abs(z - f.z) < 2.0 for k, z, _ in out):
            continue        # (A break in the tape is not a shape to stop by.)
        out.append((f.kind, float(f.z), f.deg))
    return out


class StopWatch:
    """go_to("A"): the registered shape, found among the tracked ones, and how far the car still has to go to stop by it."""

    def __init__(self, model, near_view=2.0, far_view=70.0, end_near=None):
        self.model = model
        self.tracker = JunctionTracker(near_view, far_view, end_near)
        self.locks = {}         # name -> track id followed for it in this action
        self.used = set()       # Track ids a stop already happened at, or passed with nth=.
        self.ghosts = []        # (kind, z) of those, carried on by the distance driven: one lost and found again under a
        self.s = None           # new track id is still used.

    def update(self, feats, s, raw=None):
        ds = 0.0 if self.s is None else s - self.s
        self.s = s
        self.ghosts = [(k, z - ds) for k, z in self.ghosts if z - ds > GONE_CM]
        self.tracker.update(feats, s, raw)

    def begin(self):
        self.locks = {}

    def _fits(self, t, p):
        if t.kind != p["kind"] or t.id in self.used or not t.confirmed:
            return False
        if any(k == t.kind and abs(z - t.z) <= GROUP_CM for k, z in self.ghosts):
            return False
        return not (t.kind.startswith("corner") and p.get("deg") is not None and t.deg is not None
                    and abs(t.deg - p["deg"]) > CORNER_DEG)

    def _score(self, t, p):
        """How many of the shapes registered with it are where they should be around this one."""
        n = 0
        for c in p.get("context", []):
            want = t.z + c["dz"]
            if any(o.kind == c["kind"] and abs(o.z - want) <= CONTEXT_CM for o in self.tracker.tracks if o is not t):
                n += 1
        return n

    def find(self, name):
        """The track followed for stop point `name`, or None. A locked one is kept while it lasts."""
        p = self.model.points.get(name)
        if p is None:
            return None
        lock = self.locks.get(name)
        held = next((t for t in self.tracker.tracks if t.id == lock and self._fits(t, p)), None)
        if held is not None:
            self.tracker.protect = {held.id}    # The shape followed is not dropped by votes or a gap while it is.
        # A new pick must still be ahead of its stop place: a like shape the car is already past (beside or under it, often
        # where the last action ended) would stop it at once.
        cands = [t for t in self.tracker.tracks if self._fits(t, p) and t.z - p["z"] > -PASSED_CM]
        best = max(cands, key=lambda t: (self._score(t, p), -abs(t.z - p["z"]))) if cands else None
        # The one followed is kept, unless another ahead now has more of the registered shapes around it (the first
        # pick, made with few shapes in view, may have been a like shape elsewhere).
        if held is not None and (best is None or self._score(best, p) <= self._score(held, p)
                                 or held.z - p["z"] <= KEEP_NEAR_CM):
            return held     # (Also kept once its stop is near: no switch away right before stopping.)
        if best is not None:
            self.locks[name] = best.id
        return best

    def left(self, name, offset=0.0):
        """(cm still to go before the stop, the track), or (None, None) when the point is not in sight."""
        t = self.find(name)
        if t is None:
            return None, None
        return t.z - (self.model.points[name]["z"] - offset), t

    def use(self, name):
        t = self.locks.pop(name, None)
        if t is not None:
            self.used.add(t)
            self.ghosts += [(o.kind, o.z) for o in self.tracker.tracks if o.id == t]
